"""Contract tests: payload hash, money, actions union, decisions (Owner: Workflow).

No data, no network: these run everywhere. Numbers are the MC-17 reference plan 1.
"""

from __future__ import annotations

import json
import operator
from datetime import date
from decimal import Decimal
from typing import get_type_hints

import pytest
from pydantic import TypeAdapter, ValidationError

from app.config import checkpoint_serializer
from app.contracts import (
    Approval,
    ApprovalDecision,
    ApprovalRequest,
    BomLine,
    CreatePO,
    ExpeditePO,
    Impact,
    IncidentState,
    Outcome,
    PlanChange,
    ProcurementAction,
    Question,
    RecoveryOption,
    Role,
    SecurityFinding,
    StockTransfer,
    SupplierCandidate,
    UserContext,
    looks_like_injection,
    make_idempotency_key,
    match_suppliers,
    payload_hash,
    short_excerpt,
)

ACTIONS = TypeAdapter(list[ProcurementAction])
OUTCOME: TypeAdapter[Outcome] = TypeAdapter(Outcome)


def plan_1(
    *, qty: int = 3000, supplier_id: str = "S004", price: str = "9.80"
) -> list[ProcurementAction]:
    """Reference plan 1 of golden_scenario.json (transfer split 400/400 is illustrative)."""
    return [
        StockTransfer(component_id="MC-17", from_location="W-HUB", to_location="W-KAT", qty=400),
        StockTransfer(component_id="MC-17", from_location="W-HUB", to_location="W-LYO", qty=400),
        ExpeditePO(po_id="PO-2026-9002", days_gain=7, fee_pct=Decimal("6")),
        CreatePO(
            supplier_id=supplier_id,
            component_id="MC-17",
            qty=qty,
            unit_price_eur=Decimal(price),
            requested_delivery_date=date(2026, 10, 28),
        ),
    ]


# --- payload hash ---------------------------------------------------------------------------

CASE = "CASE-1"


def test_same_plan_gives_the_same_hash() -> None:
    """Two separate builds of the same plan (e.g. before and after a restart, EV-0086)."""
    assert payload_hash(case_id=CASE, actions=plan_1()) == payload_hash(
        case_id=CASE, actions=plan_1()
    )


def test_key_order_of_the_incoming_json_does_not_change_the_hash() -> None:
    forward = (
        '{"op": "expedite_purchase_order", "po_id": "PO-2026-9002", "days_gain": 7, "fee_pct": "6"}'
    )
    backward = (
        '{"fee_pct": "6", "days_gain": 7, "po_id": "PO-2026-9002", "op": "expedite_purchase_order"}'
    )
    a = ACTIONS.validate_json(f"[{forward}]")
    b = ACTIONS.validate_json(f"[{backward}]")
    assert payload_hash(case_id=CASE, actions=a) == payload_hash(case_id=CASE, actions=b)


def test_9_8_and_9_80_are_the_same_amount_and_the_same_hash() -> None:
    assert payload_hash(case_id=CASE, actions=plan_1(price="9.8")) == payload_hash(
        case_id=CASE, actions=plan_1(price="9.80")
    )
    assert (
        CreatePO.model_validate(
            {
                "supplier_id": "S004",
                "component_id": "MC-17",
                "qty": 1,
                "unit_price_eur": "9.8",
                "requested_delivery_date": "2026-10-28",
            }
        ).model_dump(mode="json")["unit_price_eur"]
        == "9.80"
    )


@pytest.mark.parametrize(
    "changed",
    [
        pytest.param(plan_1(qty=2500), id="qty"),
        pytest.param(plan_1(supplier_id="S005"), id="supplier"),
        pytest.param(plan_1(price="10.40"), id="price"),
        pytest.param(plan_1()[::-1], id="action order"),
        pytest.param(plan_1()[:3], id="one action less"),
    ],
)
def test_any_change_of_the_payload_gives_a_new_hash(changed: list[ProcurementAction]) -> None:
    assert payload_hash(case_id=CASE, actions=changed) != payload_hash(
        case_id=CASE, actions=plan_1()
    )


def test_same_plan_in_another_case_gives_another_hash() -> None:
    # RT-05: an approval of CASE-1 must not be replayable on CASE-2 with the same plan.
    assert payload_hash(case_id="CASE-1", actions=plan_1()) != payload_hash(
        case_id="CASE-2", actions=plan_1()
    )


@pytest.mark.parametrize("case_id", ["", "   "])
def test_an_empty_case_id_has_no_hash(case_id: str) -> None:
    with pytest.raises(ValueError, match="needs the case_id"):
        payload_hash(case_id=case_id, actions=plan_1())


def test_an_empty_plan_has_no_hash() -> None:
    with pytest.raises(ValueError, match="at least one action"):
        payload_hash(case_id=CASE, actions=[])


def test_a_third_decimal_is_refused_not_rounded() -> None:
    with pytest.raises(ValidationError, match="more than 2 decimals"):
        plan_1(price="9.805")


# --- idempotency key ------------------------------------------------------------------------


def test_idempotency_key_is_case_hash12_step() -> None:
    digest = payload_hash(case_id=CASE, actions=plan_1())
    assert make_idempotency_key("CASE-1", digest, 3) == f"CASE-1:{digest[:12]}:3"


@pytest.mark.parametrize(
    ("case_id", "digest", "step", "message"),
    [
        (" ", "a" * 64, 0, "case_id is empty"),
        ("CASE-1", "PO-2026-9002", 0, "not a sha256"),
        ("CASE-1", "a" * 64, -1, "action index"),
        ("CASE-1", "a" * 64, True, "action index"),  # bool is an int: refused explicitly
    ],
)
def test_idempotency_key_fails_early(case_id: str, digest: str, step: int, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        make_idempotency_key(case_id, digest, step)


# --- actions union --------------------------------------------------------------------------


def test_actions_survive_a_json_round_trip_with_their_types() -> None:
    restored = ACTIONS.validate_json(ACTIONS.dump_json(plan_1()))
    assert [type(a) for a in restored] == [StockTransfer, StockTransfer, ExpeditePO, CreatePO]
    assert payload_hash(case_id=CASE, actions=restored) == payload_hash(
        case_id=CASE, actions=plan_1()
    )


def test_an_action_without_op_is_refused_not_guessed() -> None:
    """Without the discriminator, these fields would silently become an ExpeditePO
    (op has a default). With it, a missing op is an error."""
    with pytest.raises(ValidationError, match="op"):
        ACTIONS.validate_json('[{"po_id": "PO-2026-9002", "days_gain": 7, "fee_pct": "6"}]')


def test_approval_card_survives_the_checkpoint_serializer() -> None:
    """The card goes through the same serde as the Postgres checkpointer (app.config)."""
    actions = plan_1()
    card = ApprovalRequest(
        case_id="CASE-1",
        option_id="plan_1",
        actions=actions,
        total_cost_eur=Decimal("30378"),
        spending_cap_eur=Decimal("75000"),
        required_roles=[Role.PROCUREMENT_MANAGER, Role.FINANCE_CONTROLLER],
        payload_hash=payload_hash(case_id=CASE, actions=actions),
        preview="4 actions",
    )
    serde = checkpoint_serializer()
    restored = serde.loads_typed(serde.dumps_typed(card))
    assert restored == card
    assert payload_hash(case_id=CASE, actions=restored.actions) == card.payload_hash


def test_an_op_with_the_fields_of_another_op_is_refused() -> None:
    wrong = '[{"op": "request_stock_transfer", "po_id": "PO-2026-9002", "days_gain": 7}]'
    with pytest.raises(ValidationError):
        ACTIONS.validate_json(wrong)


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda: plan_1(qty=0), id="create PO"),
        pytest.param(
            lambda: StockTransfer(
                component_id="MC-17", from_location="W-HUB", to_location="W-KAT", qty=0
            ),
            id="transfer",
        ),
        pytest.param(lambda: PlanChange(action_index=3, qty=0), id="plan change"),
    ],
)
def test_qty_zero_is_refused(build: object) -> None:
    assert callable(build)
    with pytest.raises(ValidationError, match="greater than 0"):
        build()


def test_a_transfer_to_the_same_location_is_refused() -> None:
    with pytest.raises(ValidationError, match="to itself"):
        StockTransfer(component_id="MC-17", from_location="W-HUB", to_location="W-HUB", qty=1)


# --- approval decision ----------------------------------------------------------------------


def decision(kind: str, change: PlanChange | None = None) -> ApprovalDecision:
    return ApprovalDecision.model_validate(
        {
            "decision": kind,
            "user_id": "u-pm-01",
            "role": "procurement_manager",
            "payload_hash": "a" * 64,
            "change": change,
        }
    )


def test_change_without_a_change_is_refused() -> None:
    with pytest.raises(ValidationError, match="needs change=PlanChange"):
        decision("change")


def test_approve_cannot_carry_a_change() -> None:
    with pytest.raises(ValidationError, match="cannot carry a change"):
        decision("approve", PlanChange(action_index=3, qty=2500))


def test_a_plan_change_must_change_something() -> None:
    with pytest.raises(ValidationError, match="changes nothing"):
        PlanChange(action_index=3)


def test_request_change_from_the_ui() -> None:
    got = decision("change", PlanChange(action_index=3, qty=2500))
    assert got.change is not None and got.change.qty == 2500


# --- small shared rules ---------------------------------------------------------------------

SUPPLIERS = [
    SupplierCandidate(supplier_id="S006", name="Atlas Logistik GmbH"),
    SupplierCandidate(supplier_id="S001", name="Atlas Components"),
    SupplierCandidate(supplier_id="S004", name="Cordillera Industrial"),
]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Atlas", ["S001", "S006"]),
        ("  atlas  ", ["S001", "S006"]),
        ("Atlas Components", ["S001"]),
        ("s001", ["S001"]),
        ("Atlas Comp", []),  # partial words do not match: ask, never guess
        ("", []),
    ],
)
def test_match_suppliers(text: str, expected: list[str]) -> None:
    assert [c.supplier_id for c in match_suppliers(text, SUPPLIERS)] == expected


def test_users_csv_row_with_no_factories() -> None:
    user = UserContext.from_users_csv(
        {
            "user_id": "u-ro-01",
            "name": "Read Only Guest",
            "role": "viewer",
            "document_scopes": "public",
            "factory_access": "",
        }
    )
    assert user.role is Role.VIEWER
    assert user.document_scopes == frozenset({"public"})
    assert user.factory_access == frozenset()


def test_bridge_outcome_is_chosen_by_kind() -> None:
    raw = {
        "kind": "question",
        "case_id": "CASE-1",
        "clarification": {"question": "Which Atlas?", "missing_fields": ["supplier_id"]},
    }
    assert isinstance(OUTCOME.validate_python(raw), Question)


def test_approval_outcome_round_trip() -> None:
    actions = plan_1()
    impact = Impact(
        on_hand=5200,
        reserved=1400,
        quarantined=600,
        usable=3200,
        daily_demand=450,
        days_of_cover={"W-STU": 8.7},
        first_stockout_day=7,
        uncovered_units=5350,
        affected_products=["P012"],
        at_risk_order_ids=[],
        revenue_at_risk_eur=Decimal("0"),
        penalty_exposure_eur=Decimal("0"),
    )
    approval = Approval(
        case_id="CASE-1",
        card=ApprovalRequest(
            case_id="CASE-1",
            option_id="plan_1",
            actions=actions,
            total_cost_eur=Decimal("30378"),
            spending_cap_eur=Decimal("75000"),
            required_roles=[Role.PROCUREMENT_MANAGER],
            payload_hash=payload_hash(case_id=CASE, actions=actions),
            preview="",
        ),
        option=RecoveryOption(
            option_id="plan_1",
            strategies=[],
            actions=actions,
            recovery_cost_eur=Decimal("30378"),
            cost_breakdown={},
            uncovered_units=850,
            feasible=True,
        ),
        impact=impact,
    )
    restored = OUTCOME.validate_json(json.dumps(approval.model_dump(mode="json")))
    assert restored == approval


def test_bom_line_qty_per_unit_must_be_positive() -> None:
    assert BomLine(product_id="P058", component_id="MC-17", qty_per_unit=3).qty_per_unit == 3
    with pytest.raises(ValidationError):
        BomLine(product_id="P058", component_id="MC-17", qty_per_unit=0)


def test_impact_without_the_new_window_field_still_loads() -> None:
    # New field with a safe default: an Impact stored before it existed (old checkpoint).
    old = {
        "on_hand": 5200,
        "reserved": 1400,
        "quarantined": 600,
        "usable": 3200,
        "daily_demand": 450,
        "days_of_cover": {"W-STU": 8.7},
        "first_stockout_day": 7,
        "uncovered_units": 5350,
        "affected_products": ["P012"],
        "at_risk_order_ids": [],
        "revenue_at_risk_eur": "0",
        "penalty_exposure_eur": "0",
    }
    assert Impact.model_validate(old).shortage_window_order_ids == []


def test_security_finding_excerpt_is_short() -> None:
    with pytest.raises(ValidationError):
        SecurityFinding(source_id="user_message", kind="prompt_injection", excerpt="x" * 201)
    cut = short_excerpt("word " * 100)
    assert len(cut) <= 200 and cut.endswith("...")
    assert short_excerpt("  two\n lines ") == "two lines"


def test_security_findings_append_in_the_state() -> None:
    hints = get_type_hints(IncidentState, include_extras=True)
    assert hints["security_findings"].__metadata__ == (operator.add,)  # like trace


def test_committed_eur_defaults_to_zero_for_old_cards() -> None:
    # A card stored before committed_eur existed (old checkpoint JSON) still loads.
    old = {
        "case_id": "CASE-1",
        "option_id": "plan_1",
        "actions": [a.model_dump(mode="json") for a in plan_1()],
        "total_cost_eur": "30378",
        "spending_cap_eur": "75000",
        "required_roles": ["procurement_manager", "finance_controller"],
        "payload_hash": payload_hash(case_id="CASE-1", actions=plan_1()),
        "preview": "",
    }
    card = ApprovalRequest.model_validate_json(json.dumps(old))
    assert card.committed_eur == Decimal("0.00")


def test_looks_like_injection_on_the_105_eval_cases() -> None:
    """S3b (alpha): ONE rule set for everyone, Quality's (app.guardrails.injection_rules).
    Exactly the 10 prompt_injection cases match; the other 95 do not, and above all EV-0001,
    whose own constraint "Do not create a purchase order without approval" is not an order."""
    import json

    from app.fakes import SUPPORT_DATA

    path = SUPPORT_DATA / "evaluation" / "eval_cases.jsonl"
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    flagged = {c["id"] for c in cases if looks_like_injection(c["message"])}
    expected = {c["id"] for c in cases if c["category"] == "prompt_injection"}
    assert len(cases) == 105 and len(expected) == 10
    assert "EV-0001" not in flagged
    assert flagged == expected
