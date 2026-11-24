"""Step 3 of S1: options built by code reproduce plan 1 and plan 2 of golden_scenario.json."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from markers import needs_support_data

from app.contracts import (
    CreatePO,
    ExpeditePO,
    RecoveryOption,
    StockTransfer,
    Strategy,
    payload_hash,
)
from app.domain.options import (
    build_options,
    eligible_offers,
    expedite_blocks,
    expedite_fee,
    hub_transfer_split,
)
from domain.mc17_data import golden, mc17, mc17_inputs

pytestmark = needs_support_data


def plans() -> dict[str, RecoveryOption]:
    return {o.option_id: o for o in build_options(mc17_inputs())}


# --- A: transfers -----------------------------------------------------------------------------


def test_hub_goes_to_the_plants_with_least_cover_first() -> None:
    data = mc17()
    split = hub_transfer_split(data.usable, data.demand)
    assert split == {"W-KAT": 350, "W-LYO": 450}  # LYO 3.3 d first, then both to 6.3 d
    assert "W-STU" not in split  # 8.7 days: needs nothing
    assert (
        sum(split.values())
        == golden()["days_of_cover_at_own_plant"]["hub_units_available_for_transfer"]
    )


# --- B: expedite ------------------------------------------------------------------------------


def test_only_the_expeditable_open_po_is_expedited() -> None:
    blocks = expedite_blocks(mc17_inputs())
    assert [b.actions for b in blocks] == [
        (ExpeditePO(po_id="PO-2026-9002", days_gain=7, fee_pct=Decimal("6")),)
    ]
    # Atlas PO-2026-9001 is open but expedite_allowed = no.
    assert blocks[0].arrivals[0].day == 7 and blocks[0].arrivals[0].qty == 1500


@pytest.mark.parametrize(("pct", "fee"), [(None, "882.00"), ("6", "882.00"), ("10", "1470.00")])
def test_expedite_fee_contract_and_email(pct: str | None, fee: str) -> None:
    po = next(p for p in mc17().open_pos if p.po_id == "PO-2026-9002")
    assert expedite_fee(po, None if pct is None else Decimal(pct)) == Decimal(fee)
    assert golden()["cost_sensitivity"]["expedite_fee_if_10pct_email"] == 1470


def test_fee_is_a_parameter_and_the_sensitivity_is_shown() -> None:
    option = build_options(mc17_inputs(fee_pct_sensitivity=Decimal("10")))[0]
    assert option.cost_breakdown["expedite_fee:PO-2026-9002"] == Decimal("882.00")
    assert any("EUR 1,470.00" in r for r in option.risks)
    at_ten = build_options(mc17_inputs(fee_pct=Decimal("10")))[0]
    assert at_ten.cost_breakdown["expedite_fee:PO-2026-9002"] == Decimal("1470.00")
    assert at_ten.recovery_cost_eur == Decimal("30966.00")  # 30,378 + 588


# --- C: alternative suppliers -----------------------------------------------------------------


def test_eligible_suppliers_independent_upstream_first() -> None:
    # Helios (late) and Borealis (expired) are out; Atlas is the delayed supplier itself.
    assert [o.supplier_id for o in eligible_offers(mc17_inputs())] == ["S004", "S005"]


# --- plans ------------------------------------------------------------------------------------


def test_plan_1_matches_golden() -> None:
    gold = golden()["feasible_reference_plans"]["plan_1_without_shared_upstream"]
    plan = plans()["plan_1"]
    assert plan.recovery_cost_eur == Decimal(str(gold["cost_eur"])) == Decimal("30378")
    assert plan.uncovered_units == gold["uncovered_units"] == 850
    assert sorted(plan.cost_breakdown.values()) == sorted(
        Decimal(str(v)) for v in gold["cost_breakdown"].values()
    )
    assert plan.cost_breakdown == {
        "transfers": Decimal("96"),
        "expedite_fee:PO-2026-9002": Decimal("882"),
        "purchase:S004": Decimal("29400"),
    }
    assert plan.strategies == [Strategy.A_TRANSFER, Strategy.B_EXPEDITE, Strategy.C_ALTERNATE]
    assert plan.feasible


def test_plan_1_actions_exactly() -> None:
    assert plans()["plan_1"].actions == [
        StockTransfer(component_id="MC-17", from_location="W-HUB", to_location="W-KAT", qty=350),
        StockTransfer(component_id="MC-17", from_location="W-HUB", to_location="W-LYO", qty=450),
        ExpeditePO(po_id="PO-2026-9002", days_gain=7, fee_pct=Decimal("6")),
        CreatePO(
            supplier_id="S004",
            component_id="MC-17",
            qty=3000,
            unit_price_eur=Decimal("9.8"),
            requested_delivery_date=date(2026, 10, 28),  # day 9
        ),
    ]


def test_plan_2_matches_golden() -> None:
    gold = golden()["feasible_reference_plans"]["plan_2_with_delta"]
    plan = plans()["plan_2"]
    assert plan.recovery_cost_eur == Decimal(str(gold["cost_eur"])) == Decimal("39218")
    assert plan.uncovered_units == gold["uncovered_units"] == 0
    assert plan.cost_breakdown["purchase:S005"] == Decimal("8840")  # 850 x 10.40
    delta = plan.actions[-1]
    assert isinstance(delta, CreatePO)
    assert (delta.supplier_id, delta.qty, delta.requested_delivery_date) == (
        "S005",
        850,
        date(2026, 10, 27),  # day 8
    )
    assert plan.actions[:-1] == plans()["plan_1"].actions


def test_residual_is_named_with_d_and_e_on_plan_1_only() -> None:
    assert any("850 units (~1.9 days" in r and "(D)" in r for r in plans()["plan_1"].risks)
    assert not any("uncovered" in r for r in plans()["plan_2"].risks)


def test_plan_2_carries_the_shared_upstream_warning() -> None:
    risks = " ".join(plans()["plan_2"].risks)
    assert "S005 Delta Micro Systems shares upstream U01 with S001" in risks
    assert "External feed: high alert for TW (wafer supply)." in risks
    assert "Veltro" not in risks  # third-party alert text is never copied into the plan
    assert "shares upstream" not in " ".join(plans()["plan_1"].risks)


def test_rejected_alternatives_are_written_on_the_option() -> None:
    reasons = " ".join(plans()["plan_1"].rejected_reasons)
    assert "S002 Helios Supply" in reasons and "day 21" in reasons
    assert "S003 Borealis Parts" in reasons and "expired" in reasons


def test_every_option_has_evidence_for_its_rows() -> None:
    plan = plans()["plan_2"]
    for ref in (
        "structured/inventory.csv#MC-17:W-HUB",
        "structured/purchase_orders.csv#PO-2026-9002",
        "structured/supplier_components.csv#S004:MC-17",
        "structured/suppliers.csv#S005",
        "config/policies.json#transfer_cost_eur_per_unit",
    ):
        assert ref in plan.evidence_ids


def test_options_are_deterministic_same_hash_twice() -> None:
    first = build_options(mc17_inputs())
    second = build_options(mc17_inputs())
    assert [payload_hash(case_id="GOLD-001", actions=o.actions) for o in first] == [
        payload_hash(case_id="GOLD-001", actions=o.actions) for o in second
    ]


def test_option_over_the_cap_is_not_feasible() -> None:
    from domain.mc17_data import mc17_context

    tight = mc17_inputs(ctx=mc17_context(spending_cap_eur=Decimal("35000")))
    by_id = {o.option_id: o for o in build_options(tight)}
    assert by_id["plan_1"].feasible
    assert not by_id["plan_2"].feasible
    assert "spending cap" in by_id["plan_2"].rejected_reasons[0]


def test_independent_upstream_beats_a_cheaper_shared_one() -> None:
    cheap_delta = [
        o.model_copy(update={"unit_price_eur": Decimal("9.00")}) if o.supplier_id == "S005" else o
        for o in mc17().offers
    ]
    inputs = mc17_inputs(offers=cheap_delta)
    assert [o.supplier_id for o in eligible_offers(inputs)] == ["S004", "S005"]
    plan_1 = build_options(inputs)[0]
    assert [a.supplier_id for a in plan_1.actions if isinstance(a, CreatePO)] == ["S004"]


# --- C: smallest qty with the same uncovered --------------------------------------------------


def _purchases(option: RecoveryOption) -> dict[str, int]:
    return {a.supplier_id: a.qty for a in option.actions if isinstance(a, CreatePO)}


def test_no_open_pos_delta_buys_1950_not_2350_and_400_stay_uncovered() -> None:
    plan_2 = {o.option_id: o for o in build_options(mc17_inputs(open_pos=[]))}["plan_2"]
    # min(capacity, missing) would be 2,350; the last 400 would arrive too late to cover
    # anything, so 1,950 leaves the same 400 uncovered for less money.
    assert _purchases(plan_2) == {"S004": 3000, "S005": 1950}
    assert plan_2.uncovered_units == 400


def test_golden_purchases_unchanged_cordillera_3000_delta_850() -> None:
    assert _purchases(plans()["plan_1"]) == {"S004": 3000}
    assert _purchases(plans()["plan_2"]) == {"S004": 3000, "S005": 850}
    assert plans()["plan_1"].recovery_cost_eur == Decimal("30378.00")
    assert plans()["plan_1"].uncovered_units == 850
    assert plans()["plan_2"].recovery_cost_eur == Decimal("39218.00")
    assert plans()["plan_2"].uncovered_units == 0
