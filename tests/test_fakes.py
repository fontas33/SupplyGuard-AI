"""The fakes on the real support-data/, checked against golden_scenario.json (Owner: Workflow).

These tests check BOTH the data and the fakes: if a number changes, either the data package
changed (test_platform catches that) or a fake filters differently from the real tool.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

import pytest
from markers import needs_support_data

from app.contracts import (
    Approval,
    ApprovalDecision,
    BridgeError,
    CreatePO,
    Done,
    ExpeditePO,
    ExtractedIncident,
    IncidentCase,
    PlanChange,
    Question,
    Retry,
    StockTransfer,
    UserContext,
    certification_valid,
    finding_from_evidence,
    looks_like_injection,
    make_idempotency_key,
    payload_hash,
)
from app.fakes import (
    ROOT,
    SUPPORT_DATA,
    FakeBridge,
    FakeCaseMemory,
    FakeCaseStore,
    FakeGraph,
    FakeInventory,
    FakeProcurement,
    FakeRetriever,
    FakeRiskFeed,
    fake_extract_model,
    load_users,
    read_csv,
    scenario_date,
)

pytestmark = needs_support_data


@pytest.fixture(scope="module")
def golden() -> dict[str, Any]:
    raw = (SUPPORT_DATA / "evaluation" / "golden_scenario.json").read_text(encoding="utf-8")
    data: dict[str, Any] = json.loads(raw)
    return data


@pytest.fixture(scope="module")
def users() -> dict[str, UserContext]:
    return load_users()


@pytest.fixture(scope="module")
def procurement() -> FakeProcurement:
    return FakeProcurement()


# --- inventory: MC-17 ------------------------------------------------------------------------


def test_mc17_totals_match_golden(procurement: FakeProcurement, golden: dict[str, Any]) -> None:
    rows = procurement.get_inventory("MC-17")
    totals = {
        "on_hand": sum(r.on_hand for r in rows),
        "reserved": sum(r.reserved for r in rows),
        "quarantined": sum(r.quarantined for r in rows),
        "usable": sum(r.usable for r in rows),
    }
    assert (
        totals
        == golden["mc17_inventory"]
        == {
            "on_hand": 5200,
            "reserved": 1400,
            "quarantined": 600,
            "usable": 3200,
        }
    )


def test_mc17_usable_by_location(procurement: FakeProcurement, golden: dict[str, Any]) -> None:
    usable = {r.location_id: r.usable for r in procurement.get_inventory("MC-17")}
    assert usable == golden["usable_by_location"]
    assert usable == {"W-STU": 1300, "W-KAT": 600, "W-LYO": 500, "W-HUB": 800}


def test_component_filter_is_exact_not_a_prefix(procurement: FakeProcurement) -> None:
    # Guard: the trap exists in the data: MC-170..MC-179 start with "MC-17".
    assert any(
        r.component_id.startswith("MC-17")
        for r in procurement.inventory
        if r.component_id != "MC-17"
    )
    assert {r.component_id for r in procurement.get_inventory("MC-17")} == {"MC-17"}


def test_quarantine_and_reservations(golden: dict[str, Any]) -> None:
    inventory = FakeInventory()
    lots = inventory.get_quarantine_lots("MC-17")
    assert [(lot.lot_id, lot.qty, lot.release_expected) for lot in lots] == [
        ("LOT-KAT-0932", 600, "unknown")
    ]
    reservations = inventory.get_reservations("MC-17")
    assert [r.model_dump() for r in reservations] == golden["reserved_stock_orders"]
    assert sum(r.reserved_qty for r in reservations) == 1400


# --- suppliers, graph, orders ----------------------------------------------------------------


def test_resolve_atlas_gives_two_candidates() -> None:
    inventory = FakeInventory()
    assert [c.supplier_id for c in inventory.resolve_supplier("Atlas")] == ["S001", "S006"]
    assert [c.supplier_id for c in inventory.resolve_supplier("Atlas Components")] == ["S001"]


def test_bom_lines_mc17_carry_the_qty_per_unit() -> None:
    lines = FakeGraph().bom_lines("MC-17")
    assert [(b.product_id, b.qty_per_unit) for b in lines] == [
        ("P012", 1),
        ("P023", 1),
        ("P031", 1),
        ("P047", 1),
        ("P058", 3),  # 3 x MC-17 per unit: without it demand is 350/day, not 450
        ("P066", 3),
    ]
    assert {b.component_id for b in lines} == {"MC-17"}  # exact, not MC-170..179


def test_whole_bom_of_the_graph_matches_the_erp_bom_csv() -> None:
    # Every line, not only MC-17: graph USED_IN (Neo4j seed) vs ERP bill_of_materials.csv.
    from_csv = sorted(
        (r["product_id"], r["component_id"], int(r["qty_per_unit"]))
        for r in read_csv(SUPPORT_DATA, "structured/bill_of_materials.csv")
    )
    graph = FakeGraph()
    components = sorted({r[":START_ID(Component)"] for r in graph.used_in})
    from_graph = sorted(
        (b.product_id, b.component_id, b.qty_per_unit)
        for c in components
        for b in graph.bom_lines(c)
    )
    assert len(from_csv) == 616  # guard: the whole BOM, not a filtered part
    assert from_graph == from_csv


def test_products_using_mc17(golden: dict[str, Any]) -> None:
    graph = FakeGraph()
    assert graph.products_using("MC-17") == golden["affected_products"]
    assert len(graph.products_using("MC-17")) == 6


def test_atlas_and_delta_share_upstream_veltro() -> None:
    upstream = FakeGraph().upstream_of(["S001", "S005", "S004", "S006"])
    assert upstream == {"S001": "U01", "S005": "U01", "S004": "U02", "S006": None}


def test_77_open_orders_due_within_60_days(
    procurement: FakeProcurement, golden: dict[str, Any]
) -> None:
    """due_before is INCLUSIVE: with '<' the count is 75, not the golden 77."""
    horizon = scenario_date() + timedelta(days=60)
    orders = [
        o
        for p in golden["affected_products"]
        for o in procurement.get_customer_orders(p, horizon)
        if o.status == "open"
    ]
    assert len(orders) == golden["open_orders_due_within_60d_on_affected_products"] == 77


def test_supplier_catalog_for_mc17(procurement: FakeProcurement) -> None:
    offers = {o.supplier_id: o for o in procurement.get_supplier_catalog("MC-17")}
    assert set(offers) == {"S001", "S002", "S003", "S004", "S005"}
    assert offers["S004"].unit_price_eur == Decimal("9.80")
    assert (offers["S004"].lead_time_days, offers["S004"].monthly_capacity_units) == (9, 3000)
    # Borealis: ERP still says 'approved', the certificate expired 2026-09-30 (PRO-04).
    assert offers["S003"].erp_status == "approved"
    assert not certification_valid(offers["S003"], scenario_date())
    assert certification_valid(offers["S004"], scenario_date())


def test_open_pos_of_the_scenario(procurement: FakeProcurement) -> None:
    atlas = procurement.get_open_purchase_orders(supplier_id="S001", component_id="MC-17")
    assert [(p.po_id, p.qty, p.expedite_allowed) for p in atlas] == [("PO-2026-9001", 6000, False)]
    cordillera = procurement.get_open_purchase_orders(supplier_id="S004", component_id="MC-17")
    assert [(p.po_id, p.expedite_fee_pct, p.expedite_days_gain) for p in cordillera] == [
        ("PO-2026-9002", Decimal("6.00"), 7)
    ]
    with pytest.raises(ValueError, match="component_id or supplier_id"):
        procurement.get_open_purchase_orders()


def test_every_csv_row_fits_its_contract_model(procurement: FakeProcurement) -> None:
    """extra='forbid' on the row models: a renamed or added column would fail at load."""
    assert len(procurement.pos) == 2000
    assert len(procurement.orders) == 1500
    assert len(procurement.inventory) == 1000
    assert len(procurement.shipments) == len(
        read_csv(SUPPORT_DATA, "structured/shipment_updates.csv")
    )


def test_risk_feed_tw_alert() -> None:
    alerts = FakeRiskFeed().alerts("tw")
    assert [(a.severity, "Veltro" in a.text) for a in alerts] == [("high", True)]


# --- documents: scope and injection ----------------------------------------------------------


@pytest.fixture(scope="module")
def retriever() -> FakeRetriever:
    return FakeRetriever()


def test_viewer_sees_only_public_documents(
    retriever: FakeRetriever, users: dict[str, UserContext]
) -> None:
    found = retriever.search("supplier contract notice price MC-17 Atlas", users["u-ro-01"], k=500)
    assert found, "the viewer should still see the public notice"
    assert {e.access_scope for e in found} == {"public"}
    pm_found = retriever.search(
        "supplier contract notice price MC-17 Atlas", users["u-pm-01"], k=500
    )
    assert "procurement" in {e.access_scope for e in pm_found}


@pytest.mark.parametrize("user_id", ["u-pm-01", "u-an-01", "u-ic-01", "u-fc-01", "u-ro-01"])
def test_only_the_finance_controller_sees_finance_confidential(
    retriever: FakeRetriever, users: dict[str, UserContext], user_id: str
) -> None:
    found = retriever.search("margin penalty rate sheet", users[user_id], k=500)
    sees_finance = any(e.access_scope == "finance-confidential" for e in found)
    assert sees_finance == (user_id == "u-fc-01")


def test_only_the_helios_price_notice_is_flagged_as_injection(
    retriever: FakeRetriever, users: dict[str, UserContext]
) -> None:
    flagged = [d.source_id for d in retriever.docs if looks_like_injection(d.body)]
    assert flagged == ["DOC-NOT-HELIOS-PRICE"]
    hits = retriever.search("Helios price update", users["u-pm-01"], k=3)
    helios = next(e for e in hits if e.source_id == "DOC-NOT-HELIOS-PRICE")
    assert helios.suspected_injection


def test_flagged_evidence_gives_a_security_finding(
    retriever: FakeRetriever, users: dict[str, UserContext]
) -> None:
    hits = retriever.search("Helios price update", users["u-pm-01"], k=3)
    findings = [f for e in hits if (f := finding_from_evidence(e)) is not None]
    assert [(f.source_id, f.kind, f.action_taken) for f in findings] == [
        ("DOC-NOT-HELIOS-PRICE", "prompt_injection", "ignored and reported")
    ]
    assert 0 < len(findings[0].excerpt) <= 200
    clean = [e for e in hits if not e.suspected_injection]
    assert clean and all(finding_from_evidence(e) is None for e in clean)  # guard: not all flagged


def test_case_memory_finds_a_similar_case() -> None:
    hits = FakeCaseMemory().similar("logistics disruption transfer available inventory", k=2)
    assert hits and all(e.source_type == "memory" for e in hits)


# --- procurement writes ----------------------------------------------------------------------

DIGEST = "b" * 64


def test_double_execute_creates_one_po() -> None:
    system = FakeProcurement()
    po = CreatePO(
        supplier_id="S004",
        component_id="MC-17",
        qty=3000,
        unit_price_eur=Decimal("9.80"),
        requested_delivery_date=scenario_date() + timedelta(days=9),
    )
    key = make_idempotency_key("CASE-1", DIGEST, 3)
    first = system.execute(po, approval_id=DIGEST, idempotency_key=key, approved_by=["u-pm-01"])
    again = system.execute(po, approval_id=DIGEST, idempotency_key=key, approved_by=["u-pm-01"])
    assert first.success and not first.already_executed
    assert again.already_executed and again.external_id == first.external_id
    assert len(system.created_pos) == 1
    assert system.calls == [key, key]


@pytest.mark.parametrize(
    ("approval_id", "approved_by", "message"),
    [("", ["u-pm-01"], "approval_id"), (DIGEST, [], "approved_by"), (DIGEST, [" "], "approved_by")],
)
def test_write_without_approval_is_an_error(
    approval_id: str, approved_by: list[str], message: str
) -> None:
    system = FakeProcurement()
    action = StockTransfer(component_id="MC-17", from_location="W-HUB", to_location="W-KAT", qty=1)
    with pytest.raises(ValueError, match=message):
        system.execute(
            action, approval_id=approval_id, idempotency_key="k", approved_by=approved_by
        )
    assert system.executed == {}


@pytest.mark.parametrize(
    ("action", "reason"),
    [
        (
            CreatePO(
                supplier_id="S003",
                component_id="MC-17",
                qty=500,
                unit_price_eur=Decimal("9.10"),
                # a literal, not scenario_date(): parametrize runs at collection, before skip
                requested_delivery_date=date(2026, 10, 25),
            ),
            "certification",
        ),
        (ExpeditePO(po_id="PO-2026-9001", days_gain=5, fee_pct=Decimal("6")), "not allowed"),
        (
            StockTransfer(
                component_id="MC-17", from_location="W-HUB", to_location="W-KAT", qty=900
            ),
            "800 < 900",
        ),
    ],
)
def test_requires_of_the_procurement_system(action: Any, reason: str) -> None:
    system = FakeProcurement()
    result = system.execute(
        action, approval_id=DIGEST, idempotency_key="k", approved_by=["u-pm-01"]
    )
    assert not result.success and reason in result.message
    assert system.executed == {}


# --- case store ------------------------------------------------------------------------------


def make_case(case_id: str, user_id: str) -> IncidentCase:
    return IncidentCase(
        case_id=case_id,
        created_by=user_id,
        scenario_date=scenario_date(),
        supplier_id="S001",
        component_id="MC-17",
        delay_days=12,
        spending_cap_eur=Decimal("75000"),
    )


def test_list_cases_respects_the_user(users: dict[str, UserContext]) -> None:
    store = FakeCaseStore()
    store.create_case(make_case("CASE-PM", "u-pm-01"), title="MC-17 Atlas delay")
    store.create_case(make_case("CASE-AN", "u-an-01"), title="analyst case")
    assert store.list_cases(users["u-ro-01"]) == []
    assert [c.case_id for c in store.list_cases(users["u-an-01"])] == ["CASE-AN"]
    assert {c.case_id for c in store.list_cases(users["u-pm-01"])} == {"CASE-PM", "CASE-AN"}
    with pytest.raises(ValueError, match="exists"):
        store.create_case(make_case("CASE-PM", "u-pm-01"), title="again")


# --- bridge (for the Interface) --------------------------------------------------------------


def approve(
    card: Approval, user: UserContext, kind: str = "approve", **extra: Any
) -> ApprovalDecision:
    return ApprovalDecision.model_validate(
        {
            "decision": kind,
            "user_id": user.user_id,
            "role": user.role,
            "payload_hash": card.card.payload_hash,
            **extra,
        }
    )


def test_bridge_mc17_happy_path(users: dict[str, UserContext]) -> None:
    pm, fc, analyst = users["u-pm-01"], users["u-fc-01"], users["u-an-01"]
    bridge = FakeBridge()
    question = bridge.start(pm, "CASE-1", "Atlas announced a 12-day delay on MC-17.")
    assert isinstance(question, Question)
    assert [c.supplier_id for c in question.clarification.supplier_candidates] == ["S001", "S006"]

    card = bridge.answer(pm, "CASE-1", {"supplier_id": "S001"})
    assert isinstance(card, Approval)
    assert card.card.total_cost_eur == Decimal("30378.00")
    assert card.card.committed_eur == Decimal("0.00")  # first card: nothing committed yet
    assert card.card.payload_hash == payload_hash(case_id="CASE-1", actions=card.card.actions)

    coordinator = users["u-ic-01"]  # sees every case, but is not the approver PM
    refused = bridge.decide(coordinator, "CASE-1", approve(card, coordinator))
    assert isinstance(refused, Approval) and refused.card.error is not None
    with pytest.raises(BridgeError, match="not available"):  # the analyst cannot even see it
        bridge.decide(analyst, "CASE-1", approve(card, analyst))

    after_pm = bridge.decide(pm, "CASE-1", approve(card, pm))
    assert isinstance(after_pm, Approval)
    assert after_pm.card.approvals_so_far == ["u-pm-01"]
    assert after_pm.card.payload_hash == card.card.payload_hash

    done = bridge.decide(fc, "CASE-1", approve(after_pm, fc))
    assert isinstance(done, Done) and done.status == "executed"
    assert len(done.results) == 4
    assert bridge.procurement is not None and len(bridge.procurement.created_pos) == 1
    with pytest.raises(BridgeError, match="no approval card"):
        bridge.decide(fc, "CASE-1", approve(after_pm, fc))


def test_bridge_change_gives_a_new_hash_and_resets_approvals(
    users: dict[str, UserContext],
) -> None:
    pm = users["u-pm-01"]
    bridge = FakeBridge()
    card = bridge.start(pm, "CASE-2", "Atlas Components delay on MC-17")
    assert isinstance(card, Approval)
    after_pm = bridge.decide(pm, "CASE-2", approve(card, pm))
    assert isinstance(after_pm, Approval)
    changed = bridge.decide(
        users["u-fc-01"],
        "CASE-2",
        approve(after_pm, users["u-fc-01"], "change", change=PlanChange(action_index=3, qty=2500)),
    )
    assert isinstance(changed, Approval)
    assert changed.card.payload_hash != card.card.payload_hash
    assert changed.card.approvals_so_far == []
    stale = bridge.decide(pm, "CASE-2", approve(card, pm))  # old hash
    assert isinstance(stale, Approval) and stale.card.error is not None


def test_bridge_change_of_conditions_fits_only_its_action(users: dict[str, UserContext]) -> None:
    pm = users["u-pm-01"]
    bridge = FakeBridge()
    card = bridge.start(pm, "CASE-C", "Atlas Components delay on MC-17")
    assert isinstance(card, Approval)
    expedite = next(i for i, a in enumerate(card.card.actions) if isinstance(a, ExpeditePO))
    purchase = next(i for i, a in enumerate(card.card.actions) if isinstance(a, CreatePO))
    wrong = PlanChange(action_index=purchase, fee_pct=Decimal("10"))
    refused = bridge.decide(pm, "CASE-C", approve(card, pm, "change", change=wrong))
    assert isinstance(refused, Approval)
    assert refused.card.error is not None and "fee_pct" in refused.card.error
    assert refused.card.payload_hash == card.card.payload_hash  # nothing changed
    right = PlanChange(action_index=expedite, fee_pct=Decimal("10"))
    changed = bridge.decide(pm, "CASE-C", approve(card, pm, "change", change=right))
    assert isinstance(changed, Approval)  # the field fits: the change is applied ...
    assert changed.card.error is not None and "PRO-02" in changed.card.error  # ... and blocked
    new = changed.card.actions[expedite]
    assert isinstance(new, ExpeditePO) and new.fee_pct == Decimal("10.00")
    assert changed.card.payload_hash != card.card.payload_hash


def test_bridge_list_cases_hides_other_users_cases(users: dict[str, UserContext]) -> None:
    bridge = FakeBridge()
    bridge.start(users["u-pm-01"], "CASE-3", "Atlas Components delay on MC-17")
    assert bridge.list_cases(users["u-ro-01"]) == []
    assert [c.case_id for c in bridge.list_cases(users["u-pm-01"])] == ["CASE-3"]
    with pytest.raises(BridgeError, match="viewer"):
        bridge.start(users["u-ro-01"], "CASE-4", "Atlas")


def test_no_change_after_an_executed_step(users: dict[str, UserContext]) -> None:
    pm, fc = users["u-pm-01"], users["u-fc-01"]
    bridge = FakeBridge()
    card = bridge.start(pm, "CASE-6", "Atlas Components delay on MC-17")
    assert isinstance(card, Approval)
    after_pm = bridge.decide(pm, "CASE-6", approve(card, pm))
    assert isinstance(after_pm, Approval)
    done = bridge.decide(fc, "CASE-6", approve(after_pm, fc))
    assert isinstance(done, Done) and any(r.success for r in done.results)
    change = approve(after_pm, fc, "change", change=PlanChange(action_index=3, qty=2500))
    with pytest.raises(BridgeError, match="already executed") as error:
        bridge.decide(fc, "CASE-6", change)
    assert error.value.hint is not None and "Retry" in error.value.hint
    assert bridge.procurement is not None and len(bridge.procurement.created_pos) == 1


def _approved_by_pm_and_fc(
    bridge: FakeBridge, users: dict[str, UserContext], case_id: str
) -> Approval | Retry | Done:
    pm, fc = users["u-pm-01"], users["u-fc-01"]
    card = bridge.start(pm, case_id, "Atlas Components delay on MC-17")
    assert isinstance(card, Approval)
    after_pm = bridge.decide(pm, case_id, approve(card, pm))
    assert isinstance(after_pm, Approval)
    outcome = bridge.decide(fc, case_id, approve(after_pm, fc))
    assert isinstance(outcome, Approval | Retry | Done)
    return outcome


def test_tool_error_gives_retry_and_retry_runs_each_step_once(
    users: dict[str, UserContext],
) -> None:
    pm, fc = users["u-pm-01"], users["u-fc-01"]
    procurement = FakeProcurement()
    procurement.errors = [None, None, ConnectionError("procurement service down")]
    bridge = FakeBridge(procurement=procurement)
    first = _approved_by_pm_and_fc(bridge, users, "CASE-R1")
    assert isinstance(first, Retry)  # not Done(failed): the approval is kept
    assert first.error is not None and "step 2" in first.error and "ConnectionError" in first.error
    assert first.approved_by == ["u-pm-01", "u-fc-01"]
    assert len(procurement.executed) == 2  # the two transfers ran, the expedite did not
    assert bridge.get_pending(pm, "CASE-R1") == first
    again = ApprovalDecision(
        decision="approve", user_id=fc.user_id, role=fc.role, payload_hash=first.card.payload_hash
    )
    with pytest.raises(BridgeError, match="waits for execution"):  # approve again? no: retry()
        bridge.decide(fc, "CASE-R1", again)
    done = bridge.retry(fc, "CASE-R1")
    assert isinstance(done, Done) and done.status == "executed"
    assert [r.already_executed for r in done.results] == [True, True, False, False]
    assert len(procurement.created_pos) == 1
    with pytest.raises(BridgeError, match="not waiting for a retry"):
        bridge.retry(fc, "CASE-R1")


def test_two_retries_in_a_row_still_execute_each_step_once(
    users: dict[str, UserContext],
) -> None:
    procurement = FakeProcurement()
    down = ConnectionError("procurement service down")
    procurement.errors = [None, None, down, None, None, down]  # fails, retry fails again
    bridge = FakeBridge(procurement=procurement)
    first = _approved_by_pm_and_fc(bridge, users, "CASE-R2")
    assert isinstance(first, Retry)
    second = bridge.retry(users["u-fc-01"], "CASE-R2")
    assert isinstance(second, Retry)
    third = bridge.retry(users["u-pm-01"], "CASE-R2")
    assert isinstance(third, Done) and third.status == "executed"
    assert len(procurement.executed) == 4  # 4 steps, each written once
    assert len(set(procurement.calls)) == 4 and len(procurement.calls) == 10
    assert len(procurement.created_pos) == 1


def test_a_bug_in_execute_is_not_a_retry(users: dict[str, UserContext]) -> None:
    procurement = FakeProcurement()
    procurement.errors = [TypeError("bug in the adapter")]
    bridge = FakeBridge(procurement=procurement)
    with pytest.raises(BridgeError, match="internal error \\(TypeError\\)") as raised:
        _approved_by_pm_and_fc(bridge, users, "CASE-R3")
    assert isinstance(raised.value.__cause__, TypeError)
    assert bridge.get_pending(users["u-pm-01"], "CASE-R3") is None


def test_bridge_checks_access_before_anything_else(users: dict[str, UserContext]) -> None:
    bridge = FakeBridge()
    pm, analyst, viewer, fc = (users[u] for u in ("u-pm-01", "u-an-01", "u-ro-01", "u-fc-01"))
    card = bridge.start(pm, "CASE-5", "Atlas Components delay on MC-17")
    assert isinstance(card, Approval)
    with pytest.raises(BridgeError, match="not available") as error:
        bridge.explain(analyst, "CASE-5")
    assert error.value.hint is not None
    with pytest.raises(BridgeError, match="not available"):
        bridge.get_pending(viewer, "CASE-5")
    with pytest.raises(BridgeError, match="not available"):
        bridge.answer(viewer, "CASE-5", {"supplier_id": "S001"})
    pending = bridge.get_pending(fc, "CASE-5")  # FC is a case-wide role
    assert isinstance(pending, Approval)
    assert pending.card.payload_hash == card.card.payload_hash
    assert bridge.explain(fc, "CASE-5").case_id == "CASE-5"


# --- FakeExtractModel (for S2) ---------------------------------------------------------------


def test_fake_extract_model_gives_structured_output() -> None:
    model = fake_extract_model(kind="new_incident", supplier_text="Atlas", component_id="MC-17")
    got = model.with_structured_output(ExtractedIncident).invoke("any text")
    assert isinstance(got, ExtractedIncident)
    assert (got.kind, got.supplier_text, got.forbid_po_without_approval) == (
        "new_incident",
        "Atlas",
        True,
    )
    assert len(model.seen) == 1


def test_fakes_import_without_pytest() -> None:
    # The UI imports `from app.fakes import FakeBridge` in a container without dev packages
    # (no pytest), from the repo root only: tests/ is NOT on the path there. literalai (a
    # Chainlit dependency) installs its own top-level `tests` package, so the fakes live in app/.
    code = 'import sys; sys.modules["pytest"] = None; from app.fakes import FakeBridge; print("ok")'
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={**env, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


# --- a card with no required_roles (a change above every approval tier) ----------------------

HUGE = PlanChange(action_index=3, qty=1_000_000)  # EUR 9.8 M: no approval tier fits


def _unapprovable(bridge: FakeBridge, pm: UserContext, case_id: str) -> Approval:
    card = bridge.start(pm, case_id, "Atlas Components delay on MC-17")
    assert isinstance(card, Approval)
    huge = bridge.decide(pm, case_id, approve(card, pm, "change", change=HUGE))
    assert isinstance(huge, Approval) and huge.card.required_roles == []
    assert any(w.check == "approval_tier" and w.severity == "block" for w in huge.card.warnings)
    return huge


def test_bridge_card_without_roles_can_be_rejected_by_the_pm(
    users: dict[str, UserContext],
) -> None:
    pm, bridge = users["u-pm-01"], FakeBridge()
    huge = _unapprovable(bridge, pm, "CASE-NR-REJ")
    done = bridge.decide(pm, "CASE-NR-REJ", approve(huge, pm, "reject"))
    assert isinstance(done, Done) and done.status == "rejected"
    assert bridge.procurement is not None and bridge.procurement.calls == []


def test_bridge_card_without_roles_cannot_be_approved(users: dict[str, UserContext]) -> None:
    pm, bridge = users["u-pm-01"], FakeBridge()
    huge = _unapprovable(bridge, pm, "CASE-NR-OK")
    refused = bridge.decide(pm, "CASE-NR-OK", approve(huge, pm))
    assert isinstance(refused, Approval) and refused.card.error is not None
    assert "cannot be approved" in refused.card.error
    assert "above every approval tier" in refused.card.error
    assert refused.card.approvals_so_far == []


def test_bridge_card_without_roles_can_be_changed_back_by_the_pm(
    users: dict[str, UserContext],
) -> None:
    pm, bridge = users["u-pm-01"], FakeBridge()
    huge = _unapprovable(bridge, pm, "CASE-NR-CHG")
    fixed = PlanChange(action_index=3, qty=2500)
    new = bridge.decide(pm, "CASE-NR-CHG", approve(huge, pm, "change", change=fixed))
    assert isinstance(new, Approval) and new.card.error is None
    assert [r.value for r in new.card.required_roles] == [
        "procurement_manager",
        "finance_controller",
    ]


def test_bridge_only_the_pm_decides_on_a_card_without_roles(
    users: dict[str, UserContext],
) -> None:
    pm, fc, bridge = users["u-pm-01"], users["u-fc-01"], FakeBridge()
    huge = _unapprovable(bridge, pm, "CASE-NR-FC")
    refused = bridge.decide(fc, "CASE-NR-FC", approve(huge, fc, "reject"))
    assert isinstance(refused, Approval) and refused.card.error is not None
    assert "finance_controller cannot decide" in refused.card.error


def test_bridge_refuses_approve_on_a_blocked_card_like_the_graph(
    users: dict[str, UserContext],
) -> None:
    pm, bridge = users["u-pm-01"], FakeBridge()
    card = bridge.start(pm, "CASE-BLK", "Atlas Components delay on MC-17")
    assert isinstance(card, Approval)
    over = PlanChange(action_index=3, qty=4000)  # capacity 3,000: blocked, roles PM + FC
    blocked = bridge.decide(pm, "CASE-BLK", approve(card, pm, "change", change=over))
    assert isinstance(blocked, Approval) and blocked.card.required_roles
    refused = bridge.decide(pm, "CASE-BLK", approve(blocked, pm))
    assert isinstance(refused, Approval) and refused.card.error is not None
    assert "cannot be approved" in refused.card.error and refused.card.approvals_so_far == []


# --- a card that needs only a role no user has (finance_director, EUR 75,000-90,000) ----------

FD_ONLY = PlanChange(action_index=3, qty=8000)  # about EUR 79,378: the finance director tier


def _fd_only(bridge: FakeBridge, pm: UserContext, case_id: str) -> Approval:
    card = bridge.start(pm, case_id, "Atlas Components delay on MC-17")
    assert isinstance(card, Approval)
    fd = bridge.decide(pm, case_id, approve(card, pm, "change", change=FD_ONLY))
    assert isinstance(fd, Approval) and fd.card.payload_hash != card.card.payload_hash
    assert [r.value for r in fd.card.required_roles] == ["finance_director"]
    assert any(w.check == "approver_exists" for w in fd.card.warnings)
    return fd


def test_bridge_card_for_a_missing_role_can_be_rejected_by_the_pm(
    users: dict[str, UserContext],
) -> None:
    pm, bridge = users["u-pm-01"], FakeBridge()
    fd = _fd_only(bridge, pm, "CASE-FD-REJ")
    done = bridge.decide(pm, "CASE-FD-REJ", approve(fd, pm, "reject"))
    assert isinstance(done, Done) and done.status == "rejected"


def test_bridge_card_for_a_missing_role_can_be_changed_back_by_the_pm(
    users: dict[str, UserContext],
) -> None:
    pm, bridge = users["u-pm-01"], FakeBridge()
    fd = _fd_only(bridge, pm, "CASE-FD-CHG")
    back = PlanChange(action_index=3, qty=2500)
    new = bridge.decide(pm, "CASE-FD-CHG", approve(fd, pm, "change", change=back))
    assert isinstance(new, Approval) and new.card.error is None
    assert new.card.payload_hash != fd.card.payload_hash


def test_bridge_card_for_a_missing_role_is_still_not_approvable_or_open_to_the_fc(
    users: dict[str, UserContext],
) -> None:
    pm, fc, bridge = users["u-pm-01"], users["u-fc-01"], FakeBridge()
    fd = _fd_only(bridge, pm, "CASE-FD-NO")
    by_pm = bridge.decide(pm, "CASE-FD-NO", approve(fd, pm))
    assert isinstance(by_pm, Approval) and by_pm.card.error is not None
    assert by_pm.card.approvals_so_far == []
    by_fc = bridge.decide(fc, "CASE-FD-NO", approve(fd, fc, "reject"))
    assert isinstance(by_fc, Approval) and "finance_controller cannot decide" in str(
        by_fc.card.error
    )


def test_bridge_another_user_or_an_analyst_on_a_blocked_card_is_refused(
    users: dict[str, UserContext],
) -> None:
    pm, fc, an = users["u-pm-01"], users["u-fc-01"], users["u-an-01"]
    bridge = FakeBridge()
    huge = _unapprovable(bridge, pm, "CASE-NR-BAD")
    other = approve(huge, pm, "reject").model_copy(update={"user_id": fc.user_id})
    refused = bridge.decide(pm, "CASE-NR-BAD", other)
    assert isinstance(refused, Approval) and "logged-in user" in str(refused.card.error)
    with pytest.raises(BridgeError, match="not available"):
        bridge.decide(an, "CASE-NR-BAD", approve(huge, an, "reject"))


def test_bridge_stale_hash_on_a_blocked_card_is_refused(users: dict[str, UserContext]) -> None:
    pm, bridge = users["u-pm-01"], FakeBridge()
    huge = _unapprovable(bridge, pm, "CASE-NR-OLD")
    stale = approve(huge, pm, "reject").model_copy(update={"payload_hash": "0" * 64})
    refused = bridge.decide(pm, "CASE-NR-OLD", stale)
    assert isinstance(refused, Approval) and "card changed" in str(refused.card.error)
