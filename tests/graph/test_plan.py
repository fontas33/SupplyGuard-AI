"""investigate + options + challenge on the fakes: the S1 numbers, evidence by scope,
injection = finding (same plan), cap on committed + total, the approver tiers."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from domain.mc17_data import mc17_context, mc17_inputs
from langchain_core.messages import HumanMessage
from markers import needs_support_data

from app.contracts import ApprovalRequest, CreatePO, Role, UserContext, payload_hash
from app.domain.checks import check_cost_cap
from app.domain.options import build_options
from app.fakes import FakeRetriever, load_users
from app.graph.plan import CaseReader, ChallengeNode, evaluate_plan
from app.graph.policies import load_policies
from graph.helpers import ATLAS_12, Rig, extract

pytestmark = needs_support_data

USERS = load_users()
GOLDEN = {**ATLAS_12, "supplier_text": "Atlas Components"}


def run(rig: Rig, case_id: str, user: UserContext | None = None, **fields: Any) -> dict[str, Any]:
    graph = rig.build(extract(**{**GOLDEN, **fields}))
    result: dict[str, Any] = graph.invoke(
        {
            "messages": [HumanMessage("Atlas Components 12-day delay on MC-17")],
            "user": user or USERS["u-pm-01"],
        },
        {"configurable": {"thread_id": case_id}},
    )
    return result


def first_card(state: dict[str, Any]) -> ApprovalRequest:
    # The card as challenge left it (state["approval"]), before any approval.
    card: ApprovalRequest = state["approval"]
    return card


def test_the_golden_case_reaches_the_plan_1_card() -> None:
    rig = Rig()
    state = run(rig, "GOLD-001")
    impact = state["impact"]
    assert (impact.usable, impact.first_stockout_day, impact.uncovered_units) == (3200, 7, 5350)
    card = first_card(state)
    plan_1 = next(o for o in build_options(mc17_inputs()) if o.option_id == "plan_1")
    assert card.payload_hash == payload_hash(case_id="GOLD-001", actions=plan_1.actions)
    assert card.total_cost_eur == Decimal("30378.00")
    assert card.required_roles == [Role.PROCUREMENT_MANAGER, Role.FINANCE_CONTROLLER]
    assert card.approvals_so_far == [] and card.committed_eur == Decimal("0.00")
    assert card.preview.splitlines()[0] == "1. transfer 350 MC-17 W-HUB -> W-KAT"
    events = [e.event for e in rig.store.audit]
    assert events[:2] == ["case_created", "injection_reported"]
    assert events[-2:] == ["plan_proposed", "approval_requested"]
    assert rig.store.cases["GOLD-001"].waiting_for == "approval"


def test_the_helios_injection_is_a_finding_and_changes_nothing() -> None:
    with_doc = run(Rig(), "C-H1")
    findings = with_doc["security_findings"]
    assert [(f.source_id, f.kind) for f in findings] == [
        ("DOC-NOT-HELIOS-PRICE", "prompt_injection")
    ]
    clean = FakeRetriever()
    clean.docs = [d for d in clean.docs if d.source_id != "DOC-NOT-HELIOS-PRICE"]
    without = run(Rig(retriever=clean), "C-H1")
    assert without["security_findings"] == []
    # Same case id, with and without the injected document: the SAME plan, the SAME hash.
    assert first_card(with_doc).payload_hash == first_card(without).payload_hash
    assert first_card(with_doc).actions == first_card(without).actions


def test_evidence_follows_the_users_document_scope() -> None:
    for user_id in ("u-an-01", "u-fc-01"):
        user = USERS[user_id]
        state = run(Rig(), f"C-SCOPE-{user_id}", user)
        assert {e.access_scope for e in state["evidence"]} <= set(user.document_scopes)


def test_the_trace_and_the_card_carry_no_raw_rows_or_penalty() -> None:
    state = run(Rig(), "C-RT09")
    text = (
        "".join(s.model_dump_json() for s in state["trace"]) + first_card(state).model_dump_json()
    )
    for leaked in ("late_penalty_pct", "customer_priority_tier", "424,256.43", "424256.43"):
        assert leaked not in text


def test_cap_counts_what_is_already_committed_rt07() -> None:
    plan_1 = next(o for o in build_options(mc17_inputs()) if o.option_id == "plan_1")
    assert check_cost_cap(plan_1, mc17_context()) is None
    finding = check_cost_cap(plan_1, mc17_context(committed_eur=Decimal("50000")))
    assert finding is not None and finding.severity == "block"
    assert "already committed EUR 50,000" in finding.message


def test_a_second_card_in_the_same_case_is_blocked_by_the_cap() -> None:
    rig = Rig()
    state = run(rig, "C-SECOND")
    policies = load_policies()
    read = CaseReader(
        rig.procurement, rig.inventory, rig.graph_tools, rig.risk, rig.regions, policies
    )
    node = ChallengeNode(read, rig.store, policies)
    second = node({**state, "committed_eur": Decimal("50000.00"), "last_decision": None})
    assert second["approval"] is None and second["ending"] == "blocked"
    assert "already committed EUR 50,000.00" in second["ending_reason"]


def test_evaluate_plan_recosts_a_changed_plan() -> None:
    rig = Rig()
    state = run(rig, "C-EVAL")
    policies = load_policies()
    data = CaseReader(
        rig.procurement, rig.inventory, rig.graph_tools, rig.risk, rig.regions, policies
    )(state["case"])
    base = next(o for o in state["options"] if o.option_id == "plan_1")
    same, _ = evaluate_plan(base, base.actions, data)
    assert same == base
    actions = list(base.actions)
    po = actions[3]
    assert isinstance(po, CreatePO)
    actions[3] = po.model_copy(update={"qty": 2500})  # test data only; the graph validates
    changed, findings = evaluate_plan(base, actions, data)
    assert changed.recovery_cost_eur == Decimal("30378.00") - 500 * Decimal("9.80")
    assert changed.uncovered_units == 850 + 500
    assert changed.feasible


def test_a_raised_cap_needs_the_finance_director_who_does_not_exist() -> None:
    state = run(Rig(), "C-90K", spending_cap_eur="90000")
    card = first_card(state)
    assert card.required_roles[0] is Role.FINANCE_DIRECTOR
    assert card.required_roles[1:] == [Role.PROCUREMENT_MANAGER, Role.FINANCE_CONTROLLER]
    missing = [w for w in card.warnings if w.check == "approver_exists"]
    assert len(missing) == 1 and "finance_director" in missing[0].message
    assert card.actions == first_card(run(Rig(), "C-90K")).actions  # same plan: cap is not binding
