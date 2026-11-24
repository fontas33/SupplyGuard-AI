"""report + the whole S2 path end to end, through the bridge (what the UI will call)."""

from __future__ import annotations

from decimal import Decimal

from markers import needs_support_data

from app.contracts import Approval, ApprovalDecision, Done, Question
from app.fakes import load_users
from app.graph.bridge import WorkflowBridge
from app.graph.report import PENALTY_NOTE, rejected_options
from app.graph.scope import PENALTY_HIDDEN
from graph.helpers import ATLAS_12, Rig, extract

pytestmark = needs_support_data

USERS = load_users()
PM, FC = USERS["u-pm-01"], USERS["u-fc-01"]
PENALTY = Decimal("424256.43")


def decision(
    card: Approval, kind: str, user_id: str, role: str, **extra: object
) -> ApprovalDecision:
    return ApprovalDecision.model_validate(
        {
            "decision": kind,
            "user_id": user_id,
            "role": role,
            "payload_hash": card.card.payload_hash,
            **extra,
        }
    )


def approve(card: Approval, user_id: str, role: str) -> ApprovalDecision:
    return decision(card, "approve", user_id, role)


def test_end_to_end_atlas_to_executed_and_explained() -> None:
    rig = Rig()
    bridge = WorkflowBridge(rig.build(extract(**ATLAS_12)), rig.store)
    question = bridge.start(PM, "E2E", "Atlas says MC-17 is 12 days late")
    assert isinstance(question, Question)
    assert len(question.clarification.supplier_candidates) == 2  # Components or Logistik
    card = bridge.answer(PM, "E2E", {"supplier_id": "S001"})
    assert isinstance(card, Approval) and card.card.total_cost_eur == Decimal("30378.00")
    card = bridge.decide(PM, "E2E", approve(card, "u-pm-01", "procurement_manager"))
    assert isinstance(card, Approval) and card.card.approvals_so_far == ["u-pm-01"]
    done = bridge.decide(FC, "E2E", approve(card, "u-fc-01", "finance_controller"))
    assert isinstance(done, Done) and done.status == "executed"
    report = done.report
    assert report is not None and report.chosen_option_id == card.card.option_id
    assert report.impact.penalty_exposure_eur == PENALTY  # FC sees it
    assert "Revenue at risk: EUR" in report.summary and PENALTY_NOTE in report.summary
    assert "424,256" not in report.summary  # revenue != penalty: never in the shared text
    assert report.results == done.results and all(r.success for r in report.results)
    assert set(card.card.evidence_ids) <= set(report.evidence_ids)
    assert rig.memory.saved == [
        rig.app.get_state({"configurable": {"thread_id": "E2E"}}).values["report"]
    ]
    assert rig.store.cases["E2E"].status == "executed"
    assert rig.store.audit[-1].event == "case_closed"
    seen_by_pm = bridge.explain(PM, "E2E")
    assert seen_by_pm.status == "executed" and seen_by_pm.waiting_for is None
    nodes = [s.node for s in seen_by_pm.steps]
    for node in ("intake", "clarify", "investigate", "options", "challenge", "approve", "execute"):
        assert node in nodes
    assert nodes[-1] == "report"
    assert PENALTY_HIDDEN in seen_by_pm.text and "Status: executed." in seen_by_pm.text


def test_rejected_case_report_says_why_and_is_not_remembered() -> None:
    rig = Rig()
    bridge = WorkflowBridge(
        rig.build(extract(**{**ATLAS_12, "supplier_text": "Atlas Components"})), rig.store
    )
    card = bridge.start(PM, "REJ", "Atlas Components MC-17 12 days")
    assert isinstance(card, Approval)
    done = bridge.decide(
        PM,
        "REJ",
        decision(card, "reject", "u-pm-01", "procurement_manager", comment="too expensive"),
    )
    assert isinstance(done, Done) and done.status == "rejected" and done.results == []
    assert done.report is not None
    assert done.report.impact.penalty_exposure_eur is None  # PM: hidden in the report too
    assert any("too expensive" in r for r in done.report.rejected[card.card.option_id])
    assert rig.memory.saved == []  # only approved, executed cases go to memory
    assert rig.store.cases["REJ"].status == "rejected"


def test_no_impact_closes_as_failed_without_a_report() -> None:
    rig = Rig()
    bridge = WorkflowBridge(rig.build(extract(**{**ATLAS_12, "supplier_text": "S006"})), rig.store)
    done = bridge.start(PM, "NOPO", "S006 MC-17 12 days")
    assert isinstance(done, Done) and done.status == "failed" and done.report is None
    assert rig.store.cases["NOPO"].status == "failed"
    assert rig.store.audit[-1].event == "case_closed"


def test_rejected_options_lists_the_infeasible_and_the_chosen() -> None:
    from app.fakes import mc17_plan_1

    _, option, _, _ = mc17_plan_1()
    bad = option.model_copy(
        update={"option_id": "plan_x", "feasible": False, "rejected_reasons": ["21-day lead"]}
    )
    out = rejected_options([option, bad], option.option_id, "rejected", "Rejected by PM")
    assert out == {"plan_x": ["21-day lead"], option.option_id: ["Rejected by PM"]}
    assert rejected_options([option, bad], option.option_id, "executed", "ok") == {
        "plan_x": ["21-day lead"]
    }
