"""WorkflowBridge = the same answers as FakeBridge (what the Interface built on since S1).

The scenario tests run on BOTH bridges (parametrize); the rest checks what only the real
graph has: restart inside execute, the explanation text, the scope filter in explain.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from markers import needs_support_data
from pydantic import ValidationError

from app.contracts import (
    ActionResult,
    Approval,
    ApprovalDecision,
    BridgeError,
    Done,
    FollowUpKind,
    Impact,
    PlanChange,
    ProcurementAction,
    Question,
    Retry,
    UserContext,
    WorkflowBridgeProtocol,
)
from app.fakes import FakeBridge, FakeCaseStore, FakeExtractModel, FakeProcurement, load_users
from app.graph.bridge import WorkflowBridge
from app.graph.errors import execution_status, refusal_reason
from app.graph.plan import action_line
from app.graph.scope import PENALTY_HIDDEN
from graph.helpers import ATLAS_12, Rig, extract

pytestmark = needs_support_data

USERS = load_users()
PM, FC, AN, RO = USERS["u-pm-01"], USERS["u-fc-01"], USERS["u-an-01"], USERS["u-ro-01"]
TEXT = "Atlas says MC-17 is 12 days late"
PENALTY = Decimal("424256.43")


@dataclass
class Setup:
    bridge: WorkflowBridgeProtocol
    procurement: FakeProcurement
    store: FakeCaseStore
    rig: Rig | None = None  # only for the real graph


def fake_bridge(errors: list[Exception | None]) -> Setup:
    procurement = FakeProcurement(errors=errors)
    bridge = FakeBridge(procurement=procurement)
    return Setup(bridge, procurement, bridge.store)


def real_bridge(errors: list[Exception | None]) -> Setup:
    rig = Rig()
    rig.procurement.errors = errors
    rig.build(extract(**ATLAS_12))
    return Setup(WorkflowBridge(rig.app, rig.store), rig.procurement, rig.store, rig)


BRIDGES = pytest.mark.parametrize("make", [fake_bridge, real_bridge], ids=["fake", "graph"])
Make = Callable[[list[Exception | None]], Setup]


def decision(card: Approval, user: UserContext, kind: str = "approve") -> ApprovalDecision:
    return ApprovalDecision.model_validate(
        {
            "decision": kind,
            "user_id": user.user_id,
            "role": user.role.value,
            "payload_hash": card.card.payload_hash,
        }
    )


def qty_change(card: Approval, qty: int) -> ApprovalDecision:
    """The PM's "Request change": qty of the purchase order (action 3 of plan 1)."""
    return ApprovalDecision(
        decision="change",
        user_id=PM.user_id,
        role=PM.role,
        payload_hash=card.card.payload_hash,
        change=PlanChange(action_index=3, qty=qty),
    )


def to_card(s: Setup, case_id: str) -> Approval:
    question = s.bridge.start(PM, case_id, TEXT)
    assert isinstance(question, Question)
    assert "S001" in {c.supplier_id for c in question.clarification.supplier_candidates}
    card = s.bridge.answer(PM, case_id, {"supplier_id": "S001"})
    assert isinstance(card, Approval)
    return card


@BRIDGES
def test_atlas_question_pm_card_fc_card_executed(make: Make) -> None:
    s = make([])
    card = to_card(s, "B-1")
    assert card.card.total_cost_eur == Decimal("30378.00")
    assert [r.value for r in card.card.required_roles] == [
        "procurement_manager",
        "finance_controller",
    ]
    assert card.impact.penalty_exposure_eur is None  # PM: no finance-confidential
    wrong = s.bridge.decide(FC, "B-1", decision(card, FC))  # FC before PM
    assert isinstance(wrong, Approval) and wrong.card.error is not None
    assert "procurement_manager" in wrong.card.error
    after_pm = s.bridge.decide(PM, "B-1", decision(card, PM))
    assert isinstance(after_pm, Approval) and after_pm.card.approvals_so_far == ["u-pm-01"]
    assert after_pm.card.payload_hash == card.card.payload_hash  # same hash for both roles
    seen_by_fc = s.bridge.get_pending(FC, "B-1")
    assert isinstance(seen_by_fc, Approval)
    assert seen_by_fc.impact.penalty_exposure_eur == PENALTY  # FC has the scope
    done = s.bridge.decide(FC, "B-1", decision(after_pm, FC))
    assert isinstance(done, Done) and done.status == "executed"
    assert all(r.success for r in done.results) and len(done.results) == len(card.card.actions)
    assert s.bridge.get_pending(PM, "B-1") is None
    assert s.bridge.explain(PM, "B-1").status == "executed"
    with pytest.raises(BridgeError):
        s.bridge.retry(PM, "B-1")
    with pytest.raises(BridgeError):
        s.bridge.decide(PM, "B-1", decision(card, PM))


@BRIDGES
def test_access_rules_come_first(make: Make) -> None:
    s = make([])
    with pytest.raises(BridgeError, match="viewer"):
        s.bridge.start(RO, "B-RO", TEXT)
    to_card(s, "B-2")
    with pytest.raises(BridgeError, match="not available"):
        s.bridge.start(PM, "B-2", TEXT)
    for call in (
        lambda: s.bridge.get_pending(AN, "B-2"),
        lambda: s.bridge.explain(AN, "B-2"),
        lambda: s.bridge.retry(AN, "B-2"),
    ):
        with pytest.raises(BridgeError, match="not available"):
            call()
    assert [c.case_id for c in s.bridge.list_cases(PM)] == ["B-2"]
    assert s.bridge.list_cases(AN) == []


def error_text(call: Callable[[], object]) -> str:
    with pytest.raises(BridgeError) as raised:
        call()
    return str(raised.value)


METHODS = ["answer", "decide", "retry", "get_pending", "explain"]


@BRIDGES
@pytest.mark.parametrize("method", METHODS)
def test_unknown_and_hidden_case_give_the_same_text(make: Make, method: str) -> None:
    """A user without access cannot tell which case ids exist (Anthi's review, PR #15)."""
    s = make([])
    card = to_card(s, "B-HIDDEN")  # created by the PM: the analyst may not see it
    calls: dict[str, Callable[[str], object]] = {
        "answer": lambda cid: s.bridge.answer(AN, cid, {"supplier_id": "S001"}),
        "decide": lambda cid: s.bridge.decide(AN, cid, decision(card, AN)),
        "retry": lambda cid: s.bridge.retry(AN, cid),
        "get_pending": lambda cid: s.bridge.get_pending(AN, cid),
        "explain": lambda cid: s.bridge.explain(AN, cid),
    }
    call = calls[method]
    hidden = error_text(lambda: call("B-HIDDEN"))
    unknown = error_text(lambda: call("B-NOWHERE"))
    assert hidden.replace("B-HIDDEN", "<id>") == unknown.replace("B-NOWHERE", "<id>")
    assert "role" not in hidden and "exist" not in hidden and "visible" not in hidden


@BRIDGES
def test_start_on_a_used_id_says_the_same_as_a_hidden_case(make: Make) -> None:
    s = make([])
    to_card(s, "B-USED")
    used = error_text(lambda: s.bridge.start(AN, "B-USED", TEXT))
    hidden = error_text(lambda: s.bridge.get_pending(AN, "B-USED"))
    assert used == hidden == error_text(lambda: s.bridge.explain(AN, "B-USED"))


@BRIDGES
def test_tool_error_is_a_retry_and_change_is_refused(make: Make) -> None:
    s = make([None, OSError("ERP timeout")])
    card = to_card(s, "B-3")
    after_pm = s.bridge.decide(PM, "B-3", decision(card, PM))
    assert isinstance(after_pm, Approval)
    retry = s.bridge.decide(FC, "B-3", decision(after_pm, FC))
    assert isinstance(retry, Retry) and retry.error is not None and "ERP timeout" in retry.error
    assert retry.approved_by == ["u-pm-01", "u-fc-01"]
    assert retry.card.payload_hash == card.card.payload_hash
    with pytest.raises(BridgeError, match="retry"):
        s.bridge.decide(PM, "B-3", decision(card, PM, "reject"))
    done = s.bridge.retry(PM, "B-3")
    assert isinstance(done, Done) and done.status == "executed"
    assert len(s.procurement.executed) == len(card.card.actions)  # nothing ran twice


@BRIDGES
def test_change_qty_4000_is_checked_again(make: Make) -> None:
    """S004 can make 3,000: qty 4,000 is costed again and blocked, in BOTH bridges."""
    s = make([])
    card = to_card(s, "B-CHG")
    change = qty_change(card, 4000)
    changed = s.bridge.decide(PM, "B-CHG", change)
    assert isinstance(changed, Approval)
    assert changed.card.total_cost_eur == Decimal("40178.00")  # not the old 30,378
    assert changed.card.error is not None and "blocked" in changed.card.error
    assert changed.card.payload_hash != card.card.payload_hash
    assert changed.card.approvals_so_far == []


def unapprovable(s: Setup, case_id: str, qty: int) -> Approval:
    """A card nobody can approve: qty 8,000 needs only finance_director (no such user);
    qty 1,000,000 is above every approval tier (no roles at all)."""
    card = to_card(s, case_id)
    stuck = s.bridge.decide(PM, case_id, qty_change(card, qty))
    assert isinstance(stuck, Approval) and stuck.card.payload_hash != card.card.payload_hash
    return stuck


@BRIDGES
@pytest.mark.parametrize(
    ("qty", "roles"), [(8000, ["finance_director"]), (1_000_000, [])], ids=["fd-only", "no-tier"]
)
def test_the_pm_can_reject_a_card_nobody_can_approve(
    make: Make, qty: int, roles: list[str]
) -> None:
    s = make([])
    stuck = unapprovable(s, "B-NOAPP-REJ", qty)
    assert [r.value for r in stuck.card.required_roles] == roles
    done = s.bridge.decide(PM, "B-NOAPP-REJ", decision(stuck, PM, "reject"))
    assert isinstance(done, Done) and done.status == "rejected"
    assert not s.procurement.executed


@BRIDGES
@pytest.mark.parametrize("qty", [8000, 1_000_000], ids=["fd-only", "no-tier"])
def test_resume_finds_a_card_nobody_can_approve_for_the_pm(make: Make, qty: int) -> None:
    """Review #27: since #25 the PM decides on such a card (card_deciders), so it waits for
    the PM: RESUME_LATEST lists it. Nobody else is waited for."""
    s = make([])
    stuck = unapprovable(s, "B-NOAPP-RES", qty)
    resume = s.bridge.follow_up(PM, None, FollowUpKind.RESUME_LATEST)
    assert (resume.status, resume.case_id) == ("answered", "B-NOAPP-RES")
    assert resume.pending == stuck
    assert s.bridge.follow_up(FC, None, FollowUpKind.RESUME_LATEST).status == "no_case"


@BRIDGES
def test_resume_text_says_nobody_can_approve_not_waiting_for_the_nobody(make: Make) -> None:
    """Antonia, #27: a card above every tier (qty 1,000,000, no roles) has no approver; the
    text names who decides instead (card_deciders), never 'waiting for the nobody'."""
    s = make([])
    unapprovable(s, "B-NOAPP-TXT", 1_000_000)
    text = s.bridge.follow_up(PM, None, FollowUpKind.RESUME_LATEST).text
    assert (
        "nobody can approve this plan; waiting for the procurement_manager to reject or "
        "change it." in text
    )
    assert "the nobody" not in text


@BRIDGES
@pytest.mark.parametrize(
    ("total", "roles"),
    [
        ("25000.00", ["procurement_manager"]),
        ("25000.01", ["procurement_manager", "finance_controller"]),
        ("75000.00", ["procurement_manager", "finance_controller"]),
        ("75000.01", ["finance_director"]),
        ("90000.00", ["finance_director"]),
        ("90000.01", []),
    ],
)
def test_a_change_to_a_tier_boundary_gets_the_right_roles_and_the_pm_can_reject(
    make: Make, total: str, roles: list[str]
) -> None:
    """The other actions cost EUR 978.00, so qty 1 at (total - 978) hits the boundary exactly."""
    s = make([])
    card = to_card(s, "B-TIER")
    price = Decimal(total) - Decimal("978.00")
    change = ApprovalDecision(
        decision="change",
        user_id=PM.user_id,
        role=PM.role,
        payload_hash=card.card.payload_hash,
        change=PlanChange(action_index=3, qty=1, unit_price_eur=price),
    )
    changed = s.bridge.decide(PM, "B-TIER", change)
    assert isinstance(changed, Approval)
    assert changed.card.total_cost_eur == Decimal(total)
    assert [r.value for r in changed.card.required_roles] == roles
    done = s.bridge.decide(PM, "B-TIER", decision(changed, PM, "reject"))
    assert isinstance(done, Done) and done.status == "rejected"


@BRIDGES
def test_a_card_with_only_a_capacity_block_cannot_be_approved_but_its_roles_can_reject(
    make: Make,
) -> None:
    """qty 4,000 > capacity 3,000: roles stay PM + FC (both have a user); the block stops it."""
    s = make([])
    card = to_card(s, "B-CAP")
    blocked = s.bridge.decide(PM, "B-CAP", qty_change(card, 4000))
    assert isinstance(blocked, Approval)
    assert [w.check for w in blocked.card.warnings if w.severity == "block"] == ["capacity"]
    assert [r.value for r in blocked.card.required_roles] == [
        "procurement_manager",
        "finance_controller",
    ]
    refused = s.bridge.decide(PM, "B-CAP", decision(blocked, PM))
    assert isinstance(refused, Approval) and "cannot be approved" in str(refused.card.error)
    assert refused.card.approvals_so_far == []
    done = s.bridge.decide(FC, "B-CAP", decision(blocked, FC, "reject"))
    assert isinstance(done, Done) and done.status == "rejected"
    assert not s.procurement.executed


@BRIDGES
@pytest.mark.parametrize("qty", [8000, 1_000_000], ids=["fd-only", "no-tier"])
def test_the_pm_can_change_a_card_nobody_can_approve_back(make: Make, qty: int) -> None:
    s = make([])
    stuck = unapprovable(s, "B-NOAPP-CHG", qty)
    back = qty_change(stuck, 2500)
    new = s.bridge.decide(PM, "B-NOAPP-CHG", back)
    assert isinstance(new, Approval) and new.card.error is None
    assert new.card.payload_hash != stuck.card.payload_hash
    assert [r.value for r in new.card.required_roles] == [
        "procurement_manager",
        "finance_controller",
    ]


@BRIDGES
@pytest.mark.parametrize("qty", [8000, 1_000_000], ids=["fd-only", "no-tier"])
def test_a_card_nobody_can_approve_stays_unapprovable_and_closed_to_the_fc(
    make: Make, qty: int
) -> None:
    s = make([])
    stuck = unapprovable(s, "B-NOAPP-NO", qty)
    by_pm = s.bridge.decide(PM, "B-NOAPP-NO", decision(stuck, PM))
    assert isinstance(by_pm, Approval) and by_pm.card.error is not None
    assert by_pm.card.approvals_so_far == []
    by_fc = s.bridge.decide(FC, "B-NOAPP-NO", decision(stuck, FC, "reject"))
    assert isinstance(by_fc, Approval) and "finance_controller cannot decide" in str(
        by_fc.card.error
    )
    assert not s.procurement.executed


@BRIDGES
@pytest.mark.parametrize(("fee", "blocked"), [("10", True), ("6", False)])
def test_change_of_expedite_fee_is_checked_against_the_contract(
    make: Make, fee: str, blocked: bool
) -> None:
    """PRO-02 (Thomas' review): 10% per the e-mail blocks, 6% per the contract passes."""
    s = make([])
    card = to_card(s, "B-FEE")
    change = ApprovalDecision(
        decision="change",
        user_id=PM.user_id,
        role=PM.role,
        payload_hash=card.card.payload_hash,
        change=PlanChange(action_index=2, fee_pct=Decimal(fee)),  # 2 = expedite PO-2026-9002
    )
    changed = s.bridge.decide(PM, "B-FEE", change)
    assert isinstance(changed, Approval)
    conflicts = [w for w in changed.card.warnings if w.check == "expedite_fee_conflict"]
    if blocked:
        assert changed.card.total_cost_eur == Decimal("30966.00")  # 30,378 - 882 + 1,470
        assert [w.severity for w in conflicts] == ["block"]
        assert "DOC-CON-S004-v1" in conflicts[0].evidence_ids
        assert changed.card.error is not None and "PRO-02" in changed.card.error
    else:
        assert conflicts == [] and changed.card.error is None
        assert changed.card.total_cost_eur == Decimal("30378.00")


def test_change_gives_the_same_card_in_both_bridges() -> None:
    fake, real = fake_bridge([]), real_bridge([])
    cards = []
    for s in (fake, real):
        card = to_card(s, "B-PAR")
        change = qty_change(card, 4000)
        changed = s.bridge.decide(PM, "B-PAR", change)
        assert isinstance(changed, Approval)
        cards.append(changed.card)
    a, b = cards
    assert a.payload_hash == b.payload_hash
    assert a.total_cost_eur == b.total_cost_eur
    assert a.error == b.error
    assert [(w.check, w.severity) for w in a.warnings] == [
        (w.check, w.severity) for w in b.warnings
    ]


def test_both_bridges_build_the_same_card() -> None:
    fake, real = fake_bridge([]), real_bridge([])
    a, b = to_card(fake, "B-SAME"), to_card(real, "B-SAME")
    assert a.card.payload_hash == b.card.payload_hash
    assert a.card.actions == b.card.actions
    assert a.option.option_id == b.option.option_id


def test_empty_answer_is_refused_before_the_graph() -> None:
    s = real_bridge([])
    s.bridge.start(PM, "B-EMPTY", TEXT)
    with pytest.raises(BridgeError, match="empty"):
        s.bridge.answer(PM, "B-EMPTY", {})


def test_app_died_inside_execute_is_a_retry_without_error() -> None:
    """EV-0088. A real kill runs no bridge code: the run stops OUTSIDE the bridge, then a NEW
    bridge (a new process) reads the checkpoint. That is a Retry without an error."""
    s = real_bridge([RuntimeError("process killed")])
    card = to_card(s, "B-DIED")
    after_pm = s.bridge.decide(PM, "B-DIED", decision(card, PM))
    assert isinstance(after_pm, Approval)
    assert s.rig is not None
    config: RunnableConfig = {"configurable": {"thread_id": "B-DIED"}}
    answer = {
        "login": FC.model_dump(mode="json"),
        "decision": decision(after_pm, FC).model_dump(mode="json"),
    }
    with pytest.raises(RuntimeError):  # the process "dies" inside execute
        s.rig.app.invoke(Command(resume=answer), config)
    restarted = WorkflowBridge(s.rig.app, s.rig.store)
    pending = restarted.get_pending(PM, "B-DIED")
    assert isinstance(pending, Retry) and pending.error is None
    done = restarted.retry(PM, "B-DIED")
    assert isinstance(done, Done) and done.status == "executed"


@BRIDGES
def test_a_bug_inside_execute_is_failed_not_retry(make: Make) -> None:
    s = make([TypeError("unsupported operand")])  # a bug, not a tool error
    card = to_card(s, "B-BUG")
    after_pm = s.bridge.decide(PM, "B-BUG", decision(card, PM))
    assert isinstance(after_pm, Approval)
    with pytest.raises(BridgeError, match="internal error \\(TypeError\\)") as raised:
        s.bridge.decide(FC, "B-BUG", decision(after_pm, FC))
    assert isinstance(raised.value.__cause__, TypeError)
    assert "unsupported operand" not in str(raised.value)  # the type only, never the text
    assert s.bridge.get_pending(PM, "B-BUG") is None
    explained = s.bridge.explain(PM, "B-BUG")
    assert explained.status == "failed"
    assert "internal error: TypeError" in explained.text
    with pytest.raises(BridgeError, match="not waiting for a retry"):
        s.bridge.retry(PM, "B-BUG")
    assert s.store.cases["B-BUG"].status == "failed"
    last = s.store.audit[-1]
    assert last.event == "action_failed" and "TypeError" in last.detail
    assert last.payload_hash == after_pm.card.payload_hash
    assert s.procurement.executed == {}  # nothing ran


def test_explain_shows_counts_never_secrets() -> None:
    s = real_bridge([])
    to_card(s, "B-EXP")
    assert s.rig is not None
    values = s.rig.app.get_state({"configurable": {"thread_id": "B-EXP"}}).values
    findings = values["security_findings"]
    assert findings  # the Helios document
    for user, hidden in ((PM, True), (FC, False)):
        text = s.bridge.explain(user, "B-EXP").text
        assert f"Security: {len(findings)} finding(s)" in text
        assert all(f.excerpt not in text for f in findings)  # never quoted
        assert (PENALTY_HIDDEN in text) is hidden
        assert "424,256" not in text and "424256" not in text
        assert "Now waiting for: approval." in text


def test_out_of_scope_is_done_refused() -> None:
    rig = Rig()
    rig.build(extract(kind="out_of_scope"))
    done = WorkflowBridge(rig.app, rig.store).start(PM, "B-OUT", "write me a poem")
    assert isinstance(done, Done) and done.status == "refused"


def test_penalty_is_required_but_may_be_hidden() -> None:
    """Contract change S2 step 6: Money | None with NO default (a calc that forgets it fails)."""
    s = real_bridge([])
    card = to_card(s, "B-PEN")
    data = card.impact.model_dump()
    data.pop("penalty_exposure_eur")
    with pytest.raises(ValidationError, match="penalty_exposure_eur"):
        Impact.model_validate(data)
    assert (
        Impact.model_validate({**data, "penalty_exposure_eur": None}).penalty_exposure_eur is None
    )


@BRIDGES
def test_every_card_shown_is_stored_for_the_procurement_mcp(make: Make) -> None:
    """S3b: the procurement MCP executes only a STORED card. The first card is stored when it
    is shown; a change stores the NEW card (new hash) and keeps the old one; the PM's approval
    shows the same card again to the FC (same hash): nothing new is stored."""
    s = make([])
    card = to_card(s, "B-SAVE")
    assert list(s.store.cards) == [card.card.payload_hash]
    assert s.store.cards[card.card.payload_hash].actions == card.card.actions
    changed = s.bridge.decide(PM, "B-SAVE", qty_change(card, 2800))
    assert isinstance(changed, Approval) and changed.card.error is None
    hashes = [card.card.payload_hash, changed.card.payload_hash]
    assert list(s.store.cards) == hashes and hashes[0] != hashes[1]
    after_pm = s.bridge.decide(PM, "B-SAVE", decision(changed, PM))
    assert isinstance(after_pm, Approval) and after_pm.card.approvals_so_far == ["u-pm-01"]
    assert list(s.store.cards) == hashes  # same hash for the FC: nothing new


@BRIDGES
def test_a_refusal_is_done_failed_in_both_bridges(make: Make) -> None:
    """S3b choice A: the procurement system refuses a step -> Done(failed) with ONE text
    (refusal_reason) in both bridges, never a Retry card."""
    s = make([])
    real = s.procurement.execute

    def refuse(action: ProcurementAction, **kw: Any) -> ActionResult:
        if kw["idempotency_key"].endswith(":0"):
            return ActionResult(
                op=action.op, idempotency_key=kw["idempotency_key"], success=False, message="no"
            )
        return real(action, **kw)

    s.procurement.execute = refuse  # type: ignore[method-assign]
    card = to_card(s, "B-REF")
    after_pm = s.bridge.decide(PM, "B-REF", decision(card, PM))
    assert isinstance(after_pm, Approval)
    done = s.bridge.decide(FC, "B-REF", decision(after_pm, FC))
    assert isinstance(done, Done) and done.status == "failed"
    assert done.message.startswith(refusal_reason(0, card.card.actions[0].op, "no"))
    assert "Executed: none." in done.message
    assert s.bridge.get_pending(PM, "B-REF") is None  # nothing to retry
    assert s.store.cases["B-REF"].status == "failed"


@BRIDGES
def test_a_partial_execution_then_a_refusal_says_what_ran(make: Make) -> None:
    """Review PR #19 (Interface): step 1 executed, step 2 refused by the procurement MCP ->
    Done(failed), and the message, the report and explain name each step: executed (with its
    idempotency key) or not executed (refused: the server's reason / not sent)."""
    s = make([])
    real = s.procurement.execute

    def refuse_step_2(action: ProcurementAction, **kw: Any) -> ActionResult:
        if kw["idempotency_key"].endswith(":1"):
            return ActionResult(
                op=action.op,
                idempotency_key=kw["idempotency_key"],
                success=False,
                message="stock at W-HUB is 0, the transfer needs 450",
            )
        return real(action, **kw)

    s.procurement.execute = refuse_step_2  # type: ignore[method-assign]
    card = to_card(s, "B-PART")
    actions = card.card.actions
    assert len(actions) >= 3  # step 3+ must show as "not sent"
    after_pm = s.bridge.decide(PM, "B-PART", decision(card, PM))
    assert isinstance(after_pm, Approval)
    done = s.bridge.decide(FC, "B-PART", decision(after_pm, FC))

    assert isinstance(done, Done) and done.status == "failed"
    first = done.results[0]
    assert first.success and first.idempotency_key.endswith(":0")
    executed = f"Executed: {action_line(0, actions[0])} (key {first.idempotency_key})."
    refused = f"{action_line(1, actions[1])} (refused: stock at W-HUB is 0, the transfer needs 450)"
    assert executed in done.message
    assert f"Not executed: {refused}; {action_line(2, actions[2])} (not sent)" in done.message
    assert done.message.endswith(
        execution_status([action_line(n, a) for n, a in enumerate(actions)], done.results)
    )
    assert executed in s.bridge.explain(PM, "B-PART").text
    assert refused in s.bridge.explain(PM, "B-PART").text
    if done.report is not None:  # the graph's report; the fake bridge has none
        assert executed in done.report.summary
        assert f"Executed actions: 1 of {len(actions)}." in done.report.summary
    assert s.bridge.get_pending(PM, "B-PART") is None  # no Retry after a refusal


def test_execution_status_text() -> None:
    def result(key: str, **kw: Any) -> ActionResult:
        fields = {"success": True, "message": "ok", **kw}
        return ActionResult.model_validate(
            {"op": "request_stock_transfer", "idempotency_key": key, **fields}
        )

    ok, again = result("C:h:0"), result("C:h:1", already_executed=True)
    no = result("C:h:2", success=False, message="cap")
    assert execution_status(["1. a", "2. b", "3. c", "4. d"], [ok, again, no]) == (
        "Executed: 1. a (key C:h:0); 2. b (key C:h:1, before a restart). "
        "Not executed: 3. c (refused: cap); 4. d (not sent)."
    )
    assert execution_status(["1. a"], [ok]) == "Executed: 1. a (key C:h:0). Not executed: none."


def test_a_bug_in_intake_fails_without_a_store_traceback(caplog: pytest.LogCaptureFixture) -> None:
    """Cut before investigate (intake's LLM call failed, as in the S5 eval run): the CaseStore
    never had the case, so _mark_failed logs one warning, not a store traceback."""
    rig = Rig()
    model = FakeExtractModel(messages=iter([]), errors=[RuntimeError("Connection error.")])
    bridge = WorkflowBridge(rig.build(model), rig.store)
    with pytest.raises(BridgeError, match="internal error \\(RuntimeError\\)"):
        bridge.start(PM, "B-INTAKE", TEXT)
    assert bridge.explain(PM, "B-INTAKE").status == "failed"
    assert "B-INTAKE" not in rig.store.cases
    assert "failed before it reached the CaseStore" in caplog.text
    assert "could not be marked failed" not in caplog.text
    assert "create_case first" not in caplog.text
