"""S5 step 1: follow_up() through the bridge, on the golden MC-17 case (EV-0082..0085).

Read-only (rule 102): no invoke/stream/update_state, no model call, no new checkpoint, the same
card and hash, no case-store write. Access first. The numbers only while the card's plan is
still what the calc gives (before execution, and between the PM's and the FC's approval).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import pytest
from langchain_core.messages import BaseMessage
from markers import needs_support_data

from app.contracts import (
    Approval,
    ApprovalDecision,
    BridgeError,
    Done,
    FollowUpAnswer,
    FollowUpKind,
    Question,
    UserContext,
)
from app.fakes import FakeExtractModel, load_users
from app.graph.bridge import WorkflowBridge
from app.graph.follow_up import DATA_CHANGED
from app.graph.scope import PENALTY_HIDDEN
from graph.helpers import ATLAS_12, Rig, extract, write_like_the_mcp

pytestmark = needs_support_data

USERS = load_users()
PM, FC, AN = USERS["u-pm-01"], USERS["u-fc-01"], USERS["u-an-01"]
TEXT = "Atlas says MC-17 is 12 days late"
CASE = "C-FU-1"
CAP = Decimal("90000")


class NoModel(FakeExtractModel):
    """A model that fails the test if anything calls it."""

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a follow-up called the model")


@dataclass
class Setup:
    rig: Rig
    bridge: WorkflowBridge

    def ask(self, user: UserContext, kind: FollowUpKind, case_id: str = CASE) -> FollowUpAnswer:
        params: dict[str, Any] = {}
        if kind is FollowUpKind.WHY_REJECTED:
            params["supplier"] = "Helios"
        if kind is FollowUpKind.WHAT_IF_CAP:
            params["new_cap_eur"] = CAP
        target = None if kind is FollowUpKind.RESUME_LATEST else case_id
        return self.bridge.follow_up(user, target, kind, **params)


def setup(cases: int = 1) -> Setup:
    """The graph on the fakes; the fake model reads `cases` incidents (one answer each)."""
    rig = Rig()
    answer = extract(**ATLAS_12).messages  # type: ignore[attr-defined]
    rig.build(FakeExtractModel(messages=iter(list(answer) * cases)))
    return Setup(rig, WorkflowBridge(rig.app, rig.store, read=rig.reader()))


def to_card(s: Setup, case_id: str = CASE) -> Approval:
    assert isinstance(s.bridge.start(PM, case_id, TEXT), Question)
    card = s.bridge.answer(PM, case_id, {"supplier_id": "S001"})
    assert isinstance(card, Approval)
    return card


def approve(s: Setup, card: Approval, user: UserContext) -> object:
    decision = ApprovalDecision(
        decision="approve",
        user_id=user.user_id,
        role=user.role,
        payload_hash=card.card.payload_hash,
    )
    return s.bridge.decide(user, card.case_id, decision)


KINDS = list(FollowUpKind)
ON_THE_CASE = [k for k in FollowUpKind if k is not FollowUpKind.RESUME_LATEST]


# --- the answers while the card waits ---------------------------------------------------------


def test_every_follow_up_is_answered_while_the_card_waits_for_the_pm() -> None:
    s = setup()
    to_card(s)
    why = s.ask(PM, FollowUpKind.WHY_REJECTED)
    assert why.status == "answered" and "lead time 21 days" in why.text
    cap = s.ask(PM, FollowUpKind.WHAT_IF_CAP)
    assert cap.status == "answered" and cap.what_if is not None
    assert cap.what_if.plan_changes is False
    protect = s.ask(PM, FollowUpKind.PROTECT_TOP_CUSTOMERS)
    assert protect.status == "answered" and protect.cover is not None
    resume = s.ask(PM, FollowUpKind.RESUME_LATEST)
    assert resume.status == "answered" and resume.case_id == CASE
    assert resume.pending == s.bridge.get_pending(PM, CASE)


def test_between_the_pm_and_the_fc_nothing_is_written_so_the_numbers_stand() -> None:
    """After the PM's approval the card waits for the FC: no action ran, same plan."""
    s = setup()
    card = to_card(s)
    for_fc = approve(s, card, PM)
    assert isinstance(for_fc, Approval) and for_fc.card.approvals_so_far == [PM.user_id]
    for user in (PM, FC):
        assert s.ask(user, FollowUpKind.WHAT_IF_CAP).status == "answered"
        assert s.ask(user, FollowUpKind.PROTECT_TOP_CUSTOMERS).status == "answered"
    assert s.ask(PM, FollowUpKind.RESUME_LATEST).status == "no_case"  # not the PM's turn now
    resume = s.ask(FC, FollowUpKind.RESUME_LATEST)
    assert resume.status == "answered" and resume.pending == s.bridge.get_pending(FC, CASE)
    assert "Approvals so far: u-pm-01; waiting for the finance_controller" in resume.text


def test_after_the_execution_the_numbers_are_data_changed() -> None:
    """Both approved, executed; the tables now hold what the MCP wrote: no numbers. The
    reasons for a rejected supplier still come from the case state."""
    s = setup()
    card = to_card(s)
    for_fc = approve(s, card, PM)
    assert isinstance(for_fc, Approval)
    assert isinstance(approve(s, for_fc, FC), Done)
    write_like_the_mcp(s.rig.procurement, card.card.actions)
    for kind in (FollowUpKind.WHAT_IF_CAP, FollowUpKind.PROTECT_TOP_CUSTOMERS):
        answer = s.ask(PM, kind)
        assert (answer.status, answer.text) == ("data_changed", DATA_CHANGED)
    assert s.ask(PM, FollowUpKind.WHY_REJECTED).status == "answered"
    assert s.ask(PM, FollowUpKind.RESUME_LATEST).status == "no_case"


# --- read only --------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_a_follow_up_writes_nothing_and_calls_no_model(
    kind: FollowUpKind, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = setup()
    to_card(s)
    # A new process on the same checkpoints, with a model that fails if called.
    bridge = WorkflowBridge(
        s.rig.build(NoModel(messages=iter(()))), s.rig.store, read=s.rig.reader()
    )
    calls: list[str] = []

    def spy(name: str) -> Callable[..., Any]:
        def called(*args: Any, **kwargs: Any) -> Any:
            calls.append(name)
            raise AssertionError(f"follow_up called graph.{name}")

        return called

    assert bridge.graph is s.rig.app  # the spies sit on the graph this bridge uses
    for name in ("invoke", "stream", "update_state", "ainvoke", "astream"):
        monkeypatch.setattr(s.rig.app, name, spy(name))
    config = {"configurable": {"thread_id": CASE}}
    history = len(list(s.rig.app.get_state_history(config)))  # type: ignore[arg-type]
    before = bridge.get_pending(PM, CASE)
    rows = (
        dict(s.rig.store.cases),
        list(s.rig.store.approvals),
        list(s.rig.store.audit),
        dict(s.rig.store.cards),
    )

    Setup(s.rig, bridge).ask(PM, kind)

    assert calls == []
    assert len(list(s.rig.app.get_state_history(config))) == history  # type: ignore[arg-type]
    after = bridge.get_pending(PM, CASE)
    assert isinstance(after, Approval) and after == before
    assert rows == (
        dict(s.rig.store.cases),
        list(s.rig.store.approvals),
        list(s.rig.store.audit),
        dict(s.rig.store.cards),
    )


# --- access and visibility --------------------------------------------------------------------


@pytest.mark.parametrize("kind", ON_THE_CASE)
def test_a_user_who_may_not_see_the_case_gets_not_available(kind: FollowUpKind) -> None:
    """The analyst sees only their own cases: the same text as for a case that does not exist."""
    s = setup()
    to_card(s)
    with pytest.raises(BridgeError) as hidden:
        s.ask(AN, kind)
    with pytest.raises(BridgeError) as unknown:
        s.ask(PM, kind, case_id="C-NOPE")
    assert "is not available" in str(hidden.value)
    assert str(hidden.value).replace(CASE, "X") == str(unknown.value).replace("C-NOPE", "X")
    assert s.ask(AN, FollowUpKind.RESUME_LATEST).status == "no_case"


def test_the_penalty_follows_the_finance_scope() -> None:
    s = setup()
    to_card(s)
    assert PENALTY_HIDDEN in s.ask(PM, FollowUpKind.WHAT_IF_CAP).text
    assert "424,256.43" not in s.ask(PM, FollowUpKind.WHAT_IF_CAP).model_dump_json()
    assert "424,256.43" in s.ask(FC, FollowUpKind.WHAT_IF_CAP).text


# --- resume and errors --------------------------------------------------------------------------


def test_two_cases_waiting_for_the_pm_are_listed_never_started() -> None:
    s = setup(cases=2)
    to_card(s, "C-FU-A")
    to_card(s, "C-FU-B")
    cases = len(s.rig.store.cases)
    answer = s.ask(PM, FollowUpKind.RESUME_LATEST)
    assert answer.status == "choose_case"
    assert [c.case_id for c in answer.cases] == ["C-FU-B", "C-FU-A"]
    assert len(s.rig.store.cases) == cases  # no new case


def test_a_case_still_asking_a_question_has_no_plan_to_ask_about() -> None:
    s = setup()
    assert isinstance(s.bridge.start(PM, CASE, TEXT), Question)
    with pytest.raises(BridgeError, match="no plan to ask about"):
        s.ask(PM, FollowUpKind.WHAT_IF_CAP)


def test_a_bridge_without_a_reader_says_so() -> None:
    s = setup()
    to_card(s)
    bare = WorkflowBridge(s.rig.app, s.rig.store)
    with pytest.raises(BridgeError, match="no case reader"):
        bare.follow_up(PM, CASE, FollowUpKind.PROTECT_TOP_CUSTOMERS)


def test_cap_zero_is_refused_before_anything_is_read() -> None:
    s = setup()
    to_card(s)
    with pytest.raises(BridgeError, match="more than EUR 0"):
        s.bridge.follow_up(PM, CASE, FollowUpKind.WHAT_IF_CAP, new_cap_eur=Decimal("0"))
