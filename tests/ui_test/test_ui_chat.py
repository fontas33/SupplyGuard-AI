"""Chat flow of the Interface on the FakeBridge (no LangGraph, no database)."""

import asyncio
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

from app.contracts import Approval, ClarificationRequest, Question, Role, UserContext
from app.fakes import FakeBridge, FakeProcurement, load_users
from app.ui import main
from app.ui.bridge import WorkflowUnavailable

USERS = load_users()
PM, FC, IC = USERS["u-pm-01"], USERS["u-fc-01"], USERS["u-ic-01"]
INCIDENT = "Supplier Atlas Components announced a 12-day delay for MC-17"


class FakeUserSession(dict[str, object]):
    def set(self, key: str, value: object) -> None:
        self[key] = value


class Chat:
    """One chat session on a bridge (FakeBridge unless given): the messages and buttons sent."""

    def __init__(self, bridge: Any = None) -> None:
        self.session = FakeUserSession()
        self.sent: list[dict[str, Any]] = []
        self.handles: list[Mock] = []  # the Message objects, same order as sent
        self.user: UserContext = PM
        self.bridge: Any = bridge if bridge is not None else FakeBridge()

    def message(self, **kwargs: Any) -> Mock:
        self.sent.append(kwargs)
        self.handles.append(Mock(send=AsyncMock(), remove=AsyncMock()))
        return self.handles[-1]

    def say(self, text: str) -> None:
        asyncio.run(main.on_message(Mock(content=text)))

    def press(self, name: str, **payload: Any) -> Mock:
        callback = {
            "answer_supplier": main.on_answer_supplier,
            "approve": main.on_approve,
            "reject": main.on_reject,
            "retry": main.on_retry,
            "resume_case": main.on_resume_case,
            "explain_case": main.on_explain_case,
            "answer_unknown": main.on_answer_unknown,
            "request_change": main.on_request_change,
        }[name]
        action = Mock(payload=payload, remove=AsyncMock())
        asyncio.run(callback(action))
        return action

    @property
    def last(self) -> dict[str, Any]:
        return self.sent[-1]

    @property
    def buttons(self) -> list[Any]:
        return list(self.last.get("actions", []))


@contextmanager
def chat_on(state: Chat) -> Iterator[Chat]:
    with (
        patch.object(main.cl, "Message", side_effect=state.message),
        patch.object(main.cl, "user_session", state.session),
        patch.object(main, "get_bridge", return_value=state.bridge),
        patch.object(main, "get_authenticated_user_context", side_effect=lambda: state.user),
    ):
        yield state


@pytest.fixture
def chat() -> Iterator[Chat]:
    with chat_on(Chat()) as state:
        yield state


def test_chat_start_greets_the_user_when_no_case_waits(chat: Chat) -> None:
    asyncio.run(main.start())

    assert [m["content"] for m in chat.sent] == [f"Hello, {PM.name}.\n\n{main.WELCOME}"]


def test_ambiguous_supplier_asks_and_the_answer_leads_to_the_approval_card(chat: Chat) -> None:
    chat.say("Atlas is late with MC-17")
    assert "Which Atlas" in chat.last["content"]
    assert {b.payload.get("supplier_id") for b in chat.buttons} == {"S001", "S006", None}
    case_id = chat.session[main.CASE_ID_KEY]

    chat.press("answer_supplier", case_id=case_id, supplier_id="S001")

    assert "Proposed action" in chat.last["content"]
    assert [b.name for b in chat.buttons] == ["approve", "reject", "request_change", "explain_case"]
    assert chat.session[main.CASE_ID_KEY] == case_id


def test_two_step_approval_executes_and_frees_the_chat_for_a_new_incident(chat: Chat) -> None:
    chat.say(INCIDENT)
    case_id = chat.session[main.CASE_ID_KEY]
    approve = chat.buttons[0]
    assert approve.payload["payload_hash"]

    chat.press("approve", **approve.payload)
    assert "Waiting for approval by" in chat.last["content"]
    assert [b.name for b in chat.buttons] == ["explain_case"]  # the finance controller decides next

    chat.user = FC
    chat.press("resume_case", case_id=case_id)
    chat.press("approve", **chat.buttons[0].payload)

    assert chat.last["content"].startswith("**Executed.**")
    assert chat.session[main.CASE_ID_KEY] is None

    chat.user = PM
    chat.say(INCIDENT)  # a second incident in the same chat gets its own case_id
    assert chat.session[main.CASE_ID_KEY] not in (None, case_id)
    assert "Proposed action" in chat.last["content"]


def test_rejecting_closes_the_case_without_executing(chat: Chat) -> None:
    chat.say(INCIDENT)
    chat.press("reject", **chat.buttons[1].payload)

    assert chat.last["content"].startswith("**Rejected.**")
    assert chat.session[main.CASE_ID_KEY] is None


def test_a_message_while_the_case_waits_does_not_start_another_case(chat: Chat) -> None:
    chat.say("Atlas is late with MC-17")
    case_id = chat.session[main.CASE_ID_KEY]

    chat.say("any news about the delay?")

    assert chat.session[main.CASE_ID_KEY] == case_id
    assert "Use the buttons" in chat.sent[-2]["content"]
    assert "Which Atlas" in chat.last["content"]
    assert len(chat.bridge.cases) == 1


def test_a_viewer_gets_the_bridge_refusal_not_a_case(chat: Chat) -> None:
    chat.user = USERS["u-ro-01"]
    chat.say(INCIDENT)

    assert "viewer cannot open cases" in chat.last["content"]
    assert chat.session.get(main.CASE_ID_KEY) is None


def test_chat_start_offers_the_cases_that_wait_for_the_user(chat: Chat) -> None:
    chat.say(INCIDENT)
    case_id = chat.session[main.CASE_ID_KEY]
    chat.session.clear()

    asyncio.run(main.start())

    assert chat.last["content"] == "These cases are waiting for you:"
    assert [b.payload["case_id"] for b in chat.buttons] == [case_id]


def test_what_did_you_do_shows_the_explanation(chat: Chat) -> None:
    chat.say(INCIDENT)
    case_id = chat.session[main.CASE_ID_KEY]

    chat.press("explain_case", case_id=case_id)

    assert chat.last["content"].startswith("- intake:")


def test_cases_command_lists_every_case_with_buttons(chat: Chat) -> None:
    chat.say(INCIDENT)
    case_id = chat.session[main.CASE_ID_KEY]

    chat.say("/cases")

    assert "**Your cases**" in chat.last["content"]
    assert [b.name for b in chat.buttons] == ["resume_case", "explain_case"]
    assert {b.payload["case_id"] for b in chat.buttons} == {case_id}
    assert len(chat.bridge.cases) == 1


def test_cases_command_with_no_cases(chat: Chat) -> None:
    chat.say("my cases")

    assert "no cases yet" in chat.last["content"]


def ask_change(field: str, value: str) -> Any:
    replies = [
        {"payload": {"value": "0"}, "label": "0"},
        {"payload": {"value": field}, "label": field},
    ]
    choice = Mock(send=AsyncMock(side_effect=replies))
    text = Mock(send=AsyncMock(return_value={"output": value}))
    return (
        patch.object(main.cl, "AskActionMessage", return_value=choice),
        patch.object(main.cl, "AskUserMessage", return_value=text),
    )


def test_request_change_returns_a_new_card_with_a_new_hash(chat: Chat) -> None:
    chat.say(INCIDENT)
    old_hash = chat.buttons[0].payload["payload_hash"]
    request = next(b for b in chat.buttons if b.name == "request_change")
    ask_action, ask_user = ask_change("qty", "100")

    with ask_action, ask_user:
        chat.press("request_change", **request.payload)

    assert "Proposed action" in chat.last["content"]
    assert chat.buttons[0].payload["payload_hash"] != old_hash


def test_request_change_with_a_bad_value_changes_nothing(chat: Chat) -> None:
    chat.say(INCIDENT)
    request = next(b for b in chat.buttons if b.name == "request_change")
    ask_action, ask_user = ask_change("requested_delivery_date", "next week")

    with ask_action, ask_user:
        chat.press("request_change", **request.payload)

    assert "not a valid value" in chat.sent[-2]["content"]
    assert chat.buttons[0].payload["payload_hash"] == request.payload["payload_hash"]


def test_a_typed_reply_answers_a_question_without_supplier_buttons(chat: Chat) -> None:
    chat.say(INCIDENT)
    case_id = chat.session[main.CASE_ID_KEY]
    question = Question(
        case_id=case_id,
        clarification=ClarificationRequest(
            question="How many days is the delay?", missing_fields=["delay_days"]
        ),
    )
    answers: list[dict[str, str | None]] = []

    def answer(user: UserContext, case: str, given: dict[str, str | None]) -> Question:
        answers.append(given)
        return question

    with (
        patch.object(chat.bridge, "get_pending", return_value=question),
        patch.object(chat.bridge, "answer", side_effect=answer),
    ):
        chat.say("12")
        chat.press("answer_unknown", case_id=case_id, field="delay_days")

    assert answers == [{"delay_days": "12"}, {"delay_days": None}]
    assert [b.name for b in main.actions_for(PM, question)] == ["answer_unknown"]


def test_a_blocked_card_has_no_approve_and_does_not_crash(chat: Chat) -> None:
    chat.say(INCIDENT)
    approval = chat.bridge.get_pending(PM, str(chat.session[main.CASE_ID_KEY]))
    assert isinstance(approval, Approval)
    blocked_card = approval.card.model_copy(update={"required_roles": [], "error": "Too large"})
    blocked = approval.model_copy(update={"card": blocked_card})

    asyncio.run(main.show(PM, blocked))

    assert [b.name for b in chat.buttons] == ["reject", "request_change", "explain_case"]


def test_the_card_shows_the_stock_breakdown_products_and_stockout(chat: Chat) -> None:
    chat.say(INCIDENT)

    text = chat.last["content"]
    assert "Usable stock: **3,200** of 5,200 units (1,400 reserved, 600 quarantined)" in text
    assert "Affected products: P012" in text
    assert "runs out first: W-LYO" in text
    assert "Late-delivery penalty exposure: **hidden (no permission)**" in text
    assert "more)" in text  # the long order list is cut, not dumped


def test_a_follow_up_with_no_open_case_says_so_and_starts_nothing(chat: Chat) -> None:
    chat.say("What changes if we increase the spending limit to EUR 90,000?")

    assert chat.last["content"] == main.NO_OPEN_CASE
    assert chat.bridge.cases == {}


def test_a_follow_up_answers_read_only_on_the_open_case(chat: Chat) -> None:
    chat.say(INCIDENT)
    case_id = chat.session[main.CASE_ID_KEY]
    card = chat.bridge.get_pending(PM, case_id).card

    chat.say("What changes if we increase the spending limit to EUR 90,000?")

    assert "90,000" in chat.last["content"]
    assert chat.session[main.CASE_ID_KEY] == case_id
    assert len(chat.bridge.cases) == 1
    assert chat.bridge.get_pending(PM, case_id).card.payload_hash == card.payload_hash


def test_resume_yesterdays_case_opens_the_one_case_that_waits(chat: Chat) -> None:
    chat.say(INCIDENT)
    case_id = chat.session[main.CASE_ID_KEY]
    chat.session.clear()

    chat.say("Resume the case I was reviewing yesterday.")

    assert chat.session[main.CASE_ID_KEY] == case_id
    assert "Proposed action" in chat.last["content"]
    assert [b.name for b in chat.buttons][0] == "approve"
    assert len(chat.bridge.cases) == 1


def test_resume_with_no_waiting_case_says_so(chat: Chat) -> None:
    chat.say("Resume the case I was reviewing yesterday.")

    assert "No case is waiting for you" in chat.last["content"]
    assert chat.session.get(main.CASE_ID_KEY) is None


def test_a_card_for_a_role_without_a_user_lets_the_pm_reject_or_change_not_approve(
    chat: Chat,
) -> None:
    chat.say(INCIDENT)
    approval = chat.bridge.get_pending(PM, str(chat.session[main.CASE_ID_KEY]))
    assert isinstance(approval, Approval)
    card = approval.card.model_copy(update={"required_roles": [Role.FINANCE_DIRECTOR]})
    fd_only = approval.model_copy(update={"card": card})

    assert main.next_approver_may_act(PM, fd_only)
    names = [b.name for b in main.actions_for(PM, fd_only)]
    assert "approve" not in names
    assert {"reject", "request_change"} <= set(names)


def test_a_card_nobody_can_approve_tells_others_who_may_reject_or_change_it(chat: Chat) -> None:
    chat.say(INCIDENT)
    approval = chat.bridge.get_pending(PM, str(chat.session[main.CASE_ID_KEY]))
    assert isinstance(approval, Approval)
    card = approval.card.model_copy(update={"required_roles": [Role.FINANCE_DIRECTOR]})

    asyncio.run(main.show(FC, approval.model_copy(update={"card": card})))

    assert chat.last["content"].endswith(
        "Nobody can approve this plan; waiting for **procurement_manager** to reject or change it."
    )
    assert [b.name for b in chat.buttons] == ["explain_case"]


@pytest.fixture
def chat_with_a_retry() -> Iterator[Chat]:
    """PM and FC approved; the third step's tool failed, so the FC sees the Retry card."""
    procurement = FakeProcurement()
    procurement.errors = [None, None, ConnectionError("procurement service down")]
    with chat_on(Chat(FakeBridge(procurement=procurement))) as chat:
        chat.say(INCIDENT)
        case_id = chat.session[main.CASE_ID_KEY]
        chat.press("approve", **chat.buttons[0].payload)
        chat.user = FC
        chat.press("resume_case", case_id=case_id)
        chat.press("approve", **chat.buttons[0].payload)
        assert [b.name for b in chat.buttons] == ["retry", "explain_case"]
        yield chat


def test_a_retry_waits_only_for_the_users_who_approved_it(chat_with_a_retry: Chat) -> None:
    chat = chat_with_a_retry
    chat.session.clear()

    chat.user = IC  # sees every case, but did not approve this one
    asyncio.run(main.start())
    assert chat.last["content"] == f"Hello, {IC.name}.\n\n{main.WELCOME}"

    chat.user = FC
    asyncio.run(main.start())
    assert chat.last["content"] == "These cases are waiting for you:"


def test_retry_runs_only_the_steps_that_did_not_execute(chat_with_a_retry: Chat) -> None:
    chat = chat_with_a_retry
    assert "**Approved, but not fully executed.**" in chat.last["content"]

    chat.press("retry", **chat.buttons[0].payload)

    text = chat.last["content"]
    assert text.startswith("**Executed.**")
    assert text.count("(already executed)") == 2  # the two transfers are not run twice
    assert chat.session[main.CASE_ID_KEY] is None


def test_an_answer_with_a_stale_hash_shows_the_card_again_with_the_reason(chat: Chat) -> None:
    chat.say(INCIDENT)
    approve = chat.buttons[0].payload

    chat.press("approve", **{**approve, "payload_hash": "stale"})

    assert "**Not accepted:**" in chat.last["content"]
    assert chat.buttons[0].name == "approve"
    assert chat.buttons[0].payload["payload_hash"] == approve["payload_hash"]


def test_the_finance_controller_sees_the_penalty_value(chat: Chat) -> None:
    chat.user = FC

    chat.say(INCIDENT)

    assert "Late-delivery penalty exposure: **€424,256.43**" in chat.last["content"]


def test_a_running_case_shows_progress_and_removes_it_when_the_card_comes(chat: Chat) -> None:
    chat.say(INCIDENT)

    shown = [m["content"] for m in chat.sent]
    assert shown.index(main.WORKING) < len(shown) - 1  # sent before the card
    chat.handles[shown.index(main.WORKING)].remove.assert_awaited_once()
    assert "Proposed action" in chat.last["content"]


def test_a_failed_start_removes_the_progress_line_too(chat: Chat) -> None:
    with patch.object(chat.bridge, "start", side_effect=RuntimeError("boom")):
        chat.say(INCIDENT)

    chat.handles[[m["content"] for m in chat.sent].index(main.WORKING)].remove.assert_awaited_once()
    assert chat.last["content"] == main.WORKFLOW_ERROR


def test_a_new_incident_starts_while_the_case_waits_for_someone_else(chat: Chat) -> None:
    chat.say(INCIDENT)
    chat.press("approve", **chat.buttons[0].payload)  # now the finance controller's turn

    chat.say(INCIDENT)

    assert len(chat.bridge.cases) == 2


def test_chat_start_lists_only_the_cases_that_wait_for_this_role(chat: Chat) -> None:
    chat.say(INCIDENT)
    chat.press("approve", **chat.buttons[0].payload)  # now the finance controller's turn
    chat.session.clear()

    asyncio.run(main.start())
    assert [m["content"] for m in chat.sent][-1] == f"Hello, {PM.name}.\n\n{main.WELCOME}"

    chat.user = FC
    asyncio.run(main.start())
    assert chat.last["content"] == "These cases are waiting for you:"
    assert len(chat.buttons) == 1


def test_a_failed_call_keeps_the_buttons_and_a_good_one_removes_them(chat: Chat) -> None:
    chat.say(INCIDENT)
    approve = chat.buttons[0].payload
    with patch.object(chat.bridge, "decide", side_effect=RuntimeError("boom")):
        failed = chat.press("approve", **approve)
    failed.remove.assert_not_awaited()
    assert chat.last["content"] == main.WORKFLOW_ERROR

    worked = chat.press("approve", **approve)

    worked.remove.assert_awaited_once()


def test_a_second_click_while_the_first_runs_sends_no_second_decision(chat: Chat) -> None:
    chat.say(INCIDENT)
    approve = chat.buttons[0].payload
    decide = chat.bridge.decide
    decisions = []

    def slow_decide(*args: Any) -> Any:
        decisions.append(args)
        time.sleep(0.3)  # the first call is still running when the second click comes
        return decide(*args)

    async def two_clicks() -> None:
        clicks = [Mock(payload=approve, remove=AsyncMock()) for _ in range(2)]
        await asyncio.gather(*(main.on_approve(click) for click in clicks))

    with patch.object(chat.bridge, "decide", side_effect=slow_decide):
        asyncio.run(two_clicks())

    assert len(decisions) == 1
    assert main.BUSY in [m["content"] for m in chat.sent]
    assert "Waiting for approval by" in chat.last["content"]


def test_an_unavailable_workflow_says_what_to_check(chat: Chat) -> None:
    unavailable = WorkflowUnavailable("The workflow is not available. Check the .env keys.")
    with patch.object(main, "get_bridge", side_effect=unavailable):
        chat.say(INCIDENT)

    assert chat.last["content"] == str(unavailable)
