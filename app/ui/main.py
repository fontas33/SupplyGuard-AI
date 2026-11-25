"""
SupplyGuard AI Chainlit UI. Owner: Interface.

Run from the project root:  uv run python -m chainlit run app/ui/main.py -w

The chat talks only to the workflow bridge (app/ui/bridge.py). Each incident is its own case_id,
the bridge checks who may see and decide it, and approvals go back bound to the card's
payload_hash. The UI never executes an action itself.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any, Literal
from uuid import uuid4

import chainlit as cl

from app.contracts import (
    Approval,
    ApprovalDecision,
    BridgeError,
    CaseSummary,
    FollowUpKind,
    Outcome,
    Question,
    Retry,
    Role,
    UserContext,
)
from app.graph.approval import card_deciders
from app.graph.follow_up import FollowUpQuery, parse_follow_up
from app.ui.auth import get_authenticated_user_context
from app.ui.bridge import WorkflowUnavailable, get_bridge
from app.ui.change import FIELD_LABELS, action_label, editable_fields, parse_change
from app.ui.quick_replies import quick_reply
from app.ui.render import cases_text, explanation_text, outcome_text

logger = logging.getLogger(__name__)

CASES_COMMANDS = {"/cases", "my cases"}

CASE_ID_KEY = "supplyguard_case_id"

WELCOME = (
    "Welcome to **SupplyGuard AI**.\n\n"
    "I help procurement and operations teams understand supply disruptions, identify at-risk "
    "customer commitments, and compare evidence-backed recovery options.\n\n"
    "Describe what happened. If you know them, include the supplier, component, expected delay, "
    "and spending limit.\n\n"
    "People approve every action; no purchase order is created without approval."
)
NO_OPEN_CASE = "There is no open case to ask about. Describe an incident, or open one with /cases."
WORKFLOW_ERROR = "Something went wrong while running the workflow. Nothing was changed; try again."


def new_case_id() -> str:
    """One case_id per incident (the bridge rejects a case_id that is already in use)."""
    return str(uuid4())


def active_case_id() -> str | None:
    case_id = cl.user_session.get(CASE_ID_KEY)
    return case_id if isinstance(case_id, str) and case_id else None


async def call_bridge(user: UserContext, call: Callable[[], Any]) -> Any | None:
    """Run a blocking bridge call; show bridge refusals and unexpected errors as errors."""
    try:
        return await asyncio.to_thread(call)
    except BridgeError as exc:
        await cl.Message(content=str(exc)).send()
    except WorkflowUnavailable as exc:
        logger.error("Workflow unavailable for user %s: %s", user.user_id, exc.__cause__)
        await cl.Message(content=str(exc)).send()
    except Exception:
        logger.exception("Workflow call failed for user %s", user.user_id)
        await cl.Message(content=WORKFLOW_ERROR).send()
    return None


def awaiting_role(approval: Approval) -> Role | None:
    """Who must approve next; None for a blocked card (no approver: only Reject or Change)."""
    card = approval.card
    if len(card.approvals_so_far) < len(card.required_roles):
        return card.required_roles[len(card.approvals_so_far)]
    return None


def is_blocked(approval: Approval) -> bool:
    """No one can approve: no role left, or the next role has no user (see card_deciders)."""
    role = awaiting_role(approval)
    return role is None or role not in card_deciders(approval.card)


def next_approver_may_act(user: UserContext, approval: Approval) -> bool:
    """Same rule as the workflow: the next approver, or on a blocked card a card decider."""
    if is_blocked(approval):
        return user.role in card_deciders(approval.card)
    return user.role == awaiting_role(approval)


def typed_answer_field(question: Question) -> str | None:
    """The field a typed reply answers; None when the question needs one of its buttons."""
    clarification = question.clarification
    first = clarification.missing_fields[0] if clarification.missing_fields else None
    if first is None or (first == "supplier_id" and clarification.supplier_candidates):
        return None
    return first


def waits_for_user(user: UserContext, pending: Outcome) -> bool:
    """True when the open case needs this user now, so a new message must not start another."""
    if isinstance(pending, Approval):
        return next_approver_may_act(user, pending)
    return isinstance(pending, Question | Retry)


def actions_for(user: UserContext, outcome: Outcome) -> list[cl.Action]:
    if isinstance(outcome, Question):
        buttons = [
            cl.Action(
                name="answer_supplier",
                label=candidate.name,
                payload={"case_id": outcome.case_id, "supplier_id": candidate.supplier_id},
            )
            for candidate in outcome.clarification.supplier_candidates
        ]
        missing = outcome.clarification.missing_fields
        if missing:
            payload = {"case_id": outcome.case_id, "field": missing[0]}
            buttons.append(cl.Action(name="answer_unknown", label="Don't know", payload=payload))
        return buttons
    explain = cl.Action(
        name="explain_case", label="What did you do?", payload={"case_id": outcome.case_id}
    )
    if isinstance(outcome, Approval) and next_approver_may_act(user, outcome):
        payload = {"case_id": outcome.case_id, "payload_hash": outcome.card.payload_hash}
        buttons = (
            []
            if is_blocked(outcome)
            else [cl.Action(name="approve", label="Approve", payload=payload)]
        )
        buttons.append(cl.Action(name="reject", label="Reject", payload=payload))
        if any(editable_fields(action) for action in outcome.card.actions):
            buttons.append(
                cl.Action(name="request_change", label="Request change", payload=payload)
            )
        return [*buttons, explain]
    if isinstance(outcome, Retry):
        retry = cl.Action(name="retry", label="Retry", payload={"case_id": outcome.case_id})
        return [retry, explain]
    return [explain]


async def show(user: UserContext, outcome: Outcome) -> None:
    """Send what the workflow returned; a finished case frees the chat for a new incident."""
    cl.user_session.set(CASE_ID_KEY, None if outcome.kind == "done" else outcome.case_id)
    text = outcome_text(outcome)
    if isinstance(outcome, Approval) and not next_approver_may_act(user, outcome):
        waiting = awaiting_role(outcome)
        text += f"\n\nWaiting for approval by **{waiting.value if waiting else 'nobody'}**."
    await cl.Message(content=text, actions=actions_for(user, outcome)).send()


async def show_cases(user: UserContext) -> None:
    """All the user's cases; waiting ones can be resumed, every one can be explained."""
    cases = await call_bridge(user, lambda: get_bridge().list_cases(user))
    if cases is None:
        return
    buttons = []
    for case in cases:
        payload = {"case_id": case.case_id}
        if case.waiting_for is not None:
            buttons.append(
                cl.Action(name="resume_case", label=f"Resume: {case.title}", payload=payload)
            )
        buttons.append(
            cl.Action(name="explain_case", label=f"What happened: {case.title}", payload=payload)
        )
    await cl.Message(content=cases_text(cases), actions=buttons).send()


async def show_follow_up(user: UserContext, query: FollowUpQuery) -> None:
    """A read-only follow-up (rule 102): the bridge's text, never a new case or card. Only
    RESUME_LATEST changes the open case: it makes the one case that waits the open case."""
    resume = query.kind is FollowUpKind.RESUME_LATEST
    case_id = None if resume else active_case_id()
    if not resume and case_id is None:
        await cl.Message(content=NO_OPEN_CASE).send()
        return
    answer = await call_bridge(
        user,
        lambda: get_bridge().follow_up(
            user, case_id, query.kind, supplier=query.supplier, new_cap_eur=query.new_cap_eur
        ),
    )
    if answer is None:
        return
    buttons = [
        cl.Action(
            name="resume_case", label=f"Resume: {case.title}", payload={"case_id": case.case_id}
        )
        for case in answer.cases
    ]
    await cl.Message(content=answer.text, actions=buttons).send()
    if answer.pending is not None:
        await show(user, answer.pending)


async def finish(user: UserContext, action: cl.Action, outcome: Outcome | None) -> None:
    """Show the result and only then take the old buttons away: a failed call keeps them."""
    if outcome is None:
        return
    await action.remove()
    await show(user, outcome)


async def waiting_for_user(user: UserContext) -> list[CaseSummary]:
    """Cases that wait for THIS user: a card on their role's turn, their question, a retry."""
    cases = await call_bridge(user, lambda: get_bridge().list_cases(user))
    waiting = [case for case in cases or [] if case.waiting_for is not None]

    def mine() -> list[CaseSummary]:
        bridge = get_bridge()
        found = []
        for case in waiting:
            try:
                pending = bridge.get_pending(user, case.case_id)
            except BridgeError:
                continue
            if pending is None or not waits_for_user(user, pending):
                continue
            if isinstance(pending, Question) and case.created_by != user.user_id:
                continue
            found.append(case)
        return found

    return await call_bridge(user, mine) or []


@cl.on_chat_start
async def start() -> None:
    user = get_authenticated_user_context()
    await cl.Message(content=f"Hello, {user.name}.\n\n{WELCOME}").send()
    waiting = await waiting_for_user(user)
    if waiting:
        await cl.Message(
            content="These cases are waiting for you:",
            actions=[
                cl.Action(
                    name="resume_case",
                    label=f"{case.title} ({case.waiting_for})",
                    payload={"case_id": case.case_id},
                )
                for case in waiting
            ],
        ).send()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    user = get_authenticated_user_context()
    if message.content.strip().lower() in CASES_COMMANDS:
        await show_cases(user)
        return
    reply = quick_reply(message.content)
    if reply is not None:
        await cl.Message(content=reply).send()
        return
    query = parse_follow_up(message.content)
    if query is not None:
        await show_follow_up(user, query)
        return

    case_id = active_case_id()
    if case_id is not None:
        pending = await call_bridge(user, lambda: get_bridge().get_pending(user, case_id))
        if pending is not None and waits_for_user(user, pending):
            field = typed_answer_field(pending) if isinstance(pending, Question) else None
            if field is not None:
                outcome = await call_bridge(
                    user, lambda: get_bridge().answer(user, case_id, {field: message.content})
                )
                if outcome is not None:
                    await show(user, outcome)
                return
            await cl.Message(
                content="This case is waiting for your answer. Use the buttons."
            ).send()
            await show(user, pending)
            return

    new_id = new_case_id()
    outcome = await call_bridge(user, lambda: get_bridge().start(user, new_id, message.content))
    if outcome is not None:
        await show(user, outcome)


def _case_id(action: cl.Action) -> str:
    return str(action.payload["case_id"])


@cl.action_callback("answer_supplier")
async def on_answer_supplier(action: cl.Action) -> None:
    user = get_authenticated_user_context()
    case_id, supplier_id = _case_id(action), str(action.payload["supplier_id"])
    outcome = await call_bridge(
        user, lambda: get_bridge().answer(user, case_id, {"supplier_id": supplier_id})
    )
    await finish(user, action, outcome)


@cl.action_callback("answer_unknown")
async def on_answer_unknown(action: cl.Action) -> None:
    user = get_authenticated_user_context()
    case_id, field = _case_id(action), str(action.payload["field"])
    outcome = await call_bridge(user, lambda: get_bridge().answer(user, case_id, {field: None}))
    await finish(user, action, outcome)


async def _decide(action: cl.Action, decision: Literal["approve", "reject"]) -> None:
    user = get_authenticated_user_context()
    case_id = _case_id(action)
    answer = ApprovalDecision(
        decision=decision,
        user_id=user.user_id,
        role=user.role,
        payload_hash=str(action.payload["payload_hash"]),
    )
    outcome = await call_bridge(user, lambda: get_bridge().decide(user, case_id, answer))
    await finish(user, action, outcome)


@cl.action_callback("approve")
async def on_approve(action: cl.Action) -> None:
    await _decide(action, "approve")


@cl.action_callback("reject")
async def on_reject(action: cl.Action) -> None:
    await _decide(action, "reject")


@cl.action_callback("retry")
async def on_retry(action: cl.Action) -> None:
    user = get_authenticated_user_context()
    case_id = _case_id(action)
    outcome = await call_bridge(user, lambda: get_bridge().retry(user, case_id))
    await finish(user, action, outcome)


@cl.action_callback("explain_case")
async def on_explain_case(action: cl.Action) -> None:
    user = get_authenticated_user_context()
    case_id = _case_id(action)
    explanation = await call_bridge(user, lambda: get_bridge().explain(user, case_id))
    if explanation is not None:
        await cl.Message(content=explanation_text(explanation)).send()


async def _ask_choice(question: str, options: list[tuple[str, str]]) -> str | None:
    reply = await cl.AskActionMessage(
        content=question,
        actions=[
            cl.Action(name="choice", label=label, payload={"value": value})
            for value, label in options
        ],
    ).send()
    return str(reply["payload"]["value"]) if reply else None


@cl.action_callback("request_change")
async def on_request_change(action: cl.Action) -> None:
    user = get_authenticated_user_context()
    case_id, payload_hash = _case_id(action), str(action.payload["payload_hash"])
    pending = await call_bridge(user, lambda: get_bridge().get_pending(user, case_id))
    if not isinstance(pending, Approval) or pending.card.payload_hash != payload_hash:
        await cl.Message(content="This card is out of date. Open the case again.").send()
        return

    actions = pending.card.actions
    editable = [i for i, item in enumerate(actions) if editable_fields(item)]
    index = editable[0]
    if len(editable) > 1:
        chosen = await _ask_choice(
            "Which action do you want to change?",
            [(str(i), action_label(i, actions[i])) for i in editable],
        )
        if chosen is None:
            return
        index = int(chosen)
    field = await _ask_choice(
        "What do you want to change?",
        [(name, FIELD_LABELS[name]) for name in editable_fields(actions[index])],
    )
    if field is None:
        return
    reply = await cl.AskUserMessage(
        content=f"New value for {FIELD_LABELS[field]}:", timeout=120
    ).send()
    if not reply:
        return
    try:
        change = parse_change(index, field, str(reply["output"]))
    except ValueError as exc:
        await cl.Message(content=str(exc)).send()
        await show(user, pending)
        return
    decision = ApprovalDecision(
        decision="change",
        user_id=user.user_id,
        role=user.role,
        payload_hash=payload_hash,
        change=change,
    )
    outcome = await call_bridge(user, lambda: get_bridge().decide(user, case_id, decision))
    await finish(user, action, outcome)


@cl.action_callback("resume_case")
async def on_resume_case(action: cl.Action) -> None:
    user = get_authenticated_user_context()
    case_id = _case_id(action)
    pending = await call_bridge(user, lambda: get_bridge().get_pending(user, case_id))
    if pending is None:
        await cl.Message(content="That case is not waiting for anything.").send()
        return
    await show(user, pending)
