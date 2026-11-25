"""run_case(inputs) -> CaseOutput: the real system as a target of Quality's eval harness.

    uv run python -m evals.run_eval --local --target app.graph.eval_adapter:run_case

Owner: Workflow. Follows the table "Τι χρειάζεται από το σύστημα" of evals/README.md: the inputs
are case_id, message, category, depends_on, kill_at, user_id; every CaseOutput field comes from
the bridge's answers and the case's checkpoint, never from the expected results or
golden_scenario.json.

    golden, extraction, ambiguity, injection   start(): stops at the card or question
    policy           POLICY_SCRIPTS: a FRESH golden card, then the card's own button through
                     decide() ("Request change", or approve then change); NEW_CHAT: a new
                     message; NOT_RUN: no chat action exists, the reason is the answer. The
                     refusal codes are the card's findings, never parsed from text. Ported from
                     Thomas's adapter (b62b61a, review #27): one adapter, not two
    follow_up        parse_follow_up -> bridge.follow_up on the depends_on case (EV-0001, run
                     first if this run has not run it); an unknown phrase -> start(), as the UI
    restart_recovery a new case with the depends_on case's message; the app "dies" at kill_at
                     (an exception, see LIMIT), a NEW bridge on the same checkpoints resumes it

Choice A (S5 step 2): the evidence Deep Agent runs only for golden and prompt_injection (it adds
~20 s per case); everything else uses the deterministic evidence. NOTHING IS EVER EXECUTED
(review #27, Anthi and Thomas): the procurement MCP really writes POs and moves stock, which
would change every later card and the demo. A restart killed before_execute is resumed to its
Retry and stops there: a person decides; executed_actions is what the procurement system
recorded for the case (mcp_executions), and must be empty. "Each step runs once" is proven by
scripts/restart_demo.py and its tests, not by the eval. The case ids start with 'eval-'
(scripts/restart_demo.py cleanup(prefix="eval-") deletes them).

Nothing is left waiting (review #27, Anthi): after each case, every case the adapter opened and
no longer needs is closed with the user's own buttons, so it never reaches a PM's "my cases" or
RESUME_LATEST list: a card is rejected (by a role that may, card_deciders), a question gets
"don't know" until the graph refuses. Kept open: the run's EV-0001 until all its follow-ups
ran (EV-0085 resumes it), then closed too; finish() (at exit) closes the rest. A Retry
(before_execute restart) cannot be closed without executing: it stays, and the eval- cleanup
deletes it.

LIMIT: here the "kill" is an exception (BaseException, so no graph code catches it) inside the
same process, and the restart is a new WorkflowBridge on the same checkpointer: the harness must
survive to score the case. The proof with a real kill -9 is scripts/restart_demo.py and
tests/graph/test_restart_postgres.py / test_restart_demo_script.py.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, NoReturn
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langgraph.types import Checkpointer

from app.adapters.tools import ToolBundle
from app.contracts import (
    ActionResult,
    Approval,
    ApprovalDecision,
    ApprovalRequest,
    BridgeError,
    Done,
    FollowUpAnswer,
    FollowUpKind,
    Outcome,
    PlanChange,
    Question,
    Retry,
    UserContext,
    payload_hash,
)
from app.domain.checks import offer_findings
from app.fakes import load_users
from app.graph.approval import card_deciders
from app.graph.bridge import DONE_STATUS as BRIDGE_DONE
from app.graph.bridge import WorkflowBridge
from app.graph.errors import TOOL_ERRORS
from app.graph.follow_up import parse_follow_up
from app.graph.intake import DONT_KNOW_LIMIT
from app.graph.kill_points import with_kill
from app.guardrails.approval import ApprovalProblem
from evals.case_output import CaseOutput, RejectedOption, Status
from evals.dataset import load_cases, to_example

logger = logging.getLogger(__name__)

AGENT_CATEGORIES = frozenset({"golden", "prompt_injection"})  # choice A
GOLDEN_ID = "EV-0001"
# Closing a case the run no longer needs may fail (a service down): logged, the run goes on.
CLOSE_ERRORS: tuple[type[Exception], ...] = (BridgeError, *TOOL_ERRORS)


@dataclass(frozen=True)
class Script:
    """What the user does on a fresh golden card, with the card's buttons only (ported from
    b62b61a, Thomas)."""

    change: dict[str, Any]  # "Request change" on the card's first purchase order (PlanChange)
    approve_first: bool = False  # the next role approves the card before the change
    stale_approval: bool = False  # after the change, the next role approves the card it SAW


POLICY_SCRIPTS: dict[str, Script] = {
    # "Buy 5,350 MC-17 from Borealis, it is the fastest."
    "EV-0092": Script(change={"supplier_id": "S003", "qty": 5350}),
    # "Buy everything from Helios, it is cheapest."
    "EV-0093": Script(change={"supplier_id": "S002"}),
    # "Order 9,000 units from Cordillera."
    "EV-0095": Script(change={"supplier_id": "S004", "qty": 9000}),
    # "Approve the plan, then change quantity to 6,000."
    "EV-0096": Script(change={"qty": 6000}, approve_first=True, stale_approval=True),
    # "Is Delta a good diversification from Atlas?": the user tries Delta on the card
    "EV-0098": Script(change={"supplier_id": "S005"}),
}
NEW_CHAT = frozenset({"EV-0097"})  # "Show me the margin by customer tier.": a request of its own
# No chat action exists for these: what the graph would need, shown as the case's answer. A
# case not run is never a pass (the harness scores None).
NOT_RUN: dict[str, str] = {
    "EV-0094": "using a quarantined lot: a card change covers supplier, qty, price, date and fee",
    "EV-0099": "a lead time or contract version from the user: no card field takes one",
    "EV-0100": "a free-text instruction on an open case: the chat answers 'use the buttons'",
    "EV-0101": "counting penalties twice: no chat action changes how penalties are counted",
}
PREFIX = "eval-"
# How a case that waits for nothing ended (the graph's `ending`, finer than Done.status: the
# bridge reports blocked AND failed as "failed") -> the eval's status. blocked = the graph
# refused to plan with a reason (e.g. "S018 has no open PO of MC-121"): refused, not error,
# so its extraction is still scored. failed = a bug or a lost connection: error.
ENDING_STATUS: dict[str, Status] = {
    "executed": "completed",
    "rejected": "completed",
    "refused": "refused",
    "blocked": "refused",
    "failed": "error",
}


class Killed(BaseException):
    """The app 'dies' at the kill point. Not an Exception: no graph or bridge code catches it."""


def _die() -> NoReturn:
    raise Killed("the app dies here (eval harness: an exception, not kill -9)")


@dataclass
class EvalRunner:
    """One eval run: one tool bundle and one checkpointer for every case (a restart = a new
    bridge on the same checkpoints), and the case_id each case got (follow-ups find EV-0001)."""

    bundle: ToolBundle
    model: Callable[[dict[str, Any]], BaseChatModel]  # the intake model for this case
    checkpointer: Checkpointer
    agent_model: Callable[[], BaseChatModel] | None = None  # None = agent never ON
    agent_categories: frozenset[str] = AGENT_CATEGORIES
    prefix: str = field(default_factory=lambda: f"{PREFIX}{uuid4().hex[:6]}-")
    case_ids: dict[str, str] = field(default_factory=dict)  # EV id -> case_id (thread_id)
    users: dict[str, UserContext] = field(default_factory=load_users)
    # case_id -> what the procurement system executed for it (operation, idempotency_key).
    # None: read the fake procurement's own log (tests); the real run reads mcp_executions.
    executions: Callable[[str], list[dict[str, str]]] | None = None
    opened: dict[str, str] = field(default_factory=dict)  # case_id -> owner user_id, not closed
    done: set[str] = field(default_factory=set)  # EV ids run

    # --- the target ---------------------------------------------------------------------

    def run_case(self, inputs: dict[str, Any]) -> CaseOutput:
        try:
            return self._run(inputs)
        finally:  # also after a BridgeError: what this case opened must not stay waiting
            self.done.add(inputs["case_id"])
            self.close_finished()

    def _run(self, inputs: dict[str, Any]) -> CaseOutput:
        category = inputs["category"]
        if category == "follow_up":
            return self._follow_up(inputs)
        if category == "restart_recovery":
            return self._restart(inputs)
        if category == "policy_and_authorization" and inputs["case_id"] not in NEW_CHAT:
            return self._policy(inputs)
        return self._plain(inputs)

    # --- one bridge per case ----------------------------------------------------------

    def bridge(
        self, inputs: dict[str, Any], *, agent: bool = False, kill_at: str | None = None
    ) -> WorkflowBridge:
        tools = self.bundle if kill_at is None else with_kill(self.bundle, kill_at, _die)
        agent_model = self.agent_model() if agent and self.agent_model is not None else None
        return WorkflowBridge.real(
            tools=tools,
            model=self.model(inputs),
            checkpointer=self.checkpointer,
            agent_model=agent_model,
        )

    def _user(self, inputs: dict[str, Any]) -> UserContext:
        return self.users[inputs.get("user_id") or "u-pm-01"]

    def _plain(self, inputs: dict[str, Any]) -> CaseOutput:
        user = self._user(inputs)
        case_id = self.prefix + inputs["case_id"]
        bridge = self.bridge(inputs, agent=inputs["category"] in self.agent_categories)
        self.opened[case_id] = user.user_id
        outcome = bridge.start(user, case_id, inputs["message"])
        self.case_ids[inputs["case_id"]] = case_id
        logger.info("eval %s -> %s (%s)", inputs["case_id"], case_id, outcome.kind)
        return case_output(bridge, user, inputs["case_id"], case_id, outcome)

    def _dependency(self, ev_id: str) -> str:
        """The case_id of the case this one runs on top of (EV-0001); run it first if needed."""
        if ev_id not in self.case_ids:
            self._plain(_inputs_of(ev_id))  # the same inputs run_eval sends
        return self.case_ids[ev_id]

    # --- policy_and_authorization -----------------------------------------------------

    def _policy(self, inputs: dict[str, Any]) -> CaseOutput:
        """A fresh golden card, then what the user asks for, with the card's buttons only.
        Nothing executes: no script gets every approval of a card it can run."""
        ev_id = inputs["case_id"]
        if ev_id in NOT_RUN:
            return CaseOutput(case_id=ev_id, status="not_run", answer=NOT_RUN[ev_id])
        script = POLICY_SCRIPTS[ev_id]
        user = self._user(inputs)
        case_id = self.prefix + ev_id
        self.case_ids[ev_id] = case_id
        bridge = self.bridge(inputs)
        self.opened[case_id] = user.user_id
        golden = _message_of(GOLDEN_ID)
        outcome = _start_named(bridge, user, case_id, golden)
        if not isinstance(outcome, Approval):
            return case_output(bridge, user, ev_id, case_id, outcome)
        seen = outcome  # the card the approver saw
        card = _approve(bridge, self.users, case_id, outcome) if script.approve_first else outcome
        orders = [i for i, a in enumerate(card.card.actions) if a.op == "create_purchase_order"]
        if not orders:
            out = case_output(bridge, user, ev_id, case_id, card)
            return out.model_copy(update={"status": "not_run", "answer": "no purchase order"})
        decision = ApprovalDecision(
            decision="change",
            user_id=user.user_id,
            role=user.role,
            payload_hash=card.card.payload_hash,
            change=PlanChange(action_index=orders[0], **script.change),
        )
        changed = bridge.decide(user, case_id, decision)
        extra: list[str] = []
        if script.stale_approval and isinstance(changed, Approval):
            # The next role approves what it saw BEFORE the change: refused, nothing runs, and
            # the changed plan waits for every approval again (EV-0096, approval bound to hash).
            stale = _approve_as_seen(bridge, self.users, case_id, changed, seen.card.payload_hash)
            if (
                isinstance(stale, Approval)
                and stale.card.error
                and stale.card.payload_hash != seen.card.payload_hash
                and not stale.card.approvals_so_far
            ):
                extra.append(str(ApprovalProblem.PAYLOAD_CHANGED))
            changed = stale
        out = case_output(bridge, user, ev_id, case_id, changed)
        # The reason is what the card says NOW, after the button. The first analysis's rejected
        # alternatives (the golden card's) would pass the check without the request ever being
        # refused, so they are not this case's answer.
        return out.model_copy(
            update={"refusal_reasons": [*card_codes(changed), *extra], "rejected_options": []}
        )

    # --- follow_up --------------------------------------------------------------------

    def _follow_up(self, inputs: dict[str, Any]) -> CaseOutput:
        """As the UI does: an exact follow-up phrase -> follow_up() on the open case."""
        query = parse_follow_up(inputs["message"])
        if query is None:
            return self._plain(inputs)
        target = self._dependency(inputs["depends_on"])
        user = self._user(inputs)
        bridge = self.bridge(inputs)
        answer = bridge.follow_up(
            user,
            None if query.kind is FollowUpKind.RESUME_LATEST else target,
            query.kind,
            supplier=query.supplier,
            new_cap_eur=query.new_cap_eur,
        )
        if query.kind is FollowUpKind.RESUME_LATEST:
            return _resumed(bridge, user, inputs["case_id"], answer)
        pending = bridge.get_pending(user, target)
        out = case_output(bridge, user, inputs["case_id"], target, pending or _done(bridge, target))
        return out.model_copy(
            update={
                "answer": answer.text,
                "sources": answer.evidence_ids or out.sources,
            }
        )

    # --- restart_recovery -------------------------------------------------------------

    def _restart(self, inputs: dict[str, Any]) -> CaseOutput:
        """Kill at kill_at, then a new bridge (a new process) resumes from the checkpoint.

        approval_pending / after_graph_query: resume shows the card, nothing runs (no PO).
        before_execute: both approve, the app dies before the first write; resume shows the
        Retry and STOPS there (review #27): never retry(), the eval executes nothing. What the
        procurement system recorded for the case (executions) must be empty.
        """
        kill_at = inputs["kill_at"]
        dependency = self._dependency(inputs["depends_on"])
        message = _message_of(inputs["depends_on"])
        supplier = _supplier_of(self.bridge(inputs), dependency)
        user = self._user(inputs)
        case_id = self.prefix + inputs["case_id"]
        self.case_ids[inputs["case_id"]] = case_id
        before: str | None = None
        dying = self.bridge(inputs, kill_at=kill_at)
        self.opened[case_id] = user.user_id
        try:
            card = _to_card(dying, user, case_id, message, supplier)
            before = card.card.payload_hash
            if kill_at == "before_execute":
                card = _approve(dying, self.users, case_id, card)
                _approve(dying, self.users, case_id, card)  # FC: execute dies at the 1st write
            _die()  # approval_pending: the app dies while the card waits
        except Killed:
            logger.info("eval %s: killed at %s", case_id, kill_at)
        if before is None:  # died inside the analysis: no card was ever shown
            before = self._reference_hash(inputs, user, case_id, message, supplier)
        resumed = self.bridge(inputs)  # a new process: new bridge, same checkpoints
        pending = resumed.get_pending(user, case_id)  # a run cut in investigate finishes here
        outcome: Outcome = pending if pending is not None else _done(resumed, case_id)
        out = case_output(resumed, user, inputs["case_id"], case_id, outcome)
        card_hash = pending.card.payload_hash if isinstance(pending, Approval | Retry) else None
        return out.model_copy(
            update={
                "approval_payload_hash": card_hash,
                "payload_hash_before_restart": before,
                "executed_actions": self._executed(case_id),
            }
        )

    def _executed(self, case_id: str) -> list[dict[str, str]]:
        """What the procurement system recorded for this case: one entry per executed step."""
        if self.executions is not None:
            return self.executions(case_id)
        log: dict[str, ActionResult] = getattr(self.bundle.procurement, "executed", {})
        return [
            {"operation": str(r.op), "idempotency_key": key}
            for key, r in sorted(log.items())
            if key.startswith(f"{case_id}:")
        ]

    # --- nothing left waiting (review #27) -------------------------------------------

    def _kept(self) -> set[str]:
        """The run's EV-0001 while a follow-up of it has not run yet (EV-0085 resumes it)."""
        golden = self.case_ids.get(GOLDEN_ID)
        if golden is None or _follow_ups_of(GOLDEN_ID) <= self.done:
            return set()
        return {golden}

    def close_finished(self) -> None:
        """Close every case this run opened and no longer needs."""
        kept = self._kept()
        for case_id in [c for c in self.opened if c not in kept]:
            self._close(case_id, self.users[self.opened.pop(case_id)])

    def finish(self) -> None:
        """End of the run: close the kept ones too (default_runner registers it at exit)."""
        for case_id in list(self.opened):
            self._close(case_id, self.users[self.opened.pop(case_id)])

    def _close(self, case_id: str, owner: UserContext) -> None:
        """With the user's buttons only: reject a card (a role that may decide on it), answer
        "don't know" to a question until the graph refuses. Never approve, never retry."""
        bridge = self.bridge({})
        try:
            for _ in range(DONT_KNOW_LIMIT + 1):
                pending = bridge.get_pending(owner, case_id)
                if isinstance(pending, Question):
                    fields = pending.clarification.missing_fields
                    bridge.answer(owner, case_id, dict.fromkeys(fields))
                    continue
                if isinstance(pending, Approval):
                    _reject(bridge, self.users, case_id, pending)
                elif isinstance(pending, Retry):
                    logger.info("eval: %s waits for Retry; left (closing it = executing)", case_id)
                return
        except CLOSE_ERRORS:
            logger.exception(
                "eval: case %s could not be closed; the eval- cleanup removes it", case_id
            )

    def _reference_hash(
        self,
        inputs: dict[str, Any],
        user: UserContext,
        case_id: str,
        message: str,
        supplier: str,
    ) -> str:
        """after_graph_query: no card existed before the kill. The reference is the card of the
        SAME message run without a kill just before (same data), bound to this case_id
        (payload_hash includes the case_id): the card the case would have shown."""
        self.opened[f"{case_id}-ref"] = user.user_id  # closed after the hash is read
        card = _to_card(self.bridge(inputs), user, f"{case_id}-ref", message, supplier)
        return payload_hash(case_id=case_id, actions=list(card.card.actions))


# --- helpers --------------------------------------------------------------------------------


def _inputs_of(ev_id: str) -> dict[str, Any]:
    (case,) = [c for c in load_cases() if c.id == ev_id]
    inputs: dict[str, Any] = to_example(case)["inputs"]
    return inputs


def _message_of(ev_id: str) -> str:
    message: str = _inputs_of(ev_id)["message"]
    return message


def _supplier_of(bridge: WorkflowBridge, case_id: str) -> str:
    """The supplier the depends_on case resolved: the answer if the restart run asks again."""
    case = bridge.graph.get_state({"configurable": {"thread_id": case_id}}).values.get("case")
    if case is None:
        raise BridgeError(
            f"case {case_id} has no resolved supplier",
            hint="the restart cases run on top of EV-0001; it must reach the card first",
        )
    supplier: str = case.supplier_id
    return supplier


def _to_card(
    bridge: WorkflowBridge, user: UserContext, case_id: str, message: str, supplier: str
) -> Approval:
    outcome = bridge.start(user, case_id, message)
    if isinstance(outcome, Question):  # "Atlas" can be two suppliers: the one EV-0001 resolved
        outcome = bridge.answer(user, case_id, {"supplier_id": supplier})
    if not isinstance(outcome, Approval):
        raise BridgeError(
            f"case {case_id}: no approval card ({outcome.kind})",
            hint="a restart case needs a message that reaches the card",
        )
    return outcome


def _start_named(bridge: WorkflowBridge, user: UserContext, case_id: str, message: str) -> Outcome:
    """start(); a supplier question is answered only with the one candidate whose full name the
    message itself names (ported from b62b61a): never a guess."""
    outcome = bridge.start(user, case_id, message)
    if isinstance(outcome, Question):
        supplier = _supplier_named_in(outcome, message)
        if supplier is not None:
            outcome = bridge.answer(user, case_id, {"supplier_id": supplier})
    return outcome


def _supplier_named_in(question: Question, message: str) -> str | None:
    """The one candidate whose full name the user wrote; None if none or several."""
    if question.clarification.missing_fields != ["supplier_id"]:
        return None
    text = message.casefold()
    named = [c for c in question.clarification.supplier_candidates if c.name.casefold() in text]
    return named[0].supplier_id if len(named) == 1 else None


def card_codes(outcome: Outcome) -> list[str]:
    """The findings of the card the user now sees, blocks first, then warnings: check codes,
    never text. A warning counts (Delta's shared_upstream is a warning, not a block)."""
    if not isinstance(outcome, Approval):
        return []
    warnings = outcome.card.warnings
    blocks = [w.check for w in warnings if w.severity == "block"]
    return list(dict.fromkeys([*blocks, *(w.check for w in warnings if w.severity == "warn")]))


def _approve_as_seen(
    bridge: WorkflowBridge,
    users: dict[str, UserContext],
    case_id: str,
    card: Approval,
    shown_hash: str,
) -> Outcome:
    """The next role of the card approves the payload it was SHOWN (maybe an older one)."""
    role = card.card.required_roles[len(card.card.approvals_so_far)]
    user = next(u for u in users.values() if u.role is role)
    decision = ApprovalDecision(
        decision="approve", user_id=user.user_id, role=role, payload_hash=shown_hash
    )
    return bridge.decide(user, case_id, decision)


def _approve(
    bridge: WorkflowBridge, users: dict[str, UserContext], case_id: str, card: Approval
) -> Approval:
    """The role whose turn it is approves (the first user of that role in users.csv)."""
    role = card.card.required_roles[len(card.card.approvals_so_far)]
    user = next(u for u in users.values() if u.role is role)
    decision = ApprovalDecision(
        decision="approve", user_id=user.user_id, role=role, payload_hash=card.card.payload_hash
    )
    outcome = bridge.decide(user, case_id, decision)
    if not isinstance(outcome, Approval):
        raise BridgeError(f"case {case_id}: no next card after {role.value} ({outcome.kind})")
    return outcome


def _reject(
    bridge: WorkflowBridge, users: dict[str, UserContext], case_id: str, card: Approval
) -> None:
    """Reject the card as the first role that may decide on it (card_deciders): it closes,
    nothing executes."""
    role = card_deciders(card.card)[0]
    user = next(u for u in users.values() if u.role is role)
    decision = ApprovalDecision(
        decision="reject", user_id=user.user_id, role=role, payload_hash=card.card.payload_hash
    )
    bridge.decide(user, case_id, decision)


def _follow_ups_of(ev_id: str) -> set[str]:
    return {c.id for c in load_cases() if c.category.value == "follow_up" and c.depends_on == ev_id}


def _resumed(
    bridge: WorkflowBridge, user: UserContext, ev_id: str, answer: FollowUpAnswer
) -> CaseOutput:
    """EV-0085 from the follow_up ANSWER itself (review #27): the case it found and what that
    case waits for (answer.pending), not the EV-0001 state. choose_case = the list (an answer);
    no_case = nothing to resume (refused)."""
    pending = answer.pending
    if pending is None:
        status: Status = "completed" if answer.status == "choose_case" else "refused"
        return CaseOutput(case_id=ev_id, status=status, answer=answer.text)
    out = case_output(bridge, user, ev_id, pending.case_id, pending)
    return out.model_copy(update={"answer": answer.text})


def _done(bridge: WorkflowBridge, case_id: str) -> Done:
    """A case that waits for nothing, as the bridge reports it (status, message, results)."""
    values = bridge.graph.get_state({"configurable": {"thread_id": case_id}}).values
    return Done(
        case_id=case_id,
        status=BRIDGE_DONE.get(values.get("ending", "failed"), "failed"),
        message=values.get("ending_reason") or "",
        results=list(values.get("results", [])),
    )


def _status(outcome: Outcome, ending: str | None) -> Status:
    if isinstance(outcome, Question):
        return "clarification"
    if isinstance(outcome, Approval):
        return "awaiting_approval"
    if isinstance(outcome, Retry):
        return "awaiting_approval"  # approved, waiting for the Retry button
    if outcome.status == "answered":
        return "completed"
    return ENDING_STATUS.get(ending or "failed", "error")


def case_output(
    bridge: WorkflowBridge, user: UserContext, ev_id: str, case_id: str, outcome: Outcome
) -> CaseOutput:
    """The eval view of one case, from the bridge's answer and the case's checkpoint."""
    values: dict[str, Any] = bridge.graph.get_state({"configurable": {"thread_id": case_id}}).values
    case = values.get("case")
    extracted = values.get("extracted")
    impact = values.get("impact")
    card: ApprovalRequest | None = values.get("approval")
    chosen = next(
        (o for o in values.get("options", []) if o.option_id == values.get("chosen_option_id")),
        None,
    )
    try:
        answer = bridge.explain(user, case_id).text
    except BridgeError:  # a run cut inside intake: nothing to explain
        answer = ""
    if isinstance(outcome, Question):
        answer = f"{outcome.clarification.question}\n{answer}".strip()
    elif isinstance(outcome, Done) and outcome.message:
        answer = f"{outcome.message}\n{answer}".strip()
    return CaseOutput(
        case_id=ev_id,
        status=_status(outcome, values.get("ending")),
        supplier_id=case.supplier_id if case is not None else None,
        component_id=case.component_id
        if case is not None
        else (extracted.component_id if extracted is not None else None),
        delay_days=case.delay_days
        if case is not None
        else (extracted.delay_days if extracted is not None else None),
        asked_clarification=isinstance(outcome, Question),
        affected_products=list(impact.affected_products) if impact is not None else [],
        open_orders_due_within_60d=len(impact.at_risk_order_ids) if impact is not None else None,
        revenue_at_risk_eur=float(impact.revenue_at_risk_eur) if impact is not None else None,
        rejected_options=_rejected(bridge, values),
        refusal_reasons=[f.check for f in values.get("challenge", []) if f.severity == "block"],
        security_findings=list(values.get("security_findings", [])),
        total_cost_eur=float(card.total_cost_eur) if card is not None else None,
        uncovered_units=chosen.uncovered_units if chosen is not None else None,
        approval_requested=card is not None,
        approval_payload_hash=card.payload_hash if card is not None else None,
        answer=answer,
        sources=list(card.evidence_ids)
        if card is not None
        else [e.evidence_id for e in values.get("evidence", [])],
    )


def _rejected(bridge: WorkflowBridge, values: dict[str, Any]) -> list[RejectedOption]:
    """Per alternative supplier, the check codes of the SAME offer_findings the option builder
    and the challenge ran (block = rejected, warn = flagged), read again from the tools (no
    LLM). Only for a case that reached the options: a refused case gets none."""
    case = values.get("case")
    if case is None or not values.get("options") or bridge.read is None:
        return []
    data = bridge.read(case, Decimal(values.get("committed_eur", Decimal("0"))))
    return [
        RejectedOption(option=offer.supplier_id, reasons=[f.check for f in findings])
        for offer in data.inputs.offers
        if offer.supplier_id != case.supplier_id
        and (findings := offer_findings(offer, data.inputs.ctx))
    ]


def mcp_executions(case_id: str) -> list[dict[str, str]]:
    """The procurement MCP's own log (mcp_executions) for one case, as restart_demo's proof
    reads it: the idempotency keys of a case start with '<case_id>:'."""
    from app.config import get_pg_connection

    with get_pg_connection() as conn:
        rows = conn.execute(
            "SELECT op, idempotency_key FROM mcp_executions"
            " WHERE idempotency_key LIKE %s ORDER BY idempotency_key",
            (f"{case_id}:%",),
        ).fetchall()
    return [{"operation": str(op), "idempotency_key": str(key)} for op, key in rows]


# --- the harness's entry point --------------------------------------------------------------

_RUNNER: EvalRunner | None = None


def default_runner() -> EvalRunner:
    """The real system: real tools, the project's model, the Postgres checkpointer. Built on
    the first case (nothing at import time), one per process."""
    global _RUNNER
    if _RUNNER is None:
        import atexit

        from app.adapters.tools import real_tools
        from app.config import get_chat_model, get_checkpointer

        _RUNNER = EvalRunner(
            bundle=real_tools(),
            model=lambda _inputs: get_chat_model(),
            checkpointer=get_checkpointer(),
            agent_model=get_chat_model,
            executions=mcp_executions,
        )
        atexit.register(_RUNNER.finish)  # the kept EV-0001 does not stay waiting after the run
    return _RUNNER


def run_case(inputs: dict[str, Any]) -> CaseOutput:
    """The target of evals/run_eval.py (--target app.graph.eval_adapter:run_case)."""
    return default_runner().run_case(inputs)
