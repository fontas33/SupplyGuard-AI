"""WorkflowBridge: the ONE object app/ui/ calls (WorkflowBridgeProtocol). Owner: Workflow.

Adapted from the warm-up (helpdesk-lite app/graph/ui_bridge.py). The UI never touches
LangGraph (Command, interrupt, get_state). The UI creates case_id (= thread_id); every method
takes the logged-in user and checks can_see_case FIRST, before anything is read or changed.

    start(user, case_id, text)        -> Question | Approval | Done
    answer(user, case_id, {...})      -> Question | Approval | Done      (None = "don't know")
    decide(user, case_id, decision)   -> Approval (next role / card.error) | Retry | Done
    retry(user, case_id)              -> Retry | Done   (same hash, same keys, no new approval)
    get_pending(user, case_id)        -> Question | Approval | Retry | None   (after a restart)
    list_cases(user)                  -> [CaseSummary]  (CaseStore, filtered by can_see_case)
    explain(user, case_id)            -> Explanation    (from the trace, no LLM)

What leaves the bridge is filtered by the user's scope (app/graph/scope.py): the penalty
exposure is None without finance-confidential. Security findings: the count only; the trace
names the source, never quotes it, and no CSV row text ever reaches an answer (RT-09).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, StateSnapshot

from app.contracts import (
    Approval,
    ApprovalDecision,
    ApprovalRequest,
    AuditEvent,
    BridgeError,
    CaseStore,
    CaseSummary,
    ClarificationRequest,
    Done,
    DoneStatus,
    ExplainStatus,
    Explanation,
    Outcome,
    Question,
    Retry,
    Role,
    TraceStep,
    UserContext,
    WaitingFor,
    can_see_case,
)
from app.graph.errors import TOOL_ERRORS
from app.graph.routes import approval_complete
from app.graph.scope import PENALTY_HIDDEN, can_see_penalty, visible_impact, visible_report
from app.graph.state import WorkflowState

logger = logging.getLogger(__name__)

# What a CaseStore write may raise: unknown case (ValueError) or the store is down.
STORE_ERRORS: tuple[type[Exception], ...] = (ValueError, *TOOL_ERRORS)

Waiting = Question | Approval | Retry

WAITING_FOR: dict[str, WaitingFor] = {
    "question": "clarification",
    "approval": "approval",
    "retry": "execution",
}
NEXT_STEP_HINT = {
    "question": "answer() it first",
    "approval": "decide() it first",
    "retry": "retry() the approved steps first",
}
# How the graph ended -> what the UI shows. blocked = no plan could pass the rules: nothing ran.
DONE_STATUS: dict[str, DoneStatus] = {
    "executed": "executed",
    "rejected": "rejected",
    "refused": "refused",
    "blocked": "failed",
    "failed": "failed",
}


def _config(case_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": case_id}}


def _require_id(case_id: str) -> None:
    if not isinstance(case_id, str) or not case_id.strip():
        raise BridgeError(
            f"case_id is empty (got {case_id!r}).", hint="the UI creates it with str(uuid4())"
        )


def step_line(step: TraceStep) -> str:
    """One trace step as a line: summary, why, by whom."""
    line = step.summary
    if step.reason and step.reason not in line:
        line += f": {step.reason}"
    if step.actor:
        line += f" (by {step.actor})"
    return line


def explanation_text(
    steps: list[TraceStep],
    status: ExplainStatus,
    waiting_for: WaitingFor | None,
    findings: int,
    penalty_hidden: bool,
) -> str:
    """The numbered chat text, built by code from the trace only (an LLM could invent steps)."""
    lines = ["What I did in this case:"]
    lines += [f"{n}. {step_line(step)}" for n, step in enumerate(steps, start=1)]
    if findings:
        lines.append(f"Security: {findings} finding(s) reported and ignored (not followed).")
    if penalty_hidden:
        lines.append(PENALTY_HIDDEN)
    lines.append(f"Now waiting for: {waiting_for}." if waiting_for else f"Status: {status}.")
    return "\n".join(lines)


class WorkflowBridge:
    """Start, answer, decide, retry and read cases. Sync: the UI wraps it with cl.make_async."""

    def __init__(self, graph: CompiledStateGraph[WorkflowState], store: CaseStore) -> None:
        self.graph = graph
        self.store = store

    # --- calls that move the graph ----------------------------------------------------------

    def start(self, user: UserContext, case_id: str, text: str) -> Outcome:
        """A NEW case. A case_id in use = BridgeError (the UI makes a new one per incident)."""
        _require_id(case_id)
        if user.role is Role.VIEWER:
            raise BridgeError(
                f"{user.user_id} is a viewer and cannot open cases.",
                hint="log in with an operational role",
            )
        if not text.strip():
            raise BridgeError("The message is empty.", hint="do not call start() for blank input")
        if self._values(case_id):
            raise BridgeError(
                f"case {case_id} exists.", hint="create a new case_id per incident (str(uuid4()))"
            )
        logger.info("bridge.start: case %s by %s", case_id, user.user_id)
        new: WorkflowState = {"messages": [HumanMessage(text)], "user": user}
        self._invoke(case_id, new)
        return self._outcome(user, case_id)

    def answer(self, user: UserContext, case_id: str, answers: Mapping[str, str | None]) -> Outcome:
        """Reply to a Question, e.g. {"supplier_id": "S001"}; None = "don't know"."""
        pending = self.get_pending(user, case_id)
        if not isinstance(pending, Question):
            raise self._not_waiting(case_id, pending, "an answer")
        if not answers:  # Command(resume={}) is ignored: the graph would stay stuck
            raise BridgeError(
                "The answer is empty.",
                hint='send None for "don\'t know", e.g. {"supplier_id": None}, never {}',
            )
        logger.info("bridge.answer: case %s, fields %s", case_id, sorted(answers))
        self._invoke(case_id, Command(resume=dict(answers)))
        return self._outcome(user, case_id)

    def decide(self, user: UserContext, case_id: str, decision: ApprovalDecision) -> Outcome:
        """Approve / reject / change the card that waits. A wrong role or a stale hash comes
        back as the same card with card.error (the graph checks it, not the UI)."""
        pending = self.get_pending(user, case_id)
        if isinstance(pending, Retry):
            done = [r for r in self._values(case_id).get("results", []) if r.success]
            raise BridgeError(
                f"case {case_id} is approved and waits for execution "
                f"({len(done)} step(s) already executed): it cannot be decided again.",
                hint="call retry(): same plan, same hash, same keys. A change would be a new hash "
                "= new idempotency keys = a second execution",
            )
        if not isinstance(pending, Approval):
            raise self._not_waiting(case_id, pending, "a decision")
        logger.info("bridge.decide: case %s, %s by %s", case_id, decision.decision, user.user_id)
        answer = {
            "login": user.model_dump(mode="json"),
            "decision": decision.model_dump(mode="json"),
        }
        self._invoke(case_id, Command(resume=answer))
        return self._outcome(user, case_id)

    def retry(self, user: UserContext, case_id: str) -> Outcome:
        """Run again the approved steps that did not execute: same hash, same keys."""
        pending = self.get_pending(user, case_id)
        if not isinstance(pending, Retry):
            raise self._not_waiting(case_id, pending, "a retry")
        logger.info("bridge.retry: case %s by %s", case_id, user.user_id)
        config = _config(case_id)
        if self.graph.get_state(config).interrupts:  # paused in wait_retry (a tool error)
            self._invoke(case_id, Command(resume={"login": user.model_dump(mode="json")}))
        else:  # the app died inside execute: continue from the checkpoint
            self._invoke(case_id, None)
        return self._outcome(user, case_id)

    # --- read only --------------------------------------------------------------------------

    def get_pending(self, user: UserContext, case_id: str) -> Waiting | None:
        """What the case waits for (the SAME question, card or retry as before), or None."""
        snapshot = self._visible(user, case_id)
        return self._pending(user, case_id, snapshot)

    def list_cases(self, user: UserContext) -> list[CaseSummary]:
        """The user's visible cases (CaseStore filters with can_see_case), newest first."""
        return self.store.list_cases(user)

    def explain(self, user: UserContext, case_id: str) -> Explanation:
        """ "What did you do?": from the trace, read-only, never starts anything."""
        snapshot = self._visible(user, case_id)
        values = snapshot.values
        waiting = self._pending(user, case_id, snapshot)
        status: ExplainStatus
        waiting_for: WaitingFor | None = None
        if waiting is not None:
            status, waiting_for = "waiting", WAITING_FOR[waiting.kind]
        else:
            status = self._done_status(case_id, values)
        steps: list[TraceStep] = list(values.get("trace", []))
        findings = len(values.get("security_findings", []))
        hidden = values.get("impact") is not None and not can_see_penalty(user)
        return Explanation(
            case_id=case_id,
            status=status,
            waiting_for=waiting_for,
            steps=steps,
            text=explanation_text(steps, status, waiting_for, findings, hidden),
        )

    # --- helpers ----------------------------------------------------------------------------

    def _invoke(self, case_id: str, payload: Any) -> None:
        """Run the graph. A bug (any error outside TOOL_ERRORS) is NOT a Retry: the case is
        marked failed (state, CaseStore, audit) and the UI gets a BridgeError.

        A tool error never reaches here (execute catches it -> wait_retry). A real kill of the
        process runs no code at all: the checkpoint stays before/inside execute and a new
        process reads it as Retry(error=None) (EV-0088). Only an exception we SEE is a bug.
        """
        try:
            self.graph.invoke(payload, _config(case_id))
        except BridgeError:
            raise
        except TOOL_ERRORS:  # not from a node (execute catches them): the checkpointer is down
            raise
        except Exception as exc:
            logger.exception("bridge: case %s stopped on a bug", case_id)
            self._mark_failed(case_id, type(exc).__name__)
            raise BridgeError(
                f"case {case_id} stopped on an internal error ({type(exc).__name__}) and is "
                "marked failed. Nothing more runs in it.",
                hint="this is a bug, not a temporary error: Retry would repeat it. "
                "The server log has the details; open a new case after the fix",
            ) from exc

    def _mark_failed(self, case_id: str, error_type: str) -> None:
        """The case ends as failed: ending in the state (graph at END: as_node="report", so
        nothing resumes it), status + audit in the CaseStore. Never the exception text."""
        reason = f"internal error: {error_type}"
        self.graph.update_state(
            _config(case_id),
            {
                "ending": "failed",
                "ending_reason": reason,
                "execution_error": None,
                "trace": [
                    TraceStep(node="report", summary="Stopped: internal error", reason=reason)
                ],
            },
            as_node="report",
        )
        values = self._values(case_id)
        approval: ApprovalRequest | None = values.get("approval")
        try:  # the store may not know the case yet (a bug before investigate created it)
            self.store.set_status(case_id, "failed")
            self.store.record_audit(
                AuditEvent(
                    case_id=case_id,
                    actor="system",
                    event="action_failed",
                    payload_hash=approval.payload_hash if approval else None,
                    detail=f"{reason} (a bug, not a tool error: no Retry)",
                    at=datetime.now(UTC),
                )
            )
        except STORE_ERRORS:
            logger.exception("bridge: case %s could not be marked failed in the CaseStore", case_id)

    def _values(self, case_id: str) -> dict[str, Any]:
        values: dict[str, Any] = self.graph.get_state(_config(case_id)).values
        return values

    def _visible(self, user: UserContext, case_id: str) -> StateSnapshot:
        """Access check FIRST, in code: an unknown case and a hidden case give the same kind
        of error before anything is read out or changed."""
        _require_id(case_id)
        snapshot = self.graph.get_state(_config(case_id))
        owner: UserContext | None = snapshot.values.get("user")
        if owner is None:
            raise BridgeError(f"unknown case {case_id}.", hint="call start() first")
        if not can_see_case(user, owner.user_id):
            raise BridgeError(
                f"case {case_id} is not visible to {user.user_id} ({user.role.value}).",
                hint="only its creator or a case-wide role (PM, coordinator, FC, FD) may open it",
            )
        return snapshot

    def _pending(self, user: UserContext, case_id: str, snapshot: StateSnapshot) -> Waiting | None:
        values = snapshot.values
        if snapshot.interrupts:
            node = snapshot.next[0] if snapshot.next else None
            value = snapshot.interrupts[0].value
            if node == "clarify":
                return Question(
                    case_id=case_id, clarification=ClarificationRequest.model_validate(value)
                )
            if node == "approve":
                card = ApprovalRequest.model_validate(value)
                option = next(
                    o for o in values["options"] if o.option_id == values["chosen_option_id"]
                )
                return Approval(
                    case_id=case_id,
                    card=card,
                    option=option,
                    impact=visible_impact(user, values["impact"]),
                )
            if node == "wait_retry":
                return self._retry(case_id, values, error=value.get("error"))
            raise BridgeError(
                f"case {case_id} waits on an unknown interrupt in node {node!r}.",
                hint="only clarify, approve and wait_retry interrupt",
            )
        if snapshot.next == ("execute",):  # approved, the app died before/inside execute
            if not approval_complete(values):  # type: ignore[arg-type]
                raise BridgeError(
                    f"case {case_id} stopped before execute without a complete approval.",
                    hint="it cannot run; start a new case",
                )
            return self._retry(case_id, values, error=None)
        return None

    @staticmethod
    def _retry(case_id: str, values: Mapping[str, Any], *, error: str | None) -> Retry:
        return Retry(
            case_id=case_id,
            card=values["approval"],
            approved_by=list(values["approvers"]),
            error=error,
        )

    @staticmethod
    def _done_status(case_id: str, values: Mapping[str, Any]) -> DoneStatus:
        ending = values.get("ending")
        if ending not in DONE_STATUS:
            raise BridgeError(
                f"case {case_id} is not waiting and has no ending ({ending!r}).",
                hint="the graph must end in refuse or report; check the trace",
            )
        return DONE_STATUS[ending]

    def _outcome(self, user: UserContext, case_id: str) -> Outcome:
        snapshot = self.graph.get_state(_config(case_id))
        waiting = self._pending(user, case_id, snapshot)
        if waiting is not None:
            return waiting
        values = snapshot.values
        return Done(
            case_id=case_id,
            status=self._done_status(case_id, values),
            message=values.get("ending_reason") or "",
            results=list(values.get("results", [])),
            report=visible_report(user, values.get("report")),
            trace=list(values.get("trace", [])),
        )

    @staticmethod
    def _not_waiting(case_id: str, pending: Waiting | None, wanted: str) -> BridgeError:
        if pending is None:
            return BridgeError(
                f"case {case_id} is not waiting for {wanted} (it is finished).",
                hint="explain() tells what happened",
            )
        return BridgeError(
            f"case {case_id} is not waiting for {wanted} "
            f"(it waits for {WAITING_FOR[pending.kind]}).",
            hint=NEXT_STEP_HINT[pending.kind],
        )
