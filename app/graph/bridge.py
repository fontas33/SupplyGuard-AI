"""WorkflowBridge: the ONE object app/ui/ calls (WorkflowBridgeProtocol). Owner: Workflow.

Adapted from the warm-up (helpdesk-lite app/graph/ui_bridge.py). The UI never touches
LangGraph (Command, interrupt, get_state). The UI creates case_id (= thread_id); every method
takes the logged-in user and checks can_see_case FIRST, before anything is read or changed.

    start(user, case_id, text)        -> Question | Approval | Done   (same user + message
                                         again on a case a model error cut: continues it)
    answer(user, case_id, {...})      -> Question | Approval | Done      (None = "don't know")
    decide(user, case_id, decision)   -> Approval (next role / card.error) | Retry | Done
    retry(user, case_id)              -> Retry | Done   (same hash, same keys, no new approval)
    get_pending(user, case_id)        -> Question | Approval | Retry | None   (after a restart)
    list_cases(user)                  -> [CaseSummary]  (CaseStore, filtered by can_see_case)
    explain(user, case_id)            -> Explanation    (from the trace, no LLM)
    follow_up(user, case_id, kind)    -> FollowUpAnswer (EV-0082..0085: state + calc, no LLM)

What leaves the bridge is filtered by the user's scope (app/graph/scope.py): the penalty
exposure is None without finance-confidential. Every public method's answer also goes through
Quality's redact_answer (@answers_in_scope): no finance-confidential text without the scope.
Security findings: the count only; the trace names the source, never quotes it, and no CSV row
text ever reaches an answer (RT-09).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any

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
    FollowUpAnswer,
    FollowUpKind,
    Outcome,
    Question,
    Retry,
    Role,
    TraceStep,
    UserContext,
    WaitingFor,
    can_see_case,
)
from app.graph.agent_evidence import NODE as EVIDENCE_NODE
from app.graph.agent_evidence import skipped_on_resume
from app.graph.errors import (
    MODEL_ERRORS,
    TOOL_ERRORS,
    failed_reason,
    internal_error,
    model_unavailable,
)
from app.graph.follow_up import (
    answer_on_case,
    answer_resume,
    case_view,
    check_arguments,
    waits_for_user,
)
from app.graph.plan import CaseReader
from app.graph.routes import approval_complete
from app.graph.scope import (
    PENALTY_HIDDEN,
    can_see_penalty,
    case_not_available,
    visible_impact,
    visible_report,
)
from app.graph.state import WorkflowState
from app.guardrails.access import answers_in_scope
from app.guardrails.tracing import case_tracing, trace_config

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel
    from langgraph.types import Checkpointer

    from app.adapters.tools import ToolBundle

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
# The nodes get_pending may FINISH after a restart: none of them calls an LLM, so the method the
# Interface treats as read-only never calls a model (cost, latency, a second extraction). A run
# cut at any other node is NOT continued there: intake calls the model (-> None + a log line, the
# user sends the message again: a new case); execute / wait_retry are a Retry (the user decides).
# S4: the Deep Agent node calls an LLM too, so it stays OUT of this set (one place to edit).
NODES_WITHOUT_LLM: frozenset[str] = frozenset(
    {"clarify", "investigate", "options", "challenge", "approve", "report", "refuse"}
)
# LLM nodes get_pending may SKIP on resume: it writes this output in the node's place (no model
# call) and goes on. Only for a node whose LLM adds nothing the card's numbers depend on (S4,
# choice A: the evidence agent; without it the card has investigate's evidence, same hash).
# intake is NOT here: without its extraction there is no case to continue.
SKIPPED_ON_RESUME: dict[str, Callable[[], dict[str, Any]]] = {
    EVIDENCE_NODE: lambda: {"trace": [skipped_on_resume()]},
}
CUT_IN_LLM_NODE = "stopped while the model read the message (at {nodes}); nothing else ran"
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
    simulated: Sequence[str] = (),
) -> str:
    """The numbered chat text, built by code from the trace only (an LLM could invent steps)."""
    lines = ["What I did in this case:"]
    lines += [f"{n}. {step_line(step)}" for n, step in enumerate(steps, start=1)]
    if findings:
        lines.append(f"Security: {findings} finding(s) reported and ignored (not followed).")
    if penalty_hidden:
        lines.append(PENALTY_HIDDEN)
    if simulated:
        lines.append(f"Not a real system yet: {'; '.join(simulated)}.")
    lines.append(f"Now waiting for: {waiting_for}." if waiting_for else f"Status: {status}.")
    return "\n".join(lines)


class WorkflowBridge:
    """Start, answer, decide, retry and read cases. Sync: the UI wraps it with cl.make_async."""

    def __init__(
        self,
        graph: CompiledStateGraph[WorkflowState],
        store: CaseStore,
        simulated: Sequence[str] = (),
        *,
        read: CaseReader | None = None,
    ) -> None:
        self.graph = graph
        self.store = store
        # The graph's reader (tools, no LLM): follow_up() recomputes with it. None = a bridge
        # without tools (old tests): follow_up() on a case says so (BridgeError), never guesses.
        self.read = read
        # One lock per case: two tabs on the same case never continue a cut run twice.
        self._case_locks: dict[str, threading.Lock] = {}
        self._case_locks_guard = threading.Lock()
        # e.g. "graph: simulated" (a fake part): shown by explain(), never a silent fake in the demo
        self.simulated = list(simulated)

    @classmethod
    def real(
        cls,
        *,
        tools: ToolBundle | None = None,
        model: BaseChatModel | None = None,
        checkpointer: Checkpointer | None = None,
        agent_model: BaseChatModel | None = None,
    ) -> WorkflowBridge:
        """The app's bridge: real_tools(), the Postgres checkpointer, get_chat_model().

        One per process. A restart = a new WorkflowBridge on the same Postgres: it reads the
        paused cases from the checkpoints. Tests pass a fake model (never a real LLM) and their
        own checkpointer; nothing here is called at import time.

        agent_model (S4): the evidence Deep Agent's model. When the bridge makes the model
        itself (model=None), the agents get the same get_chat_model(); a caller that passes its
        own model and no agent_model gets the agent OFF (deterministic evidence only).
        """
        from app.adapters.tools import real_tools

        if tools is None:
            tools = real_tools()
        if model is None:
            from app.config import get_chat_model

            model = get_chat_model()
            if agent_model is None:
                agent_model = model
        if checkpointer is None:
            from app.config import get_checkpointer

            checkpointer = get_checkpointer()
        from app.platform.case_store import PostgresCaseStore

        if isinstance(tools.store, PostgresCaseStore):
            tools.store.setup()  # Platform's tables (IF NOT EXISTS, under a lock): safe each start
        graph = tools.compile(model=model, checkpointer=checkpointer, agent_model=agent_model)
        return cls(graph, tools.store, simulated=tools.simulated_notice(), read=tools.case_reader())

    # --- calls that move the graph ----------------------------------------------------------

    @answers_in_scope
    def start(self, user: UserContext, case_id: str, text: str) -> Outcome:
        """A NEW case. A case_id in use = BridgeError (the UI makes a new one per incident).

        One exception (S5-fix, choice A): the SAME user sends the SAME message again to a case
        whose run was cut (a model error, MODEL_ERRORS, or a crash: no ending, not waiting).
        Then the run continues from its checkpoint, same case_id: "press again" after Azure
        did not answer. Anyone else, or another message, gets the usual "not available"."""
        _require_id(case_id)
        if user.role is Role.VIEWER:
            raise BridgeError(
                f"{user.user_id} is a viewer and cannot open cases.",
                hint="log in with an operational role",
            )
        if not text.strip():
            raise BridgeError("The message is empty.", hint="do not call start() for blank input")
        existing = self.graph.get_state(_config(case_id))
        if existing.values:
            if not self._sent_again(user, text, existing):  # same text as a hidden case
                raise case_not_available(user, case_id, "start() on a case_id in use")
            with self._case_lock(case_id):  # two clicks: the second finds it finished
                snapshot = self.graph.get_state(_config(case_id))
                if self._cut(snapshot):
                    logger.warning(
                        "bridge.start: case %s was cut at %s; the same message again continues it",
                        case_id,
                        snapshot.next,
                    )
                    self._invoke(user, case_id, None, step="start")
            return self._outcome(user, case_id)
        logger.info("bridge.start: case %s by %s", case_id, user.user_id)
        new: WorkflowState = {"messages": [HumanMessage(text)], "user": user}
        self._invoke(user, case_id, new, step="start")
        return self._outcome(user, case_id)

    @answers_in_scope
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
        self._invoke(user, case_id, Command(resume=dict(answers)), step="answer")
        return self._outcome(user, case_id)

    @answers_in_scope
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
        self._invoke(user, case_id, Command(resume=answer), step="decide")
        return self._outcome(user, case_id)

    @answers_in_scope
    def retry(self, user: UserContext, case_id: str) -> Outcome:
        """Run again the approved steps that did not execute: same hash, same keys."""
        pending = self.get_pending(user, case_id)
        if not isinstance(pending, Retry):
            raise self._not_waiting(case_id, pending, "a retry")
        logger.info("bridge.retry: case %s by %s", case_id, user.user_id)
        config = _config(case_id)
        if self.graph.get_state(config).interrupts:  # paused in wait_retry (a tool error)
            login = {"login": user.model_dump(mode="json")}
            self._invoke(user, case_id, Command(resume=login), step="retry")
        else:  # the app died inside execute: continue from the checkpoint
            self._invoke(user, case_id, None, step="retry")
        return self._outcome(user, case_id)

    # --- read only --------------------------------------------------------------------------

    @answers_in_scope
    def get_pending(self, user: UserContext, case_id: str) -> Waiting | None:
        """What the case waits for (the SAME question, card or retry as before), or None.

        After a restart: a run that was cut BEFORE any approval in a node WITHOUT an LLM
        (NODES_WITHOUT_LLM, e.g. inside investigate, after the graph query) is finished here
        once, from its checkpoint, so the user gets the card without being asked again. A run
        cut inside the evidence agent (SKIPPED_ON_RESUME) is finished too, WITHOUT the agent:
        the trace says "evidence agent skipped on resume", the card has the same hash. Safe:
        before approval nothing is written outside the case store, and investigate does not
        create the case twice (S3 choice A). No model is ever called here: a run cut inside
        intake (the LLM) gives None and a log line; the user sends the message again.
        A run cut at execute is NOT continued here: that is a Retry (the user decides).

        Two tabs on the same case: a lock per case_id around the continuation, and the state
        is read AGAIN inside it, so the second tab finds the run finished and only reads it.
        LIMITATION: the lock lives in this process (one Chainlit process in the demo). Several
        processes on the same Postgres are not covered.
        """
        snapshot = self._visible(user, case_id)
        if not self._cut(snapshot):
            return self._pending(user, case_id, snapshot)
        if not self._resumable(snapshot):
            logger.warning(
                "bridge: case %s was cut at %s (an LLM node): not continued by get_pending; "
                "the user sends the message again",
                case_id,
                snapshot.next,
            )
            return None
        with self._case_lock(case_id):
            snapshot = self.graph.get_state(_config(case_id))  # another tab may have finished it
            if self._cut(snapshot) and self._resumable(snapshot):
                logger.warning(
                    "bridge: case %s was cut at %s; continuing it", case_id, snapshot.next
                )
                self._skip_llm_nodes(case_id, snapshot)
                self._invoke(user, case_id, None, step="resume")  # a bug here: failed too (#15)
                snapshot = self.graph.get_state(_config(case_id))
        return self._pending(user, case_id, snapshot)

    @answers_in_scope
    def list_cases(self, user: UserContext) -> list[CaseSummary]:
        """The user's visible cases (CaseStore filters with can_see_case), newest first."""
        return self.store.list_cases(user)

    @answers_in_scope
    def explain(self, user: UserContext, case_id: str) -> Explanation:
        """ "What did you do?": from the trace, read-only, never starts anything."""
        snapshot = self._visible(user, case_id)
        values = snapshot.values
        if self._cut(snapshot) and not self._resumable(snapshot):  # cut inside intake: no ending
            raise BridgeError(
                f"case {case_id} {CUT_IN_LLM_NODE.format(nodes=', '.join(snapshot.next))}.",
                hint="send the message again: it starts a new case",
            )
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
            text=explanation_text(steps, status, waiting_for, findings, hidden, self.simulated),
        )

    @answers_in_scope
    def follow_up(
        self,
        user: UserContext,
        case_id: str | None,
        question: FollowUpKind,
        *,
        supplier: str | None = None,
        new_cap_eur: Decimal | None = None,
    ) -> FollowUpAnswer:
        """Read-only follow-up (rule 102, app/graph/follow_up.py). Reads the checkpoint with
        graph.get_state only: never invoke/stream/update_state, so no new checkpoint, no new
        card or hash and no model call, even while a card waits (for this user or another
        role). The calc reads the tools again through the graph's own CaseReader."""
        check_arguments(question, case_id, supplier, new_cap_eur)
        if question is FollowUpKind.RESUME_LATEST:
            return answer_resume(self._waiting_for(user))
        assert case_id is not None  # check_arguments: every other kind needs one
        snapshot = self._visible(user, case_id)  # access FIRST, before anything is read
        view = case_view(case_id, snapshot.values)
        if self.read is None:
            raise BridgeError(
                "this bridge has no case reader, so it cannot recompute a follow-up.",
                hint="build it with WorkflowBridge.real() or pass read=tools.case_reader()",
            )
        try:
            data = self.read(view.case, view.card.committed_eur)
        except TOOL_ERRORS as exc:  # a service down: say so, never an answer from old numbers
            logger.warning("follow-up: case %s, data unavailable: %s", case_id, type(exc).__name__)
            raise BridgeError(
                "The data services did not answer, so I cannot recompute right now.",
                hint="try again in a moment; the case and its card are unchanged",
            ) from exc
        logger.info("bridge.follow_up: case %s, %s by %s", case_id, question.value, user.user_id)
        return answer_on_case(
            question,
            view,
            data,
            supplier=supplier,
            new_cap_eur=new_cap_eur,
            policies=self.read.policies,
            user=user,
        )

    def _waiting_for(self, user: UserContext) -> list[tuple[CaseSummary, Waiting]]:
        """The visible cases that wait for THIS user now, read from the checkpoints (get_state
        only: a case cut mid-run is listed as it is, get_pending continues it)."""
        found: list[tuple[CaseSummary, Waiting]] = []
        for summary in self.store.list_cases(user):
            if summary.waiting_for is None:
                continue
            snapshot = self.graph.get_state(_config(summary.case_id))
            owner: UserContext | None = snapshot.values.get("user")
            if owner is None or not can_see_case(user, owner.user_id):
                continue
            try:
                pending = self._pending(user, summary.case_id, snapshot)
            except BridgeError:
                logger.exception("follow-up: case %s has an unreadable wait", summary.case_id)
                continue
            if pending is not None and waits_for_user(user, owner.user_id, pending):
                found.append((summary, pending))
        return found

    # --- helpers ----------------------------------------------------------------------------

    def _invoke(self, user: UserContext, case_id: str, payload: Any, *, step: str) -> None:
        """Run the graph. A bug (any error outside TOOL_ERRORS) is NOT a Retry: the case is
        marked failed (state, CaseStore, audit) and the UI gets a BridgeError.

        A tool error never reaches here (execute catches it -> wait_retry). A real kill of the
        process runs no code at all: the checkpoint stays before/inside execute and a new
        process reads it as Retry(error=None) (EV-0088). Only an exception we SEE is a bug.
        """
        try:
            # durability="sync": each checkpoint is IN Postgres before the next step starts.
            # LangGraph's default ("async") writes it in the background while execute already
            # runs: a kill -9 there lost the "approved, go to execute" checkpoint and the case
            # was silently forgotten (S3b step 4, real SIGKILL). Costs one wait per step.
            config = trace_config(case_id, user_id=user.user_id, step=step)  # one thread per case
            # LangSmith only through Quality's redacting client (PRO-10), and nothing at all when
            # LANGSMITH_TRACING is off: covers the evidence agent and its subagents too.
            with case_tracing():
                self.graph.invoke(payload, config, durability="sync")
        except BridgeError:
            raise
        except MODEL_ERRORS as exc:  # Azure did not answer: temporary, NOT failed (S5-fix)
            logger.warning(
                "bridge: case %s, the model service did not answer (%s); kept at its checkpoint",
                case_id,
                type(exc).__name__,
            )
            raise model_unavailable(case_id, exc) from exc
        except TOOL_ERRORS:  # not from a node (execute catches them): the checkpointer is down
            raise
        except Exception as exc:
            logger.exception("bridge: case %s stopped on a bug", case_id)
            self._mark_failed(case_id, failed_reason(exc))
            raise internal_error(case_id, exc) from exc

    def _mark_failed(self, case_id: str, reason: str) -> None:
        """The case ends as failed: ending in the state (graph at END: as_node="report", so
        nothing resumes it), status + audit in the CaseStore. Never the exception text."""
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
        if values.get("case") is None:  # cut before investigate (e.g. intake's LLM call failed):
            # the CaseStore never had this case. Expected, so one line, not a traceback that
            # reads like a second crash (eval run, S5 step 3).
            logger.warning("bridge: case %s failed before it reached the CaseStore", case_id)
            return
        approval: ApprovalRequest | None = values.get("approval")
        try:  # the store row should exist (investigate created it); a store error is logged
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

    def _case_lock(self, case_id: str) -> threading.Lock:
        with self._case_locks_guard:
            return self._case_locks.setdefault(case_id, threading.Lock())

    def _sent_again(self, user: UserContext, text: str, snapshot: StateSnapshot) -> bool:
        """start() again on a cut run by its owner with its first message (see start)."""
        owner: UserContext | None = snapshot.values.get("user")
        messages: Sequence[Any] = snapshot.values.get("messages") or ()
        return (
            self._cut(snapshot)
            and owner is not None
            and owner.user_id == user.user_id
            and bool(messages)
            and messages[0].content == text
        )

    @staticmethod
    def _cut(snapshot: StateSnapshot) -> bool:
        """The run stopped between steps (a crash), not at an interrupt, and not at execute."""
        return bool(snapshot.next) and not snapshot.interrupts and "execute" not in snapshot.next

    @staticmethod
    def _resumable(snapshot: StateSnapshot) -> bool:
        """Every node the cut run would continue with runs without an LLM (or is skipped)."""
        return set(snapshot.next) <= NODES_WITHOUT_LLM | SKIPPED_ON_RESUME.keys()

    def _skip_llm_nodes(self, case_id: str, snapshot: StateSnapshot) -> None:
        """Write the skip output AS the LLM node (update_state(as_node=...)): LangGraph then
        sees the node done and the run goes on with the next one (options). No model call."""
        for node in snapshot.next:
            if node in SKIPPED_ON_RESUME:
                logger.warning("bridge: case %s: %s skipped on resume (no LLM)", case_id, node)
                self.graph.update_state(_config(case_id), SKIPPED_ON_RESUME[node](), as_node=node)

    def _values(self, case_id: str) -> dict[str, Any]:
        values: dict[str, Any] = self.graph.get_state(_config(case_id)).values
        return values

    def _visible(self, user: UserContext, case_id: str) -> StateSnapshot:
        """Access check FIRST, in code, before anything is read out or changed. An unknown
        case and a hidden case give the SAME error text (case_not_available)."""
        _require_id(case_id)
        snapshot = self.graph.get_state(_config(case_id))
        owner: UserContext | None = snapshot.values.get("user")
        if owner is None:
            raise case_not_available(user, case_id, "unknown case")
        if not can_see_case(user, owner.user_id):
            raise case_not_available(user, case_id, f"not visible to role {user.role.value}")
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
