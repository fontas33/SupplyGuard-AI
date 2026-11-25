"""execute (the approved steps, once each) and wait_retry (the Retry button). Owner: Workflow.

execute has no interrupt: it runs every approved action with
make_idempotency_key(case_id, approved_hash, step). A TOOL error (TOOL_ERRORS: the service is
down) stops there; the approval is kept and the graph pauses in wait_retry. retry() resumes it
and execute runs again with the SAME keys: the steps that already ran come back
already_executed=True, nothing runs twice. A REFUSED step (success=False: the procurement MCP
checks the stored card, the approvals, the cap, the stock) ends the case as failed with the
server's reason: the same request would be refused again, so no Retry (S3b choice A). A bug
(TypeError, KeyError) is not a tool error: it goes up unchanged (a retry would only repeat it).

Before the first write of every run, the LAST gate (Quality's authorize_execution) re-checks the
real decisions against this card's hash and the policies NOW; every write then sends exactly the
AuthorizedWrite it returned. If it says no, nothing is sent and the case ends blocked (no Retry).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from langgraph.types import interrupt
from pydantic import BaseModel, ValidationError

from app.contracts import (
    ActionResult,
    ApprovalDecision,
    ApprovalRequest,
    AuditEvent,
    CaseStore,
    ProcurementTools,
    TraceStep,
    UserContext,
)
from app.graph.errors import TOOL_ERRORS, gate_reason, refused_with_status
from app.graph.plan import action_line
from app.graph.routes import approval_complete
from app.guardrails.approval import (
    ApprovalRequired,
    AuthorizedWrite,
    NotApprovable,
    authorize_execution,
)

logger = logging.getLogger(__name__)


def executed_step(step: int, line: str, result: ActionResult) -> TraceStep:
    """The trace reads the FLAGS, never the tool's text: failure first, then already done."""
    if not result.success:
        summary = f"Failed: {line}: {result.message}"
    elif result.already_executed:
        summary = f"Already executed, not repeated: {line} ({result.external_id})"
    else:
        summary = f"Executed: {line} ({result.external_id})"
    return TraceStep(node="execute", summary=summary, evidence_ids=[result.idempotency_key])


class ExecuteNode:
    def __init__(self, procurement: ProcurementTools, store: CaseStore) -> None:
        self.procurement = procurement
        self.store = store

    def __call__(self, state: Mapping[str, Any], case_id: str) -> dict[str, Any]:
        # Guard clauses (defense in depth: the router is not the only check).
        card: ApprovalRequest | None = state.get("approval")
        if card is None or not approval_complete(state):  # type: ignore[arg-type]
            raise ValueError(
                f"execute reached on {case_id} without a complete approval of this card. "
                "Hint: only route_after_approve may lead here."
            )
        approved_hash: str = state["approved_hash"]
        writes = self._authorize(state, card, case_id)
        if isinstance(writes, str):
            blocked = TraceStep(node="execute", summary="Blocked: no Retry", reason=writes)
            return {"execution_error": None, "ending": "blocked", "ending_reason": writes,
                    "trace": [blocked]}  # fmt: skip
        results: list[ActionResult] = []
        steps: list[TraceStep] = []
        error: str | None = None
        for step, write in enumerate(writes):
            action = write.action
            line = action_line(step, action)
            try:
                result = self.procurement.execute(
                    action,
                    approval_id=write.approval_id,
                    idempotency_key=write.idempotency_key,
                    approved_by=write.approved_by,
                )
            except TOOL_ERRORS as exc:
                logger.exception("execute: %s step %s: tool error", case_id, step)
                error = f"step {step + 1} ({action.op}): {type(exc).__name__}: {exc}"
                steps.append(TraceStep(node="execute", summary=f"Not executed: {line}: {error}"))
                failed = AuditEvent(
                    case_id=case_id,
                    actor="system",
                    event="action_failed",
                    payload_hash=approved_hash,
                    detail=f"{line}: {type(exc).__name__} (tool error, waiting for Retry)",
                    at=datetime.now(UTC),
                )
                self._best_effort(case_id, self.store.record_audit, failed)
                break
            results.append(result)
            steps.append(executed_step(step, line, result))
            if not result.already_executed:
                self.store.record_audit(
                    AuditEvent(
                        case_id=case_id,
                        actor="system",
                        event="action_executed" if result.success else "action_failed",
                        payload_hash=approved_hash,
                        detail=f"{line}: {result.external_id or result.message}",
                        at=datetime.now(UTC),
                    )
                )
            if not result.success:  # a refusal: failed, never a Retry (S3b choice A)
                lines = [action_line(n, w.action) for n, w in enumerate(writes)]
                reason = refused_with_status(step, action.op, result.message, lines, results)
                logger.warning(
                    "execute: %s step %s refused by the procurement system", case_id, step
                )
                self.store.set_status(case_id, "failed")
                refused = TraceStep(node="execute", summary="Refused: no Retry", reason=reason)
                return {
                    "results": results,
                    "execution_error": None,
                    "ending": "failed",
                    "ending_reason": reason,
                    "trace": [*steps, refused],
                }
        if error is not None:
            self._best_effort(case_id, self._mark_waiting, case_id)
            return {"results": results, "execution_error": error, "trace": steps}
        committed = Decimal(state.get("committed_eur", Decimal("0"))) + card.total_cost_eur
        self.store.set_status(case_id, "executed")
        logger.info("execute: %s all %d steps done", case_id, len(results))
        return {
            "results": results,
            "execution_error": None,
            "committed_eur": committed,
            "ending": "executed",
            "ending_reason": f"All {len(results)} approved actions executed.",
            "trace": steps,
        }

    def _authorize(
        self, state: Mapping[str, Any], card: ApprovalRequest, case_id: str
    ) -> list[AuthorizedWrite] | str:
        """The last gate, once per run before the first write. The writes, or why not (text).

        Stock: the snapshot the card was approved on (stock=None), NOT the live stock. After a
        crash or a Retry, steps of THIS plan may already have run and moved the live stock (a
        kill -9 inside execute leaves no results in the checkpoint), so a live re-check would
        block our own plan. The live stock and "already executed" are the procurement MCP's job
        (its dry-run before the first write, its idempotency keys): the second key is there.
        """
        decisions: list[ApprovalDecision] = list(state.get("decisions", []))
        try:
            return authorize_execution(
                card,
                card.actions,
                decisions,
                affected_supplier_id=state["case"].supplier_id,
                stock=None,
            )
        except (ApprovalRequired, NotApprovable) as exc:
            reason = gate_reason(exc)
            logger.warning("execute: %s blocked by the last gate: %s", case_id, type(exc).__name__)
            audit = AuditEvent(
                case_id=case_id,
                actor="system",
                event="action_failed",
                payload_hash=card.payload_hash,
                detail=reason,
                at=datetime.now(UTC),
            )
            self.store.record_audit(audit)
            return reason

    def _mark_waiting(self, case_id: str) -> None:
        self.store.set_status(case_id, "waiting", waiting_for="execution")

    @staticmethod
    def _best_effort(case_id: str, write: Callable[..., None], *args: Any) -> None:
        """A store write on the tool-error path (rule 98): the store may live on the SAME
        database that just failed. Its own failure is logged, never hides the Retry: the
        checkpoint (approval, error) is what the Retry needs."""
        try:
            write(*args)
        except TOOL_ERRORS:
            logger.exception("execute: %s: case store write failed too (service down?)", case_id)


class RetryAnswer(BaseModel):
    """The resume value of retry(): who pressed the button (login)."""

    login: UserContext


class WaitRetryNode:
    """Pause until Retry. The interrupt carries what failed; the approval stays as it is."""

    def __call__(self, state: Mapping[str, Any], case_id: str) -> dict[str, Any]:
        problem = state.get("execution_error")
        while True:
            raw = interrupt({"kind": "retry", "case_id": case_id, "error": problem})
            try:
                answer = RetryAnswer.model_validate(raw)
            except ValidationError:
                problem = f"{state.get('execution_error')} (invalid retry answer: send the login)"
                continue
            break
        return {
            "execution_error": None,
            "trace": [
                TraceStep(
                    node="execute",
                    summary="Retry: same plan, same hash, same idempotency keys",
                    actor=answer.login.user_id,
                )
            ],
        }
