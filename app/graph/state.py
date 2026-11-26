"""The Workflow's graph state: the shared IncidentState plus the fields only the nodes need.

Owner: Workflow. What a node needs in order to DECIDE is a state field, never read back from
the trace (the trace is for 'what did you do?'). Every extra field is optional (total=False)
and holds only contract types or plain values, so the checkpointer can store it.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

from langchain_core.runnables import RunnableConfig

from app.contracts import ApprovalDecision, ChallengeFinding, IncidentState, ProcurementAction

# failed = a bug (not a tool error) stopped the run: the bridge marks it, nothing resumes it.
Ending = Literal["refused", "blocked", "rejected", "executed", "failed"]
LastDecision = Literal["approve", "reject", "change"]


class WorkflowState(IncidentState, total=False):
    plan: list[ProcurementAction]  # the actions of the current card (changes edit these)
    chosen_option_id: str
    last_decision: LastDecision | None  # newest accepted decision on THIS card
    # The approvals of THIS card exactly as given (login role, card hash): the last gate before
    # a write (authorize_execution) re-checks THESE, not a list rebuilt from approvers (S3b A).
    decisions: list[ApprovalDecision]
    execution_error: str | None  # the tool error of the last execute run (-> Retry)
    committed_eur: Decimal  # approved and executed so far in this case (cap: RT-07)
    ending: Ending  # how the case ended, for the report and the bridge
    ending_reason: str  # why, one line (refusal text, blocking check, reject comment)
    # The evidence agent's source conflicts as "warn" findings (Quality's resolve_conflict):
    # shown on every card of the case (card.warnings); never in the payload_hash (review S4, 5A).
    source_findings: list[ChallengeFinding]


def get_case_id(config: RunnableConfig) -> str:
    """The case id = the thread_id of the run. Missing = error, never a silent new thread."""
    thread_id = config.get("configurable", {}).get("thread_id")
    if not isinstance(thread_id, str) or not thread_id.strip():
        raise ValueError(
            f"missing thread_id in the run config (got {thread_id!r}). "
            'Hint: invoke with {"configurable": {"thread_id": case_id}}: one thread per case.'
        )
    return thread_id
