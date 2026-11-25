"""report: the last node of every case that reached investigate. Owner: Workflow.

No interrupt here, so the writes run once: the final status (blocked -> failed), the audit
event case_closed and, for an EXECUTED case only, CaseMemory.save_summary (the memory holds
approved summaries; a rejected or blocked plan is not one).

The summary text goes to every user who may see the case, so it carries the revenue at risk
(exposure, not loss) and NEVER the penalty: that number is finance-confidential and only the
structured impact carries it (the bridge hides it per user, app/graph/scope.py).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from langchain_core.messages import AIMessage

from app.contracts import (
    ActionResult,
    ApprovalRequest,
    AuditEvent,
    CaseMemory,
    CaseStore,
    Evidence,
    Impact,
    IncidentCase,
    IncidentReport,
    RecoveryOption,
    TraceStep,
)

logger = logging.getLogger(__name__)

PENALTY_NOTE = "Penalty exposure: counted apart from revenue (finance-confidential)."


def rejected_options(
    options: list[RecoveryOption], chosen: str | None, ending: str | None, reason: str
) -> dict[str, list[str]]:
    """Every option that did not run, with why: not feasible (its own reasons), or the chosen
    one when a person rejected it or a rule blocked it (the ending reason)."""
    out = {o.option_id: list(o.rejected_reasons) for o in options if not o.feasible}
    if chosen is not None and ending in ("rejected", "blocked"):
        out[chosen] = [*out.get(chosen, []), reason]
    return out


def report_summary(
    case: IncidentCase,
    impact: Impact,
    ending: str,
    reason: str,
    results: list[ActionResult],
    planned: int | None = None,
) -> str:
    """planned = the approved steps (the card): after a refusal, results stop early, so
    "1 of 3" counts the plan, not only what was sent. The reason names each step."""
    done = [r for r in results if r.success]
    total = planned if planned is not None else len(results)
    return "\n".join(
        [
            f"Case {case.case_id}: supplier {case.supplier_id}, component {case.component_id}, "
            f"{case.delay_days} days late.",
            f"Impact: {impact.uncovered_units:,} units uncovered, first stockout day "
            f"{impact.first_stockout_day}, {len(impact.at_risk_order_ids)} orders at risk.",
            f"Revenue at risk: EUR {impact.revenue_at_risk_eur:,} (exposure, not expected loss).",
            PENALTY_NOTE,
            f"Outcome: {ending}. {reason}",
            f"Executed actions: {len(done)} of {total}." if results else "Executed actions: none.",
        ]
    )


class ReportNode:
    def __init__(self, memory: CaseMemory, store: CaseStore) -> None:
        self.memory = memory
        self.store = store

    def __call__(self, state: Mapping[str, Any]) -> dict[str, Any]:
        case: IncidentCase = state["case"]
        ending: str = state.get("ending") or "blocked"
        reason: str = state.get("ending_reason") or "No plan reached approval."
        impact: Impact | None = state.get("impact")
        results: list[ActionResult] = list(state.get("results", []))
        report: IncidentReport | None = None
        if impact is not None:
            card: ApprovalRequest | None = state.get("approval")
            evidence: list[Evidence] = state.get("evidence", [])
            ids = [e.evidence_id for e in evidence] + (card.evidence_ids if card else [])
            report = IncidentReport(
                case_id=case.case_id,
                summary=report_summary(
                    case, impact, ending, reason, results, len(card.actions) if card else None
                ),
                impact=impact,
                chosen_option_id=state.get("chosen_option_id"),
                results=results,
                rejected=rejected_options(
                    state.get("options", []), state.get("chosen_option_id"), ending, reason
                ),
                evidence_ids=list(dict.fromkeys(ids)),
            )
        if ending == "blocked":
            self.store.set_status(case.case_id, "failed")
        if ending == "executed" and report is not None:
            self.memory.save_summary(report)
        self.store.record_audit(
            AuditEvent(
                case_id=case.case_id,
                actor="system",
                event="case_closed",
                payload_hash=state.get("approved_hash"),
                detail=f"{ending}: {reason}",
                at=datetime.now(UTC),
            )
        )
        logger.info("report: %s closed as %s", case.case_id, ending)
        text = report.summary if report is not None else f"Outcome: {ending}. {reason}"
        return {
            "ending": ending,
            "ending_reason": reason,
            "report": report,
            "messages": [AIMessage(text)],
            "trace": [TraceStep(node="report", summary=f"Case closed: {ending}", reason=reason)],
        }
