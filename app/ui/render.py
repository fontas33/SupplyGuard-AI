"""Plain-text rendering of what the workflow bridge returns. Owner: Interface.

Pure functions: no Chainlit, no bridge calls, so they are easy to test.
"""

from __future__ import annotations

from decimal import Decimal

from app.contracts import (
    Approval,
    ApprovalRequest,
    CaseSummary,
    Done,
    Explanation,
    Impact,
    Outcome,
    Question,
    Retry,
    TraceStep,
)

HIDDEN = "hidden (no permission)"


def eur(value: Decimal | None) -> str:
    """Money for display. None means hidden by role, never 0."""
    return HIDDEN if value is None else f"€{value:,.2f}"


def impact_lines(impact: Impact) -> list[str]:
    return [
        f"- Revenue at risk: **{eur(impact.revenue_at_risk_eur)}** (exposure, not expected loss)",
        f"- Late-delivery penalty exposure: **{eur(impact.penalty_exposure_eur)}**",
        f"- Orders at risk: {', '.join(impact.at_risk_order_ids) or 'none'}",
        f"- Uncovered units: {impact.uncovered_units}",
    ]


def card_lines(card: ApprovalRequest) -> list[str]:
    lines = [
        f"**Proposed action** (plan `{card.option_id}`)",
        "",
        card.preview,
        "",
        f"- Recovery cost: **{eur(card.total_cost_eur)}** (already committed "
        f"{eur(card.committed_eur)}, spending limit {eur(card.spending_cap_eur)})",
        f"- Approvals needed, in order: {', '.join(r.value for r in card.required_roles)}",
    ]
    if card.approvals_so_far:
        lines.append(f"- Approved so far by: {', '.join(card.approvals_so_far)}")
    for warning in card.warnings:
        label = "Blocking" if warning.severity == "block" else "Warning"
        lines.append(f"- {label}: {warning.message}")
    if card.evidence_ids:
        lines.append(f"- Evidence: {', '.join(card.evidence_ids)}")
    if card.error:
        lines.extend(["", f"**Not accepted:** {card.error}"])
    return lines


def question_text(question: Question) -> str:
    clarification = question.clarification
    lines = [f"**{clarification.question}**"]
    for candidate in clarification.supplier_candidates:
        lines.append(f"- {candidate.name} (`{candidate.supplier_id}`)")
    return "\n".join(lines)


def approval_text(approval: Approval) -> str:
    option = approval.option
    lines = card_lines(approval.card)
    lines.extend(["", "**Impact**", *impact_lines(approval.impact)])
    if option.risks:
        lines.extend(["", "**Risks**", *(f"- {risk}" for risk in option.risks)])
    if option.rejected_reasons:
        lines.extend(["", "**Why other options were rejected**"])
        lines.extend(f"- {reason}" for reason in option.rejected_reasons)
    lines.extend(["", "_Nothing is ordered until every required role approves._"])
    return "\n".join(lines)


def retry_text(retry: Retry) -> str:
    reason = retry.error or "The application stopped before the steps finished."
    return "\n".join(
        [
            "**Approved, but not fully executed.**",
            "",
            *card_lines(retry.card),
            "",
            f"Reason: {reason}",
            "Retry runs the same approved steps again; steps already done are not repeated.",
        ]
    )


def trace_lines(steps: list[TraceStep]) -> list[str]:
    lines = []
    for step in steps:
        line = f"- {step.node}: {step.summary}"
        if step.reason:
            line += f" ({step.reason})"
        if step.evidence_ids:
            line += f" [{', '.join(step.evidence_ids)}]"
        lines.append(line)
    return lines


def explanation_text(explanation: Explanation) -> str:
    waiting = f" Waiting for {explanation.waiting_for}." if explanation.waiting_for else ""
    return "\n".join(
        [f"**What happened in this case** ({explanation.status}).{waiting}", ""]
        + trace_lines(explanation.steps)
    )


def cases_text(cases: list[CaseSummary]) -> str:
    if not cases:
        return "You have no cases yet. Describe a supply disruption to open one."
    lines = ["**Your cases**"]
    for case in cases:
        waiting = f", waiting for {case.waiting_for}" if case.waiting_for else ""
        lines.append(f"- {case.title}: {case.status}{waiting}")
    return "\n".join(lines)


def done_text(done: Done) -> str:
    lines = [f"**{done.status.capitalize()}.** {done.message}"]
    for result in done.results:
        mark = "done" if result.success else "failed"
        repeated = " (already executed)" if result.already_executed else ""
        lines.append(f"- {result.op}: {mark}{repeated}: {result.message}")
    if done.report is not None:
        lines.extend(["", "**Incident report**", done.report.summary])
        lines.extend(impact_lines(done.report.impact))
    if done.trace:
        lines.extend(["", "**Steps**", *trace_lines(done.trace)])
    return "\n".join(lines)


def outcome_text(outcome: Outcome) -> str:
    if isinstance(outcome, Question):
        return question_text(outcome)
    if isinstance(outcome, Approval):
        return approval_text(outcome)
    if isinstance(outcome, Retry):
        return retry_text(outcome)
    return done_text(outcome)
