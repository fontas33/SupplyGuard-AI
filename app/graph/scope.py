"""What a user may see in a bridge answer. Owner: Workflow. ONE place, used by WorkflowBridge
and FakeBridge (same rule, two users).

Penalty exposure is finance-confidential (DOC-PRO-10): a user without that scope gets None
("hidden"), never 0 (0 would say "no penalty"). The calc always fills it; only the copy that
leaves the bridge changes, the checkpoint keeps the real value.
"""

from __future__ import annotations

from app.contracts import Impact, IncidentReport, UserContext, can_see_document

PENALTY_HIDDEN = "Penalty exposure: hidden (needs the finance-confidential scope)."


def can_see_penalty(user: UserContext) -> bool:
    return can_see_document(user, "finance-confidential")


def visible_impact(user: UserContext, impact: Impact) -> Impact:
    """The impact as this user may see it: penalty None without finance-confidential."""
    if can_see_penalty(user):
        return impact
    return impact.model_copy(update={"penalty_exposure_eur": None})


def visible_report(user: UserContext, report: IncidentReport | None) -> IncidentReport | None:
    if report is None:
        return None
    return report.model_copy(update={"impact": visible_impact(user, report.impact)})
