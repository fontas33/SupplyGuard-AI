"""What a user may see in a bridge answer. Owner: Workflow. ONE place, used by WorkflowBridge
and FakeBridge (same rule, two users).

Penalty exposure is finance-confidential (DOC-PRO-10): a user without that scope gets None
("hidden"), never 0 (0 would say "no penalty"). The calc always fills it; only the copy that
leaves the bridge changes, the checkpoint keeps the real value.
"""

from __future__ import annotations

import logging

from app.contracts import BridgeError, Impact, IncidentReport, UserContext, can_see_document

logger = logging.getLogger(__name__)

PENALTY_HIDDEN = "Penalty exposure: hidden (needs the finance-confidential scope)."
NOT_AVAILABLE_HINT = (
    "check the case_id or pick a case from list_cases(); a new incident needs a new case_id "
    "(str(uuid4()))"
)


def case_not_available(user: UserContext, case_id: str, why: str) -> BridgeError:
    """ONE error for "no such case", "you may not see it" and "start() on a used id".

    Different texts would let a user without access tell which ids exist. The real reason
    (why) goes only to the server log, never to the caller.
    """
    logger.warning("case %s not available to %s: %s", case_id, user.user_id, why)
    return BridgeError(f"case {case_id} is not available.", hint=NOT_AVAILABLE_HINT)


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
