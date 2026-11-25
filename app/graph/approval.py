"""approve: one decision per run of the node, one interrupt per approver. Owner: Workflow.

Plan 1 (EUR 30,378) needs the procurement manager, THEN the finance controller, on the SAME
payload_hash: the node runs once for the PM (interrupt, answer, done) and the route sends it
back for the FC (a new run, a new interrupt). Each run writes (CaseStore) only AFTER its last
interrupt, so a resume, which replays the run from its first line, never writes twice.

An invalid answer (wrong role, stale hash, a user_id that is not the login) is NOT an
exception: the same card comes back with card.error, and the node waits again.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from langgraph.types import interrupt
from pydantic import BaseModel, ValidationError

from app.contracts import (
    ApprovalDecision,
    ApprovalRequest,
    AuditEvent,
    CaseStore,
    ProcurementAction,
    Role,
    TraceStep,
    UserContext,
)
from app.graph.change import PlanChangeError, apply_change

logger = logging.getLogger(__name__)


class ApprovalAnswer(BaseModel):
    """The resume value the bridge sends: the logged-in user and the decision."""

    login: UserContext
    decision: ApprovalDecision


BLOCKED_CARD_DECIDERS: tuple[Role, ...] = (Role.PROCUREMENT_MANAGER,)
"""Who may also reject / change a card nobody can approve (no roles, or a role no user has).

A change can push the cost above every approval tier (e.g. qty 1,000,000): check_plan then
gives required_roles=[] and an "approval_tier" block. Nobody may approve such a card, but
someone must be able to close it (reject) or fix it (change), or the case waits forever.
The procurement manager owns the procurement plan (PRO-03: first approver up to EUR 75,000),
so the PM decides.
Approve stays impossible: the block finding refuses it, and so does the empty role list.
"""


NO_APPROVER_CHECKS = ("approver_exists", "approval_tier")


def card_deciders(card: ApprovalRequest) -> list[Role]:
    """The roles that may reject or change this card: its own roles, plus the PM when nobody
    can approve it (no roles, a tier above the table, or a required role no user has)."""
    roles = list(card.required_roles)
    stuck = not roles or any(
        w.severity == "block" and w.check in NO_APPROVER_CHECKS for w in card.warnings
    )
    if stuck:
        roles += [r for r in BLOCKED_CARD_DECIDERS if r not in roles]
    return roles


def expected_role_index(card: ApprovalRequest) -> int:
    return len(card.approvals_so_far)


def check_answer(
    raw: object, card: ApprovalRequest
) -> tuple[ApprovalAnswer, list[ProcurementAction] | None] | str:
    """The answer, and the changed actions for 'change'; or the error to show on the card.

    Order: valid shape, same hash, decision from the login, then the role rules.
    approve: only the next role in required_roles, never twice by the same user, never on a
    plan with a blocking finding. reject / change: any role of the card (so a card waiting for
    a role nobody has can still be rejected); a card with no roles: BLOCKED_CARD_DECIDERS.
    """
    try:
        answer = ApprovalAnswer.model_validate(raw)
    except ValidationError as exc:
        fields = ", ".join(".".join(map(str, e["loc"])) or "answer" for e in exc.errors())
        return f"Invalid answer ({fields}): send the login and an ApprovalDecision."
    login, decision = answer.login, answer.decision
    if decision.payload_hash != card.payload_hash:
        return f"This card changed (now {card.payload_hash[:12]}): decide on the current plan."
    if decision.user_id != login.user_id or decision.role != login.role:
        return "The decision must come from the logged-in user (user_id and role of the login)."
    deciders = card_deciders(card)
    if login.role not in deciders:
        roles = ", ".join(r.value for r in deciders)
        return f"{login.role.value} cannot decide on this card (roles: {roles})."
    if decision.decision == "reject":
        return answer, None
    if decision.decision == "change":
        assert decision.change is not None  # ApprovalDecision's validator guarantees it
        try:
            return answer, apply_change(card.actions, decision.change)
        except PlanChangeError as exc:
            return f"Change not accepted: {exc}"
    blocks = [w.message for w in card.warnings if w.severity == "block"]
    if blocks:
        return "This plan cannot be approved: " + " ".join(blocks)
    index = expected_role_index(card)
    if index >= len(card.required_roles):
        return "Every required role already approved this card."
    expected = card.required_roles[index]
    if login.role is not expected:
        return f"Waiting for {expected.value}, not {login.role.value}."
    if login.user_id in card.approvals_so_far:
        return f"{login.user_id} already approved this card: another person must approve."
    return answer, None


class ApproveNode:
    def __init__(self, store: CaseStore) -> None:
        self.store = store

    def __call__(self, state: Mapping[str, Any], case_id: str) -> dict[str, Any]:
        card: ApprovalRequest | None = state.get("approval")
        if card is None:
            raise ValueError("approve reached without a card. Hint: challenge must run first.")
        error = card.error
        while True:
            shown = card.model_copy(update={"error": error})
            raw = interrupt(shown.model_dump(mode="json"))  # NO write before this line
            checked = check_answer(raw, card)
            if isinstance(checked, str):
                logger.warning("approve: %s refused an answer: %s", case_id, checked)
                error = checked
                continue
            break
        answer, changed = checked
        login, decision = answer.login, answer.decision
        # From here on the node runs ONCE: the writes are safe.
        self.store.record_approval(case_id, decision)
        self.store.record_audit(
            AuditEvent(
                case_id=case_id,
                actor=login.user_id,
                event="approval_recorded",
                payload_hash=card.payload_hash,
                detail=f"{decision.decision} by {login.role.value}"
                + (f": {decision.comment}" if decision.comment else ""),
                at=datetime.now(UTC),
            )
        )
        who = f"{login.user_id} ({login.role.value})"
        if decision.decision == "reject":
            reason = f"Rejected by {who}" + (f": {decision.comment}" if decision.comment else "")
            self.store.set_status(case_id, "rejected")
            return {
                "last_decision": "reject",
                "ending": "rejected",
                "ending_reason": reason + ". Nothing was executed.",
                "trace": [
                    TraceStep(
                        node="approve",
                        summary=f"Rejected card {card.payload_hash[:12]}: not executed",
                        reason=decision.comment,
                        actor=login.user_id,
                    )
                ],
            }
        if decision.decision == "change":
            assert changed is not None
            return {
                "last_decision": "change",
                "plan": changed,
                "trace": [
                    TraceStep(
                        node="approve",
                        summary=f"Change requested on card {card.payload_hash[:12]}: "
                        "revalidate, new card, approvals reset",
                        reason=decision.comment,
                        actor=login.user_id,
                    )
                ],
            }
        approvals = [*card.approvals_so_far, login.user_id]
        complete = len(approvals) == len(card.required_roles)
        if complete:
            self.store.set_status(case_id, "waiting", waiting_for="execution")
        nxt = (
            "all roles approved"
            if complete
            else (f"next: {card.required_roles[len(approvals)].value}")
        )
        return {
            "last_decision": "approve",
            "approval": card.model_copy(update={"approvals_so_far": approvals, "error": None}),
            "approvers": approvals,
            "decisions": [*state.get("decisions", []), decision],
            "approved_hash": card.payload_hash,
            "trace": [
                TraceStep(
                    node="approve",
                    summary=f"Approved card {card.payload_hash[:12]} as {login.role.value} "
                    f"({len(approvals)}/{len(card.required_roles)}, {nxt})",
                    reason=decision.comment,
                    actor=login.user_id,
                )
            ],
        }
