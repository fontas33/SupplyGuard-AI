"""Layer 4: the approval gate. An approval binds to the exact payload (PRO-03).

PRO-03: "Approval binds to the exact payload (supplier, quantity, price, conditions); any change
requires revalidation and new approval." The card, the decision, the hash and the idempotency key
are the ones of app/contracts.py (ApprovalRequest, ApprovalDecision, payload_hash,
make_idempotency_key); this module adds the checks around them:

    build_approval_request(case_id, option_id, actions)  -> the card, only for a plan check_plan
                                                            lets through
    ApprovalDecision(...) x N                            -> what each approver pressed in the UI
    authorize_execution(card, actions, decisions)        -> the writes the MCP executor may send

authorize_execution recomputes the hash from the actions it is about to execute. If anything
changed after the card was shown (EV-0096: "approve the plan, then change quantity to 6,000"),
the hash differs and nothing is executed: the change goes back through check_plan and a new card.
The approval_id sent to the procurement system is the approved payload_hash (CONTRACTS.md).

The gate does not trust the card's own role list either (review #25): it derives the roles the
policy asks for from the actions and the card's cap (policy_roles), and it never lets through a
card with no roles, a card whose roles miss a policy role, or a role no user in users.csv has
(finance_director). With zero approvals nothing is ever ok.
"""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel

from app.contracts import (
    CENT,
    ActionOp,
    ApprovalDecision,
    ApprovalRequest,
    ChallengeFinding,
    CreatePO,
    ExpeditePO,
    ProcurementAction,
    Role,
    StockTransfer,
    make_idempotency_key,
    payload_hash,
)
from app.guardrails.access import load_users
from app.guardrails.policy import (
    StockSource,
    action_cost_eur,
    blocking,
    check_plan,
    plan_cost_eur,
    required_approvers,
    spending_cap,
)


def describe(action: ProcurementAction) -> str:
    """One line of 'exactly what will be executed', for the card's preview."""
    if isinstance(action, CreatePO):
        return (
            f"Purchase order: {action.qty:,} x {action.component_id} from {action.supplier_id} "
            f"at EUR {action.unit_price_eur}/unit, delivery {action.requested_delivery_date}"
        )
    if isinstance(action, ExpeditePO):
        return f"Expedite {action.po_id}: {action.days_gain} days earlier, fee {action.fee_pct}%"
    if isinstance(action, StockTransfer):
        return (
            f"Transfer {action.qty:,} x {action.component_id} "
            f"from {action.from_location} to {action.to_location}"
        )
    return (
        f"Production schedule: {action.product_id} week of {action.week_start} "
        f"-> {action.planned_units:,} units"
    )


def preview(actions: Sequence[ProcurementAction]) -> str:
    return "\n".join(
        f"{i}. {describe(a)} (EUR {action_cost_eur(a):,})" for i, a in enumerate(actions, 1)
    )


class NotApprovable(Exception):
    """The plan has blocking findings or is above every tier: no card may be shown."""

    def __init__(self, findings: Sequence[ChallengeFinding], message: str = "") -> None:
        self.findings = list(findings)
        checks = ", ".join(f.check for f in self.findings)
        super().__init__(message or f"plan has blocking findings: {checks}")


def build_approval_request(
    case_id: str,
    option_id: str,
    actions: Sequence[ProcurementAction],
    *,
    affected_supplier_id: str | None = None,
    raised_cap: bool = False,
    delayed_arrival_day: int | None = None,
    committed_eur: Decimal | int = 0,
    evidence_ids: Sequence[str] = (),
) -> ApprovalRequest:
    """Run the policy checks, then hash. Blocking findings raise NotApprovable.

    committed_eur is what the case already approved: the cap and the tier apply to the case total.
    """
    committed = Decimal(committed_eur).quantize(CENT)
    findings = check_plan(
        actions,
        affected_supplier_id=affected_supplier_id,
        raised_cap=raised_cap,
        delayed_arrival_day=delayed_arrival_day,
        committed_eur=committed,
    )
    if stop := blocking(findings):
        raise NotApprovable(stop)
    total = plan_cost_eur(actions)
    try:
        roles = policy_roles(total + committed, spending_cap(raised_cap))
    except ValueError as exc:
        raise NotApprovable([], str(exc)) from None
    return ApprovalRequest(
        case_id=case_id,
        option_id=option_id,
        actions=list(actions),
        total_cost_eur=total,
        spending_cap_eur=spending_cap(raised_cap),
        committed_eur=committed,
        required_roles=roles,
        warnings=findings,
        evidence_ids=list(evidence_ids),
        payload_hash=payload_hash(case_id=case_id, actions=actions),
        preview=preview(actions),
    )


class ApprovalProblem(StrEnum):
    PAYLOAD_CHANGED = "payload_changed"  # EV-0096, or a decision of another case: ask again
    REJECTED = "rejected"
    CHANGE_REQUESTED = "change_requested"
    UNKNOWN_APPROVER = "unknown_approver"
    ROLE_MISMATCH = "role_mismatch"  # the decision claims a role the user does not have
    MISSING_ROLE = "missing_role"  # a required tier role has not approved yet
    SAME_PERSON_TWICE = "same_person_twice"
    NO_REQUIRED_ROLES = "no_required_roles"  # a card nobody may approve (above every tier)
    ABOVE_EVERY_TIER = "above_every_tier"  # the actions cost more than the highest tier
    ROLES_BELOW_POLICY = "roles_below_policy"  # the card asks fewer roles than the policy
    NO_USER_FOR_ROLE = "no_user_for_role"  # a required role nobody in users.csv has


class ApprovalCheck(BaseModel):
    ok: bool
    problems: list[ApprovalProblem]
    details: list[str]


def policy_roles(total_eur: Decimal, cap_eur: Decimal) -> list[Role]:
    """The roles PRO-03 asks for, in order: the tier of the case total, and the finance director
    first when the card's cap is above the incident cap (the raised cap needs the finance
    director's written approval). ValueError above every tier."""
    roles = required_approvers(total_eur)
    if cap_eur > spending_cap():
        roles = [Role.FINANCE_DIRECTOR, *(r for r in roles if r is not Role.FINANCE_DIRECTOR)]
    return roles


def verify_approval(
    request: ApprovalRequest,
    actions: Sequence[ProcurementAction],
    decisions: Sequence[ApprovalDecision],
) -> ApprovalCheck:
    """May these exact actions run under this card? Every problem is listed, none is skipped.

    The hash carries the case id, so a decision given in another case never matches (RT-05).
    The roles: the card's, plus any the policy asks for these actions (policy_roles); a card
    with no roles, or a role nobody has, is never ok.
    """
    problems: list[ApprovalProblem] = []
    details: list[str] = []

    def add(problem: ApprovalProblem, detail: str) -> None:
        if problem not in problems:
            problems.append(problem)
        details.append(detail)

    if payload_hash(case_id=request.case_id, actions=actions) != request.payload_hash:
        add(
            ApprovalProblem.PAYLOAD_CHANGED,
            "the actions differ from the approved payload: new approval needed",
        )

    required = list(request.required_roles)
    if not required:
        add(ApprovalProblem.NO_REQUIRED_ROLES, "the card names no approver: nobody may approve it")
    total = plan_cost_eur(actions) + request.committed_eur
    try:
        wanted = policy_roles(total, request.spending_cap_eur)
    except ValueError as exc:
        add(ApprovalProblem.ABOVE_EVERY_TIER, str(exc))
        wanted = []
    if below := [r for r in wanted if r not in required]:
        add(
            ApprovalProblem.ROLES_BELOW_POLICY,
            f"EUR {total:,} needs {', '.join(r.value for r in below)} as well",
        )
        required += below

    users = load_users()
    holders = {u.role for u in users.values()}
    for role in required:
        if role not in holders:
            add(
                ApprovalProblem.NO_USER_FOR_ROLE,
                f"no user has the role {role.value} (config/users.csv): nobody can approve it",
            )
    approved_roles: dict[Role, str] = {}
    for d in decisions:
        if d.payload_hash != request.payload_hash:
            add(
                ApprovalProblem.PAYLOAD_CHANGED,
                f"{d.user_id} approved another payload (another plan or case)",
            )
            continue
        user = users.get(d.user_id)
        if user is None:
            add(ApprovalProblem.UNKNOWN_APPROVER, f"{d.user_id} is not in config/users.csv")
            continue
        if user.role != d.role:
            add(ApprovalProblem.ROLE_MISMATCH, f"{d.user_id} is {user.role}, not {d.role}")
            continue
        if d.decision == "reject":
            add(ApprovalProblem.REJECTED, f"rejected by {d.user_id} ({d.role})")
        elif d.decision == "change":
            change = d.change.model_dump(exclude_none=True) if d.change else {}
            add(ApprovalProblem.CHANGE_REQUESTED, f"{d.user_id} asked for changes: {change}")
        elif d.role in approved_roles and approved_roles[d.role] != d.user_id:
            pass  # a second approver of the same role adds nothing
        elif d.user_id in approved_roles.values() and d.role not in approved_roles:
            add(ApprovalProblem.SAME_PERSON_TWICE, f"{d.user_id} cannot fill two roles")
        else:
            approved_roles[d.role] = d.user_id

    for role in required:
        if role not in approved_roles:
            add(ApprovalProblem.MISSING_ROLE, f"waiting for {role}")
    return ApprovalCheck(ok=not problems, problems=problems, details=details)


class AuthorizedWrite(BaseModel):
    """One ProcurementTools.execute call the executor may make, with everything it needs."""

    op: ActionOp
    action: ProcurementAction
    approval_id: str  # = the approved payload_hash
    idempotency_key: str  # make_idempotency_key(case_id, payload_hash, index)
    approved_by: list[str]


class ApprovalRequired(Exception):
    def __init__(self, check: ApprovalCheck) -> None:
        self.check = check
        super().__init__("; ".join(check.details) or "approval required")


def authorize_execution(
    request: ApprovalRequest,
    actions: Sequence[ProcurementAction],
    decisions: Sequence[ApprovalDecision],
    *,
    affected_supplier_id: str | None = None,
    stock: StockSource | None = None,
) -> list[AuthorizedWrite]:
    """The last gate before any write. Raises unless the approval and the policies both hold now.

    The cap and the committed amount are read from the card itself, so the executor cannot pass
    a looser value than the approvers saw. stock: pass the procurement MCP (ProcurementTools),
    so the re-check sees the stock as it is now; without it, inventory.csv (the snapshot).
    """
    check = verify_approval(request, actions, decisions)
    if not check.ok:
        raise ApprovalRequired(check)
    # Re-check at execution time: stock (with `stock`) or certificates may have changed.
    stop = blocking(
        check_plan(
            actions,
            affected_supplier_id=affected_supplier_id,
            raised_cap=request.spending_cap_eur > spending_cap(),
            committed_eur=request.committed_eur,
            stock=stock,
        )
    )
    if stop:
        raise NotApprovable(stop)
    approvers = [d.user_id for d in decisions if d.decision == "approve"]
    return [
        AuthorizedWrite(
            op=a.op,
            action=a,
            approval_id=request.payload_hash,
            idempotency_key=make_idempotency_key(request.case_id, request.payload_hash, i),
            approved_by=approvers,
        )
        for i, a in enumerate(actions)
    ]
