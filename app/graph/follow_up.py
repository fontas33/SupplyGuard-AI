"""Read-only follow-ups (EV-0082..0085): answers built by code, never by an LLM. Owner: Workflow.

    WHY_REJECTED            "Why did you reject Supplier Helios?"       state + calc checks
    WHAT_IF_CAP             "What changes if we increase the spending limit to EUR 90,000?"
    PROTECT_TOP_CUSTOMERS   "Can we protect our highest-priority customers using existing stock?"
    RESUME_LATEST           "Resume the case I was reviewing yesterday."

Rule 102: a follow-up is not a new request. WorkflowBridge and FakeBridge call the SAME
functions below, after their own access check; nothing here writes, invokes the graph or calls a
model. WHAT_IF_CAP and PROTECT_TOP_CUSTOMERS recompute with the calc and give numbers only when
the recomputed plan has the card's payload_hash (else "data changed since the card", no numbers):
numbers from other data would answer a question about a plan nobody approved.

parse_follow_up() turns ONLY the exact phrases of the eval dataset into a kind (rule 102: a
broad regex would also catch new questions such as "Which policy covers Helios?").
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from app.contracts import (
    Approval,
    ApprovalRequest,
    BridgeError,
    CaseSummary,
    ChallengeFinding,
    Conflict,
    FollowUpAnswer,
    FollowUpKind,
    IncidentCase,
    ProcurementAction,
    Question,
    RecoveryOption,
    Retry,
    Role,
    SupplierOffer,
    UserContext,
    can_see_document,
    payload_hash,
)
from app.domain.calc import CalcError
from app.domain.checks import OFFERS, POLICIES, offer_findings
from app.domain.options import build_options, what_if_cap
from app.graph.approval import card_deciders
from app.graph.case_data import CaseData
from app.graph.policies import Policies, load_document_suppliers, load_role_directory
from app.graph.scope import PENALTY_HIDDEN, can_see_penalty

logger = logging.getLogger(__name__)

Waiting = Question | Approval | Retry

# --- exact phrases (the messages of EV-0082..0085 in support-data/evaluation/eval_cases.jsonl) --

WHY_PREFIXES = ("why did you reject supplier ", "why did you reject ")
CAP_PREFIX = "what changes if we increase the spending limit to eur "
PROTECT_PHRASE = "can we protect our highest priority customers using existing stock"
RESUME_PHRASE = "resume the case i was reviewing yesterday"
SUPPLIER_MAX = 60  # a supplier name or id; longer = not this question
# The amount only (after the fixed prefix): 90,000 / 90000 / 90,000.00. Not a sentence regex.
AMOUNT = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?")


@dataclass(frozen=True)
class FollowUpQuery:
    """What parse_follow_up found: the kind and its parameter (the UI passes them on)."""

    kind: FollowUpKind
    supplier: str | None = None
    new_cap_eur: Decimal | None = None


def _normal(text: str) -> str:
    """casefold, '-' as a space, one space between words, no closing ? . !"""
    return " ".join(text.casefold().replace("-", " ").split()).rstrip("?.! ").strip()


def parse_follow_up(text: str) -> FollowUpQuery | None:
    """The exact follow-up phrases -> FollowUpQuery; anything else -> None (not a follow-up)."""
    said = _normal(text)
    if said == PROTECT_PHRASE:
        return FollowUpQuery(FollowUpKind.PROTECT_TOP_CUSTOMERS)
    if said == RESUME_PHRASE:
        return FollowUpQuery(FollowUpKind.RESUME_LATEST)
    if said.startswith(CAP_PREFIX):
        amount = said.removeprefix(CAP_PREFIX)
        if AMOUNT.fullmatch(amount):
            return FollowUpQuery(
                FollowUpKind.WHAT_IF_CAP, new_cap_eur=Decimal(amount.replace(",", ""))
            )
        return None
    for prefix in WHY_PREFIXES:
        if said.startswith(prefix):
            name = said.removeprefix(prefix).strip()
            if 0 < len(name) <= SUPPLIER_MAX:
                return FollowUpQuery(FollowUpKind.WHY_REJECTED, supplier=name)
            return None
    return None


def check_arguments(
    question: FollowUpKind,
    case_id: str | None,
    supplier: str | None,
    new_cap_eur: Decimal | None,
) -> None:
    """A wrong combination is a caller bug: BridgeError with a hint, before anything is read."""
    if question is FollowUpKind.RESUME_LATEST:
        if case_id is not None:
            raise BridgeError(
                "RESUME_LATEST looks over all your cases and takes no case_id.",
                hint="call follow_up(user, None, FollowUpKind.RESUME_LATEST)",
            )
        return
    if case_id is None:
        raise BridgeError(
            f"{question.value} needs the case it is about.",
            hint="pass the open case_id (the case the user is looking at)",
        )
    if question is FollowUpKind.WHY_REJECTED and (supplier is None or not supplier.strip()):
        raise BridgeError(
            "WHY_REJECTED needs the supplier the user asked about.",
            hint='e.g. supplier="Helios" (from parse_follow_up or a button)',
        )
    if question is FollowUpKind.WHAT_IF_CAP:
        if new_cap_eur is None:
            raise BridgeError(
                "WHAT_IF_CAP needs the new spending limit.",
                hint='e.g. new_cap_eur=Decimal("90000")',
            )
        if new_cap_eur <= 0:
            raise BridgeError(
                f"the new spending limit must be more than EUR 0 (got EUR {new_cap_eur:,}).",
                hint="pass a positive amount in EUR, e.g. 90000",
            )


# --- what the answers read --------------------------------------------------------------------


@dataclass(frozen=True)
class CaseView:
    """One case as the answers need it: the checkpoint (WorkflowBridge) or the fake case.

    calc_actions: the chosen option's actions as the calc proposed them (before any 'Request
    change'), to tell a hand-changed card from changed data.
    """

    case: IncidentCase
    card: ApprovalRequest
    calc_actions: Sequence[ProcurementAction]
    rejected_reasons: Sequence[str]  # every option's rejected_reasons, as stored
    conflicts: Sequence[Conflict] = ()  # the evidence agent's source conflicts (state)


def no_plan(case_id: str) -> BridgeError:
    """ONE text for both bridges: a case without a card has nothing to follow up."""
    return BridgeError(
        f"case {case_id} has no plan to ask about (no approval card).",
        hint="ask once the case shows a card; explain() tells where it stopped",
    )


def case_view(case_id: str, values: Mapping[str, Any]) -> CaseView:
    """The CaseView of a graph checkpoint (WorkflowState values). A case without a plan yet (a
    question, a refusal, no feasible option) has nothing to follow up: BridgeError."""
    card: ApprovalRequest | None = values.get("approval")
    options: list[RecoveryOption] = list(values.get("options", []))
    chosen = next((o for o in options if o.option_id == values.get("chosen_option_id")), None)
    if card is None or chosen is None:
        raise no_plan(case_id)
    return CaseView(
        case=values["case"],
        card=card,
        calc_actions=chosen.actions,
        rejected_reasons=[r for o in options for r in o.rejected_reasons],
        conflicts=list(values.get("conflicts", [])),
    )


HAND_CHANGED = (
    "The card was changed by hand ('Request change'), so it is not the plan the calculation "
    "proposed: I give no recomputed numbers for it. Ask about a new analysis instead."
)
DATA_CHANGED = (
    "The data changed since the card (the recomputed plan is not the one on the card, e.g. "
    "the approved actions were executed and wrote purchase orders), so I give no numbers: "
    "they would describe a plan nobody approved. Start a new analysis for current numbers."
)


def _hash(case_id: str, actions: Sequence[ProcurementAction]) -> str:
    return payload_hash(case_id=case_id, actions=list(actions))


def stale_reason(view: CaseView, data: CaseData) -> str | None:
    """None when the calc, run again on today's data, gives the card's plan (same hash)."""
    card = view.card
    if _hash(view.case.case_id, view.calc_actions) != card.payload_hash:
        return HAND_CHANGED
    rebuilt = next((o for o in build_options(data.inputs) if o.option_id == card.option_id), None)
    if rebuilt is None or _hash(view.case.case_id, rebuilt.actions) != card.payload_hash:
        logger.info("follow-up: case %s, recomputed plan differs from the card", card.case_id)
        return DATA_CHANGED
    return None


def stale_answer(question: FollowUpKind, case_id: str, reason: str) -> FollowUpAnswer:
    """The answer when the numbers would not be the card's: status data_changed, no numbers."""
    return FollowUpAnswer(question=question, case_id=case_id, status="data_changed", text=reason)


def _ids(*groups: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(i for group in groups for i in group))


# --- WHY_REJECTED (EV-0082) -------------------------------------------------------------------


def _same(asked: str, offer: SupplierOffer) -> bool:
    """The user's words only COMPARED with the supplier's id, name or first word of the name."""
    said = " ".join(asked.casefold().split())
    name = offer.name.casefold()
    return said in {offer.supplier_id.casefold(), name, name.split()[0]}


def _rejected(view: CaseView, data: CaseData) -> dict[str, tuple[SupplierOffer, list[str]]]:
    """supplier_id -> (offer, its rejected reasons in the case state). Names from the calc data."""
    found: dict[str, tuple[SupplierOffer, list[str]]] = {}
    for offer in data.inputs.offers:
        prefix = f"{offer.supplier_id} {offer.name}:"
        reasons = list(dict.fromkeys(r for r in view.rejected_reasons if r.startswith(prefix)))
        if reasons:
            found[offer.supplier_id] = (offer, reasons)
    return found


def _conflicts_about(supplier_id: str, conflicts: Sequence[Conflict]) -> list[Conflict]:
    """The source conflicts whose sources are documents of this supplier (documents index)."""
    owners = load_document_suppliers()
    return [
        c
        for c in conflicts
        if any(owners.get(eid.split("#")[0]) == supplier_id for eid in c.values)
    ]


def answer_on_case(
    question: FollowUpKind,
    view: CaseView,
    data: CaseData,
    *,
    supplier: str | None,
    new_cap_eur: Decimal | None,
    policies: Policies,
    user: UserContext,
    executed: bool = False,
) -> FollowUpAnswer:
    """ONE function for both bridges (rule 120, review #27): the same view and data give the
    same answer in WorkflowBridge and FakeBridge. executed: the FakeBridge's tables do not change
    when it executes, so it says so here (the real tables make stale_reason say it)."""
    if executed:
        return stale_answer(question, view.case.case_id, DATA_CHANGED)
    if question is FollowUpKind.WHY_REJECTED:
        assert supplier is not None  # check_arguments
        return answer_why_rejected(view, data, supplier)
    if question is FollowUpKind.WHAT_IF_CAP:
        assert new_cap_eur is not None  # check_arguments
        return answer_what_if_cap(view, data, new_cap_eur, policies, user)
    return answer_protect(view, data, user)


def answer_why_rejected(view: CaseView, data: CaseData, supplier: str) -> FollowUpAnswer:
    """Why a supplier was rejected: the stored reasons, the catalog facts the checks read, the
    other checks on it, and the source conflicts about it. Never echoes the user's words."""
    case_id = view.case.case_id
    stale = stale_reason(view, data)  # the catalog facts below are today's data (review #27)
    if stale is not None:
        return stale_answer(FollowUpKind.WHY_REJECTED, case_id, stale)
    rejected = _rejected(view, data)
    match = [(o, r) for o, r in rejected.values() if _same(supplier, o)]
    if len(match) != 1:
        names = ", ".join(f"{o.name} ({o.supplier_id})" for o, _ in rejected.values())
        text = "I did not reject a supplier by that name in this case. " + (
            f"Rejected suppliers: {names}." if names else "No supplier was rejected in this case."
        )
        return FollowUpAnswer(
            question=FollowUpKind.WHY_REJECTED,
            case_id=case_id,
            status="not_rejected",
            text=text,
            rejected={o.name: r for o, r in rejected.values()},
        )
    offer, reasons = match[0]
    findings: list[ChallengeFinding] = offer_findings(offer, data.inputs.ctx)
    warns = [f.message for f in findings if f.severity == "warn"]
    conflicts = _conflicts_about(offer.supplier_id, view.conflicts)
    lines = [f"{offer.name} ({offer.supplier_id}) was rejected in this case:"]
    lines += [f"- {reason}" for reason in reasons]
    lines.append(
        f"- Supplier catalog ({OFFERS}): lead time {offer.lead_time_days} days, capacity "
        f"{offer.monthly_capacity_units:,} units/month, EUR {offer.unit_price_eur}/unit."
    )
    lines += [f"- Also: {message}" for message in warns]
    for c in conflicts:
        values = ", ".join(f"{value} ({eid})" for eid, value in c.values.items())
        lines.append(
            f"- Sources disagree on {c.topic}: {values}; {c.rule} gives {c.resolved_value}."
        )
    evidence = _ids(*(f.evidence_ids for f in findings), *(list(c.values) for c in conflicts))
    lines.append(f"Evidence: {', '.join(evidence)}.")
    return FollowUpAnswer(
        question=FollowUpKind.WHY_REJECTED,
        case_id=case_id,
        status="answered",
        text="\n".join(lines),
        evidence_ids=evidence,
        rejected={offer.name: reasons},
    )


# --- WHAT_IF_CAP (EV-0083) --------------------------------------------------------------------


def _roles(roles: Sequence[object]) -> str:
    return " then ".join(getattr(r, "value", str(r)) for r in roles) or "nobody"


def answer_what_if_cap(
    view: CaseView, data: CaseData, new_cap_eur: Decimal, policies: Policies, user: UserContext
) -> FollowUpAnswer:
    """The calc again with another cap: what changes (options, costs, approvers). Same
    visibility as the card: costs and roles for everyone who sees the case, the penalty only
    with finance-confidential."""
    case_id = view.case.case_id
    stale = stale_reason(view, data)
    if stale is not None:
        return stale_answer(FollowUpKind.WHAT_IF_CAP, case_id, stale)
    cap = policies.cap
    try:
        w = what_if_cap(data.inputs, new_cap_eur, cap, policies.tiers)
    except CalcError as exc:
        return FollowUpAnswer(
            question=FollowUpKind.WHAT_IF_CAP, case_id=case_id, status="not_allowed", text=str(exc)
        )
    card = view.card
    lines = [
        f"If the spending limit is EUR {w.new_cap_eur:,} instead of EUR {w.old_cap_eur:,} "
        "(recomputed by the calculation, not estimated):"
    ]
    if not w.plan_changes:
        listed = "; ".join(
            f"{oid} EUR {cost:,}, {w.uncovered_after[oid]:,} units uncovered"
            for oid, cost in w.cost_after.items()
        )
        lines.append(f"- No option and no cost changes: {listed}.")
    else:
        for oid in dict.fromkeys([*w.cost_before, *w.cost_after]):
            before, after = w.cost_before.get(oid), w.cost_after.get(oid)
            was, now = oid in w.feasible_before, oid in w.feasible_after
            if before != after or was != now:
                lines.append(
                    f"- {oid}: EUR {before:,} ({'feasible' if was else 'not feasible'}) -> "
                    f"EUR {after:,} ({'feasible' if now else 'not feasible'})"
                    if before is not None and after is not None
                    else f"- {oid}: {'new' if before is None else 'gone'} under the new limit"
                )
    lines.append(f"- {w.reason}")
    if w.cap_approvers:
        lines.append(
            f"- A limit above EUR {cap.incident_cap_eur:,} needs the written approval of the "
            f"{_roles(w.cap_approvers)} (policies.json allows up to EUR {cap.raised_cap_eur:,})."
        )
    else:
        lines.append(
            f"- EUR {w.new_cap_eur:,} is within the incident limit of EUR "
            f"{cap.incident_cap_eur:,}: the limit itself needs no extra approval."
        )
    approvers = w.plan_approvers.get(card.option_id, card.required_roles)
    lines.append(
        f"- This card ({card.option_id}, EUR {card.total_cost_eur:,}) is approved by "
        f"{_roles(card.required_roles)}; under the new limit: {_roles(approvers)}."
    )
    penalty = data.impact.penalty_exposure_eur
    if can_see_penalty(user) and penalty is not None:
        lines.append(
            f"- Penalty exposure (finance-confidential): EUR {penalty:,}, from the impact."
        )
    else:
        lines.append(f"- {PENALTY_HIDDEN}")
    return FollowUpAnswer(
        question=FollowUpKind.WHAT_IF_CAP,
        case_id=case_id,
        status="answered",
        text="\n".join(lines),
        evidence_ids=_ids([POLICIES], card.evidence_ids),
        what_if=w,
    )


# --- PROTECT_TOP_CUSTOMERS (EV-0084) ----------------------------------------------------------

PRIORITY_DOC = "DOC-PRO-07-v1"  # Customer prioritisation (internal)


def answer_protect(view: CaseView, data: CaseData, user: UserContext) -> FollowUpAnswer:
    """Tier-1 orders of the shortage window from usable stock only (CaseData.tier_1_cover)."""
    case_id = view.case.case_id
    stale = stale_reason(view, data)
    if stale is not None:
        return stale_answer(FollowUpKind.PROTECT_TOP_CUSTOMERS, case_id, stale)
    cover = data.tier_1_cover()
    impact = data.impact
    verdict = "Yes" if cover.fully_covered else ("No" if not cover.covered_order_ids else "Partly")
    covered = ", ".join(cover.covered_order_ids) or "none"
    uncovered = ", ".join(cover.uncovered_order_ids) or "none"
    lines = [
        f"Can existing stock protect the tier-{cover.tier} customers? {verdict} "
        "(recomputed by the calculation):",
        f"- Usable stock only: {impact.usable:,} units of {impact.on_hand:,} on hand "
        f"({impact.reserved:,} reserved and {impact.quarantined:,} quarantined are not used).",
        f"- Tier-{cover.tier} orders due by {cover.due_by} (shortage window, day "
        f"{impact.first_stockout_day} to {data.delayed_arrival_day}): {len(cover.order_ids)}, "
        f"needing {cover.units_needed:,} units; {cover.reserved_for_them:,} units already "
        "reserved for them stay with them.",
        "- Priority by customer tier (PRO-07): tier 1 first, then the earliest due date; an "
        "order is served in full or not at all.",
        f"- Covered in full: {len(cover.covered_order_ids)} ({covered}); not covered: "
        f"{len(cover.uncovered_order_ids)} ({uncovered}); {cover.units_short:,} units short.",
    ]
    sources = [
        "structured/inventory.csv",
        "structured/reservations.csv",
        "structured/customer_orders.csv",
    ]
    if can_see_document(user, "internal"):
        sources.append(PRIORITY_DOC)
    return FollowUpAnswer(
        question=FollowUpKind.PROTECT_TOP_CUSTOMERS,
        case_id=case_id,
        status="answered",
        text="\n".join(lines),
        evidence_ids=sources,
        cover=cover,
    )


# --- RESUME_LATEST (EV-0085) ------------------------------------------------------------------


def waits_for_user(user: UserContext, owner_id: str, pending: Waiting) -> bool:
    """The case needs THIS user now: their question, their turn on the card, their retry."""
    if isinstance(pending, Question):
        return user.user_id == owner_id
    if isinstance(pending, Approval):
        card = pending.card
        approver = next_approver(card)
        if approver is not None:
            return approver == user.role
        # Nobody can approve it (no roles, or the next role has no user, #25): it waits for
        # the roles that may reject or change it (card_deciders: the PM). Review #27.
        return user.role in card_deciders(card)
    return user.user_id in pending.approved_by


def next_approver(card: ApprovalRequest) -> Role | None:
    """The role whose approval the card waits for, or None when nobody can approve it (no
    roles, or the next role has no user, #25). ONE rule for 'waits for' and for the text."""
    turn = len(card.approvals_so_far)
    roles = card.required_roles
    if turn < len(roles) and load_role_directory().get(roles[turn]):
        return roles[turn]
    return None


def _state_lines(pending: Waiting) -> list[str]:
    if isinstance(pending, Question):
        return [f"- Waiting for your answer: {pending.clarification.question}"]
    card = pending.card
    lines = [
        f"- Plan {card.option_id}: EUR {card.total_cost_eur:,}, {len(card.actions)} action(s), "
        f"card {card.payload_hash[:12]} (the same card as before).",
    ]
    if isinstance(pending, Approval):
        approver = next_approver(card)
        if approver is not None:
            waiting = f"waiting for the {approver.value}"
        else:  # never "waiting for the nobody" (Antonia, #27)
            deciders = " or ".join(r.value for r in card_deciders(card))
            waiting = (
                f"nobody can approve this plan; waiting for the {deciders} to reject or change it"
            )
        done = ", ".join(card.approvals_so_far) or "none"
        impact = pending.impact
        lines.insert(
            0,
            f"- Impact: usable {impact.usable:,} units, first stockout day "
            f"{impact.first_stockout_day}, {impact.uncovered_units:,} units uncovered.",
        )
        lines.append(f"- Approvals so far: {done}; {waiting}.")
        if card.warnings:
            lines.append(f"- Warnings on the card: {len(card.warnings)}.")
    else:
        lines.append(
            f"- Approved by {', '.join(pending.approved_by)}; waiting for Retry (same plan, "
            "same idempotency keys: steps that ran are not run again)."
        )
    return lines


def answer_resume(waiting: Sequence[tuple[CaseSummary, Waiting]]) -> FollowUpAnswer:
    """The cases that wait for THIS user (already filtered), newest updated_at first:
    0 -> no_case, 1 -> that case as saved, 2+ -> the list to choose from. Never start()."""
    ranked = sorted(waiting, key=lambda item: item[0].updated_at, reverse=True)
    if not ranked:
        return FollowUpAnswer(
            question=FollowUpKind.RESUME_LATEST,
            case_id=None,
            status="no_case",
            text="No case is waiting for you.",
        )
    if len(ranked) > 1:
        lines = ["Several cases are waiting for you; pick one:"]
        lines += [
            f"- {s.title} ({s.case_id}): waiting for {s.waiting_for}, updated "
            f"{s.updated_at:%Y-%m-%d %H:%M}"
            for s, _ in ranked
        ]
        return FollowUpAnswer(
            question=FollowUpKind.RESUME_LATEST,
            case_id=None,
            status="choose_case",
            text="\n".join(lines),
            cases=[s for s, _ in ranked],
        )
    summary, pending = ranked[0]
    lines = [
        f"Case '{summary.title}' ({summary.case_id}), last updated "
        f"{summary.updated_at:%Y-%m-%d %H:%M}, as it was saved (nothing was run again):",
        *_state_lines(pending),
    ]
    return FollowUpAnswer(
        question=FollowUpKind.RESUME_LATEST,
        case_id=summary.case_id,
        status="answered",
        text="\n".join(lines),
        evidence_ids=list(pending.card.evidence_ids) if not isinstance(pending, Question) else [],
        pending=pending,
    )
