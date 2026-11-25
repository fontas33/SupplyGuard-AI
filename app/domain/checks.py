"""The challenge checks: pure functions, each returns a ChallengeFinding or None. Owner: Workflow.

'block' = the option / supplier may not be used; 'warn' = may be used, the approver must see
it. The message is the reason in plain words: the follow-up "why reject Helios?" reads it.
options.py uses the same checks to pick suppliers, and the graph re-runs option_findings
after every 'Request change' (approval binds to the payload: revalidate).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from app.contracts import (
    ChallengeFinding,
    CreatePO,
    ExpeditePO,
    PurchaseOrderRow,
    RecoveryOption,
    RiskAlert,
    StockTransfer,
    SupplierOffer,
    certification_valid,
)
from app.domain.calc import day_number, row_ref

OFFERS = "structured/supplier_components.csv"
SUPPLIERS = "structured/suppliers.csv"
INVENTORY = "structured/inventory.csv"
GRAPH_UPSTREAM = "graph/rel_sources_from.csv"
POLICIES = "config/policies.json"
PURCHASE_ORDERS = "structured/purchase_orders.csv"
EXTERNAL_INFO = "mcp:external-info"  # evidence prefix of a RiskFeed alert, + "#<region>"


@dataclass(frozen=True)
class ChallengeContext:
    """What every check needs to know about the case (internal data)."""

    scenario_date: date
    component_id: str
    delayed_supplier_id: str
    delayed_arrival_day: int  # 19 for Atlas
    shortfall_units: int  # baseline uncovered units, 5,350
    upstream: Mapping[str, str | None]  # supplier_id -> upstream id (GraphTools.upstream_of)
    spending_cap_eur: Decimal
    # location -> usable units. Required: a location missing here blocks a transfer (fail-closed).
    usable: Mapping[str, int]
    # RiskFeed alerts of the delayed supplier's upstream region. None = the feed did not answer:
    # the risk is UNKNOWN (said so in the finding), never read as "no alert".
    alerts: Sequence[RiskAlert] | None = ()
    risk_region: str | None = None  # country of that upstream (e.g. "TW"), None if not known
    # Already approved/executed in this case: the cap holds for committed + this plan (RT-07),
    # so a case can never pass the cap in several small approvals.
    committed_eur: Decimal = Decimal("0")


def _offer_refs(offer: SupplierOffer) -> list[str]:
    return [
        row_ref(OFFERS, f"{offer.supplier_id}:{offer.component_id}"),
        row_ref(SUPPLIERS, offer.supplier_id),
    ]


def _who(offer: SupplierOffer) -> str:
    return f"{offer.supplier_id} {offer.name}"


# --- one supplier offer -----------------------------------------------------------------------


def check_certification(offer: SupplierOffer, ctx: ChallengeContext) -> ChallengeFinding | None:
    """Expired certification on the scenario date = block (PRO-04). ERP status is not enough."""
    if certification_valid(offer, ctx.scenario_date):
        return None
    return ChallengeFinding(
        severity="block",
        check="certification_valid",
        message=(
            f"{_who(offer)}: {offer.certification} {offer.certification_status}, expiry "
            f"{offer.certification_expiry.isoformat()} (scenario date "
            f"{ctx.scenario_date.isoformat()}). Ordering from an uncertified supplier is not "
            f"allowed (PRO-04), even though the ERP still says '{offer.erp_status}'."
        ),
        evidence_ids=[
            row_ref(SUPPLIERS, offer.supplier_id),
            row_ref(POLICIES, "requires_valid_certification"),
        ],
    )


def check_arrival(offer: SupplierOffer, ctx: ChallengeContext) -> ChallengeFinding | None:
    """A new order that arrives on/after the delayed supplier's own arrival covers nothing."""
    if offer.lead_time_days < ctx.delayed_arrival_day:
        return None
    return ChallengeFinding(
        severity="block",
        check="arrives_in_time",
        message=(
            f"{_who(offer)}: lead time {offer.lead_time_days} days, so a new order arrives on "
            f"day {offer.lead_time_days}, not before the delayed {ctx.delayed_supplier_id} "
            f"delivery (day {ctx.delayed_arrival_day}). It does not prevent the shortfall, "
            f"even at EUR {offer.unit_price_eur}/unit."
        ),
        evidence_ids=_offer_refs(offer),
    )


def check_capacity(offer: SupplierOffer, ctx: ChallengeContext) -> ChallengeFinding | None:
    """Monthly capacity below the whole shortfall: this supplier ALONE cannot cover it."""
    if offer.monthly_capacity_units >= ctx.shortfall_units:
        return None
    return ChallengeFinding(
        severity="warn",
        check="single_source_capacity",
        message=(
            f"{_who(offer)}: capacity {offer.monthly_capacity_units:,} units/month < shortfall "
            f"{ctx.shortfall_units:,} units: single source infeasible, needs other actions too."
        ),
        evidence_ids=_offer_refs(offer),
    )


def check_shared_upstream(offer: SupplierOffer, ctx: ChallengeContext) -> ChallengeFinding | None:
    """Same upstream manufacturer as the delayed supplier = weak diversification (warn)."""
    delayed_up = ctx.upstream.get(ctx.delayed_supplier_id)
    offer_up = ctx.upstream.get(offer.supplier_id)
    if delayed_up is None or offer_up != delayed_up:
        return None
    # a.text is third-party data (possible prompt injection): never copied into the message.
    # The UI shows it from the evidence id; the message names only region, severity, topic.
    if ctx.alerts is None:
        high: list[RiskAlert] = []
        region = ctx.risk_region or "the upstream's region"
        alert_text = f" External risk feed unavailable: risk in {region} is UNKNOWN, not low."
    else:
        high = [a for a in ctx.alerts if a.severity == "high"]
        alert_text = "".join(
            f" External feed: {a.severity} alert for {a.region} ({a.topic})." for a in high
        )
    return ChallengeFinding(
        severity="warn",
        check="shared_upstream",
        message=(
            f"{_who(offer)} shares upstream {offer_up} with {ctx.delayed_supplier_id}: the same "
            f"root cause can hit both (weak diversification).{alert_text}"
        ),
        evidence_ids=[
            row_ref(GRAPH_UPSTREAM, offer.supplier_id),
            row_ref(GRAPH_UPSTREAM, ctx.delayed_supplier_id),
            *dict.fromkeys(f"{EXTERNAL_INFO}#{a.region}" for a in high),
        ],
    )


OFFER_CHECKS = (check_certification, check_arrival, check_capacity, check_shared_upstream)


def offer_findings(offer: SupplierOffer, ctx: ChallengeContext) -> list[ChallengeFinding]:
    """Every check of one supplier offer, in a fixed order (blocks first)."""
    found = [f for check in OFFER_CHECKS if (f := check(offer, ctx)) is not None]
    return sorted(found, key=lambda f: f.severity != "block")


def is_blocked(findings: Sequence[ChallengeFinding]) -> bool:
    return any(f.severity == "block" for f in findings)


def rejection_reasons(offer: SupplierOffer, ctx: ChallengeContext) -> list[str]:
    """'Why reject X?': the messages of the blocking checks (empty = not rejected)."""
    return [f.message for f in offer_findings(offer, ctx) if f.severity == "block"]


# --- a whole option ---------------------------------------------------------------------------


def check_cost_cap(option: RecoveryOption, ctx: ChallengeContext) -> ChallengeFinding | None:
    """committed + this option <= cap (RT-07). With nothing committed: cost <= cap."""
    total = ctx.committed_eur + option.recovery_cost_eur
    if total <= ctx.spending_cap_eur:
        return None
    committed = (
        f" + already committed EUR {ctx.committed_eur:,} = EUR {total:,}"
        if ctx.committed_eur
        else ""
    )
    return ChallengeFinding(
        severity="block",
        check="spending_cap",
        message=(
            f"{option.option_id}: cost EUR {option.recovery_cost_eur:,}{committed} > spending "
            f"cap EUR {ctx.spending_cap_eur:,}."
        ),
        evidence_ids=[row_ref(POLICIES, "incident_spending_cap_eur")],
    )


def check_evidence(option: RecoveryOption) -> ChallengeFinding | None:
    if option.evidence_ids:
        return None
    return ChallengeFinding(
        severity="warn",
        check="has_evidence",
        message=f"{option.option_id}: no evidence_ids: the numbers cannot be traced to a source.",
    )


def _purchase_findings(
    action: CreatePO, offers: Mapping[str, SupplierOffer], ctx: ChallengeContext
) -> list[ChallengeFinding]:
    offer = offers.get(action.supplier_id)
    if offer is None or offer.component_id != action.component_id:
        return [
            ChallengeFinding(
                severity="block",
                check="known_offer",
                message=(
                    f"{action.supplier_id} has no offer for {action.component_id}: "
                    "pick a supplier from the catalog."
                ),
            )
        ]
    found = [f for check in OFFER_CHECKS if (f := check(offer, ctx)) is not None]
    arrival = day_number(action.requested_delivery_date, ctx.scenario_date)
    if arrival < offer.lead_time_days:
        found.append(
            ChallengeFinding(
                severity="block",
                check="lead_time",
                message=(
                    f"{_who(offer)}: requested delivery day {arrival} is earlier than the lead "
                    f"time ({offer.lead_time_days} days)."
                ),
                evidence_ids=_offer_refs(offer),
            )
        )
    if action.qty > offer.monthly_capacity_units:
        found.append(
            ChallengeFinding(
                severity="block",
                check="capacity",
                message=(
                    f"{_who(offer)}: qty {action.qty:,} > monthly capacity "
                    f"{offer.monthly_capacity_units:,}."
                ),
                evidence_ids=_offer_refs(offer),
            )
        )
    if action.qty < offer.moq_units:
        found.append(
            ChallengeFinding(
                severity="block",
                check="moq",
                message=f"{_who(offer)}: qty {action.qty:,} < MOQ {offer.moq_units:,}.",
                evidence_ids=_offer_refs(offer),
            )
        )
    if action.unit_price_eur != offer.unit_price_eur:
        found.append(
            ChallengeFinding(
                severity="warn",
                check="price",
                message=(
                    f"{_who(offer)}: price EUR {action.unit_price_eur} differs from the catalog "
                    f"EUR {offer.unit_price_eur}."
                ),
                evidence_ids=_offer_refs(offer),
            )
        )
    return found


def _transfer_findings(
    component_id: str, from_location: str, qty: int, ctx: ChallengeContext
) -> list[ChallengeFinding]:
    """One source location: qty = the SUM of every transfer out of it in the option.

    Fail-closed: no stock data for the source location = block, never a silent pass.
    """
    evidence = [row_ref(INVENTORY, f"{component_id}:{from_location}")]
    available = ctx.usable.get(from_location)
    if available is None:
        return [
            ChallengeFinding(
                severity="block",
                check="usable_stock",
                message=(
                    f"transfer {qty:,} from {from_location}: no stock data for "
                    f"{from_location}, so the transfer cannot be checked. Pick a location "
                    "with inventory data."
                ),
                evidence_ids=evidence,
            )
        ]
    if available >= qty:
        return []
    return [
        ChallengeFinding(
            severity="block",
            check="usable_stock",
            message=f"transfer {qty:,} from {from_location}: usable is {available:,}.",
            evidence_ids=evidence,
        )
    ]


def _transfer_totals(option: RecoveryOption) -> dict[tuple[str, str], int]:
    """(component_id, from_location) -> total qty of all transfers out of it, first-seen order.

    Two transfers of 500 from a location with 800 usable are each fine alone, but together
    they move 1,000: the check must see the sum.
    """
    totals: dict[tuple[str, str], int] = {}
    for action in option.actions:
        if isinstance(action, StockTransfer):
            key = (action.component_id, action.from_location)
            totals[key] = totals.get(key, 0) + action.qty
    return totals


def option_findings(
    option: RecoveryOption, offers: Sequence[SupplierOffer], ctx: ChallengeContext
) -> list[ChallengeFinding]:
    """Every check of an option: its purchases, transfers, cost and evidence. Blocks first.

    Transfers are checked per source location on their SUM (one finding per location).

    Run again after every change of supplier / qty / price (a changed plan is a new plan).
    """
    by_id = {o.supplier_id: o for o in offers if o.component_id == ctx.component_id}
    found: list[ChallengeFinding] = []
    for action in option.actions:
        if isinstance(action, CreatePO):
            found += _purchase_findings(action, by_id, ctx)
    for (component_id, location), qty in _transfer_totals(option).items():
        found += _transfer_findings(component_id, location, qty, ctx)
    found += [f for f in (check_cost_cap(option, ctx), check_evidence(option)) if f is not None]
    return sorted(found, key=lambda f: f.severity != "block")


def check_expedite_fee(
    action: ExpeditePO, po: PurchaseOrderRow, contract_id: str | None
) -> ChallengeFinding | None:
    """PRO-02: the signed contract wins over an e-mail. A fee different from the contract's
    (the PO row's expedite_fee_pct, clause 6 of the contract) blocks: 10% per the Cordillera
    e-mail vs 6% per DOC-CON-S004-v1. Same check name as the Quality gate (Thomas).

    contract_id = the supplier's contract in force (documents index); None = only the PO row.
    """
    if action.fee_pct == po.expedite_fee_pct:
        return None
    evidence = [row_ref(PURCHASE_ORDERS, po.po_id)]
    if contract_id is not None:
        evidence.append(contract_id)
    source = contract_id or "the contract terms on the PO"
    return ChallengeFinding(
        severity="block",
        check="expedite_fee_conflict",
        message=(
            f"Expedite fee {action.fee_pct}% on {po.po_id} differs from the contract "
            f"({po.expedite_fee_pct}% per {source}). The contract wins (PRO-02): "
            f"use {po.expedite_fee_pct}%, or get a signed amendment first."
        ),
        evidence_ids=evidence,
    )
