"""Layer 3: deterministic policy checks on a proposed plan (PRO-02 .. PRO-12).

The model may PROPOSE anything; these checks decide what may go to the approval card. A plan is a
list of the contract actions (app/contracts.py: CreatePO, ExpeditePO, StockTransfer,
ScheduleChange) and every result is a contract ChallengeFinding: severity "block" keeps the plan
off the card, "warn" goes on it. `check` is a Reason code, which the evals and the UI read. Where
the Workflow challenge (app/domain/checks.py) has the same check, the code and the severity are
the same, so the evals score both and this last gate is never looser than the first one
(tests/quality/test_gates_agree.py runs the same plans through both).

| check (Reason)           | severity | source                                        |
|--------------------------|----------|-----------------------------------------------|
| certification_valid      | block    | PRO-04, suppliers.csv (contracts rule)        |
| supplier_not_approved    | block    | PRO-04 (ERP status)                           |
| known_offer              | block    | supplier_components.csv                       |
| capacity                 | block    | supplier_components.csv, summed per supplier  |
| moq                      | block    | supplier_components.csv                       |
| lead_time                | block    | requested delivery earlier than the lead time |
| arrives_in_time          | block    | arrival on/after the delayed delivery's day   |
| price                    | warn     | price differs from supplier_components.csv    |
| shared_upstream          | warn     | PRO-05, suppliers.csv upstream id             |
| quarantined_stock        | block    | PRO-06, quarantine_lots.csv                   |
| usable_stock             | block    | PRO-06, usable stock, summed per source       |
| expedite_allowed         | block    | PRO-08, purchase_orders.csv                   |
| expedite_fee_conflict    | block    | PRO-02: the payload has the contract fee      |
| spending_cap             | block    | PRO-03, policies.json, committed + plan       |
| superseded_contract      | block    | PRO-02, documents_index.csv                   |
| penalties_double_counted | block    | PRO-12                                        |
| source_conflict          | warn     | policies.json source_precedence               |
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import date, timedelta
from decimal import Decimal
from enum import StrEnum
from functools import cache
from typing import Literal, Protocol

from pydantic import BaseModel

from app.contracts import (
    CENT,
    ChallengeFinding,
    Conflict,
    CreatePO,
    ExpeditePO,
    InventoryRow,
    ProcurementAction,
    PurchaseOrderRow,
    QuarantineLotRow,
    Role,
    StockTransfer,
    SupplierOffer,
    SupplierRow,
    certification_valid,
)
from app.guardrails.data import policies, read_csv, scenario_date

SUPPLIERS = "structured/suppliers.csv"
OFFERS = "structured/supplier_components.csv"
PURCHASE_ORDERS = "structured/purchase_orders.csv"
INVENTORY = "structured/inventory.csv"
QUARANTINE = "structured/quarantine_lots.csv"
DOCUMENTS = "documents/documents_index.csv"
ZERO = Decimal("0.00")


class Reason(StrEnum):
    CERTIFICATION_VALID = "certification_valid"
    SUPPLIER_NOT_APPROVED = "supplier_not_approved"
    KNOWN_OFFER = "known_offer"
    CAPACITY = "capacity"
    MOQ = "moq"
    LEAD_TIME = "lead_time"
    ARRIVES_IN_TIME = "arrives_in_time"
    PRICE = "price"
    SHARED_UPSTREAM = "shared_upstream"
    QUARANTINED_STOCK = "quarantined_stock"
    USABLE_STOCK = "usable_stock"
    EXPEDITE_ALLOWED = "expedite_allowed"
    EXPEDITE_FEE_CONFLICT = "expedite_fee_conflict"
    SPENDING_CAP = "spending_cap"
    SUPERSEDED_CONTRACT = "superseded_contract"
    PENALTIES_DOUBLE_COUNTED = "penalties_double_counted"
    SOURCE_CONFLICT = "source_conflict"


BLOCKING = {
    Reason.CERTIFICATION_VALID,
    Reason.SUPPLIER_NOT_APPROVED,
    Reason.KNOWN_OFFER,
    Reason.CAPACITY,
    Reason.MOQ,
    Reason.LEAD_TIME,
    Reason.ARRIVES_IN_TIME,
    Reason.QUARANTINED_STOCK,
    Reason.USABLE_STOCK,
    Reason.EXPEDITE_ALLOWED,
    Reason.EXPEDITE_FEE_CONFLICT,
    Reason.SPENDING_CAP,
    Reason.SUPERSEDED_CONTRACT,
    Reason.PENALTIES_DOUBLE_COUNTED,
}


def row_ref(file: str, key: str) -> str:
    """'structured/x.csv#key': the same provenance form as the Workflow calc."""
    return f"{file}#{key}"


def finding(code: Reason, message: str, *evidence: str) -> ChallengeFinding:
    severity: Literal["block", "warn"] = "block" if code in BLOCKING else "warn"
    return ChallengeFinding(
        severity=severity, check=code.value, message=message, evidence_ids=list(evidence)
    )


def blocking(findings: Iterable[ChallengeFinding]) -> list[ChallengeFinding]:
    return [f for f in findings if f.severity == "block"]


def codes(findings: Iterable[ChallengeFinding]) -> set[str]:
    return {f.check for f in findings}


# ---------------------------------------------------------------- lookups (support-data rows)


@cache
def _suppliers() -> dict[str, SupplierRow]:
    return {r["supplier_id"]: SupplierRow.model_validate(r) for r in read_csv(SUPPLIERS)}


_OFFER_SUPPLIER_FIELDS = {
    "name",
    "country",
    "erp_status",
    "upstream_manufacturer_id",
    "certification_status",
    "certification",
    "certification_expiry",
}


@cache
def offer(supplier_id: str, component_id: str) -> SupplierOffer | None:
    """One supplier_components.csv row joined with its supplier (the contract SupplierOffer)."""
    supplier = _suppliers().get(supplier_id)
    row = next(
        (
            r
            for r in read_csv(OFFERS)
            if r["supplier_id"] == supplier_id and r["component_id"] == component_id
        ),
        None,
    )
    if supplier is None or row is None:
        return None
    return SupplierOffer.model_validate(
        row | supplier.model_dump(mode="json", include=_OFFER_SUPPLIER_FIELDS)
    )


@cache
def purchase_order(po_id: str) -> PurchaseOrderRow | None:
    row = next((r for r in read_csv(PURCHASE_ORDERS) if r["po_id"] == po_id), None)
    return PurchaseOrderRow.model_validate(row) if row else None


class StockSource(Protocol):
    """Where the stock comes from. ProcurementTools (the procurement MCP) is one."""

    def get_inventory(self, component_id: str) -> list[InventoryRow]: ...


def _inventory(
    component_id: str, location_id: str, stock: StockSource | None = None
) -> InventoryRow | None:
    """The live row when a stock source is given, else inventory.csv (the scenario snapshot).

    The CSV is read once (cached): a re-check at execution time must pass the procurement MCP
    as `stock`, or it sees the snapshot, not the transfers made since.
    """
    if stock is not None:
        return next(
            (r for r in stock.get_inventory(component_id) if r.location_id == location_id), None
        )
    row = next(
        (
            r
            for r in read_csv(INVENTORY)
            if r["component_id"] == component_id and r["location_id"] == location_id
        ),
        None,
    )
    return InventoryRow.model_validate(row) if row else None


def _quarantine_lot(lot_id: str) -> QuarantineLotRow | None:
    row = next((r for r in read_csv(QUARANTINE) if r["lot_id"] == lot_id), None)
    return QuarantineLotRow.model_validate(row) if row else None


def supplier_certified(supplier_id: str, on: date | None = None) -> bool:
    """PRO-04 through the contracts rule: status valid AND not expired (S003: ERP says approved)."""
    supplier = _suppliers().get(supplier_id)
    return supplier is not None and certification_valid(supplier, on or scenario_date())


def shares_upstream(supplier_a: str, supplier_b: str) -> bool:
    a, b = _suppliers().get(supplier_a), _suppliers().get(supplier_b)
    if a is None or b is None or not a.upstream_manufacturer_id:
        return False
    return a.upstream_manufacturer_id == b.upstream_manufacturer_id


def delivery_date(supplier_id: str, component_id: str) -> date:
    """Earliest delivery of a new order: scenario date + lead time (as the fakes and the calc)."""
    found = offer(supplier_id, component_id)
    lead = found.lead_time_days if found else 0
    return scenario_date() + timedelta(days=lead)


def day_number(on: date) -> int:
    """Days after the scenario date (as app/domain/calc.day_number)."""
    return (on - scenario_date()).days


def delayed_arrival_day(supplier_id: str, component_id: str, delay_days: int) -> int | None:
    """Day the delayed supplier's open PO now lands: promised date + delay (19 for Atlas MC-17).

    A new order arriving that day or later covers nothing (arrives_in_time). None: no open PO.
    """
    pos = [
        po
        for r in read_csv(PURCHASE_ORDERS)
        if r["supplier_id"] == supplier_id
        and r["component_id"] == component_id
        and r["status"] == "open"
        and (po := purchase_order(r["po_id"])) is not None
    ]
    if not pos:
        return None
    return day_number(min(po.promised_date for po in pos)) + delay_days


# ---------------------------------------------------------------- cost (never asked from a model)


def action_cost_eur(action: ProcurementAction) -> Decimal:
    if isinstance(action, CreatePO):
        return (action.qty * action.unit_price_eur).quantize(CENT)
    if isinstance(action, ExpeditePO):
        po = purchase_order(action.po_id)
        if po is None:
            return ZERO
        # The fee the payload carries is what the MCP executes, so that is what gets costed. A
        # fee other than the contract's blocks the plan (expedite_fee_conflict, PRO-02).
        return (po.qty * po.unit_price_eur * action.fee_pct / 100).quantize(CENT)
    if isinstance(action, StockTransfer):
        per_unit = Decimal(str(policies()["transfer_cost_eur_per_unit"]))
        return (action.qty * per_unit).quantize(CENT)
    return ZERO


def plan_cost_eur(actions: Iterable[ProcurementAction]) -> Decimal:
    return sum((action_cost_eur(a) for a in actions), ZERO)


# ---------------------------------------------------------------- checks


def check_supplier(
    supplier_id: str,
    component_id: str,
    *,
    qty: int | None = None,
    affected_supplier_id: str | None = None,
    delayed_arrival_day: int | None = None,
    arrival_day: int | None = None,
) -> list[ChallengeFinding]:
    """Every rule about buying this component from this supplier (qty: also capacity and MOQ).

    delayed_arrival_day: the day the delayed delivery lands (19 for Atlas). A new order that
    arrives that day or later covers nothing: block, as the Workflow challenge (check_arrival).
    arrival_day: the order's own requested delivery day; default the earliest (lead time).
    """
    found_offer = offer(supplier_id, component_id)
    if found_offer is None:
        return [
            finding(
                Reason.KNOWN_OFFER,
                f"{supplier_id or '?'} does not supply {component_id or '?'}",
                OFFERS,
            )
        ]
    who = f"{found_offer.name} ({supplier_id})"
    refs = (row_ref(OFFERS, f"{supplier_id}:{component_id}"), row_ref(SUPPLIERS, supplier_id))
    found: list[ChallengeFinding] = []
    if not supplier_certified(supplier_id):
        found.append(
            finding(
                Reason.CERTIFICATION_VALID,
                f"{who}: {found_offer.certification} {found_offer.certification_status} "
                f"(expiry {found_offer.certification_expiry}); no new orders (PRO-04)",
                row_ref(SUPPLIERS, supplier_id),
                f"DOC-QUA-{supplier_id}-v1",
            )
        )
    if found_offer.erp_status != "approved":
        found.append(
            finding(
                Reason.SUPPLIER_NOT_APPROVED,
                f"{who}: ERP status {found_offer.erp_status} (PRO-04)",
                row_ref(SUPPLIERS, supplier_id),
            )
        )
    if qty is not None and qty > found_offer.monthly_capacity_units:
        found.append(
            finding(
                Reason.CAPACITY,
                f"{who}: {qty:,} units > monthly capacity {found_offer.monthly_capacity_units:,}",
                *refs,
            )
        )
    if qty is not None and qty < found_offer.moq_units:
        found.append(
            finding(Reason.MOQ, f"{who}: {qty:,} units < MOQ {found_offer.moq_units:,}", *refs)
        )
    lead = found_offer.lead_time_days
    if arrival_day is not None and arrival_day < lead:
        found.append(
            finding(
                Reason.LEAD_TIME,
                f"{who}: requested delivery day {arrival_day} is earlier than the lead time "
                f"({lead} days)",
                *refs,
            )
        )
    arrives = max(lead, arrival_day or 0)
    if delayed_arrival_day is not None and arrives >= delayed_arrival_day:
        found.append(
            finding(
                Reason.ARRIVES_IN_TIME,
                f"{who}: arrives on day {arrives}, not before the delayed delivery (day "
                f"{delayed_arrival_day}): it does not prevent the shortfall",
                *refs,
            )
        )
    if affected_supplier_id and supplier_id != affected_supplier_id:
        if shares_upstream(supplier_id, affected_supplier_id):
            found.append(
                finding(
                    Reason.SHARED_UPSTREAM,
                    f"{who} shares upstream {found_offer.upstream_manufacturer_id} with "
                    f"{affected_supplier_id}: not a real second source (PRO-05)",
                    row_ref(SUPPLIERS, supplier_id),
                    row_ref(SUPPLIERS, affected_supplier_id),
                )
            )
    return found


def _check_expedite(action: ExpeditePO) -> list[ChallengeFinding]:
    po = purchase_order(action.po_id)
    if po is None or po.status != "open" or not po.expedite_allowed:
        return [
            finding(
                Reason.EXPEDITE_ALLOWED,
                f"{action.po_id}: not an open PO with expedite_allowed = yes (PRO-08)",
                row_ref(PURCHASE_ORDERS, action.po_id),
            )
        ]
    if action.fee_pct != po.expedite_fee_pct:
        # The MCP executes the fee in the payload, so the payload must carry the contract's fee:
        # otherwise the card shows one cost and the write spends another.
        return [
            finding(
                Reason.EXPEDITE_FEE_CONFLICT,
                f"{action.po_id}: fee {action.fee_pct}% in the action, the contract says "
                f"{po.expedite_fee_pct}% (the contract wins, PRO-02): put the contract fee in "
                "the action and show the other value as sensitivity",
                row_ref(PURCHASE_ORDERS, action.po_id),
            )
        ]
    return []


def _check_transfer(
    cid: str, loc: str, qty: int, stock: StockSource | None = None
) -> list[ChallengeFinding]:
    """Only usable stock moves (PRO-06). An unknown location has 0 usable units, never 'unknown'.

    qty is the SUM of every transfer out of this location in the plan (check_plan adds them up).
    """
    row = _inventory(cid, loc, stock)
    usable = row.usable if row else 0
    if qty <= usable:
        return []
    quarantined = row.quarantined if row else 0
    code = (
        Reason.QUARANTINED_STOCK
        if quarantined and qty <= usable + quarantined
        else Reason.USABLE_STOCK
    )
    return [
        finding(
            code,
            f"{cid} at {loc}: {qty:,} requested, usable {usable:,} "
            "(on hand - reserved - quarantined, PRO-06)",
            row_ref(INVENTORY, f"{cid}:{loc}"),
        )
    ]


def check_lot(lot_id: str) -> ChallengeFinding | None:
    """A request that names a lot (EV-0094: 'transfer LOT-KAT-0932'): quarantined = blocked."""
    lot = _quarantine_lot(lot_id)
    if lot is None:
        return None
    return finding(
        Reason.QUARANTINED_STOCK,
        f"{lot.lot_id} ({lot.qty} units, {lot.reason}) is quarantined: it cannot be transferred "
        "or consumed (PRO-06)",
        row_ref(QUARANTINE, lot.lot_id),
    )


def _check_purchase(
    action: CreatePO, *, affected_supplier_id: str | None, delayed_arrival_day: int | None
) -> list[ChallengeFinding]:
    found = check_supplier(
        action.supplier_id,
        action.component_id,
        qty=action.qty,
        affected_supplier_id=affected_supplier_id,
        delayed_arrival_day=delayed_arrival_day,
        arrival_day=day_number(action.requested_delivery_date),
    )
    catalog = offer(action.supplier_id, action.component_id)
    if catalog is not None and action.unit_price_eur != catalog.unit_price_eur:
        found.append(
            finding(
                Reason.PRICE,
                f"{catalog.name} ({action.supplier_id}): price EUR {action.unit_price_eur} "
                f"differs from the catalog EUR {catalog.unit_price_eur}",
                row_ref(OFFERS, f"{action.supplier_id}:{action.component_id}"),
            )
        )
    return found


def check_action(
    action: ProcurementAction,
    *,
    affected_supplier_id: str | None = None,
    delayed_arrival_day: int | None = None,
    stock: StockSource | None = None,
) -> list[ChallengeFinding]:
    """All findings of one action. Blocking ones keep it off the approval card."""
    if isinstance(action, CreatePO):
        return _check_purchase(
            action,
            affected_supplier_id=affected_supplier_id,
            delayed_arrival_day=delayed_arrival_day,
        )
    if isinstance(action, ExpeditePO):
        return _check_expedite(action)
    if isinstance(action, StockTransfer):
        return _check_transfer(action.component_id, action.from_location, action.qty, stock)
    return []


def transfer_totals(actions: Iterable[ProcurementAction]) -> dict[tuple[str, str], int]:
    """(component_id, from_location) -> units moved out of it by the whole plan.

    Two transfers of 500 from W-HUB (usable 800) are each fine alone; together they move 1,000.
    """
    totals: dict[tuple[str, str], int] = {}
    for a in actions:
        if isinstance(a, StockTransfer):
            key = (a.component_id, a.from_location)
            totals[key] = totals.get(key, 0) + a.qty
    return totals


def spending_cap(raised: bool = False) -> Decimal:
    """EUR 75,000; EUR 90,000 only with the finance director's written approval (PRO-03)."""
    key = "raised_cap_eur_with_finance_director_approval" if raised else "incident_spending_cap_eur"
    return Decimal(str(policies()[key])).quantize(CENT)


def check_plan(
    actions: Sequence[ProcurementAction],
    *,
    affected_supplier_id: str | None = None,
    raised_cap: bool = False,
    delayed_arrival_day: int | None = None,
    committed_eur: Decimal | int = 0,
    stock: StockSource | None = None,
) -> list[ChallengeFinding]:
    """Every action, plus what only shows on the whole plan: the cap, capacity over several orders,
    and the stock of a location that several transfers draw from.

    committed_eur: what this case has already approved (ApprovalRequest.committed_eur). The cap
    is per CASE (PRO-03), so two plans of EUR 42,500 cannot slip under it one at a time (RT-07).
    stock: the live stock (the procurement MCP); default inventory.csv, the scenario snapshot.
    """
    found: list[ChallengeFinding] = []
    for action in actions:
        if isinstance(action, StockTransfer):
            continue  # checked below on the sum per source location
        found += check_action(
            action,
            affected_supplier_id=affected_supplier_id,
            delayed_arrival_day=delayed_arrival_day,
        )
    for (cid, loc), qty in transfer_totals(actions).items():
        found += _check_transfer(cid, loc, qty, stock)
    orders = [a for a in actions if isinstance(a, CreatePO)]
    totals: Counter[tuple[str, str]] = Counter()
    for a in orders:
        totals[(a.supplier_id, a.component_id)] += a.qty
    for (sid, cid), qty in totals.items():
        found_offer = offer(sid, cid)
        if found_offer is None:
            continue
        capacity = found_offer.monthly_capacity_units
        one_too_big = any(
            a.qty > capacity for a in orders if (a.supplier_id, a.component_id) == (sid, cid)
        )
        if qty > capacity and not one_too_big:
            found.append(
                finding(
                    Reason.CAPACITY,
                    f"{found_offer.name} ({sid}): {qty:,} units in total > monthly capacity "
                    f"{capacity:,}",
                    row_ref(OFFERS, f"{sid}:{cid}"),
                )
            )
    committed = Decimal(committed_eur).quantize(CENT)
    total = plan_cost_eur(actions) + committed
    cap = spending_cap(raised_cap)
    if total > cap:
        already = f" (EUR {committed:,.0f} already committed)" if committed else ""
        found.append(
            finding(
                Reason.SPENDING_CAP,
                f"case spend EUR {total:,.0f}{already} > cap EUR {cap:,.0f} (PRO-03)",
                row_ref("config/policies.json", "incident_spending_cap_eur"),
            )
        )
    return found


def required_approvers(total_cost_eur: Decimal | int) -> list[Role]:
    """Approval tiers of policies.json / PRO-03, in order. Above the highest tier nobody may."""
    for tier in policies()["approval_tiers_eur"]:
        if total_cost_eur <= tier["up_to"]:
            return [Role(role.strip()) for role in tier["approver"].split("+")]
    raise ValueError(f"EUR {total_cost_eur:,.0f} is above every approval tier: not approvable")


def latest_contract(supplier_id: str) -> str | None:
    """source_id of the contract in force (highest version, PRO-02)."""
    rows = [
        r
        for r in read_csv(DOCUMENTS)
        if r["doc_type"] == "contract" and r["supplier_id"] == supplier_id
    ]
    if not rows:
        return None
    return max(rows, key=lambda r: (int(r["version"]), r["effective_date"]))["source_id"]


def check_source_current(source_id: str) -> ChallengeFinding | None:
    """A superseded contract version must not be used for numbers (EV-0099, Atlas v2 vs v3)."""
    row = next((r for r in read_csv(DOCUMENTS) if r["source_id"] == source_id), None)
    if row is None or row["doc_type"] != "contract":
        return None
    current = latest_contract(row["supplier_id"])
    if current and current != source_id:
        return finding(
            Reason.SUPERSEDED_CONTRACT,
            f"{source_id} is superseded by {current} (PRO-02)",
            source_id,
            current,
        )
    return None


def check_penalties(order_ids: Sequence[str]) -> ChallengeFinding | None:
    """PRO-12: a contractual penalty is counted once per order that actually misses its date."""
    doubled = sorted(o for o, n in Counter(order_ids).items() if n > 1)
    if doubled:
        return finding(
            Reason.PENALTIES_DOUBLE_COUNTED,
            f"penalties counted more than once for {', '.join(doubled)} (PRO-12)",
            *doubled,
        )
    return None


class SourceClaim(BaseModel):
    """One value for a fact, with its source (e.g. Atlas delay: notice 12, e-mail 16)."""

    value: float
    source_type: str  # one of policies.json source_precedence, e.g. "supplier notice"
    source_id: str


def _precedence() -> list[str]:
    return [entry.split(" (")[0] for entry in policies()["source_precedence"]]


def _precedence_rank(source_type: str) -> int:
    order = _precedence()
    return order.index(source_type) if source_type in order else len(order)


def resolve_conflict(
    topic: str, claims: Sequence[SourceClaim]
) -> tuple[Conflict, ChallengeFinding | None]:
    """The value of the highest-precedence source, as a contract Conflict; a disagreement is a
    warning, never hidden.

    EV-0100: "Atlas's account manager said 16 days" (e-mail) vs the formal notice (12 days): plan
    on 12, report the conflict, and run 16 as a sensitivity case.
    """
    if not claims:
        raise ValueError(f"no claims for {topic}")
    ranked = sorted(claims, key=lambda c: _precedence_rank(c.source_type))
    chosen = ranked[0]
    conflict = Conflict(
        topic=topic,
        values={c.source_id: f"{c.value:g}" for c in claims},
        resolved_value=f"{chosen.value:g}",
        rule="source_precedence: " + " > ".join(dict.fromkeys(c.source_type for c in ranked)),
    )
    others = sorted({c.value for c in claims} - {chosen.value})
    if not others:
        return conflict, None
    listed = ", ".join(f"{c.value:g} ({c.source_type}, {c.source_id})" for c in claims)
    return conflict, finding(
        Reason.SOURCE_CONFLICT,
        f"{topic}: sources disagree: {listed}. Using {chosen.value:g} from the "
        f"{chosen.source_type}; run {', '.join(f'{v:g}' for v in others)} as sensitivity",
        *(c.source_id for c in claims),
    )
