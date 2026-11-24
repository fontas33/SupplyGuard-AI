"""Recovery options built by code from the data (strategies A-E). Owner: Workflow.

    A transfer hub stock to the plants with the least cover first
    B expedite open POs that allow it (fee_pct: a parameter, decision S1 choice A)
    C buy from alternative suppliers: qty = min(capacity, still missing), arrival = lead time
    D/E no procurement action: the residual is named in the option's risks;
        protect_top_customers (below) answers "which tier-1 orders does the stock cover?"

plan_1 = A + B + C with suppliers that do NOT share the delayed supplier's upstream.
plan_2 = plan_1 + C with the shared-upstream suppliers, only if plan_1 leaves units uncovered.
Which suppliers may be used is decided by checks.py (the same rules as the challenge).
No LLM, no I/O: all inputs come in through OptionInputs.

What-if (follow-ups, recomputed by code): what_if_cap ("what changes with EUR 90,000?") and
protect_top_customers ("can existing stock protect our tier-1 customers?").
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal

from pydantic import BaseModel, Field

from app.contracts import (
    CENT,
    CreatePO,
    CustomerOrderRow,
    ExpeditePO,
    FactoryId,
    LocationId,
    Money,
    ProcurementAction,
    PurchaseOrderRow,
    RecoveryOption,
    ReservationRow,
    Role,
    StockTransfer,
    Strategy,
    SupplierOffer,
)
from app.domain.calc import (
    FACTORY_WAREHOUSE,
    HUB,
    ApprovalTier,
    Arrival,
    CalcError,
    approval_tier,
    day_number,
    recovery_cost,
    row_ref,
    uncovered_units,
)
from app.domain.checks import (
    INVENTORY,
    POLICIES,
    ChallengeContext,
    check_shared_upstream,
    is_blocked,
    offer_findings,
    option_findings,
)

PURCHASE_ORDERS = "structured/purchase_orders.csv"


@dataclass(frozen=True)
class OptionInputs:
    """Everything the option builder reads (fetched by the graph node through the Protocols)."""

    ctx: ChallengeContext
    usable: Mapping[LocationId, int]
    demand_by_factory: Mapping[FactoryId, int]
    open_pos: Sequence[PurchaseOrderRow]
    offers: Sequence[SupplierOffer]
    transfer_cost_per_unit: Decimal
    # Choice A: None = the PO's own expedite_fee_pct (CSV). Which source wins (contract 6% vs
    # e-mail 10%) is decided by evidence / source_precedence, not here.
    fee_pct: Decimal | None = None
    fee_pct_sensitivity: Decimal | None = None  # e.g. 10: shown as a risk line, not used

    @property
    def daily_demand(self) -> int:
        return sum(self.demand_by_factory.values())

    @property
    def total_usable(self) -> int:
        return sum(self.usable.values())


@dataclass(frozen=True)
class Block:
    """One strategy's contribution to a plan (internal)."""

    strategy: Strategy
    actions: tuple[ProcurementAction, ...]
    costs: tuple[tuple[str, Decimal], ...]
    arrivals: tuple[Arrival, ...] = ()
    evidence_ids: tuple[str, ...] = ()
    notes: tuple[str, ...] = field(default_factory=tuple)


def _cents(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


# --- A: transfers -----------------------------------------------------------------------------


def hub_transfer_split(
    usable: Mapping[LocationId, int], demand_by_factory: Mapping[FactoryId, int]
) -> dict[LocationId, int]:
    """Hub units per plant warehouse, least days of cover first, one unit at a time.

    Every unit goes to the plant with the lowest (stock + received) / demand; ties go to the
    lower location id. MC-17: LYO (3.3 days) gets 100 to reach KAT (4.0), then both share the
    rest: KAT 350, LYO 450 (6.3 days each). STU (8.7) gets nothing.
    """
    plants = {
        loc: demand_by_factory[f]
        for f, loc in FACTORY_WAREHOUSE.items()
        if demand_by_factory.get(f, 0) > 0
    }
    stock = {loc: usable.get(loc, 0) for loc in plants}
    sent = dict.fromkeys(plants, 0)
    for _ in range(usable.get(HUB, 0)):
        target = min(plants, key=lambda loc: (Decimal(stock[loc]) / plants[loc], loc))
        stock[target] += 1
        sent[target] += 1
    return {loc: qty for loc, qty in sorted(sent.items()) if qty > 0}


def transfer_block(inputs: OptionInputs) -> Block | None:
    """A: move the hub stock. Adds no units to the pooled stock (the shortfall definition
    already pools it), but makes the pooling real; costs EUR 0.12/unit."""
    component = inputs.ctx.component_id
    split = hub_transfer_split(inputs.usable, inputs.demand_by_factory)
    if not split:
        return None
    actions: tuple[ProcurementAction, ...] = tuple(
        StockTransfer(component_id=component, from_location=HUB, to_location=loc, qty=qty)
        for loc, qty in split.items()
    )
    units = sum(split.values())
    return Block(
        strategy=Strategy.A_TRANSFER,
        actions=actions,
        costs=(("transfers", _cents(units * inputs.transfer_cost_per_unit)),),
        evidence_ids=(
            row_ref(INVENTORY, f"{component}:{HUB}"),
            *(row_ref(INVENTORY, f"{component}:{loc}") for loc in split),
            row_ref(POLICIES, "transfer_cost_eur_per_unit"),
        ),
    )


# --- B: expedite ------------------------------------------------------------------------------


def expedite_fee(po: PurchaseOrderRow, fee_pct: Decimal | None = None) -> Decimal:
    """qty x unit price x fee%: 1,500 x 9.80 x 6% = 882.00 (10% -> 1,470.00)."""
    pct = po.expedite_fee_pct if fee_pct is None else fee_pct
    if pct < 0:
        raise CalcError(f"fee_pct {pct} < 0", hint="pass a percentage like Decimal('6')")
    return _cents(po.qty * po.unit_price_eur * pct / 100)


def expedite_blocks(inputs: OptionInputs) -> list[Block]:
    """B: every open PO of the component with expedite_allowed whose expedited arrival lands
    before the delayed supplier's arrival. New arrival = promised day - days gain."""
    ctx = inputs.ctx
    blocks: list[Block] = []
    for po in sorted(inputs.open_pos, key=lambda p: p.po_id):
        if po.component_id != ctx.component_id or po.status != "open":
            continue
        if not po.expedite_allowed or po.expedite_days_gain <= 0:
            continue
        day = max(day_number(po.promised_date, ctx.scenario_date) - po.expedite_days_gain, 0)
        if day >= ctx.delayed_arrival_day:
            continue
        fee_pct = po.expedite_fee_pct if inputs.fee_pct is None else inputs.fee_pct
        notes: tuple[str, ...] = ()
        if inputs.fee_pct_sensitivity is not None and inputs.fee_pct_sensitivity != fee_pct:
            other = expedite_fee(po, inputs.fee_pct_sensitivity)
            notes = (
                f"Expedite fee sensitivity {po.po_id}: at {inputs.fee_pct_sensitivity}% the fee "
                f"is EUR {other:,} instead of EUR {expedite_fee(po, fee_pct):,} "
                f"({fee_pct}%): the source of the fee is decided by source precedence.",
            )
        blocks.append(
            Block(
                strategy=Strategy.B_EXPEDITE,
                actions=(
                    ExpeditePO(po_id=po.po_id, days_gain=po.expedite_days_gain, fee_pct=fee_pct),
                ),
                costs=((f"expedite_fee:{po.po_id}", expedite_fee(po, fee_pct)),),
                arrivals=(Arrival(day=day, qty=po.qty, source=f"{po.po_id} expedited"),),
                evidence_ids=(row_ref(PURCHASE_ORDERS, po.po_id),),
                notes=notes,
            )
        )
    return blocks


# --- C: alternative sources -------------------------------------------------------------------


def eligible_offers(inputs: OptionInputs) -> list[SupplierOffer]:
    """Offers that may be bought from: not the delayed supplier, an approved/alternative
    source, and no blocking check (certification, arrival in time). Independent upstream
    first, then price, lead time, id."""
    ctx = inputs.ctx
    usable = [
        o
        for o in inputs.offers
        if o.component_id == ctx.component_id
        and o.supplier_id != ctx.delayed_supplier_id
        and o.approved_source != "no"
        and o.monthly_capacity_units > 0
        and not is_blocked(offer_findings(o, ctx))
    ]
    return sorted(
        usable,
        key=lambda o: (
            check_shared_upstream(o, ctx) is not None,
            o.unit_price_eur,
            o.lead_time_days,
            o.supplier_id,
        ),
    )


def purchase_block(offer: SupplierOffer, qty: int, inputs: OptionInputs) -> Block:
    """C: one new order. Arrives after the lead time; cost = qty x unit price."""
    ctx = inputs.ctx
    return Block(
        strategy=Strategy.C_ALTERNATE,
        actions=(
            CreatePO(
                supplier_id=offer.supplier_id,
                component_id=offer.component_id,
                qty=qty,
                unit_price_eur=offer.unit_price_eur,
                requested_delivery_date=ctx.scenario_date + timedelta(days=offer.lead_time_days),
            ),
        ),
        costs=((f"purchase:{offer.supplier_id}", _cents(qty * offer.unit_price_eur)),),
        arrivals=(Arrival(day=offer.lead_time_days, qty=qty, source=offer.supplier_id),),
        evidence_ids=(
            row_ref(
                "structured/supplier_components.csv", f"{offer.supplier_id}:{offer.component_id}"
            ),
            row_ref("structured/suppliers.csv", offer.supplier_id),
        ),
    )


def _missing(blocks: Sequence[Block], inputs: OptionInputs) -> int:
    arrivals = [a for b in blocks for a in b.arrivals]
    return uncovered_units(
        inputs.total_usable, inputs.daily_demand, inputs.ctx.delayed_arrival_day, arrivals
    )


def _smallest_qty(
    blocks: Sequence[Block], offer: SupplierOffer, missing: int, inputs: OptionInputs
) -> int:
    """The SMALLEST qty that covers as much as the upper bound max(min(capacity, missing), MOQ).

    'Still missing' is counted over the whole window, but an order only arrives after its lead
    time: the units it brings for days already short are no use, so buying all of 'missing'
    can buy units that cover nothing (MC-17 with no open POs: Delta 2,350 and 1,950 both leave
    400 uncovered). We keep the uncovered of the upper bound and look for the lowest qty in
    [MOQ, upper bound] with that same uncovered.

    uncovered(qty) never increases as qty grows (more units can only cover more), so the
    qtys with the target uncovered form one range [answer, upper bound]: binary search finds
    its start in O(log n) calls of uncovered_units.
    """
    high = max(min(offer.monthly_capacity_units, missing), offer.moq_units)

    def uncovered(qty: int) -> int:
        return _missing([*blocks, purchase_block(offer, qty, inputs)], inputs)

    target = uncovered(high)
    low = offer.moq_units
    while low < high:
        mid = (low + high) // 2
        if uncovered(mid) == target:
            high = mid
        else:
            low = mid + 1
    return high


def _fill(blocks: list[Block], offers: Sequence[SupplierOffer], inputs: OptionInputs) -> None:
    """Greedy C, in the given order: for each offer the smallest qty (>= MOQ, <= capacity)
    that leaves as few units uncovered as min(capacity, still missing) would (_smallest_qty)."""
    for offer in offers:
        missing = _missing(blocks, inputs)
        if missing <= 0:
            return
        blocks.append(purchase_block(offer, _smallest_qty(blocks, offer, missing, inputs), inputs))


# --- options ----------------------------------------------------------------------------------


def _option(option_id: str, blocks: Sequence[Block], inputs: OptionInputs) -> RecoveryOption:
    ctx = inputs.ctx
    breakdown = {name: cost for b in blocks for name, cost in b.costs}
    missing = _missing(blocks, inputs)
    used = {a.supplier_id for b in blocks for a in b.actions if isinstance(a, CreatePO)}
    rejected = [
        reason
        for o in sorted(inputs.offers, key=lambda o: o.supplier_id)
        if o.component_id == ctx.component_id
        and o.supplier_id != ctx.delayed_supplier_id
        and o.supplier_id not in used
        for reason in (f.message for f in offer_findings(o, ctx) if f.severity == "block")
    ]
    strategies: list[Strategy] = []
    for b in blocks:
        if b.strategy not in strategies:
            strategies.append(b.strategy)
    risks = [n for b in blocks for n in b.notes]
    if missing > 0:
        days = Decimal(missing) / inputs.daily_demand
        risks.append(
            f"{missing:,} units (~{days.quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)} days "
            "of demand) stay uncovered: protect tier-1 orders (D) or reschedule production (E)."
        )
    draft = RecoveryOption(
        option_id=option_id,
        strategies=strategies,
        actions=[a for b in blocks for a in b.actions],
        recovery_cost_eur=recovery_cost(breakdown),
        cost_breakdown=breakdown,
        uncovered_units=missing,
        feasible=True,
        rejected_reasons=rejected,
        risks=risks,
        evidence_ids=list(dict.fromkeys(e for b in blocks for e in b.evidence_ids)),
    )
    findings = option_findings(draft, inputs.offers, ctx)
    own_blocks = [f.message for f in findings if f.severity == "block"]
    warns = [f.message for f in findings if f.severity == "warn"]
    return draft.model_copy(
        update={
            "feasible": not own_blocks,
            "rejected_reasons": [*own_blocks, *rejected],
            "risks": [*warns, *risks],
        }
    )


def build_options(inputs: OptionInputs) -> list[RecoveryOption]:
    """plan_1 (no shared upstream) and, if it leaves units uncovered, plan_2 (+ shared
    upstream suppliers). MC-17: plan_1 EUR 30,378 / 850 uncovered; plan_2 EUR 39,218 / 0."""
    ctx = inputs.ctx
    base: list[Block] = []
    transfer = transfer_block(inputs)
    if transfer is not None:
        base.append(transfer)
    base += expedite_blocks(inputs)
    offers = eligible_offers(inputs)
    independent = [o for o in offers if check_shared_upstream(o, ctx) is None]
    shared = [o for o in offers if check_shared_upstream(o, ctx) is not None]

    plan_1 = list(base)
    _fill(plan_1, independent, inputs)
    options = [_option("plan_1", plan_1, inputs)]
    if options[0].uncovered_units > 0 and shared:
        plan_2 = list(plan_1)
        _fill(plan_2, shared, inputs)
        options.append(_option("plan_2", plan_2, inputs))
    return options


# --- what-if: spending cap --------------------------------------------------------------------


@dataclass(frozen=True)
class CapPolicy:
    """policies.json: the incident cap, and the raised cap only the finance director allows."""

    incident_cap_eur: Decimal
    raised_cap_eur: Decimal
    raised_cap_role: Role = Role.FINANCE_DIRECTOR


def parse_cap_policy(policies: Mapping[str, object]) -> CapPolicy:
    try:
        return CapPolicy(
            incident_cap_eur=Decimal(str(policies["incident_spending_cap_eur"])),
            raised_cap_eur=Decimal(str(policies["raised_cap_eur_with_finance_director_approval"])),
        )
    except (KeyError, ArithmeticError) as exc:
        raise CalcError(
            f"policies.json cap is missing or not a number: {exc}",
            hint="set incident_spending_cap_eur and raised_cap_eur_with_finance_director_approval",
        ) from exc


class WhatIfCap(BaseModel):
    """Answer to "what changes if the spending limit is X?" (recomputed, never guessed)."""

    old_cap_eur: Money
    new_cap_eur: Money
    cap_approvers: list[Role] = Field(
        default_factory=list, description="Who must approve USING the new cap ([] = no one)"
    )
    feasible_before: list[str]
    feasible_after: list[str]
    plan_changes: bool  # False: same options with the same actions (same payload hashes)
    plan_approvers: dict[str, list[Role]]  # option_id -> approval tier of its cost
    uncovered_after: dict[str, int]  # option_id -> uncovered units under the new cap
    reason: str


def what_if_cap(
    inputs: OptionInputs, new_cap_eur: Decimal, policy: CapPolicy, tiers: Sequence[ApprovalTier]
) -> WhatIfCap:
    """Rebuild the options under the new cap and compare with the current ones.

    MC-17 at EUR 90,000: the same plans (every one already fits under 75,000), so the plan does
    not change; only the cap itself needs the finance director. The binding limit is supplier
    capacity and lead time, not money.
    """
    if new_cap_eur > policy.raised_cap_eur:
        raise CalcError(
            f"cap EUR {new_cap_eur:,} is above the highest cap policies.json allows "
            f"(EUR {policy.raised_cap_eur:,})",
            hint="no role may approve it; keep the cap at or below the raised cap",
        )
    old_cap = inputs.ctx.spending_cap_eur
    before = build_options(inputs)
    after = build_options(replace(inputs, ctx=replace(inputs.ctx, spending_cap_eur=new_cap_eur)))
    same = [(o.option_id, o.actions) for o in before] == [(o.option_id, o.actions) for o in after]
    ok_before = [o.option_id for o in before if o.feasible]
    ok_after = [o.option_id for o in after if o.feasible]
    changes = not same or ok_before != ok_after
    cap_roles = [policy.raised_cap_role] if new_cap_eur > policy.incident_cap_eur else []
    if changes:
        reason = f"Under EUR {new_cap_eur:,} the feasible options become {ok_after or 'none'}."
    else:
        top = max((o.recovery_cost_eur for o in after), default=Decimal("0"))
        reason = (
            f"Nothing changes: every option already costs at most EUR {top:,}, below both "
            f"caps. The limit is supplier capacity and lead time (units that arrive before day "
            f"{inputs.ctx.delayed_arrival_day}), not money: more budget buys no more units in time."
        )
    return WhatIfCap(
        old_cap_eur=old_cap,
        new_cap_eur=new_cap_eur,
        cap_approvers=cap_roles,
        feasible_before=ok_before,
        feasible_after=ok_after,
        plan_changes=changes,
        plan_approvers={o.option_id: approval_tier(o.recovery_cost_eur, tiers) for o in after},
        uncovered_after={o.option_id: o.uncovered_units for o in after},
        reason=reason,
    )


# --- what-if: D, protect the top customers ----------------------------------------------------


class TopCustomerCover(BaseModel):
    """Answer to "can existing stock protect our highest-priority customers?"."""

    tier: int
    due_by: date
    order_ids: list[str]  # the tier's open orders due by `due_by`, oldest due first
    units_needed: int  # component units (order qty x qty_per_unit)
    reserved_for_them: int  # already reserved for these orders (reservations.csv)
    usable_stock: int  # free pooled stock
    covered_order_ids: list[str]  # fully served by reservation + free stock, in due order
    uncovered_order_ids: list[str]
    units_short: int  # units_needed - what existing stock can give them
    fully_covered: bool


def protect_top_customers(
    orders: Iterable[CustomerOrderRow],
    per_unit: Mapping[str, int],
    reservations: Iterable[ReservationRow],
    usable_stock: int,
    scenario_date: date,
    until_day: int,
    tier: int = 1,
) -> TopCustomerCover:
    """D: give existing stock to the tier's orders first, oldest due date first.

    An order uses its own reservation, then free stock; an order that cannot be served in full
    gets nothing (no half shipments) and the next order is tried. Orders are counted once.
    """
    due_by = scenario_date + timedelta(days=until_day)
    picked = {
        o.order_id: o
        for o in orders
        if o.status == "open"
        and o.customer_priority_tier == tier
        and o.product_id in per_unit
        and o.due_date <= due_by
    }
    ranked = sorted(picked.values(), key=lambda o: (o.due_date, o.order_id))
    reserved: dict[str, int] = {}
    for r in reservations:
        reserved[r.customer_order_id] = reserved.get(r.customer_order_id, 0) + r.reserved_qty
    free = usable_stock
    covered: list[str] = []
    uncovered: list[str] = []
    given = needed = own_total = 0
    for o in ranked:
        need = o.qty * per_unit[o.product_id]
        own = min(reserved.get(o.order_id, 0), need)
        needed += need
        own_total += own
        if need - own <= free:
            free -= need - own
            given += need
            covered.append(o.order_id)
        else:
            given += own  # its reservation stays with it
            uncovered.append(o.order_id)
    return TopCustomerCover(
        tier=tier,
        due_by=due_by,
        order_ids=[o.order_id for o in ranked],
        units_needed=needed,
        reserved_for_them=own_total,
        usable_stock=usable_stock,
        covered_order_ids=covered,
        uncovered_order_ids=uncovered,
        units_short=needed - given,
        fully_covered=not uncovered,
    )
