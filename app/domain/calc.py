"""Deterministic business calculations: impact, money, approval tiers. Owner: Workflow.

No LLM and no I/O here: every function is pure (input -> output). The data come from the
Protocols of app/contracts.py (in tests: the fakes on the real support-data CSVs); the graph
node fetches them and passes them in. Money is Decimal (Money of the contract), quantities int,
days int counted from the scenario date (day 0).

Every component filter is EXACT equality: 'MC-17' must never match 'MC-170'...'MC-179'.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal

from app.contracts import (
    CENT,
    BomLine,
    CustomerOrderRow,
    FactoryId,
    Impact,
    InventoryRow,
    LocationId,
    ProductionScheduleRow,
    Role,
)

# structured/locations.csv: the warehouse of each plant. W-HUB has no plant (transfer source).
# tests/domain/test_calc.py checks this against the CSV (guard, rule 67).
FACTORY_WAREHOUSE: Mapping[FactoryId, LocationId] = {"F1": "W-STU", "F2": "W-KAT", "F3": "W-LYO"}
HUB: LocationId = "W-HUB"

# README / eval_cases.jsonl: "at risk" = open orders due within 60 days (baseline definition).
AT_RISK_WINDOW_DAYS = 60
PENALTY_CAP_PCT = Decimal("5")  # late_penalty_pct_per_week_capped5


class CalcError(ValueError):
    """Input the calculation cannot accept. Message = what failed + value; hint = how to fix.

    Same pattern as BridgeError (warm-up ui_bridge.py): a ValueError with a hint.
    """

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message if hint is None else f"{message} Hint: {hint}")
        self.hint = hint


def row_ref(file: str, key: str) -> str:
    """The ONE way to name the CSV row behind a number (provenance): 'structured/x.csv#key'.

    Used in RecoveryOption.evidence_ids and ChallengeFinding.evidence_ids.
    """
    return f"{file}#{key}"


# ---------------------------------------------------------------------------
# Days
# ---------------------------------------------------------------------------


def day_number(day: date, scenario_date: date) -> int:
    """Days from the scenario date (day 0). 2026-10-26 -> 7, 2026-11-07 -> 19."""
    return (day - scenario_date).days


@dataclass(frozen=True)
class Arrival:
    """Units that become usable at the start of a day (internal data, not a contract)."""

    day: int
    qty: int
    source: str  # "PO-2026-9002 expedited", "S004 new order"

    def __post_init__(self) -> None:
        if self.day < 0:
            raise CalcError(f"arrival day {self.day} is before the scenario date", hint="day >= 0")
        if self.qty <= 0:
            raise CalcError(f"arrival qty {self.qty} must be > 0", hint="drop empty arrivals")


# ---------------------------------------------------------------------------
# Stock
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StockTotals:
    on_hand: int
    reserved: int
    quarantined: int
    usable: int


def _rows_of(rows: Iterable[InventoryRow], component_id: str) -> list[InventoryRow]:
    """Exact component match (MC-17 is not MC-170). Inconsistent rows fail loudly."""
    picked = [r for r in rows if r.component_id == component_id]
    for r in picked:
        if r.usable != r.on_hand - r.reserved - r.quarantined:
            raise CalcError(
                f"{r.component_id} at {r.location_id}: usable {r.usable} != on_hand {r.on_hand}"
                f" - reserved {r.reserved} - quarantined {r.quarantined}",
                hint="the inventory row is inconsistent: fix the data, never trust one column",
            )
    return picked


def stock_totals(rows: Iterable[InventoryRow], component_id: str) -> StockTotals:
    """Sums over every location. usable = on_hand - reserved - quarantined (5,200/1,400/600)."""
    picked = _rows_of(rows, component_id)
    return StockTotals(
        on_hand=sum(r.on_hand for r in picked),
        reserved=sum(r.reserved for r in picked),
        quarantined=sum(r.quarantined for r in picked),
        usable=sum(r.usable for r in picked),
    )


def usable_by_location(rows: Iterable[InventoryRow], component_id: str) -> dict[LocationId, int]:
    """Usable units per location: STU 1,300, KAT 600, LYO 500, HUB 800 for MC-17."""
    usable: dict[LocationId, int] = {}
    for r in _rows_of(rows, component_id):
        usable[r.location_id] = usable.get(r.location_id, 0) + r.usable
    return usable


# ---------------------------------------------------------------------------
# Demand
# ---------------------------------------------------------------------------


def affected_products(bom: Iterable[BomLine], component_id: str) -> list[str]:
    """Products whose BOM contains the component, exact id, sorted (6 products for MC-17).

    bom = GraphTools.bom_lines(component_id) (the contract's BomLine); filtered again here, so a
    wider list (several components) gives the same answer."""
    return sorted({line.product_id for line in bom if line.component_id == component_id})


def qty_per_unit(bom: Iterable[BomLine], component_id: str) -> dict[str, int]:
    """product_id -> units of the component per product unit (P058, P066 use 3 x MC-17)."""
    return {line.product_id: line.qty_per_unit for line in bom if line.component_id == component_id}


def daily_demand_by_factory(
    schedule: Iterable[ProductionScheduleRow],
    per_unit: Mapping[str, int],
    on: date,
) -> dict[FactoryId, int]:
    """Component units per day per plant, from the production week that contains `on`.

    weekly planned_units x qty_per_unit / 7, rounded UP (never understate demand).
    MC-17: F1 (525 + 525) / 7 = 150, F2 and F3 (525 + 175 x 3) / 7 = 150.
    """
    weekly: dict[FactoryId, int] = {}
    for row in schedule:
        if row.product_id not in per_unit:
            continue
        if not row.week_start <= on < row.week_start + timedelta(days=7):
            continue
        weekly[row.factory_id] = (
            weekly.get(row.factory_id, 0) + row.planned_units * per_unit[row.product_id]
        )
    return {factory: math.ceil(units / 7) for factory, units in sorted(weekly.items())}


def days_of_cover(
    usable: Mapping[LocationId, int], demand_by_factory: Mapping[FactoryId, int]
) -> dict[str, float]:
    """Days each plant runs on its OWN warehouse (hub excluded): STU 8.7, KAT 4.0, LYO 3.3.

    One decimal, half-up (8.666 -> 8.7). A plant with no demand is left out (no stockout).
    """
    cover: dict[str, float] = {}
    for factory, location in FACTORY_WAREHOUSE.items():
        demand = demand_by_factory.get(factory, 0)
        if demand <= 0:
            continue
        days = (Decimal(usable.get(location, 0)) / Decimal(demand)).quantize(
            Decimal("0.1"), rounding=ROUND_HALF_UP
        )
        cover[location] = float(days)
    return cover


def _check_demand(daily_demand: int) -> None:
    if isinstance(daily_demand, bool) or daily_demand <= 0:
        raise CalcError(
            f"daily_demand must be a positive int, got {daily_demand!r}",
            hint="sum daily_demand_by_factory(...) for the component",
        )


def first_stockout_day(usable: int, daily_demand: int) -> int:
    """First day the pooled stock cannot cover the day's demand: 3,200 // 450 = day 7.

    Assumes free pooling (every unit can reach any plant: hub transfers, golden definition).
    """
    _check_demand(daily_demand)
    if usable < 0:
        raise CalcError(f"usable stock {usable} < 0", hint="usable = on_hand - reserved - quar.")
    return usable // daily_demand


def uncovered_units(
    usable: int,
    daily_demand: int,
    delayed_arrival_day: int,
    arrivals: Sequence[Arrival] = (),
) -> int:
    """Demand not covered from day 0 until the delayed supplier arrives (days 0..arrival-1).

    golden_scenario.json shortfall_definition: all usable stock, free pooling, no other
    action. Baseline (no arrivals): 450 x 19 - 3,200 = 5,350. Planned arrivals are counted
    day by day (units arrive at the start of their day), so timing matters: an arrival on or
    after the delayed arrival day covers nothing (Helios, day 21).
    """
    _check_demand(daily_demand)
    if delayed_arrival_day < 0:
        raise CalcError(f"delayed_arrival_day {delayed_arrival_day} < 0", hint="day >= 0")
    incoming: dict[int, int] = {}
    for a in arrivals:
        incoming[a.day] = incoming.get(a.day, 0) + a.qty
    stock = usable
    missing = 0
    for day in range(delayed_arrival_day):
        stock += incoming.get(day, 0)
        used = min(stock, daily_demand)
        stock -= used
        missing += daily_demand - used
    return missing


# ---------------------------------------------------------------------------
# Orders
# ---------------------------------------------------------------------------


def _unique(orders: Iterable[CustomerOrderRow]) -> list[CustomerOrderRow]:
    """Each order once (penalties must not be counted twice). Same id, other data = error."""
    seen: dict[str, CustomerOrderRow] = {}
    for order in orders:
        first = seen.get(order.order_id)
        if first is None:
            seen[order.order_id] = order
        elif first != order:
            raise CalcError(
                f"order {order.order_id} appears twice with different data",
                hint="fetch each order once; the source has a duplicate",
            )
    return sorted(seen.values(), key=lambda o: o.order_id)


def at_risk_orders(
    orders: Iterable[CustomerOrderRow],
    products: Iterable[str],
    scenario_date: date,
    window_days: int = AT_RISK_WINDOW_DAYS,
) -> list[CustomerOrderRow]:
    """Open orders of the affected products due <= scenario + window (INCLUSIVE): 77 for MC-17.

    Baseline of the README / eval_cases.jsonl (decision S1, choice A). Each order once.
    """
    wanted = set(products)
    last_day = scenario_date + timedelta(days=window_days)
    return _unique(
        o
        for o in orders
        if o.status == "open" and o.product_id in wanted and o.due_date <= last_day
    )


def orders_in_shortage_window(
    orders: Iterable[CustomerOrderRow],
    scenario_date: date,
    first_stockout: int,
    delayed_arrival_day: int,
) -> list[CustomerOrderRow]:
    """Refinement of the baseline: orders due between the first stockout (day 7) and the
    delayed arrival (day 19), inclusive. Not in Impact (no field yet: open contract topic)."""
    start = scenario_date + timedelta(days=first_stockout)
    end = scenario_date + timedelta(days=delayed_arrival_day)
    return [o for o in _unique(orders) if start <= o.due_date <= end]


# ---------------------------------------------------------------------------
# Money: three separate numbers (revenue at risk, penalty exposure, recovery cost)
# ---------------------------------------------------------------------------


def _cents(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def revenue_at_risk(orders: Iterable[CustomerOrderRow]) -> Decimal:
    """Sum of revenue_eur of the at-risk orders. EXPOSURE, not expected loss; no penalty in it."""
    return _cents(sum((o.revenue_eur for o in _unique(orders)), Decimal("0")))


def weeks_late(delay_days: int) -> int:
    """Started weeks of delay: 12 days -> 2 weeks (a penalty week counts once it starts)."""
    if delay_days < 0:
        raise CalcError(f"delay_days {delay_days} < 0", hint="pass the delay in days, >= 0")
    return math.ceil(delay_days / 7)


def order_penalty(order: CustomerOrderRow, weeks: int) -> Decimal:
    """revenue x min(pct_per_week x weeks, 5%) for ONE order, in cents."""
    pct = min(order.late_penalty_pct_per_week_capped5 * weeks, PENALTY_CAP_PCT)
    return _cents(order.revenue_eur * pct / 100)


def penalty_exposure(orders: Iterable[CustomerOrderRow], weeks: int) -> Decimal:
    """Late penalties of the given orders if each slips `weeks` weeks: once per order, cap 5%,
    kept apart from revenue_at_risk and from the recovery cost (brief, DOC-PRO-12-v1).
    Pass only the orders that actually miss their date (orders_in_shortage_window)."""
    return _cents(sum((order_penalty(o, weeks) for o in _unique(orders)), Decimal("0")))


def recovery_cost(breakdown: Mapping[str, Decimal]) -> Decimal:
    """Total of a cost breakdown (transfers + expedite fee + purchases)."""
    return _cents(sum(breakdown.values(), Decimal("0")))


# ---------------------------------------------------------------------------
# Approval tiers (config/policies.json approval_tiers_eur)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ApprovalTier:
    up_to_eur: Decimal
    roles: tuple[Role, ...]  # in approval order


def parse_approval_tiers(policies: Mapping[str, object]) -> list[ApprovalTier]:
    """policies.json -> tiers, ascending. 'procurement_manager + finance_controller' = 2 roles."""
    raw = policies.get("approval_tiers_eur")
    if not isinstance(raw, list) or not raw:
        raise CalcError("policies.json has no approval_tiers_eur list", hint="check the config")
    tiers: list[ApprovalTier] = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise CalcError(f"approval tier {item!r} is not an object", hint="check the config")
        try:
            roles = tuple(Role(part.strip()) for part in str(item["approver"]).split("+"))
            tiers.append(ApprovalTier(up_to_eur=Decimal(str(item["up_to"])), roles=roles))
        except (KeyError, ValueError) as exc:
            raise CalcError(
                f"approval tier {item!r} is not valid: {exc}",
                hint="each tier needs up_to (number) and approver (role names joined by '+')",
            ) from exc
    tiers.sort(key=lambda t: t.up_to_eur)
    return tiers


def approval_tier(total_eur: Decimal, tiers: Sequence[ApprovalTier]) -> list[Role]:
    """Roles that must approve a total, in order. The FIRST tier with total <= up_to wins.

    <= 25,000 PM; <= 75,000 PM + FC; <= 90,000 finance director. Above the last tier: error,
    never a silent 'highest tier'.
    """
    if total_eur < 0:
        raise CalcError(f"total {total_eur} EUR < 0", hint="a plan cost is never negative")
    for tier in sorted(tiers, key=lambda t: t.up_to_eur):
        if total_eur <= tier.up_to_eur:
            return list(tier.roles)
    top = max((t.up_to_eur for t in tiers), default=Decimal("0"))
    raise CalcError(
        f"total {total_eur} EUR is above every approval tier (max {top} EUR)",
        hint="reduce the plan; nobody may approve it under policies.json",
    )


# ---------------------------------------------------------------------------
# Impact (the contract type)
# ---------------------------------------------------------------------------


def build_impact(
    *,
    component_id: str,
    inventory: Iterable[InventoryRow],
    demand_by_factory: Mapping[FactoryId, int],
    products: Sequence[str],
    orders: Iterable[CustomerOrderRow],
    scenario_date: date,
    original_arrival: date,
    delayed_arrival: date,
    window_days: int = AT_RISK_WINDOW_DAYS,
) -> Impact:
    """All impact numbers in one Impact. MC-17: usable 3,200, demand 450/day, first stockout
    day 7, uncovered 5,350, 6 products, 77 orders.

    Revenue at risk: all 77 at-risk orders (exposure). Penalty exposure: ONLY the orders that
    actually miss their date, i.e. due inside the shortage window (36 for MC-17), once per
    order, capped at 5% (DOC-PRO-12-v1). Weeks late = started weeks of the whole delay
    (original -> delayed arrival, 12 days = 2 weeks).
    """
    rows = list(inventory)
    totals = stock_totals(rows, component_id)
    per_location = usable_by_location(rows, component_id)
    daily = sum(demand_by_factory.values())
    delayed_day = day_number(delayed_arrival, scenario_date)
    risky = at_risk_orders(orders, products, scenario_date, window_days)
    stockout = first_stockout_day(totals.usable, daily)
    missing_date = orders_in_shortage_window(risky, scenario_date, stockout, delayed_day)
    weeks = weeks_late((delayed_arrival - original_arrival).days)
    return Impact(
        on_hand=totals.on_hand,
        reserved=totals.reserved,
        quarantined=totals.quarantined,
        usable=totals.usable,
        daily_demand=daily,
        days_of_cover=days_of_cover(per_location, demand_by_factory),
        first_stockout_day=stockout,
        uncovered_units=uncovered_units(totals.usable, daily, delayed_day),
        affected_products=sorted(products),
        at_risk_order_ids=[o.order_id for o in risky],
        shortage_window_order_ids=[o.order_id for o in missing_date],
        revenue_at_risk_eur=revenue_at_risk(risky),
        penalty_exposure_eur=penalty_exposure(missing_date, weeks),
    )
