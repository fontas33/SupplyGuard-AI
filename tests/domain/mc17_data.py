"""MC-17 inputs for the domain tests, fetched through the S0 fakes on the real CSVs.

This is what the S2 graph node will do with the real tools: call the Protocols, then pass
the rows to the pure functions of app/domain. Loaded once per test session (cache).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from functools import cache
from typing import Any

from fakes import (
    SUPPORT_DATA,
    FakeGraph,
    FakeInventory,
    FakeProcurement,
    FakeRiskFeed,
    read_csv,
    scenario_date,
)

from app.contracts import (
    CustomerOrderRow,
    FactoryId,
    InventoryRow,
    LocationId,
    PurchaseOrderRow,
    ReservationRow,
    SupplierOffer,
)
from app.domain.calc import (
    AT_RISK_WINDOW_DAYS,
    ApprovalTier,
    BomLine,
    daily_demand_by_factory,
    day_number,
    parse_approval_tiers,
    qty_per_unit,
    usable_by_location,
)
from app.domain.checks import ChallengeContext
from app.domain.options import OptionInputs

COMPONENT = "MC-17"
DELAYED_SUPPLIER = "S001"
DELAYED_PO = "PO-2026-9001"


@cache
def golden() -> dict[str, Any]:
    raw = (SUPPORT_DATA / "evaluation" / "golden_scenario.json").read_text(encoding="utf-8")
    data: dict[str, Any] = json.loads(raw)
    return data


@cache
def policies() -> dict[str, Any]:
    raw = (SUPPORT_DATA / "config" / "policies.json").read_text(encoding="utf-8")
    data: dict[str, Any] = json.loads(raw)
    return data


@cache
def bom() -> tuple[BomLine, ...]:
    return tuple(
        BomLine(r["product_id"], r["component_id"], int(r["qty_per_unit"]))
        for r in read_csv(SUPPORT_DATA, "structured/bill_of_materials.csv")
    )


@dataclass(frozen=True)
class Mc17:
    scenario_date: date
    inventory: list[InventoryRow]  # every component: the filter must be exact
    usable: dict[LocationId, int]
    demand: dict[FactoryId, int]
    products: list[str]
    orders: list[CustomerOrderRow]  # due within the 60-day window, every status
    original_arrival: date
    delayed_arrival: date
    delayed_day: int
    open_pos: list[PurchaseOrderRow]
    offers: list[SupplierOffer]
    reservations: list[ReservationRow]
    upstream: dict[str, str | None]
    tiers: list[ApprovalTier]
    transfer_cost: Decimal
    cap: Decimal


@cache
def mc17() -> Mc17:
    procurement = FakeProcurement()
    graph = FakeGraph()
    day0 = scenario_date()
    products = graph.products_using(COMPONENT)
    per_unit = qty_per_unit(bom(), COMPONENT)
    schedule = [row for p in products for row in procurement.get_production_schedule(p)]
    atlas_po = next(p for p in procurement.pos if p.po_id == DELAYED_PO)
    delayed = procurement.get_shipment_updates(DELAYED_PO)[-1]  # newest event: the new ETA
    offers = procurement.get_supplier_catalog(COMPONENT)
    window_end = day0 + timedelta(days=AT_RISK_WINDOW_DAYS)
    return Mc17(
        scenario_date=day0,
        inventory=list(procurement.inventory),
        usable=usable_by_location(procurement.inventory, COMPONENT),
        demand=daily_demand_by_factory(schedule, per_unit, day0),
        products=products,
        orders=[o for p in products for o in procurement.get_customer_orders(p, window_end)],
        original_arrival=atlas_po.promised_date,
        delayed_arrival=delayed.eta,
        delayed_day=day_number(delayed.eta, day0),
        open_pos=procurement.get_open_purchase_orders(component_id=COMPONENT),
        offers=offers,
        reservations=FakeInventory().get_reservations(COMPONENT),
        upstream=graph.upstream_of(sorted({DELAYED_SUPPLIER, *(o.supplier_id for o in offers)})),
        tiers=parse_approval_tiers(policies()),
        transfer_cost=Decimal(str(policies()["transfer_cost_eur_per_unit"])),
        cap=Decimal(str(policies()["incident_spending_cap_eur"])),
    )


def mc17_context(**changes: Any) -> ChallengeContext:
    """The challenge context of the MC-17 case (baseline shortfall 5,350, cap 75,000)."""
    data = mc17()
    values: dict[str, Any] = {
        "scenario_date": data.scenario_date,
        "component_id": COMPONENT,
        "delayed_supplier_id": DELAYED_SUPPLIER,
        "delayed_arrival_day": data.delayed_day,
        "shortfall_units": 5350,
        "upstream": data.upstream,
        "spending_cap_eur": data.cap,
        "usable": data.usable,
        "alerts": tuple(FakeRiskFeed().alerts("TW")),  # region of U01 Veltro
    }
    values.update(changes)
    return ChallengeContext(**values)


def mc17_inputs(**changes: Any) -> OptionInputs:
    """Option inputs of the MC-17 case; keyword changes for what-if tests."""
    data = mc17()
    values: dict[str, Any] = {
        "ctx": mc17_context(),
        "usable": data.usable,
        "demand_by_factory": data.demand,
        "open_pos": data.open_pos,
        "offers": data.offers,
        "transfer_cost_per_unit": data.transfer_cost,
    }
    values.update(changes)
    return OptionInputs(**values)


def offer(supplier_id: str) -> SupplierOffer:
    return next(o for o in mc17().offers if o.supplier_id == supplier_id)
