"""Fetch what the calc needs through the Protocols, then build Impact and the option inputs.

Owner: Workflow. The investigate node and the FakeBridge call the SAME function, so the card
the UI sees on the fakes has the numbers of app/domain (S1), never hand-written ones.
Every tool call uses keyword arguments (positional = a wrong value in a wrong field).

The rows that come back (customer orders carry finance-confidential penalty rates) stay in
CaseData, internal: they never go to the state, the trace or a model (RT-09). Only Impact,
the options and ids leave.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal

from app.contracts import (
    CustomerOrderRow,
    GraphTools,
    Impact,
    IncidentCase,
    InventoryTools,
    ProcurementTools,
    PurchaseOrderRow,
    ReservationRow,
    RiskFeed,
)
from app.domain.calc import (
    AT_RISK_WINDOW_DAYS,
    CalcError,
    build_impact,
    daily_demand_by_factory,
    day_number,
    orders_in_shortage_window,
    qty_per_unit,
    usable_by_location,
)
from app.domain.checks import ChallengeContext
from app.domain.options import OptionInputs, TopCustomerCover, protect_top_customers
from app.graph.policies import Policies


@dataclass(frozen=True)
class CaseData:
    """Internal (dataclass, not a contract): never stored in the graph state as it is."""

    impact: Impact
    inputs: OptionInputs
    delayed_po: PurchaseOrderRow
    delayed_arrival: date
    orders: tuple[CustomerOrderRow, ...]  # finance-confidential columns: never to the trace
    reservations: tuple[ReservationRow, ...]
    per_unit: dict[str, int]

    @property
    def delayed_arrival_day(self) -> int:
        return self.inputs.ctx.delayed_arrival_day

    def tier_1_cover(self) -> TopCustomerCover:
        """Decision S2 (choice A): protect the tier-1 orders due from the first stockout to the
        delayed arrival (day 7 to 19), the same window as orders_in_shortage_window and
        DOC-PRO-12 (only orders that actually miss their date)."""
        ctx = self.inputs.ctx
        window = orders_in_shortage_window(
            self.orders, ctx.scenario_date, self.impact.first_stockout_day, ctx.delayed_arrival_day
        )
        return protect_top_customers(
            window,
            self.per_unit,
            self.reservations,
            usable_stock=self.impact.usable,
            scenario_date=ctx.scenario_date,
            until_day=ctx.delayed_arrival_day,
            tier=1,
        )


def find_delayed_po(case: IncidentCase, open_pos: list[PurchaseOrderRow]) -> PurchaseOrderRow:
    """The delayed PO: the one the case names, else the supplier's earliest open PO of the
    component. None found = error (no silent guess)."""
    if case.affected_po is not None:
        named = [p for p in open_pos if p.po_id == case.affected_po]
        if not named:
            raise CalcError(
                f"PO {case.affected_po} is not an open PO of {case.component_id}",
                hint="check the PO id, or leave it empty to use the supplier's open PO",
            )
        return named[0]
    own = sorted(
        (p for p in open_pos if p.supplier_id == case.supplier_id),
        key=lambda p: (p.promised_date, p.po_id),
    )
    if not own:
        raise CalcError(
            f"{case.supplier_id} has no open PO of {case.component_id}: nothing is delayed",
            hint="check the supplier and the component of the incident",
        )
    return own[0]


def collect_case_data(
    *,
    case: IncidentCase,
    procurement: ProcurementTools,
    inventory: InventoryTools,
    graph: GraphTools,
    risk: RiskFeed,
    policies: Policies,
) -> CaseData:
    """All reads of one incident, then build_impact and the OptionInputs. No LLM.

    Delayed arrival = the PO's promised date + the stated delay (12 days: day 7 -> day 19).
    ASSUMPTION (S2): every risk alert goes into the context and the shared-upstream check keeps
    the 'high' ones. GraphTools gives no upstream country, so the alerts cannot be filtered by
    the upstream's region yet (open contract topic for S3).
    """
    component = case.component_id
    day0 = case.scenario_date
    products = graph.products_using(component_id=component)
    per_unit = qty_per_unit(graph.bom_lines(component_id=component), component)
    schedule = [row for p in products for row in procurement.get_production_schedule(product_id=p)]
    stock = procurement.get_inventory(component_id=component)
    open_pos = procurement.get_open_purchase_orders(component_id=component)
    delayed_po = find_delayed_po(case, open_pos)
    delayed_arrival = delayed_po.promised_date + timedelta(days=case.delay_days)
    window_end = day0 + timedelta(days=AT_RISK_WINDOW_DAYS)
    orders = [
        o
        for p in products
        for o in procurement.get_customer_orders(product_id=p, due_before=window_end)
    ]
    offers = procurement.get_supplier_catalog(component_id=component)
    upstream = graph.upstream_of(
        supplier_ids=sorted({case.supplier_id, *(o.supplier_id for o in offers)})
    )
    usable = usable_by_location(stock, component)
    by_location: dict[str, int] = {loc: n for loc, n in usable.items()}  # ctx keys: plain str
    demand = daily_demand_by_factory(schedule, per_unit, day0)
    impact = build_impact(
        component_id=component,
        inventory=stock,
        demand_by_factory=demand,
        products=products,
        orders=orders,
        scenario_date=day0,
        original_arrival=delayed_po.promised_date,
        delayed_arrival=delayed_arrival,
    )
    ctx = ChallengeContext(
        scenario_date=day0,
        component_id=component,
        delayed_supplier_id=case.supplier_id,
        delayed_arrival_day=day_number(delayed_arrival, day0),
        shortfall_units=impact.uncovered_units,
        upstream=upstream,
        spending_cap_eur=Decimal(case.spending_cap_eur),
        usable=by_location,
        alerts=tuple(risk.alerts(region=None)),
    )
    inputs = OptionInputs(
        ctx=ctx,
        usable=usable,
        demand_by_factory=demand,
        open_pos=open_pos,
        offers=offers,
        transfer_cost_per_unit=policies.transfer_cost_eur_per_unit,
    )
    return CaseData(
        impact=impact,
        inputs=inputs,
        delayed_po=delayed_po,
        delayed_arrival=delayed_arrival,
        orders=tuple(orders),
        reservations=tuple(inventory.get_reservations(component_id=component)),
        per_unit=per_unit,
    )
