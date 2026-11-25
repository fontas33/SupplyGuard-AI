"""Fetch what the calc needs through the Protocols, then build Impact and the option inputs.

Owner: Workflow. The investigate node and the FakeBridge call the SAME function, so the card
the UI sees on the fakes has the numbers of app/domain (S1), never hand-written ones.
Every tool call uses keyword arguments (positional = a wrong value in a wrong field).

The rows that come back (customer orders carry finance-confidential penalty rates) stay in
CaseData, internal: they never go to the state, the trace or a model (RT-09). Only Impact,
the options and ids leave.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from typing import Protocol

from app.contracts import (
    CustomerOrderRow,
    GraphTools,
    Impact,
    IncidentCase,
    InventoryTools,
    ProcurementTools,
    PurchaseOrderRow,
    ReservationRow,
    RiskAlert,
    RiskFeed,
    SecurityFinding,
    TopCustomerCover,
    looks_like_injection,
    short_excerpt,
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
from app.domain.checks import EXTERNAL_INFO, ChallengeContext
from app.domain.options import OptionInputs, protect_top_customers
from app.graph.errors import RISK_FEED_ERRORS
from app.graph.policies import Policies

logger = logging.getLogger(__name__)


class UpstreamRegions(Protocol):
    """Country of each upstream manufacturer (Workflow, not a team contract: S3 choice B).

    Real: app/adapters/upstream.py (Neo4j, the Upstream nodes). Fake: app/fakes.py
    (graph/nodes_upstream.csv). Used to ask the risk feed only for the upstream's region.
    """

    def countries_of(self, upstream_ids: list[str]) -> dict[str, str | None]:
        """upstream_id -> two-letter country ('TW'), None when the graph has no country."""
        ...


def alert_findings(alerts: Sequence[RiskAlert]) -> list[SecurityFinding]:
    """Alert text is third-party DATA: one that gives orders becomes a SecurityFinding, with
    the evidence id of the alert (mcp:external-info#<region>), and is never put in a message."""
    return [
        SecurityFinding(
            source_id=f"{EXTERNAL_INFO}#{a.region}",
            kind="prompt_injection",
            excerpt=short_excerpt(a.text),
        )
        for a in alerts
        if looks_like_injection(a.text)
    ]


def read_alerts(risk: RiskFeed, region: str | None) -> tuple[tuple[RiskAlert, ...] | None, str]:
    """Alerts of the region, and one line for the trace. Feed down = (None, 'UNKNOWN ...'):
    never an empty list, which would read as 'no risk'. No region = nothing to ask."""
    if region is None:
        return (), "External risk: the delayed supplier's upstream has no known country"
    try:
        alerts = tuple(risk.alerts(region=region))
    except RISK_FEED_ERRORS as exc:  # the type only in the log: an MCP error may quote the feed
        logger.warning("risk feed unavailable for %s: %s", region, type(exc).__name__)
        return None, f"External risk for {region}: UNKNOWN (feed unavailable), not 'no risk'"
    worst = ", ".join(f"{a.severity} {a.topic}" for a in alerts) or "no alert"
    return alerts, f"External risk for {region}: {worst}"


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
    risk_note: str = ""  # one line for the trace: region and alerts, or UNKNOWN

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
    regions: UpstreamRegions,
    policies: Policies,
) -> CaseData:
    """All reads of one incident, then build_impact and the OptionInputs. No LLM.

    Delayed arrival = the PO's promised date + the stated delay (12 days: day 7 -> day 19).
    Risk alerts (S3, choice B): only those of the delayed supplier's upstream country (U01
    Veltro -> TW), the region the shared-upstream check is about. Feed down = UNKNOWN.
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
    delayed_upstream = upstream.get(case.supplier_id)
    region = (
        None
        if delayed_upstream is None
        else regions.countries_of(upstream_ids=[delayed_upstream]).get(delayed_upstream)
    )
    alerts, risk_note = read_alerts(risk, region)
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
        alerts=alerts,
        risk_region=region,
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
        risk_note=risk_note,
    )
