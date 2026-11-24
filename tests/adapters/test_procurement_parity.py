"""PostgresProcurementTools against FakeProcurement and the golden MC-17 numbers.

Same idea as tests/test_knowledge_tools.py: every read gives the same rows as the fake, for
every id in support-data, and the whole MC-17 case (collect_case_data + build_options) gives
the same Impact and options with the real tools as with the fakes. Needs Docker
(docker compose up -d postgres neo4j): skipped with a hint otherwise.
The fixtures are typed as the Protocols, so mypy flags any change of ProcurementTools.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator
from datetime import date
from decimal import Decimal

import pytest

from app.adapters.procurement import PostgresProcurementTools
from app.contracts import GraphTools, InventoryTools, ProcurementTools
from app.domain.options import build_options
from app.fakes import (
    SUPPORT_DATA,
    FakeGraph,
    FakeInventory,
    FakeProcurement,
    FakeRiskFeed,
    FakeUpstreamRegions,
    mc17_case,
)
from app.graph.case_data import CaseData, collect_case_data
from app.graph.policies import load_policies


def _ids(path: str, column: str) -> list[str]:
    with (SUPPORT_DATA / path).open(newline="", encoding="utf-8") as f:
        return sorted({r[column] for r in csv.DictReader(f)})


COMPONENTS = [*_ids("structured/components.csv", "component_id"), "MC-170", ""]
SUPPLIERS = [*_ids("structured/suppliers.csv", "supplier_id"), "S999"]
PRODUCTS = [*_ids("structured/products.csv", "product_id"), "P999"]
POS = [*_ids("structured/purchase_orders.csv", "po_id"), "PO-NONE"]


@pytest.fixture(scope="module")
def fake() -> FakeProcurement:
    return FakeProcurement()


@pytest.fixture(scope="module")
def real() -> Iterator[ProcurementTools]:
    from app.config import get_pg_connection
    from scripts.load_structured import load_all

    with get_pg_connection() as conn:
        load_all(conn)
    tools: ProcurementTools = PostgresProcurementTools(writer=FakeProcurement())
    yield tools


@pytest.mark.db
def test_inventory_matches_the_fake(real: ProcurementTools, fake: FakeProcurement) -> None:
    for component in COMPONENTS:
        expected = sorted(fake.get_inventory(component), key=lambda r: r.location_id)
        assert real.get_inventory(component) == expected, component


@pytest.mark.db
def test_open_pos_match_the_fake(real: ProcurementTools, fake: FakeProcurement) -> None:
    for component in COMPONENTS:
        expected = sorted(fake.get_open_purchase_orders(component_id=component), key=_po)
        assert real.get_open_purchase_orders(component_id=component) == expected, component
    for supplier in SUPPLIERS:
        expected = sorted(fake.get_open_purchase_orders(supplier_id=supplier), key=_po)
        assert real.get_open_purchase_orders(supplier_id=supplier) == expected, supplier
    both = real.get_open_purchase_orders(component_id="MC-17", supplier_id="S001")
    assert both == sorted(
        fake.get_open_purchase_orders(component_id="MC-17", supplier_id="S001"), key=_po
    )


def _po(row: object) -> str:
    return str(getattr(row, "po_id"))  # noqa: B009 (one key function for every row type)


@pytest.mark.db
def test_suppliers_and_catalog_match_the_fake(
    real: ProcurementTools, fake: FakeProcurement
) -> None:
    for supplier in SUPPLIERS:
        assert real.get_supplier(supplier) == fake.get_supplier(supplier), supplier
    for component in COMPONENTS:
        expected = sorted(fake.get_supplier_catalog(component), key=lambda o: o.supplier_id)
        assert real.get_supplier_catalog(component) == expected, component


@pytest.mark.db
@pytest.mark.parametrize("due_before", [date(2026, 3, 1), date(2026, 12, 31)])
def test_customer_orders_and_schedule_match_the_fake(
    real: ProcurementTools, fake: FakeProcurement, due_before: date
) -> None:
    for product in PRODUCTS:
        orders = sorted(fake.get_customer_orders(product, due_before), key=lambda o: o.order_id)
        assert real.get_customer_orders(product, due_before) == orders, product
        schedule = sorted(
            fake.get_production_schedule(product), key=lambda r: (r.week_start, r.factory_id)
        )
        assert real.get_production_schedule(product) == schedule, product


@pytest.mark.db
def test_shipment_updates_match_the_fake(real: ProcurementTools, fake: FakeProcurement) -> None:
    for po in POS:
        expected = sorted(
            fake.get_shipment_updates(po), key=lambda s: (s.event_date, s.shipment_event_id)
        )
        assert real.get_shipment_updates(po) == expected, po


# --- the golden MC-17 case end to end ------------------------------------------------------


def _mc17(procurement: ProcurementTools, inventory: InventoryTools, graph: GraphTools) -> CaseData:
    return collect_case_data(
        case=mc17_case("PARITY", "parity"),
        procurement=procurement,
        inventory=inventory,
        graph=graph,
        risk=FakeRiskFeed(),
        regions=FakeUpstreamRegions(),
        policies=load_policies(SUPPORT_DATA / "config" / "policies.json"),
    )


@pytest.mark.db
@pytest.mark.neo4j
def test_mc17_case_is_the_same_on_real_tools(real: ProcurementTools) -> None:
    from app.knowledge.graph_tools import Neo4jGraphTools
    from app.knowledge.inventory_tools import PostgresInventoryTools
    from scripts.seed import step_graph

    step_graph(False)
    on_real = _mc17(real, PostgresInventoryTools(), Neo4jGraphTools())
    on_fakes = _mc17(FakeProcurement(), FakeInventory(), FakeGraph())

    assert on_real.impact == on_fakes.impact
    assert build_options(on_real.inputs) == build_options(on_fakes.inputs)
    # the golden numbers themselves (S1): plan 1 = EUR 30,378.00 and 850 uncovered units
    plan_1 = next(o for o in build_options(on_real.inputs) if o.option_id == "plan_1")
    assert plan_1.recovery_cost_eur == Decimal("30378.00")
    assert plan_1.uncovered_units == 850
