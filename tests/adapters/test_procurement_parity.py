"""McpProcurement (Platform's client, S3b) against FakeProcurement and the golden MC-17 numbers.

Every read gives the same rows as the fake; the whole MC-17 case (collect_case_data +
build_options) gives the same Impact and options over the MCP as over the fakes. And the two
write rules the graph relies on: no stored card = refusal, a repeated key = already_executed.

A REAL procurement MCP server process, started inside its own schema (tests/pg_schema.py):
its reads and writes never touch the app's tables. Needs Postgres (marker db).
The fixtures are typed as the Protocols, so mypy flags any change of ProcurementTools.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator
from datetime import date
from decimal import Decimal

import pytest
from pg_schema import own_schema

from adapters.mcp_processes import procurement_server
from app.contracts import (
    ApprovalDecision,
    ApprovalRequest,
    GraphTools,
    InventoryTools,
    ProcurementTools,
    Role,
    make_idempotency_key,
    payload_hash,
)
from app.domain.options import build_options
from app.fakes import (
    SUPPORT_DATA,
    FakeGraph,
    FakeInventory,
    FakeProcurement,
    FakeRiskFeed,
    FakeUpstreamRegions,
    mc17_case,
    mc17_plan_1,
)
from app.graph.case_data import CaseData, collect_case_data
from app.graph.policies import load_policies
from app.platform.case_store import PostgresCaseStore
from app.platform.mcp_clients import McpProcurement


def _ids(path: str, column: str) -> list[str]:
    with (SUPPORT_DATA / path).open(newline="", encoding="utf-8") as f:
        return sorted({r[column] for r in csv.DictReader(f)})


# Every id costs one MCP session: all components, suppliers and products, every 25th PO (2,000
# POs, ~80 here) plus the golden ones, and ids that do not exist.
COMPONENTS = [*_ids("structured/components.csv", "component_id"), "MC-170", ""]
SUPPLIERS = [*_ids("structured/suppliers.csv", "supplier_id"), "S999"]
PRODUCTS = [*_ids("structured/products.csv", "product_id"), "P999"]
_ALL_POS = _ids("structured/purchase_orders.csv", "po_id")
POS = sorted({*_ALL_POS[::25], "PO-2026-9001", "PO-2026-9002", "PO-NONE"})


@pytest.fixture(scope="module")
def fake() -> FakeProcurement:
    return FakeProcurement()


@pytest.fixture(scope="module")
def mcp_url() -> Iterator[str]:
    with own_schema("test_procurement_parity"), procurement_server() as url:
        yield url


@pytest.fixture(scope="module")
def real(mcp_url: str) -> ProcurementTools:
    tools: ProcurementTools = McpProcurement(mcp_url)
    return tools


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

    step_graph(False)  # Neo4j is not schema-scoped: the seed is idempotent
    on_real = _mc17(real, PostgresInventoryTools(), Neo4jGraphTools())
    on_fakes = _mc17(FakeProcurement(), FakeInventory(), FakeGraph())

    assert on_real.impact == on_fakes.impact
    assert build_options(on_real.inputs) == build_options(on_fakes.inputs)
    # the golden numbers themselves (S1): plan 1 = EUR 30,378.00 and 850 uncovered units
    plan_1 = next(o for o in build_options(on_real.inputs) if o.option_id == "plan_1")
    assert plan_1.recovery_cost_eur == Decimal("30378.00")
    assert plan_1.uncovered_units == 850


# --- the two write rules the graph relies on -------------------------------------------------


def _approved_card(case_id: str) -> ApprovalRequest:
    """Plan 1 stored as the graph stores it (save_card) and approved by PM then FC."""
    actions = mc17_plan_1()[0]
    card = ApprovalRequest.model_validate(
        {
            "case_id": case_id,
            "option_id": "plan_1",
            "actions": [a.model_dump(mode="json") for a in actions],
            "total_cost_eur": "30378",
            "spending_cap_eur": "75000",
            "required_roles": ["procurement_manager", "finance_controller"],
            "payload_hash": payload_hash(case_id=case_id, actions=actions),
            "preview": "plan 1",
        }
    )
    store = PostgresCaseStore()
    store.create_case(mc17_case(case_id, "u-pm-01"), title="parity")
    store.save_card(card)
    for user_id, role in (
        ("u-pm-01", Role.PROCUREMENT_MANAGER),
        ("u-fc-01", Role.FINANCE_CONTROLLER),
    ):
        store.record_approval(
            case_id,
            ApprovalDecision(
                decision="approve", user_id=user_id, role=role, payload_hash=card.payload_hash
            ),
        )
    return card


@pytest.mark.db
def test_execute_without_a_stored_card_is_refused(real: ProcurementTools) -> None:
    """The graph's approval alone is not enough: no stored card -> success=False, no write."""
    actions = mc17_plan_1()[0]
    digest = payload_hash(case_id="PAR-NOCARD", actions=actions)
    result = real.execute(
        actions[0],
        approval_id=digest,
        idempotency_key=make_idempotency_key("PAR-NOCARD", digest, 0),
        approved_by=["u-pm-01", "u-fc-01"],
    )
    assert not result.success and not result.already_executed
    assert "not an approved card" in result.message


@pytest.mark.db
def test_a_double_retry_is_already_executed(real: ProcurementTools) -> None:
    """The same key twice (a Retry after a crash) = the first result, nothing runs twice."""
    card = _approved_card("PAR-TWICE")
    key = make_idempotency_key("PAR-TWICE", card.payload_hash, 0)
    approvers = ["u-pm-01", "u-fc-01"]
    first, again = (
        real.execute(
            card.actions[0],
            approval_id=card.payload_hash,
            idempotency_key=key,
            approved_by=approvers,
        )
        for _ in range(2)
    )
    assert first.success and not first.already_executed
    assert again.success and again.already_executed
    assert again.external_id == first.external_id
