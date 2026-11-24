"""The real Knowledge tools against the fakes and the golden MC-17 numbers (Owner: Knowledge).

Same numbers as tests/test_fakes.py, so fake and real are proven to give the same answers.
Needs Docker (docker compose up -d postgres neo4j): skipped with a hint otherwise.
The fixtures are typed as the Protocols, so mypy flags any change of InventoryTools/GraphTools.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator
from typing import Any

import pytest

from app.contracts import GraphTools, InventoryTools
from app.fakes import SUPPORT_DATA, FakeGraph, FakeInventory
from app.knowledge.graph_tools import Neo4jGraphTools
from app.knowledge.inventory_tools import PostgresInventoryTools


def _ids(path: str, column: str) -> list[str]:
    with (SUPPORT_DATA / path).open(newline="", encoding="utf-8") as f:
        return sorted({r[column] for r in csv.DictReader(f)})


COMPONENTS = [*_ids("structured/components.csv", "component_id"), "MC-170", ""]
SUPPLIERS = [*_ids("structured/suppliers.csv", "supplier_id"), "S999"]


@pytest.fixture(scope="module")
def inventory() -> Iterator[InventoryTools]:
    from app.config import get_pg_connection
    from scripts.load_structured import load_all

    with get_pg_connection() as conn:
        load_all(conn)
    tools: InventoryTools = PostgresInventoryTools()
    yield tools


@pytest.fixture(scope="module")
def graph() -> Iterator[GraphTools]:
    from scripts.seed import step_graph

    step_graph(False)
    tools: GraphTools = Neo4jGraphTools()
    yield tools


# --- InventoryTools (Postgres) --------------------------------------------------------------


@pytest.mark.db
def test_atlas_is_ambiguous(inventory: InventoryTools) -> None:
    assert [c.supplier_id for c in inventory.resolve_supplier("Atlas")] == ["S001", "S006"]


@pytest.mark.db
@pytest.mark.parametrize("text", ["Atlas", "atlas components", "S001", "Nobody GmbH", "", "S999"])
def test_resolve_supplier_matches_the_fake(inventory: InventoryTools, text: str) -> None:
    assert inventory.resolve_supplier(text) == FakeInventory().resolve_supplier(text)


@pytest.mark.db
def test_mc17_quarantine_and_reservations(inventory: InventoryTools) -> None:
    lots = inventory.get_quarantine_lots("MC-17")
    assert [(lot.lot_id, lot.qty) for lot in lots] == [("LOT-KAT-0932", 600)]
    reservations = inventory.get_reservations("MC-17")
    assert len(reservations) == 6
    assert sum(r.reserved_qty for r in reservations) == 1400


@pytest.mark.db
def test_quarantine_and_reservations_match_the_fake_for_every_component(
    inventory: InventoryTools,
) -> None:
    fake = FakeInventory()

    def same(real: list[Any], expected: list[Any]) -> bool:
        return sorted(r.model_dump_json() for r in real) == sorted(
            e.model_dump_json() for e in expected
        )

    for component in COMPONENTS:
        assert same(inventory.get_quarantine_lots(component), fake.get_quarantine_lots(component))
        assert same(inventory.get_reservations(component), fake.get_reservations(component))


# --- GraphTools (Neo4j) ---------------------------------------------------------------------


@pytest.mark.neo4j
def test_mc17_is_used_by_six_products(graph: GraphTools) -> None:
    assert graph.products_using("MC-17") == ["P012", "P023", "P031", "P047", "P058", "P066"]
    assert graph.products_using("MC-170") != graph.products_using("MC-17")  # exact id


@pytest.mark.neo4j
def test_mc17_bom_lines_have_qty_3_for_p058_and_p066(graph: GraphTools) -> None:
    lines = {line.product_id: line.qty_per_unit for line in graph.bom_lines("MC-17")}
    assert lines == {"P012": 1, "P023": 1, "P031": 1, "P047": 1, "P058": 3, "P066": 3}


@pytest.mark.neo4j
def test_atlas_and_delta_share_upstream_and_s006_has_none(graph: GraphTools) -> None:
    upstream = graph.upstream_of(["S001", "S005", "S006"])
    assert upstream == {"S001": "U01", "S005": "U01", "S006": None}


@pytest.mark.neo4j
def test_graph_tools_match_the_fake_for_every_id(graph: GraphTools) -> None:
    fake = FakeGraph()
    for component in COMPONENTS:
        assert graph.products_using(component) == fake.products_using(component)
        assert graph.bom_lines(component) == fake.bom_lines(component)
    assert graph.upstream_of(SUPPLIERS) == fake.upstream_of(SUPPLIERS)
