"""
GraphTools on Neo4j (read-only). Owner: Knowledge.

Reads the graph that scripts/seed.py loads with support-data/graph/load.cypher:
(Supplier)-[:SOURCES_FROM]->(Upstream), (Component)-[:USED_IN]->(Product), ...

    from app.knowledge.graph_tools import Neo4jGraphTools
    graph = Neo4jGraphTools()
    graph.products_using("MC-17")              # ['P012', 'P023', 'P031', 'P047', 'P058', 'P066']
    graph.bom_lines("MC-17")                   # 6 lines, qty_per_unit 3 for P058 and P066
    graph.upstream_of(["S001", "S005"])        # {'S001': 'U01', 'S005': 'U01'}: shared upstream
"""

from __future__ import annotations

from typing import Any

from app.config import get_neo4j_driver
from app.contracts import BomLine


class Neo4jGraphTools:
    """GraphTools (app/contracts.py). Ids are matched exactly: MC-17 is not MC-170."""

    def __init__(self, driver: Any = None) -> None:
        self._driver = driver or get_neo4j_driver()

    def _records(self, cypher: str, **params: Any) -> list[Any]:
        return list(self._driver.execute_query(cypher, params, routing_="r").records)

    def products_using(self, component_id: str) -> list[str]:
        """Product ids whose BOM contains the component, sorted. [] for an unknown component."""
        records = self._records(
            "MATCH (:Component {componentId: $component_id})-[:USED_IN]->(p:Product) "
            "RETURN DISTINCT p.productId AS product_id ORDER BY product_id",
            component_id=component_id,
        )
        return [r["product_id"] for r in records]

    def bom_lines(self, component_id: str) -> list[BomLine]:
        """BOM lines that use the component, sorted by product_id. qty_per_unit comes from
        USED_IN.qtyPerUnit: P058 and P066 use 3 x MC-17, the other four products 1."""
        records = self._records(
            "MATCH (c:Component {componentId: $component_id})-[u:USED_IN]->(p:Product) "
            "RETURN p.productId AS product_id, c.componentId AS component_id, "
            "u.qtyPerUnit AS qty_per_unit ORDER BY product_id",
            component_id=component_id,
        )
        return [BomLine.model_validate(dict(r)) for r in records]

    def upstream_of(self, supplier_ids: list[str]) -> dict[str, str | None]:
        """supplier_id -> upstream manufacturer id, for every id asked.

        None when the graph has no SOURCES_FROM link (e.g. S006) or does not know the supplier
        at all (the disconnected S058-S060): the caller cannot tell those two apart, and both
        mean 'no evidence of a shared upstream'.
        """
        records = self._records(
            "UNWIND $supplier_ids AS supplier_id "
            "OPTIONAL MATCH (:Supplier {supplierId: supplier_id})-[:SOURCES_FROM]->(u:Upstream) "
            "RETURN supplier_id, min(u.upstreamId) AS upstream_id",
            supplier_ids=list(supplier_ids),
        )
        found = {r["supplier_id"]: r["upstream_id"] for r in records}
        return {s: found.get(s) for s in supplier_ids}
