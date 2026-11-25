"""UpstreamRegions on Neo4j: the country of each upstream manufacturer. Owner: Workflow.

S3 choice B: a read-only query in our adapter instead of a new GraphTools method (no contract
change, Knowledge is not blocked). It reads the Upstream nodes that scripts/seed.py loads from
graph/nodes_upstream.csv (U01 Veltro Semiconductor -> TW). If the team wants it in GraphTools
later, this query moves into Neo4jGraphTools as it is.
"""

from __future__ import annotations

from typing import Any

from app.config import get_neo4j_driver

_COUNTRIES = (
    "MATCH (u:Upstream) WHERE u.upstreamId IN $ids RETURN u.upstreamId AS id, u.country AS country"
)


class Neo4jUpstreamRegions:
    """UpstreamRegions (app/graph/case_data.py). Exact ids; unknown id or no country -> None."""

    def __init__(self, driver: Any = None) -> None:
        self._driver = driver or get_neo4j_driver()

    def countries_of(self, upstream_ids: list[str]) -> dict[str, str | None]:
        """upstream_id -> two-letter country ('TW'), None when the graph has none."""
        records = self._driver.execute_query(
            _COUNTRIES, {"ids": upstream_ids}, routing_="r"
        ).records
        found = {r["id"]: (r["country"] or None) for r in records}
        return {u: found.get(u) for u in upstream_ids}
