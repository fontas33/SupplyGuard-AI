"""Country of the upstream manufacturers: Neo4j (real) against the CSV (fake)."""

from __future__ import annotations

import csv

import pytest

from app.adapters.upstream import Neo4jUpstreamRegions
from app.fakes import SUPPORT_DATA, FakeUpstreamRegions
from app.graph.case_data import UpstreamRegions

with (SUPPORT_DATA / "graph" / "nodes_upstream.csv").open(newline="", encoding="utf-8") as f:
    UPSTREAMS = sorted(r["upstreamId:ID(Upstream)"] for r in csv.DictReader(f))


def accept(regions: UpstreamRegions) -> UpstreamRegions:
    return regions


def test_both_classes_are_upstream_regions() -> None:
    accept(FakeUpstreamRegions())
    accept(Neo4jUpstreamRegions(driver=object()))


def test_veltro_is_in_taiwan_and_unknown_ids_have_no_country() -> None:
    assert FakeUpstreamRegions().countries_of(["U01", "U99"]) == {"U01": "TW", "U99": None}


@pytest.mark.neo4j
def test_neo4j_gives_the_same_countries_as_the_csv() -> None:
    from scripts.seed import step_graph

    step_graph(False)
    ids = [*UPSTREAMS, "U99", ""]
    assert Neo4jUpstreamRegions().countries_of(ids) == FakeUpstreamRegions().countries_of(ids)
