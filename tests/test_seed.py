"""scripts/seed.py: the one command that loads support-data/ (Owner: Platform)."""

from __future__ import annotations

import re

import pytest

from scripts.seed import (
    GRAPH_DIR,
    LOAD_CYPHER,
    NODE_FILES,
    REL_FILES,
    cypher_statements,
    expected_graph,
    graph_counts,
    load_graph,
)


def test_comment_lines_are_dropped_before_splitting() -> None:
    text = "CREATE (a);\n// MATCH (x) RETURN x;\nCREATE (b);\r\n"
    assert cypher_statements(text) == ["CREATE (a)", "CREATE (b)"]


def test_load_cypher_has_the_constraints_and_one_load_per_csv() -> None:
    statements = cypher_statements(LOAD_CYPHER.read_text(encoding="utf-8"))
    constraints = [s for s in statements if s.startswith("CREATE CONSTRAINT")]
    loads = [s for s in statements if s.startswith("LOAD CSV")]
    assert len(constraints) == len(NODE_FILES)
    assert len(loads) == len(NODE_FILES) + len(REL_FILES)
    assert len(statements) == len(constraints) + len(loads)  # nothing else, no example query


def test_every_csv_named_in_load_cypher_exists() -> None:
    named = set(re.findall(r"file:///([\w.]+\.csv)", LOAD_CYPHER.read_text(encoding="utf-8")))
    assert named == set(NODE_FILES) | set(REL_FILES)
    assert all((GRAPH_DIR / name).is_file() for name in named)


def test_expected_graph_counts_come_from_the_csvs() -> None:
    nodes, rels = expected_graph()
    assert nodes["Supplier"] == 60 and nodes["Factory"] == 3  # assignment: 60 suppliers, 3 plants
    assert set(nodes) == set(NODE_FILES.values())
    assert set(rels) == set(REL_FILES.values())


@pytest.mark.neo4j
def test_seed_loads_the_graph_and_a_second_run_changes_nothing() -> None:
    from app.config import get_neo4j_driver

    driver = get_neo4j_driver()
    load_graph(driver)
    first = graph_counts(driver)
    load_graph(driver)  # MERGE / IF NOT EXISTS: safe to run again

    assert graph_counts(driver) == first
    want_nodes, want_rels = expected_graph()
    assert all(first[0][label] == n for label, n in want_nodes.items())
    assert all(first[1][rel] == n for rel, n in want_rels.items())


@pytest.mark.neo4j
def test_the_golden_scenario_shared_upstream_is_in_the_graph() -> None:
    """support-data/README: Delta shares the upstream manufacturer Veltro with Atlas (S001)."""
    from app.config import get_neo4j_driver

    driver = get_neo4j_driver()
    load_graph(driver)
    records = driver.execute_query(
        "MATCH (:Supplier {supplierId:'S001'})-[:SOURCES_FROM]->(u)<-[:SOURCES_FROM]-(o:Supplier) "
        "RETURN o.name AS other, u.name AS upstream"
    ).records
    pairs = {(r["other"], r["upstream"]) for r in records}
    assert any("Delta" in other and "Veltro" in upstream for other, upstream in pairs), pairs
