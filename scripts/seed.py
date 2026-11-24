"""
Load the provided data package (support-data/) into the services. Owner: Platform.

    docker compose run --rm --build seed        # inside Docker (waits for the databases)
    uv run python scripts/seed.py               # from your laptop (services already up)
    uv run python scripts/seed.py --reset       # wipe graph, tables, memories first, then load

Safe to run again: the graph load uses MERGE and "IF NOT EXISTS", so a second run changes
nothing. Each step checks what it loaded against the source files and fails loudly if they
differ.

Steps today:
  graph  -> Neo4j, with the provided support-data/graph/load.cypher (LOAD CSV runs on the
            Neo4j server, which reads the CSVs from its /import folder: see docker-compose.yml)
  tables -> PostgreSQL, one table per support-data/structured/*.csv (scripts/load_structured.py)
  documents -> pgvector + ChromaDB collection sg_documents (scripts/ingest_documents.py)
  memories -> pgvector collection sg_memories, the approved past cases (scripts/ingest_memories.py)
Knowledge adds its steps here (operational tables in Postgres, documents in pgvector/ChromaDB),
so the whole team keeps ONE command for the data.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.ingest_documents import step_documents  # noqa: E402
from scripts.ingest_memories import step_memories  # noqa: E402
from scripts.load_structured import step_tables  # noqa: E402

GRAPH_DIR = ROOT / "support-data" / "graph"
LOAD_CYPHER = GRAPH_DIR / "load.cypher"

# node CSV -> label; relationship CSV -> type (the names used in load.cypher)
NODE_FILES = {
    "nodes_supplier.csv": "Supplier",
    "nodes_upstream.csv": "Upstream",
    "nodes_component.csv": "Component",
    "nodes_product.csv": "Product",
    "nodes_factory.csv": "Factory",
    "nodes_customer.csv": "Customer",
}
REL_FILES = {
    "rel_supplies.csv": "SUPPLIES",
    "rel_sources_from.csv": "SOURCES_FROM",
    "rel_used_in.csv": "USED_IN",
    "rel_produced_at.csv": "PRODUCED_AT",
    "rel_ordered_by.csv": "ORDERED_BY",
}


def cypher_statements(text: str) -> list[str]:
    """The statements of a .cypher file: '//' comment lines dropped, split on ';'.

    The comment lines go first: load.cypher ends with an example query in a comment that also
    contains a ';'.
    """
    lines = [line for line in text.splitlines() if not line.strip().startswith("//")]
    return [part.strip() for part in "\n".join(lines).split(";") if part.strip()]


def _rows(name: str) -> list[dict[str, str]]:
    with (GRAPH_DIR / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def expected_graph() -> tuple[Counter[str], Counter[str]]:
    """Nodes per label and relationships per type that the CSVs should produce.

    A node per distinct id; a relationship per row whose two ends exist as nodes (MATCH skips
    the others, so a disconnected row is not an error, it is just not loaded).
    """
    nodes: Counter[str] = Counter()
    ids: dict[str, set[str]] = {}
    for name, label in NODE_FILES.items():
        rows = _rows(name)
        id_column = next(c for c in rows[0] if c.endswith(f":ID({label})"))
        ids[label] = {r[id_column] for r in rows if r[id_column].strip()}
        nodes[label] = len(ids[label])
    rels: Counter[str] = Counter()
    for name, rel_type in REL_FILES.items():
        rows = _rows(name)
        start = next(c for c in rows[0] if c.startswith(":START_ID("))
        end = next(c for c in rows[0] if c.startswith(":END_ID("))
        start_label, end_label = start[10:-1], end[8:-1]
        rels[rel_type] = sum(
            1 for r in rows if r[start] in ids[start_label] and r[end] in ids[end_label]
        )
    return nodes, rels


def graph_counts(driver: Any) -> tuple[Counter[str], Counter[str]]:
    """What Neo4j holds now: nodes per label, relationships per type."""
    nodes = Counter(
        {
            r["label"]: r["n"]
            for r in driver.execute_query(
                "MATCH (n) UNWIND labels(n) AS label RETURN label, count(*) AS n"
            ).records
        }
    )
    rels = Counter(
        {
            r["type"]: r["n"]
            for r in driver.execute_query(
                "MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS n"
            ).records
        }
    )
    return nodes, rels


def load_graph(driver: Any, reset: bool = False) -> None:
    """Run load.cypher and check the result against the CSVs. Raises if they differ."""
    if reset:
        driver.execute_query("MATCH (n) DETACH DELETE n")
        print("  graph wiped (--reset)")
    statements = cypher_statements(LOAD_CYPHER.read_text(encoding="utf-8"))
    for statement in statements:
        driver.execute_query(statement)
    print(f"  ran {len(statements)} statements of {LOAD_CYPHER.relative_to(ROOT).as_posix()}")

    want_nodes, want_rels = expected_graph()
    got_nodes, got_rels = graph_counts(driver)
    checks = (("nodes", want_nodes, got_nodes), ("relationships", want_rels, got_rels))
    for kind, want, got in checks:
        for name in sorted(want):
            mark = "ok" if got[name] == want[name] else "MISMATCH"
            print(f"  {name:<14} {got[name]:>5} / {want[name]:<5} {mark}")
        extra = sorted(set(got) - set(want))
        if extra:
            print(f"  other {kind} already in Neo4j (not from support-data): {extra}")
    wrong = [n for n in want_nodes if got_nodes[n] != want_nodes[n]]
    wrong += [r for r in want_rels if got_rels[r] != want_rels[r]]
    if wrong:
        raise RuntimeError(
            f"Neo4j does not match support-data/graph for {wrong}. "
            "Hint: run again with --reset (wipes the graph first)."
        )


def step_graph(reset: bool) -> None:
    from app.config import NEO4J_URI, get_neo4j_driver

    driver = get_neo4j_driver()
    try:
        driver.verify_connectivity()
    except Exception as exc:
        raise RuntimeError(
            f"Neo4j is not reachable at {NEO4J_URI} ({type(exc).__name__}). "
            "Hint: docker compose up -d neo4j, and wait for (healthy) in docker compose ps."
        ) from exc
    load_graph(driver, reset=reset)


# name -> (what it does, function). Knowledge appends its steps here.
STEPS: dict[str, tuple[str, Callable[[bool], None]]] = {
    "graph": ("Neo4j graph from support-data/graph", step_graph),
    "tables": ("PostgreSQL tables from support-data/structured", step_tables),
    "documents": ("pgvector + ChromaDB documents from support-data/documents", step_documents),
    "memories": ("pgvector memories of approved past cases", step_memories),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Load support-data/ into the services.")
    parser.add_argument("--only", choices=sorted(STEPS), help="run one step only")
    parser.add_argument("--reset", action="store_true", help="wipe before loading")
    args = parser.parse_args(argv)

    for name, (what, run) in STEPS.items():
        if args.only and name != args.only:
            continue
        print(f"[{name}] {what}")
        run(args.reset)
    print("seed: done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
