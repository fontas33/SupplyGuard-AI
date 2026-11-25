"""Save a snapshot of the graph's shape for the presentation, made from the code.

    uv run python -m app.graph.draw_graph 02-s2-clarify

writes docs/graph/02-s2-clarify.mmd (Mermaid text, offline). An existing file is never
overwritten: the numbered files show how the graph grew. Add one line per file to
docs/graph/README.md. PNG: offline only with the Mermaid CLI, e.g.
    npx -y @mermaid-js/mermaid-cli -i docs/graph/02-s2-clarify.mmd -o docs/graph/02-s2-clarify.png
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

from app.fakes import (
    FakeCaseMemory,
    FakeCaseStore,
    FakeGraph,
    FakeInventory,
    FakeProcurement,
    FakeRetriever,
    FakeRiskFeed,
    FakeUpstreamRegions,
    fake_extract_model,
)
from app.graph.workflow import build_graph

logger = logging.getLogger(__name__)

DOCS = Path(__file__).resolve().parents[2] / "docs" / "graph"


def mermaid() -> str:
    """The graph's Mermaid text (only node names and edges: no data, no keys)."""
    graph = build_graph(
        procurement=FakeProcurement(),
        inventory=FakeInventory(),
        graph=FakeGraph(),
        retriever=FakeRetriever(),
        risk=FakeRiskFeed(),
        regions=FakeUpstreamRegions(),
        memory=FakeCaseMemory(),
        store=FakeCaseStore(),
        model=fake_extract_model(kind="out_of_scope"),
        checkpointer=InMemorySaver(),
    )
    return graph.get_graph().draw_mermaid()


def save_snapshot(name: str, folder: Path = DOCS) -> Path:
    """docs/graph/<name>.mmd; an existing file is an error (snapshots are never replaced)."""
    path = folder / f"{name}.mmd"
    if path.exists():
        raise FileExistsError(f"{path} exists: snapshots are never replaced. Hint: next NN-name")
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(mermaid(), encoding="utf-8")
    return path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m app.graph.draw_graph NN-what-changed")
    logger.info("wrote %s", save_snapshot(sys.argv[1]))


if __name__ == "__main__":
    main()
