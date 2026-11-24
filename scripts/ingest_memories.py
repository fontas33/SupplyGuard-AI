"""
Index the approved incident memories (support-data/structured/approved_incident_memories.jsonl)
in pgvector, collection sg_memories. Owner: Knowledge.

    uv run python scripts/seed.py --only memories    # through the shared seed command
    uv run python scripts/ingest_memories.py         # this step alone

Safe to run again, and it never drops what the app saved (save_summary adds a memory per
approved case): the provided memories are upserted by memory_id. --reset rebuilds the
collection from the file (and deletes the saved memories).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def ingest(reset: bool = False) -> int:
    """Upsert the provided memories. Returns the number of memories in the collection."""
    from sqlalchemy import text

    from app.knowledge.memory import COLLECTION, PgVectorCaseMemory, load_memories
    from app.knowledge.retriever import open_store

    memories = load_memories()
    store = open_store(COLLECTION, reset=reset)
    PgVectorCaseMemory(store).add(memories)

    with store.session_maker() as session:
        stored = session.execute(
            text(
                "SELECT e.id FROM langchain_pg_embedding e"
                " JOIN langchain_pg_collection c ON e.collection_id = c.uuid"
                " WHERE c.name = :name"
            ),
            {"name": COLLECTION},
        ).scalars()
        ids = set(stored)
    missing = [m["memory_id"] for m in memories if f"{COLLECTION}:{m['memory_id']}" not in ids]
    if missing:
        raise RuntimeError(f"{COLLECTION}: provided memories missing after the load: {missing}")
    saved = len(ids) - len(memories)
    print(f"  {COLLECTION}: {len(memories)} provided memories ok, {saved} saved by the app")
    return len(ids)


def step_memories(reset: bool) -> None:
    """The seed step. --reset rebuilds the collection from the file."""
    try:
        ingest(reset)
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(
            f"Memory ingestion failed ({type(exc).__name__}: {exc}). Hint: is postgres up "
            "(docker compose up -d postgres) and are the Azure embedding keys in .env?"
        ) from exc


if __name__ == "__main__":
    step_memories(reset=False)
