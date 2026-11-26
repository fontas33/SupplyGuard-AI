"""CaseMemory on pgvector (app/knowledge/memory.py, Owner: Knowledge).

The fake-store tests need no database. The @pytest.mark.db test uses the real collection (one
small embedding call) and is skipped without Docker or Azure keys.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any

import pytest

from app.contracts import CaseMemory
from app.fakes import load_users
from app.knowledge.memory import (
    COLLECTION,
    PgVectorCaseMemory,
    load_memories,
    memory_metadata,
    report_memory,
)

USERS = load_users()
GUEST, PM = USERS["u-ro-01"], USERS["u-pm-01"]


def _report(case_id: str = "TEST-1", summary: str = "MC-17 delay solved by expedite") -> Any:
    # Only the fields the memory reads (an IncidentReport stand-in): the full report with its
    # Impact belongs to Workflow's tests.
    return SimpleNamespace(case_id=case_id, summary=summary, chosen_option_id="OPT-1")


class FakeStore:
    """Keeps texts by id (an upsert, like PGVector) and returns them all, filter or not."""

    def __init__(self) -> None:
        self.rows: dict[str, tuple[str, dict[str, Any]]] = {}
        self.filters: list[Any] = []

    def add_texts(self, texts: list[str], metadatas: list[dict[str, Any]], ids: list[str]) -> None:
        for text, meta, row_id in zip(texts, metadatas, ids, strict=True):
            self.rows[row_id] = (text, meta)

    def similarity_search(self, query: str, k: int, filter: Any) -> list[Any]:
        self.filters.append(filter)
        rows = list(self.rows.values())[:k]
        return [SimpleNamespace(page_content=text, metadata=meta) for text, meta in rows]


def test_the_40_provided_memories_are_internal_with_unique_ids() -> None:
    memories = load_memories()
    assert len(memories) == 40
    assert len({m["memory_id"] for m in memories}) == 40
    assert {m["access_scope"] for m in memories} == {"internal"}


def test_metadata_is_all_strings() -> None:
    meta = memory_metadata(load_memories()[0])
    assert meta["memory_id"] == "MEM-HC-001"
    assert all(isinstance(value, str) for value in meta.values())


def test_a_report_becomes_an_internal_memory_per_case() -> None:
    memory = report_memory(_report("HC-900"))
    assert memory["memory_id"] == "MEM-HC-900"
    assert memory["access_scope"] == "internal"
    assert memory["strategy"] == "OPT-1"


def test_saving_the_same_case_twice_keeps_one_memory() -> None:
    store = FakeStore()
    memory: CaseMemory = PgVectorCaseMemory(store)
    memory.save_summary(_report())
    memory.save_summary(_report(summary="updated summary"))
    assert list(store.rows) == [f"{COLLECTION}:MEM-TEST-1"]
    assert store.rows[f"{COLLECTION}:MEM-TEST-1"][0] == "updated summary"


def test_a_blank_summary_is_not_saved() -> None:
    store = FakeStore()
    PgVectorCaseMemory(store).save_summary(_report(summary="  "))
    assert store.rows == {}


def test_similar_returns_memory_evidence_with_the_user_filter() -> None:
    store = FakeStore()
    memory = PgVectorCaseMemory(store)
    memory.add(load_memories()[:3])
    hits = memory.similar("transfer inventory", k=2, user=PM)
    assert [e.evidence_id for e in hits] == ["MEM-HC-001", "MEM-HC-002"]
    assert {e.source_type for e in hits} == {"memory"}
    assert store.filters == [{"access_scope": {"$in": sorted(PM.document_scopes)}}]


def test_the_guest_gets_no_internal_memory() -> None:
    store = FakeStore()
    memory = PgVectorCaseMemory(store)
    memory.add(load_memories()[:3])
    assert memory.similar("transfer inventory", user=GUEST) == []  # cut even if the store leaks


def test_nothing_to_search_returns_empty_without_calling_the_store() -> None:
    store = FakeStore()
    memory = PgVectorCaseMemory(store)
    no_scopes = PM.model_copy(update={"document_scopes": set()})
    assert memory.similar("  ") == []
    assert memory.similar("Atlas", k=0) == []
    assert memory.similar("Atlas", user=no_scopes) == []
    assert store.filters == []


@pytest.mark.db
def test_real_memory_keeps_saved_cases_across_a_seed() -> None:
    if not (os.getenv("AZURE_EMBEDDING_API_KEY") or os.getenv("AZURE_OPENAI_API_KEY")):
        pytest.skip("no Azure keys in .env")
    from scripts.ingest_memories import ingest

    ingest(reset=True)
    memory = PgVectorCaseMemory()
    memory.save_summary(_report("TEST-MC17", "Atlas S001 MC-17 delay solved by Delta S005 PO"))
    ingest()  # a second seed must not drop the saved case
    hits = memory.similar("Atlas MC-17 delay", k=2, user=PM)
    assert hits[0].evidence_id == "MEM-TEST-MC17"
    assert memory.similar("Atlas MC-17 delay", user=GUEST) == []
    ingest(reset=True)  # leave the collection as delivered
