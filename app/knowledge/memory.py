"""
CaseMemory on pgvector: approved summaries of past cases. Owner: Knowledge.

    from app.knowledge.memory import PgVectorCaseMemory
    memory = PgVectorCaseMemory()
    memory.similar("Atlas delay MC-17 expedite", k=3, user=user)   # Evidence, source_type='memory'
    memory.save_summary(report)                                     # after an approved case

Its own collection (sg_memories), apart from the documents. It holds the 40 approved
memories of support-data (seed step `memories`) plus every report the app saves. A saved
report is never lost: the seed only upserts the provided memories, and save_summary upserts
by case (MEM-<case_id>), so saving the same case twice keeps one memory.

Memories are `internal`. similar() takes an optional `user` (an extra, optional argument, so
it still matches the CaseMemory Protocol): with it, the scope filter runs inside the query,
as in the retriever, so a guest gets nothing. Without it, the caller must filter with
can_see_document.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.contracts import AccessScope, Evidence, IncidentReport, UserContext, can_see_document
from app.knowledge.retriever import open_store

ROOT = Path(__file__).resolve().parents[2]
MEMORIES_FILE = ROOT / "support-data" / "structured" / "approved_incident_memories.jsonl"
COLLECTION = "sg_memories"
SAVED_SCOPE: AccessScope = "internal"  # same scope as the provided memories


def load_memories(path: Path = MEMORIES_FILE) -> list[dict[str, Any]]:
    """The provided approved memories, one JSON object per line."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def memory_metadata(memory: dict[str, Any]) -> dict[str, Any]:
    """What the store keeps beside the vector (all strings: JSON-friendly, filterable)."""
    keys = ("memory_id", "case_id", "component_id", "supplier_id", "strategy", "access_scope")
    return {key: str(memory.get(key) or "") for key in keys}


def report_memory(report: IncidentReport) -> dict[str, Any]:
    """An approved report as a memory, in the same shape as the provided ones."""
    return {
        "memory_id": f"MEM-{report.case_id}",
        "case_id": report.case_id,
        "strategy": report.chosen_option_id or "",
        "approved_summary": report.summary,
        "access_scope": SAVED_SCOPE,
    }


def to_evidence(text: str, meta: dict[str, Any]) -> Evidence:
    """One stored memory -> Evidence (as in FakeCaseMemory: claim = excerpt = summary)."""
    return Evidence(
        evidence_id=meta["memory_id"],
        source_id=meta["memory_id"],
        source_type="memory",
        access_scope=meta["access_scope"],
        claim=text,
        excerpt=text,
    )


class PgVectorCaseMemory:
    """CaseMemory (app/contracts.py) on the pgvector collection sg_memories."""

    def __init__(self, store: Any = None) -> None:
        self._store = store

    @property
    def store(self) -> Any:
        if self._store is None:  # opened on first use: no database work at import time
            self._store = open_store(COLLECTION)
        return self._store

    def add(self, memories: list[dict[str, Any]]) -> None:
        """Upsert memories by memory_id (ids are unique across collections: prefixed)."""
        self.store.add_texts(
            texts=[m["approved_summary"] for m in memories],
            metadatas=[memory_metadata(m) for m in memories],
            ids=[f"{COLLECTION}:{m['memory_id']}" for m in memories],
        )

    def save_summary(self, report: IncidentReport) -> None:
        """Store the approved report of a finished case (once per case)."""
        if report.summary.strip():
            self.add([report_memory(report)])

    def similar(self, text: str, k: int = 3, user: UserContext | None = None) -> list[Evidence]:
        """Past cases similar to the text, most similar first (source_type='memory')."""
        if not text.strip() or k <= 0 or (user is not None and not user.document_scopes):
            return []
        scopes = None if user is None else {"access_scope": {"$in": sorted(user.document_scopes)}}
        hits = self.store.similarity_search(text, k=k, filter=scopes)
        evidence = [to_evidence(doc.page_content, doc.metadata) for doc in hits]
        return [e for e in evidence if user is None or can_see_document(user, e.access_scope)]
