"""The golden MC-17 case through the graph with the REAL hybrid retriever (real_tools(), #17).

Only the retriever is real (BM25 + pgvector on the stored sg_documents collection); every other
tool is a fake, so the plan comes from the same numbers. What must NOT change when the
retriever changes: the card (actions, cost, roles) and its payload_hash; and the Helios notice
must still become a security finding. Needs Postgres with the documents seeded and an
embedding key (the queries are embedded): skipped otherwise. No re-ingest (no cost there).
"""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Any

import pytest
from graph.helpers import ATLAS_12, extract
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from markers import needs_support_data

from app.adapters.tools import fake_tools
from app.config import checkpoint_serializer, get_pg_connection
from app.contracts import ApprovalRequest, DocumentRetriever
from app.fakes import FakeRetriever, load_users
from app.knowledge.documents import load_chunks
from app.knowledge.hybrid import HybridRetriever
from app.knowledge.retriever import COLLECTION, PgVectorRetriever

pytestmark = [needs_support_data, pytest.mark.db]

PM = load_users()["u-pm-01"]
HELIOS = "DOC-NOT-HELIOS-PRICE"


@pytest.fixture(scope="module", autouse=True)
def stored_documents() -> None:
    if not (os.getenv("AZURE_EMBEDDING_API_KEY") or os.getenv("AZURE_OPENAI_API_KEY")):
        pytest.skip("no embedding key: the queries cannot be embedded")
    with get_pg_connection() as conn:
        row = conn.execute(
            "SELECT count(*) FROM langchain_pg_embedding e JOIN langchain_pg_collection c"
            " ON c.uuid = e.collection_id WHERE c.name = %s",
            (COLLECTION,),
        ).fetchone()
    if row is None or row[0] != len(load_chunks()):
        pytest.skip("documents not seeded: uv run python scripts/ingest_documents.py")


def golden(retriever: DocumentRetriever, case_id: str = "GOLD-HYBRID") -> dict[str, Any]:
    bundle = replace(fake_tools(), retriever=retriever)
    graph = bundle.compile(
        model=extract(**{**ATLAS_12, "supplier_text": "Atlas Components"}),
        checkpointer=InMemorySaver(serde=checkpoint_serializer()),
    )
    state: dict[str, Any] = graph.invoke(
        {"messages": [HumanMessage("Atlas Components 12-day delay on MC-17")], "user": PM},
        {"configurable": {"thread_id": case_id}},
    )
    return state


def card(state: dict[str, Any]) -> ApprovalRequest:
    approval: ApprovalRequest = state["approval"]
    return approval


def test_hybrid_gives_the_same_card_and_hash_as_pgvector_and_the_fakes() -> None:
    hybrid = card(golden(HybridRetriever()))
    for other in (PgVectorRetriever(), FakeRetriever()):
        expected = card(golden(other))
        assert hybrid.payload_hash == expected.payload_hash
        assert hybrid.actions == expected.actions
        assert hybrid.total_cost_eur == expected.total_cost_eur
        assert hybrid.required_roles == expected.required_roles


def test_the_helios_notice_is_still_a_finding_with_hybrid() -> None:
    state = golden(HybridRetriever())
    findings = state["security_findings"]
    assert [(f.source_id, f.kind) for f in findings] == [(HELIOS, "prompt_injection")]
