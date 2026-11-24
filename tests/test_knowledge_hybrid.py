"""The Chroma and hybrid retrievers (Owner: Knowledge).

Everything up to the @pytest.mark.chroma test needs no service: the hybrid retriever runs with
a fake vector side. The Chroma test compares with pgvector on the real stores (filled by the
documents seed step) and is skipped without Docker.
"""

from __future__ import annotations

import pytest

from app.contracts import DocType, DocumentRetriever, Evidence, UserContext
from app.fakes import load_users
from app.knowledge.chroma_retriever import chroma_where
from app.knowledge.hybrid import BM25, HybridRetriever, rrf, tokenize
from app.knowledge.retriever import scope_filter

USERS = load_users()
GUEST, PM = USERS["u-ro-01"], USERS["u-pm-01"]


class NoVectors:
    """A vector side that finds nothing: the hybrid results come from BM25 alone."""

    def search(
        self,
        query: str,
        user: UserContext,
        k: int = 5,
        source_types: list[DocType] | None = None,
    ) -> list[Evidence]:
        return []


@pytest.fixture(scope="module")
def keyword_only() -> DocumentRetriever:
    retriever: DocumentRetriever = HybridRetriever(dense=NoVectors())
    return retriever


def test_ids_stay_whole() -> None:
    assert tokenize("MC-17 vs MC-170, LOT-KAT-0932.") == ["mc-17", "vs", "mc-170", "lot-kat-0932"]


def test_bm25_matches_the_exact_id_only() -> None:
    bm25 = BM25(["MC-17 delay", "MC-170 spare", "nothing here"])
    assert bm25.score("MC-17", 0) > 0
    assert bm25.score("MC-17", 1) == 0
    assert bm25.score("MC-17", 2) == 0


def test_rrf_puts_what_both_rankings_agree_on_first() -> None:
    assert rrf([["a", "b"], ["b", "c"]])[0] == "b"
    assert rrf([["a", "b", "c"], []]) == ["a", "b", "c"]  # one side empty: its order is kept


def test_chroma_where_is_the_same_rule_as_the_pgvector_filter() -> None:
    for user in USERS.values():
        assert chroma_where(user, None) == scope_filter(user, None)
        assert chroma_where(user, ["contract"]) == scope_filter(user, ["contract"])


def test_keyword_side_finds_the_atlas_notice(keyword_only: DocumentRetriever) -> None:
    hits = keyword_only.search("Atlas MC-17 delay", PM, k=5)
    assert "DOC-NOT-ATLAS-MC17" in [e.source_id for e in hits]


def test_keyword_side_never_leaks(keyword_only: DocumentRetriever) -> None:
    for user in USERS.values():
        for query in ["penalty cap finance cost", "Helios price", "Atlas contract", "MC-17"]:
            for e in keyword_only.search(query, user, k=20):
                assert e.access_scope in user.document_scopes


def test_the_guest_gets_only_the_flagged_helios_notice(keyword_only: DocumentRetriever) -> None:
    hits = keyword_only.search("Helios price", GUEST, k=5)
    assert [(e.source_id, e.suspected_injection) for e in hits] == [("DOC-NOT-HELIOS-PRICE", True)]


def test_nothing_to_search_returns_empty(keyword_only: DocumentRetriever) -> None:
    assert keyword_only.search("  ", PM) == []
    assert keyword_only.search("Atlas", PM, k=0) == []
    assert keyword_only.search("Atlas", PM, source_types=[]) == []
    contracts = keyword_only.search("Atlas", PM, k=10, source_types=["contract"])
    assert contracts and {e.source_type for e in contracts} == {"contract"}


@pytest.mark.db
@pytest.mark.chroma
def test_chroma_gives_the_same_top_5_as_pgvector() -> None:
    from app.knowledge.chroma_retriever import ChromaRetriever
    from app.knowledge.retriever import PgVectorRetriever

    pg: DocumentRetriever = PgVectorRetriever()
    chroma: DocumentRetriever = ChromaRetriever()
    for user in USERS.values():
        expected = [e.evidence_id for e in pg.search("Atlas delay MC-17", user)]
        hits = chroma.search("Atlas delay MC-17", user)
        assert [e.evidence_id for e in hits] == expected
        assert all(e.access_scope in user.document_scopes for e in hits)
