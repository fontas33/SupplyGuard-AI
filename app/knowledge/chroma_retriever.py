"""
DocumentRetriever on ChromaDB: the second vector index, for the benchmark against pgvector.
Owner: Knowledge.

    from app.knowledge.chroma_retriever import ChromaRetriever
    evidence = ChromaRetriever().search("Atlas delay MC-17", user, k=5)

Same chunks, same vectors (one embedding call fills both stores, see
scripts/ingest_documents.py) and the same distance (cosine), so a benchmark compares the
stores and nothing else. The access filter runs inside the query, as in pgvector.
"""

from __future__ import annotations

from typing import Any

from app.contracts import DocType, Evidence, UserContext, can_see_document
from app.knowledge.retriever import COLLECTION, to_evidence


def chroma_where(user: UserContext, source_types: list[DocType] | None) -> dict[str, Any]:
    """The metadata filter of one search, in Chroma syntax (same rule as scope_filter)."""
    allowed: dict[str, Any] = {"access_scope": {"$in": sorted(user.document_scopes)}}
    if source_types is None:
        return allowed
    return {"$and": [allowed, {"doc_type": {"$in": list(source_types)}}]}


def open_collection(*, reset: bool = False) -> Any:
    """The Chroma collection of the documents. reset=True deletes and re-creates it."""
    from app.config import get_chroma_client

    client = get_chroma_client()
    if reset and COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    return client.get_or_create_collection(
        COLLECTION,
        configuration={"hnsw": {"space": "cosine"}},  # pgvector's default distance
        embedding_function=None,  # vectors come from Azure, never from Chroma's default model
    )


class ChromaRetriever:
    """DocumentRetriever (app/contracts.py) on the ChromaDB collection sg_documents."""

    def __init__(self, collection: Any = None, embeddings: Any = None) -> None:
        self._collection = collection
        self._embeddings = embeddings

    def search(
        self,
        query: str,
        user: UserContext,
        k: int = 5,
        source_types: list[DocType] | None = None,
    ) -> list[Evidence]:
        """Top-k chunks the user may see, most similar first. [] when nothing can match."""
        if not query.strip() or k <= 0 or not user.document_scopes or source_types == []:
            return []
        if self._collection is None:  # opened on first use: no network at import time
            self._collection = open_collection()
        if self._embeddings is None:
            from app.config import get_embeddings

            self._embeddings = get_embeddings()
        result = self._collection.query(
            query_embeddings=[self._embeddings.embed_query(query)],
            n_results=k,
            where=chroma_where(user, source_types),
            include=["documents", "metadatas"],
        )
        hits = zip(result["documents"][0], result["metadatas"][0], strict=True)
        evidence = [to_evidence(text, dict(meta)) for text, meta in hits]
        return [e for e in evidence if can_see_document(user, e.access_scope)]
