"""
DocumentRetriever on pgvector (the baseline). Owner: Knowledge.

    from app.knowledge.retriever import PgVectorRetriever
    evidence = PgVectorRetriever().search("Atlas delay MC-17", user, k=5)

The access filter runs INSIDE the vector query (metadata access_scope IN the user's scopes),
so a document the user may not see never leaves the database, not even as a low-ranked hit.
can_see_document() is applied again on the way out, as the shared rule of the contract.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from app.contracts import DocType, Evidence, UserContext, can_see_document

COLLECTION = "sg_documents"


def open_store(collection: str = COLLECTION, embeddings: Any = None, *, reset: bool = False) -> Any:
    """The pgvector store of the documents. reset=True deletes the collection first."""
    from langchain_postgres import PGVector

    from app.config import get_embeddings, sqlalchemy_url

    return PGVector(
        embeddings=embeddings or get_embeddings(),
        connection=sqlalchemy_url(),
        collection_name=collection,
        use_jsonb=True,
        pre_delete_collection=reset,
    )


def to_evidence(text: str, meta: dict[str, Any]) -> Evidence:
    """One stored chunk -> Evidence (claim = the document title, as in the fake)."""
    return Evidence(
        evidence_id=f"{meta['source_id']}#{meta['chunk']}",
        source_id=meta["source_id"],
        source_type=meta["doc_type"],
        version=meta["version"],
        effective_date=date.fromisoformat(meta["effective_date"]),
        access_scope=meta["access_scope"],
        claim=meta["title"],
        excerpt=text,
        suspected_injection=meta["suspected_injection"],
    )


def scope_filter(user: UserContext, source_types: list[DocType] | None) -> dict[str, Any]:
    """The metadata filter of one search: the user's scopes, and the wanted types if given."""
    allowed: dict[str, Any] = {"access_scope": {"$in": sorted(user.document_scopes)}}
    if source_types is None:
        return allowed
    return {"$and": [allowed, {"doc_type": {"$in": list(source_types)}}]}


class PgVectorRetriever:
    """DocumentRetriever (app/contracts.py) on the pgvector collection sg_documents."""

    def __init__(self, store: Any = None) -> None:
        self._store = store

    @property
    def store(self) -> Any:
        if self._store is None:  # opened on first use: no database work at import time
            self._store = open_store()
        return self._store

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
        hits = self.store.similarity_search_with_score(
            query, k=k, filter=scope_filter(user, source_types)
        )
        evidence = [to_evidence(doc.page_content, doc.metadata) for doc, _distance in hits]
        return [e for e in evidence if can_see_document(user, e.access_scope)]
