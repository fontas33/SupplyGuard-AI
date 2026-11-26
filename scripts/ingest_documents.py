"""
Index the provided documents (support-data/documents) in pgvector and ChromaDB. Owner: Knowledge.

    uv run python scripts/seed.py --only documents   # through the shared seed command
    uv run python scripts/ingest_documents.py        # this step alone

The vector is made from title + text (the body may never repeat the supplier's name); the
stored text is the chunk alone. One embedding call per run (212 short chunks) fills BOTH
stores with the same vectors, so the benchmark compares the stores and nothing else. Safe to
run again: both collections are rebuilt and their size checked against the documents.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def ingest() -> int:
    """Rebuild the sg_documents collections. Returns the number of chunks stored."""
    from sqlalchemy import text

    from app.config import get_embeddings
    from app.knowledge.chroma_retriever import open_collection
    from app.knowledge.documents import load_chunks
    from app.knowledge.retriever import COLLECTION, open_store

    chunks = load_chunks()
    embeddings = get_embeddings()
    vectors = embeddings.embed_documents([f"{c.title}\n\n{c.text}" for c in chunks])
    store = open_store(COLLECTION, embeddings, reset=True)
    store.add_embeddings(
        texts=[c.text for c in chunks],
        embeddings=vectors,
        metadatas=[c.metadata() for c in chunks],
        # ids are unique across ALL collections (one shared table): prefix the collection
        ids=[f"{COLLECTION}:{c.evidence_id}" for c in chunks],
    )

    with store.session_maker() as session:
        stored = session.execute(
            text(
                "SELECT count(*) FROM langchain_pg_embedding e"
                " JOIN langchain_pg_collection c ON e.collection_id = c.uuid"
                " WHERE c.name = :name"
            ),
            {"name": COLLECTION},
        ).scalar_one()
    if stored != len(chunks):
        raise RuntimeError(f"{COLLECTION}: {stored} chunks stored, {len(chunks)} expected")
    flagged = [c.source_id for c in chunks if c.suspected_injection]
    print(f"  pgvector {COLLECTION}: {stored} chunks ok; suspected injection: {flagged or 'none'}")

    collection = open_collection(reset=True)
    collection.add(
        ids=[c.evidence_id for c in chunks],
        embeddings=vectors,
        documents=[c.text for c in chunks],
        metadatas=[c.metadata() for c in chunks],
    )
    if collection.count() != len(chunks):
        raise RuntimeError(
            f"Chroma {COLLECTION}: {collection.count()} chunks, {len(chunks)} expected"
        )
    print(f"  chroma {COLLECTION}: {collection.count()} chunks ok")
    return int(stored)


def step_documents(reset: bool) -> None:
    """The seed step. Every run rebuilds the collection, so --reset changes nothing here."""
    try:
        ingest()
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(
            f"Document ingestion failed ({type(exc).__name__}: {exc}). Hint: are postgres and "
            "chroma up (docker compose up -d postgres chroma) and the Azure embedding keys in .env?"
        ) from exc


if __name__ == "__main__":
    step_documents(reset=False)
