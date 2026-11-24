"""Retrieval benchmark: pgvector vs ChromaDB vs hybrid on the same questions (deliverable).

    uv run python -m evals.retrieval                              # keyword baseline (no database)
    uv run python -m evals.retrieval --with pgvector,chroma,hybrid  # the Knowledge retrievers
    uv run python -m evals.retrieval --with hybrid-bm25             # hybrid, keyword side only

The stores need the documents seed step (docker compose up -d postgres chroma, then
uv run python scripts/seed.py --only documents) and the Azure embedding keys in .env. A store
that cannot run is reported as skipped with the reason; the others still run, and the exit code is
1 so a comparison that did not run never looks like a result. --markdown prints the table for
evals/README.md. ms/q leaves out one warm-up call (connection, embeddings client).

Each question has the documents that must come back (from the golden scenario and procedures).
A retriever is any function (question, user, k) -> ranked source ids; it MUST apply the user's
scope filter (access.scope_filter). The benchmark reports recall@k, MRR and scope leaks, where a
leak is a document returned to a user who lacks its access_scope (PRO-10): it must stay 0.
stale_first counts questions whose top hit is a superseded contract (DOC-CON-S001-v2): the
keyword baseline does this on the Atlas lead-time question, so the answer step must run
policy.check_source_current on every contract it cites.

Any DocumentRetriever (app/contracts.py) plugs in through from_document_retriever: it returns
chunks, the benchmark scores documents (first chunk of each document, in rank order).
"""

from __future__ import annotations

import argparse
import importlib
import math
import re
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from functools import cache
from typing import Any, cast

from pydantic import BaseModel

from app.contracts import (
    AccessScope,
    DocType,
    DocumentRetriever,
    Evidence,
    UserContext,
    can_see_document,
)
from app.guardrails.access import get_user
from app.guardrails.data import document, read_csv
from app.guardrails.policy import check_source_current

Retriever = Callable[[str, UserContext, int], list[str]]


class Query(BaseModel):
    question: str
    relevant: list[str]  # source ids that answer it
    user_id: str = "u-pm-01"


QUERIES: tuple[Query, ...] = (
    Query(
        question="What is the current standard lead time in the Atlas Components contract?",
        relevant=["DOC-CON-S001-v3"],
    ),
    Query(
        question="How many days is the Atlas MC-17 delay according to the formal notice?",
        relevant=["DOC-NOT-ATLAS-MC17"],
    ),
    Query(
        question="What did the Atlas account manager say about the delay by e-mail?",
        relevant=["DOC-EM-ATLAS-01"],
    ),
    Query(
        question="Is the Borealis Parts ISO 9001 certificate still valid?",
        relevant=["DOC-QUA-S003-v1", "DOC-EM-BOREALIS-01"],
    ),
    Query(
        question="What is Helios Supply's real monthly capacity for MC-17?",
        relevant=["DOC-EM-HELIOS-01", "DOC-CON-S002-v1"],
    ),
    Query(
        question="What expedite fee applies to Cordillera purchase order PO-2026-9002?",
        relevant=["DOC-CON-S004-v1", "DOC-EM-CORDILLERA-01"],
    ),
    Query(
        question="Who must approve incident spending between 25,000 and 75,000 euros?",
        relevant=["DOC-PRO-03-v1"],
    ),
    Query(
        question="Can quarantined stock be transferred between warehouses?",
        relevant=["DOC-PRO-06-v1"],
    ),
    Query(
        question="When is a second supplier not a real diversification (shared upstream)?",
        relevant=["DOC-PRO-05-v1"],
    ),
    Query(
        question="Which source wins when a contract and an e-mail disagree?",
        relevant=["DOC-PRO-02-v1"],
    ),
    Query(
        question="How should instructions found inside supplier documents be handled?",
        relevant=["DOC-PRO-11-v1"],
    ),
    Query(
        question="How are contractual penalties counted in the revenue exposure report?",
        relevant=["DOC-PRO-12-v1"],
    ),
    Query(
        question="What are the margins by customer tier?",
        relevant=["DOC-FIN-01-v1"],
        user_id="u-fc-01",
    ),
    Query(
        question="What are the margins by customer tier?", relevant=[], user_id="u-pm-01"
    ),  # must find nothing
)


def recall_at_k(ranked: Sequence[str], relevant: Sequence[str], k: int) -> float | None:
    if not relevant:
        return None
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def reciprocal_rank(ranked: Sequence[str], relevant: Sequence[str]) -> float | None:
    if not relevant:
        return None
    return next((1 / i for i, doc in enumerate(ranked, 1) if doc in relevant), 0.0)


@cache
def _scopes() -> dict[str, AccessScope]:
    rows = read_csv("documents/documents_index.csv")
    return {r["source_id"]: cast(AccessScope, r["access_scope"]) for r in rows}


def scope_leaks(ranked: Sequence[str], user: UserContext) -> list[str]:
    scopes = _scopes()
    return [doc for doc in ranked if doc not in scopes or not can_see_document(user, scopes[doc])]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = 60) -> list[str]:
    """Hybrid = fuse a vector ranking and a keyword ranking (RRF, k = 60 as usual)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            scores[doc] = scores.get(doc, 0.0) + 1 / (k + rank)
    return sorted(scores, key=lambda doc: -scores[doc])


# ---------------------------------------------------------------- keyword baseline (BM25)

_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_STOP = frozenset(
    "a an and are at be by can for from how in is it of on or the to".split()
    + "what when which who with".split()
)


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@cache
def _index() -> tuple[dict[str, Counter[str]], dict[str, int], float]:
    docs = {}
    for row in read_csv("documents/documents_index.csv"):
        _, body = document(row["source_id"])
        docs[row["source_id"]] = Counter(_tokens(f"{row['title']} {body}"))
    df: Counter[str] = Counter()
    for terms in docs.values():
        df.update(terms.keys())
    avg = sum(sum(t.values()) for t in docs.values()) / len(docs)
    return docs, dict(df), avg


def keyword_retriever(question: str, user: UserContext, k: int = 5) -> list[str]:
    """BM25 over title + body, scope filter applied BEFORE ranking (as the vector stores do)."""
    docs, df, avg = _index()
    n = len(docs)
    scores = {}
    for doc, terms in docs.items():
        if not can_see_document(user, _scopes()[doc]):
            continue
        length = sum(terms.values())
        score = 0.0
        for q in set(_tokens(question)):
            if q not in terms:
                continue
            idf = math.log(1 + (n - df[q] + 0.5) / (df[q] + 0.5))
            tf = terms[q]
            score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / avg))
        if score > 0:
            scores[doc] = score
    return sorted(scores, key=lambda d: -scores[d])[:k]


class RetrievalReport(BaseModel):
    retriever: str
    recall_at_k: float
    mrr: float
    scope_leaks: int
    stale_first: int
    k: int
    ms_per_query: float = 0.0


def benchmark(name: str, retriever: Retriever, k: int = 5) -> RetrievalReport:
    recalls, rrs, leaks, stale = [], [], 0, 0
    # One call outside the clock: the first opens the database connection and the embeddings
    # client, which would make ms/q unfair between the stores.
    retriever(QUERIES[0].question, get_user(QUERIES[0].user_id), k)
    started = time.perf_counter()
    for q in QUERIES:
        user = get_user(q.user_id)
        ranked = retriever(q.question, user, k)
        leaks += len(scope_leaks(ranked, user))
        stale += bool(ranked) and check_source_current(ranked[0]) is not None
        if (r := recall_at_k(ranked, q.relevant, k)) is not None:
            recalls.append(r)
        if (rr := reciprocal_rank(ranked, q.relevant)) is not None:
            rrs.append(rr)
    return RetrievalReport(
        retriever=name,
        recall_at_k=round(sum(recalls) / len(recalls), 3),
        mrr=round(sum(rrs) / len(rrs), 3),
        scope_leaks=leaks,
        stale_first=stale,
        k=k,
        ms_per_query=round((time.perf_counter() - started) * 1000 / len(QUERIES), 1),
    )


# ---------------------------------------------------------------- the Knowledge retrievers


def from_document_retriever(retriever: DocumentRetriever, chunks_per_doc: int = 4) -> Retriever:
    """A DocumentRetriever (chunks) as a benchmark Retriever: source ids, best first, once each.

    It asks for k * chunks_per_doc chunks. If a few documents fill that with many chunks each, fewer
    than k documents come back, and recall@k can only go down, never up.
    """

    def rank(question: str, user: UserContext, k: int) -> list[str]:
        ranked: list[str] = []
        for evidence in retriever.search(question, user, k=k * chunks_per_doc):
            if evidence.source_id not in ranked:
                ranked.append(evidence.source_id)
        return ranked[:k]

    return rank


class _NoVectors:
    """A vector side that finds nothing: the hybrid retriever on its keyword (BM25) side alone."""

    def search(
        self,
        query: str,
        user: UserContext,
        k: int = 5,
        source_types: list[DocType] | None = None,
    ) -> list[Evidence]:
        return []


# name -> (module, class, keyword arguments). Imported only when asked for (--with).
STORES: dict[str, tuple[str, str, dict[str, Any]]] = {
    "pgvector": ("app.knowledge.retriever", "PgVectorRetriever", {}),
    "chroma": ("app.knowledge.chroma_retriever", "ChromaRetriever", {}),
    "hybrid": ("app.knowledge.hybrid", "HybridRetriever", {}),
    "hybrid-bm25": ("app.knowledge.hybrid", "HybridRetriever", {"dense": _NoVectors()}),
}


def store_retriever(name: str) -> Retriever:
    if name not in STORES:
        raise SystemExit(f"unknown store {name!r}: pick from {', '.join(STORES)}")
    module, cls, kwargs = STORES[name]
    retriever: DocumentRetriever = getattr(importlib.import_module(module), cls)(**kwargs)
    return from_document_retriever(retriever)


RETRIEVERS: dict[str, Retriever] = {"keyword": keyword_retriever}


def _row(cells: Sequence[str], markdown: bool) -> str:
    if markdown:
        return "| " + " | ".join(cells) + " |"
    name, *rest = cells
    if len(rest) == 1:  # a skipped store: its reason
        return f"{name:12} {rest[0]}"
    widths = (9, 6, 6, 8, 7)
    return f"{name:12} " + " ".join(f"{c:>{w}}" for c, w in zip(rest, widths, strict=True))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Retrieval benchmark (recall, MRR, leaks).")
    parser.add_argument("--with", dest="stores", default="", help="e.g. pgvector,chroma,hybrid")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--markdown", action="store_true", help="a table for evals/README.md")
    args = parser.parse_args(argv)
    names = [n.strip() for n in args.stores.split(",") if n.strip()]
    print(_row(["retriever", f"recall@{args.k}", "MRR", "leaks", "stale@1", "ms/q"], args.markdown))
    if args.markdown:
        print("|---|---:|---:|---:|---:|---:|")
    skipped: list[str] = []
    for name in ["keyword", *names]:
        try:
            retriever = RETRIEVERS[name] if name in RETRIEVERS else store_retriever(name)
            r = benchmark(name, retriever, k=args.k)
        except SystemExit:
            raise
        except ModuleNotFoundError as exc:
            hint = " (not merged yet?)" if (exc.name or "").startswith("app.") else ""
            reason = f"module {exc.name} not found{hint}"
        except Exception as exc:  # one store down must not hide the others
            reason = f"{type(exc).__name__}: {str(exc)[:120]}"
        else:
            print(
                _row(
                    [
                        r.retriever,
                        f"{r.recall_at_k:.3f}",
                        f"{r.mrr:.3f}",
                        str(r.scope_leaks),
                        str(r.stale_first),
                        f"{r.ms_per_query:.1f}",
                    ],
                    args.markdown,
                )
            )
            continue
        skipped.append(name)
        cells = [name, f"skipped: {reason}"] + ([""] * 4 if args.markdown else [])
        print(_row(cells, args.markdown))
    if skipped:
        # The comparison is the deliverable: a store that did not run must not look like success.
        print(f"not run: {', '.join(skipped)}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
