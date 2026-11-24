"""
Hybrid DocumentRetriever: BM25 (keywords) + vectors, fused with Reciprocal Rank Fusion.
Owner: Knowledge.

    from app.knowledge.hybrid import HybridRetriever
    evidence = HybridRetriever().search("LOT-KAT-0932 release", user, k=5)

Vectors find the meaning ("supplier is late"); BM25 finds exact ids the vectors blur
("MC-17", "S001", "LOT-KAT-0932"). The tokenizer keeps an id whole, so MC-17 never matches
MC-170. RRF fuses the two rankings by position only, so their scores need no tuning.
The access filter runs BEFORE ranking on both sides: BM25 scores only the chunks the user may
see, and the vector retriever filters inside its query.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence

from app.contracts import DocType, DocumentRetriever, Evidence, UserContext, can_see_document
from app.knowledge.documents import Chunk, load_chunks
from app.knowledge.retriever import PgVectorRetriever, to_evidence

RRF_K = 60  # the usual constant of RRF: damps the weight of the very first positions
CANDIDATES = 20  # each side ranks this many (at least k) before fusion

_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase words; an id like 'MC-17' or 'LOT-KAT-0932' stays one token."""
    return _TOKEN.findall(text.lower())


class BM25:
    """Okapi BM25 over a fixed list of texts (k1=1.5, b=0.75, the usual values)."""

    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_length = sum(self.lengths) / len(self.docs) if self.docs else 0.0
        df = Counter(term for d in self.docs for term in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query: str, index: int) -> float:
        doc, length = self.docs[index], self.lengths[index]
        total = 0.0
        for term in set(tokenize(query)):
            tf = doc.get(term, 0)
            if tf:
                norm = self.k1 * (1 - self.b + self.b * length / self.avg_length)
                total += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
        return total


def rrf(rankings: Iterable[Sequence[str]], k: int = RRF_K) -> list[str]:
    """Reciprocal Rank Fusion: ids ordered by the sum of 1 / (k + position) over rankings."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for position, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + position)
    return sorted(scores, key=lambda item: (-scores[item], item))


class HybridRetriever:
    """DocumentRetriever (app/contracts.py): BM25 + a vector retriever (pgvector by default)."""

    def __init__(
        self, dense: DocumentRetriever | None = None, chunks: list[Chunk] | None = None
    ) -> None:
        self.dense = dense or PgVectorRetriever()
        self.chunks = chunks if chunks is not None else load_chunks()
        # Title + text, as in the vectors: the body may never repeat the supplier's name.
        self.bm25 = BM25([f"{c.title}\n\n{c.text}" for c in self.chunks])

    def keyword_ranking(
        self, query: str, user: UserContext, n: int, source_types: list[DocType] | None
    ) -> list[Evidence]:
        """The n best BM25 chunks the user may see (only chunks with a matching word)."""
        scored = [
            (self.bm25.score(query, i), c.evidence_id, c)
            for i, c in enumerate(self.chunks)
            if can_see_document(user, c.access_scope)
            and (source_types is None or c.doc_type in source_types)
        ]
        best = sorted((s for s in scored if s[0] > 0), key=lambda s: (-s[0], s[1]))[:n]
        return [to_evidence(c.text, c.metadata()) for _, _, c in best]

    def search(
        self,
        query: str,
        user: UserContext,
        k: int = 5,
        source_types: list[DocType] | None = None,
    ) -> list[Evidence]:
        """Top-k chunks the user may see, by fused rank. [] when nothing can match."""
        if not query.strip() or k <= 0 or not user.document_scopes or source_types == []:
            return []
        n = max(k, CANDIDATES)
        keyword = self.keyword_ranking(query, user, n, source_types)
        dense = self.dense.search(query, user, k=n, source_types=source_types)
        by_id = {e.evidence_id: e for e in [*keyword, *dense]}
        fused = rrf([[e.evidence_id for e in keyword], [e.evidence_id for e in dense]])
        evidence = [by_id[i] for i in fused[:k]]
        return [e for e in evidence if can_see_document(user, e.access_scope)]
