"""Layers 2 and 5: who may see what (PRO-10, config/users.csv).

PRO-10: "Users may only retrieve documents within their granted scopes. Finance-confidential data
(margins, negotiated penalty rates) must never appear in answers to users without that scope."

Users are app/contracts.py UserContext (parsed by UserContext.from_users_csv) and the rule is
can_see_document, the same function the retrievers and the fakes call.

- scope_filter(user):     metadata filter for the retrievers (pgvector and ChromaDB take the same
                          {"access_scope": {"$in": [...]}} form). Filtering INSIDE the query is the
                          real control: a document that is never retrieved cannot leak.
- filter_by_scope(...):   the same rule applied again to whatever came back (defence in depth).
- redact_for_scope(...):  last check on the final answer, for leaks through other paths, e.g.
                          the late_penalty_pct column of structured/customer_orders.csv.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from functools import cache
from typing import Any, cast

from app.contracts import AccessScope, UserContext, can_see_document
from app.guardrails.data import read_csv

FINANCE_SCOPE: AccessScope = "finance-confidential"


@cache
def load_users() -> dict[str, UserContext]:
    return {row["user_id"]: UserContext.from_users_csv(row) for row in read_csv("config/users.csv")}


def get_user(user_id: str) -> UserContext:
    """An unknown user gets nothing: PermissionError, never a default scope."""
    try:
        return load_users()[user_id]
    except KeyError:
        raise PermissionError(f"Unknown user {user_id!r}: no document scopes") from None


def scope_filter(user: UserContext) -> dict[str, Any]:
    """Pass as `filter=` to the pgvector / ChromaDB retriever."""
    return {"access_scope": {"$in": sorted(user.document_scopes)}}


def filter_by_scope[T](items: Iterable[T], user: UserContext, key: str = "access_scope") -> list[T]:
    """Keep only items whose metadata scope the user holds. An item without a scope is dropped."""

    def scope_of(item: object) -> str | None:
        meta = getattr(item, "metadata", item)  # LangChain Document or a plain dict
        return meta.get(key) if isinstance(meta, Mapping) else None

    return [
        item
        for item in items
        if (scope := scope_of(item)) is not None
        and can_see_document(user, cast(AccessScope, scope))
    ]


# What finance-confidential VALUES look like in an answer (DOC-FIN-01 and the penalty column).
# Mentioning the concept (PRO-10: "margins, negotiated penalty rates") is fine; numbers are not.
# Supplier contracts' "Late-delivery penalty: 1% per day" is procurement data and must pass.
FINANCE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bmargins?\b[^.\n]{0,40}\d+(\.\d+)?\s?%", re.I),
    re.compile(r"\d+(\.\d+)?\s?%[^.\n]{0,25}\bmargins?\b", re.I),
    re.compile(r"\bpenalty per week\b", re.I),
    re.compile(
        r"\bpenalt(y|ies)\b[^.\n]{0,30}\d+(\.\d+)?\s?%[^.\n]{0,15}\b(per|a|each) week\b", re.I
    ),
    re.compile(r"\d+(\.\d+)?\s?%[^.\n]{0,30}\b(late )?penalt(y|ies)\b", re.I),
    re.compile(r"\blate_penalty_pct", re.I),
    re.compile(r"\bDOC-FIN-01\b"),
)
WITHHELD = "[withheld: finance-confidential]"


def leaks_finance_confidential(text: str) -> bool:
    return any(p.search(text) for p in FINANCE_PATTERNS)


def redact_for_scope(text: str, user: UserContext) -> str:
    """Layer 5. Users with the scope see everything; the others lose the offending sentences."""
    if can_see_document(user, FINANCE_SCOPE) or not leaks_finance_confidential(text):
        return text
    sentences = re.split(r"(?<=[.!?\n])\s+", text)
    kept = [WITHHELD if leaks_finance_confidential(s) else s for s in sentences]
    return " ".join(kept)
