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
- redact_answer(...):     redact_for_scope on every text of a whole answer (an Outcome, an
                          Explanation, a list of CaseSummary), nested models included.
- answers_in_scope:       decorator for the bridge's public methods (WorkflowBridge and
                          FakeBridge): what they return to the user goes through redact_answer.
                          The bridges already hide the penalty (app/graph/scope.py); this is the
                          second defence, for a text that carries a finance value anyway.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from functools import cache, wraps
from typing import Any, Concatenate, cast

from pydantic import BaseModel

from app.contracts import AccessScope, BridgeError, UserContext, can_see_document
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
# Supplier contracts' "Late-delivery penalty: 1% per day" is procurement data and must pass, and
# so must amounts without a finance word (a PO cost, the revenue at risk) and "18% discount".
_NUMBER = r"\d[\d,]*(?:\.\d+)?"
_SCALE = r"(?:\s?(?:k|m|bn|thousand|million|billion)\b)?"
_PCT = rf"{_NUMBER}\s?(?:%|percent\b|per\s?cent\b|pct\b)"
_EUR = rf"(?:(?:€|\beur\b|\beuros?\b)\s?{_NUMBER}{_SCALE}|{_NUMBER}{_SCALE}\s?(?:€|eur\b|euros?\b))"
_VALUE = rf"(?:{_PCT}|{_EUR})"
_GAP = r"[^.!?\n]"  # same sentence and line (a decimal point is part of the value, not the gap)
FINANCE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(rf"\bmargins?\b{_GAP}{{0,80}}?{_VALUE}", re.I),
    re.compile(rf"{_VALUE}{_GAP}{{0,40}}\bmargins?\b", re.I),
    re.compile(r"\bpenalty per week\b", re.I),
    re.compile(rf"\bpenalt(y|ies)\b{_GAP}{{0,30}}{_PCT}{_GAP}{{0,15}}\b(per|a|each) week\b", re.I),
    re.compile(rf"{_PCT}{_GAP}{{0,30}}\b(late )?penalt(y|ies)\b", re.I),
    re.compile(rf"\bpenalt(y|ies)\b{_GAP}{{0,60}}?{_EUR}", re.I),
    re.compile(rf"{_EUR}{_GAP}{{0,30}}\bpenalt(y|ies)\b", re.I),
    re.compile(r"\blate_penalty_pct", re.I),
    re.compile(r"\bDOC-FIN-01\b"),
)
# Numbers that are finance-confidential by NAME (a Decimal has no text to match): a model field
# or a dict key with one of these names is set to None for a user without the scope. None means
# "hidden", never 0, as in app/graph/scope.py.
FINANCE_FIELDS: frozenset[str] = frozenset(
    {"penalty_exposure_eur", "late_penalty_pct_per_week_capped5", "late_penalty_pct", "margin_pct"}
)
WITHHELD = "[withheld: finance-confidential]"
# A sentence ends at . ! ? followed by space, or at a line break. The separators are kept, so a
# redacted answer keeps its lines and Markdown.
_LIST_MARKER = re.compile(r"\s*(?:[-*+]|\d+[.)])\s+")
_SENTENCE_END = re.compile(r"((?<=[.!?])[ \t]+|[ \t]*\n\s*)")


def leaks_finance_confidential(text: str) -> bool:
    return any(p.search(text) for p in FINANCE_PATTERNS)


def redact_for_scope(text: str, user: UserContext) -> str:
    """Layer 5. Users with the scope see everything; the others lose the offending sentences."""
    if can_see_document(user, FINANCE_SCOPE):
        return text
    return withhold_finance(text)


def withhold_finance(text: str) -> str:
    """The text without its finance-confidential sentences, for anyone (also the LangSmith
    traces, app/guardrails/tracing.py). The same text when nothing in it leaks."""
    if not leaks_finance_confidential(text):
        return text
    parts = _SENTENCE_END.split(text)  # sentence, separator, sentence, ...
    return "".join(
        _withhold(part) if i % 2 == 0 and leaks_finance_confidential(part) else part
        for i, part in enumerate(parts)
    )


def _withhold(sentence: str) -> str:
    """WITHHELD in place of the sentence, keeping a Markdown list marker ("- ", "1. ")."""
    marker = _LIST_MARKER.match(sentence)
    return (marker.group(0) if marker else "") + WITHHELD


def is_finance_field(name: object, value: object) -> bool:
    """A field or dict key whose value is finance-confidential by name (FINANCE_FIELDS)."""
    return isinstance(name, str) and name in FINANCE_FIELDS and value is not None


def _redact(value: Any, user: UserContext) -> Any:
    """The same object when nothing in it leaks; a copy with the leaking values withheld."""
    if isinstance(value, str):
        return redact_for_scope(value, user)
    if isinstance(value, BaseModel):
        changed = {}
        for name in type(value).model_fields:
            old = getattr(value, name)
            new = None if is_finance_field(name, old) else _redact(old, user)
            if new is not old:
                changed[name] = new
        return value.model_copy(update=changed) if changed else value
    if isinstance(value, list | tuple | set | frozenset):
        items = [_redact(v, user) for v in value]
        if all(a is b for a, b in zip(items, value, strict=True)):
            return value
        return type(value)(items)
    if isinstance(value, dict):
        pairs = {k: None if is_finance_field(k, v) else _redact(v, user) for k, v in value.items()}
        return value if all(pairs[k] is value[k] for k in value) else pairs
    return value


def _redact_error(error: BridgeError, user: UserContext) -> BridgeError:
    """A BridgeError's text is shown to the user too: the same check as an answer."""
    text = str(error)
    if can_see_document(user, FINANCE_SCOPE) or not leaks_finance_confidential(text):
        return error
    redacted = BridgeError(redact_for_scope(text, user))
    redacted.hint = None if error.hint is None else redact_for_scope(error.hint, user)
    return redacted


def redact_answer[T](answer: T, user: UserContext) -> T:
    """Layer 5 on a whole answer: every text in it (fields of nested models, lists, dicts)
    through redact_for_scope. A user with the scope gets the answer itself, untouched."""
    if can_see_document(user, FINANCE_SCOPE):
        return answer
    return cast(T, _redact(answer, user))


def answers_in_scope[S, **P, T](
    method: Callable[Concatenate[S, UserContext, P], T],
) -> Callable[Concatenate[S, UserContext, P], T]:
    """For a bridge method whose first argument is the logged-in user: its answer, and the text
    of a BridgeError it raises, go through redaction for that user (marked with
    __answers_in_scope__, so a test can check that every public method of a bridge carries it).
    The user may be passed by position or as user=..., as the Protocol allows."""

    @wraps(method)
    def scoped(self: S, *args: Any, **kwargs: Any) -> T:
        user = kwargs["user"] if "user" in kwargs else args[0]
        try:
            answer = cast(Callable[..., T], method)(self, *args, **kwargs)
        except BridgeError as error:
            redacted = _redact_error(error, user)
            if redacted is error:
                raise
            raise redacted from None  # the original text must not reach the user as the cause
        return redact_answer(answer, user)

    scoped.__answers_in_scope__ = True  # type: ignore[attr-defined]
    return cast(Callable[Concatenate[S, UserContext, P], T], scoped)
