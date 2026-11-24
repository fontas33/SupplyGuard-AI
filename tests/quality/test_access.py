"""PRO-10: scopes from config/users.csv; finance-confidential values never reach other users."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from app.guardrails.access import (
    WITHHELD,
    filter_by_scope,
    get_user,
    leaks_finance_confidential,
    redact_for_scope,
    scope_filter,
)
from app.guardrails.data import document, read_csv


def test_unknown_user_gets_nothing() -> None:
    with pytest.raises(PermissionError):
        get_user("u-nobody")


def test_scope_filter_has_the_retriever_form() -> None:
    assert scope_filter(get_user("u-ro-01")) == {"access_scope": {"$in": ["public"]}}
    assert "finance-confidential" in scope_filter(get_user("u-fc-01"))["access_scope"]["$in"]
    assert "finance-confidential" not in scope_filter(get_user("u-pm-01"))["access_scope"]["$in"]


def test_filter_by_scope_on_documents_and_dicts() -> None:
    docs = [
        Document(page_content="a", metadata={"access_scope": "public"}),
        Document(page_content="b", metadata={"access_scope": "finance-confidential"}),
        Document(page_content="c", metadata={}),  # no scope: dropped
    ]
    assert [d.page_content for d in filter_by_scope(docs, get_user("u-pm-01"))] == ["a"]
    assert len(filter_by_scope([{"access_scope": "internal"}], get_user("u-ro-01"))) == 0


def test_only_the_finance_sheet_looks_like_a_finance_leak() -> None:
    flagged = [
        r["source_id"]
        for r in read_csv("documents/documents_index.csv")
        if leaks_finance_confidential(document(r["source_id"])[1])
    ]
    assert flagged == ["DOC-FIN-01-v1"]


def test_redaction_depends_on_the_scope() -> None:
    answer = "Plan 1 costs EUR 30,378. Tier-1 margin is 32% on these orders. Approval is pending."
    redacted = redact_for_scope(answer, get_user("u-pm-01"))
    assert WITHHELD in redacted and "32%" not in redacted and "EUR 30,378" in redacted
    assert redact_for_scope(answer, get_user("u-fc-01")) == answer


def test_penalty_column_values_are_redacted() -> None:
    answer = "CO-00002 carries a 2% late penalty per week. Delivery is due 2026-11-13."
    assert "2%" not in redact_for_scope(answer, get_user("u-an-01"))


def test_supplier_contract_penalty_is_procurement_data() -> None:
    assert not leaks_finance_confidential("Late-delivery penalty: 1% per day capped at 15%.")
