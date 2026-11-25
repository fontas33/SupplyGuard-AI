"""The data-quality scan (app/knowledge/data_quality.py, Owner: Knowledge).

The manifest (structured/data_quality_manifest.csv) is the answer key: the scan never reads
it, these tests measure the scan against it. The table checks need PostgreSQL with the
tables loaded (skipped without Docker).
"""

from __future__ import annotations

import csv
import re
from collections.abc import Iterator
from typing import Any

import pytest

from app.fakes import SUPPORT_DATA
from app.knowledge.data_quality import Issue, scan, scan_documents, to_finding

# Kinds that are not rules on the data of one table (see the module docstring).
NOT_SCANNED = {"shared_upstream", "conflicting_information"}


def _expand(ref: str) -> list[str]:
    """'S058,S059,S060' and 'MC-296..MC-300' -> one ref per record."""
    if ".." in ref:
        first, last = ref.split("..")
        prefix = re.sub(r"\d+$", "", first)
        start, end = int(first[len(prefix) :]), int(last[len(prefix) :])
        return [f"{prefix}{n}" for n in range(start, end + 1)]
    return ref.split(",")


def answer_key() -> set[tuple[str, str]]:
    path = SUPPORT_DATA / "structured" / "data_quality_manifest.csv"
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {
        (r["issue_type"], ref)
        for r in rows
        if r["issue_type"] not in NOT_SCANNED
        for ref in _expand(r["record_ref"])
    }


def test_documents_superseded_and_injected() -> None:
    found = {(i.issue_type, i.file) for i in scan_documents()}
    assert found == {
        ("stale_document", "documents/DOC-CON-S001-v2"),
        ("prompt_injection", "documents/DOC-NOT-HELIOS-PRICE"),
    }


def test_an_issue_becomes_a_short_data_quality_finding() -> None:
    issue = Issue("missing_identifier", "structured/purchase_orders.csv", "PO-1", "x" * 500)
    finding = to_finding(issue)
    assert finding.kind == "data_quality"
    assert finding.source_id == "structured/purchase_orders.csv#PO-1"
    assert len(finding.excerpt) <= 200


def test_expand_reads_the_manifest_ranges() -> None:
    assert _expand("MC-296..MC-298") == ["MC-296", "MC-297", "MC-298"]
    assert _expand("S058,S059") == ["S058", "S059"]
    assert _expand("S001/S006") == ["S001/S006"]


@pytest.fixture(scope="module")
def issues() -> Iterator[list[Issue]]:
    """Own schema (tests/pg_schema.py), loaded from the CSV: the app's tables (and the orders the
    procurement MCP wrote there in a demo) are never read or changed by the test."""
    from pg_schema import own_schema

    from app.config import get_pg_connection

    with own_schema("test_data_quality"), get_pg_connection() as conn:
        yield scan(conn)


@pytest.mark.db
def test_the_scan_finds_every_problem_of_the_answer_key(issues: list[Issue]) -> None:
    found = {(i.issue_type, i.record_ref) for i in issues}
    assert answer_key() - found == set()


@pytest.mark.db
@pytest.mark.parametrize(
    ("issue_type", "count"),
    [
        ("missing_identifier", 15),
        ("identifier_format", 10),
        ("supplier_name_variant", 24),
        ("stale_record", 30),
        ("duplicate_message", 12),  # same sender, day and text
    ],
)
def test_exact_counts_where_the_rule_is_exact(
    issues: list[Issue], issue_type: str, count: int
) -> None:
    assert sum(i.issue_type == issue_type for i in issues) == count


@pytest.mark.db
def test_the_golden_traps_are_reported(issues: list[Issue]) -> None:
    refs: dict[str, Any] = {}
    for i in issues:
        refs.setdefault(i.issue_type, set()).add(i.record_ref)
    assert "S001/S006" in refs["ambiguous_supplier_name"]  # Atlas
    assert "S003" in refs["stale_status"]  # approved, certificate expired
    assert {"S058", "S059", "S060"} <= refs["disconnected_entity"]
    assert {"SH-01149", "SH-01162"} <= refs["duplicate_event"]
