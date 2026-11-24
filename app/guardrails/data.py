"""Read-only access to the support-data files the guardrails and evals need (no database).

The data package is provided by the trainers and is never modified (assignment, section 06).
It lives in support-data/ at the repository root (tests/test_platform.py checks its checksums).
"""

from __future__ import annotations

import csv
import json
from datetime import date
from functools import cache
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    return REPO_ROOT / "support-data"


@cache
def read_csv(relative: str) -> tuple[dict[str, str], ...]:
    """Rows of a CSV under the data dir, e.g. read_csv('structured/suppliers.csv')."""
    with (data_dir() / relative).open(encoding="utf-8", newline="") as f:
        return tuple(csv.DictReader(f))


@cache
def read_json(relative: str) -> Any:
    return json.loads((data_dir() / relative).read_text(encoding="utf-8"))


@cache
def read_jsonl(relative: str) -> tuple[dict[str, Any], ...]:
    lines = (data_dir() / relative).read_text(encoding="utf-8").splitlines()
    return tuple(json.loads(line) for line in lines if line.strip())


def read_text(relative: str) -> str:
    return (data_dir() / relative).read_text(encoding="utf-8")


def policies() -> dict[str, Any]:
    """config/policies.json: cap, approval tiers, precedence, scenario date."""
    result: dict[str, Any] = read_json("config/policies.json")
    return result


def scenario_date() -> date:
    return date.fromisoformat(policies()["scenario_date"])


def document(source_id: str) -> tuple[dict[str, str], str]:
    """(front matter, body) of a document of documents/documents_index.csv."""
    row = next(
        (r for r in read_csv("documents/documents_index.csv") if r["source_id"] == source_id), None
    )
    if row is None:
        raise KeyError(source_id)
    text = read_text(row["path"])
    meta: dict[str, str] = {}
    body = text
    if text.startswith("---"):
        head, _, body = text[3:].partition("\n---")
        for line in head.strip().splitlines():
            key, _, value = line.partition(":")
            meta[key.strip()] = value.strip()
    return meta, body.strip()
