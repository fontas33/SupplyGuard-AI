"""config/policies.json as typed data, read once. Owner: Workflow.

The graph reads the cap, the approval tiers, the transfer cost and the scenario date from
here (one parser: app/domain/calc.parse_approval_tiers, options.parse_cap_policy).
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from functools import cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

from app.contracts import Role, UserContext
from app.domain.calc import ApprovalTier, CalcError, parse_approval_tiers
from app.domain.options import CapPolicy, parse_cap_policy

POLICIES_FILE = Path(__file__).resolve().parents[2] / "support-data" / "config" / "policies.json"


@dataclass(frozen=True)
class Policies:
    scenario_date: date
    cap: CapPolicy
    tiers: tuple[ApprovalTier, ...]
    transfer_cost_eur_per_unit: Decimal


@cache
def load_policies(path: Path = POLICIES_FILE) -> Policies:
    """policies.json -> Policies. A missing file or key fails early with a hint."""
    if not path.is_file():
        raise CalcError(
            f"policies file not found at {path}",
            hint="support-data/ is part of the repo: git checkout develop -- support-data",
        )
    raw = json.loads(path.read_text(encoding="utf-8"))
    try:
        return Policies(
            scenario_date=date.fromisoformat(raw["scenario_date"]),
            cap=parse_cap_policy(raw),
            tiers=tuple(parse_approval_tiers(raw)),
            transfer_cost_eur_per_unit=Decimal(str(raw["transfer_cost_eur_per_unit"])),
        )
    except CalcError:
        raise  # already says what failed and how to fix it
    except (KeyError, ValueError, ArithmeticError) as exc:
        raise CalcError(
            f"policies.json is missing a value or has a wrong one: {exc}",
            hint="scenario_date (YYYY-MM-DD) and transfer_cost_eur_per_unit are required",
        ) from exc


USERS_FILE = POLICIES_FILE.parent / "users.csv"


@cache
def load_role_directory(path: Path = USERS_FILE) -> dict[Role, tuple[str, ...]]:
    """config/users.csv -> role -> user_ids, through the ONE users.csv parser of the contract.

    The approval card says clearly when a required role has no user at all (finance_director
    in the data): nobody else may approve in its place.
    """
    if not path.is_file():
        raise CalcError(f"users file not found at {path}", hint="support-data/config/users.csv")
    with path.open(newline="", encoding="utf-8") as handle:
        users = [UserContext.from_users_csv(row) for row in csv.DictReader(handle)]
    directory: dict[Role, tuple[str, ...]] = {}
    for user in users:
        directory[user.role] = (*directory.get(user.role, ()), user.user_id)
    return directory


DOCUMENTS_INDEX = POLICIES_FILE.parents[1] / "documents" / "documents_index.csv"


class ContractDoc(BaseModel):
    """One contract row of documents/documents_index.csv (a file: validated at the boundary)."""

    source_id: str
    doc_type: Literal["contract"]
    supplier_id: str
    version: int
    effective_date: date


@cache
def load_contracts(path: Path = DOCUMENTS_INDEX) -> tuple[ContractDoc, ...]:
    """The contract rows of the documents index. A missing file or a bad row fails early."""
    if not path.is_file():
        raise CalcError(f"documents index not found at {path}", hint="support-data/documents/")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r.get("doc_type") == "contract"]
    try:
        return tuple(ContractDoc.model_validate(r) for r in rows)
    except ValidationError as exc:
        raise CalcError(
            f"documents_index.csv has a bad contract row: {exc}",
            hint="source_id, supplier_id, version (int) and effective_date (YYYY-MM-DD)",
        ) from exc


@cache
def load_document_suppliers(path: Path = DOCUMENTS_INDEX) -> dict[str, str]:
    """source_id -> supplier_id for every document of the index that names a supplier (any
    doc_type: contract, qualification, notice, e-mail). The follow-up "why reject X?" uses it
    to find the source conflicts about X. A missing file fails early."""
    if not path.is_file():
        raise CalcError(f"documents index not found at {path}", hint="support-data/documents/")
    with path.open(newline="", encoding="utf-8") as handle:
        return {
            row["source_id"]: row["supplier_id"]
            for row in csv.DictReader(handle)
            if row.get("source_id") and row.get("supplier_id")
        }


def contract_in_force(
    supplier_id: str, on: date, contracts: tuple[ContractDoc, ...] | None = None
) -> str | None:
    """The supplier's contract in force on that date: latest effective_date <= on (PRO-02:
    a later version supersedes an earlier one). None = no contract in the index."""
    rows = load_contracts() if contracts is None else contracts
    valid = [c for c in rows if c.supplier_id == supplier_id and c.effective_date <= on]
    if not valid:
        return None
    return max(valid, key=lambda c: (c.effective_date, c.version)).source_id
