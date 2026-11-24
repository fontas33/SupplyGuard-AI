"""config/policies.json as typed data, read once. Owner: Workflow.

The graph reads the cap, the approval tiers, the transfer cost and the scenario date from
here (one parser: app/domain/calc.parse_approval_tiers, options.parse_cap_policy).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from functools import cache
from pathlib import Path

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
