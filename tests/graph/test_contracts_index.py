"""contract_in_force: the contract version in force on a date (PRO-02: later supersedes)."""

from __future__ import annotations

from datetime import date

import pytest
from markers import needs_support_data

from app.graph.policies import ContractDoc, contract_in_force

pytestmark = needs_support_data

DAY = date(2026, 10, 26)


@pytest.mark.parametrize(
    ("supplier", "expected"),
    [("S004", "DOC-CON-S004-v1"), ("S001", "DOC-CON-S001-v3"), ("S999", None)],
)
def test_contract_in_force_on_the_real_index(supplier: str, expected: str | None) -> None:
    assert contract_in_force(supplier, DAY) == expected


def test_a_version_that_starts_later_is_not_in_force_yet() -> None:
    rows = tuple(
        ContractDoc(
            source_id=f"DOC-CON-S001-v{v}",
            doc_type="contract",
            supplier_id="S001",
            version=v,
            effective_date=d,
        )
        for v, d in ((2, date(2025, 1, 1)), (3, date(2027, 1, 1)))
    )
    assert contract_in_force("S001", DAY, rows) == "DOC-CON-S001-v2"
