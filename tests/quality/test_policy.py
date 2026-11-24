"""Layer 3 on the golden scenario: the reference plans pass, the traps are caught."""

from __future__ import annotations

from decimal import Decimal

import pytest

from app.contracts import ChallengeFinding, ExpeditePO, Role
from app.guardrails.data import read_json
from app.guardrails.policy import (
    Reason,
    SourceClaim,
    action_cost_eur,
    blocking,
    check_action,
    check_lot,
    check_penalties,
    check_plan,
    check_source_current,
    codes,
    plan_cost_eur,
    required_approvers,
    resolve_conflict,
    shares_upstream,
    spending_cap,
    supplier_certified,
)
from quality.plans import DELTA_850, PLAN_1, PLAN_2, purchase, transfer

GOLDEN = read_json("evaluation/golden_scenario.json")
PLANS = GOLDEN["feasible_reference_plans"]


def test_plan_1_costs_what_the_golden_says_and_passes() -> None:
    assert plan_cost_eur(PLAN_1) == PLANS["plan_1_without_shared_upstream"]["cost_eur"]
    assert check_plan(PLAN_1, affected_supplier_id="S001", needed_within_days=12) == []
    assert required_approvers(plan_cost_eur(PLAN_1)) == [
        Role.PROCUREMENT_MANAGER,
        Role.FINANCE_CONTROLLER,
    ]


def test_plan_1_cost_breakdown() -> None:
    breakdown = PLANS["plan_1_without_shared_upstream"]["cost_breakdown"]
    assert action_cost_eur(PLAN_1[0]) == breakdown["expedite_fee_6pct_contract"]
    assert action_cost_eur(PLAN_1[1]) == breakdown["cordillera_purchase"]
    assert action_cost_eur(PLAN_1[2]) + action_cost_eur(PLAN_1[3]) == breakdown["transfers"]
    assert isinstance(plan_cost_eur(PLAN_1), Decimal)


def test_plan_2_is_allowed_but_warns_about_veltro() -> None:
    found = check_plan(PLAN_2, affected_supplier_id="S001", needed_within_days=12)
    assert plan_cost_eur(PLAN_2) == PLANS["plan_2_with_delta"]["cost_eur"]
    assert codes(found) == {"shared_upstream"} and not blocking(found)
    assert all(isinstance(f, ChallengeFinding) and f.severity == "warn" for f in found)


def test_borealis_is_blocked_although_the_erp_says_approved() -> None:
    assert not supplier_certified("S003")
    found = blocking(check_action(purchase("S003", 3000, "9.10")))
    assert "certification_valid" in codes(found)
    assert "structured/suppliers.csv#S003" in found[0].evidence_ids


def test_helios_for_the_whole_shortfall_is_blocked() -> None:
    found = check_plan(
        [purchase("S002", 5350, "7.20")], affected_supplier_id="S001", needed_within_days=12
    )
    assert {"capacity", "arrives_in_time"} <= codes(found)
    assert [f.check for f in found].count(Reason.CAPACITY) == 1


def test_cordillera_9000_exceeds_capacity_and_cap() -> None:
    assert {"capacity", "spending_cap"} <= codes(check_plan([purchase("S004", 9000, "9.80")]))


def test_capacity_counts_several_orders_to_the_same_supplier() -> None:
    half = purchase("S004", 2000, "9.80")
    assert "capacity" in codes(check_plan([half, half]))


def test_quarantined_lot_cannot_move() -> None:
    lot = check_lot("LOT-KAT-0932")
    assert lot is not None and lot.check == "quarantined_stock" and lot.severity == "block"
    assert check_lot("LOT-NOT-THERE") is None


@pytest.mark.parametrize(
    ("qty", "expected"),
    [(1000, "quarantined_stock"), (5000, "usable_stock")],  # 1000: within usable + quarantined
)
def test_quarantined_and_missing_stock_cannot_move(qty: int, expected: str) -> None:
    assert codes(check_action(transfer(qty))) == {expected}


def test_a_location_without_stock_row_has_nothing_to_move() -> None:
    """No inventory row = 0 usable units, never a silent pass."""
    unknown = transfer(10).model_copy(update={"component_id": "MC-NONE"})
    assert codes(check_action(unknown)) == {"usable_stock"}


def test_usable_stock_can_move() -> None:
    assert check_action(transfer(600)) == []


def test_expedite_rules() -> None:
    not_allowed = ExpeditePO(po_id="PO-2026-9001", days_gain=7, fee_pct=Decimal("6"))
    assert codes(check_action(not_allowed)) == {"expedite_not_allowed"}
    email_fee = ExpeditePO(po_id="PO-2026-9002", days_gain=7, fee_pct=Decimal("10"))
    assert codes(check_action(email_fee)) == {"expedite_fee_conflict"}
    assert action_cost_eur(email_fee) == 882  # the contract's 6% is what gets costed


def test_delta_shares_veltro_with_atlas() -> None:
    assert shares_upstream("S005", "S001") and not shares_upstream("S004", "S001")
    assert "shared_upstream" in codes(check_action(DELTA_850, affected_supplier_id="S001"))


def test_caps_and_tiers() -> None:
    assert spending_cap() == 75_000 and spending_cap(raised=True) == 90_000
    assert required_approvers(25_000) == [Role.PROCUREMENT_MANAGER]
    assert required_approvers(80_000) == [Role.FINANCE_DIRECTOR]
    with pytest.raises(ValueError):
        required_approvers(90_001)
    big = purchase("S001", 9000, "8.50")
    assert "spending_cap" in codes(check_plan([big]))
    assert "spending_cap" not in codes(check_plan([big], raised_cap=True))


def test_superseded_contract_and_conflicts() -> None:
    stale = check_source_current("DOC-CON-S001-v2")
    assert stale is not None and stale.check == Reason.SUPERSEDED_CONTRACT
    assert check_source_current("DOC-CON-S001-v3") is None
    conflict, finding = resolve_conflict(
        "Atlas MC-17 delay",
        [
            SourceClaim(value=16, source_type="supplier e-mail", source_id="DOC-EM-ATLAS-01"),
            SourceClaim(value=12, source_type="supplier notice", source_id="DOC-NOT-ATLAS-MC17"),
        ],
    )
    assert conflict.resolved_value == "12"
    assert conflict.rule == "source_precedence: supplier notice > supplier e-mail"
    assert finding is not None and "16" in finding.message and finding.severity == "warn"


def test_penalties_counted_once() -> None:
    assert check_penalties(["CO-1", "CO-2"]) is None
    doubled = check_penalties(["CO-1", "CO-1"])
    assert doubled is not None and doubled.check == Reason.PENALTIES_DOUBLE_COUNTED
