"""Step 5 of S1: what-if follow-ups (EV-0083 cap EUR 90,000, EV-0084 protect tier-1)."""

from __future__ import annotations

from decimal import Decimal

import pytest
from markers import needs_support_data

from app.contracts import Role, payload_hash
from app.domain.calc import CalcError, qty_per_unit
from app.domain.options import (
    CapPolicy,
    build_options,
    parse_cap_policy,
    protect_top_customers,
    what_if_cap,
)
from domain.mc17_data import COMPONENT, bom, mc17, mc17_inputs, policies

pytestmark = needs_support_data

PM, FC, FD = Role.PROCUREMENT_MANAGER, Role.FINANCE_CONTROLLER, Role.FINANCE_DIRECTOR


def cap_policy() -> CapPolicy:
    return parse_cap_policy(policies())


# --- cap ----------------------------------------------------------------------------------------


def test_cap_policy_from_policies_json() -> None:
    assert cap_policy() == CapPolicy(Decimal("75000"), Decimal("90000"), FD)


def test_90k_changes_the_approver_not_the_plan() -> None:
    answer = what_if_cap(mc17_inputs(), Decimal("90000"), cap_policy(), mc17().tiers)
    assert answer.plan_changes is False
    assert answer.cap_approvers == [FD]  # the raised cap needs the finance director
    assert answer.plan_approvers == {"plan_1": [PM, FC], "plan_2": [PM, FC]}
    assert answer.feasible_before == answer.feasible_after == ["plan_1", "plan_2"]
    assert answer.uncovered_after == {"plan_1": 850, "plan_2": 0}
    assert "capacity" in answer.reason and "not money" in answer.reason


def test_same_plan_means_same_payload_hash() -> None:
    from dataclasses import replace

    inputs = mc17_inputs()
    raised = replace(inputs, ctx=replace(inputs.ctx, spending_cap_eur=Decimal("90000")))
    assert [payload_hash(case_id="GOLD-001", actions=o.actions) for o in build_options(inputs)] == [
        payload_hash(case_id="GOLD-001", actions=o.actions) for o in build_options(raised)
    ]


def test_cap_at_75k_needs_no_extra_approver() -> None:
    answer = what_if_cap(mc17_inputs(), Decimal("75000"), cap_policy(), mc17().tiers)
    assert answer.cap_approvers == []


def test_a_lower_cap_does_change_the_options() -> None:
    answer = what_if_cap(mc17_inputs(), Decimal("35000"), cap_policy(), mc17().tiers)
    assert answer.plan_changes is True
    assert answer.feasible_after == ["plan_1"]


def test_cap_above_the_raised_cap_is_an_error() -> None:
    with pytest.raises(CalcError, match="above the highest cap"):
        what_if_cap(mc17_inputs(), Decimal("90000.01"), cap_policy(), mc17().tiers)


def test_broken_cap_policy_fails_early() -> None:
    with pytest.raises(CalcError, match="cap is missing"):
        parse_cap_policy({"incident_spending_cap_eur": 75000})


# --- protect top customers (D) ------------------------------------------------------------------


def test_existing_stock_does_not_protect_every_tier_1_order_until_atlas_arrives() -> None:
    data = mc17()
    answer = protect_top_customers(
        orders=data.orders,
        per_unit=qty_per_unit(bom(), COMPONENT),
        reservations=data.reservations,
        usable_stock=3200,
        scenario_date=data.scenario_date,
        until_day=data.delayed_day,
    )
    assert len(answer.order_ids) == 22
    assert answer.units_needed == 9810  # P058 / P066 count 3 x MC-17 per unit
    assert answer.reserved_for_them == 1400  # the six reservations are all tier-1
    assert answer.fully_covered is False
    assert len(answer.covered_order_ids) == 12
    assert answer.units_short == 5280
    assert answer.covered_order_ids == answer.order_ids[:12]  # oldest due first


def test_existing_stock_protects_tier_1_until_the_original_arrival() -> None:
    data = mc17()
    answer = protect_top_customers(
        orders=data.orders,
        per_unit=qty_per_unit(bom(), COMPONENT),
        reservations=data.reservations,
        usable_stock=3200,
        scenario_date=data.scenario_date,
        until_day=7,
    )
    assert (len(answer.order_ids), answer.units_needed, answer.fully_covered) == (10, 3520, True)
    assert answer.units_short == 0


def test_an_order_that_does_not_fit_is_skipped_whole_not_split() -> None:
    data = mc17()
    answer = protect_top_customers(
        orders=data.orders,
        per_unit=qty_per_unit(bom(), COMPONENT),
        reservations=[],
        usable_stock=500,
        scenario_date=data.scenario_date,
        until_day=7,
    )
    # CO-00022 (374) fits, CO-00244 (409) does not with 126 left: skipped, not split.
    assert answer.covered_order_ids[0] == "CO-00022"
    assert "CO-00244" in answer.uncovered_order_ids
