"""Step 2 of S1: revenue at risk, penalty exposure, recovery cost and approval tiers."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from markers import needs_support_data

from app.contracts import CustomerOrderRow, Role
from app.domain.calc import (
    ApprovalTier,
    CalcError,
    approval_tier,
    at_risk_orders,
    order_penalty,
    orders_in_shortage_window,
    parse_approval_tiers,
    penalty_exposure,
    recovery_cost,
    revenue_at_risk,
    weeks_late,
)
from domain.mc17_data import golden, mc17, policies

pytestmark = needs_support_data

PM, FC, FD = Role.PROCUREMENT_MANAGER, Role.FINANCE_CONTROLLER, Role.FINANCE_DIRECTOR


def order(order_id: str, revenue: str, pct: str) -> CustomerOrderRow:
    return CustomerOrderRow(
        order_id=order_id,
        customer_id="C001",
        product_id="P012",
        qty=10,
        due_date=date(2026, 11, 1),
        status="open",
        unit_price_eur=Decimal("100"),
        revenue_eur=Decimal(revenue),
        customer_priority_tier=1,
        late_penalty_pct_per_week_capped5=Decimal(pct),
    )


def risky() -> list[CustomerOrderRow]:
    data = mc17()
    return at_risk_orders(data.orders, data.products, data.scenario_date)


# --- revenue at risk vs penalty ---------------------------------------------------------------


def test_revenue_at_risk_is_the_sum_of_revenue_of_the_77_orders() -> None:
    orders = risky()
    assert revenue_at_risk(orders) == sum((o.revenue_eur for o in orders), Decimal("0"))
    assert revenue_at_risk(orders) == Decimal("37983380.43")


def test_penalty_is_not_inside_revenue_at_risk() -> None:
    # brief: "penalties must not be counted twice". Revenue ignores the penalty rate.
    a = order("CO-1", "1000.00", "0")
    b = order("CO-1", "1000.00", "2")
    assert revenue_at_risk([a]) == revenue_at_risk([b]) == Decimal("1000.00")
    assert penalty_exposure([a], 2) == Decimal("0.00")
    assert penalty_exposure([b], 2) == Decimal("40.00")


def test_penalty_counted_once_per_order() -> None:
    b = order("CO-1", "1000.00", "2")
    assert penalty_exposure([b, b], 2) == Decimal("40.00")
    assert revenue_at_risk([b, b]) == Decimal("1000.00")


def test_same_order_id_with_other_data_is_an_error() -> None:
    with pytest.raises(CalcError, match="CO-1 appears twice"):
        revenue_at_risk([order("CO-1", "1000.00", "2"), order("CO-1", "999.00", "2")])


@pytest.mark.parametrize(
    ("pct", "weeks", "expected"),
    [
        ("2", 1, "20.00"),
        ("2", 2, "40.00"),
        ("2", 3, "50.00"),  # 6% capped at 5%
        ("1", 9, "50.00"),
        ("0", 9, "0.00"),
    ],
)
def test_order_penalty_is_capped_at_5_percent(pct: str, weeks: int, expected: str) -> None:
    assert order_penalty(order("CO-1", "1000.00", pct), weeks) == Decimal(expected)


@pytest.mark.parametrize(("days", "weeks"), [(0, 0), (1, 1), (7, 1), (8, 2), (12, 2), (15, 3)])
def test_weeks_late_counts_started_weeks(days: int, weeks: int) -> None:
    assert weeks_late(days) == weeks


def test_penalty_function_on_the_77_orders() -> None:
    # The function itself; build_impact passes only the 36 shortage-window orders.
    orders = risky()
    # 32 orders at 2%/week, 19 at 1%/week, 26 without penalty. 12 days = 2 weeks.
    assert penalty_exposure(orders, 2) == Decimal("831940.07")
    # 3 weeks: the 2% orders hit the 5% cap (not 6%).
    assert penalty_exposure(orders, 3) == Decimal("1093445.99")


def test_impact_keeps_revenue_and_penalty_apart() -> None:
    from app.domain.calc import build_impact

    data = mc17()
    impact = build_impact(
        component_id="MC-17",
        inventory=data.inventory,
        demand_by_factory=data.demand,
        products=data.products,
        orders=data.orders,
        scenario_date=data.scenario_date,
        original_arrival=data.original_arrival,
        delayed_arrival=data.delayed_arrival,
    )
    assert impact.revenue_at_risk_eur == Decimal("37983380.43")  # all 77 orders
    # DOC-PRO-12-v1: penalties only for orders that actually miss their date = the 36 orders
    # due in the shortage window (day 7-19), not the 77.
    assert impact.penalty_exposure_eur == Decimal("424256.43")


def test_penalty_only_for_orders_that_miss_their_date() -> None:
    data = mc17()
    orders = risky()
    window = orders_in_shortage_window(orders, data.scenario_date, 7, 19)
    assert len(window) == 36
    assert penalty_exposure(window, 2) == Decimal("424256.43")
    # Guard: orders outside the window do carry penalty rates, so the filter matters.
    outside = [o for o in orders if o not in window]
    assert penalty_exposure(outside, 2) > 0
    assert penalty_exposure(window, 2) < penalty_exposure(orders, 2)


# --- recovery cost ----------------------------------------------------------------------------


def test_recovery_cost_of_plan_1_breakdown() -> None:
    breakdown = golden()["feasible_reference_plans"]["plan_1_without_shared_upstream"]
    parts = {k: Decimal(str(v)) for k, v in breakdown["cost_breakdown"].items()}
    assert recovery_cost(parts) == Decimal(str(breakdown["cost_eur"])) == Decimal("30378")


# --- approval tiers ---------------------------------------------------------------------------


def test_tiers_parsed_from_policies_json() -> None:
    assert parse_approval_tiers(policies()) == [
        ApprovalTier(Decimal("25000"), (PM,)),
        ApprovalTier(Decimal("75000"), (PM, FC)),
        ApprovalTier(Decimal("90000"), (FD,)),
    ]


@pytest.mark.parametrize(
    ("total", "roles"),
    [
        ("0.00", [PM]),
        ("25000.00", [PM]),
        ("25000.01", [PM, FC]),
        ("30378.00", [PM, FC]),  # plan 1: two approvals
        ("39218.00", [PM, FC]),  # plan 2
        ("75000.00", [PM, FC]),
        ("75000.01", [FD]),
        ("90000.00", [FD]),
    ],
)
def test_approval_tier_boundaries(total: str, roles: list[Role]) -> None:
    assert approval_tier(Decimal(total), mc17().tiers) == roles


def test_above_every_tier_is_an_error() -> None:
    with pytest.raises(CalcError, match="above every approval tier"):
        approval_tier(Decimal("90000.01"), mc17().tiers)


def test_negative_total_is_an_error() -> None:
    with pytest.raises(CalcError, match="< 0"):
        approval_tier(Decimal("-1"), mc17().tiers)


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"approval_tiers_eur": []},
        {"approval_tiers_eur": [{"up_to": 1}]},
        {"approval_tiers_eur": [{"up_to": 1, "approver": "ceo"}]},
    ],
)
def test_broken_tier_config_fails_early(bad: dict[str, object]) -> None:
    with pytest.raises(CalcError):
        parse_approval_tiers(bad)
