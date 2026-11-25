"""Step 1 of S1: the impact numbers of golden_scenario.json, from the real CSVs (no LLM)."""

from __future__ import annotations

from datetime import date

import pytest
from markers import needs_support_data

from app.contracts import InventoryRow
from app.domain.calc import (
    FACTORY_WAREHOUSE,
    Arrival,
    CalcError,
    affected_products,
    at_risk_orders,
    build_impact,
    day_number,
    days_of_cover,
    first_stockout_day,
    orders_in_shortage_window,
    stock_totals,
    uncovered_units,
    usable_by_location,
)
from app.fakes import SUPPORT_DATA, FakeGraph, read_csv
from domain.mc17_data import COMPONENT, bom, golden, mc17

pytestmark = needs_support_data


# --- days -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("day", "expected"),
    [(date(2026, 10, 19), 0), (date(2026, 10, 26), 7), (date(2026, 11, 7), 19)],
)
def test_day_numbers_from_the_scenario_date(day: date, expected: int) -> None:
    assert day_number(day, mc17().scenario_date) == expected


def test_atlas_dates_come_from_the_po_and_the_shipment_update() -> None:
    data = mc17()
    assert data.original_arrival == date(2026, 10, 26)
    assert data.delayed_arrival == date(2026, 11, 7)
    assert data.delayed_day == 19
    assert (data.delayed_arrival - data.original_arrival).days == golden()["gap_days"] == 12


# --- stock ------------------------------------------------------------------------------------


def test_stock_totals_match_golden() -> None:
    totals = stock_totals(mc17().inventory, COMPONENT)
    assert (totals.on_hand, totals.reserved, totals.quarantined, totals.usable) == (
        5200,
        1400,
        600,
        3200,
    )


def test_usable_by_location_matches_golden() -> None:
    usable = usable_by_location(mc17().inventory, COMPONENT)
    assert usable == golden()["usable_by_location"]
    assert usable == {"W-STU": 1300, "W-KAT": 600, "W-LYO": 500, "W-HUB": 800}


def test_component_filter_is_exact_equality() -> None:
    inventory = mc17().inventory
    # Guard: the trap is in the data. MC-170..MC-179 start with "MC-17".
    lookalikes = {r.component_id for r in inventory if r.component_id.startswith("MC-17")}
    assert len(lookalikes - {"MC-17"}) >= 5
    prefix_total = sum(r.usable for r in inventory if r.component_id.startswith("MC-17"))
    assert prefix_total != 3200  # a startswith filter would give a wrong number
    assert stock_totals(inventory, COMPONENT).usable == 3200
    graph = FakeGraph()
    wide = [line for c in sorted(lookalikes) for line in graph.bom_lines(c)]
    assert affected_products(wide, COMPONENT) == golden()["affected_products"]


def test_an_inconsistent_inventory_row_fails_loudly() -> None:
    row = InventoryRow(
        component_id="MC-17",
        location_id="W-KAT",
        on_hand=1500,
        reserved=300,
        quarantined=600,
        usable=1200,  # quarantine forgotten: should be 600
        last_counted_date=date(2026, 10, 16),
    )
    with pytest.raises(CalcError, match="usable 1200"):
        stock_totals([row], "MC-17")


# --- demand and cover -------------------------------------------------------------------------


def test_factory_warehouse_map_matches_locations_csv() -> None:
    rows = read_csv(SUPPORT_DATA, "structured/locations.csv")
    from_csv = {r["factory_id"]: r["location_id"] for r in rows if r["factory_id"]}
    assert dict(FACTORY_WAREHOUSE) == from_csv


def test_daily_demand_comes_from_schedule_and_bom() -> None:
    data = mc17()
    assert data.demand == golden()["daily_demand_per_factory"] == {"F1": 150, "F2": 150, "F3": 150}
    assert sum(data.demand.values()) == golden()["daily_mc17_demand"] == 450


def test_days_of_cover_at_own_plant() -> None:
    data = mc17()
    cover = days_of_cover(data.usable, data.demand)
    assert cover == {"W-STU": 8.7, "W-KAT": 4.0, "W-LYO": 3.3}
    assert "W-HUB" not in cover  # the hub has no plant: it is the transfer source


def test_first_stockout_day_pooled() -> None:
    assert first_stockout_day(3200, 450) == golden()["first_stockout_day_without_action"] == 7
    assert 3200 - 7 * 450 == golden()["stock_at_original_arrival"] == 50


@pytest.mark.parametrize("bad", [0, -450, True])
def test_demand_must_be_a_positive_int(bad: int) -> None:
    with pytest.raises(CalcError, match="daily_demand"):
        first_stockout_day(3200, bad)


# --- uncovered units --------------------------------------------------------------------------


def test_uncovered_units_baseline_is_5350() -> None:
    assert uncovered_units(3200, 450, 19) == golden()["expected_shortfall_units"] == 5350
    assert 450 * 19 - 3200 == 5350  # the one-line formula of the defense


def test_planned_arrivals_reduce_the_shortfall_day_by_day() -> None:
    expedite = Arrival(day=7, qty=1500, source="PO-2026-9002 expedited")
    cordillera = Arrival(day=9, qty=3000, source="S004")
    delta = Arrival(day=8, qty=850, source="S005")
    assert uncovered_units(3200, 450, 19, [expedite, cordillera]) == 850  # plan 1
    assert uncovered_units(3200, 450, 19, [expedite, cordillera, delta]) == 0  # plan 2


def test_an_arrival_after_the_delayed_supplier_covers_nothing() -> None:
    helios = Arrival(day=21, qty=1500, source="S002")
    assert uncovered_units(3200, 450, 19, [helios]) == 5350


def test_no_shortfall_when_stock_lasts() -> None:
    assert uncovered_units(10_000, 450, 19) == 0


# --- products and orders ----------------------------------------------------------------------


def test_affected_products_from_the_bom_match_the_graph() -> None:
    products = affected_products(bom(), COMPONENT)
    assert products == golden()["affected_products"]
    assert products == mc17().products  # ERP BOM and Neo4j graph agree


def test_at_risk_orders_are_the_77_of_the_baseline() -> None:
    data = mc17()
    risky = at_risk_orders(data.orders, data.products, data.scenario_date)
    assert len(risky) == golden()["open_orders_due_within_60d_on_affected_products"] == 77
    assert all(o.status == "open" for o in risky)


def test_at_risk_window_is_inclusive() -> None:
    data = mc17()
    # Guard: orders exactly on day 60 exist, so < instead of <= would change the count.
    last_day = [o for o in data.orders if day_number(o.due_date, data.scenario_date) == 60]
    assert any(o.status == "open" for o in last_day)
    assert len(at_risk_orders(data.orders, data.products, data.scenario_date, 59)) < 77


def test_each_order_counted_once_even_if_fetched_twice() -> None:
    data = mc17()
    twice = [*data.orders, *data.orders]
    assert len(at_risk_orders(twice, data.products, data.scenario_date)) == 77


def test_orders_in_the_shortage_window() -> None:
    data = mc17()
    risky = at_risk_orders(data.orders, data.products, data.scenario_date)
    window = orders_in_shortage_window(risky, data.scenario_date, 7, 19)
    assert len(window) == 36
    assert all(date(2026, 10, 26) <= o.due_date <= date(2026, 11, 7) for o in window)


# --- the whole Impact -------------------------------------------------------------------------


def test_build_impact_gives_every_golden_number() -> None:
    data = mc17()
    impact = build_impact(
        component_id=COMPONENT,
        inventory=data.inventory,
        demand_by_factory=data.demand,
        products=data.products,
        orders=data.orders,
        scenario_date=data.scenario_date,
        original_arrival=data.original_arrival,
        delayed_arrival=data.delayed_arrival,
    )
    gold = golden()
    assert (impact.on_hand, impact.reserved, impact.quarantined, impact.usable) == (
        5200,
        1400,
        600,
        3200,
    )
    assert impact.daily_demand == 450
    assert impact.days_of_cover == {"W-STU": 8.7, "W-KAT": 4.0, "W-LYO": 3.3}
    assert impact.first_stockout_day == 7
    assert impact.uncovered_units == gold["expected_shortfall_units"] == 5350
    assert impact.affected_products == gold["affected_products"]
    assert len(impact.at_risk_order_ids) == 77
    assert impact.at_risk_order_ids == sorted(impact.at_risk_order_ids)
    assert len(impact.shortage_window_order_ids) == 36
    assert set(impact.shortage_window_order_ids) <= set(impact.at_risk_order_ids)


def test_sensitivity_on_the_16_day_email_ev_0100() -> None:
    # The formal notice (12 d) wins by source precedence; the e-mail (16 d) is a sensitivity.
    assert uncovered_units(3200, 450, 7 + 16) == 450 * 23 - 3200 == 7150
