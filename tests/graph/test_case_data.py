"""collect_case_data: the graph's reads through the Protocols give the S1 numbers.

Cross-check: tests/domain/mc17_data.py fetches the same inputs its own way (S1); the graph's
function must agree with it, and the FakeBridge card must be the calc's plan 1.
"""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal

import pytest
from domain.mc17_data import mc17_inputs
from markers import needs_support_data

from app.contracts import (
    Approval,
    Role,
    StockTransfer,
    UserContext,
    payload_hash,
)
from app.domain.calc import CalcError
from app.domain.checks import option_findings
from app.domain.options import build_options
from app.fakes import (
    FakeBridge,
    FakeGraph,
    FakeInventory,
    FakeProcurement,
    FakeRiskFeed,
    FakeUpstreamRegions,
    load_users,
    mc17_case,
)
from app.graph.case_data import CaseData, collect_case_data
from app.graph.policies import load_policies

pytestmark = needs_support_data


def collect(**changes: object) -> CaseData:
    case = mc17_case("GOLD-001", "u-pm-01").model_copy(update=changes)
    return collect_case_data(
        case=case,
        procurement=FakeProcurement(),
        inventory=FakeInventory(),
        graph=FakeGraph(),
        risk=FakeRiskFeed(),
        regions=FakeUpstreamRegions(),
        policies=load_policies(),
    )


def test_the_graph_reads_give_the_s1_impact() -> None:
    data = collect()
    impact = data.impact
    assert (impact.usable, impact.daily_demand, impact.first_stockout_day) == (3200, 450, 7)
    assert impact.uncovered_units == 5350
    assert len(impact.at_risk_order_ids) == 77
    assert len(impact.shortage_window_order_ids) == 36
    assert impact.penalty_exposure_eur == Decimal("424256.43")
    assert data.delayed_arrival_day == 19
    assert data.delayed_po.po_id == "PO-2026-9001"


def test_the_graph_inputs_equal_the_s1_inputs() -> None:
    ours, s1 = collect().inputs, mc17_inputs()
    # alerts: the S1 tests pick region TW by hand; the graph finds TW itself (S3 choice B:
    # S001 -> upstream U01 Veltro -> country TW), so the alerts are the same ones.
    assert ours.ctx.risk_region == "TW"
    assert replace(ours, ctx=replace(ours.ctx, risk_region=None)) == s1
    assert ours.ctx.alerts is not None
    assert [(a.region, a.severity) for a in ours.ctx.alerts] == [("TW", "high")]
    assert build_options(ours) == build_options(s1)


def test_without_a_po_id_the_suppliers_earliest_open_po_is_used() -> None:
    assert collect(affected_po=None).delayed_po.po_id == "PO-2026-9001"
    with pytest.raises(CalcError, match="not an open PO"):
        collect(affected_po="PO-NOPE")


def test_tier_1_cover_uses_the_shortage_window_day_7_to_19() -> None:
    data = collect()
    cover = data.tier_1_cover()
    window = set(data.impact.shortage_window_order_ids)
    assert cover.order_ids and set(cover.order_ids) <= window
    assert cover.due_by.isoformat() == "2026-11-07"  # day 19


def test_the_fake_card_is_the_calc_plan_1() -> None:
    users: dict[str, UserContext] = load_users()
    card = FakeBridge().start(users["u-pm-01"], "GOLD-001", "Atlas Components delay on MC-17")
    assert isinstance(card, Approval)
    plan_1 = next(o for o in build_options(mc17_inputs()) if o.option_id == "plan_1")
    assert card.card.payload_hash == payload_hash(case_id="GOLD-001", actions=plan_1.actions)
    split = {a.to_location: a.qty for a in card.card.actions if isinstance(a, StockTransfer)}
    assert split == {"W-KAT": 350, "W-LYO": 450}  # not the old 400/400
    assert card.card.total_cost_eur == Decimal("30378.00")
    assert card.card.required_roles == [Role.PROCUREMENT_MANAGER, Role.FINANCE_CONTROLLER]


def test_ctx_has_usable_stock_for_every_transfer_source() -> None:
    """ChallengeContext.usable is required and fail-closed (PR #6, 957e14d): a transfer from a
    location missing in usable is blocked. The graph must fill it from the real inventory."""
    data = collect()
    assert data.inputs.ctx.usable  # never empty
    assert data.inputs.ctx.usable == {loc: n for loc, n in data.inputs.usable.items()}
    plan_1 = next(o for o in build_options(data.inputs) if o.feasible)
    sources = {a.from_location for a in plan_1.actions if isinstance(a, StockTransfer)}
    assert sources and sources <= set(data.inputs.ctx.usable)
    assert not any(
        c.check == "usable_stock"
        for c in option_findings(plan_1, data.inputs.offers, data.inputs.ctx)
    )
