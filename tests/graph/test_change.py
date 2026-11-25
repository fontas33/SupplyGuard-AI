"""apply_change: one PlanChange on the plan, each field only on the action it fits (PRO-03)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.contracts import (
    CreatePO,
    ExpeditePO,
    PlanChange,
    ProcurementAction,
    ScheduleChange,
    StockTransfer,
    payload_hash,
)
from app.graph.change import PlanChangeError, apply_change

PLAN: list[ProcurementAction] = [
    StockTransfer(component_id="MC-17", from_location="W-HUB", to_location="W-KAT", qty=350),
    ExpeditePO(po_id="PO-2026-9002", days_gain=7, fee_pct=Decimal("6")),
    CreatePO(
        supplier_id="S004",
        component_id="MC-17",
        qty=3000,
        unit_price_eur=Decimal("9.80"),
        requested_delivery_date=date(2026, 10, 28),
    ),
    ScheduleChange(product_id="P012", week_start=date(2026, 10, 19), planned_units=100),
]


@pytest.mark.parametrize(
    ("index", "fields", "expected"),
    [
        (2, {"qty": 2500}, {"qty": 2500}),
        (2, {"supplier_id": "S005"}, {"supplier_id": "S005"}),
        (2, {"unit_price_eur": "9.5"}, {"unit_price_eur": Decimal("9.50")}),
        (
            2,
            {"requested_delivery_date": "2026-10-30"},
            {"requested_delivery_date": date(2026, 10, 30)},
        ),
        (1, {"fee_pct": "10"}, {"fee_pct": Decimal("10.00")}),
        (0, {"qty": 300}, {"qty": 300}),
    ],
)
def test_a_field_changes_only_its_action(
    index: int, fields: dict[str, object], expected: dict[str, object]
) -> None:
    new = apply_change(PLAN, PlanChange.model_validate({"action_index": index, **fields}))
    for name, value in expected.items():
        assert getattr(new[index], name) == value
    assert [a for i, a in enumerate(new) if i != index] == [
        a for i, a in enumerate(PLAN) if i != index
    ]
    assert PLAN[index] != new[index]  # the input plan is not touched
    assert payload_hash(case_id="C1", actions=new) != payload_hash(case_id="C1", actions=PLAN)


@pytest.mark.parametrize(
    ("index", "fields", "wrong"),
    [
        (2, {"fee_pct": "10"}, "fee_pct"),  # fee only on an expedite
        (1, {"qty": 10}, "qty"),  # an expedite has no qty
        (1, {"requested_delivery_date": "2026-10-30"}, "requested_delivery_date"),
        (0, {"supplier_id": "S005"}, "supplier_id"),
        (0, {"unit_price_eur": "1"}, "unit_price_eur"),
        (3, {"qty": 5}, "qty"),  # a schedule change has planned_units, not qty
    ],
)
def test_a_field_on_the_wrong_action_is_refused(
    index: int, fields: dict[str, object], wrong: str
) -> None:
    with pytest.raises(PlanChangeError, match=wrong):
        apply_change(PLAN, PlanChange.model_validate({"action_index": index, **fields}))


def test_an_index_outside_the_plan_is_refused() -> None:
    with pytest.raises(PlanChangeError, match="outside the plan") as error:
        apply_change(PLAN, PlanChange(action_index=4, qty=1))
    assert error.value.hint == "pick an index from 0 to 3"


def test_the_new_action_runs_its_validators() -> None:
    # model_copy(update=...) would accept qty=0; apply_change builds with model_validate.
    purchase = PLAN[2]
    assert isinstance(purchase, CreatePO)
    assert purchase.model_copy(update={"qty": 0}).qty == 0  # why model_copy is not enough
    bad = PlanChange.model_construct(action_index=2, qty=0)  # skips PlanChange's own check
    with pytest.raises(PlanChangeError, match="qty"):
        apply_change(PLAN, bad)


def test_plan_change_needs_a_field_and_valid_conditions() -> None:
    with pytest.raises(ValidationError, match="changes nothing"):
        PlanChange(action_index=0)
    with pytest.raises(ValidationError):
        PlanChange(action_index=1, fee_pct=Decimal("101"))  # Percent: 0..100
    change = PlanChange(action_index=1, fee_pct=Decimal("10"))
    assert change.changed_fields() == {"fee_pct": Decimal("10.00")}
