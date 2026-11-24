"""The two reference plans of golden_scenario.json, as contract actions (shared by the tests)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from app.contracts import CreatePO, ExpeditePO, ProcurementAction, StockTransfer
from app.guardrails.policy import delivery_date

EXPEDITE_9002 = ExpeditePO(po_id="PO-2026-9002", days_gain=7, fee_pct=Decimal("6"))
CORDILLERA_3000 = CreatePO(
    supplier_id="S004",
    component_id="MC-17",
    qty=3000,
    unit_price_eur=Decimal("9.80"),
    requested_delivery_date=date(2026, 10, 28),
)
HUB_TO_KAT = StockTransfer(
    component_id="MC-17", from_location="W-HUB", to_location="W-KAT", qty=400
)
HUB_TO_LYO = StockTransfer(
    component_id="MC-17", from_location="W-HUB", to_location="W-LYO", qty=400
)
DELTA_850 = CreatePO(
    supplier_id="S005",
    component_id="MC-17",
    qty=850,
    unit_price_eur=Decimal("10.40"),
    requested_delivery_date=date(2026, 10, 30),
)

PLAN_1: list[ProcurementAction] = [EXPEDITE_9002, CORDILLERA_3000, HUB_TO_KAT, HUB_TO_LYO]
PLAN_2: list[ProcurementAction] = [*PLAN_1, DELTA_850]


def purchase(supplier_id: str, qty: int, price: str, delivery: date | None = None) -> CreatePO:
    """A CreatePO of MC-17 for the tests; delivery defaults to the earliest (the lead time)."""
    return CreatePO(
        supplier_id=supplier_id,
        component_id="MC-17",
        qty=qty,
        unit_price_eur=Decimal(price),
        requested_delivery_date=delivery or delivery_date(supplier_id, "MC-17"),
    )


def transfer(qty: int, src: str = "W-KAT", dst: str = "W-LYO") -> StockTransfer:
    return StockTransfer.model_validate(
        {"component_id": "MC-17", "from_location": src, "to_location": dst, "qty": qty}
    )
