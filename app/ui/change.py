"""'Request change' on the approval card: which fields each action allows and how to read a value.

Pure functions, no Chainlit. The graph's apply_change checks the change again against the action
and revalidates the plan, so a wrong combination comes back as card.error, never as a silent edit.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal, InvalidOperation

from pydantic import ValidationError

from app.contracts import PlanChange, ProcurementAction

FIELD_LABELS = {
    "supplier_id": "Supplier",
    "qty": "Quantity",
    "unit_price_eur": "Unit price (EUR)",
    "requested_delivery_date": "Delivery date (YYYY-MM-DD)",
    "fee_pct": "Expedite fee (%)",
}
FIELDS_BY_OP = {
    "create_purchase_order": ("supplier_id", "qty", "unit_price_eur", "requested_delivery_date"),
    "expedite_purchase_order": ("fee_pct",),
    "request_stock_transfer": ("qty",),
}


def editable_fields(action: ProcurementAction) -> tuple[str, ...]:
    """The fields the user may change on this action (none for a schedule change)."""
    return FIELDS_BY_OP.get(action.op, ())


def action_label(index: int, action: ProcurementAction) -> str:
    return f"{index + 1}. {action.op.replace('_', ' ')}"


def parse_change(action_index: int, field: str, raw: str) -> PlanChange:
    """Turn the user's text into a PlanChange; ValueError carries a message to show."""
    text = raw.strip()
    if not text:
        raise ValueError("Enter a value.")
    try:
        value: object
        if field == "qty":
            value = int(text)
        elif field in {"unit_price_eur", "fee_pct"}:
            value = Decimal(text)
        elif field == "requested_delivery_date":
            value = date.fromisoformat(text)
        elif field == "supplier_id":
            value = text
        else:
            raise ValueError(f"Unknown field: {field}")
        return PlanChange(action_index=action_index, **{field: value})
    except (ValueError, InvalidOperation) as exc:
        if isinstance(exc, ValidationError):
            raise ValueError(f"{FIELD_LABELS[field]}: that value is not allowed.") from exc
        raise ValueError(
            f"{FIELD_LABELS.get(field, field)}: '{text}' is not a valid value."
        ) from exc
