"""'Request change' on the approval card: apply ONE PlanChange to the plan. Owner: Workflow.

Pure (no I/O). The graph then runs the challenge again and builds a NEW card: new payload_hash,
approvals back to zero. The new action is built with model_validate, so every validator of the
action runs again; model_copy(update=...) would skip them (a qty of 0 would pass).
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import TypeAdapter, ValidationError

from app.contracts import (
    CreatePO,
    ExpeditePO,
    PlanChange,
    ProcurementAction,
    ScheduleChange,
    StockTransfer,
)

# Which PlanChange field fits which action (procurement_system_operations.json fields).
FIELDS_BY_ACTION: dict[type[ProcurementAction], frozenset[str]] = {
    CreatePO: frozenset({"supplier_id", "qty", "unit_price_eur", "requested_delivery_date"}),
    ExpeditePO: frozenset({"fee_pct"}),
    StockTransfer: frozenset({"qty"}),
    ScheduleChange: frozenset(),
}

_ACTION: TypeAdapter[ProcurementAction] = TypeAdapter(ProcurementAction)


class PlanChangeError(ValueError):
    """A change that does not fit the plan. The message goes on the card as its error."""

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message if hint is None else f"{message} Hint: {hint}")
        self.hint = hint


def apply_change(
    actions: Sequence[ProcurementAction], change: PlanChange
) -> list[ProcurementAction]:
    """A new list of actions with ONE action changed. The input list is not touched.

    Errors (PlanChangeError): index outside the plan, a field that does not fit the action
    (fee_pct on a purchase order), or a value the action's own validators refuse.
    """
    if change.action_index >= len(actions):
        raise PlanChangeError(
            f"action_index {change.action_index} is outside the plan ({len(actions)} actions)",
            hint=f"pick an index from 0 to {len(actions) - 1}",
        )
    target = actions[change.action_index]
    fields = change.changed_fields()
    allowed = FIELDS_BY_ACTION[type(target)]
    wrong = sorted(set(fields) - allowed)
    if wrong:
        raise PlanChangeError(
            f"{', '.join(wrong)} cannot change on action {change.action_index} ({target.op})",
            hint=f"{target.op} accepts {', '.join(sorted(allowed)) or 'no change'}",
        )
    try:
        changed = _ACTION.validate_python({**target.model_dump(), **fields})
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or 'action'}: {e['msg']}" for e in exc.errors()
        )
        raise PlanChangeError(
            f"the changed {target.op} is not valid: {problems}",
            hint="send a value the action accepts",
        ) from exc
    new = list(actions)
    new[change.action_index] = changed
    return new
