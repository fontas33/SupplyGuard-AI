"""Where the restart cases (EV-0086..0091) stop the app. Owner: Workflow.

One implementation for two callers: scripts/restart_demo.py passes a die() that is a real
kill -9 (no cleanup, nothing kept in memory), app/graph/eval_adapter.py one that raises an
exception (the eval harness must survive the kill to score the case). Tool wrappers, not graph
code: the graph does not know it is being killed.

    approval_pending   the card is shown, the app stops (no wrapper: the caller stops)
    after_graph_query  inside investigate, right after the upstream query (GraphTools)
    before_execute     both approved, before the first write (ProcurementTools.execute)
    inside_execute     after the procurement system stored the first write, before the checkpoint
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import date
from typing import TYPE_CHECKING, NoReturn

from app.contracts import (
    ActionResult,
    BomLine,
    CustomerOrderRow,
    GraphTools,
    InventoryRow,
    ProcurementAction,
    ProcurementTools,
    ProductionScheduleRow,
    PurchaseOrderRow,
    ShipmentUpdateRow,
    SupplierOffer,
    SupplierRow,
)

if TYPE_CHECKING:
    from app.adapters.tools import ToolBundle

KILL_POINTS = ("approval_pending", "after_graph_query", "before_execute", "inside_execute")
Die = Callable[[], NoReturn]
OnWrite = Callable[[str], None]  # idempotency_key of the write that the procurement system stored


class KillAfterGraphQuery:
    """GraphTools that dies right after the upstream query (inside investigate)."""

    def __init__(self, inner: GraphTools, die: Die) -> None:
        self.inner, self.die = inner, die

    def products_using(self, component_id: str) -> list[str]:
        return self.inner.products_using(component_id=component_id)

    def bom_lines(self, component_id: str) -> list[BomLine]:
        return self.inner.bom_lines(component_id=component_id)

    def upstream_of(self, supplier_ids: list[str]) -> dict[str, str | None]:
        self.inner.upstream_of(supplier_ids=supplier_ids)
        self.die()


class KillInExecute:
    """ProcurementTools with the same reads, that dies before the first write (after=False) or
    right after the procurement system stored it (after=True). on_write: told the key of that
    stored write just before the kill (the script prints it; the eval passes nothing)."""

    def __init__(
        self, inner: ProcurementTools, *, after: bool, die: Die, on_write: OnWrite | None = None
    ) -> None:
        self.inner, self.after, self.die, self.on_write = inner, after, die, on_write

    def get_inventory(self, component_id: str) -> list[InventoryRow]:
        return self.inner.get_inventory(component_id=component_id)

    def get_open_purchase_orders(
        self, *, component_id: str | None = None, supplier_id: str | None = None
    ) -> list[PurchaseOrderRow]:
        return self.inner.get_open_purchase_orders(
            component_id=component_id, supplier_id=supplier_id
        )

    def get_supplier(self, supplier_id: str) -> SupplierRow | None:
        return self.inner.get_supplier(supplier_id=supplier_id)

    def get_supplier_catalog(self, component_id: str) -> list[SupplierOffer]:
        return self.inner.get_supplier_catalog(component_id=component_id)

    def get_customer_orders(self, product_id: str, due_before: date) -> list[CustomerOrderRow]:
        return self.inner.get_customer_orders(product_id=product_id, due_before=due_before)

    def get_production_schedule(self, product_id: str) -> list[ProductionScheduleRow]:
        return self.inner.get_production_schedule(product_id=product_id)

    def get_shipment_updates(self, po_id: str) -> list[ShipmentUpdateRow]:
        return self.inner.get_shipment_updates(po_id=po_id)

    def execute(
        self,
        action: ProcurementAction,
        *,
        approval_id: str,
        idempotency_key: str,
        approved_by: list[str],
    ) -> ActionResult:
        if not self.after:
            self.die()
        self.inner.execute(
            action,
            approval_id=approval_id,
            idempotency_key=idempotency_key,
            approved_by=approved_by,
        )
        if self.on_write is not None:
            self.on_write(idempotency_key)
        self.die()


def with_kill(
    tools: ToolBundle, kill_at: str, die: Die, *, on_write: OnWrite | None = None
) -> ToolBundle:
    """The bundle that dies at kill_at. approval_pending needs no wrapper: the caller stops.
    on_write: see KillInExecute (inside_execute only)."""
    if kill_at not in KILL_POINTS:
        raise ValueError(f"unknown kill point {kill_at!r}; hint: one of {KILL_POINTS}")
    if kill_at == "after_graph_query":
        return replace(tools, graph=KillAfterGraphQuery(tools.graph, die))
    if kill_at in ("before_execute", "inside_execute"):
        killer = KillInExecute(
            tools.procurement, after=kill_at == "inside_execute", die=die, on_write=on_write
        )
        return replace(tools, procurement=killer)
    return tools
