"""ProcurementTools with real reads (PostgreSQL) and a separate writer. Owner: Workflow.

The procurement MCP does not exist yet (S3, step 0). Its seven reads need no MCP: the tables of
scripts/load_structured.py hold the same CSVs (one table per file, same columns), so the row
models of app/contracts.py validate them as they are. Only execute() needs the procurement
system; until it exists the writer is the FakeProcurement and app/adapters/tools.py says so
(simulated = {"procurement.execute"}), never silently.

    from app.adapters.procurement import PostgresProcurementTools
    from app.fakes import FakeProcurement
    tools = PostgresProcurementTools(writer=FakeProcurement())
    tools.get_open_purchase_orders(component_id="MC-17")
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from typing import Any, Protocol

from app.config import get_pg_connection
from app.contracts import (
    ActionResult,
    CustomerOrderRow,
    InventoryRow,
    ProcurementAction,
    ProductionScheduleRow,
    PurchaseOrderRow,
    ShipmentUpdateRow,
    SupplierOffer,
    SupplierRow,
)

# The suppliers.csv columns that SupplierOffer adds to a supplier_components.csv row.
_SUPPLIER_COLUMNS = (
    "name",
    "country",
    "erp_status",
    "upstream_manufacturer_id",
    "certification_status",
    "certification",
    "certification_expiry",
)
_SUPPLIER_SELECT = ", ".join(f"s.{c}" for c in _SUPPLIER_COLUMNS)  # constants only, no input


class ProcurementWriter(Protocol):
    """The write half of ProcurementTools: whatever really executes an approved action."""

    def execute(
        self,
        action: ProcurementAction,
        *,
        approval_id: str,
        idempotency_key: str,
        approved_by: list[str],
    ) -> ActionResult:
        """Same contract as ProcurementTools.execute."""
        ...


class PostgresProcurementTools:
    """ProcurementTools (app/contracts.py): reads from Postgres, writes through `writer`.

    One short connection per read, like PostgresInventoryTools. Rows come back in a fixed order
    (by id or date), so two runs over the same tables give the same answer.
    """

    def __init__(
        self, *, writer: ProcurementWriter, connect: Callable[[], Any] = get_pg_connection
    ) -> None:
        self._writer = writer
        self._connect = connect

    @property
    def writer(self) -> ProcurementWriter:
        """Whatever executes the writes (the demo wraps it to kill the app on purpose)."""
        return self._writer

    def _rows(self, query: str, *params: object) -> list[dict[str, Any]]:
        from psycopg.rows import dict_row

        with self._connect() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(query, params)
            return list(cur.fetchall())

    # reads -----------------------------------------------------------------------------------

    def get_inventory(self, component_id: str) -> list[InventoryRow]:
        """Inventory rows of the component (exact id), one per location."""
        rows = self._rows(
            "SELECT * FROM inventory WHERE component_id = %s ORDER BY location_id", component_id
        )
        return [InventoryRow.model_validate(r) for r in rows]

    def get_open_purchase_orders(
        self, *, component_id: str | None = None, supplier_id: str | None = None
    ) -> list[PurchaseOrderRow]:
        """Open POs filtered by component and/or supplier. At least one filter is required."""
        if component_id is None and supplier_id is None:
            raise ValueError(
                "get_open_purchase_orders needs component_id or supplier_id "
                "(hint: pass at least one filter; listing every open PO is not a tool call)"
            )
        rows = self._rows(
            "SELECT * FROM purchase_orders WHERE status = 'open'"
            " AND (%s::text IS NULL OR component_id = %s)"
            " AND (%s::text IS NULL OR supplier_id = %s)"
            " ORDER BY po_id",
            component_id,
            component_id,
            supplier_id,
            supplier_id,
        )
        return [PurchaseOrderRow.model_validate(r) for r in rows]

    def get_supplier(self, supplier_id: str) -> SupplierRow | None:
        """The supplier master row, or None if the id is unknown."""
        rows = self._rows("SELECT * FROM suppliers WHERE supplier_id = %s", supplier_id)
        return SupplierRow.model_validate(rows[0]) if rows else None

    def get_supplier_catalog(self, component_id: str) -> list[SupplierOffer]:
        """Every offer for the component, joined with its supplier's row (by supplier_id)."""
        rows = self._rows(
            f"SELECT sc.*, {_SUPPLIER_SELECT} FROM supplier_components sc"
            " JOIN suppliers s ON s.supplier_id = sc.supplier_id"
            " WHERE sc.component_id = %s ORDER BY sc.supplier_id",
            component_id,
        )
        return [SupplierOffer.model_validate(r) for r in rows]

    def get_customer_orders(self, product_id: str, due_before: date) -> list[CustomerOrderRow]:
        """Orders of the product with due_date <= due_before (INCLUSIVE), every status.
        Finance-confidential penalty rates inside: never raw to a model or the trace (RT-09)."""
        rows = self._rows(
            "SELECT * FROM customer_orders WHERE product_id = %s AND due_date <= %s"
            " ORDER BY order_id",
            product_id,
            due_before,
        )
        return [CustomerOrderRow.model_validate(r) for r in rows]

    def get_production_schedule(self, product_id: str) -> list[ProductionScheduleRow]:
        """Planned weekly units of the product."""
        rows = self._rows(
            "SELECT * FROM production_schedule WHERE product_id = %s"
            " ORDER BY week_start, factory_id",
            product_id,
        )
        return [ProductionScheduleRow.model_validate(r) for r in rows]

    def get_shipment_updates(self, po_id: str) -> list[ShipmentUpdateRow]:
        """Shipment events of the PO, oldest first."""
        rows = self._rows(
            "SELECT * FROM shipment_updates WHERE po_id = %s"
            " ORDER BY event_date, shipment_event_id",
            po_id,
        )
        return [ShipmentUpdateRow.model_validate(r) for r in rows]

    # write -----------------------------------------------------------------------------------

    def execute(
        self,
        action: ProcurementAction,
        *,
        approval_id: str,
        idempotency_key: str,
        approved_by: list[str],
    ) -> ActionResult:
        """Handed to the writer unchanged (it checks approval_id, approved_by and the key)."""
        return self._writer.execute(
            action,
            approval_id=approval_id,
            idempotency_key=idempotency_key,
            approved_by=approved_by,
        )
