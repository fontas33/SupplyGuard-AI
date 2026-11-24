"""
InventoryTools on PostgreSQL. Owner: Knowledge.

Reads the tables of scripts/load_structured.py (one per structured CSV, same columns), the
parts the procurement MCP does not expose: supplier names, quarantine lots, reservations.

    from app.knowledge.inventory_tools import PostgresInventoryTools
    tools = PostgresInventoryTools()
    tools.resolve_supplier("Atlas")        # 2 candidates -> the graph asks which one
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from app.config import get_pg_connection
from app.contracts import QuarantineLotRow, ReservationRow, SupplierCandidate, match_suppliers


class PostgresInventoryTools:
    """InventoryTools (app/contracts.py). One short connection per call."""

    def __init__(self, connect: Callable[[], Any] = get_pg_connection) -> None:
        self._connect = connect

    def _rows(self, query: str, *params: str) -> list[dict[str, Any]]:
        from psycopg.rows import dict_row

        with self._connect() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(query, params)
            return list(cur.fetchall())

    def resolve_supplier(self, text: str) -> list[SupplierCandidate]:
        """0, 1 or many candidates. The matching itself is the shared rule (match_suppliers)."""
        rows = self._rows("SELECT supplier_id, name FROM suppliers")
        return match_suppliers(text, [SupplierCandidate.model_validate(r) for r in rows])

    def get_quarantine_lots(self, component_id: str) -> list[QuarantineLotRow]:
        """Quarantined lots of the component (exact id). Quarantined stock is not usable."""
        rows = self._rows(
            "SELECT * FROM quarantine_lots WHERE component_id = %s ORDER BY location_id, lot_id",
            component_id,
        )
        return [QuarantineLotRow.model_validate(r) for r in rows]

    def get_reservations(self, component_id: str) -> list[ReservationRow]:
        """Reserved stock of the component (exact id) and the customer order it is tied to."""
        rows = self._rows(
            "SELECT * FROM reservations WHERE component_id = %s"
            " ORDER BY location_id, customer_order_id",
            component_id,
        )
        return [ReservationRow.model_validate(r) for r in rows]
