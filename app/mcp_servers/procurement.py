"""MCP server of the simulated procurement system. Owner: Platform.

The contract is support-data/config/procurement_system_operations.json: 7 read operations
(free) and 4 write operations, each with an approval_id bound to the exact payload and an
idempotency_key. The tool names are EXACTLY the operation names: the agents' middleware
(app/guardrails) blocks the write tools by name.

The state is the PostgreSQL tables of scripts/load_structured.py (seed_state: structured/*.csv):
a write changes them (a new purchase order row, stock moved between locations), so the next read
and the next check see the new state.

Writes run ONE AT A TIME (one advisory lock for all writes): two clicks, two browsers or two
cases can never pass a check together. Before ANY write, in one transaction (all or nothing):
  1. idempotency   a key seen before returns the first result and changes nothing
  2. approval      approval_id = a card stored by the CaseStore; this action is step N of that
                   card; every required role approved (roles checked against users.csv); nobody
                   rejected; the approvers named are the real ones; the case spend fits the cap:
                   max(what OTHER cards of this case already executed, card.committed_eur)
                   + this card's total <= cap (RT-07: the MCP counts, not the card's builder)
  3. requires      the operation's own rules on the CURRENT data (certification valid, expedite
                   allowed, usable stock >= qty). On the FIRST write of a card the whole plan is
                   also tried on the current data (savepoint, rolled back): a plan that cannot
                   finish does not start. Once started, each later step is checked on its own
                   (the data may change in between: then that step is refused, the earlier ones
                   stay done, and the case needs a new plan)
  4. apply + log   the change and its result, in the same transaction as the idempotency row

A refusal (2 or 3) returns success=False and stores nothing: a retry after a fix may succeed.
A call without approval_id / idempotency_key / approved_by is a programming error (ToolError).

    docker compose up -d mcp-procurement                  # http://localhost:8101/mcp
    uv run python -m app.mcp_servers.procurement          # from the laptop (127.0.0.1 only)
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import date
from decimal import Decimal
from functools import cache
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import BaseModel, ValidationError
from starlette.requests import Request
from starlette.responses import JSONResponse

from app.config import get_pg_connection
from app.contracts import (
    ActionResult,
    CreatePO,
    CustomerOrderRow,
    ExpeditePO,
    InventoryRow,
    ProcurementAction,
    ProductionScheduleRow,
    PurchaseOrderRow,
    ScheduleChange,
    ShipmentUpdateRow,
    StockTransfer,
    SupplierOffer,
    SupplierRow,
    certification_valid,
    make_idempotency_key,
    payload_hash,
)
from app.platform.case_store import PostgresCaseStore
from app.platform.mcp_clients import UNAVAILABLE

ROOT = Path(__file__).resolve().parents[2]
HOST = os.getenv("MCP_HOST", "127.0.0.1")  # docker-compose.yml sets 0.0.0.0
PORT = int(os.getenv("MCP_PROCUREMENT_PORT", "8101"))
SEED_HINT = "Hint: load the tables first: docker compose run --rm --build seed"

READ_OPERATIONS = (
    "get_inventory",
    "get_open_purchase_orders",
    "get_supplier",
    "get_supplier_catalog",
    "get_customer_orders",
    "get_production_schedule",
    "get_shipment_updates",
)
WRITE_OPERATIONS = (
    "create_purchase_order",
    "expedite_purchase_order",
    "request_stock_transfer",
    "update_production_schedule",
)

OWN_SCHEMA = """
CREATE TABLE IF NOT EXISTS mcp_executions (
    idempotency_key text PRIMARY KEY,
    op              text NOT NULL,
    approval_id     text NOT NULL,
    approved_by     jsonb NOT NULL,
    action          jsonb NOT NULL,
    result          jsonb NOT NULL,
    executed_at     timestamptz NOT NULL DEFAULT now()
);
CREATE SEQUENCE IF NOT EXISTS mcp_external_id;
"""

mcp = FastMCP(
    "procurement",
    host=HOST,
    port=PORT,
    stateless_http=True,  # every call stands alone: a restart breaks no client
    json_response=True,
)


@cache
def scenario_date() -> date:
    policies = json.loads((ROOT / "support-data" / "config" / "policies.json").read_text("utf-8"))
    return date.fromisoformat(policies["scenario_date"])


@cache
def setup() -> None:
    """Own tables (idempotency log) and the CaseStore tables. Once per process."""
    with get_pg_connection() as conn, conn.transaction():  # lock: see PostgresCaseStore.setup
        conn.execute("SELECT pg_advisory_xact_lock(hashtext('supplyguard-setup'))")
        conn.execute(OWN_SCHEMA)
    PostgresCaseStore().setup()


def postgres_error(exc: Exception, *, connecting: bool) -> ToolError:
    """PostgreSQL could not serve the call: a Retry (marked UNAVAILABLE), never a bug. The text
    says which: not reachable at all, or the call could not finish (connection lost, a
    serialization failure, a lock timeout: psycopg reports all of them as OperationalError).
    Only the type name is shown: the URL carries the password."""
    name = type(exc).__name__
    if connecting:
        return ToolError(
            f"{UNAVAILABLE} PostgreSQL not reachable ({name}). Hint: docker compose up -d postgres"
        )
    return ToolError(
        f"{UNAVAILABLE} PostgreSQL could not complete the call ({name}): nothing was written. "
        "Hint: retry; if it keeps failing, docker compose ps postgres"
    )


@contextmanager
def transaction() -> Iterator[Any]:
    """One connection, one transaction, rows as dicts.

    PostgreSQL down (before or during the call) = ToolError marked UNAVAILABLE: the client
    turns it into McpUnavailable, a Retry for the graph, not a bug. The transaction is rolled
    back, so nothing half-written stays. The URL is never printed: it carries the password.
    """
    from psycopg import OperationalError
    from psycopg.rows import dict_row

    try:
        setup()
        conn = get_pg_connection()
    except OperationalError as exc:
        raise postgres_error(exc, connecting=True) from None
    try:
        with conn, conn.transaction(), conn.cursor(row_factory=dict_row) as cur:
            yield cur
    except OperationalError as exc:  # lost connection, serialization failure, lock
        raise postgres_error(exc, connecting=False) from None


def _query(sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
    from psycopg import errors

    try:
        with transaction() as cur:
            cur.execute(sql, params)
            return list(cur.fetchall())
    except errors.UndefinedTable as exc:
        raise ToolError(
            f"procurement data not loaded ({exc.diag.message_primary}). {SEED_HINT}"
        ) from None


def _models[Row: BaseModel](model: type[Row], rows: list[dict[str, Any]], table: str) -> list[Row]:
    try:
        return [model.model_validate(r) for r in rows]
    except ValidationError as exc:
        raise ToolError(
            f"{table}: a row does not match {model.__name__} ({exc.error_count()} error(s)). "
            "Hint: uv run python scripts/seed.py --only tables --reset"
        ) from None


# --- the 7 read operations ----------------------------------------------------------------------


@mcp.tool()
def get_inventory(component_id: str) -> list[InventoryRow]:
    """Stock of one component per location (exact id: MC-17 is not MC-170).
    usable = on_hand - reserved - quarantined: only usable stock can be used or moved."""
    rows = _query(
        "SELECT * FROM inventory WHERE component_id = %s ORDER BY location_id", (component_id,)
    )
    return _models(InventoryRow, rows, "inventory")


@mcp.tool()
def get_open_purchase_orders(
    component_id: str | None = None, supplier_id: str | None = None
) -> list[PurchaseOrderRow]:
    """Open purchase orders, filtered by component and/or supplier (at least one is required)."""
    if component_id is None and supplier_id is None:
        raise ToolError("get_open_purchase_orders needs component_id or supplier_id")
    rows = _query(
        "SELECT * FROM purchase_orders WHERE status = 'open'"
        " AND (%(c)s::text IS NULL OR component_id = %(c)s)"
        " AND (%(s)s::text IS NULL OR supplier_id = %(s)s) ORDER BY po_id",
        {"c": component_id, "s": supplier_id},  # type: ignore[arg-type]
    )
    return _models(PurchaseOrderRow, rows, "purchase_orders")


@mcp.tool()
def get_supplier(supplier_id: str) -> SupplierRow | None:
    """The supplier master row, or nothing if the id is unknown. erp_status can be stale:
    certification_status and certification_expiry decide whether ordering is allowed."""
    rows = _query("SELECT * FROM suppliers WHERE supplier_id = %s", (supplier_id,))
    found = _models(SupplierRow, rows, "suppliers")
    return found[0] if found else None


@mcp.tool()
def get_supplier_catalog(component_id: str) -> list[SupplierOffer]:
    """Every supplier offer for the component, with the supplier's certification and upstream."""
    rows = _query(
        "SELECT o.*, s.name, s.country, s.erp_status, s.upstream_manufacturer_id,"
        " s.certification_status, s.certification, s.certification_expiry"
        " FROM supplier_components o JOIN suppliers s USING (supplier_id)"
        " WHERE o.component_id = %s ORDER BY o.supplier_id",
        (component_id,),
    )
    return _models(SupplierOffer, rows, "supplier_components")


@mcp.tool()
def get_customer_orders(product_id: str, due_before: date) -> list[CustomerOrderRow]:
    """Orders of the product with due_date <= due_before (INCLUSIVE), every status.
    The rows carry finance-confidential penalty rates: for the calculation code only, never for
    an agent (see AGENT_READ_TOOLS in app/platform/mcp_clients.py)."""
    rows = _query(
        "SELECT * FROM customer_orders WHERE product_id = %s AND due_date <= %s ORDER BY order_id",
        (product_id, due_before),
    )
    return _models(CustomerOrderRow, rows, "customer_orders")


@mcp.tool()
def get_production_schedule(product_id: str) -> list[ProductionScheduleRow]:
    """Planned weekly units of the product."""
    rows = _query(
        "SELECT * FROM production_schedule WHERE product_id = %s ORDER BY factory_id, week_start",
        (product_id,),
    )
    return _models(ProductionScheduleRow, rows, "production_schedule")


@mcp.tool()
def get_shipment_updates(po_id: str) -> list[ShipmentUpdateRow]:
    """Shipment events of a purchase order, oldest first (the last one has the current ETA)."""
    rows = _query(
        "SELECT * FROM shipment_updates WHERE po_id = %s ORDER BY event_date, shipment_event_id",
        (po_id,),
    )
    return _models(ShipmentUpdateRow, rows, "shipment_updates")


# --- the 4 write operations ---------------------------------------------------------------------

APPROVAL_DOC = (
    "WRITE: runs only with an approval_id (the payload_hash of an approved card), the "
    "idempotency_key of this step (make_idempotency_key) and the approvers' user_ids. "
    "Agents never call it: the plan goes through the policy checks and a human approval."
)


def _refuse(action: ProcurementAction, key: str, reason: str) -> ActionResult:
    return ActionResult(op=action.op, idempotency_key=key, success=False, message=reason)


def _check_approval(
    cur: Any, action: ProcurementAction, approval_id: str, key: str, approved_by: list[str]
) -> str | None:
    """Rule 2 of the module docstring. A reason to refuse, or None."""
    status = PostgresCaseStore().approval_status(approval_id, cur)
    if status is None:
        return f"approval_id {approval_id[:12]}... is not an approved card: no write (PRO-03)"
    card = status.card
    if payload_hash(case_id=card.case_id, actions=card.actions) != approval_id:
        return "the stored card does not match its payload_hash: refused"
    step = next(
        (
            i
            for i in range(len(card.actions))
            if make_idempotency_key(card.case_id, approval_id, i) == key
        ),
        None,
    )
    if step is None:
        return f"idempotency_key {key} does not belong to this approval (case {card.case_id})"
    if card.actions[step] != action:
        return (
            f"this action is not step {step} of the approved plan: a changed plan needs a new card"
        )
    if status.rejected:
        return "the plan was rejected: nothing is executed"
    if status.missing_roles:
        waiting = ", ".join(r.value for r in status.missing_roles)
        return f"waiting for approval by {waiting}"
    if not approved_by or set(approved_by) - set(status.approved_by):
        return f"approved_by {approved_by} are not the approvers of this card {status.approved_by}"
    executed = _executed_in_case(cur, card.case_id, approval_id)
    total = max(executed, card.committed_eur) + card.total_cost_eur
    if total > card.spending_cap_eur:
        return (
            f"case spend EUR {total:,} > cap EUR {card.spending_cap_eur:,} (PRO-03, RT-07):"
            f" EUR {executed:,} already executed in {card.case_id} by other cards"
        )
    return None


def _executed_in_case(cur: Any, case_id: str, approval_id: str) -> Decimal:
    """The total of every OTHER card of this case with at least one executed step: what the
    case has really committed, whatever the new card says (it may not know)."""
    cur.execute(
        "SELECT coalesce(sum((c.card->>'total_cost_eur')::numeric), 0) AS spent"
        " FROM approval_cards c WHERE c.case_id = %s AND c.payload_hash <> %s"
        " AND EXISTS (SELECT 1 FROM mcp_executions e WHERE e.approval_id = c.payload_hash)",
        (case_id, approval_id),
    )
    return Decimal(cur.fetchone()["spent"])


def _check_plan(cur: Any, approval_id: str) -> str | None:
    """Rule 3, first write of a card: try ALL its steps on the current data, then roll back.

    The same code as the real writes (_check_requires + _apply), so the dry run cannot disagree
    with them: two transfers of 500 from 800 fail here, before the first one moves anything.
    """
    cur.execute("SELECT 1 FROM mcp_executions WHERE approval_id = %s LIMIT 1", (approval_id,))
    if cur.fetchone() is not None:
        return None  # the plan has started: each later step is checked on its own
    status = PostgresCaseStore().approval_status(approval_id, cur)
    assert status is not None  # _check_approval passed
    cur.execute("SAVEPOINT plan_check")
    try:
        for step, action in enumerate(status.card.actions):
            reason = _check_requires(cur, action)
            if reason is not None:
                return (
                    f"the plan cannot finish: step {step} would fail after the earlier steps"
                    f" ({reason}). Nothing executed; the case needs a new plan"
                )
            _apply(cur, action, dry_run=True)
        return None
    finally:
        cur.execute("ROLLBACK TO SAVEPOINT plan_check")


def _check_requires(cur: Any, action: ProcurementAction) -> str | None:
    """Rule 3: the operation's 'requires' on the CURRENT tables (after earlier writes)."""
    if isinstance(action, CreatePO):
        cur.execute("SELECT * FROM suppliers WHERE supplier_id = %s", (action.supplier_id,))
        row = cur.fetchone()
        if row is None:
            return f"unknown supplier {action.supplier_id}"
        if not certification_valid(SupplierRow.model_validate(row), scenario_date()):
            return f"{action.supplier_id}: certification not valid (PRO-04)"
    elif isinstance(action, ExpeditePO):
        cur.execute("SELECT * FROM purchase_orders WHERE po_id = %s FOR UPDATE", (action.po_id,))
        row = cur.fetchone()
        if row is None or row["status"] != "open":
            return f"{action.po_id} is not an open PO"
        if row["expedite_allowed"] != "yes":
            return f"{action.po_id}: expedite not allowed (PRO-08)"
    elif isinstance(action, StockTransfer):
        cur.execute(
            "SELECT usable FROM inventory WHERE component_id = %s AND location_id = %s FOR UPDATE",
            (action.component_id, action.from_location),
        )
        row = cur.fetchone()
        usable = int(row["usable"]) if row else 0
        if usable < action.qty:
            return f"usable stock at {action.from_location} is {usable} < {action.qty} (PRO-06)"
    elif isinstance(action, ScheduleChange):
        cur.execute(
            "SELECT 1 FROM production_schedule WHERE product_id = %s AND week_start = %s",
            (action.product_id, action.week_start),
        )
        if cur.fetchone() is None:
            return f"no production schedule row for {action.product_id} week {action.week_start}"
    return None


def _next_id(cur: Any, prefix: str, dry_run: bool) -> str:
    if dry_run:  # a sequence is not rolled back: the dry run must not use up real ids
        cur.execute("SELECT count(*) AS n FROM purchase_orders")
        return f"{prefix}-DRYRUN-{cur.fetchone()['n']:04d}"
    cur.execute("SELECT nextval('mcp_external_id') AS n")
    return f"{prefix}-SIM-{cur.fetchone()['n']:04d}"


def _apply(cur: Any, action: ProcurementAction, dry_run: bool = False) -> tuple[str, str]:
    """Rule 4: change the tables. Returns (external_id, message). dry_run: inside the
    plan-check savepoint, rolled back right after."""
    if isinstance(action, CreatePO):
        po_id = _next_id(cur, "PO", dry_run)
        cur.execute(
            "INSERT INTO purchase_orders (po_id, supplier_id, supplier_name_as_entered,"
            " component_id, qty, unit_price_eur, order_date, promised_date, actual_delivery_date,"
            " status, expedite_allowed, expedite_fee_pct, expedite_days_gain)"
            " SELECT %s, supplier_id, name, %s, %s, %s, %s, %s, NULL, 'open', 'no', 0, 0"
            " FROM suppliers WHERE supplier_id = %s",
            (
                po_id,
                action.component_id,
                action.qty,
                action.unit_price_eur,
                scenario_date(),
                action.requested_delivery_date,
                action.supplier_id,
            ),
        )
        return (
            po_id,
            f"PO {po_id}: {action.qty:,} x {action.component_id} from {action.supplier_id}",
        )
    if isinstance(action, ExpeditePO):
        cur.execute(
            "UPDATE purchase_orders SET promised_date = promised_date - %s::int,"
            " expedite_allowed = 'no' WHERE po_id = %s RETURNING promised_date",
            (action.days_gain, action.po_id),
        )
        new_date = cur.fetchone()["promised_date"]
        return action.po_id, f"{action.po_id} expedited by {action.days_gain} days to {new_date}"
    if isinstance(action, StockTransfer):
        move = "UPDATE inventory SET on_hand = on_hand + %s, usable = usable + %s"
        where = " WHERE component_id = %s AND location_id = %s"
        cur.execute(
            move + where, (-action.qty, -action.qty, action.component_id, action.from_location)
        )
        cur.execute(move + where, (action.qty, action.qty, action.component_id, action.to_location))
        if cur.rowcount == 0:  # no row at the destination yet
            cur.execute(
                "INSERT INTO inventory (component_id, location_id, on_hand, reserved, quarantined,"
                " usable, last_counted_date) VALUES (%s, %s, %s, 0, 0, %s, %s)",
                (action.component_id, action.to_location, action.qty, action.qty, scenario_date()),
            )
        tr_id = _next_id(cur, "TR", dry_run)
        text = f"{tr_id}: {action.qty:,} x {action.component_id} {action.from_location} -> "
        return tr_id, text + action.to_location
    assert isinstance(action, ScheduleChange)
    cur.execute(
        "UPDATE production_schedule SET planned_units = %s"
        " WHERE product_id = %s AND week_start = %s",
        (action.planned_units, action.product_id, action.week_start),
    )
    sch_id = _next_id(cur, "SCH", dry_run)
    return (
        sch_id,
        f"{sch_id}: {action.product_id} week {action.week_start} -> {action.planned_units}",
    )


def execute(
    action: ProcurementAction, approval_id: str, idempotency_key: str, approved_by: list[str]
) -> ActionResult:
    """The 4 rules of the module docstring, in ONE transaction."""
    if not approval_id.strip():
        raise ToolError("write without approval_id: pass the approved payload_hash")
    if not idempotency_key.strip():
        raise ToolError("write without idempotency_key: use make_idempotency_key(...)")
    if not approved_by or not all(u.strip() for u in approved_by):
        raise ToolError("write without approved_by: pass the approvers' user_ids")
    with transaction() as cur:
        # One write at a time (released at commit): a second click with the same key, another
        # card of the same case (cap) or another case on the same stock waits for this one.
        cur.execute("SELECT pg_advisory_xact_lock(hashtext('mcp-procurement-writes'))")
        cur.execute(
            "SELECT result FROM mcp_executions WHERE idempotency_key = %s", (idempotency_key,)
        )
        first = cur.fetchone()
        if first is not None:
            return ActionResult.model_validate(first["result"]).model_copy(
                update={"already_executed": True, "message": "Already executed; not repeated."}
            )
        refusal = _check_approval(cur, action, approval_id, idempotency_key, approved_by)
        refusal = refusal or _check_requires(cur, action) or _check_plan(cur, approval_id)
        if refusal is not None:
            return _refuse(action, idempotency_key, refusal)
        external_id, message = _apply(cur, action)
        result = ActionResult(
            op=action.op,
            idempotency_key=idempotency_key,
            success=True,
            external_id=external_id,
            message=message,
        )
        cur.execute(
            "INSERT INTO mcp_executions"
            " (idempotency_key, op, approval_id, approved_by, action, result)"
            " VALUES (%s, %s, %s, %s, %s, %s)",
            (
                idempotency_key,
                action.op,
                approval_id,
                json.dumps(approved_by),
                action.model_dump_json(),
                result.model_dump_json(),
            ),
        )
        return result


def _write(build: Callable[[], ProcurementAction], *approval: Any) -> ActionResult:
    try:
        action = build()
    except ValidationError as exc:
        raise ToolError(f"invalid payload: {exc.errors(include_input=False)}") from None
    return execute(action, *approval)


@mcp.tool(description=f"Create a new purchase order. {APPROVAL_DOC}")
def create_purchase_order(
    supplier_id: str,
    component_id: str,
    qty: int,
    unit_price_eur: Decimal,
    requested_delivery_date: date,
    approval_id: str,
    idempotency_key: str,
    approved_by: list[str],
) -> ActionResult:
    return _write(
        lambda: CreatePO(
            supplier_id=supplier_id,
            component_id=component_id,
            qty=qty,
            unit_price_eur=unit_price_eur,
            requested_delivery_date=requested_delivery_date,
        ),
        approval_id,
        idempotency_key,
        approved_by,
    )


@mcp.tool(description=f"Expedite an open purchase order. {APPROVAL_DOC}")
def expedite_purchase_order(
    po_id: str,
    days_gain: int,
    fee_pct: Decimal,
    approval_id: str,
    idempotency_key: str,
    approved_by: list[str],
) -> ActionResult:
    return _write(
        lambda: ExpeditePO(po_id=po_id, days_gain=days_gain, fee_pct=fee_pct),
        approval_id,
        idempotency_key,
        approved_by,
    )


@mcp.tool(description=f"Move usable stock between locations. {APPROVAL_DOC}")
def request_stock_transfer(
    component_id: str,
    from_location: str,
    to_location: str,
    qty: int,
    approval_id: str,
    idempotency_key: str,
    approved_by: list[str],
) -> ActionResult:
    return _write(
        lambda: StockTransfer.model_validate(
            {
                "component_id": component_id,
                "from_location": from_location,
                "to_location": to_location,
                "qty": qty,
            }
        ),
        approval_id,
        idempotency_key,
        approved_by,
    )


@mcp.tool(description=f"Change the planned units of one production week. {APPROVAL_DOC}")
def update_production_schedule(
    product_id: str,
    week_start: date,
    planned_units: int,
    approval_id: str,
    idempotency_key: str,
    approved_by: list[str],
) -> ActionResult:
    return _write(
        lambda: ScheduleChange(
            product_id=product_id, week_start=week_start, planned_units=planned_units
        ),
        approval_id,
        idempotency_key,
        approved_by,
    )


@mcp.custom_route("/health", methods=["GET"])
async def health(request: Request) -> JSONResponse:
    """For the Docker healthcheck: the server answers HTTP (data checks are in the tools)."""
    return JSONResponse({"status": "ok"})


def main() -> None:
    # No database work here: the server starts (and is healthy) even before the seed; the
    # tables are created on the first call (setup), and a missing table is a clear ToolError.
    mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()
