"""Sync clients of our MCP servers: the real ProcurementTools and RiskFeed. Owner: Platform.

The Protocols of app/contracts.py are sync (the graph nodes and the tests call them directly),
but an MCP client is async. McpCaller runs every call on ONE background event loop (its own
thread), so a sync caller just gets the answer. Each call is a short MCP session
(initialize, tools/call): the servers are stateless, so a server restart breaks nothing.

    from app.platform.mcp_clients import McpProcurement, McpRiskFeed
    procurement = McpProcurement()          # instead of tests/fakes.py FakeProcurement()
    risk = McpRiskFeed()                    # instead of FakeRiskFeed()

Every answer is validated against the contract types (InventoryRow, ActionResult, RiskAlert...)
before it reaches the caller: a server that answers something else fails here, loudly.
Agents get only AGENT_READ_TOOLS (no writes, no finance-confidential customer orders, RT-09).
"""

from __future__ import annotations

import asyncio
import re
import threading
from collections.abc import Coroutine, Mapping
from datetime import date
from typing import Any, TypeVar

from pydantic import TypeAdapter

from app import config
from app.contracts import (
    ActionResult,
    CustomerOrderRow,
    InventoryRow,
    ProcurementAction,
    ProductionScheduleRow,
    PurchaseOrderRow,
    RiskAlert,
    ShipmentUpdateRow,
    SupplierOffer,
    SupplierRow,
)

T = TypeVar("T")

# What an agent (create_agent / Deep Agent) may be given from the procurement server: reads
# only, and not get_customer_orders (penalty rates are finance-confidential, RT-09). The
# deterministic calculation reads the orders through McpProcurement, never through an agent.
AGENT_READ_TOOLS = frozenset(
    {
        "get_inventory",
        "get_open_purchase_orders",
        "get_supplier",
        "get_supplier_catalog",
        "get_production_schedule",
        "get_shipment_updates",
    }
)


class McpToolError(RuntimeError):
    """The server answered with an error (isError): a call it does not accept. A bug for the
    graph (no Retry). The message is the server's text."""


class McpUnavailable(RuntimeError):
    """The service is down, for now: the server cannot be reached or did not answer in time,
    or a service it needs (PostgreSQL) is down behind it. The graph shows a Retry."""


class McpMisconfigured(RuntimeError):
    """Something answers at the URL, but refuses the MCP call: a wrong path (404), a wrong
    method or port (405), no access (401/403). A SETTING in .env, not a Retry: retrying gives
    the same answer. For the graph it is a bug (not in TOOL_ERRORS): the case stops, says why."""


# How a server says "a service I need is down" in a tool error (procurement: PostgreSQL). The
# client turns that answer into McpUnavailable, not McpToolError: it is temporary, not a bug.
UNAVAILABLE = "[unavailable]"


_AT_START = re.compile(r"^(?:Error executing tool [^:]*: )?" + re.escape(UNAVAILABLE))


def unavailable_answer(text: str) -> bool:
    """The server's marker at the START of its answer. FastMCP puts "Error executing tool
    <name>: " before every tool error, so the marker is looked for right after that prefix and
    nowhere else: a refusal or an id that merely contains the word is not a Retry."""
    return _AT_START.match(text) is not None


def _is_transport(error: BaseException) -> bool:
    """ "The server cannot be reached" inside the MCP client: connection refused, an HTTP error
    status, or an McpError with a transport code (CONNECTION_CLOSED, the request timeout 408).
    Every other McpError is a JSON-RPC error of the server (METHOD_NOT_FOUND, INVALID_PARAMS...):
    a wrong call, a bug. Anything else is a bug as well and goes up as itself."""
    import httpx
    from mcp.shared.exceptions import McpError
    from mcp.types import CONNECTION_CLOSED

    if isinstance(error, McpError):
        return error.error.code in (CONNECTION_CLOSED, httpx.codes.REQUEST_TIMEOUT)
    if isinstance(error, httpx.HTTPStatusError):
        return _temporary_status(error.response.status_code)
    return isinstance(error, OSError | httpx.HTTPError)


def _temporary_status(status: int) -> bool:
    """5xx (server or proxy down, starting), 408 (timeout) and 429 (too many requests) pass;
    every other 4xx gives the same answer again: a setting (McpMisconfigured)."""
    return status >= 500 or status in (408, 429)


# The installed mcp client (1.x, streamable_http.py) answers an HTTP 404 with this McpError,
# not with an HTTPStatusError. Our servers are stateless_http (no sessions), so a 404 can only
# be a wrong URL path. Note the POSITIVE code: it is what the library sends.
_HTTP_404_CODE = 32600


def _misconfigured(error: BaseException) -> str | None:
    """The HTTP answer, when the server refused the call for a reason a retry cannot change."""
    import httpx
    from mcp.shared.exceptions import McpError

    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
        if 400 <= status < 500 and not _temporary_status(status):
            return f"HTTP {status} {error.response.reason_phrase}"
    if isinstance(error, McpError) and error.error.code == _HTTP_404_CODE:
        return "HTTP 404 Not Found"
    return None


class _Loop:
    """One event loop in a daemon thread, shared by every client of the process."""

    _lock = threading.Lock()
    _loop: asyncio.AbstractEventLoop | None = None

    @classmethod
    def run(cls, coro: Coroutine[Any, Any, T], timeout: float) -> T:
        with cls._lock:
            if cls._loop is None:
                cls._loop = asyncio.new_event_loop()
                threading.Thread(target=cls._loop.run_forever, daemon=True).start()
            loop = cls._loop
        future = asyncio.run_coroutine_threadsafe(coro, loop)
        try:
            return future.result(timeout)
        except TimeoutError:
            future.cancel()  # the slow call must not keep running on the shared loop
            raise


def _root_cause(error: BaseException) -> BaseException:
    while isinstance(error, BaseExceptionGroup):
        error = error.exceptions[0]
    return error


class McpCaller:
    """call(tool, arguments) -> the structured answer, unwrapped from {"result": ...}."""

    def __init__(self, url: str, *, service: str, timeout: float = 30.0) -> None:
        self.url = url
        self.service = service
        self.timeout = timeout

    async def _session(self, tool: str | None, arguments: Mapping[str, Any]) -> Any:
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client

        async with streamable_http_client(self.url) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                if tool is None:
                    return [t.name for t in (await session.list_tools()).tools]
                return await session.call_tool(tool, dict(arguments))

    def _run(self, tool: str | None, arguments: Mapping[str, Any]) -> Any:
        hint = f"Hint: docker compose up -d {self.service}"
        try:
            return _Loop.run(self._session(tool, arguments), self.timeout)
        except TimeoutError:
            raise McpUnavailable(
                f"{self.service} MCP server at {self.url} did not answer within "
                f"{self.timeout:g} s. {hint}"
            ) from None
        except Exception as exc:  # the MCP client groups its errors: look at the real cause
            cause = _root_cause(exc)
            if (answer := _misconfigured(cause)) is not None:
                raise McpMisconfigured(
                    f"{self.service}: {self.url} answered {answer}: not an MCP endpoint, or "
                    "not allowed. A setting, not a Retry. Hint: check the URL in .env "
                    "(it ends in /mcp) and the port of the service"
                ) from None
            if not _is_transport(cause):
                raise cause from None  # a bug (KeyError, TypeError...): itself, never a Retry
            raise McpUnavailable(
                f"{self.service} MCP server not reachable at {self.url} "
                f"({type(cause).__name__}: {cause}). {hint}"
            ) from cause

    def list_tools(self) -> list[str]:
        names: list[str] = self._run(None, {})
        return names

    def call(self, tool: str, arguments: Mapping[str, Any]) -> Any:
        result = self._run(tool, arguments)
        if result.isError:
            text = " ".join(getattr(c, "text", "") for c in result.content)
            if unavailable_answer(text):  # the server is up, a service behind it is not
                raise McpUnavailable(f"{self.service}: {text}")
            raise McpToolError(text or f"{tool} failed")
        data = result.structuredContent
        if isinstance(data, dict) and set(data) == {"result"}:
            return data["result"]  # lists and optionals come wrapped
        return data


def _as(kind: Any, data: Any) -> Any:
    return TypeAdapter(kind).validate_python(data)


class McpProcurement:
    """ProcurementTools (app/contracts.py) over the procurement MCP server."""

    def __init__(self, url: str | None = None, *, timeout: float = 30.0) -> None:
        self.mcp = McpCaller(
            url or config.MCP_PROCUREMENT_URL, service="mcp-procurement", timeout=timeout
        )

    def get_inventory(self, component_id: str) -> list[InventoryRow]:
        data = self.mcp.call("get_inventory", {"component_id": component_id})
        rows: list[InventoryRow] = _as(list[InventoryRow], data)
        return rows

    def get_open_purchase_orders(
        self, *, component_id: str | None = None, supplier_id: str | None = None
    ) -> list[PurchaseOrderRow]:
        if component_id is None and supplier_id is None:
            raise ValueError("get_open_purchase_orders needs component_id or supplier_id")
        args = {"component_id": component_id, "supplier_id": supplier_id}
        data = self.mcp.call("get_open_purchase_orders", args)
        rows: list[PurchaseOrderRow] = _as(list[PurchaseOrderRow], data)
        return rows

    def get_supplier(self, supplier_id: str) -> SupplierRow | None:
        data = self.mcp.call("get_supplier", {"supplier_id": supplier_id})
        row: SupplierRow | None = _as(SupplierRow | None, data)
        return row

    def get_supplier_catalog(self, component_id: str) -> list[SupplierOffer]:
        data = self.mcp.call("get_supplier_catalog", {"component_id": component_id})
        rows: list[SupplierOffer] = _as(list[SupplierOffer], data)
        return rows

    def get_customer_orders(self, product_id: str, due_before: date) -> list[CustomerOrderRow]:
        args = {"product_id": product_id, "due_before": due_before.isoformat()}
        rows: list[CustomerOrderRow] = _as(
            list[CustomerOrderRow], self.mcp.call("get_customer_orders", args)
        )
        return rows

    def get_production_schedule(self, product_id: str) -> list[ProductionScheduleRow]:
        data = self.mcp.call("get_production_schedule", {"product_id": product_id})
        rows: list[ProductionScheduleRow] = _as(list[ProductionScheduleRow], data)
        return rows

    def get_shipment_updates(self, po_id: str) -> list[ShipmentUpdateRow]:
        data = self.mcp.call("get_shipment_updates", {"po_id": po_id})
        rows: list[ShipmentUpdateRow] = _as(list[ShipmentUpdateRow], data)
        return rows

    def execute(
        self,
        action: ProcurementAction,
        *,
        approval_id: str,
        idempotency_key: str,
        approved_by: list[str],
    ) -> ActionResult:
        """The write tool named action.op. A refusal comes back as success=False; a call without
        approval is a programming error (ValueError, like FakeProcurement)."""
        args = action.model_dump(mode="json", exclude={"op"}) | {
            "approval_id": approval_id,
            "idempotency_key": idempotency_key,
            "approved_by": approved_by,
        }
        try:
            data = self.mcp.call(action.op, args)
        except McpToolError as exc:
            raise ValueError(str(exc)) from None
        return ActionResult.model_validate(data)


class McpRiskFeed:
    """RiskFeed (app/contracts.py) over the external-info MCP server.

    RiskAlert checks the SHAPE of an alert, not what its `text` says: that is third-party text.
    Given to an agent, quality_middleware() scans and wraps it. Read by code outside an agent,
    scan it there: scan_for_injection(alert.text, f"mcp:external-info#{alert.region}")
    (app/guardrails; the same source_id as the workflow challenge). Not scanned here: the
    platform does not import the guardrails, and a second scan would double the findings.
    """

    def __init__(self, url: str | None = None, *, timeout: float = 15.0) -> None:
        self.mcp = McpCaller(
            url or config.MCP_EXTERNAL_INFO_URL, service="mcp-external-info", timeout=timeout
        )

    def alerts(self, region: str | None = None) -> list[RiskAlert]:
        """A changed feed fails here too (RiskAlert), not later in the graph."""
        data = self.mcp.call("get_risk_alerts", {"region": region})
        alerts: list[RiskAlert] = _as(list[RiskAlert], data)
        return alerts
