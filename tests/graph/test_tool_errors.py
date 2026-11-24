"""S3 step 5: every real driver's "service is down" error is a TOOL_ERROR (-> Retry), checked
against the installed library with a closed port, and a bug is still NOT one (rule 107).
S3b: the procurement writes go through Platform's McpProcurement (McpUnavailable = Retry,
McpToolError = a wrong call = a bug)."""

from __future__ import annotations

import socket
from dataclasses import replace
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from markers import needs_support_data

from app.adapters.mcp_client import call_tool
from app.adapters.tools import fake_tools
from app.config import checkpoint_serializer
from app.contracts import (
    ActionResult,
    Approval,
    ApprovalDecision,
    ProcurementAction,
    Retry,
    UserContext,
)
from app.fakes import FakeProcurement, load_users
from app.graph.bridge import WorkflowBridge
from app.graph.errors import TOOL_ERRORS, ToolUnavailable
from app.platform.case_store import PostgresCaseStore
from app.platform.mcp_clients import McpProcurement, McpToolError, McpUnavailable
from graph.helpers import ATLAS_12, extract

USERS = load_users()
PM, FC = USERS["u-pm-01"], USERS["u-fc-01"]


def closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        return port  # nothing listens there once the socket is closed


def dead_postgres() -> Any:
    import psycopg

    return psycopg.connect(f"postgresql://x:y@127.0.0.1:{closed_port()}/db", connect_timeout=2)


# --- each driver, against its installed library ----------------------------------------------


def test_postgres_down_is_a_tool_error() -> None:
    import psycopg

    with pytest.raises(psycopg.OperationalError) as info:
        PostgresCaseStore(connect=dead_postgres).setup()
    assert isinstance(info.value, TOOL_ERRORS)
    assert not isinstance(info.value, OSError)  # why OSError alone was not enough


def test_neo4j_down_is_a_tool_error() -> None:
    from neo4j import GraphDatabase
    from neo4j.exceptions import ServiceUnavailable

    from app.knowledge.graph_tools import Neo4jGraphTools

    driver = GraphDatabase.driver(
        f"bolt://127.0.0.1:{closed_port()}",
        auth=("x", "y"),
        connection_timeout=2,
        max_transaction_retry_time=0,  # the default retries for ~30 s before failing
    )
    with pytest.raises(ServiceUnavailable) as info:
        Neo4jGraphTools(driver=driver).products_using("MC-17")
    assert isinstance(info.value, TOOL_ERRORS) and not isinstance(info.value, OSError)
    driver.close()


def test_mcp_server_down_is_a_tool_error() -> None:
    with pytest.raises(ToolUnavailable) as info:
        call_tool(f"http://127.0.0.1:{closed_port()}/mcp", "any_tool", {}, timeout=5)
    assert isinstance(info.value, TOOL_ERRORS)
    assert info.value.__cause__ is not None  # the ExceptionGroup of the client is kept


def test_procurement_mcp_down_is_a_tool_error() -> None:
    """Platform's client: the server cannot be reached -> McpUnavailable, a RuntimeError (not
    an OSError), so it is in TOOL_ERRORS by name."""
    actions = _plan()
    with pytest.raises(McpUnavailable) as info:
        McpProcurement(f"http://127.0.0.1:{closed_port()}/mcp", timeout=5).execute(
            actions[0], approval_id="h" * 64, idempotency_key="k", approved_by=["u-pm-01"]
        )
    assert isinstance(info.value, TOOL_ERRORS) and not isinstance(info.value, OSError)


def test_a_wrong_mcp_call_is_a_bug_not_a_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """isError from the server (a call the server cannot accept) = McpToolError; execute turns
    it into ValueError. Neither is a TOOL_ERROR: Retry would repeat the same wrong call."""
    from app.platform.mcp_clients import McpCaller

    def server_says_no(self: McpCaller, tool: str, arguments: Any) -> Any:
        raise McpToolError("write without approved_by")

    monkeypatch.setattr(McpCaller, "call", server_says_no)
    client = McpProcurement("http://unused/mcp")
    with pytest.raises(ValueError, match="approved_by") as info:
        client.execute(_plan()[0], approval_id="h" * 64, idempotency_key="k", approved_by=["x"])
    assert not isinstance(info.value, TOOL_ERRORS)
    with pytest.raises(McpToolError) as read_info:
        client.get_inventory("MC-17")
    assert not isinstance(read_info.value, TOOL_ERRORS)


@pytest.mark.db
def test_a_bug_in_sql_is_not_a_tool_error() -> None:
    import psycopg

    from app.config import get_pg_connection

    with pytest.raises(psycopg.errors.UndefinedTable) as info, get_pg_connection() as conn:
        conn.execute("SELECT * FROM sg_no_such_table")  # a broken query = a bug
    assert not isinstance(info.value, TOOL_ERRORS)


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="Platform (#16): Postgres down BEHIND the procurement MCP comes back as ToolError "
    "-> McpToolError -> ValueError (a bug, case failed), not as a Retry. Goes green when the "
    "server reports it as 'unavailable' (message for Antonia).",
)
def test_postgres_down_behind_the_procurement_mcp_is_a_retry() -> None:
    from adapters.mcp_processes import procurement_server

    dead = f"postgresql://x:y@127.0.0.1:{closed_port()}/db?connect_timeout=2"
    with procurement_server(DATABASE_URL=dead) as url:
        with pytest.raises(TOOL_ERRORS):
            McpProcurement(url, timeout=15).execute(
                _plan()[0], approval_id="h" * 64, idempotency_key="k", approved_by=["u-pm-01"]
            )


def _plan() -> list[ProcurementAction]:
    from app.fakes import mc17_plan_1

    return mc17_plan_1()[0]


def test_a_bug_in_the_mcp_call_is_not_a_tool_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.adapters import mcp_client

    async def broken(url: str, tool: str, arguments: dict[str, Any]) -> Any:
        raise KeyError("structuredContent")

    monkeypatch.setattr(mcp_client, "_call", broken)
    with pytest.raises(KeyError):
        call_tool("http://unused/mcp", "t", {}, timeout=5)


# --- in the graph: the service closes during execute -> Retry, the approval kept ------------


class DeadMcpWrites(FakeProcurement):
    """Reads from the fake (the case gets to the card); writes to a procurement MCP that has
    just gone down: Platform's real client, against a closed port."""

    def execute(
        self,
        action: ProcurementAction,
        *,
        approval_id: str,
        idempotency_key: str,
        approved_by: list[str],
    ) -> ActionResult:
        dead = McpProcurement(f"http://127.0.0.1:{closed_port()}/mcp", timeout=5)
        return dead.execute(
            action,
            approval_id=approval_id,
            idempotency_key=idempotency_key,
            approved_by=approved_by,
        )


def approve(bridge: WorkflowBridge, case_id: str, card: Approval, user: UserContext) -> Any:
    decision = ApprovalDecision.model_validate(
        {
            "decision": "approve",
            "user_id": user.user_id,
            "role": user.role.value,
            "payload_hash": card.card.payload_hash,
        }
    )
    return bridge.decide(user, case_id, decision)


@needs_support_data
def test_procurement_mcp_closed_during_execute_is_a_retry() -> None:
    error_name = "McpUnavailable"
    tools = replace(fake_tools(), procurement=DeadMcpWrites())
    bridge = WorkflowBridge.real(
        tools=tools,
        model=extract(**{**ATLAS_12, "supplier_text": "Atlas Components"}),
        checkpointer=InMemorySaver(serde=checkpoint_serializer()),
    )
    card = bridge.start(PM, "TE-1", "Atlas says MC-17 is 12 days late")
    assert isinstance(card, Approval)
    after_pm = approve(bridge, "TE-1", card, PM)
    outcome = approve(bridge, "TE-1", after_pm, FC)
    assert isinstance(outcome, Retry), outcome
    assert outcome.error is not None and error_name in outcome.error
    assert outcome.card.payload_hash == card.card.payload_hash  # the approval is kept
    assert outcome.approved_by == ["u-pm-01", "u-fc-01"]


@needs_support_data
def test_store_down_too_does_not_hide_the_retry() -> None:
    """Rule 98: the audit of the failure goes to a store that is down as well."""
    import psycopg

    class DownStore:
        def __init__(self, inner: Any) -> None:
            self.inner, self.down = inner, False

        def __getattr__(self, name: str) -> Any:
            attr = getattr(self.inner, name)
            if name in ("record_audit", "set_status"):

                def maybe_down(*args: Any, **kwargs: Any) -> Any:
                    if self.down:
                        raise psycopg.OperationalError("store is down too")
                    return attr(*args, **kwargs)

                return maybe_down
            return attr

    fresh = fake_tools()
    store = DownStore(fresh.store)

    class StoreDiesWithWriter(FakeProcurement):
        def execute(self, action: ProcurementAction, **kwargs: Any) -> ActionResult:
            store.down = True
            raise psycopg.OperationalError("database is down")

    tools = replace(fresh, procurement=StoreDiesWithWriter(), store=store)
    bridge = WorkflowBridge.real(
        tools=tools,
        model=extract(**{**ATLAS_12, "supplier_text": "Atlas Components"}),
        checkpointer=InMemorySaver(serde=checkpoint_serializer()),
    )
    card = bridge.start(PM, "TE-2", "Atlas says MC-17 is 12 days late")
    assert isinstance(card, Approval)
    outcome = approve(bridge, "TE-2", approve(bridge, "TE-2", card, PM), FC)
    assert isinstance(outcome, Retry) and "database is down" in (outcome.error or "")
