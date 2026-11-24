"""S3 step 5: every real driver's "service is down" error is a TOOL_ERROR (-> Retry), checked
against the installed library with a closed port, and a bug is still NOT one (rule 107)."""

from __future__ import annotations

import socket
from dataclasses import replace
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from markers import needs_support_data

from app.adapters.mcp_client import call_tool
from app.adapters.procurement import PostgresProcurementTools
from app.adapters.sim_procurement import PostgresSimulatedWriter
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
from app.fakes import load_users
from app.graph.bridge import WorkflowBridge
from app.graph.errors import TOOL_ERRORS, ToolUnavailable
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
        PostgresSimulatedWriter(connect=dead_postgres).setup()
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


@pytest.mark.db
def test_a_bug_in_sql_is_not_a_tool_error() -> None:
    import psycopg

    tools = PostgresProcurementTools(writer=PostgresSimulatedWriter())
    with pytest.raises(psycopg.errors.UndefinedTable) as info:
        tools._rows("SELECT * FROM sg_no_such_table")  # noqa: SLF001 (a broken query = bug)
    assert not isinstance(info.value, TOOL_ERRORS)


def test_a_bug_in_the_mcp_call_is_not_a_tool_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.adapters import mcp_client

    async def broken(url: str, tool: str, arguments: dict[str, Any]) -> Any:
        raise KeyError("structuredContent")

    monkeypatch.setattr(mcp_client, "_call", broken)
    with pytest.raises(KeyError):
        call_tool("http://unused/mcp", "t", {}, timeout=5)


# --- in the graph: the service closes during execute -> Retry, the approval kept ------------


class McpWriter:
    """What a procurement MCP adapter will do: one tools/call per action (server is down)."""

    def __init__(self, url: str) -> None:
        self.url = url

    def execute(
        self,
        action: ProcurementAction,
        *,
        approval_id: str,
        idempotency_key: str,
        approved_by: list[str],
    ) -> ActionResult:
        call_tool(self.url, action.op, {"idempotency_key": idempotency_key}, timeout=5)
        raise AssertionError("the server is down: never reached")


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
@pytest.mark.parametrize(
    ("writer", "error_name"),
    [
        (lambda: PostgresSimulatedWriter(connect=dead_postgres), "OperationalError"),
        (lambda: McpWriter(f"http://127.0.0.1:{closed_port()}/mcp"), "ToolUnavailable"),
    ],
    ids=["postgres", "mcp"],
)
def test_service_closed_during_execute_is_a_retry(writer: Any, error_name: str) -> None:
    tools = replace(fake_tools(), procurement=PostgresProcurementTools(writer=writer()))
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

    class StoreDiesWithWriter(PostgresSimulatedWriter):
        def execute(self, action: ProcurementAction, **kwargs: Any) -> ActionResult:
            store.down = True
            raise psycopg.OperationalError("database is down")

    tools = replace(
        fresh,
        procurement=PostgresProcurementTools(writer=StoreDiesWithWriter()),
        store=store,
    )
    bridge = WorkflowBridge.real(
        tools=tools,
        model=extract(**{**ATLAS_12, "supplier_text": "Atlas Components"}),
        checkpointer=InMemorySaver(serde=checkpoint_serializer()),
    )
    card = bridge.start(PM, "TE-2", "Atlas says MC-17 is 12 days late")
    assert isinstance(card, Approval)
    outcome = approve(bridge, "TE-2", approve(bridge, "TE-2", card, PM), FC)
    assert isinstance(outcome, Retry) and "database is down" in (outcome.error or "")
