"""Platform's MCP clients: which errors mean "the service is down" and which are bugs.

The graph (app/graph/errors.py) turns McpUnavailable into a Retry card and everything else into
a failed case. So the client must be exact: a server that cannot be reached, a timeout, or a
database that is down BEHIND the server are McpUnavailable; a bug inside the client is NOT
(a Retry would only repeat it), and a call the server refuses stays a McpToolError.

No Docker and no database: the procurement server runs as a process with a dead DATABASE_URL.
"""

from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from app.fakes import mc17_plan_1
from app.mcp_servers.procurement import postgres_error
from app.platform.mcp_clients import (
    McpCaller,
    McpMisconfigured,
    McpProcurement,
    McpToolError,
    McpUnavailable,
    unavailable_answer,
)

ROOT = Path(__file__).resolve().parents[1]


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        return port  # nothing listens there once the socket is closed


@pytest.fixture(scope="module")
def dead_db_server() -> Iterator[str]:
    """The procurement server, up, with a PostgreSQL that does not answer."""
    port = free_port()
    dead = f"postgresql://x:s3cret@127.0.0.1:{free_port()}/db?connect_timeout=2"
    env = {
        **os.environ,
        "DATABASE_URL": dead,
        "MCP_PROCUREMENT_PORT": str(port),
        "MCP_HOST": "127.0.0.1",
    }
    process = subprocess.Popen(
        [sys.executable, "-m", "app.mcp_servers.procurement"],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 20
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1).close()
                break
            except OSError:
                if time.monotonic() > deadline or process.poll() is not None:
                    raise RuntimeError("procurement server did not start") from None
                time.sleep(0.2)
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        process.terminate()
        process.wait(timeout=10)


def plan_step() -> Any:
    return mc17_plan_1()[0][0]


def test_a_closed_port_is_unavailable() -> None:
    client = McpProcurement(f"http://127.0.0.1:{free_port()}/mcp", timeout=5)
    with pytest.raises(McpUnavailable, match="docker compose up -d mcp-procurement"):
        client.get_inventory("MC-17")


def test_a_bug_inside_the_client_is_not_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    """A KeyError in our own code must reach the graph as itself: a bug, never a Retry."""

    async def broken(self: McpCaller, tool: str | None, arguments: Any) -> Any:
        raise KeyError("structuredContent")

    monkeypatch.setattr(McpCaller, "_session", broken)
    with pytest.raises(KeyError):
        McpProcurement("http://unused/mcp").get_inventory("MC-17")


def test_a_timeout_is_unavailable_and_the_next_call_still_works(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The slow call is cancelled (it does not keep running on the shared loop)."""
    started: list[float] = []

    async def slow(self: McpCaller, tool: str | None, arguments: Any) -> Any:
        started.append(time.monotonic())
        await asyncio.sleep(30)

    monkeypatch.setattr(McpCaller, "_session", slow)
    begin = time.monotonic()
    with pytest.raises(McpUnavailable, match="did not answer within"):
        McpCaller("http://unused/mcp", service="mcp-procurement", timeout=0.3).list_tools()
    assert time.monotonic() - begin < 5

    async def quick(self: McpCaller, tool: str | None, arguments: Any) -> Any:
        return ["get_inventory"]

    monkeypatch.setattr(McpCaller, "_session", quick)
    assert McpCaller("http://unused/mcp", service="x").list_tools() == ["get_inventory"]


def test_postgres_down_behind_the_server_is_unavailable(dead_db_server: str) -> None:
    """Review of #15: a database that is down is temporary (a Retry), not a bug."""
    client = McpProcurement(dead_db_server, timeout=20)
    with pytest.raises(McpUnavailable) as read:
        client.get_inventory("MC-17")
    with pytest.raises(McpUnavailable) as write:
        client.execute(
            plan_step(), approval_id="h" * 64, idempotency_key="k", approved_by=["u-pm-01"]
        )
    for error in (read.value, write.value):
        assert "PostgreSQL not reachable" in str(error)
        assert "s3cret" not in str(error)  # the URL carries the password: never printed


def test_a_call_the_server_refuses_is_still_a_tool_error(dead_db_server: str) -> None:
    """Same server, same dead database: a call without approval_id is refused BEFORE the
    database is asked, and stays a programming error (ValueError), not a Retry."""
    client = McpProcurement(dead_db_server, timeout=20)
    with pytest.raises(ValueError, match="approval_id"):
        client.execute(plan_step(), approval_id=" ", idempotency_key="k", approved_by=["u"])
    with pytest.raises(McpToolError):
        client.mcp.call("get_open_purchase_orders", {})  # neither filter: refused by the server


@pytest.mark.parametrize(
    ("code", "unavailable"),
    [(-32000, True), (408, True), (-32601, False), (-32602, False), (-32603, False)],
    ids=["connection_closed", "request_timeout", "method_not_found", "invalid_params", "internal"],
)
def test_only_the_transport_codes_of_mcp_error_are_unavailable(
    monkeypatch: pytest.MonkeyPatch, code: int, unavailable: bool
) -> None:
    """Review of #21: the mcp library raises McpError for EVERY JSON-RPC error. Only
    CONNECTION_CLOSED and the request timeout mean the server is gone; the rest are a wrong
    call (a bug) and must reach the graph as themselves, never as a Retry."""
    from mcp.shared.exceptions import McpError
    from mcp.types import ErrorData

    async def answer(self: McpCaller, tool: str | None, arguments: Any) -> Any:
        raise McpError(ErrorData(code=code, message="from the server"))

    monkeypatch.setattr(McpCaller, "_session", answer)
    client = McpProcurement("http://unused/mcp")
    if unavailable:
        with pytest.raises(McpUnavailable):
            client.get_inventory("MC-17")
    else:
        with pytest.raises(McpError):
            client.get_inventory("MC-17")


@pytest.mark.parametrize(
    ("text", "unavailable"),
    [
        ("[unavailable] PostgreSQL not reachable", True),
        ("Error executing tool get_inventory: [unavailable] PostgreSQL not reachable", True),
        ("Error executing tool get_supplier: unknown id '[unavailable] x'", False),
        ("waiting for approval [unavailable]", False),
    ],
)
def test_the_marker_counts_only_at_the_start_of_the_answer(text: str, unavailable: bool) -> None:
    """FastMCP puts "Error executing tool <name>: " before every tool error, so the marker is
    looked for right after that prefix, and nowhere else in the text."""
    assert unavailable_answer(text) is unavailable


def test_the_message_says_what_happened_to_postgres() -> None:
    """Not reachable (connecting) vs the call could not finish (e.g. a serialization failure
    or a lock timeout): both are a Retry, but the text must not mislead the user."""
    import psycopg
    from psycopg import errors

    down = str(postgres_error(psycopg.OperationalError("refused"), connecting=True))
    busy = str(postgres_error(errors.SerializationFailure("conflict"), connecting=False))
    assert down.startswith("[unavailable] PostgreSQL not reachable (OperationalError)")
    assert busy.startswith("[unavailable] PostgreSQL could not complete the call")
    assert "SerializationFailure" in busy and "not reachable" not in busy
    assert unavailable_answer(down) and unavailable_answer(busy)


@pytest.mark.parametrize(
    ("status", "retry"),
    [(400, False), (401, False), (403, False), (404, False), (405, False),
     (408, True), (429, True), (500, True), (502, True), (503, True)],
)  # fmt: skip
def test_only_temporary_http_answers_are_a_retry(
    monkeypatch: pytest.MonkeyPatch, status: int, retry: bool
) -> None:
    """Review of #21: httpx.HTTPError also covers the 4xx. A 4xx gives the same answer again
    (a wrong URL, no access): a setting, never a Retry. 5xx / 408 / 429 pass: a Retry."""
    import httpx

    async def answer(self: McpCaller, tool: str | None, arguments: Any) -> Any:
        request = httpx.Request("POST", "http://127.0.0.1:1/mcp")
        response = httpx.Response(status, request=request)
        raise httpx.HTTPStatusError("status", request=request, response=response)

    monkeypatch.setattr(McpCaller, "_session", answer)
    client = McpProcurement("http://127.0.0.1:1/mcp")
    expected = McpUnavailable if retry else McpMisconfigured
    with pytest.raises(expected) as raised:
        client.get_inventory("MC-17")
    if not retry:
        assert f"HTTP {status}" in str(raised.value) and "not a Retry" in str(raised.value)


@pytest.mark.parametrize(("path", "status"), [("/wrong", 404), ("/health", 405)])
def test_a_wrong_url_on_a_real_server_is_a_setting(
    dead_db_server: str, path: str, status: int
) -> None:
    """The real server, a wrong path: the mcp library turns the 404 into an McpError, the 405
    (GET-only /health) into an HTTPStatusError. Both: McpMisconfigured, with the hint."""
    client = McpProcurement(dead_db_server.removesuffix("/mcp") + path, timeout=10)
    with pytest.raises(McpMisconfigured, match=f"HTTP {status}.*ends in /mcp"):
        client.get_inventory("MC-17")
