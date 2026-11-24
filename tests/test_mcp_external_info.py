"""The MCP server over the external information service (Owner: Platform).

No Docker needed: each test module starts the REAL provided service
(support-data/external_service/external_info_service.py) and our MCP server as processes on
free ports, then talks MCP to it exactly like an agent would (initialize, tools/list,
tools/call over streamable HTTP).
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.server.fastmcp.exceptions import ToolError

from app.mcp_servers import external_info

ROOT = Path(__file__).resolve().parents[1]
SERVICE_DIR = ROOT / "support-data" / "external_service"
FEED = json.loads((SERVICE_DIR / "risk_feed.json").read_text(encoding="utf-8"))["alerts"]


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        return port


def wait_until_up(url: str, process: subprocess.Popen[bytes], seconds: float = 15) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"process for {url} exited with code {process.returncode}")
        try:
            urllib.request.urlopen(url, timeout=1).close()
            return
        except OSError:
            time.sleep(0.2)
    raise RuntimeError(f"{url} did not answer within {seconds}s")


@contextmanager
def running(
    args: list[str], url: str, cwd: Path, env: dict[str, str] | None = None
) -> Iterator[None]:
    """Start a process, wait until url answers, always stop it at the end."""
    process = subprocess.Popen(
        args, cwd=cwd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    try:
        wait_until_up(url, process)
        yield
    finally:
        process.terminate()
        process.wait(timeout=10)


@pytest.fixture(scope="module")
def service_url() -> Iterator[str]:
    """The provided service, run as delivered (unchanged file, its own port argument)."""
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    args = [sys.executable, "external_info_service.py", str(port)]
    with running(args, f"{base}/alerts", cwd=SERVICE_DIR):
        yield base


@pytest.fixture(scope="module")
def mcp_url(service_url: str) -> Iterator[str]:
    """Our MCP server, pointed at that service: python -m app.mcp_servers.external_info."""
    with mcp_server(service_url) as url:
        yield url


@contextmanager
def mcp_server(service_url: str) -> Iterator[str]:
    port = free_port()
    env = {**os.environ, "EXTERNAL_INFO_URL": service_url, "MCP_EXTERNAL_INFO_PORT": str(port)}
    args = [sys.executable, "-m", "app.mcp_servers.external_info"]
    with running(args, f"http://127.0.0.1:{port}/health", cwd=ROOT, env=env):
        yield f"http://127.0.0.1:{port}/mcp"


async def over_mcp(url: str, tool: str | None = None, arguments: dict[str, Any] | None = None):
    """One MCP client session: list the tools, and call one if asked."""
    async with streamable_http_client(url) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            result = None if tool is None else await session.call_tool(tool, arguments or {})
            return tools, result


# --- the tool function (direct, against the real service) ---------------------------------


def test_tw_alert_is_the_veltro_wafer_alert(service_url: str) -> None:
    """The business reason why Delta (upstream Veltro, like Atlas) is a risky alternative."""
    alerts = external_info.fetch_alerts("TW", base_url=service_url)
    assert [(a["severity"], "Veltro" in a["text"]) for a in alerts] == [("high", True)]


@pytest.mark.parametrize("region", ["tw", " TW ", "Tw"])
def test_region_is_case_insensitive_like_the_fake(service_url: str, region: str) -> None:
    """FakeRiskFeed matches regions case-insensitively: the real tool must do the same."""
    assert external_info.fetch_alerts(region, base_url=service_url) == [
        a for a in FEED if a["region"] == "TW"
    ]


@pytest.mark.parametrize("region", [None, "", "  "])
def test_no_region_gives_every_alert(service_url: str, region: str | None) -> None:
    assert external_info.fetch_alerts(region, base_url=service_url) == FEED


def test_unknown_region_gives_no_alert(service_url: str) -> None:
    assert external_info.fetch_alerts("XX", base_url=service_url) == []


def test_service_down_is_an_error_not_an_empty_list() -> None:
    """'No answer' must never look like 'no risk': the agent has to report it."""
    down = f"http://127.0.0.1:{free_port()}"  # nothing listens there
    with pytest.raises(ToolError, match="UNKNOWN, not low"):
        external_info.fetch_alerts("TW", base_url=down)


# --- over MCP (what an agent sees) ----------------------------------------------------------


def test_tools_list_describes_the_tool(mcp_url: str) -> None:
    tools, _ = asyncio.run(over_mcp(mcp_url))
    assert [t.name for t in tools] == ["get_risk_alerts"]
    tool = tools[0]
    assert tool.description and "risk alerts" in tool.description
    assert set(tool.inputSchema["properties"]) == {"region"}
    assert tool.inputSchema.get("required", []) == []  # region is optional


def test_tools_call_returns_the_alerts(mcp_url: str) -> None:
    _, result = asyncio.run(over_mcp(mcp_url, "get_risk_alerts", {"region": "tw"}))
    assert result is not None and not result.isError
    assert result.structuredContent == {"result": [a for a in FEED if a["region"] == "TW"]}


def test_mcp_server_reports_a_down_service_as_a_tool_error() -> None:
    """Our MCP server pointed at a port where nothing listens: isError, with the hint."""

    with mcp_server(f"http://127.0.0.1:{free_port()}") as url:  # nothing listens there
        _, result = asyncio.run(over_mcp(url, "get_risk_alerts", {}))
    assert result is not None and result.isError
    assert "UNKNOWN, not low" in result.content[0].text
