"""One MCP tool call from sync code, with the transport errors made plain. Owner: Workflow.

The installed mcp client (streamable HTTP) raises a dead server as an ExceptionGroup around an
httpx error (seen in S3 step 2): `except TOOL_ERRORS` would never match it. call_tool unwraps
it: if every inner error is a transport error, it raises ToolUnavailable (an OSError, so the
graph offers Retry); anything else (a bug) goes up unchanged. Used by McpRiskFeed, and by the
procurement adapter when its MCP server exists.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
from collections.abc import Coroutine
from typing import Any

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import McpError
from mcp.types import CallToolResult

from app.graph.errors import ToolUnavailable

logger = logging.getLogger(__name__)

# What a dead or broken MCP server raises in the installed libraries (TimeoutError is OSError).
TRANSPORT_ERRORS: tuple[type[Exception], ...] = (OSError, httpx.HTTPError, McpError)


def leaves(exc: BaseException) -> list[BaseException]:
    """The real errors inside (nested) exception groups."""
    if isinstance(exc, BaseExceptionGroup):
        return [leaf for inner in exc.exceptions for leaf in leaves(inner)]
    return [exc]


def run_sync(coro: Coroutine[Any, Any, Any]) -> Any:
    """Run a coroutine from sync code, also when the caller (Chainlit) has a running loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


async def _call(url: str, tool: str, arguments: dict[str, Any]) -> CallToolResult:
    async with streamable_http_client(url) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            return await session.call_tool(tool, arguments)


def call_tool(url: str, tool: str, arguments: dict[str, Any], timeout: float) -> CallToolResult:
    """One session, one tools/call. Server down / timeout -> ToolUnavailable (with the cause)."""
    try:
        result: CallToolResult = run_sync(asyncio.wait_for(_call(url, tool, arguments), timeout))
    except Exception as exc:
        inner = leaves(exc)
        if not all(isinstance(leaf, TRANSPORT_ERRORS) for leaf in inner):
            raise  # a bug, not a dead server: never turned into a Retry
        logger.exception("mcp: %s at %s did not answer", tool, url)
        raise ToolUnavailable(
            f"MCP server at {url} did not answer {tool} ({inner[0]!r})",
            hint="is the MCP server running? docker compose ps",
        ) from exc
    return result
