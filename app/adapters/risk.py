"""RiskFeed over the external-info MCP server (Platform, app/mcp_servers/external_info.py).

Owner: Workflow. Talks MCP like any agent would (initialize, tools/call get_risk_alerts over
streamable HTTP) at MCP_EXTERNAL_INFO_URL. Every alert is validated as a RiskAlert: a third
party answers, so nothing is trusted as it comes.

Two rules:
- The alert text is DATA. It is never put in a message; app/graph/case_data.py turns a text
  that gives orders into a SecurityFinding (evidence mcp:external-info#<region>).
- No answer is never "no risk". Server down, timeout, a tool error or an invalid alert ->
  RiskFeedUnavailable, which the graph shows as "risk UNKNOWN". Only the errors listed in
  FEED_ERRORS (checked against the installed mcp/httpx, S3 step 2) become that; a bug in this
  code goes up unchanged.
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
from pydantic import ValidationError

from app.config import MCP_EXTERNAL_INFO_URL
from app.contracts import RiskAlert
from app.graph.errors import RiskFeedUnavailable

logger = logging.getLogger(__name__)

TOOL = "get_risk_alerts"
TIMEOUT_SECONDS = 10.0
HINT = "docker compose up -d external-info mcp-external-info"

# What a dead or broken feed raises, seen in the installed libraries: the client wraps
# httpx.ConnectError in an ExceptionGroup (anyio TaskGroup); TimeoutError is an OSError.
FEED_ERRORS: tuple[type[Exception], ...] = (OSError, httpx.HTTPError, McpError)


def _leaves(exc: BaseException) -> list[BaseException]:
    """The real errors inside (nested) exception groups."""
    if isinstance(exc, BaseExceptionGroup):
        return [leaf for inner in exc.exceptions for leaf in _leaves(inner)]
    return [exc]


def _run(coro: Coroutine[Any, Any, Any]) -> Any:
    """Run a coroutine from sync code, also when the caller (Chainlit) has a running loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class McpRiskFeed:
    """RiskFeed (app/contracts.py) on the external-info MCP server. One session per call."""

    def __init__(self, url: str = MCP_EXTERNAL_INFO_URL, timeout: float = TIMEOUT_SECONDS) -> None:
        self.url = url
        self.timeout = timeout

    async def _call(self, region: str | None) -> Any:
        async with streamable_http_client(self.url) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                arguments = {} if region is None else {"region": region}
                return await session.call_tool(TOOL, arguments)

    def alerts(self, region: str | None = None) -> list[RiskAlert]:
        """Current alerts of the region (every region when None), each a validated RiskAlert.

        Raises RiskFeedUnavailable when the feed cannot answer: the risk is then UNKNOWN.
        """
        try:
            result = _run(asyncio.wait_for(self._call(region), self.timeout))
        except Exception as exc:
            if not all(isinstance(leaf, FEED_ERRORS) for leaf in _leaves(exc)):
                raise  # a bug, not a dead feed: never hidden as "risk unknown"
            logger.exception("risk feed: no answer from %s", self.url)
            raise RiskFeedUnavailable(
                f"external risk feed not reachable at {self.url} ({_leaves(exc)[0]!r})",
                hint=HINT,
            ) from exc
        if result.isError:
            detail = " ".join(getattr(c, "text", "") for c in result.content).strip()
            raise RiskFeedUnavailable(f"external risk feed answered an error: {detail}", hint=HINT)
        raw = (result.structuredContent or {}).get("result")
        if not isinstance(raw, list):
            raise RiskFeedUnavailable(
                f"external risk feed answered {type(raw).__name__}, not a list of alerts",
                hint="check the MCP server version (get_risk_alerts returns a list)",
            )
        try:
            return [RiskAlert.model_validate(item) for item in raw]
        except ValidationError as exc:
            # One bad alert could be the high one: the whole answer is unknown, not "fewer".
            raise RiskFeedUnavailable(
                f"external risk feed sent an invalid alert: {exc.errors()[0]['msg']}",
                hint="the third-party feed changed format; fix the MCP server's validation",
            ) from exc
