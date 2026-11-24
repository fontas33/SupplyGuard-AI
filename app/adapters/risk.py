"""RiskFeed over the external-info MCP server (Platform, app/mcp_servers/external_info.py).

Owner: Workflow. Talks MCP like any agent would (initialize, tools/call get_risk_alerts over
streamable HTTP) at MCP_EXTERNAL_INFO_URL. Every alert is validated as a RiskAlert: a third
party answers, so nothing is trusted as it comes.

Two rules:
- The alert text is DATA. It is never put in a message; app/graph/case_data.py turns a text
  that gives orders into a SecurityFinding (evidence mcp:external-info#<region>).
- No answer is never "no risk". Server down, timeout, a tool error or an invalid alert ->
  RiskFeedUnavailable, which the graph shows as "risk UNKNOWN". Only transport errors become
  that (app/adapters/mcp_client.py, checked against the installed mcp/httpx); a bug in this
  code goes up unchanged.
"""

from __future__ import annotations

import logging

from pydantic import ValidationError

from app.adapters.mcp_client import call_tool
from app.config import MCP_EXTERNAL_INFO_URL
from app.contracts import RiskAlert
from app.graph.errors import RiskFeedUnavailable, ToolUnavailable

logger = logging.getLogger(__name__)

TOOL = "get_risk_alerts"
TIMEOUT_SECONDS = 10.0
HINT = "docker compose up -d external-info mcp-external-info"


class McpRiskFeed:
    """RiskFeed (app/contracts.py) on the external-info MCP server. One session per call."""

    def __init__(self, url: str = MCP_EXTERNAL_INFO_URL, timeout: float = TIMEOUT_SECONDS) -> None:
        self.url = url
        self.timeout = timeout

    def alerts(self, region: str | None = None) -> list[RiskAlert]:
        """Current alerts of the region (every region when None), each a validated RiskAlert.

        Raises RiskFeedUnavailable when the feed cannot answer: the risk is then UNKNOWN.
        """
        arguments = {} if region is None else {"region": region}
        try:
            result = call_tool(self.url, TOOL, arguments, self.timeout)
        except ToolUnavailable as exc:  # a bug is not caught here: it goes up unchanged
            raise RiskFeedUnavailable(
                f"external risk feed not reachable at {self.url} ({exc.__cause__!r})", hint=HINT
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
