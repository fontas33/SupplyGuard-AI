"""MCP server over the provided external information service. Owner: Platform.

The service (support-data/external_service/external_info_service.py) is a third party that we
run as delivered and never change: plain HTTP, GET /alerts?region=TW. This server gives it an
MCP face, so that any MCP client (our agents through langchain-mcp-adapters, the RiskFeed
adapter, a tool like the MCP Inspector) finds the tool with its description and parameters
(tools/list) and calls it (tools/call) without knowing the URL or the HTTP details.

    docker compose up -d mcp-external-info                # http://localhost:8100/mcp
    uv run python -m app.mcp_servers.external_info        # same, from the laptop

    GET /health -> {"status": "ok"}  (for the Docker healthcheck; not part of MCP)
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from starlette.requests import Request
from starlette.responses import JSONResponse

from app import config

PORT = int(os.getenv("MCP_EXTERNAL_INFO_PORT", "8100"))
TIMEOUT_SECONDS = 5.0  # a third-party feed may hang: fail fast with a clear error instead

mcp = FastMCP(
    "external-info",
    # 0.0.0.0: listen on every interface, so the other containers can reach it by name
    # (mcp-external-info:8100). With 127.0.0.1 only the container itself could.
    host="0.0.0.0",
    port=PORT,
    # stateless: every request stands alone, no session kept in memory. A restart of this
    # server does not break the clients, and there is nothing to lose.
    stateless_http=True,
    # plain JSON answers instead of an event stream: our tool answers once, in one piece.
    json_response=True,
)


def fetch_alerts(region: str | None = None, base_url: str | None = None) -> list[dict[str, Any]]:
    """GET /alerts of the external service. Region is matched case-insensitively ('tw' = 'TW').

    Raises ToolError with a hint when the service is down or answers something unexpected:
    the agent then reports 'risk feed unavailable' instead of 'no risk'.
    """
    base = (base_url or config.EXTERNAL_INFO_URL).rstrip("/")
    wanted = (region or "").strip().upper()
    query = f"?{urllib.parse.urlencode({'region': wanted})}" if wanted else ""
    try:
        with urllib.request.urlopen(f"{base}/alerts{query}", timeout=TIMEOUT_SECONDS) as response:
            alerts = json.load(response)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise ToolError(
            f"external information service not reachable at {base} ({exc}). "
            "The risk of this region is UNKNOWN, not low. "
            "Hint: docker compose up -d external-info"
        ) from exc
    if not isinstance(alerts, list):
        raise ToolError(
            f"external information service answered {type(alerts).__name__}, not a list"
        )
    return alerts


@mcp.tool()
def get_risk_alerts(region: str | None = None) -> list[dict[str, Any]]:
    """Current supply-chain risk alerts from the external risk feed (third party).

    Use it before recommending a supplier: an alert in the region of a supplier or of its
    upstream manufacturer (e.g. 'TW' for a Taiwanese wafer fab) is a risk of that option.

    Args:
        region: two-letter country code, e.g. 'TW', 'RO', 'SE'. Leave empty for every region.

    Returns:
        A list of alerts with region, topic, severity ('low' | 'medium' | 'high') and text.
        An empty list means the feed has no alert for that region.
    """
    return fetch_alerts(region)


@mcp.custom_route("/health", methods=["GET"])
async def health(request: Request) -> JSONResponse:
    """For the Docker healthcheck: this server is up and answers HTTP."""
    return JSONResponse({"status": "ok"})


def main() -> None:
    mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()
