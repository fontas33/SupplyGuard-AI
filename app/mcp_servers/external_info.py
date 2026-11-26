"""MCP server over the provided external information service. Owner: Platform.

The service (support-data/external_service/external_info_service.py) is a third party that we
run as delivered and never change: plain HTTP, GET /alerts?region=TW. This server gives it an
MCP face, so that any MCP client (our agents through langchain-mcp-adapters, the RiskFeed
adapter, a tool like the MCP Inspector) finds the tool with its description and parameters
(tools/list) and calls it (tools/call) without knowing the URL or the HTTP details.

    docker compose up -d mcp-external-info                # http://localhost:8100/mcp
    uv run python -m app.mcp_servers.external_info        # same, from the laptop (127.0.0.1 only)

Every alert is validated against the shared contract (app.contracts.RiskAlert) before it leaves
this server: the feed is a third party and its text reaches an LLM. A changed feed (a new
severity, a missing field) fails here, loudly, and unknown fields are dropped.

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
from pydantic import ValidationError
from starlette.requests import Request
from starlette.responses import JSONResponse

from app import config
from app.contracts import RiskAlert

# 127.0.0.1 by default: started from the laptop, the server (no auth) is reachable only from
# that laptop. docker-compose.yml sets MCP_HOST=0.0.0.0, so the other containers reach it by name.
HOST = os.getenv("MCP_HOST", "127.0.0.1")
PORT = int(os.getenv("MCP_EXTERNAL_INFO_PORT", "8100"))
TIMEOUT_SECONDS = 5.0  # a third-party feed may hang: fail fast with a clear error instead

mcp = FastMCP(
    "external-info",
    host=HOST,
    port=PORT,
    # stateless: every request stands alone, no session kept in memory. A restart of this
    # server does not break the clients, and there is nothing to lose.
    stateless_http=True,
    # plain JSON answers instead of an event stream: our tool answers once, in one piece.
    json_response=True,
)


def fetch_alerts(region: str | None = None, base_url: str | None = None) -> list[RiskAlert]:
    """GET /alerts of the external service, each alert validated as the contract's RiskAlert.
    Region is matched case-insensitively ('tw' = 'TW').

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
    return [_validated(alert, index) for index, alert in enumerate(alerts)]


def _validated(alert: Any, index: int) -> RiskAlert:
    """One alert as RiskAlert. The error names the field, never the feed's text: third-party
    text does not travel inside our error messages."""
    try:
        return RiskAlert.model_validate(alert)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc']) or 'alert'}: {error['msg']}"
            for error in exc.errors(include_input=False)
        )
        raise ToolError(
            f"external information service: alert {index} does not match RiskAlert ({problems}). "
            "The feed changed: agree the new shape in app/contracts.py. "
            "Until then the risk is UNKNOWN, not low."
        ) from exc


@mcp.tool()
def get_risk_alerts(region: str | None = None) -> list[RiskAlert]:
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
