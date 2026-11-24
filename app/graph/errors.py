"""Which errors of a write tool a Retry can fix. Owner: Workflow.

A tool error (the procurement service is down, a timeout) is temporary: the approved step is
kept and the user gets a Retry card (same hash, same idempotency keys). A bug (TypeError,
KeyError, ValueError) is NOT here: a retry would only repeat it, so it goes up unchanged.

Each driver's "service is down" error, checked one by one against the installed library
(S3 step 5, tests/graph/test_tool_errors.py), never "surely OSError" (rule 107):
- OSError: ConnectionError, TimeoutError, and ToolUnavailable below (an MCP tool is down).
- psycopg.OperationalError: Postgres refuses the connection (psycopg_pool.PoolTimeout is one).
  NOT psycopg.Error: that includes ProgrammingError (bad SQL, a missing table) = a bug.
- neo4j ServiceUnavailable: Neo4j is down (a DriverError, not an OSError).
- httpx.HTTPError, McpError: what an MCP client raises; the installed client wraps them in an
  ExceptionGroup, so MCP adapters call app.adapters.mcp_client.call_tool, which unwraps it
  into ToolUnavailable.
"""

from __future__ import annotations

import httpx
import psycopg
from mcp.shared.exceptions import McpError
from neo4j.exceptions import ServiceUnavailable


class ToolUnavailable(ConnectionError):
    """A tool's service did not answer (e.g. an MCP server is down). An OSError: a Retry."""

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message if hint is None else f"{message} Hint: {hint}")
        self.hint = hint


TOOL_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    psycopg.OperationalError,
    ServiceUnavailable,
    httpx.HTTPError,
    McpError,
)


class RiskFeedUnavailable(RuntimeError):
    """The external risk feed did not answer (or answered something invalid).

    Not a Retry: the case goes on and shows the risk as UNKNOWN, never as 'no risk'. A RiskFeed
    adapter raises this for its own transport errors only; a bug in it goes up unchanged.
    """

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message if hint is None else f"{message} Hint: {hint}")
        self.hint = hint
