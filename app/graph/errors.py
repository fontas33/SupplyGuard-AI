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
- McpUnavailable (app/platform/mcp_clients.py, Platform's client, S3b): the MCP server could
  not be reached or did not answer in time. A RuntimeError, NOT an OSError: listed by name.
  McpToolError (the server answered isError: a wrong call) is NOT here: that is a bug, and
  McpProcurement.execute already turns it into ValueError.
A REFUSAL (ActionResult success=False) is not an exception at all: see refusal_reason.
"""

from __future__ import annotations

import httpx
import psycopg
from mcp.shared.exceptions import McpError
from neo4j.exceptions import ServiceUnavailable

from app.contracts import BridgeError
from app.platform.mcp_clients import McpUnavailable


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
    McpUnavailable,
)


class RiskFeedUnavailable(RuntimeError):
    """The external risk feed did not answer (or answered something invalid).

    Not a Retry: the case goes on and shows the risk as UNKNOWN, never as 'no risk'. A RiskFeed
    adapter raises this for its own transport errors only; a bug in it goes up unchanged.
    """

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message if hint is None else f"{message} Hint: {hint}")
        self.hint = hint


def failed_reason(exc: BaseException) -> str:
    """What the state, the audit and the trace keep: the TYPE only, never the text (data)."""
    return f"internal error: {type(exc).__name__}"


def refusal_reason(step: int, op: str, message: str) -> str:
    """ONE text for a write the procurement system REFUSED (success=False: no stored card, an
    approval missing, the cap, the stock). Not a tool error and not a Retry (S3b choice A): the
    same request would get the same refusal. The message is our Platform server's own text."""
    return (
        f"Refused by the procurement system at step {step + 1} ({op}): {message}. "
        "Not a Retry: the same request gets the same refusal; the case needs a new plan."
    )


def internal_error(case_id: str, exc: BaseException) -> BridgeError:
    """ONE text for a bug in WorkflowBridge and FakeBridge (the UI sees the same in both)."""
    return BridgeError(
        f"case {case_id} stopped on an internal error ({type(exc).__name__}) and is "
        "marked failed. Nothing more runs in it.",
        hint="this is a bug, not a temporary error: Retry would repeat it. "
        "The server log has the details; open a new case after the fix",
    )
