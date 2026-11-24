"""Which errors of a write tool a Retry can fix. Owner: Workflow.

A tool error (the procurement service is down, a timeout) is temporary: the approved step is
kept and the user gets a Retry card (same hash, same idempotency keys). A bug (TypeError,
KeyError, ValueError) is NOT here: a retry would only repeat it, so it goes up unchanged.

OSError covers ConnectionError and TimeoutError. S3 adds the real drivers' errors one by one
(MCP client, psycopg), each checked against the installed library, never "surely OSError".
"""

from __future__ import annotations

from app.contracts import BridgeError

TOOL_ERRORS: tuple[type[Exception], ...] = (OSError,)


def failed_reason(exc: BaseException) -> str:
    """What the state, the audit and the trace keep: the TYPE only, never the text (data)."""
    return f"internal error: {type(exc).__name__}"


def internal_error(case_id: str, exc: BaseException) -> BridgeError:
    """ONE text for a bug in WorkflowBridge and FakeBridge (the UI sees the same in both)."""
    return BridgeError(
        f"case {case_id} stopped on an internal error ({type(exc).__name__}) and is "
        "marked failed. Nothing more runs in it.",
        hint="this is a bug, not a temporary error: Retry would repeat it. "
        "The server log has the details; open a new case after the fix",
    )
