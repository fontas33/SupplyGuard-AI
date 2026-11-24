"""Which errors of a write tool a Retry can fix. Owner: Workflow.

A tool error (the procurement service is down, a timeout) is temporary: the approved step is
kept and the user gets a Retry card (same hash, same idempotency keys). A bug (TypeError,
KeyError, ValueError) is NOT here: a retry would only repeat it, so it goes up unchanged.

OSError covers ConnectionError and TimeoutError. S3 adds the real drivers' errors one by one
(MCP client, psycopg), each checked against the installed library, never "surely OSError".
"""

from __future__ import annotations

TOOL_ERRORS: tuple[type[Exception], ...] = (OSError,)
