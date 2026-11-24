"""Which errors of a write tool a Retry can fix. Owner: Workflow.

A tool error (the procurement service is down, a timeout) is temporary: the approved step is
kept and the user gets a Retry card (same hash, same idempotency keys). A bug (TypeError,
KeyError, ValueError) is NOT here: a retry would only repeat it, so it goes up unchanged.

OSError covers ConnectionError and TimeoutError. S3 adds the real drivers' errors one by one
(MCP client, psycopg), each checked against the installed library, never "surely OSError".
"""

from __future__ import annotations

TOOL_ERRORS: tuple[type[Exception], ...] = (OSError,)


class RiskFeedUnavailable(RuntimeError):
    """The external risk feed did not answer (or answered something invalid).

    Not a Retry: the case goes on and shows the risk as UNKNOWN, never as 'no risk'. A RiskFeed
    adapter raises this for its own transport errors only; a bug in it goes up unchanged.
    """

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message if hint is None else f"{message} Hint: {hint}")
        self.hint = hint
