"""Which errors of a write tool a Retry can fix. Owner: Workflow.

A tool error (the procurement service is down, a timeout) is temporary: the approved step is
kept and the user gets a Retry card (same hash, same idempotency keys). A bug (TypeError,
KeyError, ValueError) is NOT here: a retry would only repeat it, so it goes up unchanged.

Each driver's "service is down" error, checked one by one against the installed library
(S3 step 5, tests/graph/test_tool_errors.py), never "surely OSError" (rule 107):
- OSError: ConnectionError, TimeoutError.
- psycopg.OperationalError: Postgres refuses the connection (psycopg_pool.PoolTimeout is one).
  NOT psycopg.Error: that includes ProgrammingError (bad SQL, a missing table) = a bug.
- neo4j ServiceUnavailable: Neo4j is down (a DriverError, not an OSError).
- McpUnavailable (app/platform/mcp_clients.py, Platform's client, S3b): the MCP server could
  not be reached or did not answer in time. A RuntimeError, NOT an OSError: listed by name.
  McpToolError (the server answered isError: a wrong call) is NOT here: that is a bug, and
  McpProcurement.execute already turns it into ValueError.
A REFUSAL (ActionResult success=False) is not an exception at all: see refusal_reason.
S3b: ONE MCP client, Platform's (it wraps the mcp/httpx errors itself): our own client and its
ToolUnavailable are gone, and so are httpx.HTTPError and McpError here.

MODEL_ERRORS: the model provider (Azure OpenAI chat or embeddings) did not answer NOW: a
connection error (openai.APIConnectionError; it covers APITimeoutError and langchain_openai's
OpenAIConnectionError / OpenAITimeoutError, all subclasses, checked in the installed versions),
a rate limit (RateLimitError, 429) or a server error (InternalServerError, 5xx). Temporary, so
NOT a bug: the case is NOT marked failed, it stays at its checkpoint and the user presses again
(the bridge says so; start() with the same case_id, user and message continues it). Before
S5-fix they fell into "stopped on a bug" (eval run 25/11, intake and investigate).
AuthenticationError / NotFoundError / BadRequestError are NOT here: a wrong key, deployment or
request = wrong configuration, like McpMisconfigured; pressing again would repeat it, so a bug.
Not in TOOL_ERRORS on purpose: a TOOL_ERROR in execute is a Retry CARD (an approved plan), and
before the card there is no plan to retry (contracts.Retry needs one; S5-fix choice A).
The evidence agent has its own wider list (agent_evidence.AGENT_ERRORS: every openai.APIError
falls back to deterministic evidence, because the case can go on without the agent).

RISK_FEED_ERRORS: the risk feed is a READ, so its failure is not a Retry but "risk UNKNOWN"
(never "no risk"): the server is down, it answered an error (the third-party service behind
it is down), or an alert does not validate as RiskAlert. Anything else is a bug.
"""

from __future__ import annotations

from collections.abc import Sequence

import psycopg
from neo4j.exceptions import ServiceUnavailable
from openai import APIConnectionError, InternalServerError, RateLimitError
from pydantic import ValidationError

from app.contracts import ActionResult, BridgeError
from app.platform.mcp_clients import McpToolError, McpUnavailable

TOOL_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    psycopg.OperationalError,
    ServiceUnavailable,
    McpUnavailable,
)

MODEL_ERRORS: tuple[type[Exception], ...] = (
    APIConnectionError,
    RateLimitError,
    InternalServerError,
)


class RiskFeedUnavailable(RuntimeError):
    """The external risk feed did not answer (or answered something invalid).

    Not a Retry: the case goes on and shows the risk as UNKNOWN, never as 'no risk'. A RiskFeed
    may raise this for its own transport errors; Platform's McpRiskFeed raises the MCP errors
    listed in RISK_FEED_ERRORS instead. A bug goes up unchanged.
    """

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message if hint is None else f"{message} Hint: {hint}")
        self.hint = hint


RISK_FEED_ERRORS: tuple[type[Exception], ...] = (
    RiskFeedUnavailable,
    McpUnavailable,
    McpToolError,
    ValidationError,
)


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


def execution_status(lines: Sequence[str], results: Sequence[ActionResult]) -> str:
    """Which approved steps ran and which did not, for the report, Done.message and explain:
    after a partial execution the user must see exactly what was written (review PR #19).

    lines = action_line of EVERY approved step, in order; results = the procurement system's
    answers in the same order (shorter when it stopped: the later steps were never sent).
    An executed step names its idempotency key (the proof query finds it in mcp_executions).
    """
    executed: list[str] = []
    not_executed: list[str] = []
    for step, line in enumerate(lines):
        if step >= len(results):
            not_executed.append(f"{line} (not sent)")
            continue
        result = results[step]
        if not result.success:
            not_executed.append(f"{line} (refused: {result.message})")
        elif result.already_executed:
            executed.append(f"{line} (key {result.idempotency_key}, before a restart)")
        else:
            executed.append(f"{line} (key {result.idempotency_key})")
    return (
        f"Executed: {'; '.join(executed) or 'none'}. "
        f"Not executed: {'; '.join(not_executed) or 'none'}."
    )


def refused_with_status(
    step: int, op: str, message: str, lines: Sequence[str], results: Sequence[ActionResult]
) -> str:
    """The ending reason of a refused case: the refusal, then what ran and what did not."""
    return f"{refusal_reason(step, op, message)} {execution_status(lines, results)}"


def gate_reason(exc: Exception) -> str:
    """ONE text for the LAST gate (authorize_execution) stopping a write: the approvals do not
    match this card any more, or a policy (stock, certificate, cap) fails NOW. Block, not Retry:
    nothing was sent, and the same plan would be stopped again; the case needs a new plan."""
    return (
        f"Blocked before any write by the last gate ({type(exc).__name__}): {exc}. "
        "Nothing was sent to the procurement system. Not a Retry: the case needs a new plan."
    )


def internal_error(case_id: str, exc: BaseException) -> BridgeError:
    """ONE text for a bug in WorkflowBridge and FakeBridge (the UI sees the same in both)."""
    return BridgeError(
        f"case {case_id} stopped on an internal error ({type(exc).__name__}) and is "
        "marked failed. Nothing more runs in it.",
        hint="this is a bug, not a temporary error: Retry would repeat it. "
        "The server log has the details; open a new case after the fix",
    )


def model_unavailable(case_id: str, exc: BaseException) -> BridgeError:
    """ONE text for a MODEL_ERROR: temporary, nothing lost, press again (same case)."""
    return BridgeError(
        f"case {case_id}: the model service (Azure OpenAI) did not answer "
        f"({type(exc).__name__}). Nothing was lost and nothing was written.",
        hint="this is temporary, not a bug: press again (send the same message) in a moment; "
        "the case continues from where it stopped",
    )
