"""LangSmith tracing for a case: one thread per case, and no finance-confidential data in traces.

Tracing itself turns on from .env (LANGSMITH_TRACING, LANGSMITH_API_KEY, LANGSMITH_PROJECT,
see app/config.py). This module adds two things (teaching examples 20-21, guide 07 section 5):

- trace_config(): run name, tags and metadata for every graph run, so all runs of a case show as
  ONE thread in LangSmith (thread_id = case_id, the same id as the LangGraph checkpoint).
- redacting_client(): a LangSmith client that removes finance-confidential VALUES from inputs and
  outputs before they leave the process. Traces are read by the whole team, and PRO-10 says
  margins and penalty rates go only to users with the finance-confidential scope.

    with case_tracing():  # the WorkflowBridge does this around every graph.invoke
        graph.invoke(state, trace_config(case_id, user_id="u-pm-01", step="investigate"))

redact_trace walks what LangChain and LangGraph put in a run: dicts and lists, but also messages
and other Pydantic models (the graph state holds HumanMessage, Evidence, IncidentCase), and
dataclasses. Anything else that is not a plain value is sent as its checked text.

Outside the bridge, app.config calls install_redacting_client() at process start, so a LangChain
call of a script or of the eval judge also reaches LangSmith only through the redacting client.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from functools import lru_cache
from typing import TYPE_CHECKING, Any
from uuid import UUID

from pydantic_core import PydanticSerializationError

from app.guardrails.access import FINANCE_PATTERNS, WITHHELD, get_user

if TYPE_CHECKING:
    from langchain_core.runnables import RunnableConfig
    from langsmith import Client

_SENTENCE = re.compile(r"(?<=[.!?\n])\s+")


def _redact_text(text: str) -> str:
    if not any(p.search(text) for p in FINANCE_PATTERNS):
        return text
    parts = _SENTENCE.split(text)
    return " ".join(WITHHELD if any(p.search(s) for p in FINANCE_PATTERNS) else s for s in parts)


_PLAIN = (int, float, bool, Decimal, date, datetime, UUID, Enum, type(None))


def redact_trace(data: Any) -> Any:
    """Walk dicts, lists, strings, Pydantic models (messages, Evidence, the case) and dataclasses.

    A model or dataclass comes back as its dict, redacted: the trace shows the same fields. Any
    other object comes back as its checked text (str), clean or not.
    """
    if isinstance(data, str):
        return _redact_text(data)
    if isinstance(data, _PLAIN):
        return data
    if isinstance(data, dict):
        return {key: redact_trace(value) for key, value in data.items()}
    if isinstance(data, list | tuple | set | frozenset):
        return [redact_trace(value) for value in data]
    if callable(getattr(data, "model_dump", None)):
        try:
            dumped = data.model_dump(mode="json")
        except (PydanticSerializationError, TypeError, ValueError):  # not JSON: its text below
            dumped = None
        if dumped is not None:
            return redact_trace(dumped)
    if dataclasses.is_dataclass(data) and not isinstance(data, type):
        return redact_trace(dataclasses.asdict(data))
    # Always the checked text, never the object: LangSmith serializes an object its own way
    # (to_dict(), dict(), ...), so a clean str() says nothing about what it would send.
    return _redact_text(str(data))


def make_redacting_client(**client_kwargs: Any) -> Client:
    """A LangSmith client that runs redact_trace on every input and output it sends."""
    from langsmith import Client

    return Client(hide_inputs=redact_trace, hide_outputs=redact_trace, **client_kwargs)


@lru_cache
def redacting_client() -> Client:
    """One client per process (its background thread sends the batches)."""
    return make_redacting_client()


def _tracing_enabled() -> bool:
    from langsmith import utils

    return bool(utils.tracing_is_enabled())


def install_redacting_client() -> bool:
    """Make redacting_client() the default LangSmith client of the process. Off: nothing at all.

    case_tracing() covers each graph run of the bridge. This covers what LangChain traces on its
    own, outside it: the ping of check_services, update_state on a skip, the eval judge. app.config
    calls it once at process start, after .env is loaded. Returns whether it installed the client.
    """
    if not _tracing_enabled():
        return False
    import langsmith

    langsmith.configure(client=redacting_client())
    return True


@contextmanager
def case_tracing() -> Iterator[None]:
    """Every run inside goes to LangSmith through redacting_client(), or nowhere.

    Off (LANGSMITH_TRACING not true): nothing is created and nothing is sent. On: the redacting
    client replaces the default one, so a finance value never leaves the process (PRO-10).
    """
    if not _tracing_enabled():
        yield
        return
    from langsmith import tracing_context

    with tracing_context(client=redacting_client(), enabled=True):
        yield


def trace_config(case_id: str, *, user_id: str, step: str | None = None) -> RunnableConfig:
    """Config for graph.invoke / stream: the case is the LangSmith and the checkpoint thread."""
    user = get_user(user_id)
    tags = ["supplyguard", f"role:{user.role.value}"] + ([f"step:{step}"] if step else [])
    return {
        "run_name": f"case {case_id}" + (f" / {step}" if step else ""),
        "tags": tags,
        "metadata": {
            "case_id": case_id,
            "thread_id": case_id,
            "user_id": user_id,
            "role": user.role.value,
        },
        "configurable": {"thread_id": case_id},
    }
