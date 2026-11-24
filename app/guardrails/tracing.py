"""LangSmith tracing for a case: one thread per case, and no finance-confidential data in traces.

Tracing itself turns on from .env (LANGSMITH_TRACING, LANGSMITH_API_KEY, LANGSMITH_PROJECT,
see app/config.py). This module adds two things (teaching examples 20-21, guide 07 section 5):

- trace_config(): run name, tags and metadata for every graph run, so all runs of a case show as
  ONE thread in LangSmith (thread_id = case_id, the same id as the LangGraph checkpoint).
- redacting_client(): a LangSmith client that removes finance-confidential VALUES from inputs and
  outputs before they leave the process. Traces are read by the whole team, and PRO-10 says
  margins and penalty rates go only to users with the finance-confidential scope.

    from langsmith import tracing_context
    with tracing_context(client=redacting_client()):
        graph.invoke(state, trace_config(case_id, user_id="u-pm-01", step="investigate"))
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import TYPE_CHECKING, Any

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


def redact_trace(data: Any) -> Any:
    """Walk dicts, lists and strings; other values are kept as they are."""
    if isinstance(data, str):
        return _redact_text(data)
    if isinstance(data, dict):
        return {key: redact_trace(value) for key, value in data.items()}
    if isinstance(data, list | tuple):
        return type(data)(redact_trace(value) for value in data)
    return data


@lru_cache
def redacting_client() -> Client:
    from langsmith import Client

    return Client(hide_inputs=redact_trace, hide_outputs=redact_trace)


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
