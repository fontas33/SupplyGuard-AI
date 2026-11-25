"""No LangSmith from tests: .env may say LANGSMITH_TRACING=true, and a test that calls a graph
or an agent directly (not through the bridge) would upload its runs (rule: tests never need
network). Every test here runs inside tracing_context(enabled=False)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from langsmith import tracing_context


@pytest.fixture(autouse=True)
def no_langsmith() -> Iterator[None]:
    with tracing_context(enabled=False):
        yield
