"""Shared pytest setup.

- Tests never upload traces, even if your .env turns tracing on.
- Tests marked @pytest.mark.db / @pytest.mark.neo4j need a running database. When it is
  not running they are SKIPPED with a hint, instead of failing with a connection error
  (Platform). Start everything with: docker compose up -d postgres neo4j chroma
"""

from __future__ import annotations

import os
import socket
from collections.abc import Iterator
from functools import cache
from urllib.parse import urlparse

import pytest
from langsmith import tracing_context

# Before any test imports app.config: with tracing on in .env, app.config would create the
# LangSmith client at import (Quality's redacting client), and its thread calls the API.
for _name in (
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_V2",
    "LANGCHAIN_TRACING_V2",
    "LANGCHAIN_TRACING",
):
    os.environ[_name] = "false"


@pytest.fixture(autouse=True)
def no_remote_tracing(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Tests never upload traces, even if your .env turns tracing on (same idea as p07).

    The env var alone is not enough: langsmith reads LANGSMITH_TRACING once and caches it, so a
    test that invokes a graph or an agent directly still traced (review #22). tracing_context
    wins over the cache. The env var stays for child processes (the MCP servers in tests)."""
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    with tracing_context(enabled=False):
        yield


@cache
def postgres_is_up() -> bool:
    import psycopg

    from app.config import DATABASE_URL

    try:
        with psycopg.connect(DATABASE_URL, connect_timeout=2):
            return True
    except psycopg.Error:
        return False


@cache
def neo4j_is_up() -> bool:
    from app.config import NEO4J_URI

    url = urlparse(NEO4J_URI)
    try:
        with socket.create_connection((url.hostname or "localhost", url.port or 7687), timeout=2):
            return True
    except OSError:
        return False


@cache
def chroma_is_up() -> bool:
    from app.config import CHROMA_HOST, CHROMA_PORT

    try:
        with socket.create_connection((CHROMA_HOST, CHROMA_PORT), timeout=2):
            return True
    except OSError:
        return False


# marker -> (check, name shown to the user, docker compose service)
NEEDS = {
    "db": (postgres_is_up, "PostgreSQL", "postgres"),
    "neo4j": (neo4j_is_up, "Neo4j", "neo4j"),
    "chroma": (chroma_is_up, "ChromaDB", "chroma"),
}


def pytest_runtest_setup(item: pytest.Item) -> None:
    for marker, (is_up, name, service) in NEEDS.items():
        if item.get_closest_marker(marker) and not is_up():
            pytest.skip(f"{name} is not running: start it with `docker compose up -d {service}`")
