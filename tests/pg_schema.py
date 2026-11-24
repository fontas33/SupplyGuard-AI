"""A PostgreSQL schema of its own for a test module (test-only helper). Owner: Platform.

The app's tables (schema public) hold what the procurement MCP wrote during a demo: a test that
reloads or resets them would delete it, and a test that checks them against the CSVs would fail.
So every database test loads the structured tables into its OWN schema, dropped at the end:

    with own_schema("test_knowledge_tools"):
        tools = PostgresInventoryTools()      # every connection of this process uses the schema

PGOPTIONS (read by libpq) makes every new connection of this process, and of a server process
started from it, use the schema: the code under test does not change at all.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def own_schema(name: str) -> Iterator[str]:
    from app.config import get_pg_connection
    from scripts.load_structured import load_all

    if not name.startswith("test_") or not name.isidentifier():
        raise ValueError(f"schema {name!r}: use test_<module>, never an app schema")
    old = os.environ.get("PGOPTIONS")
    with get_pg_connection() as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {name} CASCADE")
        conn.execute(f"CREATE SCHEMA {name}")
        conn.execute(f"SET search_path TO {name}")
        load_all(conn, reset=True)
    os.environ["PGOPTIONS"] = f"-c search_path={name}"
    try:
        yield name
    finally:
        if old is None:
            os.environ.pop("PGOPTIONS", None)
        else:
            os.environ["PGOPTIONS"] = old
        with get_pg_connection() as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {name} CASCADE")
