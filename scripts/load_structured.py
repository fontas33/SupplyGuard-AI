"""
Load the operational tables (support-data/structured/*.csv) into PostgreSQL. Owner: Knowledge.

    uv run python scripts/seed.py --only tables      # through the shared seed command
    uv run python scripts/load_structured.py         # this step alone

One table per CSV: same name as the file, same columns, values exactly as delivered
(a blank number or date becomes NULL; a blank text stays '', see cell()). Nothing is
corrected here: the planted data-quality problems (name variants, blank ids, stale counts,
duplicate messages) stay in the data, so the tools can detect and report them. The row
models of app/contracts.py read these tables as they are.

Column types come from the values: BIGINT, NUMERIC or DATE when every filled cell of the
column parses as one, TEXT otherwise. So a column with one odd value (e.g. 'unknown' in
quarantine_lots.release_expected) stays TEXT instead of failing the load.

Safe to run again: each table is dropped and rebuilt in its own transaction, then its row
count is checked against the CSV.
"""

from __future__ import annotations

import csv
import re
import sys
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STRUCTURED_DIR = ROOT / "support-data" / "structured"

# The ground truth of the planted problems: for tests and evaluation, never for the agent.
SKIP = {"data_quality_manifest.csv"}

_INT = re.compile(r"-?\d+")
_NUMBER = re.compile(r"-?\d+(\.\d+)?")


def _is_date(value: str) -> bool:
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


# Tried in this order: the first type every filled cell fits wins.
_TYPES: list[tuple[str, Callable[[str], bool]]] = [
    ("BIGINT", lambda v: _INT.fullmatch(v) is not None),
    ("NUMERIC", lambda v: _NUMBER.fullmatch(v) is not None),
    ("DATE", _is_date),
]


def column_type(values: list[str]) -> str:
    """SQL type of a column from its cells. Blank cells are ignored (they load as NULL)."""
    filled = [v.strip() for v in values if v.strip()]
    if not filled:
        return "TEXT"
    for sql_type, fits in _TYPES:
        if all(fits(v) for v in filled):
            return sql_type
    return "TEXT"


def cell(value: str, sql_type: str) -> str | None:
    """A blank cell is NULL in a number or date column, but stays '' in a TEXT column: a blank
    id (e.g. 15 purchase orders without component_id) reads back exactly as the CSV has it,
    as the row models and the fakes expect."""
    if sql_type != "TEXT" and not value.strip():
        return None
    return value


def read_table(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Columns and rows of one CSV (CRLF as delivered: newline='' lets csv handle it)."""
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def csv_files() -> list[Path]:
    return sorted(p for p in STRUCTURED_DIR.glob("*.csv") if p.name not in SKIP)


def load_table(conn: Any, path: Path) -> int:
    """Drop, create and fill one table from its CSV. Returns the number of rows in Postgres."""
    from psycopg import sql

    columns, rows = read_table(path)
    types = {c: column_type([r[c] for r in rows]) for c in columns}
    table = sql.Identifier(path.stem)
    column_defs = sql.SQL(", ").join(
        sql.SQL("{} {}").format(sql.Identifier(c), sql.SQL(types[c])) for c in columns
    )
    column_names = sql.SQL(", ").join(sql.Identifier(c) for c in columns)
    source = f"support-data/structured/{path.name}"

    with conn.transaction():
        conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(table))
        conn.execute(sql.SQL("CREATE TABLE {} ({})").format(table, column_defs))
        conn.execute(sql.SQL("COMMENT ON TABLE {} IS {}").format(table, sql.Literal(source)))
        with conn.cursor() as cur:
            copy_sql = sql.SQL("COPY {} ({}) FROM STDIN").format(table, column_names)
            with cur.copy(copy_sql) as copy:
                for row in rows:
                    copy.write_row([cell(row[c], types[c]) for c in columns])
        for column in columns:
            if column.endswith("_id"):  # the lookups of the tools: by supplier, component, ...
                conn.execute(
                    sql.SQL("CREATE INDEX ON {} ({})").format(table, sql.Identifier(column))
                )
        count = conn.execute(sql.SQL("SELECT count(*) FROM {}").format(table)).fetchone()[0]

    if count != len(rows):
        raise RuntimeError(f"{path.stem}: {count} rows in Postgres, {len(rows)} in {source}")
    return int(count)


def load_all(conn: Any) -> dict[str, int]:
    """Load every structured CSV. Returns table -> row count."""
    counts = {}
    for path in csv_files():
        counts[path.stem] = load_table(conn, path)
        print(f"  {path.stem:<32} {counts[path.stem]:>5} rows ok")
    return counts


def step_tables(reset: bool) -> None:
    """The seed step. Every run rebuilds the tables, so --reset changes nothing here."""
    from app.config import get_pg_connection

    try:
        conn = get_pg_connection()
    except Exception as exc:
        # DATABASE_URL is not printed: it carries the password.
        raise RuntimeError(
            f"PostgreSQL is not reachable ({type(exc).__name__}). "
            "Hint: docker compose up -d postgres, and wait for (healthy) in docker compose ps."
        ) from exc
    with conn:
        load_all(conn)


if __name__ == "__main__":
    step_tables(reset=False)
