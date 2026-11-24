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

Safe to run again, and it never destroys what the app wrote (the procurement MCP adds
purchase orders and transfers to these tables):
  table missing                        -> created and filled (one transaction per table)
  same columns and row count as CSV    -> "already loaded", left untouched
  different                            -> error with a hint; nothing is changed
  --reset                              -> dropped and rebuilt from the CSV
After every load the row count is checked against the CSV.

For SQL readers: a blank text cell is '' (not NULL), and SUM() of a BIGINT returns Decimal.
"""

from __future__ import annotations

import csv
import re
import sys
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from psycopg import Connection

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


def current_shape(conn: Connection[Any], table: str) -> tuple[list[str], int] | None:
    """Columns and row count of an existing table, or None when it does not exist."""
    from psycopg import sql

    columns = [
        r[0]
        for r in conn.execute(
            "SELECT column_name FROM information_schema.columns"
            " WHERE table_schema = current_schema() AND table_name = %s"
            " ORDER BY ordinal_position",
            (table,),
        ).fetchall()
    ]
    if not columns:
        return None
    return columns, _count(conn, sql.Identifier(table))


def _count(conn: Connection[Any], table: Any) -> int:
    from psycopg import sql

    row = conn.execute(sql.SQL("SELECT count(*) FROM {}").format(table)).fetchone()
    assert row is not None  # count(*) always returns one row
    return int(row[0])


def load_table(conn: Connection[Any], path: Path, reset: bool = False) -> int:
    """Create and fill one table from its CSV, unless it is already loaded (see the module
    docstring). Returns the number of rows in Postgres."""
    from psycopg import sql

    columns, rows = read_table(path)
    shape = None if reset else current_shape(conn, path.stem)
    if shape == (columns, len(rows)):
        print(f"  {path.stem:<32} {len(rows):>5} rows, already loaded")
        return len(rows)
    if shape is not None:
        raise RuntimeError(
            f"{path.stem}: Postgres has {shape[1]} rows and columns {shape[0]}, but "
            f"support-data has {len(rows)} rows and columns {columns}. Nothing was changed. "
            "Hint: uv run python scripts/seed.py --only tables --reset rebuilds it from the "
            "CSV (and deletes what the app wrote there, e.g. purchase orders)."
        )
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
        count = _count(conn, table)

    if count != len(rows):
        raise RuntimeError(f"{path.stem}: {count} rows in Postgres, {len(rows)} in {source}")
    print(f"  {path.stem:<32} {count:>5} rows ok")
    return count


def load_all(conn: Connection[Any], reset: bool = False) -> dict[str, int]:
    """Load every structured CSV. Returns table -> row count."""
    return {path.stem: load_table(conn, path, reset) for path in csv_files()}


def step_tables(reset: bool) -> None:
    """The seed step. --reset rebuilds every table from the CSVs."""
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
        load_all(conn, reset)


if __name__ == "__main__":
    step_tables(reset=False)
