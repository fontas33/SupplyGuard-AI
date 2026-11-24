"""scripts/load_structured.py (Owner: Knowledge).

The first tests need no database. The @pytest.mark.db ones load the real tables (skipped with a
hint when PostgreSQL is not running) and check the golden MC-17 numbers with plain SQL.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from pg_schema import own_schema

from scripts.load_structured import cell, column_type, csv_files, load_all


def test_column_type_picks_the_narrowest_type_every_cell_fits() -> None:
    assert column_type(["1", "20", ""]) == "BIGINT"
    assert column_type(["1", "2.50"]) == "NUMERIC"
    assert column_type(["2026-10-19", ""]) == "DATE"
    assert column_type(["2026-10-19", "unknown"]) == "TEXT"  # quarantine release_expected
    assert column_type(["S001", "S002"]) == "TEXT"
    assert column_type(["", " "]) == "TEXT"
    assert column_type(["2026-02-30"]) == "TEXT"  # not a real date


def test_blank_is_null_only_in_number_and_date_columns() -> None:
    assert cell("", "DATE") is None
    assert cell(" ", "BIGINT") is None
    assert cell("", "TEXT") == ""  # blank ids stay '' as in the CSV
    assert cell("Atlas ", "TEXT") == "Atlas "  # values are never trimmed


def test_every_structured_csv_is_loaded_except_the_manifest() -> None:
    names = {p.name for p in csv_files()}
    assert len(names) == 19
    assert "data_quality_manifest.csv" not in names
    assert {"inventory.csv", "purchase_orders.csv", "suppliers.csv"} <= names


@pytest.fixture(scope="module")
def conn() -> Iterator[Any]:
    """Own schema (tests/pg_schema.py): running pytest never resets the app's tables."""
    from app.config import get_pg_connection

    with own_schema("test_load_structured"), get_pg_connection() as connection:
        yield connection


TABLES = [p.stem for p in csv_files()]


def _table_oids(conn: Any) -> dict[str, int]:
    """A dropped and re-created table gets a new oid: same oids = nothing was rebuilt."""
    rows = conn.execute(
        "SELECT relname, oid FROM pg_class WHERE relkind = 'r' AND relname = ANY(%s)"
        " AND relnamespace = current_schema()::regnamespace",
        (TABLES,),
    ).fetchall()
    return {name: int(oid) for name, oid in rows}


@pytest.mark.db
def test_a_second_load_leaves_the_tables_untouched(conn: Any) -> None:
    before = _table_oids(conn)
    assert len(before) == 19
    assert load_all(conn) == load_all(conn)
    assert _table_oids(conn) == before


@pytest.mark.db
def test_rows_written_by_the_app_are_never_dropped_without_reset(conn: Any) -> None:
    conn.execute("INSERT INTO reservations VALUES ('MC-1', 'W-HUB', 'CO-TEST', 1)")
    try:
        with pytest.raises(RuntimeError, match="--reset"):
            load_all(conn)
        (kept,) = conn.execute(
            "SELECT count(*) FROM reservations WHERE customer_order_id = 'CO-TEST'"
        ).fetchone()
        assert kept == 1  # the error changed nothing
    finally:
        load_all(conn, reset=True)
    assert conn.execute("SELECT count(*) FROM reservations").fetchone()[0] == 6


@pytest.mark.db
@pytest.mark.parametrize(
    ("table", "column", "sql_type"),
    [
        ("customer_orders", "due_date", "date"),
        ("customer_orders", "unit_price_eur", "numeric"),
        ("purchase_orders", "qty", "bigint"),
        ("purchase_orders", "actual_delivery_date", "date"),
        ("quarantine_lots", "release_expected", "text"),
        ("inventory", "usable", "bigint"),
        ("suppliers", "certification_expiry", "date"),
    ],
)
def test_critical_column_types(conn: Any, table: str, column: str, sql_type: str) -> None:
    (found,) = conn.execute(
        "SELECT data_type FROM information_schema.columns WHERE table_schema = current_schema()"
        " AND table_name = %s"
        " AND column_name = %s",
        (table, column),
    ).fetchone()
    assert found == sql_type


@pytest.mark.db
def test_no_id_column_is_numeric(conn: Any) -> None:
    numeric_ids = conn.execute(
        "SELECT table_name, column_name FROM information_schema.columns"
        " WHERE table_schema = current_schema() AND table_name = ANY(%s)"
        " AND column_name LIKE '%%\\_id' AND data_type <> 'text'",
        (TABLES,),
    ).fetchall()
    assert numeric_ids == []


@pytest.mark.db
def test_golden_mc17_stock(conn: Any) -> None:
    row = conn.execute(
        "SELECT sum(on_hand), sum(reserved), sum(quarantined), sum(usable)"
        " FROM inventory WHERE component_id = 'MC-17'"
    ).fetchone()
    assert [int(v) for v in row] == [5200, 1400, 600, 3200]  # SUM() gives Decimal


@pytest.mark.db
def test_golden_77_open_orders_within_60_days(conn: Any) -> None:
    (count,) = conn.execute(
        "SELECT count(*) FROM customer_orders WHERE status = 'open'"
        " AND due_date <= date '2026-10-19' + 60 AND product_id IN"
        " (SELECT product_id FROM bill_of_materials WHERE component_id = 'MC-17')"
    ).fetchone()
    assert count == 77


@pytest.mark.db
def test_planted_problems_stay_in_the_data(conn: Any) -> None:
    (blank,) = conn.execute(
        "SELECT count(*) FROM purchase_orders WHERE component_id = ''"
    ).fetchone()
    assert blank == 15  # blank text is '', not NULL
    (atlas,) = conn.execute("SELECT count(*) FROM suppliers WHERE name LIKE 'Atlas%%'").fetchone()
    assert atlas == 2  # Atlas Components and Atlas Logistik: ambiguous on purpose
