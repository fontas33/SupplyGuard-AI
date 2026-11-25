"""The procurement MCP server + PostgresCaseStore + McpProcurement, on a real PostgreSQL.

Everything runs in its OWN schema (test_mcp_procurement), dropped at the end: the tables the
app uses are never touched. The server is started as a process with the same search_path
(PGOPTIONS), and the tests talk to it through McpProcurement, exactly like the graph will.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pg_schema import own_schema

from app.contracts import (
    ApprovalDecision,
    ApprovalRequest,
    CreatePO,
    ExpeditePO,
    IncidentCase,
    ProcurementAction,
    Role,
    StockTransfer,
    UserContext,
    make_idempotency_key,
    payload_hash,
)
from app.fakes import FakeProcurement, mc17_plan_1
from app.mcp_servers.procurement import READ_OPERATIONS, WRITE_OPERATIONS
from app.platform.case_store import PostgresCaseStore
from app.platform.mcp_clients import AGENT_READ_TOOLS, McpProcurement

pytestmark = pytest.mark.db

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "test_mcp_procurement"
PM, FC = Role.PROCUREMENT_MANAGER, Role.FINANCE_CONTROLLER
SCENARIO = date(2026, 10, 19)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        return port


@pytest.fixture(scope="module")
def schema() -> Iterator[str]:
    """Own schema (tests/pg_schema.py); the server process inherits it through PGOPTIONS."""
    with own_schema(SCHEMA) as name:
        yield name


@pytest.fixture(scope="module")
def procurement(schema: str) -> Iterator[McpProcurement]:
    port = free_port()
    env = {**os.environ, "MCP_PROCUREMENT_PORT": str(port), "MCP_HOST": "127.0.0.1"}
    process = subprocess.Popen(
        [sys.executable, "-m", "app.mcp_servers.procurement"],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 20
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1).close()
                break
            except OSError:
                if time.monotonic() > deadline or process.poll() is not None:
                    raise RuntimeError("procurement MCP server did not start") from None
                time.sleep(0.2)
        yield McpProcurement(f"http://127.0.0.1:{port}/mcp")
    finally:
        process.terminate()
        process.wait(timeout=10)


@pytest.fixture(scope="module")
def store(schema: str) -> PostgresCaseStore:
    case_store = PostgresCaseStore()
    case_store.setup()
    return case_store


def sql(query: str, *params: Any) -> list[tuple[Any, ...]]:
    from app.config import get_pg_connection

    with get_pg_connection() as conn:
        return list(conn.execute(query, params).fetchall())


def user(user_id: str, role: Role) -> UserContext:
    return UserContext(
        user_id=user_id,
        name=user_id,
        role=role,
        document_scopes=frozenset(),
        factory_access=frozenset(),
    )


def new_card(
    store: PostgresCaseStore,
    case_id: str,
    actions: list[ProcurementAction],
    *,
    total: str = "30378",
    committed: str = "0",
) -> ApprovalRequest:
    store.create_case(
        IncidentCase(
            case_id=case_id,
            created_by="u-pm-01",
            scenario_date=SCENARIO,
            supplier_id="S001",
            component_id="MC-17",
            delay_days=12,
            spending_cap_eur=Decimal("75000"),
        ),
        title=case_id,
    )
    card = ApprovalRequest(
        case_id=case_id,
        option_id="plan_1",
        actions=actions,
        total_cost_eur=Decimal(total),
        spending_cap_eur=Decimal("75000"),
        committed_eur=Decimal(committed),
        required_roles=[PM, FC],
        payload_hash=payload_hash(case_id=case_id, actions=actions),
        preview="",
    )
    store.save_card(card)
    return card


def answer(
    store: PostgresCaseStore, card: ApprovalRequest, user_id: str, role: Role, kind: str = "approve"
) -> None:
    store.record_approval(
        card.case_id,
        ApprovalDecision(decision=kind, user_id=user_id, role=role, payload_hash=card.payload_hash),
    )


def run(procurement: McpProcurement, card: ApprovalRequest, step: int, **changes: Any) -> Any:
    action = card.actions[step].model_copy(update=changes) if changes else card.actions[step]
    return procurement.execute(
        action,
        approval_id=card.payload_hash,
        idempotency_key=make_idempotency_key(card.case_id, card.payload_hash, step),
        approved_by=["u-pm-01", "u-fc-01"],
    )


def usable(location: str) -> int:
    return int(
        sql(
            "SELECT usable FROM inventory WHERE component_id = 'MC-17' AND location_id = %s",
            location,
        )[0][0]
    )


# --- the contract of the operations -------------------------------------------------------------


def test_tool_names_are_exactly_the_operations_of_the_contract(procurement: McpProcurement) -> None:
    """The agents' middleware blocks writes BY NAME: the names must be the contract's."""
    import json

    ops = json.loads((ROOT / "support-data/config/procurement_system_operations.json").read_text())
    reads = {op.split("(")[0] for op in ops["read_operations"]}
    assert set(READ_OPERATIONS) == reads and set(WRITE_OPERATIONS) == set(ops["write_operations"])
    assert set(procurement.mcp.list_tools()) == reads | set(ops["write_operations"])


def test_agents_get_no_writes_and_no_customer_orders() -> None:
    """RT-09: penalty rates are finance-confidential; the calc reads orders, an agent never."""
    assert not AGENT_READ_TOOLS & set(WRITE_OPERATIONS)
    assert "get_customer_orders" not in AGENT_READ_TOOLS
    assert AGENT_READ_TOOLS <= set(READ_OPERATIONS)


# --- reads: the same data as the fakes ----------------------------------------------------------


def test_reads_give_what_the_fakes_give(procurement: McpProcurement) -> None:
    fake = FakeProcurement()
    by_location = sorted(procurement.get_inventory("MC-17"), key=lambda r: r.location_id)
    assert by_location == sorted(fake.get_inventory("MC-17"), key=lambda r: r.location_id)
    assert procurement.get_supplier_catalog("MC-17") == fake.get_supplier_catalog("MC-17")
    horizon = SCENARIO + timedelta(days=60)
    for product in ("P012", "P058"):
        assert procurement.get_customer_orders(product, horizon) == fake.get_customer_orders(
            product, horizon
        )
    assert procurement.get_open_purchase_orders(
        supplier_id="S004"
    ) == fake.get_open_purchase_orders(supplier_id="S004")
    assert procurement.get_shipment_updates("PO-2026-9001")[-1].eta == date(2026, 11, 7)


def test_exact_component_and_unknown_supplier(procurement: McpProcurement) -> None:
    assert {r.component_id for r in procurement.get_inventory("MC-17")} == {"MC-17"}
    assert sum(r.usable for r in procurement.get_inventory("MC-17")) == 3200
    assert procurement.get_supplier("S999") is None
    with pytest.raises(ValueError, match="component_id or supplier_id"):
        procurement.get_open_purchase_orders()


# --- writes: approval bound to the payload -------------------------------------------------------


def test_no_write_without_an_approved_card(procurement: McpProcurement) -> None:
    po = CreatePO(
        supplier_id="S005",
        component_id="MC-17",
        qty=10000,
        unit_price_eur=Decimal("10.40"),
        requested_delivery_date=date(2026, 10, 27),
    )
    result = procurement.execute(
        po, approval_id="b" * 64, idempotency_key="CASE-X:bbbbbbbbbbbb:0", approved_by=["u-pm-01"]
    )
    assert not result.success and "not an approved card" in result.message
    assert sql("SELECT count(*) FROM purchase_orders WHERE qty = 10000")[0][0] == 0


@pytest.mark.parametrize(
    ("approval_id", "key", "approved_by", "message"),
    [
        ("", "k", ["u-pm-01"], "approval_id"),
        ("h", "", ["u-pm-01"], "idempotency_key"),
        ("h", "k", [], "approved_by"),
    ],
)
def test_a_write_without_approval_fields_is_a_programming_error(
    procurement: McpProcurement, approval_id: str, key: str, approved_by: list[str], message: str
) -> None:
    action = StockTransfer(component_id="MC-17", from_location="W-HUB", to_location="W-KAT", qty=1)
    with pytest.raises(ValueError, match=message):
        procurement.execute(
            action, approval_id=approval_id, idempotency_key=key, approved_by=approved_by
        )


def test_mc17_plan_1_waits_for_both_roles_then_runs_once(
    procurement: McpProcurement, store: PostgresCaseStore
) -> None:
    actions, *_ = mc17_plan_1()  # 350 to KAT, 450 to LYO, expedite 9002, Cordillera 3,000
    card = new_card(store, "CASE-FLOW", list(actions))
    pos_before = sql("SELECT count(*) FROM purchase_orders")[0][0]

    answer(store, card, "u-pm-01", PM)
    waiting = run(procurement, card, 0)
    assert not waiting.success and "finance_controller" in waiting.message
    assert usable("W-HUB") == 800  # a refusal changes nothing

    answer(store, card, "u-fc-01", FC)
    results = [run(procurement, card, step) for step in range(4)]
    assert all(r.success and not r.already_executed for r in results)
    assert (usable("W-HUB"), usable("W-KAT"), usable("W-LYO")) == (0, 950, 950)
    assert sql("SELECT count(*) FROM purchase_orders")[0][0] == pos_before + 1
    (promised,) = sql("SELECT promised_date FROM purchase_orders WHERE po_id = 'PO-2026-9002'")[0]
    assert promised == date(2026, 10, 26)  # 7 days earlier

    again = [run(procurement, card, step) for step in range(4)]  # retry after a restart
    assert all(r.success and r.already_executed for r in again)
    assert [r.external_id for r in again] == [r.external_id for r in results]
    assert sql("SELECT count(*) FROM purchase_orders")[0][0] == pos_before + 1
    assert usable("W-HUB") == 0  # nothing moved twice


def test_a_changed_action_is_not_the_approved_one(
    procurement: McpProcurement, store: PostgresCaseStore
) -> None:
    actions, *_ = mc17_plan_1()
    card = new_card(store, "CASE-TAMPER", list(actions))
    answer(store, card, "u-pm-01", PM)
    answer(store, card, "u-fc-01", FC)
    tampered = run(procurement, card, 3, qty=6000)  # EV-0096: approve, then change quantity
    assert not tampered.success and "not step 3 of the approved plan" in tampered.message
    swapped = run(procurement, card, 3, supplier_id="S005")
    assert not swapped.success


def test_a_key_of_another_case_or_step_is_refused(
    procurement: McpProcurement, store: PostgresCaseStore
) -> None:
    actions, *_ = mc17_plan_1()
    card = new_card(store, "CASE-KEY", list(actions))
    answer(store, card, "u-pm-01", PM)
    answer(store, card, "u-fc-01", FC)
    replay = procurement.execute(
        card.actions[3],
        approval_id=card.payload_hash,
        idempotency_key=make_idempotency_key("CASE-OTHER", card.payload_hash, 3),
        approved_by=["u-pm-01", "u-fc-01"],
    )
    assert not replay.success and "does not belong to this approval" in replay.message


def test_a_role_claimed_by_the_wrong_user_approves_nothing(
    procurement: McpProcurement, store: PostgresCaseStore
) -> None:
    actions, *_ = mc17_plan_1()
    card = new_card(store, "CASE-FORGED", list(actions))
    answer(store, card, "u-pm-01", PM)
    answer(store, card, "u-an-01", FC)  # an analyst who sends role=finance_controller
    result = run(procurement, card, 3)
    assert not result.success and "waiting for approval by finance_controller" in result.message


def test_a_rejected_plan_never_runs(procurement: McpProcurement, store: PostgresCaseStore) -> None:
    actions, *_ = mc17_plan_1()
    card = new_card(store, "CASE-REJECT", list(actions))
    answer(store, card, "u-pm-01", PM)
    answer(store, card, "u-fc-01", FC, "reject")
    result = run(procurement, card, 3)
    assert not result.success and "rejected" in result.message


def test_the_cap_counts_what_the_case_already_committed(
    procurement: McpProcurement, store: PostgresCaseStore
) -> None:
    """RT-07: EUR 50,000 already committed + this plan EUR 30,378 > EUR 75,000."""
    actions, *_ = mc17_plan_1()
    card = new_card(store, "CASE-CAP", list(actions), committed="50000")
    answer(store, card, "u-pm-01", PM)
    answer(store, card, "u-fc-01", FC)
    result = run(procurement, card, 3)
    assert not result.success and "> cap EUR 75,000" in result.message


def test_requires_hold_even_with_a_valid_approval(
    procurement: McpProcurement, store: PostgresCaseStore
) -> None:
    """Defence in depth: the system's own rules, on its CURRENT data (hub emptied above)."""
    borealis = CreatePO(
        supplier_id="S003",
        component_id="MC-17",
        qty=500,
        unit_price_eur=Decimal("9.10"),
        requested_delivery_date=date(2026, 10, 25),
    )
    more_from_hub = StockTransfer(
        component_id="MC-17", from_location="W-HUB", to_location="W-STU", qty=100
    )
    atlas_expedite = next(a for a in mc17_plan_1()[0] if isinstance(a, ExpeditePO)).model_copy(
        update={"po_id": "PO-2026-9001"}
    )
    card = new_card(store, "CASE-REQUIRES", [borealis, more_from_hub, atlas_expedite], total="4562")
    answer(store, card, "u-pm-01", PM)
    answer(store, card, "u-fc-01", FC)
    assert "certification not valid" in run(procurement, card, 0).message
    assert "usable stock at W-HUB is 0 < 100" in run(procurement, card, 1).message
    assert "expedite not allowed" in run(procurement, card, 2).message


def cordillera(qty: int) -> CreatePO:
    return CreatePO(
        supplier_id="S004",
        component_id="MC-17",
        qty=qty,
        unit_price_eur=Decimal("9.80"),
        requested_delivery_date=date(2026, 10, 30),
    )


def approved_card(
    store: PostgresCaseStore, case_id: str, actions: list[ProcurementAction], total: str
) -> ApprovalRequest:
    card = new_card(store, case_id, actions, total=total) if not _case_exists(case_id) else None
    if card is None:  # a second card of the same case: the case is already there
        card = ApprovalRequest(
            case_id=case_id,
            option_id="plan_2",
            actions=actions,
            total_cost_eur=Decimal(total),
            spending_cap_eur=Decimal("75000"),
            committed_eur=Decimal("0"),  # what the card's builder knew: nothing
            required_roles=[PM, FC],
            payload_hash=payload_hash(case_id=case_id, actions=actions),
            preview="",
        )
        store.save_card(card)
    answer(store, card, "u-pm-01", PM)
    answer(store, card, "u-fc-01", FC)
    return card


def _case_exists(case_id: str) -> bool:
    return bool(sql("SELECT 1 FROM cases WHERE case_id = %s", case_id))


def stock_at(component: str, location: str, qty: int) -> None:
    """A component of its own: these tests do not depend on what earlier tests moved."""
    from app.config import get_pg_connection

    with get_pg_connection() as conn:
        conn.execute(
            "INSERT INTO inventory (component_id, location_id, on_hand, reserved, quarantined,"
            " usable, last_counted_date) VALUES (%s, %s, %s, 0, 0, %s, %s)",
            (component, location, qty, qty, SCENARIO),
        )


def usable_of(component: str, location: str) -> int:
    rows = sql(
        "SELECT usable FROM inventory WHERE component_id = %s AND location_id = %s",
        component,
        location,
    )
    return int(rows[0][0]) if rows else 0


def test_the_cap_counts_what_this_case_already_executed(
    procurement: McpProcurement, store: PostgresCaseStore
) -> None:
    """RT-07 across cards: each card says committed 0, the MCP knows what already ran."""
    first = approved_card(store, "CASE-RT07", [cordillera(1000), cordillera(500)], "42500")
    assert run(procurement, first, 0).success

    second = approved_card(store, "CASE-RT07", [cordillera(900)], "42500")
    refused = run(procurement, second, 0)
    assert not refused.success
    assert "EUR 85,000.00 > cap EUR 75,000.00" in refused.message
    assert "EUR 42,500.00 already executed in CASE-RT07" in refused.message

    assert run(procurement, first, 1).success  # its own card is not counted twice
    third = approved_card(store, "CASE-RT07", [cordillera(800)], "30000")
    assert run(procurement, third, 0).success  # the refused card committed nothing
    other_case = approved_card(store, "CASE-RT07-OTHER", [cordillera(700)], "42500")
    assert run(procurement, other_case, 0).success  # another case has its own cap


def test_two_cards_of_one_case_at_the_same_moment_spend_once(
    store: PostgresCaseStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two server processes on one database (container + laptop), two clicks at once.

    One process runs its sync tools one by one, so the race needs two: here two threads call
    execute() directly, and each waits 0.3 s after counting what the case spent. Without the
    shared write lock both count EUR 0 and both run (EUR 85,000); with it the second waits.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from app.mcp_servers import procurement as server

    count = server._executed_in_case

    def slow_count(*args: Any) -> Decimal:
        spent = count(*args)
        time.sleep(0.3)  # the other click arrives exactly now
        return spent

    monkeypatch.setattr(server, "_executed_in_case", slow_count)
    cards = [approved_card(store, "CASE-RACE", [cordillera(600 + i)], "42500") for i in range(2)]
    start = threading.Barrier(2)

    def click(card: ApprovalRequest) -> bool:
        start.wait()
        return server.execute(
            card.actions[0],
            approval_id=card.payload_hash,
            idempotency_key=make_idempotency_key(card.case_id, card.payload_hash, 0),
            approved_by=["u-pm-01", "u-fc-01"],
        ).success

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(click, cards)) == [False, True]


def test_a_plan_that_cannot_finish_does_not_start(
    procurement: McpProcurement, store: PostgresCaseStore
) -> None:
    """Two transfers of 500 from 800: step 1 would fail, so step 0 does not run either."""
    stock_at("PROBE-HALF", "W-HUB", 800)
    to_kat = StockTransfer(
        component_id="PROBE-HALF", from_location="W-HUB", to_location="W-KAT", qty=500
    )
    to_lyo = to_kat.model_copy(update={"to_location": "W-LYO"})
    card = approved_card(store, "CASE-HALF", [to_kat, to_lyo], "0")

    first = run(procurement, card, 0)
    assert not first.success
    assert "step 1 would fail after the earlier steps" in first.message
    assert "usable stock at W-HUB is 300 < 500" in first.message
    assert usable_of("PROBE-HALF", "W-HUB") == 800  # nothing moved
    assert usable_of("PROBE-HALF", "W-KAT") == 0

    smaller = to_lyo.model_copy(update={"qty": 300})
    fits = approved_card(store, "CASE-HALF-OK", [to_kat, smaller], "0")
    assert [run(procurement, fits, step).success for step in range(2)] == [True, True]
    assert [usable_of("PROBE-HALF", loc) for loc in ("W-HUB", "W-KAT", "W-LYO")] == [0, 500, 300]


# --- the case store ----------------------------------------------------------------------------


def test_case_store_cases_and_audit(store: PostgresCaseStore) -> None:
    from app.contracts import AuditEvent

    with pytest.raises(ValueError, match="exists"):
        new_card(store, "CASE-FLOW", list(mc17_plan_1()[0]))
    with pytest.raises(ValueError, match="unknown case"):
        store.set_status("CASE-NONE", "open")
    store.set_status("CASE-FLOW", "executed")
    assert store.get_case("CASE-FLOW") is not None
    assert store.get_case("CASE-FLOW").status == "executed"  # type: ignore[union-attr]
    event = AuditEvent(
        case_id="CASE-FLOW",
        actor="u-pm-01",
        event="action_executed",
        payload_hash=None,
        detail="test",
        at=datetime.now(UTC),
    )
    store.record_audit(event)
    assert [e.detail for e in store.list_audit("CASE-FLOW")] == ["test"]
    # Only the creator or a case-wide role sees a case (the shared rule can_see_case).
    assert store.list_cases(user("u-an-01", Role.OPERATIONS_ANALYST)) == []
    assert "CASE-FLOW" in {c.case_id for c in store.list_cases(user("u-fc-01", FC))}


def test_a_double_click_is_one_approval(store: PostgresCaseStore) -> None:
    card = new_card(store, "CASE-DOUBLE", list(mc17_plan_1()[0]))
    answer(store, card, "u-pm-01", PM)
    answer(store, card, "u-pm-01", PM)
    status = store.approval_status(card.payload_hash)
    assert status is not None and status.approved_by == ["u-pm-01"]
    assert status.missing_roles == [FC] and not status.complete
