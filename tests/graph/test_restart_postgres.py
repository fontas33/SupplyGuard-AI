"""Restart on the REAL Postgres (EV-0086..0091): kill the app at a step, build a NEW
WorkflowBridge (new process = new checkpointer, new tool objects) on the same Postgres, resume.

Expected for every point: resume from the checkpoint, the same approval payload, no action run
twice. Two checkpointers = two processes (rule 77); one red check with InMemorySaver proves the
test needs Postgres. Each process has its OWN objects (PostgresCaseStore, McpProcurement),
so only the database and the procurement MCP server are shared, as in the demo. S3b: the
writes go through Platform's REAL procurement MCP (a local server process), which checks the
stored card and the approvals; "executed" is read from ITS table mcp_executions. No LLM: a
fake extract model. Everything runs in its OWN schema (tests/pg_schema.py): no row of the
app's tables.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import Any

import pytest
from adapters.mcp_processes import procurement_server
from langgraph.checkpoint.memory import InMemorySaver
from markers import needs_support_data
from pg_schema import own_schema

from app.adapters.tools import fake_tools
from app.config import checkpoint_serializer, get_pg_connection
from app.contracts import (
    ActionResult,
    Approval,
    ApprovalDecision,
    BridgeError,
    Done,
    ProcurementAction,
    Question,
    Retry,
    UserContext,
    make_idempotency_key,
)
from app.fakes import FakeGraph, load_users
from app.graph.bridge import WorkflowBridge
from app.platform.case_store import PostgresCaseStore
from app.platform.mcp_clients import McpProcurement
from graph.helpers import ATLAS_12, extract
from graph.test_rerun_investigate import DiesAfterGraphQuery, Killed
from scripts.restart_demo import approvals_recorded

pytestmark = [needs_support_data, pytest.mark.db]

USERS = load_users()
PM, FC = USERS["u-pm-01"], USERS["u-fc-01"]
TEXT = "Atlas says MC-17 is 12 days late"


class KillingProcurement(McpProcurement):
    """Platform's real client; the app dies before (or after) write call number `at`."""

    def __init__(self, url: str, *, at: int, after: bool = False) -> None:
        super().__init__(url)
        self.at = at
        self.after = after  # True: the MCP stored the step, then the app dies (inside execute)
        self.calls: list[str] = []

    def execute(
        self,
        action: ProcurementAction,
        *,
        approval_id: str,
        idempotency_key: str,
        approved_by: list[str],
    ) -> ActionResult:
        self.calls.append(idempotency_key)
        if len(self.calls) - 1 == self.at and not self.after:
            raise Killed("kill -9 before the write")
        result = super().execute(
            action,
            approval_id=approval_id,
            idempotency_key=idempotency_key,
            approved_by=approved_by,
        )
        if len(self.calls) - 1 == self.at and self.after:
            raise Killed("kill -9 after the write, before the checkpoint")
        return result


@dataclass
class World:
    """What survives a restart: Postgres only (checkpoints, executed keys, case store)."""

    case_id: str
    mcp_url: str
    savers: list[Any] = field(default_factory=list)

    @property
    def store(self) -> PostgresCaseStore:
        return PostgresCaseStore()  # a fresh object reads what any process wrote

    def process(
        self, procurement: McpProcurement | None = None, graph: FakeGraph | None = None
    ) -> WorkflowBridge:
        """A new 'process': new checkpointer, new tool objects, only Postgres is shared."""
        from app.config import make_checkpointer

        saver = make_checkpointer()
        self.savers.append(saver)
        fresh = fake_tools()
        tools = replace(
            fresh,
            procurement=procurement or McpProcurement(self.mcp_url),
            graph=graph or fresh.graph,
            store=PostgresCaseStore(),
            simulated=fresh.simulated - {"procurement.reads", "procurement.execute", "store"},
        )
        return WorkflowBridge.real(
            tools=tools,
            model=extract(**{**ATLAS_12, "supplier_text": "Atlas Components"}),
            checkpointer=saver,
        )

    def executed_keys(self) -> list[str]:
        with get_pg_connection() as conn:
            rows = conn.execute(
                "SELECT idempotency_key FROM mcp_executions"
                " WHERE idempotency_key LIKE %s ORDER BY idempotency_key",
                (f"{self.case_id}:%",),
            ).fetchall()
        return [r[0] for r in rows]


@pytest.fixture(scope="module", autouse=True)
def schema() -> Iterator[str]:
    """Checkpoints, case store and executed keys in a schema of their own, dropped at the end."""
    with own_schema("test_restart_postgres") as name:
        yield name


@pytest.fixture(scope="module")
def mcp_url(schema: str) -> Iterator[str]:
    """Platform's procurement MCP server, on this module's schema (PGOPTIONS)."""
    with procurement_server() as url:
        yield url


@pytest.fixture
def world(mcp_url: str) -> Iterator[World]:
    """Fresh stock for every test: the MCP really moves it (HUB 800 -> 0 after plan 1)."""
    from scripts.load_structured import load_all

    with get_pg_connection() as conn:
        load_all(conn, reset=True)
    w = World(case_id=f"S3-RST-{uuid.uuid4().hex[:8]}", mcp_url=mcp_url)
    yield w
    for saver in w.savers:
        saver.conn.close()


def decide(bridge: WorkflowBridge, case_id: str, card: Approval, user: UserContext) -> Any:
    decision = ApprovalDecision.model_validate(
        {
            "decision": "approve",
            "user_id": user.user_id,
            "role": user.role.value,
            "payload_hash": card.card.payload_hash,
        }
    )
    return bridge.decide(user, case_id, decision)


def to_card(bridge: WorkflowBridge, case_id: str) -> Approval:
    card = bridge.start(PM, case_id, TEXT)
    assert isinstance(card, Approval), card
    return card


def to_approved(world: World, bridge: WorkflowBridge) -> Approval:
    card = to_card(bridge, world.case_id)
    after_pm = decide(bridge, world.case_id, card, PM)
    assert isinstance(after_pm, Approval)
    return after_pm


# --- approval_pending (EV-0086, EV-0089) ------------------------------------------------------


def test_approval_pending_same_card_after_restart(world: World) -> None:
    card = to_card(world.process(), world.case_id)
    after = world.process()  # restart
    pending = after.get_pending(PM, world.case_id)
    assert isinstance(pending, Approval)
    assert pending.card == card.card and pending.card.payload_hash == card.card.payload_hash
    after_pm = decide(after, world.case_id, pending, PM)
    done = decide(after, world.case_id, after_pm, FC)
    assert isinstance(done, Done) and done.status == "executed"
    assert len(world.executed_keys()) == len(card.card.actions)
    assert approvals_recorded(world.case_id) == ["u-pm-01", "u-fc-01"]


def test_without_postgres_the_restart_loses_the_card(world: World) -> None:
    """Red check (rule 77): with InMemorySaver per process, the new bridge knows nothing."""
    fresh = fake_tools()
    model = extract(**{**ATLAS_12, "supplier_text": "Atlas Components"})

    def memory_process() -> WorkflowBridge:
        saver = InMemorySaver(serde=checkpoint_serializer())
        return WorkflowBridge.real(tools=fresh, model=model, checkpointer=saver)

    to_card(memory_process(), world.case_id)
    with pytest.raises(BridgeError, match="is not available"):  # #15: same text as hidden
        memory_process().get_pending(PM, world.case_id)


# --- after_graph_query (EV-0087, EV-0090) -----------------------------------------------------


def test_after_graph_query_resumes_without_asking_or_double_audit(world: World) -> None:
    before = world.process(graph=DiesAfterGraphQuery())
    with pytest.raises(Killed):
        before.start(PM, world.case_id, TEXT)
    after = world.process()  # restart
    pending = after.get_pending(PM, world.case_id)  # finishes the cut run once
    assert isinstance(pending, Approval) and not isinstance(pending, Question)

    clean = World(case_id=world.case_id + "-clean", mcp_url=world.mcp_url)
    clean_card = to_card(clean.process(), clean.case_id)
    clean_events = [e.event for e in clean.store.list_audit(clean.case_id)]
    for saver in clean.savers:
        saver.conn.close()
    assert pending.card.actions == clean_card.card.actions
    assert pending.card.total_cost_eur == clean_card.card.total_cost_eur
    events = [e.event for e in world.store.list_audit(world.case_id)]
    assert events == clean_events  # the same audit as without the crash, nothing twice
    assert events.count("case_created") == 1


# --- before_execute / inside execute (EV-0088, EV-0091) --------------------------------------


@pytest.mark.parametrize("after_write", [False, True], ids=["before_write", "after_write"])
def test_killed_in_execute_is_a_retry_and_nothing_runs_twice(
    world: World, after_write: bool
) -> None:
    killer = KillingProcurement(world.mcp_url, at=1, after=after_write)
    before = world.process(procurement=killer)
    after_pm = to_approved(world, before)
    with pytest.raises(Killed):
        decide(before, world.case_id, after_pm, FC)
    stored_before = world.executed_keys()

    after = world.process()  # restart
    pending = after.get_pending(PM, world.case_id)
    assert isinstance(pending, Retry) and pending.error is None
    assert pending.card.payload_hash == after_pm.card.payload_hash  # same approval payload
    assert pending.approved_by == ["u-pm-01", "u-fc-01"]  # nobody approves again
    assert len(approvals_recorded(world.case_id)) == 2

    done = after.retry(PM, world.case_id)
    assert isinstance(done, Done) and done.status == "executed"
    n = len(after_pm.card.actions)
    assert len(world.executed_keys()) == n  # each step exactly once in the "system"
    keys = [make_idempotency_key(world.case_id, pending.card.payload_hash, i) for i in range(n)]
    assert [r.idempotency_key for r in done.results] == keys  # the SAME keys as before
    assert [r.idempotency_key for r in done.results if r.already_executed] == stored_before
    fresh = [r.idempotency_key for r in done.results if not r.already_executed]
    assert fresh == [k for k in keys if k not in stored_before]  # only the rest ran


def test_explain_names_what_is_simulated(world: World) -> None:
    """Fake reads in this test are declared; the procurement (Platform's MCP) is not one."""
    bridge = world.process()
    to_card(bridge, world.case_id)
    text = bridge.explain(PM, world.case_id).text
    assert "Not a real system yet:" in text and "graph: simulated" in text
    assert "procurement" not in text.split("Not a real system yet:")[1]
