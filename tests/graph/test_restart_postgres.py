"""Restart on the REAL Postgres (EV-0086..0091): kill the app at a step, build a NEW
WorkflowBridge (new process = new checkpointer, new tool objects) on the same Postgres, resume.

Expected for every point: resume from the checkpoint, the same approval payload, no action run
twice. Two checkpointers = two processes (rule 77); one red check with InMemorySaver proves the
test needs Postgres. Each process has its OWN objects: PostgresCaseStore and the Postgres
simulated writer, so only the database is shared, as in the demo. No LLM: a fake extract
model. Only our own rows are deleted (unique case ids).
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from markers import needs_support_data

from app.adapters.case_store import PostgresCaseStore
from app.adapters.procurement import PostgresProcurementTools, ProcurementWriter
from app.adapters.sim_procurement import PostgresSimulatedWriter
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
from app.fakes import FakeGraph, FakeProcurement, load_users
from app.graph.bridge import WorkflowBridge
from graph.helpers import ATLAS_12, extract
from graph.test_rerun_investigate import DiesAfterGraphQuery, Killed

pytestmark = [needs_support_data, pytest.mark.db]

USERS = load_users()
PM, FC = USERS["u-pm-01"], USERS["u-fc-01"]
TEXT = "Atlas says MC-17 is 12 days late"


@dataclass
class KillingWriter:
    """Delegates to the real writer; the app dies before (or after) call number `at`."""

    inner: ProcurementWriter
    at: int
    after: bool = False  # True: the step is stored, then the app dies (inside execute)
    calls: list[str] = field(default_factory=list)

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
        result = self.inner.execute(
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
    savers: list[Any] = field(default_factory=list)

    @property
    def store(self) -> PostgresCaseStore:
        return PostgresCaseStore()  # a fresh object reads what any process wrote

    def process(
        self, writer: ProcurementWriter | None = None, graph: FakeGraph | None = None
    ) -> WorkflowBridge:
        """A new 'process': new checkpointer, new tool objects, only Postgres is shared."""
        from app.config import make_checkpointer

        saver = make_checkpointer()
        self.savers.append(saver)
        fresh = fake_tools()
        tools = replace(
            fresh,
            procurement=PostgresProcurementTools(writer=writer or PostgresSimulatedWriter()),
            graph=graph or fresh.graph,
            store=PostgresCaseStore(),
        )
        return WorkflowBridge.real(
            tools=tools,
            model=extract(**{**ATLAS_12, "supplier_text": "Atlas Components"}),
            checkpointer=saver,
        )

    def executed_keys(self) -> list[str]:
        with get_pg_connection() as conn:
            rows = conn.execute(
                "SELECT idempotency_key FROM sg_sim_procurement_actions"
                " WHERE idempotency_key LIKE %s ORDER BY idempotency_key",
                (f"{self.case_id}:%",),
            ).fetchall()
        return [r[0] for r in rows]


@pytest.fixture
def world() -> Iterator[World]:
    w = World(case_id=f"S3-RST-{uuid.uuid4().hex[:8]}")
    PostgresSimulatedWriter().setup()
    yield w
    with get_pg_connection() as conn:  # only our own rows (rule 77)
        conn.execute(
            "DELETE FROM sg_sim_procurement_actions WHERE idempotency_key LIKE %s",
            (f"{w.case_id}:%",),
        )
    for saver in w.savers:
        saver.delete_thread(w.case_id)
        saver.conn.close()
    PostgresCaseStore().delete_case(w.case_id)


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
    assert [a.user_id for a in world.store.approvals_of(world.case_id)] == ["u-pm-01", "u-fc-01"]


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

    clean = World(case_id=world.case_id + "-clean")
    clean_card = to_card(clean.process(), clean.case_id)
    clean_events = [e.event for e in clean.store.audit_of(clean.case_id)]
    for saver in clean.savers:
        saver.delete_thread(clean.case_id)
        saver.conn.close()
    clean.store.delete_case(clean.case_id)
    assert pending.card.actions == clean_card.card.actions
    assert pending.card.total_cost_eur == clean_card.card.total_cost_eur
    events = [e.event for e in world.store.audit_of(world.case_id)]
    assert events == clean_events  # the same audit as without the crash, nothing twice
    assert events.count("case_created") == 1


# --- before_execute / inside execute (EV-0088, EV-0091) --------------------------------------


@pytest.mark.parametrize("after_write", [False, True], ids=["before_write", "after_write"])
def test_killed_in_execute_is_a_retry_and_nothing_runs_twice(
    world: World, after_write: bool
) -> None:
    killer = KillingWriter(PostgresSimulatedWriter(), at=1, after=after_write)
    before = world.process(writer=killer)
    after_pm = to_approved(world, before)
    with pytest.raises(Killed):
        decide(before, world.case_id, after_pm, FC)
    stored_before = world.executed_keys()

    rules = FakeProcurement()
    after = world.process(writer=PostgresSimulatedWriter(rules=rules))  # restart
    pending = after.get_pending(PM, world.case_id)
    assert isinstance(pending, Retry) and pending.error is None
    assert pending.card.payload_hash == after_pm.card.payload_hash  # same approval payload
    assert pending.approved_by == ["u-pm-01", "u-fc-01"]  # nobody approves again
    assert len(world.store.approvals_of(world.case_id)) == 2

    done = after.retry(PM, world.case_id)
    assert isinstance(done, Done) and done.status == "executed"
    n = len(after_pm.card.actions)
    assert len(world.executed_keys()) == n  # each step exactly once in the "system"
    keys = [make_idempotency_key(world.case_id, pending.card.payload_hash, i) for i in range(n)]
    assert [r.idempotency_key for r in done.results] == keys  # the SAME keys as before
    assert [r.idempotency_key for r in done.results if r.already_executed] == stored_before
    assert rules.calls == [k for k in keys if k not in stored_before]  # only the rest ran


def test_explain_names_what_is_simulated(world: World) -> None:
    bridge = world.process()
    to_card(bridge, world.case_id)
    text = bridge.explain(PM, world.case_id).text
    assert "Not a real system yet:" in text and "procurement.execute: simulated" in text
