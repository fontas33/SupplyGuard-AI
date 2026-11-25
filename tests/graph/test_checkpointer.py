"""Every type in the graph state survives the checkpointer as itself (S3 step 3).

The serializer of app.config allows only the classes of app.contracts. A type outside that
list is BLOCKED on load (it comes back as raw data, with one log line per process) and a later
LangGraph would refuse it outright. So: run the golden case through every node (card, PM, FC,
a tool error, Retry, report), read EVERY checkpoint back and compare, with the "already
warned" sets emptied first (rule 75: the warning comes once per process).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from datetime import date
from decimal import Decimal
from typing import Any

import pytest
from langgraph.checkpoint.serde import jsonplus
from markers import needs_support_data

from app.config import checkpoint_serializer
from app.contracts import (
    Approval,
    ApprovalDecision,
    CreatePO,
    Done,
    ExpeditePO,
    Retry,
    Role,
    StockTransfer,
)
from graph.helpers import Rig
from graph.test_approve import cfg
from graph.test_execute import approved, retry

pytestmark = needs_support_data

SERDE_WARNINGS = ("unregistered type", "Blocked deserialization", "Could not reconstruct")


@pytest.fixture
def serde_log(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    """Empty LangGraph's 'already warned' sets, so a warning of an earlier test cannot hide."""
    for name in dir(jsonplus):
        if name.startswith("_warned_"):
            getattr(jsonplus, name).clear()
    with caplog.at_level(logging.WARNING):
        yield caplog


def no_serde_warning(log: pytest.LogCaptureFixture) -> None:
    bad = [r.getMessage() for r in log.records if any(w in r.getMessage() for w in SERDE_WARNINGS)]
    assert bad == []


def full_run(rig: Rig, case_id: str) -> dict[str, Any]:
    """Golden case: card, PM, FC, tool error on step 2, Retry, executed, report."""
    rig.procurement.errors = [None, OSError("ERP timeout")]
    approved(rig, case_id)
    final = retry(rig, case_id)
    assert final["ending"] == "executed" and final["report"] is not None
    return final


def round_trip(value: Any) -> Any:
    serde = checkpoint_serializer()
    return serde.loads_typed(serde.dumps_typed(value))


def test_the_full_state_comes_back_the_same(serde_log: pytest.LogCaptureFixture) -> None:
    final = full_run(Rig(), "CP-FULL")
    # every kind of value the S0 contract promised to store
    assert isinstance(final["committed_eur"], Decimal)
    assert isinstance(final["case"].scenario_date, date)
    assert {type(a) for a in final["plan"]} == {StockTransfer, ExpeditePO, CreatePO}
    assert round_trip(final) == final
    no_serde_warning(serde_log)


def test_every_checkpoint_of_the_run_reads_back(serde_log: pytest.LogCaptureFixture) -> None:
    """InMemorySaver also serializes (msgpack): reading the history = deserializing it all,
    the interrupts (card, Retry) included."""
    rig = Rig()
    full_run(rig, "CP-HIST")
    history = list(rig.app.get_state_history(cfg("CP-HIST")))
    assert len(history) > 10
    interrupts = [i.value for s in history for t in s.tasks for i in t.interrupts]
    assert any(isinstance(v, dict) and v.get("kind") == "retry" for v in interrupts)
    for snapshot in history:
        assert round_trip(snapshot.values) == snapshot.values
    no_serde_warning(serde_log)


def test_bridge_and_decision_types_round_trip(serde_log: pytest.LogCaptureFixture) -> None:
    final = full_run(Rig(), "CP-TYPES")
    card, impact, option = final["approval"], final["impact"], final["options"][0]
    values = {
        "approval": Approval(case_id="CP-TYPES", card=card, option=option, impact=impact),
        "retry": Retry(case_id="CP-TYPES", card=card, approved_by=["u-pm-01"], error=None),
        "done": Done(case_id="CP-TYPES", status="executed", message="ok", results=final["results"]),
        "decision": ApprovalDecision(
            decision="approve",
            user_id="u-pm-01",
            role=Role.PROCUREMENT_MANAGER,
            payload_hash=card.payload_hash,
        ),
    }
    assert round_trip(values) == values
    no_serde_warning(serde_log)


def test_a_type_outside_app_contracts_is_blocked(serde_log: pytest.LogCaptureFixture) -> None:
    """Red check of the test itself: a model from another module IS reported."""
    from pydantic import BaseModel

    class Outside(BaseModel):
        x: int

    back = round_trip({"v": Outside(x=1)})
    assert back != {"v": Outside(x=1)}
    assert any("Blocked deserialization" in r.getMessage() for r in serde_log.records)


@pytest.mark.db
def test_a_new_postgres_saver_reads_the_same_state(serde_log: pytest.LogCaptureFixture) -> None:
    """Two PostgresSavers = two processes (rule 77). Only our own thread is deleted."""
    from app.config import make_checkpointer

    first, second = make_checkpointer(), make_checkpointer()
    case_id = "CP-PG-S3-STEP3"
    first.delete_thread(case_id)
    try:
        rig = Rig(checkpointer=first)  # type: ignore[arg-type]
        final = full_run(rig, case_id)
        other = Rig(checkpointer=second)  # type: ignore[arg-type]
        other.compiled = rig.compiled.builder.compile(checkpointer=second)  # type: ignore[union-attr]
        state = other.app.get_state(cfg(case_id))
        assert state.values == final
        assert len(list(second.list(cfg(case_id)))) > 10
        no_serde_warning(serde_log)
    finally:
        first.delete_thread(case_id)
        first.conn.close()
        second.conn.close()
