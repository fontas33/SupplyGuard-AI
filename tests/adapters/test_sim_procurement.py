"""The simulated procurement write in Postgres: a key survives a 'restart' (a new writer =
a new process with a fresh FakeProcurement), and only our own rows are deleted (rule 77)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from app.adapters.procurement import PostgresProcurementTools
from app.adapters.sim_procurement import PostgresSimulatedWriter
from app.config import get_pg_connection
from app.contracts import ProcurementTools, make_idempotency_key
from app.fakes import FakeProcurement, mc17_plan_1

CASE = "SIM-S3-TEST"
HASH = "b" * 64


@pytest.fixture
def clean() -> Iterator[None]:
    def wipe() -> None:
        PostgresSimulatedWriter().setup()
        with get_pg_connection() as conn:
            conn.execute(
                "DELETE FROM sg_sim_procurement_actions WHERE idempotency_key LIKE %s",
                (f"{CASE}:%",),
            )

    wipe()
    yield
    wipe()


def _kwargs(step: int) -> dict[str, Any]:
    return {
        "approval_id": HASH,
        "idempotency_key": make_idempotency_key(CASE, HASH, step),
        "approved_by": ["u-pm-01", "u-fc-01"],
    }


@pytest.mark.db
def test_a_key_survives_a_new_process(clean: None) -> None:
    actions, _, _, _ = mc17_plan_1()
    before: ProcurementTools = PostgresProcurementTools(writer=PostgresSimulatedWriter())
    first = before.execute(actions[0], **_kwargs(0))
    rules_after = FakeProcurement()  # the new process remembers nothing in memory
    after: ProcurementTools = PostgresProcurementTools(
        writer=PostgresSimulatedWriter(rules=rules_after)
    )
    again = after.execute(actions[0], **_kwargs(0))
    assert first.success and not first.already_executed
    assert again.already_executed and again.external_id == first.external_id
    assert rules_after.calls == []  # nothing reached the system a second time


@pytest.mark.db
def test_each_step_once_and_same_result_as_the_fake(clean: None) -> None:
    actions, _, _, _ = mc17_plan_1()
    writer, fake = PostgresSimulatedWriter(), FakeProcurement()
    for step, action in enumerate(actions):
        assert writer.execute(action, **_kwargs(step)) == fake.execute(action, **_kwargs(step))
    with get_pg_connection() as conn:
        row = conn.execute(
            "SELECT count(*) FROM sg_sim_procurement_actions WHERE idempotency_key LIKE %s",
            (f"{CASE}:%",),
        ).fetchone()
    assert row is not None and row[0] == len(actions)


@pytest.mark.db
def test_a_tool_error_stores_nothing_and_the_retry_runs_it(clean: None) -> None:
    actions, _, _, _ = mc17_plan_1()
    rules = FakeProcurement(errors=[OSError("ERP timeout")])
    writer = PostgresSimulatedWriter(rules=rules)
    with pytest.raises(OSError):
        writer.execute(actions[0], **_kwargs(0))
    result = writer.execute(actions[0], **_kwargs(0))
    assert result.success and not result.already_executed


def test_an_empty_key_fails_before_any_connection() -> None:
    def never() -> Any:
        raise AssertionError("no connection expected")

    actions, _, _, _ = mc17_plan_1()
    writer = PostgresSimulatedWriter(connect=never)
    with pytest.raises(ValueError, match="idempotency_key"):
        writer.execute(actions[0], approval_id=HASH, idempotency_key=" ", approved_by=["u"])
