"""scripts/restart_demo.py at every kill point, then --resume twice (no LLM, no kill -9).

In the demo the two phases are two processes; here each phase builds its OWN bridge,
checkpointer, case store and writer objects, so they share only Postgres (as in the demo).
'die' raises instead of os._exit. Deletes only the rows of its own case ids.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from dataclasses import replace
from typing import NoReturn

import pytest
from markers import needs_support_data

from app.adapters.case_store import PostgresCaseStore
from app.adapters.procurement import PostgresProcurementTools
from app.adapters.sim_procurement import PostgresSimulatedWriter
from app.adapters.tools import ToolBundle, fake_tools
from app.config import get_pg_connection, make_checkpointer
from app.contracts import Done
from graph.helpers import ATLAS_12, extract
from graph.test_rerun_investigate import Killed
from scripts import restart_demo as demo

pytestmark = [needs_support_data, pytest.mark.db]


def die() -> NoReturn:
    raise Killed("kill -9 (test)")


def process_tools() -> ToolBundle:
    """The tools of one process: fakes for reads, Postgres for what must survive."""
    return replace(
        fake_tools(),
        procurement=PostgresProcurementTools(writer=PostgresSimulatedWriter()),
        store=PostgresCaseStore(),
    )


@pytest.fixture
def case_id() -> Iterator[str]:
    cid = f"{demo.PREFIX}test-{uuid.uuid4().hex[:8]}"
    yield cid
    with get_pg_connection() as conn:
        conn.execute(
            "DELETE FROM sg_sim_procurement_actions WHERE idempotency_key LIKE %s", (f"{cid}:%",)
        )
    saver = make_checkpointer()
    saver.delete_thread(cid)
    saver.conn.close()
    PostgresCaseStore().delete_case(cid)


@pytest.mark.parametrize("kill_at", demo.KILL_POINTS)
def test_every_kill_point_resumes_and_executes_once(
    case_id: str, kill_at: str, capsys: pytest.CaptureFixture[str]
) -> None:
    model = extract(**{**ATLAS_12, "supplier_text": "Atlas Components"})
    with pytest.raises(Killed):
        demo.start(kill_at, case_id=case_id, tools=process_tools(), model=model, die=die)
    capsys.readouterr()

    done = demo.resume(case_id, tools=process_tools())  # a NEW process
    assert isinstance(done, Done) and done.status == "executed"
    executed = demo.proof(case_id)
    assert len(executed) == len(done.results) and len(set(executed)) == len(executed)
    approvals = [a.user_id for a in PostgresCaseStore().approvals_of(case_id)]
    assert approvals == ["u-pm-01", "u-fc-01"]  # nobody approved twice

    again = demo.resume(case_id, tools=process_tools())
    assert again is None  # nothing waits: nothing runs again
    assert demo.proof(case_id) == executed
    assert "nothing waits" in capsys.readouterr().out


def test_resume_never_calls_the_llm() -> None:
    model = demo.NoLlmOnResume(messages=iter(()))
    with pytest.raises(RuntimeError, match="called the LLM"):
        model.invoke("hello")
