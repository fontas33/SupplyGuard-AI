"""scripts/restart_demo.py at every kill point, then --resume twice (no LLM, no kill -9).

In the demo the two phases are two processes; here each phase builds its OWN bridge,
checkpointer, case store and McpProcurement objects: they share only Postgres and Platform's
procurement MCP server (a local process on this module's schema), as in the demo.
'die' raises instead of os._exit. Runs in its OWN schema (tests/pg_schema.py).
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import uuid
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import NoReturn

import pytest
from adapters.mcp_processes import procurement_server
from markers import needs_support_data
from pg_schema import own_schema

from app.adapters.tools import ToolBundle, fake_tools
from app.config import get_pg_connection, make_checkpointer
from app.contracts import Done
from app.fakes import mc17_case
from app.graph.kill_points import KILL_POINTS
from app.platform.case_store import PostgresCaseStore
from app.platform.mcp_clients import McpProcurement
from graph.helpers import ATLAS_12, extract
from graph.test_rerun_investigate import Killed
from scripts import restart_demo as demo

pytestmark = [needs_support_data, pytest.mark.db]


def die() -> NoReturn:
    raise Killed("kill -9 (test)")


ROOT = Path(__file__).resolve().parents[2]
MCP_URL: list[str] = []  # set by the module fixture


def process_tools() -> ToolBundle:
    """The tools of one process: fake reads, the real procurement MCP and case store."""
    return replace(fake_tools(), procurement=McpProcurement(MCP_URL[0]), store=PostgresCaseStore())


@pytest.fixture(scope="module", autouse=True)
def schema() -> Iterator[str]:
    with own_schema("test_restart_demo_script") as name, procurement_server() as url:
        MCP_URL[:] = [url]
        yield name


@pytest.fixture
def case_id() -> str:
    """A new case on fresh stock: the MCP really moved it in the previous test."""
    from scripts.load_structured import load_all

    with get_pg_connection() as conn:
        load_all(conn, reset=True)
    return f"{demo.PREFIX}test-{uuid.uuid4().hex[:8]}"


def test_cleanup_deletes_only_the_demo_cases() -> None:
    """--cleanup on Platform's tables: the demo's rows go, another case stays."""
    make_checkpointer().conn.close()  # the checkpoint tables of this schema
    store = PostgresCaseStore()
    store.setup()
    for cid in (f"{demo.PREFIX}test-cleanup", "S3B-not-a-demo"):
        store.create_case(mc17_case(cid, "u-pm-01"), title=cid)
    demo.cleanup()
    with get_pg_connection() as conn:
        left = [r[0] for r in conn.execute("SELECT case_id FROM cases").fetchall()]
    assert left == ["S3B-not-a-demo"]


@pytest.mark.parametrize("kill_at", KILL_POINTS)
def test_every_kill_point_resumes_and_executes_once(
    case_id: str, kill_at: str, capsys: pytest.CaptureFixture[str]
) -> None:
    model = extract(**{**ATLAS_12, "supplier_text": "Atlas Components"})
    with pytest.raises(Killed):
        demo.start(kill_at, case_id=case_id, tools=process_tools(), model=model, die=die)
    wrote = re.findall(r"^\[start\] wrote (\S+)$", capsys.readouterr().out, re.M)
    if kill_at == "inside_execute":  # the stored write, printed before the kill (#27)
        assert len(wrote) == 1 and wrote[0].startswith(f"{case_id}:")
    else:
        assert wrote == []

    done = demo.resume(case_id, tools=process_tools())  # a NEW process
    assert isinstance(done, Done) and done.status == "executed"
    executed = demo.proof(case_id)
    assert len(executed) == len(done.results) and len(set(executed)) == len(executed)
    assert demo.approvals_recorded(case_id) == ["u-pm-01", "u-fc-01"]  # nobody approved twice

    again = demo.resume(case_id, tools=process_tools())
    assert again is None  # nothing waits: nothing runs again
    assert demo.proof(case_id) == executed
    assert "nothing waits" in capsys.readouterr().out


def expected_kill_code(platform: str = sys.platform) -> int:
    """The returncode of a process killed by demo.hard_exit: POSIX reports the signal as a
    negative code, Windows reports TerminateProcess's exit code (the value passed to os.kill)."""
    return demo.KILL if platform == "win32" else -demo.KILL


@pytest.mark.parametrize(("platform", "code"), [("win32", 9), ("linux", -9), ("darwin", -9)])
def test_expected_kill_code_per_platform(platform: str, code: int) -> None:
    assert demo.KILL == 9  # SIGKILL on POSIX, the fallback on Windows: the same number
    assert expected_kill_code(platform) == code


def test_the_kill_works_without_sigkill(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows has no signal.SIGKILL: the script must not touch the attribute at kill time."""
    calls: list[tuple[int, int]] = []
    monkeypatch.delattr(signal, "SIGKILL", raising=False)
    monkeypatch.setattr(os, "kill", lambda pid, sig: calls.append((pid, sig)))
    with pytest.raises(SystemExit):
        demo.hard_exit()
    assert calls == [(os.getpid(), 9)]


def test_resume_never_calls_the_llm() -> None:
    model = demo.NoLlmOnResume(messages=iter(()))
    with pytest.raises(RuntimeError, match="called the LLM"):
        model.invoke("hello")


@pytest.mark.parametrize("kill_at", KILL_POINTS)
def test_a_real_kill_9_at_every_point_resumes_and_executes_once(case_id: str, kill_at: str) -> None:
    """The script in its OWN process, killed with SIGKILL (not an exception): only what was
    really written to Postgres survives. Caught in S3b: with LangGraph's default
    durability="async", the checkpoint before execute was lost and the approved case was
    silently forgotten (before_execute: "nothing waits", 0 rows)."""
    env = {**os.environ, "MCP_PROCUREMENT_URL": MCP_URL[0]}  # PGOPTIONS: this module's schema
    args = [sys.executable, "scripts/restart_demo.py", "--start", "--offline", "--kill-at", kill_at]
    proc = subprocess.run(args, cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)
    assert proc.returncode == expected_kill_code(), proc.stderr[-2000:]
    found = re.search(r"case_id=(\S+)", proc.stdout)
    assert found is not None, proc.stdout
    killed = found.group(1)
    wrote = re.findall(r"^\[start\] wrote (\S+)$", proc.stdout, re.M)  # flushed before -9
    if kill_at == "inside_execute":
        assert len(wrote) == 1 and wrote[0].startswith(f"{killed}:"), proc.stdout
    else:
        assert wrote == []

    done = demo.resume(killed, tools=process_tools())  # a NEW process
    assert isinstance(done, Done) and done.status == "executed", done
    executed = demo.proof(killed)
    assert len(executed) == len(done.results) == len(set(executed))  # one row per step
    assert demo.approvals_recorded(killed) == ["u-pm-01", "u-fc-01"]
    assert demo.resume(killed, tools=process_tools()) is None  # nothing runs again
    assert demo.proof(killed) == executed
