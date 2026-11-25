"""Two tabs on the same cut case (review PR #19, Interface): investigate runs ONCE.

The app died inside investigate (after the graph query). After the restart two tabs open the
case at the same moment and both call get_pending: the lock per case_id lets one of them
continue the run; the other reads the state again inside the lock and only reads the card.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

import pytest
from markers import needs_support_data

from app.contracts import Approval
from app.fakes import load_users
from app.graph.bridge import WorkflowBridge
from graph.helpers import Rig
from graph.test_rerun_investigate import DiesAfterGraphQuery, Killed, start

pytestmark = needs_support_data

PM = load_users()["u-pm-01"]


@dataclass
class CountsInvestigate(DiesAfterGraphQuery):
    """Counts the upstream queries after the restart and is slow, so two runs without the
    lock would overlap. One investigate run makes a fixed number of them: ONE_RUN."""

    runs: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def upstream_of(self, supplier_ids: list[str]) -> dict[str, str | None]:
        if not self.deaths:
            with self.lock:
                self.runs += 1
            time.sleep(0.2)
        return super().upstream_of(supplier_ids)


def two_tabs(bridge: WorkflowBridge, case_id: str) -> list[Any]:
    barrier = threading.Barrier(2)
    results: list[Any] = []

    def tab() -> None:
        barrier.wait()
        results.append(bridge.get_pending(PM, case_id))

    threads = [threading.Thread(target=tab) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    return results


def cut_case(case_id: str) -> tuple[CountsInvestigate, Rig, WorkflowBridge]:
    """The app died inside investigate; a new process (bridge) on the same checkpoints."""
    graph = CountsInvestigate()
    rig = Rig(graph_tools=graph)
    with pytest.raises(Killed):
        start(rig, case_id)
    return graph, rig, WorkflowBridge(rig.app, rig.store)


@pytest.fixture
def one_run() -> int:
    """Upstream queries of ONE investigate run (one tab). Function scope on purpose: conftest's
    no_remote_tracing is function-scoped, so a module fixture would run with tracing on."""
    graph, _, bridge = cut_case("TABS-ONE")
    assert isinstance(bridge.get_pending(PM, "TABS-ONE"), Approval)
    assert graph.runs > 0
    return graph.runs


def test_two_tabs_run_investigate_once(one_run: int) -> None:
    graph, rig, bridge = cut_case("TABS-1")

    pending = two_tabs(bridge, "TABS-1")

    assert graph.runs == one_run
    assert len(pending) == 2 and all(isinstance(p, Approval) for p in pending)
    first, second = pending
    assert first.card.payload_hash == second.card.payload_hash  # the same card in both tabs
    assert [e.event for e in rig.store.audit].count("plan_proposed") == 1


def test_without_the_lock_both_tabs_would_run_it(
    one_run: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The test above is not green by luck: a new lock per call lets both tabs in."""
    graph, _, bridge = cut_case("TABS-2")
    monkeypatch.setattr(bridge, "_case_lock", lambda case_id: threading.Lock())

    two_tabs(bridge, "TABS-2")

    assert graph.runs == 2 * one_run
