"""S3 step 4, choice A: the app dies INSIDE investigate, after the graph query (EV-0087/0090
'after_graph_query'). LangGraph runs investigate again from the last checkpoint: the case row
exists already, so it is not created twice, no audit is written twice, nobody is asked again,
and the card is the same as without the crash."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
from langchain_core.messages import HumanMessage
from markers import needs_support_data

from app.fakes import FakeGraph, load_users
from graph.helpers import ATLAS_12, Rig, extract
from graph.test_approve import cfg

pytestmark = needs_support_data


class Killed(BaseException):
    """The process dies here: not an Exception, nothing in the graph may catch it."""


@dataclass
class DiesAfterGraphQuery(FakeGraph):
    """upstream_of answers once (the query ran), then the app 'dies' right after it."""

    deaths: int = 1

    def upstream_of(self, supplier_ids: list[str]) -> dict[str, str | None]:
        answer = super().upstream_of(supplier_ids)
        if self.deaths:
            self.deaths -= 1
            raise Killed("kill -9 after the graph query")
        return answer


def start(rig: Rig, case_id: str) -> dict[str, Any]:
    graph = rig.build(extract(**{**ATLAS_12, "supplier_text": "Atlas Components"}))
    out: dict[str, Any] = graph.invoke(
        {
            "messages": [HumanMessage("Atlas 12-day delay on MC-17")],
            "user": load_users()["u-pm-01"],
        },
        cfg(case_id),
    )
    return out


def test_investigate_runs_again_without_doubles() -> None:
    rig = Rig(graph_tools=DiesAfterGraphQuery())
    with pytest.raises(Killed):
        start(rig, "R-AGQ")
    assert rig.app.get_state(cfg("R-AGQ")).next == ("investigate",)
    assert list(rig.store.cases) == ["R-AGQ"]  # created before the crash

    resumed: dict[str, Any] = rig.app.invoke(None, cfg("R-AGQ"))  # restart: from the checkpoint

    clean_rig = Rig()
    clean = start(clean_rig, "R-AGQ")
    assert resumed["approval"].payload_hash == clean["approval"].payload_hash
    events = [e.event for e in rig.store.audit]
    assert events == [e.event for e in clean_rig.store.audit]  # the same audit, nothing twice
    assert events.count("case_created") == 1
    assert events.count("injection_reported") == 1  # written after the reads: once
    assert [s for s in resumed["trace"] if s.node == "clarify"] == [
        s for s in clean["trace"] if s.node == "clarify"
    ]  # nobody was asked again
