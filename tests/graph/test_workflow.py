"""The graph's shape and the append rule of trace (operator.add)."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from markers import needs_support_data

from app.graph.draw_graph import mermaid, save_snapshot
from graph.helpers import Rig, extract

pytestmark = needs_support_data


def test_the_mermaid_has_every_node() -> None:
    text = mermaid()
    for node in ("intake", "clarify", "investigate", "options", "challenge", "approve"):
        assert node in text
    for node in ("execute", "report", "refuse"):
        assert node in text


def test_a_snapshot_is_never_overwritten(tmp_path: Path) -> None:
    first = save_snapshot("01-test", tmp_path)
    assert first.read_text(encoding="utf-8").startswith("---") or "graph" in first.read_text()
    with pytest.raises(FileExistsError, match="never replaced"):
        save_snapshot("01-test", tmp_path)


def test_out_of_scope_goes_to_refuse_and_each_node_appends_one_step() -> None:
    graph = Rig().build(extract(kind="out_of_scope"))
    config: RunnableConfig = {"configurable": {"thread_id": "C-OOS"}}
    final = graph.invoke({"messages": [HumanMessage("What is the weather in Paris?")]}, config)
    assert [s.node for s in final["trace"]] == ["intake", "refuse"]  # no doubles
