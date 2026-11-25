"""get_pending never calls an LLM (review PR #19, Interface): the UI treats it as read-only.

A run cut INSIDE intake (the one node with a model today) is not continued by get_pending:
None, a log line, no model call; the user sends the message again (a new case). A run cut in a
node without an LLM (investigate) is still finished there: tests/graph/test_restart_postgres.py.
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import BaseMessage
from markers import needs_support_data

from app.contracts import BridgeError
from app.fakes import FakeExtractModel, load_users
from app.graph.bridge import NODES_WITHOUT_LLM, WorkflowBridge
from app.graph.workflow import NODES
from graph.helpers import Rig
from graph.test_rerun_investigate import Killed

pytestmark = needs_support_data

PM = load_users()["u-pm-01"]


class CountingModel(FakeExtractModel):
    """Counts every call; dies (kill -9) on the first one when asked to."""

    calls: int = 0
    die: bool = False

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        if self.die:
            raise Killed("kill -9 while the model reads the message")
        raise AssertionError("get_pending called the model")


def test_a_run_cut_in_intake_is_not_continued_and_calls_no_model(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rig = Rig()
    dying = CountingModel(messages=iter(()), die=True)
    with pytest.raises(Killed):
        WorkflowBridge(rig.build(dying), rig.store).start(PM, "C-INTAKE", "Atlas MC-17 +12 days")
    assert dying.calls == 1
    assert rig.app.get_state({"configurable": {"thread_id": "C-INTAKE"}}).next == ("intake",)

    model = CountingModel(messages=iter(()))
    restarted = WorkflowBridge(rig.build(model), rig.store)  # a new process, same checkpoints
    assert restarted.get_pending(PM, "C-INTAKE") is None
    assert model.calls == 0
    assert "an LLM node" in caplog.text
    with pytest.raises(BridgeError, match="send the message again"):
        restarted.explain(PM, "C-INTAKE")
    assert model.calls == 0


def test_every_node_is_classified() -> None:
    """A new node (S4: the Deep Agent) fails here until someone decides: LLM or not."""
    llm_or_user_decides = {"intake", "execute", "wait_retry"}
    assert NODES_WITHOUT_LLM.isdisjoint(llm_or_user_decides)
    assert NODES_WITHOUT_LLM | llm_or_user_decides == set(NODES)
