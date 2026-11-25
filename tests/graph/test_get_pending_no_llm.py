"""get_pending never calls an LLM (review PR #19, Interface): the UI treats it as read-only.

A run cut INSIDE intake (an LLM node) is not continued by get_pending: None, a log line, no
model call; the user sends the message again (a new case). A run cut inside the evidence agent
(S4, choice A) IS finished there, WITHOUT the agent: the case already exists (investigate wrote
it), the user gets the card with the same hash, the trace says the agent was skipped. A run cut
in a node without an LLM (investigate) is finished too: tests/graph/test_restart_postgres.py.
"""

from __future__ import annotations

from typing import Any

import pytest
from agents.scripts import golden_turns
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from markers import needs_support_data
from quality.fake_agent import ScriptedModel, scripted

from app.contracts import Approval, BridgeError
from app.fakes import FakeExtractModel, load_users
from app.graph.agent_evidence import NODE as EVIDENCE_NODE
from app.graph.agent_evidence import SKIPPED_ON_RESUME as SKIPPED_TEXT
from app.graph.bridge import NODES_WITHOUT_LLM, SKIPPED_ON_RESUME, WorkflowBridge
from app.graph.workflow import NODES
from graph.helpers import Rig, extract
from graph.test_approve import GOLDEN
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


class CountingAgent(ScriptedModel):
    """The evidence agent's model: counts calls; dies (kill -9) on the first one when asked."""

    calls: int = 0
    die: bool = False

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        self.calls += 1
        if self.die:
            raise Killed("kill -9 while the evidence agent works")
        raise AssertionError("get_pending called the evidence agent")


TEXT = "Atlas 12 days MC-17"


def test_a_run_cut_inside_the_agent_gives_the_card_without_any_model() -> None:
    reference = WorkflowBridge(
        (ref := Rig()).build(extract(**GOLDEN), agent_model=scripted(*golden_turns())), ref.store
    ).start(PM, "C-AGENT", TEXT)
    assert isinstance(reference, Approval)

    rig = Rig()
    dying = CountingAgent(messages=iter(()), die=True)
    with pytest.raises(Killed):
        WorkflowBridge(rig.build(extract(**GOLDEN), agent_model=dying), rig.store).start(
            PM, "C-AGENT", TEXT
        )
    assert dying.calls == 1
    assert rig.app.get_state({"configurable": {"thread_id": "C-AGENT"}}).next == (EVIDENCE_NODE,)
    cases = len(rig.store.cases)  # investigate already wrote the case

    model = CountingModel(messages=iter(()))
    agent = CountingAgent(messages=iter(()))
    restarted = WorkflowBridge(rig.build(model, agent_model=agent), rig.store)
    pending = restarted.get_pending(PM, "C-AGENT")
    assert isinstance(pending, Approval)
    assert model.calls == 0 and agent.calls == 0
    assert pending.card.payload_hash == reference.card.payload_hash
    assert pending.card.total_cost_eur == reference.card.total_cost_eur
    assert set(pending.card.evidence_ids) < set(reference.card.evidence_ids)  # no agent extras
    assert len(rig.store.cases) == cases  # investigate did not run again
    trace = rig.app.get_state({"configurable": {"thread_id": "C-AGENT"}}).values["trace"]
    assert [s.summary for s in trace if s.node == EVIDENCE_NODE] == [SKIPPED_TEXT]
    # Read again: the same card, still no model.
    again = restarted.get_pending(PM, "C-AGENT")
    assert isinstance(again, Approval) and again.card.payload_hash == pending.card.payload_hash
    assert model.calls == 0 and agent.calls == 0


def test_every_node_is_classified() -> None:
    """A new node fails here until someone decides: LLM or not, and if LLM, skippable or not.

    intake: LLM, not skippable (no extraction = no case). investigate_evidence (S4): LLM,
    skippable on resume (the agent only adds evidence; numbers and hash come from the calc).
    execute / wait_retry: the user decides (Retry).
    """
    llm_or_user_decides = {"intake", "investigate_evidence", "execute", "wait_retry"}
    assert NODES_WITHOUT_LLM.isdisjoint(llm_or_user_decides)
    assert NODES_WITHOUT_LLM | llm_or_user_decides == set(NODES)
    assert set(SKIPPED_ON_RESUME) == {"investigate_evidence"}
