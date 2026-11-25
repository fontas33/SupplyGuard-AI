"""scripts/smoke_llm.py works (fake models, fake tools): ids and numbers only, tracing off."""

from __future__ import annotations

import importlib
import os

import pytest
from graph.helpers import extract
from graph.test_approve import GOLDEN
from langgraph.checkpoint.memory import InMemorySaver
from markers import needs_support_data
from quality.fake_agent import scripted

from agents.scripts import CONTRACT, golden_turns
from app.adapters.tools import fake_tools
from app.config import checkpoint_serializer
from app.fakes import load_users
from app.graph.bridge import WorkflowBridge

pytestmark = needs_support_data


def fake_bridge() -> WorkflowBridge:
    tools = fake_tools()
    graph = tools.compile(
        model=extract(**GOLDEN),
        checkpointer=InMemorySaver(serde=checkpoint_serializer()),
        agent_model=scripted(*golden_turns()),
    )
    return WorkflowBridge(graph, tools.store)


def test_the_script_turns_tracing_off_whatever_the_env_says(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    import scripts.smoke_llm as smoke

    importlib.reload(smoke)
    assert os.environ["LANGSMITH_TRACING"] == "false"


def test_golden_row_has_ids_numbers_and_no_text() -> None:
    from scripts.smoke_llm import eval_message, format_row, smoke_case

    row = smoke_case(fake_bridge(), load_users()["u-pm-01"], "EV-0001")
    assert row.outcome == "approval" and row.payload_hash and row.total_eur
    assert CONTRACT in row.evidence_ids
    assert row.agent is not None and row.agent.startswith("Evidence agent:")
    printed = format_row(row)
    assert eval_message("EV-0001")[:40] not in printed  # the message is never printed
    assert "Supply contract" not in printed and "excerpt" not in printed  # no document text


def test_an_unknown_eval_id_fails_early_with_a_hint() -> None:
    from scripts.smoke_llm import eval_message

    with pytest.raises(ValueError, match="EV-0001"):
        eval_message("EV-9999")


def test_real_gives_its_own_model_to_the_agents_and_keeps_them_off_for_a_callers_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No .env, no network: get_chat_model and compile are replaced by spies."""
    import app.config
    from app.adapters.tools import ToolBundle

    sentinel = extract(**GOLDEN)
    seen: list[dict[str, object]] = []

    def spy(self: ToolBundle, **kwargs: object) -> object:
        seen.append(kwargs)
        return object()

    monkeypatch.setattr(app.config, "get_chat_model", lambda: sentinel)
    monkeypatch.setattr(ToolBundle, "compile", spy)
    saver = InMemorySaver(serde=checkpoint_serializer())
    WorkflowBridge.real(tools=fake_tools(), checkpointer=saver)
    WorkflowBridge.real(tools=fake_tools(), model=extract(**GOLDEN), checkpointer=saver)
    assert seen[0]["agent_model"] is sentinel and seen[0]["model"] is sentinel
    assert seen[1]["agent_model"] is None
