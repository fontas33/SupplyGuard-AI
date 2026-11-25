"""scripts/smoke_llm.py works (fake models, fake tools): ids and numbers only, tracing off."""

from __future__ import annotations

import importlib
import os

import pytest
from graph.helpers import extract
from graph.test_approve import GOLDEN
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver
from markers import needs_support_data
from quality.fake_agent import scripted

from agents.scripts import CONTRACT, golden_turns
from app.adapters.tools import fake_tools
from app.config import checkpoint_serializer
from app.fakes import load_users
from app.graph.bridge import WorkflowBridge

pytestmark = needs_support_data


def fake_bridge(agent_model: BaseChatModel | None = None, *, agent: bool = True) -> WorkflowBridge:
    tools = fake_tools()
    if agent and agent_model is None:
        agent_model = scripted(*golden_turns())
    graph = tools.compile(
        model=extract(**GOLDEN),
        checkpointer=InMemorySaver(serde=checkpoint_serializer()),
        agent_model=agent_model,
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


def test_compare_counts_the_agents_calls_and_shows_the_same_hash_without_it() -> None:
    from scripts.smoke_llm import CallCounter, compare_case, counted, format_result

    counter = CallCounter()
    on = fake_bridge(counted(scripted(*golden_turns()), counter))
    result = compare_case(on, fake_bridge(agent=False), load_users()["u-pm-01"], "EV-0001", counter)

    # golden_turns: main = 2 searches + task + brief; contracts = 1 search + its answer.
    assert counter.model == {"investigate_evidence": 4, "contracts": 2}
    assert counter.tools == {"investigate_evidence": 3, "contracts": 1}  # answers not counted
    assert counter.tasks == 1
    assert result.on.payload_hash and result.on.payload_hash == result.off_hash()
    assert result.on.payload_hash != result.off.payload_hash  # two case_ids (RT-05)
    assert result.on.seconds >= 0 and result.off.seconds >= 0
    printed = format_result(result)
    assert "agent: ok" in printed and "(same)" in printed
    assert "investigate_evidence 4 model / 3 tool; contracts 2 model / 1 tool (task 1)" in printed
    assert result.off.agent is not None and "unavailable: AgentOff" in result.off.agent
    assert eval_text_not_in(printed)


def eval_text_not_in(printed: str) -> bool:
    from scripts.smoke_llm import eval_message

    return eval_message("EV-0001")[:40] not in printed and "excerpt" not in printed


@pytest.mark.parametrize(
    ("summary", "status"),
    [
        ("Evidence agent: 3 new evidence items (9 in total), 1 source conflicts", "ok"),
        (
            "evidence agent unavailable: RateLimitError, deterministic evidence used",
            "unavailable: RateLimitError",
        ),
        (
            "evidence agent unavailable: NoValidOutput, deterministic evidence used",
            "unavailable: NoValidOutput",
        ),
        (None, "not run"),
    ],
)
def test_agent_status_comes_from_the_nodes_trace_line(summary: str | None, status: str) -> None:
    from scripts.smoke_llm import agent_status

    assert agent_status(summary) == status


def test_the_smoke_keeps_the_real_tools_but_never_writes_cases_to_the_database() -> None:
    """Review #22 point 2 (A): only the CaseStore is swapped; it is marked simulated."""
    from app.fakes import FakeCaseStore
    from scripts.smoke_llm import STORE_LINE, smoke_tools

    real = fake_tools()  # stands in for real_tools(): same ToolBundle type, no services needed
    tools = smoke_tools(real)
    assert isinstance(tools.store, FakeCaseStore) and tools.store is not real.store
    assert "store" in tools.simulated
    assert (tools.retriever, tools.procurement, tools.graph) == (
        real.retriever,
        real.procurement,
        real.graph,
    )
    assert "FakeCaseStore" in STORE_LINE
