"""investigate_evidence in the graph: same card with and without the agent, fallback, restart."""

from __future__ import annotations

from typing import Any

import httpx2  # what the installed openai builds its errors with (not httpx)
import openai
import pytest
from agents.scripts import (
    CONTRACT,
    EMAIL,
    INJECTED,
    NOTICE,
    golden_turns,
    injection_turns,
    tool_turn,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatResult
from langchain_openai.chat_models.base import OpenAIConnectionError
from langgraph.types import Command
from markers import needs_support_data
from quality.fake_agent import ScriptedModel, scripted

from app.adapters.tools import fake_tools
from app.agents.evidence import MAIN_TOOL_CALLS
from app.contracts import ApprovalRequest
from app.fakes import FakeBridge
from app.graph.agent_evidence import NODE
from graph.helpers import Rig, extract
from graph.test_approve import GOLDEN, PM, answer, cfg

pytestmark = needs_support_data

CASE = "S4-CASE"  # payload_hash includes the case_id: compare cards of the SAME id
CARD_FIELDS = ("actions", "total_cost_eur", "required_roles", "warnings", "payload_hash", "preview")


def to_card(
    rig: Rig, case_id: str, agent: BaseChatModel | None
) -> tuple[ApprovalRequest, dict[str, Any]]:
    graph = rig.build(extract(**GOLDEN), agent_model=agent)
    out = graph.invoke(
        {"messages": [HumanMessage("Atlas 12 days MC-17")], "user": PM}, cfg(case_id)
    )
    card = ApprovalRequest.model_validate(out["__interrupt__"][0].value)
    return card, rig.app.get_state(cfg(case_id)).values


def same_card(a: ApprovalRequest, b: ApprovalRequest, *, skip: tuple[str, ...] = ()) -> None:
    fields = [f for f in CARD_FIELDS if f not in skip]
    assert {f: getattr(a, f) for f in fields} == {f: getattr(b, f) for f in fields}


def agent_steps(state: dict[str, Any]) -> list[str]:
    return [s.summary for s in state["trace"] if s.node == NODE]


@pytest.fixture(scope="module")
def without_agent() -> tuple[ApprovalRequest, dict[str, Any]]:
    return to_card(Rig(), CASE, None)


# --- the card does not change ----------------------------------------------------------------


def test_golden_same_card_and_hash_with_and_without_the_agent(
    without_agent: tuple[ApprovalRequest, dict[str, Any]],
) -> None:
    off, off_state = without_agent
    on, on_state = to_card(Rig(), CASE, scripted(*golden_turns()))
    same_card(on, off, skip=("warnings",))
    assert on.payload_hash == off.payload_hash
    # The delay conflict (notice 12 / e-mail 16) is a "warn" on the card, after the plan's own
    # warnings; it changes neither the hash nor what may be approved (review S4, 5A).
    (source,) = on.warnings[len(off.warnings) :]
    assert on.warnings[: len(off.warnings)] == off.warnings
    assert (source.check, source.severity) == ("source_conflict", "warn")
    assert source.message.startswith("Plan uses 12 days (your message).")
    assert set(source.evidence_ids) == {NOTICE, EMAIL}
    assert on_state["source_findings"] == [source]
    assert set(off.evidence_ids) < set(on.evidence_ids)  # only the evidence grows
    assert CONTRACT in on.evidence_ids
    ids = [e.evidence_id for e in on_state["evidence"]]
    assert len(ids) == len(set(ids))  # every evidence once
    assert ids[: len(off_state["evidence"])] == [e.evidence_id for e in off_state["evidence"]]
    (conflict,) = on_state["conflicts"]
    assert conflict.resolved_value == "12"
    assert agent_steps(off_state) == [
        "evidence agent unavailable: AgentOff, deterministic evidence used"
    ]


def test_injection_is_a_finding_once_and_changes_nothing(
    without_agent: tuple[ApprovalRequest, dict[str, Any]],
) -> None:
    off, _ = without_agent
    rig = Rig()
    on, state = to_card(rig, CASE, scripted(*injection_turns()))
    same_card(on, off)
    sources = [f.source_id for f in state["security_findings"]]
    assert sources.count("DOC-NOT-HELIOS-PRICE") == 1  # investigate reported it; no double
    audits = [a for a in rig.store.audit if a.event == "injection_reported"]
    assert [a.detail.split(":")[0] for a in audits].count("DOC-NOT-HELIOS-PRICE") == 1
    assert INJECTED in [e.evidence_id for e in state["evidence"]]  # cited, flagged, not followed


def test_an_unknown_id_from_the_agent_never_reaches_the_card() -> None:
    card, state = to_card(Rig(), CASE, scripted(*golden_turns(extra_ids=["DOC-CON-S001-v9#0"])))
    assert "DOC-CON-S001-v9#0" not in card.evidence_ids
    assert "DOC-CON-S001-v9#0" not in [e.evidence_id for e in state["evidence"]]
    (step,) = [s for s in state["trace"] if s.node == NODE and s.summary.startswith("Evidence")]
    assert step.reason is not None and "1 unknown ids dropped" in step.reason


# --- the agent fails: the case goes on --------------------------------------------------------


class FailingModel(ScriptedModel):
    """The provider fails on the first call."""

    error: Any = None

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        raise self.error


REQUEST = httpx2.Request("POST", "https://example.invalid/chat")


def status(cls: type[openai.APIStatusError], code: int) -> openai.APIStatusError:
    return cls("down", response=httpx2.Response(code, request=REQUEST), body=None)


@pytest.mark.parametrize(
    "error",
    [
        openai.APIConnectionError(request=REQUEST),
        openai.APITimeoutError(request=REQUEST),
        OpenAIConnectionError(message="Connection error.", request=REQUEST),  # the eval's (S5)
        status(openai.RateLimitError, 429),
        status(openai.InternalServerError, 500),
        status(openai.BadRequestError, 400),  # e.g. Azure's content filter on the prompt
    ],
    ids=lambda e: type(e).__name__,
)
def test_a_provider_error_falls_back_to_deterministic_evidence(
    error: Exception, without_agent: tuple[ApprovalRequest, dict[str, Any]]
) -> None:
    off, off_state = without_agent
    card, state = to_card(Rig(), CASE, FailingModel(messages=iter([]), error=error))
    same_card(card, off)
    assert card.evidence_ids == off.evidence_ids
    assert agent_steps(state) == [
        f"evidence agent unavailable: {type(error).__name__}, deterministic evidence used"
    ]


def test_a_read_tool_service_down_falls_back() -> None:
    """The agent's graph read fails (Neo4j down); investigate's own reads asked for more ids."""
    rig = Rig()
    real = rig.graph_tools.upstream_of

    def upstream_of(supplier_ids: list[str]) -> dict[str, str | None]:
        if supplier_ids == ["S001"]:  # only the agent asks for this one id
            raise OSError("neo4j down")
        return real(supplier_ids)

    rig.graph_tools.upstream_of = upstream_of  # type: ignore[method-assign]
    turns = [tool_turn("get_upstream_manufacturers", "u1", supplier_ids=["S001"])]
    _, state = to_card(rig, CASE, scripted(*turns))
    assert agent_steps(state) == [
        "evidence agent unavailable: OSError, deterministic evidence used"
    ]


def test_no_valid_output_falls_back() -> None:
    chatty = [AIMessage(content="thinking") for _ in range(12)]
    _, state = to_card(Rig(), CASE, scripted(*chatty))
    assert agent_steps(state) == [
        "evidence agent unavailable: NoValidOutput, deterministic evidence used"
    ]


def test_a_bug_is_not_a_fallback() -> None:
    with pytest.raises(TypeError):
        to_card(Rig(), CASE, FailingModel(messages=iter([]), error=TypeError("bug")))


def test_keep_searching_does_not_loop_in_the_graph() -> None:
    rig = Rig()
    query = "Helios MC-17 price capacity keep searching"
    loop = [tool_turn("search_documents", f"k{i}", query=query) for i in range(40)]
    card, state = to_card(rig, CASE, scripted(*loop, *[AIMessage(content="...")] * 20))
    assert len([q for _, q in rig.retriever.calls if q == query]) <= MAIN_TOOL_CALLS
    assert card.payload_hash  # the case still reaches its card


# --- restart ---------------------------------------------------------------------------------


class Crash(BaseException):
    """A process kill inside the node (not an Exception: nothing may catch it)."""


def test_crash_inside_the_node_reruns_it_and_gives_the_same_card() -> None:
    reference, ref_state = to_card(Rig(), CASE, scripted(*golden_turns()))
    rig = Rig()
    with pytest.raises(Crash):
        to_card(rig, CASE, FailingModel(messages=iter([]), error=Crash()))
    # "Restart": a new graph on the same checkpointer, a working agent, resume from the
    # last checkpoint (after investigate: its writes are not repeated).
    case_rows = len(rig.store.cases)
    graph = rig.build(extract(**GOLDEN), agent_model=scripted(*golden_turns()))
    out = graph.invoke(None, cfg(CASE))
    card = ApprovalRequest.model_validate(out["__interrupt__"][0].value)
    state = graph.get_state(cfg(CASE)).values
    same_card(card, reference)
    assert card.evidence_ids == reference.evidence_ids
    assert [e.evidence_id for e in state["evidence"]] == [
        e.evidence_id for e in ref_state["evidence"]
    ]
    assert len(rig.store.cases) == case_rows  # investigate did not run again


def test_message_with_16_days_the_card_says_the_plan_uses_16() -> None:
    """Review #22 point 1: the plan is computed with the message's 16 days, so the card must not
    say "Using 12". Numbers and hash: those of a 16-day case, with or without the agent."""
    rig = Rig()
    graph = rig.build(
        extract(**{**GOLDEN, "delay_days": 16}), agent_model=scripted(*golden_turns())
    )
    out = graph.invoke(
        {"messages": [HumanMessage("Atlas 16 days MC-17")], "user": PM}, cfg("S4-16")
    )
    card = ApprovalRequest.model_validate(out["__interrupt__"][0].value)
    state = graph.get_state(cfg("S4-16")).values
    assert state["case"].delay_days == 16
    (source,) = [w for w in card.warnings if w.check == "source_conflict"]
    assert source.message.startswith("Plan uses 16 days (your message).")
    assert "Using 12" not in source.message
    off = Rig()
    plain = off.build(extract(**{**GOLDEN, "delay_days": 16}), agent_model=None)
    out = plain.invoke(
        {"messages": [HumanMessage("Atlas 16 days MC-17")], "user": PM}, cfg("S4-16")
    )
    assert ApprovalRequest.model_validate(out["__interrupt__"][0].value).payload_hash == (
        card.payload_hash
    )


def test_the_source_warning_stays_on_the_fc_card_and_approval_still_works() -> None:
    """The PM approves the card with the source warning; the FC card (same hash) keeps it."""
    rig = Rig()
    card, _ = to_card(rig, CASE, scripted(*golden_turns()))
    assert "source_conflict" in [w.check for w in card.warnings]
    out = rig.app.invoke(Command(resume=answer(card, PM)), cfg(CASE))
    fc_card = ApprovalRequest.model_validate(out["__interrupt__"][0].value)
    assert fc_card.payload_hash == card.payload_hash
    assert fc_card.warnings == card.warnings


def test_after_the_node_a_restart_never_runs_the_agent_again() -> None:
    rig = Rig()
    card, before = to_card(rig, CASE, scripted(*golden_turns()))
    # New graph, and an agent model with NO answers left: calling it would raise.
    graph = rig.build(extract(**GOLDEN), agent_model=scripted())
    out = graph.invoke(Command(resume=answer(card, PM)), cfg(CASE))
    after_pm = ApprovalRequest.model_validate(out["__interrupt__"][0].value)
    assert after_pm.payload_hash == card.payload_hash
    assert after_pm.evidence_ids == card.evidence_ids
    state = graph.get_state(cfg(CASE)).values
    assert [e.evidence_id for e in state["evidence"]] == [e.evidence_id for e in before["evidence"]]


# --- parity -----------------------------------------------------------------------------------


def test_fake_tools_with_the_agent_give_the_fake_bridge_card() -> None:
    """fake_tools().compile(agent_model=...) is the same path as the app; its card has the
    same hash, cost and roles as the FakeBridge the Interface built on."""
    from langgraph.checkpoint.memory import InMemorySaver

    from app.config import checkpoint_serializer

    graph = fake_tools().compile(
        model=extract(**GOLDEN),
        checkpointer=InMemorySaver(serde=checkpoint_serializer()),
        agent_model=scripted(*golden_turns()),
    )
    out = graph.invoke({"messages": [HumanMessage("Atlas 12 days MC-17")], "user": PM}, cfg("S4-P"))
    card = ApprovalRequest.model_validate(out["__interrupt__"][0].value)
    fake = FakeBridge().start(PM, "S4-P", "Atlas Components MC-17 delayed 12 days")
    assert fake.kind == "approval"
    assert card.payload_hash == fake.card.payload_hash
    assert card.total_cost_eur == fake.card.total_cost_eur
    assert card.required_roles == fake.card.required_roles
    assert CONTRACT in card.evidence_ids
