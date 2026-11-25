"""Traces group by case and never carry finance-confidential values."""

from __future__ import annotations

import json
from typing import Annotated, Any, TypedDict

import pytest
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langsmith import Client

from app.guardrails.access import WITHHELD
from app.guardrails.data import document
from app.guardrails.tracing import redact_trace, trace_config


def test_one_thread_per_case() -> None:
    config = trace_config("CASE-7", user_id="u-pm-01", step="approval")
    assert config["configurable"] == {"thread_id": "CASE-7"}
    assert config["metadata"]["thread_id"] == "CASE-7"
    assert config["metadata"]["role"] == "procurement_manager"
    assert "step:approval" in config["tags"]


def test_finance_values_are_removed_from_trace_payloads() -> None:
    _, sheet = document("DOC-FIN-01-v1")
    payload = {
        "messages": [
            {"role": "tool", "content": sheet},
            {"role": "user", "content": "MC-17 status?"},
        ],
        "cost_eur": 30378,
    }
    clean = redact_trace(payload)
    assert WITHHELD in clean["messages"][0]["content"]
    assert clean["messages"][1]["content"] == "MC-17 status?" and clean["cost_eur"] == 30378


SECRET = "Our margin on tier A customers is 32% this quarter."


def test_messages_models_and_dataclasses_are_redacted_too() -> None:
    """The graph state holds HumanMessage / Evidence objects, not dicts: they must not slip by."""
    from dataclasses import dataclass

    from app.contracts import Evidence

    @dataclass
    class Note:
        text: str

    class Opaque:
        def __str__(self) -> str:
            return SECRET

    evidence = Evidence(
        evidence_id="DOC-EM-ATLAS-01#0",  # any document: the values are what is checked
        source_id="DOC-EM-ATLAS-01",
        source_type="email",
        access_scope="internal",
        claim=SECRET,
        excerpt=SECRET,
    )
    clean = redact_trace(
        {
            "messages": [HumanMessage("MC-17 is late. " + SECRET)],
            "evidence": [evidence],
            "note": Note(SECRET),
            "other": Opaque(),
            "days": 12,
        }  # fmt: skip
    )
    text = str(clean)
    assert "32%" not in text and WITHHELD in text
    assert "MC-17 is late." in clean["messages"][0]["content"]  # the rest of the text stays
    assert clean["evidence"][0]["evidence_id"] == "DOC-EM-ATLAS-01#0" and clean["days"] == 12


def test_tracing_off_creates_no_client(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.guardrails import tracing

    def no_client() -> None:
        raise AssertionError("tracing is off: no LangSmith client")

    monkeypatch.setattr(tracing, "_tracing_enabled", lambda: False)
    monkeypatch.setattr(tracing, "redacting_client", no_client)
    with tracing.case_tracing():
        pass


class _State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


class _Sent:
    status_code = 200

    def json(self) -> dict[str, object]:
        return {}

    def raise_for_status(self) -> None:
        return None


def _traced_graph_run(monkeypatch: pytest.MonkeyPatch, client: object) -> str:
    """A small LangGraph run inside case_tracing(); returns what LangSmith WOULD receive.

    The state holds a HumanMessage, as the graph's does: that is the case dict-only redaction
    missed. The client's HTTP layer is replaced, so nothing leaves the process.
    """
    from app.guardrails import tracing

    sent: list[str] = []

    def request(_client: Client, method: str, path: str, *args: Any, **kwargs: Any) -> _Sent:
        body = (kwargs.get("request_kwargs") or {}).get("data", b"")
        sent.append(body.decode() if isinstance(body, bytes) else json.dumps(body, default=str))
        return _Sent()

    monkeypatch.setattr(Client, "request_with_retries", request)
    monkeypatch.setattr(tracing, "_tracing_enabled", lambda: True)
    monkeypatch.setattr(tracing, "redacting_client", lambda: client)

    def intake(state: _State) -> dict[str, list[AnyMessage]]:
        return {"messages": [AIMessage("Read the message.")]}

    builder = StateGraph(_State)
    builder.add_node("intake", intake)
    builder.add_edge(START, "intake")
    builder.add_edge("intake", END)
    graph = builder.compile()
    with tracing.case_tracing():
        graph.invoke(
            {"messages": [HumanMessage("Atlas says MC-17 is 12 days late. " + SECRET)]},
            trace_config("CASE-TRACE", user_id="u-fc-01", step="start"),
        )
    assert sent, "nothing was traced: the test would prove nothing"
    return " ".join(sent)


def test_a_graph_run_reaches_langsmith_without_finance_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.guardrails.access import FINANCE_PATTERNS
    from app.guardrails.tracing import make_redacting_client

    client = make_redacting_client(
        api_key="test", api_url="http://127.0.0.1:9", auto_batch_tracing=False
    )
    blob = _traced_graph_run(monkeypatch, client)
    assert "case CASE-TRACE / start" in blob and "Atlas says MC-17" in blob  # still useful
    assert not any(p.search(blob) for p in FINANCE_PATTERNS)


def test_a_plain_client_would_send_the_margin(monkeypatch: pytest.MonkeyPatch) -> None:
    """The control: the same run through a client without redaction sends the value."""
    client = Client(api_key="test", api_url="http://127.0.0.1:9", auto_batch_tracing=False)
    assert "32%" in _traced_graph_run(monkeypatch, client)
