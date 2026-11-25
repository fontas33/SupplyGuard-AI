"""Traces group by case and never carry finance-confidential values."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Any, TypedDict

import pytest
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langsmith import Client, run_trees, tracing_context
from langsmith._internal._serde import dumps_json

from app.guardrails import tracing
from app.guardrails.access import FINANCE_PATTERNS, WITHHELD
from app.guardrails.data import REPO_ROOT, document
from app.guardrails.tracing import make_redacting_client, redact_trace, trace_config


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


class _Exported:
    """A clean str(), but LangSmith serializes it its own way: through to_dict()."""

    def __str__(self) -> str:
        return "an export"

    def to_dict(self) -> dict[str, str]:
        return {"note": SECRET}


def test_any_other_object_is_sent_as_its_checked_text() -> None:
    """Review #24: returning the object when its str() was clean let LangSmith send to_dict()."""
    assert "32%" in dumps_json({"x": _Exported()}).decode()  # the object as LangSmith sends it
    assert redact_trace(_Exported()) == "an export"
    assert "32%" not in dumps_json(redact_trace({"x": _Exported()})).decode()


class _State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


class _Sent:
    status_code = 200

    def json(self) -> dict[str, object]:
        return {}

    def raise_for_status(self) -> None:
        return None


def _capture_sent(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace the HTTP layer of every LangSmith client: the list fills with what WOULD be sent."""
    sent: list[str] = []

    def request(_client: Client, method: str, path: str, *args: Any, **kwargs: Any) -> _Sent:
        body = (kwargs.get("request_kwargs") or {}).get("data", b"")
        sent.append(body.decode() if isinstance(body, bytes) else json.dumps(body, default=str))
        return _Sent()

    monkeypatch.setattr(Client, "request_with_retries", request)
    return sent


def _offline(**kwargs: Any) -> dict[str, Any]:
    return {
        "api_key": "test",
        "api_url": "http://127.0.0.1:9",
        "auto_batch_tracing": False,
    } | kwargs


def _traced_graph_run(monkeypatch: pytest.MonkeyPatch, client: object) -> str:
    """A small LangGraph run inside case_tracing(); returns what LangSmith WOULD receive.

    The state holds a HumanMessage, as the graph's does: that is the case dict-only redaction
    missed. The client's HTTP layer is replaced, so nothing leaves the process.
    """
    sent = _capture_sent(monkeypatch)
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
    blob = _traced_graph_run(monkeypatch, make_redacting_client(**_offline()))
    assert "case CASE-TRACE / start" in blob and "Atlas says MC-17" in blob  # still useful
    assert not any(p.search(blob) for p in FINANCE_PATTERNS)


def test_a_plain_client_would_send_the_margin(monkeypatch: pytest.MonkeyPatch) -> None:
    """The control: the same run through a client without redaction sends the value."""
    assert "32%" in _traced_graph_run(monkeypatch, Client(**_offline()))


# --- Outside the bridge: the process-wide client (review #24) ---------------------------------


def _ping_outside_the_bridge(monkeypatch: pytest.MonkeyPatch) -> str:
    """A LangChain call with tracing on but outside case_tracing(), like check_services' ping."""
    from langchain_core.language_models import FakeListChatModel

    sent = _capture_sent(monkeypatch)
    with tracing_context(enabled=True):  # the autouse no_remote_tracing turns it off for tests
        FakeListChatModel(responses=["pong"]).invoke("Reply with the word pong. " + SECRET)
    assert sent, "nothing was traced: the test would prove nothing"
    return " ".join(sent)


def test_install_puts_every_langchain_call_through_the_redacting_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = make_redacting_client(**_offline())
    monkeypatch.setattr(run_trees, "_CLIENT", None)  # the process-wide client, restored after
    monkeypatch.setattr(tracing, "_tracing_enabled", lambda: True)
    monkeypatch.setattr(tracing, "redacting_client", lambda: client)
    assert tracing.install_redacting_client()
    assert run_trees.get_cached_client() is client
    blob = _ping_outside_the_bridge(monkeypatch)
    assert "Reply with the word pong." in blob  # still useful
    assert not any(p.search(blob) for p in FINANCE_PATTERNS)


def test_without_install_the_default_client_sends_the_margin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The control: a plain process-wide client, as before this change."""
    monkeypatch.setattr(run_trees, "_CLIENT", Client(**_offline()))
    assert "32%" in _ping_outside_the_bridge(monkeypatch)


def test_install_does_nothing_with_tracing_off(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_client() -> None:
        raise AssertionError("tracing is off: no LangSmith client")

    monkeypatch.setattr(run_trees, "_CLIENT", None)
    monkeypatch.setattr(tracing, "_tracing_enabled", lambda: False)
    monkeypatch.setattr(tracing, "redacting_client", no_client)
    assert tracing.install_redacting_client() is False
    assert run_trees._CLIENT is None


_PROBE = """
import sys
import app.config
from langsmith import run_trees
loaded = "app.guardrails.tracing" in sys.modules
from app.guardrails.tracing import redact_trace
client = run_trees._CLIENT
print(loaded, client is not None and client._hide_inputs is client._hide_outputs is redact_trace)
"""


@pytest.mark.parametrize(
    ("on", "expected"), [("true", ["True", "True"]), ("false", ["False", "False"])]
)
def test_app_config_installs_it_at_process_start(
    tmp_path: Path, on: str, expected: list[str]
) -> None:
    """A fresh process: importing app.config is enough. Off: it does not even import tracing.

    Run from tmp_path, so the .env of the repo is not read: the test sets every variable itself.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LANGSMITH_", "LANGCHAIN_"))}
    names = (
        "LANGSMITH_TRACING",
        "LANGSMITH_TRACING_V2",
        "LANGCHAIN_TRACING_V2",
        "LANGCHAIN_TRACING",
    )
    env |= dict.fromkeys(names, on) | {
        "LANGSMITH_API_KEY": "test-not-a-key",
        "LANGSMITH_ENDPOINT": "http://127.0.0.1:9",
        "PYTHONPATH": str(REPO_ROOT),
    }
    result = subprocess.run(
        [sys.executable, "-c", _PROBE],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == expected
