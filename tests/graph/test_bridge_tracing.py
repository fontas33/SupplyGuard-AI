"""LangSmith in the bridge (review S4, point 1): every graph run of the app goes through
case_tracing(), so it reaches LangSmith only through Quality's redacting client, and nothing is
traced when LANGSMITH_TRACING is off.

No network: the client's HTTP layer is replaced, so the tests read exactly what WOULD be sent.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from agents.scripts import golden_turns
from langsmith import Client, tracing_context
from langsmith._internal._serde import dumps_json
from langsmith.run_helpers import get_tracing_context
from markers import needs_support_data
from quality.fake_agent import scripted

from app.contracts import Evidence
from app.fakes import load_users
from app.graph.bridge import WorkflowBridge
from app.guardrails import tracing
from app.guardrails.access import FINANCE_PATTERNS
from app.guardrails.tracing import make_redacting_client, redact_trace
from graph.helpers import ATLAS_12, Rig, extract

FINANCE_TEXT = "Atlas gross margin is 18% on this line."  # matches FINANCE_PATTERNS (PRO-10)
FC = load_users()["u-fc-01"]


class _Sent:
    status_code = 200

    def json(self) -> dict[str, Any]:
        return {}

    def raise_for_status(self) -> None:
        return None


def _offline_client(monkeypatch: pytest.MonkeyPatch) -> tuple[Client, list[str]]:
    """The redacting client, with tracing on and its HTTP layer replaced: what it would send."""
    sent: list[str] = []

    def request(_client: Client, method: str, path: str, *args: Any, **kwargs: Any) -> _Sent:
        body = (kwargs.get("request_kwargs") or {}).get("data", b"")
        sent.append(body.decode() if isinstance(body, bytes) else json.dumps(body, default=str))
        return _Sent()

    client = make_redacting_client(
        api_key="test-not-a-key", api_url="http://localhost:1", auto_batch_tracing=False
    )
    monkeypatch.setattr(Client, "request_with_retries", request)
    monkeypatch.setattr(tracing, "_tracing_enabled", lambda: True)
    monkeypatch.setattr(tracing, "redacting_client", lambda: client)
    return client, sent


def _bridge() -> WorkflowBridge:
    rig = Rig()
    rig.build(extract(**ATLAS_12))
    return WorkflowBridge(rig.app, rig.store)


@needs_support_data
def test_every_graph_run_uses_the_redacting_client(monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _offline_client(monkeypatch)
    bridge = _bridge()
    seen: list[dict[str, Any]] = []
    original = bridge.graph.invoke

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(get_tracing_context())
        return original(*args, **kwargs)

    monkeypatch.setattr(bridge.graph, "invoke", spy)
    bridge.start(load_users()["u-pm-01"], "C-TRACE-1", "late")
    assert seen, "the bridge never called graph.invoke"
    assert all(s["client"] is client and s["enabled"] is True for s in seen)


@needs_support_data
def test_tracing_off_means_no_client_and_nothing_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_client() -> Client:
        raise AssertionError("tracing is off: no LangSmith client may be created")

    monkeypatch.setattr(tracing, "_tracing_enabled", lambda: False)
    monkeypatch.setattr(tracing, "redacting_client", no_client)
    _bridge().start(load_users()["u-pm-01"], "C-TRACE-OFF", "late")


@needs_support_data
def test_a_margin_in_the_message_never_leaves_the_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, sent = _offline_client(monkeypatch)
    with tracing_context(enabled=True):  # the autouse no_remote_tracing turns it off for tests
        _bridge().start(FC, "C-TRACE-2", "Atlas says MC-17 is 12 days late. " + FINANCE_TEXT)
    blob = " ".join(sent)
    assert sent, "nothing was traced: the test would prove nothing"
    assert "case C-TRACE-2 / start" in blob and "Atlas says MC-17" in blob  # still useful
    assert not any(p.search(blob) for p in FINANCE_PATTERNS), "a finance value left the process"


def test_redacting_client_hides_finance_text_inside_evidence() -> None:
    evidence = Evidence(
        evidence_id="DOC-PRO-10#1",
        source_id="DOC-PRO-10",
        source_type="contract",
        access_scope="internal",
        claim="margin",
        excerpt=FINANCE_TEXT,
    )
    client = Client(
        api_key="test-not-a-key",
        api_url="http://localhost:1",
        hide_inputs=redact_trace,
        hide_outputs=redact_trace,
        auto_batch_tracing=False,
    )
    wire = dumps_json(client._hide_run_inputs({"evidence": [evidence]})).decode()
    assert "18%" not in wire


@needs_support_data
def test_the_evidence_agent_and_its_subagent_trace_only_through_the_redacting_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review #24 (Georgios): the Deep Agent, its task call and the contracts subagent all run
    inside graph.invoke, so they inherit case_tracing()'s client (a context variable)."""
    client, _ = _offline_client(monkeypatch)
    sent: list[tuple[Client, str]] = []

    def request(sender: Client, method: str, path: str, *args: Any, **kwargs: Any) -> _Sent:
        body = (kwargs.get("request_kwargs") or {}).get("data", b"")
        sent.append((sender, body.decode() if isinstance(body, bytes) else str(body)))
        return _Sent()

    monkeypatch.setattr(Client, "request_with_retries", request)  # also records WHO sends
    rig = Rig()
    rig.build(
        extract(**{**ATLAS_12, "supplier_text": "Atlas Components"}),
        agent_model=scripted(*golden_turns()),
    )
    with tracing_context(enabled=True):  # the autouse no_remote_tracing turns it off for tests
        WorkflowBridge(rig.app, rig.store).start(
            FC, "C-TRACE-3", "Atlas 12 days MC-17. " + FINANCE_TEXT
        )
    subagent = [body for _, body in sent if "Atlas S001 MC-17 contract terms" in body]
    assert subagent, "the contracts subagent was not traced: the test would prove nothing"
    assert all(sender is client for sender, _ in sent)  # no run took the default client
    blob = " ".join(body for _, body in sent)
    assert not any(p.search(blob) for p in FINANCE_PATTERNS), "a finance value left the process"
