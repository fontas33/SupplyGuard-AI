"""LangSmith in the bridge (review S4, point 1): every graph run of the app goes through
tracing_context(**TRACING), and TRACING is OFF until redact_trace hides Pydantic objects too.

No network: the client is never asked to send anything (the spy only reads the context, the
leak test calls the client's own hide_inputs and the langsmith serializer).
"""

from __future__ import annotations

from typing import Any

import pytest
from langsmith import Client, tracing_context
from langsmith import utils as ls_utils
from langsmith._internal._serde import dumps_json
from langsmith.run_helpers import get_tracing_context
from markers import needs_support_data

from app.contracts import Evidence
from app.fakes import load_users
from app.graph.bridge import TRACING, WorkflowBridge
from app.guardrails.tracing import redact_trace
from graph.helpers import ATLAS_12, Rig, extract

FINANCE_TEXT = "Atlas gross margin is 18% on this line."  # matches FINANCE_PATTERNS (PRO-10)


@needs_support_data
def test_every_graph_run_is_inside_the_bridge_tracing_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")  # what .env.example says
    rig = Rig()
    rig.build(extract(**ATLAS_12))
    seen: list[dict[str, Any]] = []
    original = rig.app.invoke

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append({**get_tracing_context(), "on": ls_utils.tracing_is_enabled()})
        with tracing_context(enabled=False):  # recorded above; the graph itself never traces
            return original(*args, **kwargs)

    monkeypatch.setattr(rig.app, "invoke", spy)
    # Tracing ON around the bridge (the autouse no_remote_tracing turns it off for tests): only the
    # bridge's own context may turn it off.
    with tracing_context(enabled=True):
        WorkflowBridge(rig.app, rig.store).start(load_users()["u-pm-01"], "C-TRACE-1", "late")

    assert seen, "the bridge never called graph.invoke"
    assert all(s["enabled"] is TRACING.get("enabled") for s in seen)
    assert all(s["on"] is False for s in seen)  # .env says true, the bridge says no


def test_tracing_is_off_while_redact_trace_keeps_pydantic_objects() -> None:
    assert TRACING == {"enabled": False}


@pytest.mark.xfail(
    strict=True,
    reason="Quality: redact_trace keeps BaseModel values as they are (fix: model_dump first). "
    "When this passes, switch TRACING to {'client': redacting_client()}.",
)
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
