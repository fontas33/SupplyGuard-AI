"""Traces group by case and never carry finance-confidential values."""

from __future__ import annotations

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
