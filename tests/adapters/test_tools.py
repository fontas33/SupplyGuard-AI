"""The tool bundle and the procurement adapter without any service (no network, no .env)."""

import logging
from typing import Any

import pytest

from app.adapters.procurement import PostgresProcurementTools
from app.adapters.risk import McpRiskFeed
from app.adapters.tools import ALL_PARTS, ToolBundle, fake_tools, real_tools
from app.adapters.upstream import Neo4jUpstreamRegions
from app.contracts import make_idempotency_key
from app.fakes import FakeProcurement, mc17_plan_1
from app.knowledge.memory import PgVectorCaseMemory
from app.platform.case_store import PostgresCaseStore


def _never_connect() -> Any:
    raise AssertionError("this test must not open a connection")


def test_fake_tools_say_that_everything_is_simulated() -> None:
    assert fake_tools().simulated == ALL_PARTS


def test_real_tools_declare_what_is_still_fake(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="app.adapters.tools"):
        bundle = real_tools()  # nothing connects while building
    assert bundle.simulated == {"procurement.execute"}
    assert bundle.simulated_notice() == ["procurement.execute: simulated"]
    logged = [r.getMessage() for r in caplog.records]
    assert logged == [f"real tools: {line}" for line in bundle.simulated_notice()]


def test_real_tools_use_the_real_reads_and_feed() -> None:
    bundle = real_tools()
    assert isinstance(bundle.procurement, PostgresProcurementTools)
    assert isinstance(bundle.risk, McpRiskFeed)
    assert isinstance(bundle.regions, Neo4jUpstreamRegions)
    assert isinstance(bundle.store, PostgresCaseStore)
    assert isinstance(bundle.memory, PgVectorCaseMemory)
    assert bundle.simulated == {"procurement.execute"}


def test_an_unknown_simulated_part_fails_early() -> None:
    fake = fake_tools()
    with pytest.raises(ValueError, match="unknown simulated parts \\['procurment'\\]"):
        ToolBundle(
            procurement=fake.procurement,
            inventory=fake.inventory,
            graph=fake.graph,
            retriever=fake.retriever,
            risk=fake.risk,
            regions=fake.regions,
            memory=fake.memory,
            store=fake.store,
            simulated=frozenset({"procurment"}),  # type: ignore[arg-type]
        )


def test_open_pos_without_a_filter_fail_before_any_connection() -> None:
    tools = PostgresProcurementTools(writer=FakeProcurement(), connect=_never_connect)
    with pytest.raises(ValueError, match="needs component_id or supplier_id"):
        tools.get_open_purchase_orders()


def test_execute_goes_to_the_writer_with_the_same_idempotency() -> None:
    writer = FakeProcurement()
    tools = PostgresProcurementTools(writer=writer, connect=_never_connect)
    actions, _, _, _ = mc17_plan_1()
    key = make_idempotency_key("CASE-1", "a" * 64, 0)
    kwargs: dict[str, Any] = {
        "approval_id": "a" * 64,
        "idempotency_key": key,
        "approved_by": ["u-pm", "u-fc"],
    }
    first = tools.execute(actions[0], **kwargs)
    again = tools.execute(actions[0], **kwargs)
    assert first.success and not first.already_executed
    assert again.already_executed and again.external_id == first.external_id
    assert writer.calls == [key, key]


def test_real_bridge_takes_any_bundle_and_shows_what_is_simulated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No database, no LLM: the bundle, model and checkpointer are passed in."""
    from langgraph.checkpoint.memory import InMemorySaver

    import app.config
    from app.fakes import fake_extract_model
    from app.graph.bridge import WorkflowBridge

    def no_llm(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("real() must not build a model when one is passed")

    monkeypatch.setattr(app.config, "get_chat_model", no_llm)
    bundle = fake_tools()
    bridge = WorkflowBridge.real(
        tools=bundle,
        model=fake_extract_model(kind="out_of_scope"),
        checkpointer=InMemorySaver(),
    )
    assert bridge.store is bundle.store
    assert bridge.simulated == bundle.simulated_notice()
