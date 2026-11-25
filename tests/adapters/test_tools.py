"""The tool bundle without any service (no network, no .env)."""

import logging
from typing import Any

import pytest

from app.adapters.tools import ALL_PARTS, ToolBundle, fake_tools, real_tools
from app.adapters.upstream import Neo4jUpstreamRegions
from app.knowledge.hybrid import HybridRetriever
from app.knowledge.memory import PgVectorCaseMemory
from app.knowledge.retriever import PgVectorRetriever
from app.platform.case_store import PostgresCaseStore
from app.platform.mcp_clients import McpProcurement, McpRiskFeed


def _never_connect() -> Any:
    raise AssertionError("this test must not open a connection")


def test_fake_tools_say_that_everything_is_simulated() -> None:
    assert fake_tools().simulated == ALL_PARTS


def test_real_tools_simulate_nothing(caplog: pytest.LogCaptureFixture) -> None:
    """S3b: procurement.execute is real (the procurement MCP): no 'simulated' line at all."""
    with caplog.at_level(logging.WARNING, logger="app.adapters.tools"):
        bundle = real_tools()  # nothing connects while building
    assert bundle.simulated == frozenset()
    assert bundle.simulated_notice() == []
    assert caplog.records == []


def test_real_tools_use_the_real_implementations() -> None:
    bundle = real_tools()
    assert isinstance(bundle.procurement, McpProcurement)  # reads AND execute
    assert isinstance(bundle.risk, McpRiskFeed)
    assert isinstance(bundle.regions, Neo4jUpstreamRegions)
    assert isinstance(bundle.store, PostgresCaseStore)
    assert isinstance(bundle.memory, PgVectorCaseMemory)
    # #17: hybrid (BM25 + pgvector), pgvector stays the dense side
    assert isinstance(bundle.retriever, HybridRetriever)
    assert isinstance(bundle.retriever.dense, PgVectorRetriever)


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
