"""Platform's McpRiskFeed (S3b: one MCP client) under OUR graph rules (read_alerts):
the region of the upstream only, "risk UNKNOWN" when the feed cannot answer (never "no risk"),
and a bug is never hidden as "risk unknown".

The real external-info service and MCP server run as local processes (no Docker).
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from typing import Any

import pytest

from adapters.mcp_processes import external_service, free_port, mcp_server
from app.contracts import RiskFeed
from app.fakes import FakeRiskFeed
from app.graph.case_data import read_alerts
from app.platform.mcp_clients import McpCaller, McpRiskFeed, McpToolError, McpUnavailable

UNKNOWN = "UNKNOWN (feed unavailable), not 'no risk'"


@pytest.fixture(scope="module")
def service_url() -> Iterator[str]:
    with external_service() as url:
        yield url


@pytest.fixture(scope="module")
def feed(service_url: str) -> Iterator[RiskFeed]:
    with mcp_server(service_url) as url:
        typed: RiskFeed = McpRiskFeed(url)
        yield typed


@pytest.mark.parametrize("region", ["TW", "RO", "XX", None])
def test_the_mcp_feed_gives_the_same_alerts_as_the_fake(feed: RiskFeed, region: str | None) -> None:
    assert feed.alerts(region=region) == FakeRiskFeed().alerts(region=region)


def test_tw_is_the_high_veltro_alert_in_the_graph(feed: RiskFeed) -> None:
    alerts, note = read_alerts(feed, "TW")  # S001 -> U01 -> TW (Neo4jUpstreamRegions)
    assert alerts is not None and [(a.region, a.severity) for a in alerts] == [("TW", "high")]
    assert note.startswith("External risk for TW: high")


def test_mcp_server_down_is_unknown_not_empty() -> None:
    nowhere = McpRiskFeed(f"http://127.0.0.1:{free_port()}/mcp", timeout=5)
    with pytest.raises(McpUnavailable):
        nowhere.alerts(region="TW")
    alerts, note = read_alerts(nowhere, "TW")
    assert alerts is None and UNKNOWN in note  # None, never () = "no alert"


def test_third_party_service_down_is_unknown_not_empty() -> None:
    """The MCP server is up, the provided service behind it is not: the server answers an
    error (McpToolError), and the graph still says UNKNOWN."""
    with mcp_server(f"http://127.0.0.1:{free_port()}") as url:
        feed = McpRiskFeed(url, timeout=10)
        with pytest.raises(McpToolError):
            feed.alerts(region="TW")
        alerts, note = read_alerts(feed, "TW")
    assert alerts is None and UNKNOWN in note


# --- without any server: the answer is stubbed ---------------------------------------------


def _answer(
    monkeypatch: pytest.MonkeyPatch, data: Any = None, error: Exception | None = None
) -> McpRiskFeed:
    """Stub McpCaller.call (Platform's client): no server needed."""

    def call(self: McpCaller, tool: str, arguments: Any) -> Any:
        if error is not None:
            raise error
        return data

    monkeypatch.setattr(McpCaller, "call", call)
    return McpRiskFeed("http://unused/mcp")


def test_an_invalid_alert_makes_the_whole_answer_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    """One bad alert could be the high one: the whole answer is UNKNOWN, not "fewer alerts"."""
    good = {"region": "RO", "topic": "flood", "severity": "medium", "text": "ok"}
    bad = {"region": "TW", "topic": "fab fire", "severity": "critical", "text": "x"}
    alerts, note = read_alerts(_answer(monkeypatch, [good, bad]), "TW")
    assert alerts is None and UNKNOWN in note


def test_a_non_list_answer_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    alerts, note = read_alerts(_answer(monkeypatch, {"alerts": []}), "TW")
    assert alerts is None and UNKNOWN in note


def test_a_bug_is_not_turned_into_risk_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    feed = _answer(monkeypatch, error=KeyError("region"))
    with pytest.raises(KeyError):
        read_alerts(feed, "TW")


def test_it_works_when_the_caller_has_a_running_loop(feed: RiskFeed) -> None:
    """Chainlit calls from inside an event loop: Platform's client runs its own loop thread."""

    async def inside() -> int:
        return len(feed.alerts(region="TW"))

    assert asyncio.run(inside()) == 1
