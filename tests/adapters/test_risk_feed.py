"""McpRiskFeed against the REAL Platform MCP server (local processes, no Docker), and its
failure rules: no answer is never "no risk", a bug is never hidden as "risk unknown"."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest

from adapters.mcp_processes import external_service, free_port, mcp_server
from app.adapters import mcp_client
from app.adapters.risk import McpRiskFeed
from app.contracts import RiskFeed
from app.fakes import FakeRiskFeed
from app.graph.errors import RiskFeedUnavailable


@pytest.fixture(scope="module")
def service_url() -> Iterator[str]:
    with external_service() as url:
        yield url


@pytest.fixture(scope="module")
def feed(service_url: str) -> Iterator[RiskFeed]:
    with mcp_server(service_url) as url:
        typed: RiskFeed = McpRiskFeed(url)
        yield typed


@pytest.mark.parametrize("region", ["TW", "tw", "RO", "XX", None])
def test_the_mcp_feed_gives_the_same_alerts_as_the_fake(feed: RiskFeed, region: str | None) -> None:
    assert feed.alerts(region=region) == FakeRiskFeed().alerts(region=region)


def test_tw_is_the_high_veltro_alert(feed: RiskFeed) -> None:
    assert [(a.region, a.severity) for a in feed.alerts(region="TW")] == [("TW", "high")]


def test_mcp_server_down_is_unknown_not_empty() -> None:
    nowhere = McpRiskFeed(f"http://127.0.0.1:{free_port()}/mcp", timeout=5)
    with pytest.raises(RiskFeedUnavailable, match="not reachable") as info:
        nowhere.alerts(region="TW")
    assert info.value.hint is not None and "docker compose up" in info.value.hint
    assert info.value.__cause__ is not None  # the original error is kept


def test_third_party_service_down_is_unknown_not_empty() -> None:
    """Our MCP server is up, the provided service behind it is not: a tool error."""
    with mcp_server(f"http://127.0.0.1:{free_port()}") as url:
        with pytest.raises(RiskFeedUnavailable, match="UNKNOWN, not low"):
            McpRiskFeed(url).alerts(region="TW")


# --- without any server: the answer is stubbed ---------------------------------------------


def _answer(
    monkeypatch: pytest.MonkeyPatch, result: Any = None, error: Exception | None = None
) -> McpRiskFeed:
    """Stub the MCP session (app.adapters.mcp_client._call): no server needed."""

    async def call(url: str, tool: str, arguments: dict[str, Any]) -> Any:
        if error is not None:
            raise error
        return result

    monkeypatch.setattr(mcp_client, "_call", call)
    return McpRiskFeed("http://unused/mcp")


def _ok(alerts: list[dict[str, Any]]) -> SimpleNamespace:
    return SimpleNamespace(isError=False, content=[], structuredContent={"result": alerts})


def test_an_invalid_alert_makes_the_whole_answer_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    good = {"region": "RO", "topic": "flood", "severity": "medium", "text": "ok"}
    bad = {"region": "TW", "topic": "fab fire", "severity": "critical", "text": "x"}
    feed = _answer(monkeypatch, _ok([good, bad]))
    with pytest.raises(RiskFeedUnavailable, match="invalid alert"):
        feed.alerts()


def test_a_non_list_answer_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    feed = _answer(monkeypatch, SimpleNamespace(isError=False, content=[], structuredContent={}))
    with pytest.raises(RiskFeedUnavailable, match="not a list"):
        feed.alerts()


def test_a_bug_is_not_turned_into_risk_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    feed = _answer(monkeypatch, error=KeyError("region"))
    with pytest.raises(KeyError):
        feed.alerts()


def test_a_wrapped_connection_error_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    """What the installed mcp client really raises: httpx error inside an ExceptionGroup."""
    import httpx

    group = ExceptionGroup("unhandled errors in a TaskGroup", [httpx.ConnectError("refused")])
    feed = _answer(monkeypatch, error=group)
    with pytest.raises(RiskFeedUnavailable):
        feed.alerts()


def test_it_works_when_the_caller_has_a_running_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chainlit calls from inside an event loop: asyncio.run there would fail."""
    alert = {"region": "TW", "topic": "fab", "severity": "high", "text": "t"}
    feed = _answer(monkeypatch, _ok([alert]))

    async def inside() -> int:
        return len(feed.alerts(region="TW"))

    assert asyncio.run(inside()) == 1
