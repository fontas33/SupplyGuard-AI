"""The one workflow bridge the chat talks to. Owner: Interface."""

from __future__ import annotations

from functools import cache

from app.contracts import WorkflowBridgeProtocol
from app.fakes import FakeBridge


@cache
def get_bridge() -> WorkflowBridgeProtocol:
    """FakeBridge until the real app/graph/bridge.py is wired (same answers, same contract)."""
    return FakeBridge()
