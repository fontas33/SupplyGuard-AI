"""The one workflow bridge the chat talks to. Owner: Interface.

The real bridge (app/graph/bridge.py) is the default. SUPPLYGUARD_BRIDGE=fake runs the chat on
FakeBridge instead (no model, no database for the workflow), for a quick look at the screens.
"""

from __future__ import annotations

import os
from functools import cache

from app.contracts import WorkflowBridgeProtocol
from app.fakes import FakeBridge


class WorkflowUnavailable(Exception):
    """The real workflow could not be built (a missing key, PostgreSQL down...)."""


@cache
def get_bridge() -> WorkflowBridgeProtocol:
    if os.getenv("SUPPLYGUARD_BRIDGE", "real").strip().lower() == "fake":
        return FakeBridge()
    from app.graph.bridge import WorkflowBridge

    try:
        return WorkflowBridge.real()
    except Exception as exc:
        raise WorkflowUnavailable(
            "The workflow is not available. Check the .env keys (Azure OpenAI) and that "
            "PostgreSQL is running."
        ) from exc
