"""The one workflow bridge the chat talks to. Owner: Interface.

The real bridge (app/graph/bridge.py) is the default. SUPPLYGUARD_BRIDGE=fake runs the chat on
FakeBridge instead (no model, no database for the workflow), for a quick look at the screens.
"""

from __future__ import annotations

import os
from functools import cache

from app.contracts import WorkflowBridgeProtocol
from app.fakes import FakeBridge


@cache
def get_bridge() -> WorkflowBridgeProtocol:
    if os.getenv("SUPPLYGUARD_BRIDGE", "real").strip().lower() == "fake":
        return FakeBridge()
    from app.graph.bridge import WorkflowBridge

    return WorkflowBridge.real()
