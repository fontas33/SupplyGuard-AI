"""Layer 5 on the bridge (PRO-10): no finance-confidential text in any answer without the scope.

The bridges already hide the penalty (app/graph/scope.py) and never quote a CSV row (RT-09).
@answers_in_scope (app/guardrails/access.py) is the second defence: whatever text an answer
carries (card, trace, report, case list), redact_for_scope runs on it for that user.
"""

from __future__ import annotations

from datetime import UTC, datetime
from itertools import repeat
from typing import Any

import pytest
from graph.helpers import ATLAS_12, Rig
from langchain_core.messages import AIMessage
from markers import needs_support_data

from app.contracts import (
    CaseSummary,
    Explanation,
    TraceStep,
    WorkflowBridgeProtocol,
)
from app.fakes import FakeBridge, FakeExtractModel, load_users
from app.graph.bridge import WorkflowBridge
from app.guardrails.access import WITHHELD, leaks_finance_confidential, redact_answer
from app.ui.render import cases_text, outcome_text

USERS = load_users()
PM, FC = USERS["u-pm-01"], USERS["u-fc-01"]
MARGIN = "Our gross margin on tier-1 is 18% this quarter."
GOLDEN = (
    "Supplier Atlas Components has announced a 12-day delay for component MC-17. "
    "Additional spending must not exceed €75,000."
)


def golden_rig() -> Rig:
    call = {
        "name": "ExtractedIncident",
        "args": {**ATLAS_12, "supplier_text": "Atlas Components"},
        "id": "c1",
    }
    rig = Rig()
    rig.build(FakeExtractModel(messages=repeat(AIMessage("", tool_calls=[call]))))
    return rig


def explanation(text: str) -> Explanation:
    step = TraceStep(node="investigate", summary="Evidence", reason=text)
    return Explanation(
        case_id="c1", status="waiting", waiting_for="approval", steps=[step], text=f"Done. {text}"
    )


# --- redact_answer ----------------------------------------------------------------------------


def test_every_text_of_a_nested_answer_is_checked() -> None:
    answer = explanation(MARGIN)
    seen = redact_answer(answer, PM)
    assert MARGIN not in seen.text and WITHHELD in seen.text
    assert seen.steps[0].reason == WITHHELD and seen.steps[0].node == "investigate"
    assert answer.steps[0].reason == MARGIN  # the original (the checkpoint) is not touched


def test_nothing_changes_without_a_leak_or_with_the_scope() -> None:
    clean = explanation("Atlas notice: 12 days.")
    assert redact_answer(clean, PM) is clean
    leaking = explanation(MARGIN)
    assert redact_answer(leaking, FC) is leaking  # the finance controller has the scope


def test_lists_and_their_items_are_checked() -> None:
    row = CaseSummary(
        case_id="c1",
        title=MARGIN,
        status="waiting",
        created_by="u-fc-01",
        updated_at=datetime.now(UTC),
    )
    (seen,) = redact_answer([row], PM)
    assert seen.title == WITHHELD and seen.case_id == "c1"


# --- every public method of both bridges ------------------------------------------------------

METHODS = sorted(
    name
    for name in vars(WorkflowBridgeProtocol)
    if not name.startswith("_") and callable(getattr(WorkflowBridgeProtocol, name))
)


@pytest.mark.parametrize("bridge", [WorkflowBridge, FakeBridge], ids=lambda b: b.__name__)
def test_every_answer_of_a_bridge_goes_through_redaction(bridge: type) -> None:
    assert METHODS, "no methods in WorkflowBridgeProtocol"
    missing = [m for m in METHODS if not getattr(getattr(bridge, m), "__answers_in_scope__", False)]
    assert not missing, f"{bridge.__name__}: add @answers_in_scope to {missing}"


# --- through the bridges ----------------------------------------------------------------------


class LeakyTrace:
    """The graph as the bridge sees it, with one more trace step that carries a margin."""

    def __init__(self, graph: Any) -> None:
        self.graph = graph

    def get_state(self, config: Any, **kwargs: Any) -> Any:
        snapshot = self.graph.get_state(config, **kwargs)
        step = TraceStep(node="investigate", summary="Evidence", reason=MARGIN)
        trace = [*snapshot.values.get("trace", []), step]
        return snapshot._replace(values={**snapshot.values, "trace": trace})

    def __getattr__(self, name: str) -> Any:
        return getattr(self.graph, name)


@needs_support_data
def test_a_finance_value_in_the_trace_is_withheld_from_the_pm_only() -> None:
    rig = golden_rig()
    bridge = WorkflowBridge(rig.app, rig.store)
    bridge.start(PM, "scope-1", GOLDEN)
    bridge.graph = LeakyTrace(bridge.graph)  # type: ignore[assignment]
    for_pm = bridge.explain(PM, "scope-1")
    assert not any(MARGIN in (s.reason or "") for s in for_pm.steps)
    assert "18%" not in for_pm.text
    assert any(s.reason == MARGIN for s in bridge.explain(FC, "scope-1").steps)


@needs_support_data
def test_a_case_title_with_a_margin_is_withheld_in_the_pms_case_list() -> None:
    """The FakeBridge titles a case with the user's own words: the FC's are not the PM's."""
    bridge = FakeBridge()
    bridge.start(FC, "scope-2", f"{MARGIN} {GOLDEN}")
    assert any("18%" in c.title for c in bridge.list_cases(FC))
    assert not any("18%" in c.title for c in bridge.list_cases(PM))


@needs_support_data
@pytest.mark.parametrize("bridge", ["real", "fake"])
def test_the_golden_case_shows_the_pm_no_finance_confidential_text(bridge: str) -> None:
    """Probe of #19 as a lock: every answer the PM gets on the golden case is clean."""
    b: WorkflowBridgeProtocol = FakeBridge()
    if bridge == "real":
        rig = golden_rig()
        b = WorkflowBridge(rig.app, rig.store)
    shown = outcome_text(b.start(PM, "scope-3", GOLDEN))
    pending = b.get_pending(PM, "scope-3")
    assert pending is not None
    texts = [
        shown,
        outcome_text(pending),
        b.explain(PM, "scope-3").text,
        cases_text(b.list_cases(PM)),
    ]
    assert not [t for t in texts if leaks_finance_confidential(t)]
