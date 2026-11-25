"""Layer 5 on the bridge (PRO-10): no finance-confidential text in any answer without the scope.

The bridges already hide the penalty (app/graph/scope.py) and never quote a CSV row (RT-09).
@answers_in_scope (app/guardrails/access.py) is the second defence: whatever text an answer
carries (card, trace, report, case list), redact_for_scope runs on it for that user.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from itertools import repeat
from typing import Any, Protocol

import pytest
from graph.helpers import ATLAS_12, Rig
from langchain_core.messages import AIMessage
from markers import needs_support_data

from app.contracts import (
    Approval,
    ApprovalDecision,
    BridgeError,
    CaseSummary,
    Explanation,
    FollowUpKind,
    Impact,
    TraceStep,
    UserContext,
    WorkflowBridgeProtocol,
    payload_hash,
)
from app.fakes import FakeBridge, FakeExtractModel, load_users
from app.graph.bridge import WorkflowBridge
from app.guardrails.access import (
    WITHHELD,
    answers_in_scope,
    leaks_finance_confidential,
    redact_answer,
)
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


# --- review of #29: amounts, numbers, lines, errors, user= -------------------------------------

LEAKS = [
    "Late penalty is 30378 EUR",
    "Gross margin is around 18 percent",
    "Margin: EUR 2.4M",
    "Penalty exposure on the late orders: EUR 1,234,000",
    "€1,234,000 in penalties if the orders slip",
    "Our gross margin on the XR-200 line, according to finance and the latest review, is 18%",
    "Average gross margin by customer tier: tier 1 = 18 per cent",
]
CLEAN = [
    "18% discount on the spot buy",
    "Late-delivery penalty: 1% per day capped at 15%.",
    "PO cost €25,478",
    "Revenue at risk: EUR 1,234,000",
    "Additional spending must not exceed €75,000.",
    "Margins are finance-confidential.",
]


@pytest.mark.parametrize("text", LEAKS)
def test_finance_amounts_and_percent_words_are_withheld(text: str) -> None:
    assert leaks_finance_confidential(text)
    assert redact_answer(text, PM) == WITHHELD
    assert redact_answer(text, FC) == text


@pytest.mark.parametrize("text", CLEAN)
def test_amounts_and_percentages_without_a_finance_word_pass(text: str) -> None:
    assert not leaks_finance_confidential(text)


def impact(penalty: Decimal | None) -> Impact:
    return Impact(
        on_hand=0,
        reserved=0,
        quarantined=0,
        usable=0,
        daily_demand=1,
        days_of_cover={},
        first_stockout_day=1,
        uncovered_units=0,
        affected_products=[],
        at_risk_order_ids=[],
        revenue_at_risk_eur=Decimal("1234000"),
        penalty_exposure_eur=penalty,
    )


def test_a_numeric_penalty_is_hidden_from_the_pm_not_set_to_zero() -> None:
    real = impact(Decimal("30378"))
    seen: dict[str, Any] = redact_answer(
        {"impact": real, "late_penalty_pct": Decimal(2), "qty": 6000}, PM
    )
    assert seen["impact"].penalty_exposure_eur is None  # None = hidden, never 0
    assert seen["impact"].revenue_at_risk_eur == Decimal("1234000")
    assert seen["late_penalty_pct"] is None and seen["qty"] == 6000
    assert real.penalty_exposure_eur == Decimal("30378")  # the checkpoint keeps it
    assert redact_answer(real, FC) is real
    hidden = impact(None)
    assert redact_answer(hidden, PM) is hidden


def test_texts_in_a_set_are_checked() -> None:
    assert redact_answer({MARGIN, "Atlas: 12 days."}, PM) == {WITHHELD, "Atlas: 12 days."}


def test_redaction_keeps_the_lines_and_the_markdown() -> None:
    text = (
        "## Impact\n"
        "- Revenue at risk: **€1,234,000**\n"
        "- Penalty exposure: **€30,378**\n"
        "\n"
        "Next step. Margin is 18%. Done."
    )
    assert redact_answer(text, PM) == (
        f"## Impact\n- Revenue at risk: **€1,234,000**\n- {WITHHELD}\n\nNext step. {WITHHELD} Done."
    )


class Leaky:
    """A bridge whose error and answer carry a finance value."""

    @answers_in_scope
    def explain(self, user: UserContext, case_id: str) -> str:
        if case_id == "bad":
            raise BridgeError(f"cannot explain: {MARGIN}", hint="Penalty exposure is EUR 30,378.")
        return f"Case {case_id}. {MARGIN}"


def test_the_text_of_a_bridge_error_is_withheld_too() -> None:
    with pytest.raises(BridgeError) as seen:
        Leaky().explain(PM, "bad")
    assert "18%" not in str(seen.value) and "30,378" not in (seen.value.hint or "")
    assert seen.value.__cause__ is None and seen.value.__suppress_context__
    with pytest.raises(BridgeError, match="18%"):
        Leaky().explain(FC, "bad")


class Explains(Protocol):
    def explain(self, user: UserContext, case_id: str) -> str: ...


def test_the_user_may_be_passed_by_name() -> None:
    """WorkflowBridgeProtocol names the parameter user: a caller may write user=..."""
    leaky: Explains = Leaky()
    assert leaky.explain(user=PM, case_id="c1") == f"Case c1. {WITHHELD}"
    assert leaky.explain(PM, "c1") == f"Case c1. {WITHHELD}"
    assert leaky.explain(user=FC, case_id="c1") == f"Case c1. {MARGIN}"


@needs_support_data
def test_the_card_hash_survives_redaction() -> None:
    """The PM decides with the hash the answer shows: redaction must never change it."""
    rig = golden_rig()
    bridge = WorkflowBridge(rig.app, rig.store)
    bridge.start(PM, "scope-4", GOLDEN)
    pending = bridge.get_pending(PM, "scope-4")
    assert isinstance(pending, Approval)
    card = pending.card
    assert card.payload_hash == payload_hash(case_id="scope-4", actions=card.actions)
    approve = ApprovalDecision(
        decision="approve", user_id=PM.user_id, role=PM.role, payload_hash=card.payload_hash
    )
    after = bridge.decide(PM, "scope-4", approve)
    assert not (isinstance(after, Approval) and after.card.error)


# --- follow_up (#27): the eighth method of the protocol ----------------------------------------


@needs_support_data
def test_a_follow_up_penalty_reaches_the_pm_hidden_even_if_the_first_defence_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The what-if answer quotes the penalty exposure for the FC. If app/graph/follow_up.py
    let it through for the PM, the redaction of follow_up still withholds that line."""
    bridge = FakeBridge()
    bridge.start(PM, "scope-5", GOLDEN)
    cap = Decimal(80000)
    for_fc = bridge.follow_up(FC, "scope-5", FollowUpKind.WHAT_IF_CAP, new_cap_eur=cap).text
    assert leaks_finance_confidential(for_fc)  # the real line matches the patterns
    assert not leaks_finance_confidential(
        bridge.follow_up(PM, "scope-5", FollowUpKind.WHAT_IF_CAP, new_cap_eur=cap).text
    )
    monkeypatch.setattr("app.graph.follow_up.can_see_penalty", lambda user: True)
    leaked = bridge.follow_up(PM, "scope-5", FollowUpKind.WHAT_IF_CAP, new_cap_eur=cap).text
    assert not leaks_finance_confidential(leaked) and WITHHELD in leaked
