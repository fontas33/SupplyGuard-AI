"""The routers: pure functions, so every branch is tested without running the graph."""

from __future__ import annotations

from decimal import Decimal

import pytest

from app.contracts import ApprovalRequest, ExtractedIncident, Role, StockTransfer
from app.fakes import mc17_case
from app.graph.routes import (
    approval_complete,
    route_after_approve,
    route_after_challenge,
    route_after_clarify,
    route_after_execute,
    route_after_intake,
)
from app.graph.state import WorkflowState

HASH = "a" * 64


def card(approvals: list[str], roles: list[Role] | None = None) -> ApprovalRequest:
    return ApprovalRequest(
        case_id="C1",
        option_id="plan_1",
        actions=[
            StockTransfer(component_id="MC-17", from_location="W-HUB", to_location="W-KAT", qty=1)
        ],
        total_cost_eur=Decimal("30378"),
        spending_cap_eur=Decimal("75000"),
        required_roles=[Role.PROCUREMENT_MANAGER, Role.FINANCE_CONTROLLER]
        if roles is None
        else roles,
        approvals_so_far=approvals,
        payload_hash=HASH,
        preview="",
    )


@pytest.mark.parametrize(
    ("kind", "expected"),
    [("new_incident", "clarify"), ("follow_up", "refuse"), ("out_of_scope", "refuse")],
)
def test_route_after_intake(kind: str, expected: str) -> None:
    state: WorkflowState = {"extracted": ExtractedIncident.model_validate({"kind": kind})}
    assert route_after_intake(state) == expected
    assert route_after_intake({}) == "refuse"  # nothing extracted: never goes on


def test_route_after_clarify() -> None:
    assert route_after_clarify({"case": mc17_case("C1", "u-pm-01")}) == "investigate"
    assert route_after_clarify({}) == "refuse"


def test_route_after_challenge() -> None:
    assert route_after_challenge({"approval": card([])}) == "approve"
    assert route_after_challenge({"approval": None}) == "report"


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        # both roles approved the SAME hash -> execute
        (
            {
                "approval": card(["u-pm-01", "u-fc-01"]),
                "last_decision": "approve",
                "approved_hash": HASH,
                "approvers": ["u-pm-01", "u-fc-01"],
            },
            "execute",
        ),
        # one of two roles -> the card again, for the next role
        (
            {
                "approval": card(["u-pm-01"]),
                "last_decision": "approve",
                "approved_hash": HASH,
                "approvers": ["u-pm-01"],
            },
            "approve",
        ),
        # all roles, but approved_hash is another plan's -> never execute
        (
            {
                "approval": card(["u-pm-01", "u-fc-01"]),
                "last_decision": "approve",
                "approved_hash": "b" * 64,
                "approvers": ["u-pm-01", "u-fc-01"],
            },
            "approve",
        ),
        ({"approval": card([]), "last_decision": "change"}, "challenge"),
        ({"approval": card(["u-pm-01"]), "last_decision": "reject"}, "report"),
        ({"approval": card([])}, "report"),  # no decision: nothing runs (allowlist)
    ],
)
def test_route_after_approve(state: WorkflowState, expected: str) -> None:
    assert route_after_approve(state) == expected


def test_route_after_execute() -> None:
    assert route_after_execute({"execution_error": "step 2: ConnectionError"}) == "wait_retry"
    assert route_after_execute({"execution_error": None}) == "report"
    assert route_after_execute({}) == "report"


def test_route_after_investigate_and_options() -> None:
    from app.graph.routes import route_after_investigate, route_after_options

    assert route_after_investigate({}) == "report"  # the data did not fit the case
    impact = object()  # any impact: the evidence agent reads more sources first (S4)
    assert route_after_investigate({"impact": impact}) == "investigate_evidence"  # type: ignore[typeddict-item]
    assert route_after_options({"plan": []}) == "report"  # no feasible option
    assert route_after_options({}) == "report"


def test_a_card_without_roles_is_never_complete() -> None:
    # 0 approvals == 0 roles must NOT mean "every role approved" (second gate after check_answer)
    state: WorkflowState = {
        "approval": card([], roles=[]),
        "last_decision": "approve",
        "approved_hash": HASH,
        "approvers": [],
    }
    assert approval_complete(state) is False
    assert route_after_approve(state) != "execute"
