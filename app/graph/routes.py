"""Routers: pure functions of the state, Literal return types (mypy catches a wrong node name).

Owner: Workflow. The rules that must hold (ask before acting, only an approved plan runs) are
here in code, not in a prompt. Allowlist: only an explicit, complete approval reaches execute.
"""

from __future__ import annotations

from typing import Literal

from app.graph.state import WorkflowState


def route_after_intake(state: WorkflowState) -> Literal["clarify", "refuse"]:
    """Only a new supplier incident goes on; out of scope and follow-ups are refused here
    (follow-ups about a case go through the bridge's read-only explain, never start())."""
    extracted = state.get("extracted")
    if extracted is not None and extracted.kind == "new_incident":
        return "clarify"
    return "refuse"


def route_after_clarify(state: WorkflowState) -> Literal["investigate", "refuse"]:
    """A resolved case goes on; 'don't know' twice (no case) is refused."""
    return "investigate" if state.get("case") is not None else "refuse"


def route_after_investigate(state: WorkflowState) -> Literal["investigate_evidence", "report"]:
    """No impact (the data does not fit the case) = nothing to plan: the report says why.
    Otherwise the evidence agent reads more sources first (S4), then options."""
    return "investigate_evidence" if state.get("impact") is not None else "report"


def route_after_options(state: WorkflowState) -> Literal["challenge", "report"]:
    """No feasible option = no plan: the report says why."""
    return "challenge" if state.get("plan") else "report"


def route_after_challenge(state: WorkflowState) -> Literal["approve", "report"]:
    """A card exists only if the plan passed the challenge; else the report says why."""
    return "approve" if state.get("approval") is not None else "report"


def approval_complete(state: WorkflowState) -> bool:
    """Every required role approved THIS card (same hash), in order.

    A card with NO required_roles is never complete: 0 approvals == 0 roles would send an
    unapprovable card (above every tier) to execute. Second line of defence after
    check_answer, which already refuses approve on such a card.
    """
    card = state.get("approval")
    if card is None or state.get("last_decision") != "approve":
        return False
    return (
        bool(card.required_roles)
        and state.get("approved_hash") == card.payload_hash
        and len(card.approvals_so_far) == len(card.required_roles)
        and state.get("approvers", []) == card.approvals_so_far
    )


def route_after_approve(
    state: WorkflowState,
) -> Literal["execute", "approve", "challenge", "report"]:
    """approve + all roles -> execute; approve + roles missing -> approve again (next role,
    same hash); change -> challenge (revalidate, new hash); anything else -> report."""
    decision = state.get("last_decision")
    if decision == "approve":
        return "execute" if approval_complete(state) else "approve"
    if decision == "change":
        return "challenge"
    return "report"  # reject, or no decision at all: nothing runs (allowlist)


def route_after_execute(state: WorkflowState) -> Literal["wait_retry", "report"]:
    """A tool error leaves the approval in place and waits for the Retry button."""
    return "wait_retry" if state.get("execution_error") else "report"
