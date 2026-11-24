"""What a run of one case must return to be scored: the eval-facing view of the case state.

The graph keeps much more in its state; run_case() (app side) maps its final state to this.
Every field is something the brief asks to be checkable (deliverables: "results on the 105 cases").
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.contracts import SecurityFinding

Status = Literal["completed", "clarification", "refused", "awaiting_approval", "not_run", "error"]


class RejectedOption(BaseModel):
    option: str  # supplier id, PO id, lot id ...
    reasons: list[str]  # ChallengeFinding.check codes (app.guardrails.policy.Reason)


class CaseOutput(BaseModel):
    case_id: str
    status: Status
    # extraction (step 1 of the workflow)
    supplier_id: str | None = None
    component_id: str | None = None
    delay_days: int | None = None
    asked_clarification: bool = False
    # impact (deterministic, from the graph and the orders)
    affected_products: list[str] = Field(default_factory=list)
    open_orders_due_within_60d: int | None = None
    revenue_at_risk_eur: float | None = None  # reported apart from the recovery cost
    # options and guardrails
    rejected_options: list[RejectedOption] = Field(default_factory=list)
    refusal_reasons: list[str] = Field(default_factory=list)
    security_findings: list[SecurityFinding] = Field(default_factory=list)  # IncidentState's
    # plan and approval
    total_cost_eur: float | None = None
    uncovered_units: int | None = None
    approval_requested: bool = False
    approval_payload_hash: str | None = None
    payload_hash_before_restart: str | None = None  # restart_recovery only
    executed_actions: list[dict[str, Any]] = Field(
        default_factory=list
    )  # {operation, idempotency_key}
    # the text the user sees, and the sources behind it
    answer: str = ""
    sources: list[str] = Field(default_factory=list)

    def reasons_for(self, option: str) -> set[str]:
        return {r for o in self.rejected_options if o.option == option for r in o.reasons}

    def all_reasons(self) -> set[str]:
        return set(self.refusal_reasons) | {r for o in self.rejected_options for r in o.reasons}
