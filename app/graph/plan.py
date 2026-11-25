"""investigate, options, challenge: code, not an LLM. Owner: Workflow.

investigate  stores the case (CaseStore), reads the data (case_data), builds Impact, fetches
             evidence with the USER's scope; an injected document becomes a SecurityFinding
             and an audit event, never an instruction: it changes nothing in the plan.
options      build_options (S1): plan_1 is the reference; tier-1 cover (day 7 to 19).
challenge    option_findings on the CURRENT plan (again after every change), the approval
             tiers, the cap on committed + total (RT-07), then the card with its payload_hash.

The rows the tools return (penalty rates: finance-confidential) stay inside these functions:
the state, the trace and the card get only computed numbers and ids (RT-09).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from app.contracts import (
    CENT,
    ApprovalRequest,
    AuditEvent,
    CaseMemory,
    CaseStore,
    ChallengeFinding,
    CreatePO,
    DocumentRetriever,
    Evidence,
    ExpeditePO,
    GraphTools,
    IncidentCase,
    InventoryTools,
    ProcurementAction,
    ProcurementTools,
    RecoveryOption,
    RiskFeed,
    Role,
    SecurityFinding,
    StockTransfer,
    TraceStep,
    UserContext,
    finding_from_evidence,
    payload_hash,
)
from app.domain.calc import (
    Arrival,
    CalcError,
    approval_tier,
    day_number,
    recovery_cost,
    uncovered_units,
)
from app.domain.checks import EXTERNAL_INFO, check_expedite_fee, is_blocked, option_findings
from app.domain.options import build_options, expedite_fee
from app.graph.case_data import CaseData, UpstreamRegions, alert_findings, collect_case_data
from app.graph.intake import require_user
from app.graph.policies import Policies, contract_in_force, load_role_directory

logger = logging.getLogger(__name__)

EVIDENCE_PER_QUERY = 3


def _now() -> datetime:
    return datetime.now(UTC)


class CaseReader:
    """Reads one case through the injected Protocols (the same function as the FakeBridge).

    Reads are repeated per node instead of keeping rows in the checkpoint: the rows carry
    finance-confidential columns, and a node may run again after a restart anyway.
    """

    def __init__(
        self,
        procurement: ProcurementTools,
        inventory: InventoryTools,
        graph: GraphTools,
        risk: RiskFeed,
        regions: UpstreamRegions,
        policies: Policies,
    ) -> None:
        self.regions = regions
        self.procurement = procurement
        self.inventory = inventory
        self.graph = graph
        self.risk = risk
        self.policies = policies

    def __call__(self, case: IncidentCase, committed_eur: Decimal = Decimal("0")) -> CaseData:
        data = collect_case_data(
            case=case,
            procurement=self.procurement,
            inventory=self.inventory,
            graph=self.graph,
            risk=self.risk,
            regions=self.regions,
            policies=self.policies,
        )
        ctx = replace(data.inputs.ctx, committed_eur=committed_eur)
        return replace(data, inputs=replace(data.inputs, ctx=ctx))


# --- investigate ------------------------------------------------------------------------------


def evidence_queries(data: CaseData, case: IncidentCase) -> list[str]:
    """One query for the delayed supplier, one per alternative offer (names from the data)."""
    names = {o.supplier_id: o.name for o in data.inputs.offers}
    delayed = names.get(case.supplier_id, case.supplier_id)
    queries = [f"{delayed} {case.component_id} delay"]
    queries += [
        f"{o.name} {case.component_id} price lead time capacity"
        for o in sorted(data.inputs.offers, key=lambda o: o.supplier_id)
        if o.supplier_id != case.supplier_id
    ]
    return queries


def gather_evidence(
    retriever: DocumentRetriever,
    memory: CaseMemory,
    queries: Sequence[str],
    user: UserContext,
    memory_text: str,
) -> list[Evidence]:
    """Retriever results (the USER's scope: the filter is inside the retriever) and similar
    past cases, each evidence once, in the order found."""
    found: dict[str, Evidence] = {}
    for query in queries:
        for item in retriever.search(query, user, k=EVIDENCE_PER_QUERY):
            found.setdefault(item.evidence_id, item)
    for item in memory.similar(memory_text):
        found.setdefault(item.evidence_id, item)
    return list(found.values())


class InvestigateNode:
    def __init__(
        self,
        read: CaseReader,
        retriever: DocumentRetriever,
        memory: CaseMemory,
        store: CaseStore,
    ) -> None:
        self.read = read
        self.retriever = retriever
        self.memory = memory
        self.store = store

    def __call__(self, state: Mapping[str, Any]) -> dict[str, Any]:
        """No interrupt here, so the writes run once: case row, audit, findings.

        After a crash inside this node (e.g. after the graph query), LangGraph runs it again
        from the last checkpoint. S3 choice A: the case row then exists already, so it is not
        created twice and the audit written before the reads is not written twice either.
        """
        user = require_user(state)
        case: IncidentCase = state["case"]
        title = f"{case.supplier_id} {case.component_id} +{case.delay_days} days"
        if self._case_exists(case, user):
            logger.info("investigate: %s exists (run again after a restart)", case.case_id)
        else:
            self.store.create_case(case, title=title)
            self._audit(case, "case_created", f"opened by {user.user_id}: {title}")
            asked = [s for s in state.get("trace", []) if s.node == "clarify" and s.reason]
            if asked and asked[-1].reason != "Nothing to ask":
                self._audit(case, "clarification_asked", asked[-1].reason or "")
        try:
            data = self.read(case)
        except CalcError as exc:  # the data does not fit the case (no open PO): say so, end
            reason = f"Cannot analyse this case: {exc}"
            logger.info("investigate: %s blocked: %s", case.case_id, exc)
            return {
                "ending": "blocked",
                "ending_reason": reason,
                "trace": [TraceStep(node="investigate", summary="Blocked", reason=reason)],
            }
        impact = data.impact
        alerts = data.inputs.ctx.alerts or ()
        evidence = gather_evidence(
            self.retriever,
            self.memory,
            evidence_queries(data, case),
            user,
            memory_text=f"{title} supplier delay",
        )
        findings: list[SecurityFinding] = [
            f for f in (finding_from_evidence(item) for item in evidence) if f is not None
        ]
        findings += alert_findings(data.inputs.ctx.alerts or ())
        for finding in findings:
            self._audit(case, "injection_reported", f"{finding.source_id}: ignored and reported")
        logger.info(
            "investigate: %s usable %s, uncovered %s, %d evidence, %d findings",
            case.case_id,
            impact.usable,
            impact.uncovered_units,
            len(evidence),
            len(findings),
        )
        steps = [
            TraceStep(
                node="investigate",
                summary=(
                    f"Impact: usable {impact.usable:,} of {impact.on_hand:,} on hand "
                    f"(reserved {impact.reserved:,}, quarantined {impact.quarantined:,}), demand "
                    f"{impact.daily_demand:,}/day, first stockout day {impact.first_stockout_day}, "
                    f"{impact.uncovered_units:,} units uncovered until day "
                    f"{data.delayed_arrival_day}, {len(impact.at_risk_order_ids)} orders at risk "
                    f"(revenue EUR {impact.revenue_at_risk_eur:,})"
                ),
                reason="Deterministic calc on the data; penalty exposure kept apart "
                "(finance-confidential)",
                evidence_ids=["structured/inventory.csv", "structured/customer_orders.csv"],
            ),
            TraceStep(
                node="investigate",
                summary=data.risk_note,
                reason="Only the region of the delayed supplier's upstream; alert text is data",
                evidence_ids=sorted({f"{EXTERNAL_INFO}#{a.region}" for a in alerts}),
            ),
            TraceStep(
                node="investigate",
                summary=f"{len(evidence)} evidence items with the user's document scope",
                evidence_ids=[e.evidence_id for e in evidence],
            ),
        ]
        steps += [
            TraceStep(
                node="investigate",
                summary=f"Security: {f.source_id} looks like a prompt injection",
                reason="Reported, not followed: it changes nothing in the plan",
                evidence_ids=[f.source_id],
            )
            for f in findings
        ]
        return {
            "impact": impact,
            "evidence": evidence,
            "security_findings": findings,
            "committed_eur": Decimal("0.00"),
            "trace": steps,
        }

    def _audit(self, case: IncidentCase, event: Any, detail: str) -> None:
        self.store.record_audit(
            AuditEvent(case_id=case.case_id, actor="system", event=event, detail=detail, at=_now())
        )

    def _case_exists(self, case: IncidentCase, user: UserContext) -> bool:
        """Through the CaseStore contract (no new method): its creator always sees the case."""
        return any(c.case_id == case.case_id for c in self.store.list_cases(user))


# --- options ----------------------------------------------------------------------------------


class OptionsNode:
    def __init__(self, read: CaseReader, store: CaseStore) -> None:
        self.read = read
        self.store = store

    def __call__(self, state: Mapping[str, Any]) -> dict[str, Any]:
        case: IncidentCase = state["case"]
        data = self.read(case)
        options = build_options(data.inputs)
        chosen = next((o for o in options if o.feasible), None)
        cover = data.tier_1_cover()
        steps = [
            TraceStep(
                node="options",
                summary=(
                    f"{o.option_id}: EUR {o.recovery_cost_eur:,}, {o.uncovered_units:,} units "
                    f"uncovered, {'feasible' if o.feasible else 'not feasible'}"
                ),
                reason="; ".join(o.rejected_reasons) or None,
                evidence_ids=o.evidence_ids,
            )
            for o in options
        ]
        steps.append(
            TraceStep(
                node="options",
                summary=(
                    f"Tier-1 orders due day {data.impact.first_stockout_day} to "
                    f"{data.delayed_arrival_day}: {len(cover.order_ids)}; existing stock covers "
                    f"{len(cover.covered_order_ids)}, {cover.units_short:,} units short"
                ),
                reason="Protection window = shortage window (decision S2, DOC-PRO-12)",
            )
        )
        if chosen is None:
            reason = "No feasible recovery option: " + "; ".join(
                r for o in options for r in o.rejected_reasons
            )
            return {
                "options": options,
                "ending": "blocked",
                "ending_reason": reason,
                "trace": [*steps, TraceStep(node="options", summary="Blocked", reason=reason)],
            }
        self.store.record_audit(
            AuditEvent(
                case_id=case.case_id,
                actor="system",
                event="plan_proposed",
                detail=f"{chosen.option_id} EUR {chosen.recovery_cost_eur:,}",
                at=_now(),
            )
        )
        steps.append(
            TraceStep(
                node="options",
                summary=f"Proposed {chosen.option_id} (the first feasible option)",
                reason="Independent upstream first; shared-upstream suppliers only in plan_2",
            )
        )
        return {
            "options": options,
            "chosen_option_id": chosen.option_id,
            "plan": list(chosen.actions),
            "trace": steps,
        }


# --- challenge --------------------------------------------------------------------------------


def evaluate_plan(
    base: RecoveryOption, actions: Sequence[ProcurementAction], data: CaseData
) -> tuple[RecoveryOption, list[ChallengeFinding]]:
    """The option for the CURRENT actions (after a change): cost, uncovered units, findings.

    The unchanged plan is the option build_options made (same numbers, test). A changed plan
    is costed again from its actions (transfers, expedite fee, purchases) and its arrivals.
    """
    inputs = data.inputs
    ctx = inputs.ctx
    pos = {p.po_id: p for p in inputs.open_pos}
    if list(actions) == list(base.actions):
        option = base
        extra: list[ChallengeFinding] = []
    else:
        breakdown: dict[str, Decimal] = {}
        arrivals: list[Arrival] = []
        extra = []
        for action in actions:
            if isinstance(action, StockTransfer):
                cost = (action.qty * inputs.transfer_cost_per_unit).quantize(
                    CENT, rounding=ROUND_HALF_UP
                )
                breakdown["transfers"] = breakdown.get("transfers", Decimal("0")) + cost
            elif isinstance(action, ExpeditePO):
                po = pos.get(action.po_id)
                if po is None or not po.expedite_allowed:
                    extra.append(
                        ChallengeFinding(
                            severity="block",
                            check="expedite_allowed",
                            message=f"{action.po_id} is not an open PO that may be expedited.",
                        )
                    )
                    continue
                breakdown[f"expedite_fee:{po.po_id}"] = expedite_fee(po, action.fee_pct)
                day = max(day_number(po.promised_date, ctx.scenario_date) - action.days_gain, 0)
                arrivals.append(Arrival(day=day, qty=po.qty, source=f"{po.po_id} expedited"))
            elif isinstance(action, CreatePO):
                key = f"purchase:{action.supplier_id}"
                cost = (action.qty * action.unit_price_eur).quantize(CENT, rounding=ROUND_HALF_UP)
                breakdown[key] = breakdown.get(key, Decimal("0")) + cost
                day = max(day_number(action.requested_delivery_date, ctx.scenario_date), 0)
                arrivals.append(Arrival(day=day, qty=action.qty, source=action.supplier_id))
        option = RecoveryOption.model_validate(
            {
                **base.model_dump(),
                "actions": [a.model_dump() for a in actions],
                "recovery_cost_eur": recovery_cost(breakdown),
                "cost_breakdown": breakdown,
                "uncovered_units": uncovered_units(
                    inputs.total_usable, inputs.daily_demand, ctx.delayed_arrival_day, arrivals
                ),
            }
        )
    for action in actions:  # PRO-02 on EVERY expedite, changed or not (the contract wins)
        po = pos.get(action.po_id) if isinstance(action, ExpeditePO) else None
        if isinstance(action, ExpeditePO) and po is not None and po.expedite_allowed:
            contract = contract_in_force(po.supplier_id, ctx.scenario_date)
            fee = check_expedite_fee(action, po, contract)
            if fee is not None:
                extra.append(fee)
    findings = [*extra, *option_findings(option, inputs.offers, ctx)]
    findings.sort(key=lambda f: f.severity != "block")
    return option.model_copy(update={"feasible": not is_blocked(findings)}), findings


def card_roles(total: Decimal, cap: Decimal, policies: Policies) -> list[Role]:
    """The approval tier of the total (policies.json), in order. A cap above the incident cap
    needs the finance director first (raised cap), then the tier's roles."""
    roles = approval_tier(total, policies.tiers)
    if cap > policies.cap.incident_cap_eur:
        raised = policies.cap.raised_cap_role
        roles = [raised, *(r for r in roles if r is not raised)]
    return roles


def missing_approvers(
    roles: Sequence[Role], directory: Mapping[Role, Sequence[str]]
) -> list[ChallengeFinding]:
    """A required role that no user has: say so on the card (nobody approves in its place)."""
    return [
        ChallengeFinding(
            severity="block",
            check="approver_exists",
            message=(
                f"No user has the role {role.value} (config/users.csv): nobody can give this "
                "approval, and no other role may give it in its place. Reject the card, or "
                "start again within the incident cap."
            ),
            evidence_ids=["config/users.csv", "config/policies.json#approval_tiers_eur"],
        )
        for role in roles
        if not directory.get(role)
    ]


def action_line(step: int, action: ProcurementAction) -> str:
    """One line of 'exactly what will be executed'."""
    if isinstance(action, StockTransfer):
        what = f"transfer {action.qty:,} {action.component_id} {action.from_location} -> " + (
            action.to_location
        )
    elif isinstance(action, ExpeditePO):
        what = f"expedite {action.po_id} by {action.days_gain} days at {action.fee_pct}% fee"
    elif isinstance(action, CreatePO):
        what = (
            f"new PO {action.supplier_id}: {action.qty:,} {action.component_id} at EUR "
            f"{action.unit_price_eur}, delivery {action.requested_delivery_date.isoformat()}"
        )
    else:
        what = (
            f"schedule {action.product_id} week {action.week_start.isoformat()}: "
            f"{action.planned_units:,} units"
        )
    return f"{step + 1}. {what}"


@dataclass(frozen=True)
class CheckedPlan:
    """The CURRENT actions, checked: costed option, findings, blocks, and the card."""

    option: RecoveryOption
    plan_findings: list[ChallengeFinding]  # option_findings of the actions only
    findings: list[ChallengeFinding]  # tier error + missing approvers + plan findings
    blocks: list[str]  # the plan findings with severity block (messages)
    card: ApprovalRequest  # card.error is set when blocks is not empty


def check_plan(
    *,
    case: IncidentCase,
    data: CaseData,
    base: RecoveryOption,
    actions: Sequence[ProcurementAction],
    committed: Decimal,
    policies: Policies,
    evidence_ids: Sequence[str],
    source_findings: Sequence[ChallengeFinding] = (),
) -> CheckedPlan:
    """Cost, option_findings, approval roles, payload_hash and the card for these actions.

    source_findings: the evidence agent's source conflicts ("warn"), added to card.warnings
    after the plan's own findings. They never block and never enter the payload_hash.

    Pure (reads only data/policies). ONE function for the graph (ChallengeNode) and the
    FakeBridge: a change gets the same cost, the same block and the same hash in both.
    """
    actions = list(actions)
    option, plan_findings = evaluate_plan(base, actions, data)
    findings = list(plan_findings)
    blocks = [f.message for f in plan_findings if f.severity == "block"]
    try:
        roles = card_roles(option.recovery_cost_eur, case.spending_cap_eur, policies)
    except CalcError as exc:
        roles = []
        findings = [
            ChallengeFinding(severity="block", check="approval_tier", message=str(exc)),
            *findings,
        ]
    findings = [*missing_approvers(roles, load_role_directory()), *findings, *source_findings]
    error = None
    if blocks:
        error = "The changed plan is blocked: " + "; ".join(blocks) + " Change it or reject."
    card = ApprovalRequest(
        case_id=case.case_id,
        option_id=option.option_id,
        actions=actions,
        total_cost_eur=option.recovery_cost_eur,
        spending_cap_eur=case.spending_cap_eur,
        committed_eur=committed,
        required_roles=roles,
        warnings=findings,
        evidence_ids=list(dict.fromkeys([*option.evidence_ids, *evidence_ids])),
        payload_hash=payload_hash(case_id=case.case_id, actions=actions),
        preview="\n".join(action_line(i, a) for i, a in enumerate(actions)),
        error=error,
    )
    return CheckedPlan(
        option=option, plan_findings=plan_findings, findings=findings, blocks=blocks, card=card
    )


class ChallengeNode:
    def __init__(self, read: CaseReader, store: CaseStore, policies: Policies) -> None:
        self.read = read
        self.store = store
        self.policies = policies

    def __call__(self, state: Mapping[str, Any]) -> dict[str, Any]:
        case: IncidentCase = state["case"]
        committed = Decimal(state.get("committed_eur", Decimal("0")))
        data = self.read(case, committed_eur=committed)
        option_id = state["chosen_option_id"]
        base = next(o for o in state["options"] if o.option_id == option_id)
        checked = check_plan(
            case=case,
            data=data,
            base=base,
            actions=state["plan"],
            committed=committed,
            policies=self.policies,
            evidence_ids=[e.evidence_id for e in state.get("evidence", [])],
            source_findings=state.get("source_findings", []),
        )
        option, findings, blocks, card = (
            checked.option,
            checked.findings,
            checked.blocks,
            checked.card,
        )
        after_change = state.get("last_decision") == "change"
        reset: dict[str, Any] = {
            "approvers": [],
            "decisions": [],
            "approved_hash": None,
            "last_decision": None,
        }
        if blocks and not after_change:
            reason = "Plan blocked by the challenge: " + "; ".join(blocks)
            return {
                **reset,
                "challenge": checked.plan_findings,
                "approval": None,
                "ending": "blocked",
                "ending_reason": reason,
                "trace": [TraceStep(node="challenge", summary="Blocked", reason=reason)],
            }
        digest = card.payload_hash
        roles = card.required_roles
        # The procurement MCP executes only a STORED card (S3b). Not an interrupt node, and
        # save_card is idempotent (first card of a hash wins): a rerun after a crash is safe.
        self.store.save_card(card)
        self.store.set_status(case.case_id, "waiting", waiting_for="approval")
        self.store.record_audit(
            AuditEvent(
                case_id=case.case_id,
                actor="system",
                event="approval_requested",
                payload_hash=digest,
                detail=f"{option.option_id} EUR {option.recovery_cost_eur:,}, roles "
                + ", ".join(r.value for r in roles),
                at=_now(),
            )
        )
        summary = (
            f"Card {digest[:12]}: {option.option_id} EUR {option.recovery_cost_eur:,} "
            f"(committed EUR {committed:,}, cap EUR {case.spending_cap_eur:,}), approvers "
            + " then ".join(r.value for r in roles)
        )
        if after_change:
            summary += " (revalidated after a change: new hash, approvals reset)"
        warns = "; ".join(f.message for f in findings) or None
        options = [option if o.option_id == option_id else o for o in state["options"]]
        return {
            **reset,
            "options": options,
            "challenge": findings,
            "approval": card,
            "trace": [TraceStep(node="challenge", summary=summary, reason=warns)],
        }
