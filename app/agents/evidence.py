"""The evidence Deep Agent: many sources, one validated brief. Owner: Workflow.

    result = investigate_evidence(model, user=user, case=case, retriever=..., memory=...,
                                  graph=..., procurement=...)
    # AgentEvidence(evidence=[...], conflicts=[...], findings=[...], summary="...") | None

Why a Deep Agent HERE only: the evidence is spread over notices, e-mails, contracts (several
versions), qualification records, past cases and the supply graph, and which source to read next
depends on what the last one said (planning, a contracts specialist as subagent). Everything
that decides (impact, options, cost, the checks, the approval tiers) stays deterministic code.

Guard rails, all in code:
- At most MAIN_TASK_CALLS subagent runs ("task") per run of the main agent.
- Read tools only (app/agents/tools.py), the user bound by closure; quality_middleware() on the
  main agent AND on every subagent. deepagents adds a default "general-purpose" subagent that
  does NOT inherit the caller's middleware, so we replace it with our own spec that carries it.
- Built-in filesystem: StateBackend (the agent's own state, never the disk); `execute` exists
  but the backend cannot run commands, so it only returns an error.
- The output (EvidenceBrief) is DATA: every evidence_id must be in the ledger of what the tools
  returned (unknown -> dropped, logged); a superseded contract version is dropped (PRO-02);
  conflicts are resolved by source_precedence in CODE (Quality's resolve_conflict), and their
  topic (model text) is cut to one short line or replaced when it gives orders; security
  findings come from the documents the agent READ (finding_from_evidence), not from the model.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

from deepagents import CompiledSubAgent, SubAgent, create_deep_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.language_models import BaseChatModel
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from app.agents.contracts import build_contracts_agent
from app.agents.tools import EvidenceLedger, contract_tools, read_tools
from app.contracts import (
    CaseMemory,
    ChallengeFinding,
    Conflict,
    DocumentRetriever,
    Evidence,
    GraphTools,
    IncidentCase,
    ProcurementTools,
    SecurityFinding,
    UserContext,
    finding_from_evidence,
    looks_like_injection,
    short_excerpt,
)
from app.graph.policies import contract_in_force, load_contracts
from app.guardrails.middleware import FindingCallback, quality_middleware
from app.guardrails.policy import SourceClaim, resolve_conflict
from app.guardrails.untrusted import UNTRUSTED_DATA_RULE

logger = logging.getLogger(__name__)

# Per run of each agent (main and every subagent): an injected "keep searching" cannot loop.
MAIN_TOOL_CALLS = 12
MAIN_MODEL_CALLS = 8
SUBAGENT_TOOL_CALLS = 6
SUBAGENT_MODEL_CALLS = 5
# "task" (one subagent run) is ONE of the main agent's 12 tool calls, but each run may make up to
# SUBAGENT_MODEL_CALLS model calls: 12 x 5 + 8 = 68 in the worst case. With at most 3 subagent
# runs: 3 x 5 + 8 = 23 (review S4, point 3). Extra task calls get an error message and the agent
# goes on to its brief (exit_behavior="continue"), so the case keeps the agent's evidence.
MAIN_TASK_CALLS = 3

# Document type -> the name used in policies.json source_precedence (contract wins).
PRECEDENCE_NAME = {
    "contract": "contract",
    "qualification": "qualification record",
    "supplier_notice": "supplier notice",
    "email": "supplier e-mail",
}

EVIDENCE_PROMPT = f"""You collect evidence for a supplier-disruption case.
First, for the DELAYED supplier, run separate searches with search_documents:
  1. doc_types ["supplier_notice"]: its formal notice about the delay;
  2. doc_types ["email"]: e-mails from its staff about the same delay.
Compare what each says (delay days, dates, quantities).
Then find the other facts that matter: the contract terms in force (ask the "contracts"
subagent), qualification records, the open purchase orders, similar past cases, and the
upstream manufacturers of the suppliers.
When two sources give different values for the same fact (e.g. delay days in a notice and in an
e-mail), report it as a conflict with each value and its evidence_id, and fact "delay_days" when
the fact is the delay in days. Do not decide which one wins: the system decides by policy.
Cite evidence_id values exactly as the tools returned them. You only read: you cannot change
orders, numbers, plans or approvals, and numbers in the plan are computed elsewhere.
{UNTRUSTED_DATA_RULE}"""

GENERAL_PURPOSE_PROMPT = f"""You run one focused evidence search for a supplier-disruption case
and report what you found with the evidence_id of each fact. You only read.
{UNTRUSTED_DATA_RULE}"""


class ReportedClaim(BaseModel):
    evidence_id: str = Field(description="evidence_id exactly as a tool returned it.")
    value: float = Field(description="The value this source gives, e.g. 12 (days).")


Fact = Literal["delay_days", "other"]


class ReportedConflict(BaseModel):
    topic: str = Field(description="The fact the sources disagree on, e.g. 'delay days'.")
    fact: Fact = Field(
        default="other",
        description='"delay_days" when the sources disagree on the delay in days, else "other".',
    )
    claims: list[ReportedClaim] = Field(
        min_length=2, description="One entry per source, each with its own value."
    )


class EvidenceBrief(BaseModel):
    """What the evidence agent returns. DATA: validated by code before it reaches the case."""

    evidence_ids: list[str] = Field(
        description="evidence_id values exactly as the tools returned them, most relevant first."
    )
    conflicts: list[ReportedConflict] = Field(
        default_factory=list, description="Facts on which two or more sources disagree."
    )
    summary: str = Field(max_length=800, description="Three sentences at most, plain English.")


@dataclass(frozen=True)
class AgentEvidence:
    """The validated result of one run: only what code accepted."""

    evidence: list[Evidence]
    conflicts: list[Conflict]
    conflict_findings: list[ChallengeFinding]
    findings: list[SecurityFinding]  # documents the agent READ that carry an injection
    summary: str
    dropped_ids: list[str] = field(default_factory=list)


def superseded(item: Evidence, scenario_date: date) -> bool:
    """A contract version that is not the one in force for its supplier (PRO-02)."""
    if item.source_type != "contract":
        return False
    row = next((c for c in load_contracts() if c.source_id == item.source_id), None)
    if row is None:
        return False
    return contract_in_force(row.supplier_id, scenario_date) != item.source_id


SOURCE_CONFLICT = "source conflict"


def safe_topic(topic: str) -> str:
    """The topic is the MODEL's text and goes on to the trace, the challenge finding and the
    report (review S4, point 4): one short line, and a fixed text when it gives orders."""
    if looks_like_injection(topic):
        logger.warning("evidence agent: a conflict topic looked like an injection, replaced")
        return SOURCE_CONFLICT
    return short_excerpt(topic) or SOURCE_CONFLICT


def is_delay(item: ReportedConflict) -> bool:
    """The delay in days: the model's label, or a topic about the delay (a label it forgot must
    not bring back a card that names another value than the plan's)."""
    return item.fact == "delay_days" or "delay" in item.topic.lower()


def delay_message(plan_days: int, claims: Sequence[SourceClaim], precedence: str) -> str:
    """What the card says when sources disagree on the delay (review #22, point 1, choice A).

    The plan is computed with case.delay_days (the user's message), NOT with the agent's sources:
    the card says so first, then what the sources and the policy say, as a check. Quality's
    resolve_conflict text ("Using 12 ...") describes the policy, not our plan."""
    listed = ", ".join(f"{c.value:g} ({c.source_type}, {c.source_id})" for c in claims)
    others = sorted({f"{c.value:g}" for c in claims} - {str(plan_days)}, key=float)
    if precedence == str(plan_days):
        check = f"policy precedence also says {precedence}; run {', '.join(others)} as a check."
    else:
        check = f"policy precedence says {precedence}, run it as a check."
    return f"Plan uses {plan_days} days (your message). Sources disagree: {listed}; {check}"


def resolve(
    reported: Sequence[ReportedConflict],
    ledger: EvidenceLedger,
    scenario_date: date,
    *,
    plan_delay_days: int,
) -> tuple[list[Conflict], list[ChallengeFinding]]:
    """source_precedence decides, in code. A claim with an unknown id is dropped; a conflict
    left with fewer than two sources is not a conflict. A delay conflict's finding says which
    value the PLAN uses (plan_delay_days = case.delay_days); numbers and hash never change."""
    conflicts: list[Conflict] = []
    findings: list[ChallengeFinding] = []
    for item in reported:
        topic = safe_topic(item.topic)
        claims = [
            SourceClaim(
                value=c.value,
                source_type=PRECEDENCE_NAME.get(ev.source_type, ev.source_type),
                source_id=c.evidence_id,
            )
            for c in item.claims
            if (ev := ledger.items.get(c.evidence_id)) is not None
            and not superseded(ev, scenario_date)
        ]
        if len({c.source_id for c in claims}) < 2:
            logger.info("evidence agent conflict %r: fewer than 2 known sources", topic)
            continue
        conflict, finding = resolve_conflict(topic, claims)
        conflicts.append(conflict)
        if finding is not None and is_delay(item):
            message = delay_message(plan_delay_days, claims, conflict.resolved_value)
            finding = finding.model_copy(update={"message": message})
        if finding is not None:
            findings.append(finding)
    return conflicts, findings


def validate_brief(
    brief: EvidenceBrief, ledger: EvidenceLedger, *, scenario_date: date, plan_delay_days: int
) -> AgentEvidence:
    """Keep only what code accepts: known ids, contracts in force, code-resolved conflicts."""
    kept: list[Evidence] = []
    dropped: list[str] = []
    for evidence_id in dict.fromkeys(brief.evidence_ids):
        item = ledger.items.get(evidence_id)
        if item is None or superseded(item, scenario_date):
            dropped.append(evidence_id)
            continue
        kept.append(item)
    if dropped:
        logger.warning("evidence agent: dropped ids %s (unknown or superseded)", dropped)
    conflicts, conflict_findings = resolve(
        brief.conflicts, ledger, scenario_date, plan_delay_days=plan_delay_days
    )
    findings = [f for f in (finding_from_evidence(e) for e in ledger.items.values()) if f]
    return AgentEvidence(
        evidence=kept,
        conflicts=conflicts,
        conflict_findings=conflict_findings,
        findings=list({f.source_id: f for f in findings}.values()),
        summary=brief.summary,
        dropped_ids=dropped,
    )


def build_evidence_agent(
    model: BaseChatModel,
    *,
    user: UserContext,
    retriever: DocumentRetriever,
    memory: CaseMemory,
    graph: GraphTools,
    procurement: ProcurementTools,
    ledger: EvidenceLedger,
    on_finding: FindingCallback | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """create_deep_agent: read tools, contracts subagent, Quality middleware on every agent."""
    tools = read_tools(
        user=user,
        retriever=retriever,
        memory=memory,
        graph=graph,
        procurement=procurement,
        ledger=ledger,
    )
    contracts = build_contracts_agent(
        model,
        contract_tools(user=user, retriever=retriever, procurement=procurement, ledger=ledger),
        on_finding=on_finding,
    )
    general: SubAgent = {
        "name": "general-purpose",  # replaces deepagents' default, which has no guard rails
        "description": "One focused evidence search (documents, past cases, POs, graph).",
        "system_prompt": GENERAL_PURPOSE_PROMPT,
        "tools": tools,
        "middleware": quality_middleware(
            on_finding, tool_calls=SUBAGENT_TOOL_CALLS, model_calls=SUBAGENT_MODEL_CALLS
        ),
    }
    contracts_spec: CompiledSubAgent = {
        "name": "contracts",
        "description": "Reads the supplier's contract in force: expedite fee, lead time, MOQ.",
        "runnable": contracts,
    }
    return create_deep_agent(
        model,
        tools=tools,
        system_prompt=EVIDENCE_PROMPT,
        middleware=[
            *quality_middleware(
                on_finding, tool_calls=MAIN_TOOL_CALLS, model_calls=MAIN_MODEL_CALLS
            ),
            ToolCallLimitMiddleware(
                tool_name="task", run_limit=MAIN_TASK_CALLS, exit_behavior="continue"
            ),
        ],
        subagents=[general, contracts_spec],
        response_format=EvidenceBrief,
        name="investigate_evidence",
    )


def evidence_request(case: IncidentCase, supplier_name: str | None) -> str:
    supplier = f"{case.supplier_id} ({supplier_name})" if supplier_name else case.supplier_id
    return (
        f"Case {case.case_id}: supplier {supplier} delays component {case.component_id} by "
        f"{case.delay_days} days; scenario date {case.scenario_date.isoformat()}. "
        "Collect the evidence and report conflicts between sources."
    )


def investigate_evidence(
    model: BaseChatModel,
    *,
    user: UserContext,
    case: IncidentCase,
    retriever: DocumentRetriever,
    memory: CaseMemory,
    graph: GraphTools,
    procurement: ProcurementTools,
    on_finding: FindingCallback | None = None,
) -> AgentEvidence | None:
    """Run the Deep Agent once. No EvidenceBrief -> None. Model / tool errors propagate: the
    graph node decides which ones fall back to the deterministic evidence."""
    ledger = EvidenceLedger()
    agent = build_evidence_agent(
        model,
        user=user,
        retriever=retriever,
        memory=memory,
        graph=graph,
        procurement=procurement,
        ledger=ledger,
        on_finding=on_finding,
    )
    supplier = procurement.get_supplier(case.supplier_id)
    request = evidence_request(case, supplier.name if supplier else None)
    result = agent.invoke({"messages": [("user", request)]})
    brief = result.get("structured_response")
    if not isinstance(brief, EvidenceBrief):
        logger.warning("evidence agent gave no EvidenceBrief for %s", case.case_id)
        return None
    return validate_brief(
        brief, ledger, scenario_date=case.scenario_date, plan_delay_days=case.delay_days
    )
