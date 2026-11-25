"""SupplyGuard incident workflow (LangGraph). Owner: Workflow.

    graph = build_graph(procurement=..., inventory=..., graph=..., retriever=..., risk=...,
                        regions=...,
                        memory=..., store=..., model=..., checkpointer=InMemorySaver())
    graph.invoke({"messages": [HumanMessage(text)], "user": user},
                 {"configurable": {"thread_id": case_id}})

Every dependency comes from outside: fakes + InMemorySaver in tests, real tools + Postgres in
S3 (swap = one line). thread_id = case_id. Each node returns ONLY the keys it changes, and
for trace / security_findings ONLY its new items (operator.add appends: old + new = doubles).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Checkpointer

from app.agents.evidence import AgentEvidence, investigate_evidence
from app.contracts import (
    CaseMemory,
    CaseStore,
    DocumentRetriever,
    GraphTools,
    IncidentCase,
    InventoryTools,
    ProcurementTools,
    RiskFeed,
    TraceStep,
    UserContext,
)
from app.graph.agent_evidence import InvestigateEvidenceNode
from app.graph.approval import ApproveNode
from app.graph.case_data import UpstreamRegions
from app.graph.execution import ExecuteNode, WaitRetryNode
from app.graph.intake import ClarifyNode, IntakeNode
from app.graph.plan import CaseReader, ChallengeNode, InvestigateNode, OptionsNode
from app.graph.policies import Policies, load_policies
from app.graph.report import ReportNode
from app.graph.routes import (
    route_after_approve,
    route_after_challenge,
    route_after_clarify,
    route_after_execute,
    route_after_intake,
    route_after_investigate,
    route_after_options,
)
from app.graph.state import WorkflowState, get_case_id

logger = logging.getLogger(__name__)

# Fixed answer for anything that is not a supplier incident. Written by code, not the LLM.
REFUSAL_MESSAGE = (
    "I can't help with that. I analyse supplier disruptions (a delayed supplier and component) "
    "and propose recovery plans from our data and policies."
)

NODES = (
    "intake",
    "clarify",
    "investigate",
    "investigate_evidence",
    "options",
    "challenge",
    "approve",
    "execute",
    "wait_retry",
    "report",
    "refuse",
)


@dataclass
class Workflow:
    """The nodes, as methods of one object that keeps the injected tools."""

    procurement: ProcurementTools
    inventory: InventoryTools
    graph: GraphTools
    retriever: DocumentRetriever
    risk: RiskFeed
    regions: UpstreamRegions
    memory: CaseMemory
    store: CaseStore
    model: BaseChatModel
    # The evidence Deep Agent's model (S4). None = agent off: the node only notes it in the trace.
    agent_model: BaseChatModel | None = None
    policies: Policies = field(default_factory=load_policies)

    def __post_init__(self) -> None:
        self._intake = IntakeNode(self.model)
        self._clarify = ClarifyNode(self.inventory, self.graph, self.policies)
        read = CaseReader(
            self.procurement, self.inventory, self.graph, self.risk, self.regions, self.policies
        )
        self._investigate = InvestigateNode(read, self.retriever, self.memory, self.store)
        agent = self._run_evidence_agent if self.agent_model is not None else None
        self._investigate_evidence = InvestigateEvidenceNode(agent, self.store)
        self._options = OptionsNode(read, self.store)
        self._challenge = ChallengeNode(read, self.store, self.policies)
        self._approve = ApproveNode(self.store)
        self._execute = ExecuteNode(self.procurement, self.store)
        self._wait_retry = WaitRetryNode()
        self._report = ReportNode(self.memory, self.store)

    def intake(self, state: WorkflowState, config: RunnableConfig) -> WorkflowState:
        """LLM labels the newest message (ExtractedIncident); injection -> finding."""
        result: WorkflowState = self._intake(state)  # type: ignore[assignment]
        return result

    def clarify(self, state: WorkflowState, config: RunnableConfig) -> WorkflowState:
        """Ask (interrupt) until supplier, component, delay are known. Reads only."""
        result: WorkflowState = self._clarify(state, get_case_id(config))  # type: ignore[assignment]
        return result

    def investigate(self, state: WorkflowState, config: RunnableConfig) -> WorkflowState:
        """Store the case, impact (calc), evidence with the user's scope, injection findings."""
        result: WorkflowState = self._investigate(state)  # type: ignore[assignment]
        return result

    def investigate_evidence(self, state: WorkflowState, config: RunnableConfig) -> WorkflowState:
        """Evidence Deep Agent (reads only): validated evidence, conflicts, findings added;
        on a provider / tool error -> deterministic evidence only (trace says why)."""
        result: WorkflowState = self._investigate_evidence(state)  # type: ignore[assignment]
        return result

    def _run_evidence_agent(self, user: UserContext, case: IncidentCase) -> AgentEvidence | None:
        if self.agent_model is None:  # wired only when a model is given: a bug otherwise
            raise ValueError("evidence agent called without agent_model")
        return investigate_evidence(
            self.agent_model,
            user=user,
            case=case,
            retriever=self.retriever,
            memory=self.memory,
            graph=self.graph,
            procurement=self.procurement,
        )

    def options(self, state: WorkflowState, config: RunnableConfig) -> WorkflowState:
        """build_options (S1); plan_1 = the first feasible option; tier-1 cover."""
        result: WorkflowState = self._options(state)  # type: ignore[assignment]
        return result

    def challenge(self, state: WorkflowState, config: RunnableConfig) -> WorkflowState:
        """Checks on the CURRENT plan, approval tiers, cap on committed + total, the card."""
        result: WorkflowState = self._challenge(state)  # type: ignore[assignment]
        return result

    def approve(self, state: WorkflowState, config: RunnableConfig) -> WorkflowState:
        """One decision per run (interrupt). PM then FC = two runs on the same hash."""
        result: WorkflowState = self._approve(state, get_case_id(config))  # type: ignore[assignment]
        return result

    def execute(self, state: WorkflowState, config: RunnableConfig) -> WorkflowState:
        """The approved steps, once each (idempotency keys); a tool error -> wait_retry."""
        result: WorkflowState = self._execute(state, get_case_id(config))  # type: ignore[assignment]
        return result

    def wait_retry(self, state: WorkflowState, config: RunnableConfig) -> WorkflowState:
        """Pause (interrupt) until the Retry button; then execute again, same keys."""
        result: WorkflowState = self._wait_retry(state, get_case_id(config))  # type: ignore[assignment]
        return result

    def report(self, state: WorkflowState, config: RunnableConfig) -> WorkflowState:
        """Close the case: IncidentReport, final status, audit, memory (executed only)."""
        result: WorkflowState = self._report(state)  # type: ignore[assignment]
        return result

    def refuse(self, state: WorkflowState, config: RunnableConfig) -> WorkflowState:
        """Fixed answer from code (out of scope, or clarify could not complete the case)."""
        text = state.get("ending_reason") or REFUSAL_MESSAGE
        logger.info("refuse: %s", get_case_id(config))
        return {
            "ending": "refused",
            "ending_reason": text,
            "messages": [AIMessage(text)],
            "trace": [TraceStep(node="refuse", summary="Refused", reason=text)],
        }


def build_graph(
    *,
    procurement: ProcurementTools,
    inventory: InventoryTools,
    graph: GraphTools,
    retriever: DocumentRetriever,
    risk: RiskFeed,
    regions: UpstreamRegions,
    memory: CaseMemory,
    store: CaseStore,
    model: BaseChatModel,
    checkpointer: Checkpointer,
    agent_model: BaseChatModel | None = None,
) -> CompiledStateGraph[WorkflowState]:
    """Wire nodes and edges and compile. Keyword-only: two tools can never be swapped.

    agent_model: the evidence Deep Agent's model; None keeps the node but turns the agent off."""
    flow = Workflow(
        procurement=procurement,
        inventory=inventory,
        graph=graph,
        retriever=retriever,
        risk=risk,
        regions=regions,
        memory=memory,
        store=store,
        model=model,
        agent_model=agent_model,
    )
    builder = StateGraph(WorkflowState)
    for name in NODES:
        builder.add_node(name, getattr(flow, name))

    builder.add_edge(START, "intake")
    builder.add_conditional_edges("intake", route_after_intake)
    builder.add_conditional_edges("clarify", route_after_clarify)
    builder.add_conditional_edges("investigate", route_after_investigate)
    builder.add_edge("investigate_evidence", "options")
    builder.add_conditional_edges("options", route_after_options)
    builder.add_conditional_edges("challenge", route_after_challenge)
    builder.add_conditional_edges("approve", route_after_approve)
    builder.add_conditional_edges("execute", route_after_execute)
    builder.add_edge("wait_retry", "execute")
    builder.add_edge("report", END)
    builder.add_edge("refuse", END)
    return builder.compile(checkpointer=checkpointer)
