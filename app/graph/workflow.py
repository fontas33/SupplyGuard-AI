"""SupplyGuard incident workflow (LangGraph). Owner: Workflow.

    graph = build_graph(procurement=..., inventory=..., graph=..., retriever=..., risk=...,
                        memory=..., store=..., model=..., checkpointer=InMemorySaver())
    graph.invoke({"messages": [HumanMessage(text)], "user": user},
                 {"configurable": {"thread_id": case_id}})

Every dependency comes from outside: fakes + InMemorySaver in tests, real tools + Postgres in
S3 (swap = one line). thread_id = case_id. Each node returns ONLY the keys it changes, and
for trace / security_findings ONLY its new items (operator.add appends: old + new = doubles).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Checkpointer

from app.contracts import (
    CaseMemory,
    CaseStore,
    DocumentRetriever,
    GraphTools,
    InventoryTools,
    ProcurementTools,
    RiskFeed,
    TraceStep,
)
from app.graph.routes import route_after_intake
from app.graph.state import WorkflowState

logger = logging.getLogger(__name__)

NODES = (
    "intake",
    "clarify",
    "investigate",
    "options",
    "challenge",
    "approve",
    "execute",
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
    memory: CaseMemory
    store: CaseStore
    model: BaseChatModel

    def _skeleton(self, node: str) -> WorkflowState:
        logger.info("%s: skeleton node", node)
        return {"trace": [TraceStep(node=node, summary="skeleton")]}

    def intake(self, state: WorkflowState, config: RunnableConfig) -> WorkflowState:
        return self._skeleton("intake")

    def clarify(self, state: WorkflowState, config: RunnableConfig) -> WorkflowState:
        return self._skeleton("clarify")

    def investigate(self, state: WorkflowState, config: RunnableConfig) -> WorkflowState:
        return self._skeleton("investigate")

    def options(self, state: WorkflowState, config: RunnableConfig) -> WorkflowState:
        return self._skeleton("options")

    def challenge(self, state: WorkflowState, config: RunnableConfig) -> WorkflowState:
        return self._skeleton("challenge")

    def approve(self, state: WorkflowState, config: RunnableConfig) -> WorkflowState:
        return self._skeleton("approve")

    def execute(self, state: WorkflowState, config: RunnableConfig) -> WorkflowState:
        return self._skeleton("execute")

    def report(self, state: WorkflowState, config: RunnableConfig) -> WorkflowState:
        return self._skeleton("report")

    def refuse(self, state: WorkflowState, config: RunnableConfig) -> WorkflowState:
        return self._skeleton("refuse")


def build_graph(
    *,
    procurement: ProcurementTools,
    inventory: InventoryTools,
    graph: GraphTools,
    retriever: DocumentRetriever,
    risk: RiskFeed,
    memory: CaseMemory,
    store: CaseStore,
    model: BaseChatModel,
    checkpointer: Checkpointer,
) -> CompiledStateGraph[WorkflowState]:
    """Wire nodes and edges and compile. Keyword-only: two tools can never be swapped."""
    flow = Workflow(
        procurement=procurement,
        inventory=inventory,
        graph=graph,
        retriever=retriever,
        risk=risk,
        memory=memory,
        store=store,
        model=model,
    )
    builder = StateGraph(WorkflowState)
    for name in NODES:
        builder.add_node(name, getattr(flow, name))

    builder.add_edge(START, "intake")
    builder.add_conditional_edges("intake", route_after_intake)
    builder.add_edge("clarify", "investigate")
    builder.add_edge("investigate", "options")
    builder.add_edge("options", "challenge")
    builder.add_edge("challenge", "approve")
    builder.add_edge("approve", "execute")
    builder.add_edge("execute", "report")
    builder.add_edge("report", END)
    builder.add_edge("refuse", END)
    return builder.compile(checkpointer=checkpointer)
