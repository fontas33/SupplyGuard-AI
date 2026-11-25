"""One place builds the test graph: every fake on the real CSVs + InMemorySaver (no network)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph

from app.config import checkpoint_serializer
from app.fakes import (
    FakeCaseMemory,
    FakeCaseStore,
    FakeGraph,
    FakeInventory,
    FakeProcurement,
    FakeRetriever,
    FakeRiskFeed,
    FakeUpstreamRegions,
    fake_extract_model,
)
from app.graph.state import WorkflowState
from app.graph.workflow import build_graph


@dataclass
class Rig:
    """The fakes a test may want to look into after the run."""

    procurement: FakeProcurement = field(default_factory=FakeProcurement)
    inventory: FakeInventory = field(default_factory=FakeInventory)
    graph_tools: FakeGraph = field(default_factory=FakeGraph)
    retriever: FakeRetriever = field(default_factory=FakeRetriever)
    risk: FakeRiskFeed = field(default_factory=FakeRiskFeed)
    regions: FakeUpstreamRegions = field(default_factory=FakeUpstreamRegions)
    memory: FakeCaseMemory = field(default_factory=FakeCaseMemory)
    store: FakeCaseStore = field(default_factory=FakeCaseStore)
    checkpointer: InMemorySaver = field(
        default_factory=lambda: InMemorySaver(serde=checkpoint_serializer())
    )
    compiled: CompiledStateGraph[WorkflowState] | None = None

    def build(
        self, model: BaseChatModel, agent_model: BaseChatModel | None = None
    ) -> CompiledStateGraph[WorkflowState]:
        self.compiled = build_graph(
            procurement=self.procurement,
            inventory=self.inventory,
            graph=self.graph_tools,
            retriever=self.retriever,
            risk=self.risk,
            regions=self.regions,
            memory=self.memory,
            store=self.store,
            model=model,
            checkpointer=self.checkpointer,
            agent_model=agent_model,
        )
        return self.compiled

    @property
    def app(self) -> CompiledStateGraph[WorkflowState]:
        assert self.compiled is not None, "call build(model) first"
        return self.compiled


ATLAS_12 = {
    "kind": "new_incident",
    "supplier_text": "Atlas",
    "component_id": "MC-17",
    "delay_days": 12,
}


def extract(**fields: Any) -> BaseChatModel:
    """A fake model whose one answer is ExtractedIncident(**fields)."""
    return fake_extract_model(**fields)
