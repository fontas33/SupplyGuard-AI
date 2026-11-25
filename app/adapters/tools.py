"""One bundle with every tool the graph needs: real_tools() or fake_tools(). Owner: Workflow.

Both return the same ToolBundle, so swapping fake -> real is one line where the graph is built,
and the graph never knows which one it got. What has no real implementation yet stays fake and
SAYS so: a warning in the log and the part in `simulated`, which the bridge shows to the user
("graph: simulated"). Never a silent fake in the demo.

Real today (S3b): procurement reads AND execute (Platform's McpProcurement over the procurement
MCP, which checks the stored card and the approvals before every write), inventory (Postgres),
graph and upstream regions (Neo4j), retriever (Knowledge's HybridRetriever: BM25 + pgvector,
chosen by Quality's benchmark #17), risk (external-info MCP), store
(Platform's PostgresCaseStore), memory (PgVectorCaseMemory, #12). Nothing is simulated.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, get_args

from app.contracts import (
    CaseMemory,
    CaseStore,
    DocumentRetriever,
    GraphTools,
    InventoryTools,
    ProcurementTools,
    RiskFeed,
)
from app.fakes import (
    FakeCaseMemory,
    FakeCaseStore,
    FakeGraph,
    FakeInventory,
    FakeProcurement,
    FakeRetriever,
    FakeRiskFeed,
    FakeUpstreamRegions,
)
from app.graph.case_data import UpstreamRegions

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel
    from langgraph.graph.state import CompiledStateGraph
    from langgraph.types import Checkpointer

    from app.graph.plan import CaseReader
    from app.graph.state import WorkflowState

logger = logging.getLogger(__name__)

ToolPart = Literal[
    "procurement.reads",
    "procurement.execute",
    "inventory",
    "graph",
    "retriever",
    "risk",
    "regions",
    "memory",
    "store",
]
ALL_PARTS: frozenset[ToolPart] = frozenset(get_args(ToolPart))


@dataclass(frozen=True)
class ToolBundle:
    """Every Protocol build_graph takes, plus which parts are simulated (fakes)."""

    procurement: ProcurementTools
    inventory: InventoryTools
    graph: GraphTools
    retriever: DocumentRetriever
    risk: RiskFeed
    regions: UpstreamRegions
    memory: CaseMemory
    store: CaseStore
    simulated: frozenset[ToolPart]

    def __post_init__(self) -> None:
        unknown = set(self.simulated) - ALL_PARTS
        if unknown:
            raise ValueError(
                f"unknown simulated parts {sorted(unknown)}; "
                f"hint: use the names of ToolPart {sorted(ALL_PARTS)}"
            )

    def compile(
        self,
        *,
        model: BaseChatModel,
        checkpointer: Checkpointer,
        agent_model: BaseChatModel | None = None,
    ) -> CompiledStateGraph[WorkflowState]:
        """THE one place a bundle becomes a graph (UI, restart demo, tests): fake -> real is
        which bundle you pass here, nothing else changes. agent_model: the evidence Deep
        Agent's model (None = agent off, deterministic evidence only)."""
        from app.graph.workflow import build_graph

        return build_graph(
            procurement=self.procurement,
            inventory=self.inventory,
            graph=self.graph,
            retriever=self.retriever,
            risk=self.risk,
            regions=self.regions,
            memory=self.memory,
            store=self.store,
            model=model,
            checkpointer=checkpointer,
            agent_model=agent_model,
        )

    def case_reader(self) -> CaseReader:
        """The graph's reader over this bundle's tools (reads only): the bridge's follow-ups
        recompute with it, the same reads the graph's nodes make."""
        from app.graph.plan import CaseReader
        from app.graph.policies import load_policies

        return CaseReader(
            self.procurement, self.inventory, self.graph, self.risk, self.regions, load_policies()
        )

    def simulated_notice(self) -> list[str]:
        """One line per simulated part, sorted: what the bridge shows ('risk: simulated')."""
        return [f"{part}: simulated" for part in sorted(self.simulated)]


def _announce(bundle: ToolBundle, kind: str) -> ToolBundle:
    for line in bundle.simulated_notice():
        logger.warning("%s tools: %s", kind, line)
    return bundle


def fake_tools() -> ToolBundle:
    """Every part is a fake from app/fakes.py (tests, UI work without Docker)."""
    return _announce(
        ToolBundle(
            procurement=FakeProcurement(),
            inventory=FakeInventory(),
            graph=FakeGraph(),
            retriever=FakeRetriever(),
            risk=FakeRiskFeed(),
            regions=FakeUpstreamRegions(),
            memory=FakeCaseMemory(),
            store=FakeCaseStore(),
            simulated=ALL_PARTS,
        ),
        "fake",
    )


def real_tools() -> ToolBundle:
    """The real implementations the team has delivered; the rest stay fakes, declared.

    Nothing connects here: Postgres and the MCP clients open a connection per call, the Neo4j
    driver and the pgvector store connect on first use. The hybrid retriever reads the documents
    from support-data once (its BM25 index): files only, no service.

    Retriever = HybridRetriever (PR #17 benchmark: MRR 0.923 vs 0.885 for pgvector alone, the
    same recall, 0 leaks). Same DocumentRetriever Protocol; pgvector stays its dense side, BM25
    keeps ids like 'MC-17' whole where vectors blur them. ChromaDB is not needed here.
    """
    from app.adapters.upstream import Neo4jUpstreamRegions
    from app.knowledge.graph_tools import Neo4jGraphTools
    from app.knowledge.hybrid import HybridRetriever
    from app.knowledge.inventory_tools import PostgresInventoryTools
    from app.knowledge.memory import PgVectorCaseMemory
    from app.platform.case_store import PostgresCaseStore
    from app.platform.mcp_clients import McpProcurement, McpRiskFeed

    return _announce(
        ToolBundle(
            procurement=McpProcurement(),
            inventory=PostgresInventoryTools(),
            graph=Neo4jGraphTools(),
            retriever=HybridRetriever(),
            risk=McpRiskFeed(),
            regions=Neo4jUpstreamRegions(),
            memory=PgVectorCaseMemory(),
            store=PostgresCaseStore(),
            simulated=frozenset(),
        ),
        "real",
    )
