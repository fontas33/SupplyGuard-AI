"""One place builds the test graph: every fake on the real CSVs + InMemorySaver (no network)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from decimal import Decimal
from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph

from app.config import checkpoint_serializer
from app.contracts import (
    CreatePO,
    ExpeditePO,
    InventoryRow,
    ProcurementAction,
    PurchaseOrderRow,
    StockTransfer,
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
    fake_extract_model,
)
from app.graph.plan import CaseReader
from app.graph.policies import load_policies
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

    def reader(self) -> CaseReader:
        """The graph's CaseReader over these fakes (what WorkflowBridge.real() passes)."""
        return CaseReader(
            self.procurement,
            self.inventory,
            self.graph_tools,
            self.risk,
            self.regions,
            load_policies(),
        )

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


def write_like_the_mcp(procurement: FakeProcurement, actions: Sequence[ProcurementAction]) -> None:
    """Change the fake's rows as the procurement MCP changes the tables when it executes
    (app/mcp_servers/procurement.py _apply). FakeProcurement.execute only records the call;
    a test that needs the data AFTER an execution (the follow-ups' hash check) calls this."""
    for n, action in enumerate(actions, start=1):
        if isinstance(action, CreatePO):  # INSERT: open, no expedite
            procurement.pos.append(
                PurchaseOrderRow(
                    po_id=f"PO-SIM-{n:04d}",
                    supplier_id=action.supplier_id,
                    supplier_name_as_entered=action.supplier_id,
                    component_id=action.component_id,
                    qty=action.qty,
                    unit_price_eur=action.unit_price_eur,
                    order_date=load_policies().scenario_date,
                    promised_date=action.requested_delivery_date,
                    actual_delivery_date=None,
                    status="open",
                    expedite_allowed=False,
                    expedite_fee_pct=Decimal("0"),
                    expedite_days_gain=0,
                )
            )
        elif isinstance(action, ExpeditePO):  # earlier date, and no second expedite
            procurement.pos = [
                po.model_copy(
                    update={
                        "promised_date": po.promised_date - timedelta(days=action.days_gain),
                        "expedite_allowed": False,
                    }
                )
                if po.po_id == action.po_id
                else po
                for po in procurement.pos
            ]
        elif isinstance(action, StockTransfer):  # on_hand and usable move between locations
            procurement.inventory = [_moved(row, action) for row in procurement.inventory]
        # ScheduleChange: production_schedule; no golden plan has one


def _moved(row: InventoryRow, transfer: StockTransfer) -> InventoryRow:
    if row.component_id != transfer.component_id:
        return row
    sign = {transfer.from_location: -1, transfer.to_location: 1}.get(row.location_id, 0)
    delta = sign * transfer.qty
    return row.model_copy(update={"on_hand": row.on_hand + delta, "usable": row.usable + delta})
