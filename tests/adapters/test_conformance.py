"""Every real class the team delivered satisfies its Protocol in app/contracts.py.

mypy checks the assignments below (a missing or differently typed method is a type error), and
the test passes each object to a function typed with the Protocol, the way build_graph receives
it. No service is contacted: each class is built with a stand-in connection that is never used.
"""

from typing import Any

from app.adapters.procurement import PostgresProcurementTools
from app.contracts import DocumentRetriever, GraphTools, InventoryTools, ProcurementTools
from app.fakes import FakeProcurement
from app.knowledge.graph_tools import Neo4jGraphTools
from app.knowledge.inventory_tools import PostgresInventoryTools
from app.knowledge.retriever import PgVectorRetriever


def _never_connect() -> Any:
    raise AssertionError("the conformance test must not open a connection")


def accept_procurement(tools: ProcurementTools) -> ProcurementTools:
    return tools


def accept_graph(tools: GraphTools) -> GraphTools:
    return tools


def accept_inventory(tools: InventoryTools) -> InventoryTools:
    return tools


def accept_retriever(retriever: DocumentRetriever) -> DocumentRetriever:
    return retriever


def test_neo4j_graph_tools_is_graph_tools() -> None:
    tools = Neo4jGraphTools(driver=object())
    assert accept_graph(tools) is tools


def test_postgres_inventory_tools_is_inventory_tools() -> None:
    tools = PostgresInventoryTools(connect=_never_connect)
    assert accept_inventory(tools) is tools


def test_pgvector_retriever_is_document_retriever() -> None:
    retriever = PgVectorRetriever(store=object())
    assert accept_retriever(retriever) is retriever


def test_postgres_procurement_tools_is_procurement_tools() -> None:
    tools = PostgresProcurementTools(writer=FakeProcurement(), connect=_never_connect)
    assert accept_procurement(tools) is tools
