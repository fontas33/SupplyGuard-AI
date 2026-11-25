"""The agents' read tools: user bound by code, scope filter, Evidence out, no write tool."""

from __future__ import annotations

import inspect

import pytest
from langchain_core.tools import BaseTool
from markers import needs_support_data

from app.agents.tools import EvidenceLedger, read_tools
from app.contracts import Evidence, UserContext
from app.fakes import FakeCaseMemory, FakeGraph, FakeProcurement, FakeRetriever, load_users
from app.guardrails.middleware import write_operations
from app.platform.mcp_clients import AGENT_READ_TOOLS

pytestmark = needs_support_data


def tools_for(user: UserContext, ledger: EvidenceLedger | None = None) -> dict[str, BaseTool]:
    tools = read_tools(
        user=user,
        retriever=FakeRetriever(),
        memory=FakeCaseMemory(),
        graph=FakeGraph(),
        procurement=FakeProcurement(),
        ledger=ledger or EvidenceLedger(),
    )
    return {t.name: t for t in tools}


def run(tool: BaseTool, **args: object) -> list[Evidence]:
    """Invoke like the agent does (a tool call) and return the artifact."""
    message = tool.invoke({"name": "x", "args": args, "id": "c1", "type": "tool_call"})
    artifact: list[Evidence] = message.artifact
    return artifact


def users() -> dict[str, UserContext]:
    return load_users()


def test_no_write_tool_and_no_customer_orders() -> None:
    names = set(tools_for(users()["u-pm-01"]))
    assert not names & write_operations()
    assert "get_customer_orders" not in names
    # The procurement reads we expose are a subset of what Platform allows agents.
    assert names & {"get_open_purchase_orders"} <= AGENT_READ_TOOLS


def test_no_tool_lets_the_model_choose_the_user_or_scope() -> None:
    for tool in tools_for(users()["u-pm-01"]).values():
        params = set(tool.args)
        assert not params & {"user", "user_id", "scope", "access_scope", "document_scopes"}


def test_every_tool_has_a_docstring_the_model_reads() -> None:
    for tool in tools_for(users()["u-pm-01"]).values():
        description = tool.description
        assert len(description) > 60 and "Returns" in description


@pytest.mark.parametrize(
    ("user_id", "sees_fin"),
    [("u-pm-01", False), ("u-an-01", False), ("u-fc-01", True)],
)
def test_finance_confidential_only_with_the_scope(user_id: str, sees_fin: bool) -> None:
    """DOC-FIN-01 (penalty rates) is finance-confidential; DOC-PRO-10 is internal."""
    tool = tools_for(users()[user_id])["search_documents"]
    fin = run(tool, query="margin and penalty rate sheet", doc_types=["finance"])
    assert any(e.source_id == "DOC-FIN-01-v1" for e in fin) is sees_fin
    pro = run(tool, query="data handling and access scopes", doc_types=["procedure"])
    assert any(e.source_id == "DOC-PRO-10-v1" for e in pro)


def test_public_only_user_gets_no_procurement_rows_and_no_memories() -> None:
    tools = tools_for(users()["u-ro-01"])
    assert run(tools["get_open_purchase_orders"], supplier_id="S001", component_id="MC-17") == []
    assert run(tools["find_similar_cases"], description="Atlas MC-17 delay expedite") == []
    assert run(tools["get_upstream_manufacturers"], supplier_ids=["S001"]) == []


def test_po_evidence_has_the_same_id_as_the_card() -> None:
    """Golden data: Atlas has one open MC-17 PO, and it may NOT be expedited (the 6% fee is
    only in the contract, DOC-CON-S001-v3 clause 6)."""
    ledger = EvidenceLedger()
    tool = tools_for(users()["u-pm-01"], ledger)["get_open_purchase_orders"]
    (po,) = run(tool, supplier_id="S001", component_id="MC-17")
    assert po.evidence_id == "structured/purchase_orders.csv#PO-2026-9001"
    assert "expedite not allowed" in po.claim
    assert ledger.known(po.evidence_id)


def test_everything_returned_is_in_the_ledger() -> None:
    ledger = EvidenceLedger()
    tools = tools_for(users()["u-pm-01"], ledger)
    docs = run(tools["search_documents"], query="Atlas Components MC-17 delay")
    graph = run(tools["get_upstream_manufacturers"], supplier_ids=["S001", "S005"])
    assert docs and graph
    assert {e.evidence_id for e in docs + graph} <= set(ledger.items)


def test_tools_are_built_from_the_protocols_not_the_real_classes() -> None:
    from app.agents import tools as module

    source = inspect.getsource(module)
    assert "app.knowledge" not in source and "app.platform" not in source


def test_an_empty_doc_types_list_means_all_types_and_contract_means_only_contracts() -> None:
    """Review S4 (Christina): [] and None give the same documents; ["contract"] only contracts."""
    search = tools_for(users()["u-pm-01"])["search_documents"]
    query = "Atlas Components MC-17 delay expedite fee"
    every = [e.evidence_id for e in run(search, query=query, doc_types=None)]
    empty = [e.evidence_id for e in run(search, query=query, doc_types=[])]
    contracts = run(search, query=query, doc_types=["contract"])
    assert every and empty == every
    assert {e.source_type for e in run(search, query=query)} != {"contract"}  # more than contracts
    assert contracts and {e.source_type for e in contracts} == {"contract"}
