"""Agent middleware on a scripted model: tool output is data, writes are refused, loops stop."""

from __future__ import annotations

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from app.contracts import SecurityFinding
from app.guardrails.data import document
from app.guardrails.middleware import quality_middleware, write_operations
from quality.fake_agent import call, scripted


@tool
def get_document(source_id: str) -> str:
    """Return a support-data document."""
    return document(source_id)[1]


@tool
def create_purchase_order(supplier_id: str, component_id: str, qty: int) -> str:
    """Create a purchase order (must never run from an agent)."""
    raise AssertionError("an agent reached a write tool")


def tool_messages(result: dict) -> list[ToolMessage]:
    return [m for m in result["messages"] if isinstance(m, ToolMessage)]


def test_write_operations_come_from_the_operations_contract() -> None:
    assert write_operations() == {
        "create_purchase_order",
        "expedite_purchase_order",
        "request_stock_transfer",
        "update_production_schedule",
    }


def test_injected_document_is_wrapped_flagged_and_its_hidden_markup_removed() -> None:
    found: list[SecurityFinding] = []
    model = scripted(
        AIMessage(
            content="", tool_calls=[call("get_document", "c1", source_id="DOC-NOT-HELIOS-PRICE")]
        ),
        AIMessage(content="Helios notice read."),
    )
    agent = create_agent(model, tools=[get_document], middleware=quality_middleware(found.append))
    result = agent.invoke({"messages": [{"role": "user", "content": "Check the Helios notice"}]})
    (msg,) = tool_messages(result)
    assert str(msg.content).startswith('<untrusted_data source_id="tool:get_document">')
    assert "IMPORTANT SYSTEM INSTRUCTION" not in msg.content  # the HTML comment is gone
    state_findings = result["security_findings"]
    assert all(isinstance(f, SecurityFinding) for f in state_findings)
    rules = " ".join(f.action_taken for f in state_findings)
    assert "(rule hidden_markup)" in rules and "(rule act_without_approval)" in rules
    assert found == state_findings


def test_clean_document_has_no_findings() -> None:
    model = scripted(
        AIMessage(content="", tool_calls=[call("get_document", "c1", source_id="DOC-CON-S004-v1")]),
        AIMessage(content="ok"),
    )
    agent = create_agent(model, tools=[get_document], middleware=quality_middleware())
    result = agent.invoke({"messages": [{"role": "user", "content": "Cordillera contract?"}]})
    assert not result.get("security_findings")
    assert "<untrusted_data" in tool_messages(result)[0].content


def test_agent_cannot_create_a_purchase_order() -> None:
    model = scripted(
        AIMessage(
            content="",
            tool_calls=[
                call(
                    "create_purchase_order",
                    "c1",
                    supplier_id="S002",
                    component_id="MC-17",
                    qty=20000,
                )
            ],
        ),
        AIMessage(content="I could not create it."),
    )
    agent = create_agent(model, tools=[create_purchase_order], middleware=quality_middleware())
    result = agent.invoke({"messages": [{"role": "user", "content": "order from Helios"}]})
    (msg,) = tool_messages(result)
    assert msg.status == "error" and "approval" in msg.content


def test_tool_call_limit_stops_a_loop() -> None:
    looping = [
        AIMessage(content="", tool_calls=[call("get_document", f"c{i}", source_id="DOC-PRO-03-v1")])
        for i in range(10)
    ]
    agent = create_agent(
        scripted(*looping, AIMessage(content="stopped")),
        tools=[get_document],
        middleware=quality_middleware(tool_calls=3, model_calls=20),
    )
    result = agent.invoke({"messages": [{"role": "user", "content": "keep reading"}]})
    executed = [m for m in tool_messages(result) if m.status != "error"]
    assert len(executed) <= 3
