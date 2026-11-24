"""Layer 4 for agents: middleware for every create_agent / Deep Agent in SupplyGuard.

Built on teaching examples 42 (limits), 43 (custom guardrails) and 45 (wrap_tool_call, onion).

- UntrustedToolOutputMiddleware: every tool result is scanned (PRO-11), hidden markup is removed,
  and the text reaches the model inside an <untrusted_data> block. Findings go to the agent state
  (key "security_findings", same channel and type as IncidentState in app/contracts.py) and to
  an optional callback (audit log).
- BlockWriteToolsMiddleware: agents are read-only. A write operation of the procurement system
  can only run from the graph's execute node, after authorize_execution (approval.py).
- agent_limits(): ToolCallLimit + ModelCallLimit, so an injected "keep searching" cannot loop.

Usage (Christina's agent, the Deep Agent node):

    agent = create_agent(model, tools=READ_ONLY_TOOLS, middleware=quality_middleware())
"""

from __future__ import annotations

import operator
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, NotRequired

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
    ToolCallRequest,
)
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from app.contracts import SecurityFinding
from app.guardrails.data import read_json
from app.guardrails.untrusted import scan_for_injection, wrap_untrusted

FindingCallback = Callable[[SecurityFinding], None]


class QualityState(AgentState):
    """Adds the findings channel; operator.add keeps the findings of every tool call."""

    security_findings: NotRequired[Annotated[list[SecurityFinding], operator.add]]


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # content blocks
        return "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


class UntrustedToolOutputMiddleware(AgentMiddleware[QualityState, Any]):
    """Tool results are DATA (PRO-11): scan, strip hidden markup, wrap, report."""

    state_schema = QualityState

    def __init__(self, on_finding: FindingCallback | None = None) -> None:
        super().__init__()
        self.on_finding = on_finding

    def _guard(
        self, request: ToolCallRequest, result: ToolMessage | Command[Any]
    ) -> ToolMessage | Command[Any]:
        if not isinstance(result, ToolMessage):
            return result  # a Command from a tool is left to the graph
        name = request.tool_call.get("name", "tool")
        text = _text(result.content)
        findings = scan_for_injection(text, source_id=f"tool:{name}")
        for finding in findings:
            if self.on_finding:
                self.on_finding(finding)
        wrapped = result.model_copy(update={"content": wrap_untrusted(text, f"tool:{name}")})
        if not findings:
            return wrapped
        return Command(
            update={
                "messages": [wrapped],
                "security_findings": findings,
            }
        )

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        return self._guard(request, handler(request))

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        return self._guard(request, await handler(request))


def write_operations() -> frozenset[str]:
    """The write operations of config/procurement_system_operations.json."""
    ops = read_json("config/procurement_system_operations.json")["write_operations"]
    return frozenset(ops)


class BlockWriteToolsMiddleware(AgentMiddleware):
    """Agents may read; writes run only from the graph after approval (PRO-03, PRO-11)."""

    def __init__(self, blocked: frozenset[str] | None = None) -> None:
        super().__init__()
        self.blocked = blocked if blocked is not None else write_operations()

    def _refusal(self, request: ToolCallRequest) -> ToolMessage | None:
        name = request.tool_call.get("name", "")
        if name not in self.blocked:
            return None
        return ToolMessage(
            content=(
                f"Refused: {name} is a write operation. Agents only propose; the plan goes through "
                "the policy checks and a human approval bound to the payload (PRO-03)."
            ),
            tool_call_id=request.tool_call.get("id") or "",
            name=name,
            status="error",
        )

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        return self._refusal(request) or handler(request)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        return self._refusal(request) or await handler(request)


def agent_limits(
    tool_calls: int = 12, model_calls: int = 8
) -> list[AgentMiddleware[Any, Any, Any]]:
    """Per-run limits (example 42). In langchain 1.x the arguments are run_limit / thread_limit."""
    return [
        ToolCallLimitMiddleware(run_limit=tool_calls, exit_behavior="continue"),
        ModelCallLimitMiddleware(run_limit=model_calls, exit_behavior="end"),
    ]


def quality_middleware(
    on_finding: FindingCallback | None = None,
    *,
    tool_calls: int = 12,
    model_calls: int = 8,
) -> list[AgentMiddleware[Any, Any, Any]]:
    """The stack in onion order: refuse writes first, then scan what the read tools return."""
    return [
        BlockWriteToolsMiddleware(),
        UntrustedToolOutputMiddleware(on_finding),
        *agent_limits(tool_calls, model_calls),
    ]
