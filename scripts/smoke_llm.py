"""Smoke run of the REAL LLM (intake + evidence agents) up to the card. Not a test: run by hand.

    docker compose up -d            # Postgres, Neo4j, MCP servers (real tools)
    uv run python -m scripts.smoke_llm                 # EV-0001 (golden) + EV-0072 (injection)
    uv run python -m scripts.smoke_llm EV-0100         # any eval ids

Each case runs TWICE on the same real tools: with the evidence agent and without it. Per case it
prints the ending, the agent's status (ok / unavailable: <Type>), the model and tool calls of
each agent (main and subagents, to compare with their limits), the seconds of each run, and the
payload_hash of both cards, which must be the same (the agent never changes the numbers).

What is real: get_chat_model() (Azure, from .env) for intake AND the agents, real_tools().
What is not: the checkpointer is in memory (no thread left behind) and the CaseStore is a
FakeCaseStore (review #22, point 2, choice A): no "smoke-..." row in Platform's cases,
audit_events or approval_cards, so the demo's case list stays clean. It stops at the card
(rule 58): nothing is approved, nothing is executed, so the procurement MCP never needs a stored
card.

Prints ONLY ids, numbers and endings: never the message, a document's text or the environment.
LangSmith tracing is OFF inside this script (S4 step 5, choice A), whatever .env says, and the
bridge turns it off for every graph run too (review S4, point 1, choice B): Quality's
redact_trace does not hide text inside Pydantic objects yet.
"""

from __future__ import annotations

import os

# Before ANY app import: config's load_dotenv() does not override what is already set.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

import json  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import uuid  # noqa: E402
from collections import Counter  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from dataclasses import dataclass, field, replace  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402
from uuid import UUID  # noqa: E402

from langchain_core.callbacks import BaseCallbackHandler  # noqa: E402
from langchain_core.language_models import BaseChatModel  # noqa: E402
from langchain_core.outputs import LLMResult  # noqa: E402

from app.adapters.tools import ToolBundle  # noqa: E402
from app.agents.contracts import ContractTerms  # noqa: E402
from app.agents.evidence import EvidenceBrief  # noqa: E402
from app.contracts import Approval, ProcurementAction, UserContext, payload_hash  # noqa: E402
from app.fakes import FakeCaseStore  # noqa: E402
from app.graph.agent_evidence import NODE  # noqa: E402
from app.graph.bridge import WorkflowBridge  # noqa: E402

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
EVAL_CASES = ROOT / "support-data" / "evaluation" / "eval_cases.jsonl"
DEFAULT_CASES = ("EV-0001", "EV-0072")
STARTER = "u-pm-01"
PREFIX = "smoke-"
# Structured-output "tools": the model's final answer, not a tool the agent runs.
ANSWER_TOOLS = frozenset({EvidenceBrief.__name__, ContractTerms.__name__})


class CallCounter(BaseCallbackHandler):
    """Model and tool calls per agent (lc_agent_name: investigate_evidence, contracts,
    general-purpose). Attached ONLY to the agents' model, so intake's calls are not counted."""

    def __init__(self) -> None:
        self.model: Counter[str] = Counter()
        self.tools: Counter[str] = Counter()
        self.tasks = 0  # subagent calls of the main agent ("task")
        self._agents: dict[UUID, str] = {}

    def reset(self) -> None:
        self.model.clear()
        self.tools.clear()
        self.tasks = 0
        self._agents.clear()

    @staticmethod
    def _agent(metadata: dict[str, Any] | None) -> str:
        return str((metadata or {}).get("lc_agent_name") or "?")

    def on_chat_model_start(
        self, serialized: dict[str, Any], messages: Any, *, run_id: UUID, **kwargs: Any
    ) -> None:
        agent = self._agent(kwargs.get("metadata"))
        self.model[agent] += 1
        self._agents[run_id] = agent  # on_llm_end of the same call has the same run_id

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        agent = self._agents.pop(run_id, "?")
        for generation in (g for gens in response.generations for g in gens):
            for call in getattr(getattr(generation, "message", None), "tool_calls", None) or []:
                if call["name"] in ANSWER_TOOLS:
                    continue
                self.tools[agent] += 1
                self.tasks += call["name"] == "task"

    def line(self) -> str:
        if not self.model:
            return "-"
        parts = [f"{a} {self.model[a]} model / {self.tools[a]} tool" for a in self.model]
        return "; ".join(parts) + f" (task {self.tasks})"


def counted(model: BaseChatModel, counter: CallCounter) -> BaseChatModel:
    """A copy of the model that reports its calls to counter (callbacks on the model itself)."""
    return model.model_copy(update={"callbacks": [counter]})


@dataclass(frozen=True)
class SmokeRow:
    """One eval case up to its card: ids, numbers and endings only."""

    eval_id: str
    case_id: str
    outcome: str  # question / approval / done:<status>
    payload_hash: str | None = None
    total_eur: str | None = None
    uncovered_units: int | None = None
    evidence_ids: list[str] = field(default_factory=list)
    finding_sources: list[str] = field(default_factory=list)
    agent: str | None = None  # the node's first trace line (written by code)
    seconds: float = 0.0
    actions: list[ProcurementAction] = field(default_factory=list)


@dataclass(frozen=True)
class SmokeResult:
    """One eval case with the agent and without it."""

    on: SmokeRow
    off: SmokeRow
    calls: str = "-"

    def off_hash(self) -> str | None:
        """The card without the agent, hashed for the case_id of the run WITH it. The case_id
        is inside the hash (RT-05) and the two runs are two cases, so this compares what the
        hash protects: the same actions give the same hash."""
        if not self.off.actions:
            return None
        return payload_hash(case_id=self.on.case_id, actions=self.off.actions)[:12]


def eval_message(eval_id: str, path: Path = EVAL_CASES) -> str:
    """The message of one eval case (read here, never printed)."""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and (row := json.loads(line))["id"] == eval_id:
            message: str = row["message"]
            return message
    raise ValueError(f"unknown eval id {eval_id!r}. Hint: see {path.name}, e.g. EV-0001")


def smoke_case(bridge: WorkflowBridge, user: UserContext, eval_id: str) -> SmokeRow:
    case_id = f"{PREFIX}{uuid.uuid4().hex[:8]}"
    began = time.monotonic()
    outcome = bridge.start(user, case_id, eval_message(eval_id))
    seconds = round(time.monotonic() - began, 1)
    values = bridge.graph.get_state({"configurable": {"thread_id": case_id}}).values
    agent = next((s.summary for s in values.get("trace", []) if s.node == NODE), None)
    findings = sorted({f.source_id for f in values.get("security_findings", [])})
    if not isinstance(outcome, Approval):
        status = getattr(outcome, "status", None)
        kind = outcome.kind + (f":{status}" if status else "")
        return SmokeRow(
            eval_id, case_id, kind, finding_sources=findings, agent=agent, seconds=seconds
        )
    card = outcome.card
    return SmokeRow(
        eval_id=eval_id,
        case_id=case_id,
        outcome="approval",
        payload_hash=card.payload_hash[:12],
        total_eur=str(card.total_cost_eur),
        uncovered_units=outcome.option.uncovered_units,
        evidence_ids=list(card.evidence_ids),
        finding_sources=findings,
        agent=agent,
        seconds=seconds,
        actions=list(card.actions),
    )


def agent_status(summary: str | None) -> str:
    """ok / unavailable: <Type> / skipped, from the node's trace line (written by code)."""
    if summary is None:
        return "not run"
    if summary.startswith("Evidence agent:"):
        return "ok"
    marker = "unavailable: "
    if marker in summary:
        return "unavailable: " + summary.split(marker, 1)[1].split(",", 1)[0]
    return summary


def compare_case(
    on: WorkflowBridge,
    off: WorkflowBridge,
    user: UserContext,
    eval_id: str,
    counter: CallCounter,
) -> SmokeResult:
    """The same case with the agent (calls counted) and without it."""
    counter.reset()
    with_agent = smoke_case(on, user, eval_id)
    calls = counter.line()
    return SmokeResult(on=with_agent, off=smoke_case(off, user, eval_id), calls=calls)


def format_row(row: SmokeRow) -> str:
    lines = [
        f"{row.eval_id} ({row.case_id}): {row.outcome}",
        f"  card {row.payload_hash}  total EUR {row.total_eur}  uncovered {row.uncovered_units}",
        f"  evidence ({len(row.evidence_ids)}): {', '.join(row.evidence_ids)}",
        f"  findings: {', '.join(row.finding_sources) or '-'}",
        f"  agent: {row.agent or '-'}",
    ]
    return "\n".join(lines)


def format_result(result: SmokeResult) -> str:
    on, off = result.on, result.off
    off_hash = result.off_hash()
    same = "same" if on.payload_hash and on.payload_hash == off_hash else "DIFFERENT"
    lines = [
        f"{on.eval_id}: ending {on.outcome} (without agent: {off.outcome})",
        f"  agent: {agent_status(on.agent)}",
        f"  calls: {result.calls}",
        f"  seconds: with agent {on.seconds}, without agent {off.seconds}",
        f"  hash ({on.case_id}): with agent {on.payload_hash}, without agent {off_hash} ({same})",
        format_row(on),
    ]
    return "\n".join(lines)


STORE_LINE = "case store: FakeCaseStore (in memory): nothing written to the database's cases"


def smoke_tools(tools: ToolBundle) -> ToolBundle:
    """The real tools, but cases, cards and audit lines go to a FakeCaseStore (in memory)."""
    return replace(tools, store=FakeCaseStore(), simulated=tools.simulated | {"store"})


def main(argv: Sequence[str] | None = None) -> int:
    from langgraph.checkpoint.memory import InMemorySaver

    from app.config import checkpoint_serializer
    from app.fakes import load_users

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")
    from app.adapters.tools import real_tools
    from app.config import get_chat_model

    ids = list(argv if argv is not None else sys.argv[1:]) or list(DEFAULT_CASES)
    tools = smoke_tools(real_tools())
    print(STORE_LINE, flush=True)
    counter = CallCounter()
    model = get_chat_model()

    def bridge(agent_model: BaseChatModel | None) -> WorkflowBridge:
        saver = InMemorySaver(serde=checkpoint_serializer())
        return WorkflowBridge.real(
            tools=tools, model=model, checkpointer=saver, agent_model=agent_model
        )

    on = bridge(counted(get_chat_model(), counter))
    off = bridge(None)  # a caller's model and no agent_model = agent OFF
    user = load_users()[STARTER]
    for eval_id in ids:
        print(format_result(compare_case(on, off, user, eval_id, counter)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
