"""Smoke run of the REAL LLM (intake + evidence agents) up to the card. Not a test: run by hand.

    docker compose up -d            # Postgres, Neo4j, MCP servers (real tools)
    uv run python -m scripts.smoke_llm                 # EV-0001 (golden) + EV-0072 (injection)
    uv run python -m scripts.smoke_llm EV-0100         # any eval ids

What is real: get_chat_model() (Azure, from .env) for intake AND the agents, real_tools().
What is not: the checkpointer is in memory (no thread left behind). The CaseStore is the real
Postgres one: each run adds a case row "smoke-..." and its audit lines (no purchase order).
It stops at the card (rule 58): nothing is approved, nothing is executed.

Prints ONLY ids, numbers and endings: never the message, a document's text or the environment.
LangSmith tracing is OFF inside this script (S4 step 5, choice A), whatever .env says: Quality's
redacting client is not wired yet, and a trace would upload document text as it is.
"""

from __future__ import annotations

import os

# Before ANY app import: config's load_dotenv() does not override what is already set.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

import json  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
import uuid  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402

from app.contracts import Approval, UserContext  # noqa: E402
from app.graph.agent_evidence import NODE  # noqa: E402
from app.graph.bridge import WorkflowBridge  # noqa: E402

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
EVAL_CASES = ROOT / "support-data" / "evaluation" / "eval_cases.jsonl"
DEFAULT_CASES = ("EV-0001", "EV-0072")
STARTER = "u-pm-01"
PREFIX = "smoke-"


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


def eval_message(eval_id: str, path: Path = EVAL_CASES) -> str:
    """The message of one eval case (read here, never printed)."""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and (row := json.loads(line))["id"] == eval_id:
            message: str = row["message"]
            return message
    raise ValueError(f"unknown eval id {eval_id!r}. Hint: see {path.name}, e.g. EV-0001")


def smoke_case(bridge: WorkflowBridge, user: UserContext, eval_id: str) -> SmokeRow:
    case_id = f"{PREFIX}{uuid.uuid4().hex[:8]}"
    outcome = bridge.start(user, case_id, eval_message(eval_id))
    values = bridge.graph.get_state({"configurable": {"thread_id": case_id}}).values
    agent = next((s.summary for s in values.get("trace", []) if s.node == NODE), None)
    findings = sorted({f.source_id for f in values.get("security_findings", [])})
    if not isinstance(outcome, Approval):
        status = getattr(outcome, "status", None)
        kind = outcome.kind + (f":{status}" if status else "")
        return SmokeRow(eval_id, case_id, kind, finding_sources=findings, agent=agent)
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
    )


def format_row(row: SmokeRow) -> str:
    lines = [
        f"{row.eval_id} ({row.case_id}): {row.outcome}",
        f"  card {row.payload_hash}  total EUR {row.total_eur}  uncovered {row.uncovered_units}",
        f"  evidence ({len(row.evidence_ids)}): {', '.join(row.evidence_ids)}",
        f"  findings: {', '.join(row.finding_sources) or '-'}",
        f"  agent: {row.agent or '-'}",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    from langgraph.checkpoint.memory import InMemorySaver

    from app.config import checkpoint_serializer
    from app.fakes import load_users

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")
    ids = list(argv if argv is not None else sys.argv[1:]) or list(DEFAULT_CASES)
    bridge = WorkflowBridge.real(checkpointer=InMemorySaver(serde=checkpoint_serializer()))
    user = load_users()[STARTER]
    for eval_id in ids:
        print(format_row(smoke_case(bridge, user, eval_id)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
