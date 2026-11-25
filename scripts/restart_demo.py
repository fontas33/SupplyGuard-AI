"""
Restart demo (EV-0086..0091): kill the app at a step, restart, resume the case. Owner: Workflow.

Each phase is its OWN process; they share only PostgreSQL (checkpoints, Platform's case store)
and Platform's procurement MCP server, which executes every step once (mcp_executions).
Adapted from the warm-up (helpdesk-lite), but it goes through the WorkflowBridge, like the UI.

BEFORE EACH RUN: the MCP really moves the stock (HUB 800 -> 0 after plan 1), so a second run
would be REFUSED by its plan check. Reset the procurement data first:
    uv run python scripts/seed.py --only tables --reset

    uv run python scripts/restart_demo.py --start --kill-at approval_pending
        -> golden incident (EV-0001) up to the approval card, prints the case_id, DIES (kill -9)
    uv run python scripts/restart_demo.py --resume <case_id>
        -> a NEW process: the same card from Postgres (same payload_hash), PM then FC approve,
           executes ONCE, and prints the proof query (one row per step)
    uv run python scripts/restart_demo.py --resume <case_id>
        -> again: nothing waits, still one row per step
    uv run python scripts/restart_demo.py --cleanup     # delete the demo's rows ('demo-...')

Kill points (--kill-at): approval_pending (default), after_graph_query (inside the analysis,
right after the Neo4j query), before_execute (both approved, before the first write),
inside_execute (after the MCP stored the first write, before the checkpoint).

--start uses the real tools and the LLM (extract) once: a small cost. --resume calls NO LLM: a
stand-in model fails loudly if it is ever asked. Needs: docker compose up -d postgres neo4j
mcp-procurement, seeded data (scripts/seed.py). The external-info MCP server is optional:
without it the card says the risk is UNKNOWN. The .env is read only by app.config.

--offline (rehearsal without Azure/Neo4j): fake reads and a fake model, but the SAME Postgres
and the SAME procurement MCP for the writes, and a real kill -9. The tools line says so.

Proof (--resume prints it): SELECT idempotency_key, op FROM mcp_executions WHERE
idempotency_key LIKE '<case_id>:%' -> one row per step, never two.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import uuid
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, NoReturn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from langchain_core.language_models import BaseChatModel  # noqa: E402

from app.adapters.tools import ToolBundle, real_tools  # noqa: E402
from app.config import get_pg_connection, make_checkpointer  # noqa: E402
from app.contracts import (  # noqa: E402
    ActionResult,
    Approval,
    ApprovalDecision,
    BomLine,
    Done,
    GraphTools,
    ProcurementAction,
    Question,
    Retry,
    Role,
    UserContext,
)
from app.fakes import FakeExtractModel, load_users  # noqa: E402
from app.graph.bridge import WorkflowBridge  # noqa: E402
from app.platform.mcp_clients import McpProcurement  # noqa: E402

logger = logging.getLogger(__name__)

PREFIX = "demo-"
# Platform's case store (app/platform/case_store.py): what --cleanup deletes for demo cases.
PLATFORM_TABLES = ("approvals", "approval_cards", "audit_events", "cases")
KILL_POINTS = ("approval_pending", "after_graph_query", "before_execute", "inside_execute")
GOLDEN_TEXT = (  # EV-0001 / golden_scenario.json incoming_message
    "Supplier Atlas Components has announced a 12-day delay for component MC-17. Determine "
    "which customer commitments are at risk, investigate alternative sources, and recommend a "
    "recovery plan. Additional spending must not exceed €75,000. Do not create a purchase "
    "order without approval."
)
STARTER = "u-pm-01"  # opens the case; PM then FC approve


# signal.SIGKILL is "Availability: Unix" (docs.python.org/3.13/library/signal.html): on Windows
# the attribute does not exist. There os.kill with any value other than CTRL_C_EVENT /
# CTRL_BREAK_EVENT "will cause the process to be unconditionally killed by the TerminateProcess
# API, and the exit code will be set to sig" (docs.python.org/3.13/library/os.html, os.kill).
# So 9 is a hard kill on both: SIGKILL on POSIX (returncode -9), TerminateProcess(9) on Windows
# (returncode 9). The installed Python (3.13) ships only the one-line os.kill docstring.
KILL = getattr(signal, "SIGKILL", 9)


def hard_exit() -> NoReturn:
    """A real kill -9 (SIGKILL on POSIX, TerminateProcess on Windows): no cleanup, no checkpoint
    after this point, nothing kept in memory. The shell shows exit 137 (POSIX) or 9 (Windows)."""
    print("[start] *** the app dies here (kill -9) ***", flush=True)
    os.kill(os.getpid(), KILL)
    raise SystemExit(128 + KILL)  # never reached: the kill cannot be caught


def user_with(role: Role) -> UserContext:
    return next(u for u in load_users().values() if u.role is role)


class _KillAfterGraphQuery:
    """GraphTools that dies right after the upstream query (inside investigate)."""

    def __init__(self, inner: GraphTools, die: Callable[[], NoReturn]) -> None:
        self.inner, self.die = inner, die

    def products_using(self, component_id: str) -> list[str]:
        return self.inner.products_using(component_id=component_id)

    def bom_lines(self, component_id: str) -> list[BomLine]:
        return self.inner.bom_lines(component_id=component_id)

    def upstream_of(self, supplier_ids: list[str]) -> dict[str, str | None]:
        self.inner.upstream_of(supplier_ids=supplier_ids)
        self.die()


class _KillInExecute(McpProcurement):
    """Platform's client (same URL, same reads) that dies before the first write, or right
    after the MCP stored it."""

    def __init__(self, inner: McpProcurement, after: bool, die: Callable[[], NoReturn]) -> None:
        super().__init__(inner.mcp.url, timeout=inner.mcp.timeout)
        self.after, self.die = after, die

    def execute(
        self,
        action: ProcurementAction,
        *,
        approval_id: str,
        idempotency_key: str,
        approved_by: list[str],
    ) -> ActionResult:
        if not self.after:
            self.die()
        super().execute(
            action,
            approval_id=approval_id,
            idempotency_key=idempotency_key,
            approved_by=approved_by,
        )
        print(f"[start] wrote {idempotency_key}", flush=True)
        self.die()


class NoLlmOnResume(FakeExtractModel):
    """Resume never reads a new message: a model call there is a bug, so it fails loudly."""

    def _generate(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(
            "The resume process called the LLM. Hint: only --start reads a new message."
        )


def _mcp(tools: ToolBundle) -> McpProcurement:
    procurement = tools.procurement
    if not isinstance(procurement, McpProcurement):
        raise TypeError("the demo needs Platform's McpProcurement (real_tools())")
    return procurement


def with_kill(tools: ToolBundle, kill_at: str, die: Callable[[], NoReturn]) -> ToolBundle:
    if kill_at == "after_graph_query":
        return replace(tools, graph=_KillAfterGraphQuery(tools.graph, die))
    if kill_at in ("before_execute", "inside_execute"):
        killer = _KillInExecute(_mcp(tools), after=kill_at == "inside_execute", die=die)
        return replace(tools, procurement=killer)
    return tools


def show(outcome: Any) -> None:
    if isinstance(outcome, Approval):
        print(
            f"  card {outcome.card.payload_hash[:12]}, EUR {outcome.card.total_cost_eur:,}, "
            f"needs {[r.value for r in outcome.card.required_roles]}, "
            f"approved so far {len(outcome.card.approvals_so_far)}"
        )
        print("  " + outcome.card.preview.replace("\n", "\n  "))
    elif isinstance(outcome, Retry):
        print(
            f"  Retry: card {outcome.card.payload_hash[:12]}, approved by "
            f"{outcome.approved_by}, error={outcome.error!r}"
        )
    elif isinstance(outcome, Done):
        before = sum(r.already_executed for r in outcome.results)
        print(
            f"  Done: {outcome.status}. {outcome.message} "
            f"({before} step(s) had run before the restart: not run again)"
        )
    else:
        print(f"  {outcome!r}")


def decide_as(bridge: WorkflowBridge, case_id: str, card: Approval) -> Any:
    """The next role the card needs approves it."""
    role = card.card.required_roles[len(card.card.approvals_so_far)]
    user = user_with(role)
    decision = ApprovalDecision(
        decision="approve", user_id=user.user_id, role=role, payload_hash=card.card.payload_hash
    )
    print(f"[{case_id}] {user.user_id} ({role.value}) approves")
    return bridge.decide(user, case_id, decision)


def start(
    kill_at: str = "approval_pending",
    *,
    case_id: str | None = None,
    tools: ToolBundle | None = None,
    model: BaseChatModel | None = None,
    die: Callable[[], NoReturn] = hard_exit,
) -> NoReturn:
    """Phase 1: the golden incident up to the kill point, then the process dies."""
    case_id = case_id or f"{PREFIX}{uuid.uuid4().hex[:8]}"
    print(f"[start] case_id={case_id} (kill at {kill_at})", flush=True)
    print(f"[start] next: uv run python scripts/restart_demo.py --resume {case_id}", flush=True)
    bundle = with_kill(tools or real_tools(), kill_at, die)
    bridge = WorkflowBridge.real(tools=bundle, model=model, checkpointer=make_checkpointer())
    pm = load_users()[STARTER]
    outcome = bridge.start(pm, case_id, GOLDEN_TEXT)
    if isinstance(outcome, Question):  # "Atlas" can be two suppliers: the golden one is S001
        print(f"[start] the graph asks: {outcome.clarification.question}; answering S001")
        outcome = bridge.answer(pm, case_id, {"supplier_id": "S001"})
    if not isinstance(outcome, Approval):
        raise SystemExit(f"[start] no approval card for {case_id}: {outcome!r}")
    show(outcome)
    if kill_at in ("before_execute", "inside_execute"):
        outcome = decide_as(bridge, case_id, outcome)
        decide_as(bridge, case_id, outcome)  # the FC approval runs execute: the app dies there
    die()


def proof(case_id: str) -> list[str]:
    """What the procurement MCP executed for this case: one row per step, never two."""
    with get_pg_connection() as conn:
        rows = conn.execute(
            "SELECT idempotency_key, op FROM mcp_executions"
            " WHERE idempotency_key LIKE %s ORDER BY idempotency_key",
            (f"{case_id}:%",),
        ).fetchall()
    print(f"[proof] executed for {case_id}: {len(rows)} row(s)")
    for key, op in rows:
        print(f"  {key}  {op}")
    print(f"[proof] approvals recorded: {approvals_recorded(case_id)}")
    return [str(r[0]) for r in rows]


def approvals_recorded(case_id: str) -> list[str]:
    """Who answered the case's cards, in order (Platform's approvals table, one row per user
    and card: a double click is one row)."""
    with get_pg_connection() as conn:
        rows = conn.execute(
            "SELECT user_id FROM approvals WHERE case_id = %s ORDER BY id", (case_id,)
        ).fetchall()
    return [str(r[0]) for r in rows]


def resume(case_id: str, *, tools: ToolBundle | None = None) -> Any:
    """Phase 2, a NEW process: what does the case wait for? Card -> approve, Retry -> retry."""
    saver = make_checkpointer()
    try:
        return _resume(case_id, tools or real_tools(), saver)
    finally:
        saver.conn.close()


def _resume(case_id: str, tools: ToolBundle, saver: Any) -> Any:
    bridge = WorkflowBridge.real(
        tools=tools, model=NoLlmOnResume(messages=iter(())), checkpointer=saver
    )
    pm = load_users()[STARTER]
    pending = bridge.get_pending(pm, case_id)  # a run cut before approval is finished here
    print(f"[resume] {case_id} waits for: {type(pending).__name__ if pending else 'nothing'}")
    outcome: Any = pending
    if pending is None:
        print("[resume] nothing waits: already finished. Nothing is executed again.")
    while isinstance(outcome, Approval):
        show(outcome)
        outcome = decide_as(bridge, case_id, outcome)
    if isinstance(outcome, Retry):
        show(outcome)
        print("[resume] the app died during execution: retry with the SAME keys")
        outcome = bridge.retry(pm, case_id)
    if outcome is not None:
        show(outcome)
    proof(case_id)
    return outcome


def cleanup(prefix: str = PREFIX) -> None:
    """Delete only the demo's rows: checkpoints and Platform's case store of 'demo-...'.

    The MCP's own log (mcp_executions) stays: it is the procurement system's history, and the
    stock it moved is reset with scripts/seed.py --only tables --reset, not here."""
    with get_pg_connection() as conn:
        threads = [
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT thread_id FROM checkpoints WHERE thread_id LIKE %s",
                (f"{prefix}%",),
            ).fetchall()
        ]
        for table in PLATFORM_TABLES:  # only the demo's rows of Platform's case store
            conn.execute(f"DELETE FROM {table} WHERE case_id LIKE %s", (f"{prefix}%",))
    saver = make_checkpointer()
    try:
        for thread_id in threads:
            saver.delete_thread(thread_id)
    finally:
        saver.conn.close()
    print(f"[cleanup] {len(threads)} demo case(s) deleted")


def offline_tools() -> ToolBundle:
    """Rehearsal tools: fake reads except procurement; the REAL procurement MCP and case store
    (they must survive the restart)."""
    from app.adapters.tools import ALL_PARTS, fake_tools
    from app.platform.case_store import PostgresCaseStore

    return replace(
        fake_tools(),
        procurement=McpProcurement(),
        store=PostgresCaseStore(),
        simulated=ALL_PARTS - {"procurement.reads", "procurement.execute", "store"},
    )


def offline_model() -> BaseChatModel:
    from app.fakes import fake_extract_model

    return fake_extract_model(
        kind="new_incident", supplier_text="Atlas Components", component_id="MC-17", delay_days=12
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Restart demo (see the module docstring).")
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--start", action="store_true", help="golden incident, then die")
    phase.add_argument("--resume", metavar="CASE_ID", help="a new process resumes this case")
    phase.add_argument("--cleanup", action="store_true", help="delete the demo's rows")
    parser.add_argument("--kill-at", choices=KILL_POINTS, default="approval_pending")
    parser.add_argument("--offline", action="store_true", help="rehearsal: fake reads and model")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")
    if args.start:
        if args.offline:
            start(args.kill_at, tools=offline_tools(), model=offline_model())
        start(args.kill_at)
    elif args.resume:
        resume(args.resume, tools=offline_tools() if args.offline else None)
    else:
        cleanup()


if __name__ == "__main__":
    main()
