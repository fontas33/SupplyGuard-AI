"""DEMO.md and docs/numbers.md say only what the code does (rule 106): if the code changes, this
test breaks, not the demo or a slide. The phrases are the eval dataset's, the card numbers come
from a run on the fakes (the same CSVs as the seeded database), the agent limits from the
constants, and every command names something that exists.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from markers import needs_support_data

from app.adapters.tools import fake_tools
from app.agents import contracts as contract_agent
from app.agents import evidence as evidence_agent
from app.config import checkpoint_serializer
from app.contracts import Approval
from app.fakes import fake_extract_model, load_users
from app.graph.bridge import WorkflowBridge
from app.graph.draw_graph import mermaid
from app.graph.eval_adapter import case_output
from app.graph.follow_up_cli import PHRASES
from app.graph.kill_points import KILL_POINTS
from evals.dataset import load_cases
from scripts.seed import STEPS

pytestmark = needs_support_data

ROOT = Path(__file__).resolve().parents[2]
DEMO = (ROOT / "DEMO.md").read_text(encoding="utf-8")
NUMBERS = (ROOT / "docs" / "numbers.md").read_text(encoding="utf-8")
GOLDEN = {
    "kind": "new_incident",
    "supplier_text": "Atlas Components",
    "component_id": "MC-17",
    "delay_days": 12,
}
PM = load_users()["u-pm-01"]


def blocks(lang: str) -> list[str]:
    return [b.strip() for b in re.findall(rf"```{lang}\n(.*?)```", DEMO, re.S)]


@pytest.fixture(scope="module")
def card() -> tuple[WorkflowBridge, Approval]:
    bridge = WorkflowBridge.real(
        tools=fake_tools(),
        model=fake_extract_model(**GOLDEN),
        checkpointer=InMemorySaver(serde=checkpoint_serializer()),
    )
    outcome = bridge.start(PM, "C-DEMO", "golden")
    assert isinstance(outcome, Approval)
    return bridge, outcome


# --- the phrases -----------------------------------------------------------------------------


def test_every_chat_phrase_is_an_eval_phrase() -> None:
    """What we type in the chat is word for word a case of the dataset (EV-0001, EV-0072)."""
    dataset = {c.id: c.message for c in load_cases()}
    typed = blocks("text")
    assert typed == [dataset["EV-0001"], dataset["EV-0072"]]


def test_the_follow_up_commands_use_the_four_exact_phrases() -> None:
    quoted = re.findall(r'follow_up_cli [^"\n]*"([^"]+)"', DEMO)
    assert quoted == list(PHRASES)


# --- the card --------------------------------------------------------------------------------


def test_the_card_numbers_are_the_code_numbers(card: tuple[WorkflowBridge, Approval]) -> None:
    _, approval = card
    total = approval.card.total_cost_eur
    assert f"EUR {total:,.0f}" in DEMO
    assert f"EUR {approval.card.spending_cap_eur:,.0f}" in DEMO
    assert f"**{approval.option.uncovered_units} units uncovered**" in DEMO
    assert f"**{len(approval.card.actions)} ενέργειες**" in DEMO
    assert f"**{len(approval.impact.at_risk_order_ids)} orders at risk**" in DEMO
    assert [r.value for r in approval.card.required_roles] == [
        "procurement_manager",
        "finance_controller",
    ]
    assert "εγκρίνουν **PM και μετά FC**" in DEMO


def test_the_card_actions_are_the_ones_listed(card: tuple[WorkflowBridge, Approval]) -> None:
    preview = card[1].card.preview
    for shown in (
        "transfer 350 MC-17 W-HUB -> W-KAT",
        "transfer 450 MC-17 W-HUB -> W-LYO",
        "expedite PO-2026-9002 by 7 days at 6.00% fee",
        "new PO S004: 3,000 MC-17",
    ):
        assert shown in preview
    assert "W-HUB → W-KAT" in DEMO and "PO-2026-9002 κατά 7 ημέρες (fee 6%)" in DEMO


def test_the_rejections_are_the_ones_listed(card: tuple[WorkflowBridge, Approval]) -> None:
    bridge, _ = card
    out = case_output(bridge, PM, "EV-0001", "C-DEMO", card[1])
    for supplier, codes in (
        ("S002", ("arrives_in_time", "single_source_capacity")),
        ("S003", ("certification_valid",)),
        ("S005", ("shared_upstream",)),
    ):
        assert set(codes) <= out.reasons_for(supplier)
        assert f"{supplier}: {', '.join(codes)}" in DEMO
    assert any(f.source_id == "DOC-NOT-HELIOS-PRICE" for f in out.security_findings)


# --- the commands ----------------------------------------------------------------------------


def test_every_script_and_module_exists() -> None:
    for script in set(re.findall(r"python (scripts/[\w/]+\.py)", DEMO)):
        assert (ROOT / script).is_file(), script
    for module in set(re.findall(r"python -m (app\.[\w.]+)", DEMO)):
        assert (ROOT / (module.replace(".", "/") + ".py")).is_file(), module


def test_every_option_value_exists() -> None:
    assert set(re.findall(r"--kill-at (\w+)", DEMO)) <= set(KILL_POINTS)
    assert set(re.findall(r"--only (\w+)", DEMO)) <= set(STEPS)


def test_after_every_eval_run_the_tables_are_reset() -> None:
    """Review #27: the eval leaves cases behind (the before_execute Retries), so 'Before' says to
    reset the tables after every eval run, and §3 points there."""
    before = DEMO.split("## 1.")[1].split("## 2.")[0]
    after_eval = before.split("Μετά από κάθε eval run")[1]
    assert "scripts/seed.py --only tables --reset" in after_eval
    assert "cleanup(prefix='eval-')" in before
    assert "reset και cleanup (§1)" in DEMO.split("## 3.")[1]


def test_azure_down_in_the_chat_continues_the_same_case() -> None:
    """The chat sends the same message again on the cut case's case_id (app/ui/main.py,
    start_case), so pressing again continues it; another message opens a new case and leaves
    the cut one behind. The row says so, that the tables reset keeps it (it rebuilds only the
    CSV tables), and how to delete it (cleanup by its id, test_model_errors.py)."""
    row = next(line for line in DEMO.splitlines() if "did not answer" in line)
    assert "το ίδιο μήνυμα ξανά συνεχίζει την ίδια υπόθεση (ίδιο case_id)" in row
    assert "Ένα άλλο μήνυμα ανοίγει νέα" in row
    assert "**δεν** τη σβήνει" in row
    assert "cleanup(prefix='<case_id>')" in row


def test_no_secret_values() -> None:
    """Names only: no password, key or token value in the runbook."""
    assert not re.search(r"(?i)(password|api_key|secret|token)\s*[=:]\s*\S", DEMO)


# --- docs/numbers.md and the final graph -----------------------------------------------------


def test_the_slide_numbers_are_the_code_numbers(card: tuple[WorkflowBridge, Approval]) -> None:
    _, approval = card
    impact = approval.impact
    assert f"**EUR {approval.card.total_cost_eur:,.0f}**" in NUMBERS
    assert f"**{len(approval.card.actions)}**: 2 transfers" in NUMBERS
    assert f"**{approval.option.uncovered_units} units**" in NUMBERS
    assert f"**{len(approval.card.required_roles)}**: PM και μετά FC" in NUMBERS
    assert f"**{len(impact.at_risk_order_ids)}**, με revenue" in NUMBERS
    assert f"usable **{impact.usable:,}** από **{impact.on_hand:,}**" in NUMBERS
    assert f"({impact.reserved:,} reserved, {impact.quarantined} quarantined)" in NUMBERS
    assert (
        f"μέρα **{impact.first_stockout_day}**, έλλειμμα **{impact.uncovered_units:,}**" in NUMBERS
    )


def test_the_agent_limits_are_the_code_limits() -> None:
    main_model, sub_model = evidence_agent.MAIN_MODEL_CALLS, contract_agent.CONTRACT_MODEL_CALLS
    assert f"| Κλήσεις μοντέλου | **{main_model}** | **{sub_model}** |" in NUMBERS
    assert (
        f"| Κλήσεις tools | **{evidence_agent.MAIN_TOOL_CALLS}** | "
        f"**{contract_agent.CONTRACT_TOOL_CALLS}** |" in NUMBERS
    )
    tasks = evidence_agent.MAIN_TASK_CALLS
    assert f"| Subagent runs (`task`) | **{tasks}** |" in NUMBERS
    worst = tasks * evidence_agent.SUBAGENT_MODEL_CALLS + main_model
    assert (
        f"**{worst}** ({tasks} × {evidence_agent.SUBAGENT_MODEL_CALLS} + {main_model})" in NUMBERS
    )


def test_08_final_is_the_graph_of_the_code() -> None:
    """The slide's graph is the compiled graph as it is now (draw_mermaid, offline)."""
    saved = (ROOT / "docs" / "graph" / "08-final.mmd").read_text(encoding="utf-8")
    assert saved == mermaid()
