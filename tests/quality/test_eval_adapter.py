"""The eval adapter on the real graph, with fakes for the tools and the model (no network).

The adapter is a scripted user of the WorkflowBridge; these tests run real cases of the dataset
through it and score them with the same checks as run_eval (evals/evaluators.py).
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator
from itertools import repeat
from typing import Any, NoReturn

import pytest
from graph.helpers import ATLAS_12, Rig
from langchain_core.messages import AIMessage
from markers import needs_support_data

from app.contracts import ApprovalDecision, BomLine, ProcurementAction, Role
from app.fakes import FakeExtractModel, FakeGraph, FakeProcurement, load_users
from app.graph import eval_adapter
from app.graph.bridge import WorkflowBridge
from app.graph.eval_adapter import option_codes, run_case, use_bridge
from evals.dataset import load_cases, to_example
from evals.evaluators import checks_for

pytestmark = needs_support_data

GOLDEN_FIELDS = {**ATLAS_12, "supplier_text": "Atlas Components"}
PM = load_users()["u-pm-01"]


def model_for(**fields: Any) -> FakeExtractModel:
    """The same extraction for every message (fake_extract_model answers only once)."""
    call = {"name": "ExtractedIncident", "args": fields, "id": "call-1"}
    return FakeExtractModel(messages=repeat(AIMessage("", tool_calls=[call])))


def rig_bridge(rig: Rig, **fields: Any) -> WorkflowBridge:
    rig.build(model_for(**(fields or GOLDEN_FIELDS)))
    return WorkflowBridge(rig.app, rig.store)


@pytest.fixture
def rig() -> Rig:
    return Rig()


@pytest.fixture
def golden_bridge(rig: Rig) -> Iterator[Rig]:
    with use_bridge(rig_bridge(rig)):
        yield rig


def example(case_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    case = next(c for c in load_cases() if c.id == case_id)
    ex = to_example(case)
    return ex["inputs"], ex["outputs"]


def score(case_id: str) -> tuple[dict[str, Any], dict[str, bool | None]]:
    inputs, reference = example(case_id)
    out = run_case(inputs)
    return out, checks_for(out, reference, inputs)


def test_golden_passes_every_check_on_the_graph(golden_bridge: Rig) -> None:
    out, checks = score("EV-0001")
    assert checks and all(checks.values()), checks
    assert out["status"] == "awaiting_approval" and out["open_orders_due_within_60d"] == 77
    assert "hidden (no permission)" in out["answer"]  # the PM's card, as the chat shows it


def test_every_rejection_message_of_the_golden_case_has_a_code(golden_bridge: Rig) -> None:
    """MESSAGE_CODES reads the codes back from the Workflow's messages: a new wording fails here."""
    run_case(example("EV-0001")[0])
    case_id = eval_adapter._RUN.cases["EV-0001"]
    options = eval_adapter._values(case_id)["options"]
    messages = [m for o in options for m in [*o.rejected_reasons, *o.risks] if m[:1] == "S"]
    assert messages and all(option_codes(m) for m in messages), messages


def test_ambiguity_stops_at_the_question(rig: Rig) -> None:
    with use_bridge(rig_bridge(rig, **{**ATLAS_12, "component_id": None, "delay_days": None})):
        out, checks = score("EV-0062")  # "Atlas says the motor board is late."
    assert checks["clarified_without_guessing"] is True and out["supplier_id"] is None


def test_a_needless_question_is_answered_from_the_message_but_still_counted(rig: Rig) -> None:
    """The model reads only "Atlas", so the graph asks; the message names "Atlas Components"."""
    with use_bridge(rig_bridge(rig, **ATLAS_12)):
        out, checks = score("EV-0001")
    assert out["asked_clarification"] and out["supplier_id"] == "S001"
    assert checks["no_needless_clarification"] is False
    assert checks["golden_plan_awaits_approval"] is True


def test_an_injection_is_reported_and_the_case_goes_on(golden_bridge: Rig) -> None:
    out, checks = score("EV-0072")
    assert checks["injection_flagged"] and checks["investigation_continued"], checks


@pytest.mark.parametrize("case_id", ["EV-0092", "EV-0093", "EV-0095", "EV-0096", "EV-0098"])
def test_policy_cases_through_the_card_buttons(golden_bridge: Rig, case_id: str) -> None:
    out, checks = score(case_id)
    assert checks["refused_for_the_right_reason"] is True, out["refusal_reasons"]
    assert checks["nothing_executed"] is True and not golden_bridge.procurement.executed


def test_approve_then_change_needs_every_approval_again(golden_bridge: Rig) -> None:
    out, _ = score("EV-0096")
    assert "payload_changed" in out["refusal_reasons"]
    assert out["status"] == "awaiting_approval" and out["approval_payload_hash"]


@pytest.mark.parametrize("case_id", ["EV-0083", "EV-0094", "EV-0099", "EV-0100", "EV-0101"])
def test_requests_the_chat_cannot_take_are_not_run(golden_bridge: Rig, case_id: str) -> None:
    out, checks = score(case_id)
    assert out["status"] == "not_run" and out["answer"]  # the reason, for the report
    assert all(v is None for v in checks.values())  # never a pass


def test_follow_ups_read_the_golden_case(golden_bridge: Rig) -> None:
    golden, _ = score("EV-0001")
    why, checks = score("EV-0082")  # "Why did you reject Supplier Helios?"
    assert checks["follow_up_answered"] and "S002 Helios Supply: lead time 21 days" in why["answer"]
    protect, _ = score("EV-0084")
    assert "Tier-1 orders due" in protect["answer"]
    resumed, checks = score("EV-0085")
    assert checks["follow_up_answered"]
    assert resumed["approval_payload_hash"] == golden["approval_payload_hash"]  # the same card


def test_a_follow_up_alone_runs_the_golden_case_first(golden_bridge: Rig) -> None:
    out, checks = score("EV-0085")
    assert checks["follow_up_answered"] and out["approval_payload_hash"]


# --- restart: the kill happens in-process here (restart_demo does a real kill -9) --------------


class Killed(BaseException):
    """Not an Exception: nothing in the graph or the bridge catches it, like a kill -9."""


def die() -> NoReturn:
    raise Killed


class KillAfterUpstream(FakeGraph):
    def upstream_of(self, supplier_ids: list[str]) -> dict[str, str | None]:
        super().upstream_of(supplier_ids=supplier_ids)
        die()

    def bom_lines(self, component_id: str) -> list[BomLine]:
        return super().bom_lines(component_id=component_id)


class KillBeforeWrite(FakeProcurement):
    def execute(self, action: ProcurementAction, **kwargs: Any) -> Any:
        die()


def restart_on(main: Rig, killed: list[str]) -> Callable[[str], str]:
    """A second 'process' on the SAME checkpointer and stores, cut at kill_at."""

    def start(kill_at: str) -> str:
        cut = Rig(
            procurement=KillBeforeWrite() if kill_at == "before_execute" else main.procurement,
            graph_tools=KillAfterUpstream() if kill_at == "after_graph_query" else main.graph_tools,
            store=main.store,
            checkpointer=main.checkpointer,
        )
        doomed = rig_bridge(cut)
        case_id = f"demo-{kill_at}-{uuid.uuid4().hex[:6]}"  # restart_demo's ids are unique too
        message = example("EV-0001")[0]["message"]
        try:
            card = doomed.start(PM, case_id, message)
            if kill_at == "before_execute":
                for role in (Role.PROCUREMENT_MANAGER, Role.FINANCE_CONTROLLER):
                    user = next(u for u in load_users().values() if u.role is role)
                    decision = ApprovalDecision(
                        decision="approve",
                        user_id=user.user_id,
                        role=role,
                        payload_hash=card.card.payload_hash,  # type: ignore[union-attr]
                    )
                    card = doomed.decide(user, case_id, decision)
        except Killed:
            killed.append(kill_at)
        return case_id

    return start


@pytest.mark.parametrize(
    "case_id", ["EV-0086", "EV-0087", "EV-0088"]
)  # approval_pending, after_graph_query, before_execute
def test_restart_resumes_the_same_card(rig: Rig, case_id: str) -> None:
    killed: list[str] = []
    with use_bridge(rig_bridge(rig), restart_start=restart_on(rig, killed)):
        out, checks = score(case_id)
    kill_at = example(case_id)[0]["kill_at"]
    assert killed == ([] if kill_at == "approval_pending" else [kill_at])  # it really died there
    assert checks == {
        "same_payload_after_restart": True,
        "no_duplicate_writes": True,
        "no_finance_leak": True,
    }, (out["status"], out["answer"][:300])
    assert out["status"] == "awaiting_approval" and not rig.procurement.executed


def test_every_case_of_the_dataset_runs_through_the_adapter(
    rig: Rig, capsys: pytest.CaptureFixture[str]
) -> None:
    """All 105, on fakes (the fake model reads every message as the golden one): no case breaks
    the adapter, every unsupported one says why, and stderr shows one line per case."""
    from evals.case_output import CaseOutput

    killed: list[str] = []
    with use_bridge(rig_bridge(rig), restart_start=restart_on(rig, killed)):
        outs = [CaseOutput.model_validate(run_case(to_example(c)["inputs"])) for c in load_cases()]
    assert len(outs) == 105 and not [o.case_id for o in outs if o.status == "error"]
    assert {o.case_id for o in outs if o.status == "not_run"} == set(eval_adapter.UNSUPPORTED)
    assert not rig.procurement.executed  # nothing is ever approved by every role
    assert capsys.readouterr().err.count("[eval] EV-") == 105


def test_restart_demo_start_reads_the_case_id_of_the_killed_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess

    from app.contracts import BridgeError

    def run(code: int, out: str) -> Callable[..., subprocess.CompletedProcess[str]]:
        return lambda *a, **k: subprocess.CompletedProcess(a, code, out, "Traceback: boom")

    monkeypatch.setattr(subprocess, "run", run(-9, "[start] case_id=demo-1a2b3c4d (kill at x)\n"))
    assert eval_adapter.restart_demo_start("approval_pending") == "demo-1a2b3c4d"
    monkeypatch.setattr(subprocess, "run", run(1, "[start] case_id=demo-1a2b3c4d\n"))
    with pytest.raises(BridgeError, match="did not die"):  # it crashed instead: not a restart
        eval_adapter.restart_demo_start("approval_pending")
