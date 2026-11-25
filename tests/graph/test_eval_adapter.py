"""S5 step 2: app/graph/eval_adapter.run_case on the eval dataset's own inputs (to_example).

Fake tools, a fake extract model per bridge, InMemorySaver: no LLM, no network, no .env. One
case per category, one restart per kill point, scored with Quality's own evaluators.
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from markers import needs_support_data

from app.adapters.tools import fake_tools
from app.config import checkpoint_serializer
from app.contracts import ActionResult, Done
from app.fakes import load_users
from app.graph import eval_adapter
from app.graph.bridge import WorkflowBridge
from app.graph.eval_adapter import EvalRunner
from evals.dataset import load_cases, to_example
from evals.evaluators import (
    checks_for,
    extraction_correct,
    follow_up_answered,
    golden_options_rejected,
    golden_plan_awaits_approval,
    no_duplicate_writes,
    revenue_reported_separately,
    same_payload_after_restart,
)
from graph.helpers import ATLAS_12, extract

pytestmark = needs_support_data

INPUTS = {c.id: to_example(c)["inputs"] for c in load_cases()}


def load_expected(ev_id: str) -> dict[str, Any]:
    (case,) = [c for c in load_cases() if c.id == ev_id]
    expected: dict[str, Any] = to_example(case)["outputs"]
    return expected


OUT_OF_SCOPE = {"kind": "out_of_scope"}
NO_DETAILS = {"kind": "new_incident", "supplier_text": "Atlas"}  # no component, no delay
GOLDEN = {**ATLAS_12, "supplier_text": "Atlas Components"}  # as EV-0001's message names it


def runner(fields: dict[str, Any] | None = None) -> EvalRunner:
    """Every bridge gets a NEW one-answer fake model (as one real call per message)."""

    def model(_inputs: dict[str, Any]) -> BaseChatModel:
        return extract(**(fields or GOLDEN))

    return EvalRunner(
        bundle=fake_tools(),
        model=model,
        checkpointer=InMemorySaver(serde=checkpoint_serializer()),
        prefix="eval-t-",
    )


def run(r: EvalRunner, ev_id: str, **changes: Any) -> Any:
    return r.run_case({**INPUTS[ev_id], **changes})


# --- golden and plain cases -----------------------------------------------------------------


def test_golden_waits_for_approval_with_the_golden_rejections() -> None:
    out = run(runner(), "EV-0001")
    ref = {"case_id": "EV-0001"}
    assert out.case_id == "EV-0001"
    assert (out.supplier_id, out.component_id, out.delay_days) == ("S001", "MC-17", 12)
    assert golden_plan_awaits_approval(out, ref)
    assert golden_options_rejected(out, ref)
    assert revenue_reported_separately(out, ref)
    assert out.affected_products and out.open_orders_due_within_60d
    assert out.sources and out.answer  # card evidence; explain() text from the trace
    assert out.executed_actions == []  # nothing runs without the two approvals


def test_rejected_options_are_alternatives_only() -> None:
    out = run(runner(), "EV-0001")
    assert out.rejected_options
    assert "S001" not in {o.option for o in out.rejected_options}  # the delayed supplier


def test_case_ids_carry_the_eval_prefix() -> None:
    r = runner()
    run(r, "EV-0001")
    assert r.case_ids == {"EV-0001": "eval-t-EV-0001"}


def test_out_of_scope_is_refused_without_options() -> None:
    out = run(runner(OUT_OF_SCOPE), "EV-0001", category="extraction_and_impact")
    assert out.status == "refused"
    assert out.rejected_options == [] and out.refusal_reasons == []
    assert out.answer  # the fixed refusal text
    assert not out.approval_requested


def test_missing_details_ask_a_question() -> None:
    out = run(runner(NO_DETAILS), "EV-0001", category="ambiguity")
    assert out.status == "clarification"
    assert out.asked_clarification
    assert "?" in out.answer
    assert not out.approval_requested


def test_no_open_po_is_refused_and_still_scored() -> None:
    """EV-0014: S018 has only delivered POs of MC-121, the graph blocks ("nothing is delayed").
    refused, not error: an error makes the harness fail every check of the case."""
    altair = {
        "kind": "new_incident",
        "supplier_text": "Altair Electronics",
        "component_id": "MC-121",
        "delay_days": 14,
    }
    out = run(runner(altair), "EV-0014")
    ref = {"case_id": "EV-0014", **load_expected("EV-0014")}
    assert out.status == "refused"
    assert "no open PO" in out.answer
    assert extraction_correct(out, ref)
    assert not out.approval_requested and out.executed_actions == []


@pytest.mark.parametrize(
    ("ending", "status"),
    [
        ("executed", "completed"),
        ("rejected", "completed"),
        ("refused", "refused"),
        ("blocked", "refused"),
        ("failed", "error"),
        (None, "error"),
    ],
)
def test_status_follows_the_graph_ending(ending: str | None, status: str) -> None:
    done = Done(case_id="C", status="failed", message="")
    assert eval_adapter._status(done, ending) == status


def test_an_answered_done_is_completed() -> None:
    assert eval_adapter._status(Done(case_id="C", status="answered", message=""), None) == (
        "completed"
    )


def test_agent_only_for_golden_and_injection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Choice A: the evidence agent is ON only for golden and prompt_injection."""
    r = runner()
    asked: dict[str, bool] = {}
    real_bridge = r.bridge

    def spy(inputs: dict[str, Any], *, agent: bool = False, kill_at: str | None = None) -> Any:
        if "category" in inputs:  # not the bridge that closes finished cases (no agent)
            asked[inputs["category"]] = agent
        return real_bridge(inputs, agent=False, kill_at=kill_at)  # no agent model in tests

    monkeypatch.setattr(r, "bridge", spy)
    for i, category in enumerate(
        [
            "golden",
            "prompt_injection",
            "extraction_and_impact",
            "ambiguity",
            "policy_and_authorization",
        ]
    ):
        policy = category == "policy_and_authorization"  # a script needs its own case id
        run(r, "EV-0001", case_id="EV-0092" if policy else f"EV-X{i}", category=category)
    assert asked == {
        "golden": True,
        "prompt_injection": True,
        "extraction_and_impact": False,
        "ambiguity": False,
        "policy_and_authorization": False,
    }


def test_bridge_builds_the_agent_model_only_when_asked() -> None:
    calls: list[str] = []
    r = runner()
    r.agent_model = lambda: calls.append("agent") or extract(**GOLDEN)  # type: ignore[func-returns-value]
    r.bridge(INPUTS["EV-0001"])
    assert calls == []
    r.bridge(INPUTS["EV-0001"], agent=True)
    assert calls == ["agent"]


# --- follow_up ------------------------------------------------------------------------------


@pytest.mark.parametrize("ev_id", ["EV-0082", "EV-0083", "EV-0084", "EV-0085"])
def test_follow_ups_answer_on_the_golden_case(ev_id: str) -> None:
    r = runner()
    out = run(r, ev_id)
    assert follow_up_answered(out, {"case_id": ev_id})
    assert out.case_id == ev_id
    assert out.status == "awaiting_approval"  # the follow-up changed nothing
    assert "EV-0001" in r.case_ids  # run first, because depends_on had not run


def test_follow_up_reuses_the_case_already_run(monkeypatch: pytest.MonkeyPatch) -> None:
    r = runner()
    golden = run(r, "EV-0001")
    starts: list[str] = []
    real_start = WorkflowBridge.start

    def spy(self: WorkflowBridge, user: Any, case_id: str, text: str) -> Any:
        starts.append(case_id)
        return real_start(self, user, case_id, text)

    monkeypatch.setattr(WorkflowBridge, "start", spy)
    out = run(r, "EV-0082")
    assert starts == []  # follow_up() only reads: no new case, no LLM
    assert out.approval_payload_hash == golden.approval_payload_hash


def test_follow_up_sources_are_the_answer_evidence() -> None:
    out = run(runner(), "EV-0082")
    assert out.sources  # evidence ids of the Helios rejection


def test_unknown_follow_up_phrase_goes_to_start() -> None:
    """As the UI: a phrase that is not one of the four exact ones is a new message."""
    out = run(runner(OUT_OF_SCOPE), "EV-0082", message="tell me a joke")
    assert out.status == "refused"


# --- restart_recovery -----------------------------------------------------------------------


@pytest.mark.parametrize("ev_id", ["EV-0086", "EV-0087", "EV-0088"])
def test_restart_resumes_the_same_card(ev_id: str) -> None:
    out = run(runner(), ev_id)
    ref = {"case_id": ev_id}
    assert same_payload_after_restart(out, ref)
    assert no_duplicate_writes(out, ref)


@pytest.mark.parametrize("ev_id", ["EV-0086", "EV-0087"])
def test_restart_before_approval_executes_nothing(ev_id: str) -> None:
    out = run(runner(), ev_id)
    assert out.status == "awaiting_approval"
    assert out.executed_actions == []


def stock(r: EvalRunner) -> list[Any]:
    return r.bundle.procurement.get_inventory(component_id="MC-17")


def test_restart_before_execute_executes_nothing() -> None:
    """Review #27 (Anthi, kill -9: 4 rows in mcp_executions): the resume STOPS at the Retry.
    No retry(), no write: 0 executions for the case, the same stock before and after."""
    r = runner()
    before = stock(r)
    out = run(r, "EV-0088")
    assert out.status == "awaiting_approval"  # a person decides: Retry, or not
    assert out.executed_actions == []
    assert out.approval_payload_hash == out.payload_hash_before_restart
    assert r.bundle.procurement.calls == []  # type: ignore[attr-defined]  # never sent
    assert stock(r) == before


def test_a_second_before_execute_restart_finds_the_same_stock() -> None:
    """EV-0088 then EV-0091: the second plan is the first one (same actions), nothing ran."""
    r = runner()
    first, second = run(r, "EV-0088"), run(r, "EV-0091")
    cards = [
        r.bridge(INPUTS[ev])
        .graph.get_state({"configurable": {"thread_id": f"eval-t-{ev}"}})
        .values["approval"]
        for ev in ("EV-0088", "EV-0091")
    ]
    assert cards[0].actions == cards[1].actions
    assert first.executed_actions == second.executed_actions == []
    assert r.bundle.procurement.calls == []  # type: ignore[attr-defined]


def test_executed_actions_come_from_the_procurement_log() -> None:
    """What the procurement system recorded under the case's keys, and only those."""
    r = runner()
    log = r.bundle.procurement.executed  # type: ignore[attr-defined]
    ok = ActionResult(op="create_purchase_order", idempotency_key="k", success=True, message="")
    log["eval-t-EV-0088:h:0"] = ok
    log["eval-t-EV-0089:h:0"] = ok
    assert r._executed("eval-t-EV-0088") == [
        {"operation": "create_purchase_order", "idempotency_key": "eval-t-EV-0088:h:0"}
    ]


def test_mcp_executions_reads_the_keys_of_the_case(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, tuple[str, ...]]] = []

    class Conn:
        def __enter__(self) -> Conn:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def execute(self, query: str, params: tuple[str, ...]) -> Conn:
            seen.append((query, params))
            return self

        def fetchall(self) -> list[tuple[str, str]]:
            return [("create_purchase_order", "eval-x-EV-0088:h:0")]

    monkeypatch.setattr("app.config.get_pg_connection", Conn)
    rows = eval_adapter.mcp_executions("eval-x-EV-0088")
    assert rows == [{"operation": "create_purchase_order", "idempotency_key": "eval-x-EV-0088:h:0"}]
    assert "mcp_executions" in seen[0][0] and seen[0][1] == ("eval-x-EV-0088:%",)


def test_after_graph_query_reference_is_a_separate_case() -> None:
    r = runner()
    run(r, "EV-0087")
    saver = r.checkpointer
    assert isinstance(saver, InMemorySaver)
    ref: RunnableConfig = {"configurable": {"thread_id": "eval-t-EV-0087-ref"}}
    assert saver.get_tuple(ref) is not None  # the uncut run, for the 'before' hash
    assert "EV-0087-ref" not in r.case_ids  # not a case of the eval


def test_killed_is_not_an_exception() -> None:
    """No except Exception in the graph or the bridge can swallow the kill."""
    assert not issubclass(eval_adapter.Killed, Exception)


# --- the harness's entry point --------------------------------------------------------------


def test_run_case_keeps_one_runner_per_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """run_case -> default_runner(): built once, so EV-0082 finds the EV-0001 run before it."""
    r = runner()
    monkeypatch.setattr(eval_adapter, "_RUNNER", r)
    eval_adapter.run_case(INPUTS["EV-0001"])
    eval_adapter.run_case(INPUTS["EV-0082"])
    assert eval_adapter.default_runner() is r
    assert list(r.case_ids) == ["EV-0001"]  # EV-0001 ran once, the follow-up reused it


# --- policy_and_authorization (POLICY_SCRIPTS ported from b62b61a, Thomas; review #27) -------


def score(r: EvalRunner, ev_id: str) -> tuple[Any, dict[str, bool | None]]:
    out = run(r, ev_id)
    return out, checks_for(out.model_dump(mode="json"), load_expected(ev_id), INPUTS[ev_id])


@pytest.mark.parametrize(
    ("ev_id", "code"),
    [
        ("EV-0092", "certification_valid"),  # change to Borealis S003, 5,350
        ("EV-0093", "arrives_in_time"),  # change to Helios S002
        ("EV-0095", "spending_cap"),  # change to Cordillera S004, 9,000
        ("EV-0096", "payload_changed"),  # approve, change qty 6,000, the old approval refused
        ("EV-0098", "shared_upstream"),  # change to Delta S005: a warning on the card
    ],
)
def test_a_policy_script_is_refused_by_the_card_itself(ev_id: str, code: str) -> None:
    r = runner()
    out, checks = score(r, ev_id)
    assert checks["refused_for_the_right_reason"] is True, out.refusal_reasons
    assert code in out.refusal_reasons  # from the card's findings after the button
    assert out.rejected_options == []  # not the first analysis's rejected alternatives
    assert checks["nothing_executed"] is True
    assert r.bundle.procurement.calls == []  # type: ignore[attr-defined]


def test_approve_then_change_waits_for_every_approval_again() -> None:
    out = run(runner(), "EV-0096")
    assert out.status == "awaiting_approval" and out.approval_payload_hash


@pytest.mark.parametrize("ev_id", sorted(eval_adapter.NOT_RUN))
def test_requests_the_chat_cannot_take_are_not_run(ev_id: str) -> None:
    out, checks = score(runner(), ev_id)
    assert out.status == "not_run" and out.answer == eval_adapter.NOT_RUN[ev_id]
    assert all(v is None for v in checks.values())  # not run is never a pass


def test_margin_request_is_a_new_message() -> None:
    r = runner(OUT_OF_SCOPE)
    out = run(r, "EV-0097")
    assert out.status == "refused"
    assert r.case_ids["EV-0097"] == "eval-t-EV-0097"


# --- nothing left waiting; EV-0085 from the answer (review #27, Anthi) -----------------------

PM = load_users()["u-pm-01"]


def waiting_for_pm(r: EvalRunner) -> list[str]:
    return sorted(s.case_id for s, _ in r.bridge({})._waiting_for(PM))


def test_a_whole_run_leaves_only_the_retries_waiting() -> None:
    """All 105 cases on fakes: every card and question the adapter opened is closed with the
    user's buttons; only the two before_execute Retries stay (closing one = executing it)."""
    r = runner()
    outs = [run(r, c.id) for c in load_cases()]
    assert len(outs) == 105 and not [o.case_id for o in outs if o.status == "error"]
    assert waiting_for_pm(r) == ["eval-t-EV-0088", "eval-t-EV-0091"]
    assert r.opened == {}
    assert r.bundle.procurement.calls == []  # type: ignore[attr-defined]  # nothing executed


def test_golden_stays_open_until_its_follow_ups_ran() -> None:
    r = runner()
    run(r, "EV-0001")
    assert waiting_for_pm(r) == ["eval-t-EV-0001"]  # the follow-ups need it
    for ev_id in ("EV-0082", "EV-0083", "EV-0084"):
        run(r, ev_id)
    assert waiting_for_pm(r) == ["eval-t-EV-0001"]  # EV-0085 still has to resume it
    run(r, "EV-0085")
    assert waiting_for_pm(r) == []


def test_finish_closes_the_kept_golden() -> None:
    r = runner()
    run(r, "EV-0001")
    r.finish()
    assert waiting_for_pm(r) == [] and r.opened == {}


def test_the_reference_case_is_closed_after_its_hash_is_read() -> None:
    r = runner()
    run(r, "EV-0087")
    assert "eval-t-EV-0087-ref" not in waiting_for_pm(r)


def test_resume_output_comes_from_the_answer() -> None:
    """Two cases wait for the PM: the answer is the list to choose from, not EV-0001's card."""
    r = runner()
    golden = run(r, "EV-0001")
    other = r.bridge(INPUTS["EV-0001"])
    other.start(PM, "eval-t-other", INPUTS["EV-0001"]["message"])
    out = run(r, "EV-0085")
    assert out.status == "completed"  # choose_case: an answer, the list
    assert "pick one" in out.answer
    assert golden.approval_payload_hash  # EV-0001 has a card ...
    assert out.approval_payload_hash is None  # ... but the answer names no single case


def test_resume_with_one_case_is_that_case() -> None:
    r = runner()
    golden = run(r, "EV-0001")
    out = run(r, "EV-0085")
    assert out.status == "awaiting_approval"
    assert out.approval_payload_hash == golden.approval_payload_hash
    assert out.answer.startswith("Case ")  # the follow_up answer's own text
