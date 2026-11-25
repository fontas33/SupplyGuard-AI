"""execute + retry: each approved step runs once (idempotency keys), a tool error waits for
Retry with the approval kept, a retry reuses the SAME keys, a bug is never a Retry."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import pytest
from langgraph.types import Command
from markers import needs_support_data

from app.contracts import ActionResult, CreatePO, ProcurementAction, make_idempotency_key
from app.graph.execution import ExecuteNode
from app.guardrails.approval import NotApprovable
from graph.helpers import Rig
from graph.test_approve import FC, PM, answer, cfg, send, to_card

pytestmark = needs_support_data


def approved(rig: Rig, case_id: str) -> tuple[str, dict[str, Any]]:
    """Run to the card, PM then FC approve; return the hash and the last invoke output."""
    card = to_card(rig, case_id)
    after_pm, _ = send(rig, case_id, answer(card, PM))
    assert after_pm is not None
    out: dict[str, Any] = rig.app.invoke(Command(resume=answer(after_pm, FC)), cfg(case_id))
    return card.payload_hash, out


def retry_pause(out: dict[str, Any]) -> dict[str, Any] | None:
    pauses = out.get("__interrupt__") or []
    if not pauses:
        return None
    value: dict[str, Any] = pauses[0].value
    assert value["kind"] == "retry"
    return value


def retry(rig: Rig, case_id: str) -> dict[str, Any]:
    login = PM.model_dump(mode="json")
    out: dict[str, Any] = rig.app.invoke(Command(resume={"login": login}), cfg(case_id))
    return out


def test_all_steps_run_once_with_the_one_key_format() -> None:
    rig = Rig()
    hashed, out = approved(rig, "E-OK")
    assert retry_pause(out) is None
    n = len(out["approval"].actions)
    keys = [make_idempotency_key("E-OK", hashed, i) for i in range(n)]
    assert rig.procurement.calls == keys
    assert keys[0] == f"E-OK:{hashed[:12]}:0"
    assert out["ending"] == "executed" and out["execution_error"] is None
    assert out["committed_eur"] == out["approval"].total_cost_eur
    assert rig.store.cases["E-OK"].status == "executed"
    events = [e.event for e in rig.store.audit if e.event.startswith("action_")]
    assert events == ["action_executed"] * n


def test_tool_error_waits_for_retry_and_keeps_the_approval() -> None:
    rig = Rig()
    rig.procurement.errors = [None, OSError("ERP timeout")]
    hashed, out = approved(rig, "E-ERR")
    pause = retry_pause(out)
    assert pause is not None and "OSError: ERP timeout" in pause["error"]
    assert rig.app.get_state(cfg("E-ERR")).next == ("wait_retry",)
    assert rig.store.cases["E-ERR"].status == "waiting"
    assert rig.store.cases["E-ERR"].waiting_for == "execution"
    assert out["approved_hash"] == hashed and out["approvers"] == ["u-pm-01", "u-fc-01"]
    assert len(rig.procurement.executed) == 1  # step 1 ran, step 2 did not
    final = retry(rig, "E-ERR")
    assert retry_pause(final) is None and final["ending"] == "executed"
    assert len(rig.store.approvals) == 2  # nobody approved again


def test_double_retry_never_runs_a_step_twice() -> None:
    rig = Rig()
    rig.procurement.errors = [None, OSError("down"), None, OSError("down again")]
    hashed, out = approved(rig, "E-2X")
    assert retry_pause(out) is not None
    assert retry_pause(retry(rig, "E-2X")) is not None  # second failure: still waiting
    final = retry(rig, "E-2X")
    assert final["ending"] == "executed"
    n = len(final["approval"].actions)
    keys = [make_idempotency_key("E-2X", hashed, i) for i in range(n)]
    assert set(rig.procurement.calls) == set(keys)  # the SAME keys on every retry
    assert sorted(rig.procurement.executed) == sorted(keys)  # each executed once
    pos = [a for a in final["approval"].actions if isinstance(a, CreatePO)]
    assert rig.procurement.created_pos == pos  # exactly one PO per create step
    flags = [r.already_executed for r in final["results"]]
    assert flags[0] is True and flags[-1] is False  # step 1 was done before, not repeated
    executed = [e for e in rig.store.audit if e.event == "action_executed"]
    assert len(executed) == n  # one audit line per real execution, none for repeats
    assert final["committed_eur"] == final["approval"].total_cost_eur  # added once


def test_a_refused_step_ends_failed_not_retry() -> None:
    """S3b choice A: success=False (the procurement MCP refused: no approval, the cap, the
    stock) is not a tool error. The case ends failed with the server's reason, no Retry card,
    and nothing after the refused step runs."""
    rig = Rig()
    real = rig.procurement.execute

    def refuse_step_1(action: ProcurementAction, **kw: Any) -> ActionResult:
        if kw["idempotency_key"].endswith(":1"):
            return ActionResult(
                op=action.op,
                idempotency_key=kw["idempotency_key"],
                success=False,
                message="waiting for approval by finance_controller",
            )
        return real(action, **kw)

    rig.procurement.execute = refuse_step_1  # type: ignore[method-assign]
    _, out = approved(rig, "E-NO")
    assert retry_pause(out) is None  # no Retry card
    assert rig.app.get_state(cfg("E-NO")).next == ()  # the graph is at END
    assert out["ending"] == "failed" and out["execution_error"] is None
    assert "step 2" in out["ending_reason"] and "finance_controller" in out["ending_reason"]
    assert "Not a Retry" in out["ending_reason"]
    assert [r.success for r in out["results"]] == [True, False]  # step 3+ never called
    assert len(rig.procurement.calls) == 1  # step 1 only: step 2 refused, 3+ never called
    assert rig.store.cases["E-NO"].status == "failed"
    assert [e.event for e in rig.store.audit if e.event == "action_failed"] == ["action_failed"]
    assert "committed_eur" not in out or out["committed_eur"] == Decimal("0")


@pytest.mark.parametrize("bug", [TypeError("bad arg"), KeyError("qty")])
def test_a_bug_is_not_a_retry(bug: Exception) -> None:
    rig = Rig()
    rig.procurement.errors = [bug]
    with pytest.raises(type(bug)):
        approved(rig, "E-BUG")
    assert rig.store.cases["E-BUG"].status == "waiting"  # never "executed"
    assert rig.procurement.executed == {}


def test_an_invalid_retry_answer_keeps_waiting() -> None:
    rig = Rig()
    rig.procurement.errors = [OSError("down")]
    approved(rig, "E-BAD")
    out: dict[str, Any] = rig.app.invoke(Command(resume={"retry": True}), cfg("E-BAD"))
    pause = retry_pause(out)
    assert pause is not None and "invalid retry answer" in pause["error"]
    assert rig.procurement.executed == {}


def test_execute_refuses_without_a_complete_approval() -> None:
    node = ExecuteNode(Rig().procurement, Rig().store)
    with pytest.raises(ValueError, match="without a complete approval"):
        node({"approval": None, "committed_eur": Decimal("0")}, "E-NONE")


def test_the_real_decisions_of_this_card_are_kept_for_the_last_gate() -> None:
    """S3b (gamma, choice A): the state keeps each ApprovalDecision exactly as given (login
    role, this card's hash), so authorize_execution re-checks what really happened."""
    rig = Rig()
    card_hash, out = approved(rig, "E-DEC")
    decisions = rig.app.get_state(cfg("E-DEC")).values["decisions"]
    assert [(d.user_id, d.role.value) for d in decisions] == [
        (PM.user_id, PM.role.value),
        (FC.user_id, FC.role.value),
    ]
    assert {d.payload_hash for d in decisions} == {card_hash}
    assert out["ending"] == "executed"  # the gate let the graph's own card through


def test_an_approval_without_its_decision_is_blocked_before_any_write() -> None:
    """approvers says 'complete' but the PM decision is gone: the last gate stops it. Nothing
    is sent, the case ends blocked, and there is no Retry card (the same plan would stop again)."""
    rig = Rig()
    card = to_card(rig, "E-GATE")
    after_pm, _ = send(rig, "E-GATE", answer(card, PM))
    assert after_pm is not None
    rig.app.update_state(cfg("E-GATE"), {"decisions": []})  # the PM decision is lost
    out: dict[str, Any] = rig.app.invoke(Command(resume=answer(after_pm, FC)), cfg("E-GATE"))
    assert retry_pause(out) is None and rig.app.get_state(cfg("E-GATE")).next == ()
    assert out["ending"] == "blocked" and out["execution_error"] is None
    assert "ApprovalRequired" in out["ending_reason"] and "Not a Retry" in out["ending_reason"]
    assert rig.procurement.calls == [] and rig.procurement.executed == {}
    assert rig.store.cases["E-GATE"].status == "failed"
    assert any("last gate" in e.detail for e in rig.store.audit if e.event == "action_failed")


def test_a_policy_that_fails_now_is_blocked_not_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Between the approval and the write a policy fails (a certificate expired, the cap
    changed): NotApprovable from the last gate = blocked, nothing sent, no Retry."""

    def gate(*args: Any, **kwargs: Any) -> list[Any]:
        raise NotApprovable([], "S004 certificate expired since the approval")

    monkeypatch.setattr("app.graph.execution.authorize_execution", gate)
    rig = Rig()
    _, out = approved(rig, "E-NOW")
    assert retry_pause(out) is None
    assert out["ending"] == "blocked" and "certificate expired" in out["ending_reason"]
    assert rig.procurement.calls == []
