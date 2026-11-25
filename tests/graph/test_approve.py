"""approve: PM then FC on the same hash, wrong answers = the same card with an error,
reject = nothing runs, change = revalidate with a new hash and approvals reset."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from markers import needs_support_data

from app.contracts import ApprovalRequest, PlanChange, UserContext
from app.fakes import load_users
from graph.helpers import ATLAS_12, Rig, extract

pytestmark = needs_support_data

USERS = load_users()
PM, FC, AN = USERS["u-pm-01"], USERS["u-fc-01"], USERS["u-an-01"]
GOLDEN = {**ATLAS_12, "supplier_text": "Atlas Components"}


def cfg(case_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": case_id}}


def to_card(rig: Rig, case_id: str, **fields: Any) -> ApprovalRequest:
    graph = rig.build(extract(**{**GOLDEN, **fields}))
    out = graph.invoke(
        {"messages": [HumanMessage("Atlas 12 days MC-17")], "user": PM}, cfg(case_id)
    )
    return ApprovalRequest.model_validate(out["__interrupt__"][0].value)


def answer(
    card: ApprovalRequest, login: UserContext, kind: str = "approve", **extra: Any
) -> dict[str, Any]:
    decision = {
        "decision": kind,
        "user_id": login.user_id,
        "role": login.role.value,
        "payload_hash": card.payload_hash,
        **extra,
    }
    return {"login": login.model_dump(mode="json"), "decision": decision}


def send(rig: Rig, case_id: str, value: Any) -> tuple[ApprovalRequest | None, dict[str, Any]]:
    out: dict[str, Any] = rig.app.invoke(Command(resume=value), cfg(case_id))
    pauses = out.get("__interrupt__") or []
    card = ApprovalRequest.model_validate(pauses[0].value) if pauses else None
    return card, out


def test_pm_then_fc_two_interrupts_on_the_same_hash() -> None:
    rig = Rig()
    card = to_card(rig, "A-OK")
    after_pm, _ = send(rig, "A-OK", answer(card, PM))
    assert after_pm is not None  # a second interrupt, for the finance controller
    assert after_pm.payload_hash == card.payload_hash
    assert after_pm.approvals_so_far == ["u-pm-01"] and after_pm.error is None
    assert rig.app.get_state(cfg("A-OK")).next == ("approve",)
    done, final = send(rig, "A-OK", answer(after_pm, FC))
    assert done is None
    assert final["approvers"] == ["u-pm-01", "u-fc-01"]
    assert final["approved_hash"] == card.payload_hash
    assert [d.user_id for _, d in rig.store.approvals] == ["u-pm-01", "u-fc-01"]


def test_wrong_answers_return_the_same_card_with_an_error() -> None:
    rig = Rig()
    card = to_card(rig, "A-ERR")
    cases = [
        (answer(card, FC), "Waiting for procurement_manager, not finance_controller"),
        (answer(card, PM, payload_hash="f" * 64), "This card changed"),
        ({**answer(card, PM), "login": FC.model_dump(mode="json")}, "logged-in user"),
        (answer(card, AN), "operations_analyst cannot decide"),
        ({"approved": True}, "Invalid answer"),
    ]
    for value, error in cases:
        again, _ = send(rig, "A-ERR", value)
        assert again is not None and again.error is not None and error in again.error
        assert again.payload_hash == card.payload_hash and again.approvals_so_far == []
    assert rig.store.approvals == []  # nothing recorded for refused answers
    ok, _ = send(rig, "A-ERR", answer(card, PM))
    assert ok is not None and ok.approvals_so_far == ["u-pm-01"] and ok.error is None


def test_reject_ends_the_case_and_nothing_runs() -> None:
    rig = Rig()
    card = to_card(rig, "A-REJ")
    done, final = send(rig, "A-REJ", answer(card, PM, "reject", comment="too expensive"))
    assert done is None
    assert final["ending"] == "rejected" and "too expensive" in final["ending_reason"]
    assert rig.procurement.calls == [] and rig.procurement.executed == {}
    assert rig.store.cases["A-REJ"].status == "rejected"


def test_change_revalidates_with_a_new_hash_and_resets_approvals() -> None:
    rig = Rig()
    card = to_card(rig, "A-CHG")
    after_pm, _ = send(rig, "A-CHG", answer(card, PM))
    assert after_pm is not None
    change = PlanChange(action_index=3, qty=2500).model_dump(mode="json")
    new, _ = send(rig, "A-CHG", answer(after_pm, FC, "change", change=change))
    assert new is not None
    assert new.payload_hash != card.payload_hash
    assert new.approvals_so_far == [] and new.error is None
    assert new.total_cost_eur == Decimal("30378.00") - 500 * Decimal("9.80")
    stale, _ = send(rig, "A-CHG", answer(card, PM))  # the old hash
    assert stale is not None and stale.error is not None and "changed" in stale.error
    assert rig.procurement.calls == []


def test_a_change_that_does_not_fit_keeps_the_card() -> None:
    rig = Rig()
    card = to_card(rig, "A-FIT")
    wrong = PlanChange(action_index=3, fee_pct=Decimal("10")).model_dump(mode="json")
    again, _ = send(rig, "A-FIT", answer(card, PM, "change", change=wrong))
    assert again is not None and again.payload_hash == card.payload_hash
    assert again.error is not None and "fee_pct" in again.error


def test_a_change_that_breaks_a_rule_is_shown_but_cannot_be_approved() -> None:
    rig = Rig()
    card = to_card(rig, "A-BLK")
    too_many = PlanChange(action_index=3, qty=4000).model_dump(mode="json")  # capacity 3,000
    blocked, _ = send(rig, "A-BLK", answer(card, PM, "change", change=too_many))
    assert blocked is not None and blocked.error is not None
    assert "blocked" in blocked.error and "capacity" in blocked.error
    refused, _ = send(rig, "A-BLK", answer(blocked, PM))
    assert refused is not None and refused.error is not None
    assert "cannot be approved" in refused.error


def test_90k_needs_a_finance_director_and_nobody_approves_in_its_place() -> None:
    rig = Rig()
    card = to_card(rig, "A-90K", spending_cap_eur="90000")
    assert card.required_roles[0].value == "finance_director"
    for login in (PM, FC):
        again, _ = send(rig, "A-90K", answer(card, login))
        assert again is not None and again.error is not None
        assert "No user has the role finance_director" in again.error
    done, final = send(rig, "A-90K", answer(card, PM, "reject", comment="no director"))
    assert done is None and final["ending"] == "rejected"
    assert rig.procurement.calls == []


# --- a card with no required_roles (a change above every approval tier) ----------------------

HUGE = PlanChange(action_index=3, qty=1_000_000).model_dump(mode="json")  # EUR 9.8 M


def to_unapprovable(rig: Rig, case_id: str) -> ApprovalRequest:
    """PM changes the golden card to qty 1,000,000: no tier fits, so nobody may approve."""
    card = to_card(rig, case_id)
    huge, _ = send(rig, case_id, answer(card, PM, "change", change=HUGE))
    assert huge is not None and huge.required_roles == []
    assert any(w.check == "approval_tier" and w.severity == "block" for w in huge.warnings)
    return huge


def test_a_card_without_roles_can_be_rejected_by_the_pm() -> None:
    rig = Rig()
    huge = to_unapprovable(rig, "A-NR-REJ")
    done, final = send(rig, "A-NR-REJ", answer(huge, PM, "reject", comment="far too big"))
    assert done is None and final["ending"] == "rejected"
    assert rig.store.cases["A-NR-REJ"].status == "rejected"
    assert rig.procurement.calls == []


def test_a_card_without_roles_cannot_be_approved() -> None:
    rig = Rig()
    huge = to_unapprovable(rig, "A-NR-OK")
    refused, _ = send(rig, "A-NR-OK", answer(huge, PM))
    assert refused is not None and refused.error is not None
    assert "cannot be approved" in refused.error and "above every approval tier" in refused.error
    assert refused.approvals_so_far == [] and rig.procurement.calls == []


def test_a_card_without_roles_can_be_changed_back_by_the_pm() -> None:
    rig = Rig()
    huge = to_unapprovable(rig, "A-NR-CHG")
    fixed = PlanChange(action_index=3, qty=2500).model_dump(mode="json")
    new, _ = send(rig, "A-NR-CHG", answer(huge, PM, "change", change=fixed))
    assert new is not None and new.error is None
    assert [r.value for r in new.required_roles] == ["procurement_manager", "finance_controller"]
    assert new.payload_hash != huge.payload_hash


def test_only_the_pm_decides_on_a_card_without_roles() -> None:
    rig = Rig()
    huge = to_unapprovable(rig, "A-NR-FC")
    refused, _ = send(rig, "A-NR-FC", answer(huge, FC, "reject"))
    assert refused is not None and refused.error is not None
    assert "finance_controller cannot decide" in refused.error
    assert "procurement_manager" in refused.error
    assert rig.store.cases["A-NR-FC"].status != "rejected"


# --- a card that needs only a role no user has (finance_director, EUR 75,000-90,000) ----------

FD_ONLY = PlanChange(action_index=3, qty=8000).model_dump(mode="json")  # about EUR 79,378


def to_fd_only(rig: Rig, case_id: str) -> ApprovalRequest:
    card = to_card(rig, case_id)
    fd, _ = send(rig, case_id, answer(card, PM, "change", change=FD_ONLY))
    assert fd is not None and fd.payload_hash != card.payload_hash
    assert [r.value for r in fd.required_roles] == ["finance_director"]
    assert any(w.check == "approver_exists" and w.severity == "block" for w in fd.warnings)
    return fd


def test_a_card_for_a_missing_role_can_be_rejected_by_the_pm() -> None:
    rig = Rig()
    fd = to_fd_only(rig, "A-FD-REJ")
    done, final = send(rig, "A-FD-REJ", answer(fd, PM, "reject", comment="no director"))
    assert done is None and final["ending"] == "rejected"
    assert rig.procurement.calls == []


def test_a_card_for_a_missing_role_can_be_changed_back_by_the_pm() -> None:
    rig = Rig()
    fd = to_fd_only(rig, "A-FD-CHG")
    back = PlanChange(action_index=3, qty=2500).model_dump(mode="json")
    new, _ = send(rig, "A-FD-CHG", answer(fd, PM, "change", change=back))
    assert new is not None and new.error is None and new.payload_hash != fd.payload_hash
    assert [r.value for r in new.required_roles] == ["procurement_manager", "finance_controller"]


def test_a_card_for_a_missing_role_is_not_approvable_and_closed_to_the_fc() -> None:
    rig = Rig()
    fd = to_fd_only(rig, "A-FD-NO")
    by_pm, _ = send(rig, "A-FD-NO", answer(fd, PM))
    assert by_pm is not None and by_pm.error is not None and by_pm.approvals_so_far == []
    by_fc, _ = send(rig, "A-FD-NO", answer(fd, FC, "reject"))
    assert by_fc is not None and "finance_controller cannot decide" in str(by_fc.error)
    assert rig.procurement.calls == []


def test_a_stale_hash_or_another_user_on_a_blocked_card_is_refused() -> None:
    rig = Rig()
    huge = to_unapprovable(rig, "A-NR-BAD")
    stale = answer(huge, PM, "reject")
    stale["decision"]["payload_hash"] = "0" * 64
    refused, _ = send(rig, "A-NR-BAD", stale)
    assert refused is not None and "card changed" in str(refused.error)
    other = answer(huge, PM, "reject")
    other["decision"]["user_id"] = FC.user_id
    refused, _ = send(rig, "A-NR-BAD", other)
    assert refused is not None and "logged-in user" in str(refused.error)


def test_an_analyst_cannot_decide_on_a_blocked_card() -> None:
    rig = Rig()
    huge = to_unapprovable(rig, "A-NR-AN")
    refused, _ = send(rig, "A-NR-AN", answer(huge, AN, "reject"))
    assert refused is not None and "cannot decide" in str(refused.error)
