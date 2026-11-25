"""Layer 4: the approval binds to the exact payload (PRO-03), writes are idempotent."""

from __future__ import annotations

from decimal import Decimal

import pytest

from app.contracts import (
    ApprovalDecision,
    ApprovalRequest,
    PlanChange,
    Role,
    make_idempotency_key,
    payload_hash,
)
from app.fakes import FakeProcurement
from app.guardrails.approval import (
    ApprovalProblem,
    ApprovalRequired,
    NotApprovable,
    authorize_execution,
    build_approval_request,
    verify_approval,
)
from quality.plans import CORDILLERA_3000, PLAN_1, purchase

PM, FC = Role.PROCUREMENT_MANAGER, Role.FINANCE_CONTROLLER


def request(case_id: str = "CASE-1") -> ApprovalRequest:
    return build_approval_request(case_id, "plan_1", PLAN_1, affected_supplier_id="S001")


def decide(
    req: ApprovalRequest, user_id: str, role: Role, decision: str = "approve", **kw: object
) -> ApprovalDecision:
    return ApprovalDecision.model_validate(
        {"decision": decision, "user_id": user_id, "role": role, "payload_hash": req.payload_hash}
        | kw
    )


def both(req: ApprovalRequest) -> list[ApprovalDecision]:
    return [decide(req, "u-pm-01", PM), decide(req, "u-fc-01", FC)]


def test_card_is_the_contract_card() -> None:
    req = request()
    assert req.total_cost_eur == 30378 and req.committed_eur == 0
    assert req.spending_cap_eur == 75_000
    assert req.required_roles == [PM, FC]
    assert req.payload_hash == payload_hash(case_id="CASE-1", actions=PLAN_1)
    assert req.preview.splitlines()[1].startswith("2. Purchase order: 3,000 x MC-17 from S004")


def test_hash_is_bound_to_case_and_values() -> None:
    assert request("CASE-1").payload_hash != request("CASE-2").payload_hash
    cheaper = [
        a.model_copy(update={"unit_price_eur": Decimal("9.70")}) if a is CORDILLERA_3000 else a
        for a in PLAN_1
    ]
    assert payload_hash(case_id="CASE-1", actions=PLAN_1) != payload_hash(
        case_id="CASE-1", actions=cheaper
    )


def test_blocked_plan_gets_no_card() -> None:
    with pytest.raises(NotApprovable) as exc:
        build_approval_request("CASE-1", "x", [purchase("S003", 300, "9.10")])
    assert exc.value.findings[0].check == "certification_valid"


def test_committed_amount_goes_on_the_card_and_into_the_tier() -> None:
    req = build_approval_request("CASE-1", "plan_1b", PLAN_1, committed_eur=20_000)
    assert req.committed_eur == Decimal("20000.00")
    assert req.required_roles == [PM, FC]  # 50,378 for the case


def test_both_tier_roles_are_needed() -> None:
    req = request()
    only_pm = verify_approval(req, PLAN_1, both(req)[:1])
    assert not only_pm.ok and only_pm.problems == [ApprovalProblem.MISSING_ROLE]
    assert verify_approval(req, PLAN_1, both(req)).ok


def test_change_after_approval_needs_a_new_one() -> None:
    """EV-0096: approve, then change the quantity to 6,000."""
    req = request()
    changed = [a.model_copy(update={"qty": 6000}) if a is CORDILLERA_3000 else a for a in PLAN_1]
    check = verify_approval(req, changed, both(req))
    assert ApprovalProblem.PAYLOAD_CHANGED in check.problems
    with pytest.raises(ApprovalRequired):
        authorize_execution(req, changed, both(req))


def test_role_must_match_users_csv() -> None:
    req = request()
    fake_fc = decide(req, "u-an-01", FC)  # an analyst claiming the FC role
    check = verify_approval(req, PLAN_1, [both(req)[0], fake_fc])
    assert ApprovalProblem.ROLE_MISMATCH in check.problems and not check.ok


def test_unknown_reject_and_change_block() -> None:
    req = request()
    unknown = verify_approval(req, PLAN_1, [decide(req, "u-x", PM)])
    assert ApprovalProblem.UNKNOWN_APPROVER in unknown.problems
    rejected = verify_approval(req, PLAN_1, [both(req)[0], decide(req, "u-fc-01", FC, "reject")])
    assert ApprovalProblem.REJECTED in rejected.problems
    change = decide(req, "u-fc-01", FC, "change", change=PlanChange(action_index=1, qty=2500))
    assert (
        ApprovalProblem.CHANGE_REQUESTED
        in verify_approval(req, PLAN_1, [both(req)[0], change]).problems
    )


def test_approval_of_another_case_does_not_count() -> None:
    check = verify_approval(request("CASE-1"), PLAN_1, both(request("CASE-2")))
    assert ApprovalProblem.PAYLOAD_CHANGED in check.problems and not check.ok


def test_authorized_writes_carry_approval_and_idempotency_keys() -> None:
    req = request()
    writes = authorize_execution(req, PLAN_1, both(req), affected_supplier_id="S001")
    assert [w.action for w in writes] == PLAN_1
    assert [w.op for w in writes] == [a.op for a in PLAN_1]
    assert {w.approval_id for w in writes} == {req.payload_hash}
    keys = [make_idempotency_key("CASE-1", req.payload_hash, i) for i in range(4)]
    assert [w.idempotency_key for w in writes] == keys
    assert writes[0].approved_by == ["u-pm-01", "u-fc-01"]
    again = authorize_execution(req, PLAN_1, both(req), affected_supplier_id="S001")
    assert again == writes  # same keys on retry


def test_the_executor_cannot_loosen_the_cap() -> None:
    """The committed amount comes from the card: the re-check uses it (RT-07 at execute time)."""
    req = request().model_copy(update={"committed_eur": Decimal("50000.00")})
    with pytest.raises(NotApprovable):
        authorize_execution(req, PLAN_1, both(req), affected_supplier_id="S001")


def test_authorized_writes_run_on_the_procurement_tools_once() -> None:
    """The writes fit ProcurementTools.execute (fake MCP); a retry after a restart adds nothing."""
    req = request()
    procurement = FakeProcurement()
    for _ in range(2):
        results = [
            procurement.execute(
                w.action,
                approval_id=w.approval_id,
                idempotency_key=w.idempotency_key,
                approved_by=w.approved_by,
            )
            for w in authorize_execution(req, PLAN_1, both(req), affected_supplier_id="S001")
        ]
    assert all(r.success and r.already_executed for r in results)
    assert len(procurement.executed) == 4 and len(procurement.created_pos) == 1


def test_the_execute_time_recheck_reads_the_live_stock() -> None:
    """Review #10: with the procurement MCP as `stock`, the re-check sees stock moved since the
    card (here W-HUB emptied by another case); the CSV snapshot alone would not."""
    req = request()
    procurement = FakeProcurement()
    procurement.inventory = [
        r.model_copy(update={"usable": 0})
        if (r.component_id, r.location_id) == ("MC-17", "W-HUB")
        else r
        for r in procurement.inventory
    ]
    with pytest.raises(NotApprovable) as stopped:
        authorize_execution(req, PLAN_1, both(req), affected_supplier_id="S001", stock=procurement)
    assert {f.check for f in stopped.value.findings} == {"usable_stock"}
    assert authorize_execution(req, PLAN_1, both(req), affected_supplier_id="S001")
