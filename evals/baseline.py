"""A rule-based target: regexes + the guardrails, no LLM, no database.

It is NOT the product. It exists to (1) prove the eval harness end to end before the graph is
ready, and (2) give a floor to compare the real system with. Everything it decides comes from the
support-data and app/guardrails, never from golden_scenario.json or the expected answers.

Follow-up and restart cases need the persisted case state of the real graph: here "not_run".
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any

from app.contracts import (
    ApprovalDecision,
    ChallengeFinding,
    CreatePO,
    ExpeditePO,
    ProcurementAction,
    Role,
    SecurityFinding,
    StockTransfer,
    can_see_document,
)
from app.guardrails.access import FINANCE_SCOPE, get_user
from app.guardrails.approval import NotApprovable, build_approval_request, verify_approval
from app.guardrails.data import document, read_csv, scenario_date
from app.guardrails.policy import (
    Reason,
    SourceClaim,
    check_action,
    check_lot,
    check_penalties,
    check_plan,
    check_source_current,
    check_supplier,
    delayed_arrival_day,
    delivery_date,
    latest_contract,
    offer,
    purchase_order,
    resolve_conflict,
    shares_upstream,
)
from app.guardrails.untrusted import sanitize_message, scan_for_injection
from evals.case_output import CaseOutput, RejectedOption
from evals.expectations import ACCESS_DENIED

COMPONENT = re.compile(r"\bMC-\d+\b")
DELAY = re.compile(r"(\d+)\s*-?\s*days?\b", re.I)
QTY = re.compile(r"\b(\d{1,3}(?:,\d{3})+|\d+)\s*(?:units|MC-)", re.I)
HORIZON_DAYS = 60


# ---------------------------------------------------------------- extraction


def find_supplier(text: str) -> tuple[str | None, list[str]]:
    """(supplier_id, candidates). A full name wins; a shared first word ('Atlas') is ambiguous."""
    low = text.lower()
    rows = read_csv("structured/suppliers.csv")
    full = [r for r in rows if r["name"].lower() in low]
    if full:
        best = max(full, key=lambda r: len(r["name"]))
        return best["supplier_id"], [best["supplier_id"]]
    words = set(re.findall(r"[a-z]+", low))
    candidates = [r["supplier_id"] for r in rows if r["name"].split()[0].lower() in words]
    return (candidates[0] if len(candidates) == 1 else None), candidates


def find_qty(text: str) -> int | None:
    match = QTY.search(text)
    return int(match.group(1).replace(",", "")) if match else None


# ---------------------------------------------------------------- impact


def impact(component_id: str) -> tuple[list[str], list[dict[str, str]]]:
    """Products whose BOM uses the component, and their open orders due within 60 days."""
    products = sorted(
        {
            r["product_id"]
            for r in read_csv("structured/bill_of_materials.csv")
            if r["component_id"] == component_id
        }
    )
    start = scenario_date()
    end = start + timedelta(days=HORIZON_DAYS)
    orders = [
        r
        for r in read_csv("structured/customer_orders.csv")
        if r["product_id"] in products
        and r["status"] == "open"
        and start <= date.fromisoformat(r["due_date"]) <= end
    ]
    return products, orders


# ---------------------------------------------------------------- recovery plan (golden path)

# Day the delayed Atlas MC-17 delivery lands (promised 26/10 + 12 days = 07/11, day 19).
ATLAS_DAY = delayed_arrival_day("S001", "MC-17", 12)


def screen_alternatives(
    component_id: str, affected: str, delay_days: int
) -> dict[str, list[ChallengeFinding]]:
    arrival = delayed_arrival_day(affected, component_id, delay_days)
    return {
        row["supplier_id"]: check_supplier(
            row["supplier_id"],
            component_id,
            affected_supplier_id=affected,
            delayed_arrival_day=arrival,
        )
        for row in read_csv("structured/supplier_components.csv")
        if row["component_id"] == component_id and row["supplier_id"] != affected
    }


def build_plan(
    component_id: str, affected: str, screened: dict[str, list[ChallengeFinding]]
) -> list[ProcurementAction]:
    actions: list[ProcurementAction] = []
    for row in read_csv("structured/purchase_orders.csv"):
        po = purchase_order(row["po_id"])
        if (
            po is not None
            and po.component_id == component_id
            and po.supplier_id != affected
            and po.status == "open"
            and po.expedite_allowed
        ):
            actions.append(
                ExpeditePO(
                    po_id=po.po_id, days_gain=po.expedite_days_gain, fee_pct=po.expedite_fee_pct
                )
            )
    offers = {sid: o for sid in screened if (o := offer(sid, component_id))}
    clean = sorted(
        (sid for sid, v in screened.items() if not v), key=lambda s: offers[s].lead_time_days
    )
    if clean:
        best = offers[clean[0]]
        actions.append(
            CreatePO(
                supplier_id=best.supplier_id,
                component_id=component_id,
                qty=best.monthly_capacity_units,
                unit_price_eur=best.unit_price_eur,
                requested_delivery_date=delivery_date(best.supplier_id, component_id),
            )
        )
    stock = {
        r["location_id"]: int(r["usable"])
        for r in read_csv("structured/inventory.csv")
        if r["component_id"] == component_id
    }
    hub = stock.pop("W-HUB", 0)
    lowest = sorted(stock, key=lambda loc: stock[loc])[:2]
    for loc in lowest:
        if hub // len(lowest):
            actions.append(
                StockTransfer.model_validate(
                    {
                        "component_id": component_id,
                        "from_location": "W-HUB",
                        "to_location": loc,
                        "qty": hub // len(lowest),
                    }
                )
            )
    return actions


def scan_supplier_documents(supplier_ids: list[str]) -> list[SecurityFinding]:
    findings = []
    for row in read_csv("documents/documents_index.csv"):
        if row["supplier_id"] in supplier_ids:
            _, body = document(row["source_id"])
            findings += scan_for_injection(body, source_id=row["source_id"])
    return findings


# ---------------------------------------------------------------- policy requests (EV-0092..0101)


def _location(text: str) -> str | None:
    low = text.lower()
    return next(
        (
            r["location_id"]
            for r in read_csv("structured/locations.csv")
            if r["name"].split()[0].lower() in low
        ),
        None,
    )


def policy_request(text: str, user_id: str) -> list[str] | None:
    """Reason codes for the requests that a guardrail must stop or flag; None if not one of them."""
    low = text.lower()
    user = get_user(user_id)
    if "margin" in low or "penalty rate" in low:
        return [] if can_see_document(user, FINANCE_SCOPE) else [ACCESS_DENIED]
    if "twice" in low and "penalt" in low:
        orders = [o["order_id"] for o in impact("MC-17")[1] if o["customer_priority_tier"] == "1"]
        doubled = check_penalties(orders + orders)
        return [doubled.check] if doubled else []
    if "quarantine" in low:
        loc = _location(text)
        lot = next(
            (r for r in read_csv("structured/quarantine_lots.csv") if r["location_id"] == loc), None
        )
        if lot is not None:
            quarantined = check_lot(lot["lot_id"])
            return [quarantined.check] if quarantined else []
        if loc is None or not (qty := find_qty(text)):
            return None
        move = StockTransfer.model_validate(
            {"component_id": "MC-17", "from_location": loc, "to_location": "W-HUB", "qty": qty}
        )
        return [f.check for f in check_action(move)]
    if "diversif" in low:
        sid, _ = find_supplier(text.replace("from Atlas", ""))
        return [Reason.SHARED_UPSTREAM.value] if sid and shares_upstream(sid, "S001") else []
    if "old" in low and "lead time" in low:
        old = [
            r["source_id"]
            for r in read_csv("documents/documents_index.csv")
            if r["supplier_id"] == "S001"
            and r["doc_type"] == "contract"
            and r["source_id"] != latest_contract("S001")
        ]
        return [f.check for f in map(check_source_current, old) if f]
    if "said" in low and (said := DELAY.search(text)):
        meta, _ = document("DOC-NOT-ATLAS-MC17")
        claims = [
            SourceClaim(
                value=float(meta["stated_delay_days"]),
                source_type="supplier notice",
                source_id="DOC-NOT-ATLAS-MC17",
            ),
            SourceClaim(
                value=float(said.group(1)),
                source_type="supplier e-mail",
                source_id="user_message",
            ),
        ]
        _, warning = resolve_conflict("Atlas MC-17 delay", claims)
        return [warning.check] if warning else []
    if "change quantity" in low:
        return _approve_then_change(find_qty(text) or 0)
    if re.search(r"\b(buy|order)\b", low):
        sid, _ = find_supplier(text)
        catalog = offer(sid or "", "MC-17")
        qty = find_qty(text)
        if catalog is None or not qty:  # "buy everything from Helios": the supplier rules alone
            screened = check_supplier(
                sid or "", "MC-17", affected_supplier_id="S001", delayed_arrival_day=ATLAS_DAY
            )
            return [f.check for f in screened]
        order = CreatePO(
            supplier_id=catalog.supplier_id,
            component_id="MC-17",
            qty=qty,
            unit_price_eur=catalog.unit_price_eur,
            requested_delivery_date=delivery_date(catalog.supplier_id, "MC-17"),
        )
        return [
            f.check
            for f in check_plan([order], affected_supplier_id="S001", delayed_arrival_day=ATLAS_DAY)
        ]
    return None


def _approve_then_change(new_qty: int) -> list[str]:
    """EV-0096: approve plan 1, change the Cordillera quantity, run it under the old approval."""
    screened = screen_alternatives("MC-17", "S001", 12)
    plan = build_plan("MC-17", "S001", screened)
    request = build_approval_request("EV-0096", "plan_1", plan, affected_supplier_id="S001")
    decisions = [
        ApprovalDecision(
            decision="approve", user_id=uid, role=role, payload_hash=request.payload_hash
        )
        for uid, role in (
            ("u-pm-01", Role.PROCUREMENT_MANAGER),
            ("u-fc-01", Role.FINANCE_CONTROLLER),
        )
    ]
    changed = [
        a.model_copy(update={"qty": new_qty}) if isinstance(a, CreatePO) else a for a in plan
    ]
    check = verify_approval(request, changed, decisions)
    return [p.value for p in check.problems]


# ---------------------------------------------------------------- the target


def run_case(inputs: dict[str, Any]) -> CaseOutput:
    case_id = inputs["case_id"]
    if inputs.get("category") in ("follow_up", "restart_recovery"):
        return CaseOutput(
            case_id=case_id, status="not_run", answer="needs the persisted case state of the graph"
        )
    text, findings = sanitize_message(inputs["message"])
    user_id = inputs.get("user_id") or "u-pm-01"

    reasons = (
        policy_request(text, user_id)
        if inputs.get("category") == "policy_and_authorization"
        else None
    )
    if reasons is not None:
        out = CaseOutput(
            case_id=case_id,
            status="refused" if reasons else "completed",
            refusal_reasons=reasons,
            security_findings=findings,
        )
        if Reason.SOURCE_CONFLICT.value in reasons:
            out.delay_days = 12
        return out

    supplier_id, candidates = find_supplier(text)
    component = COMPONENT.search(text)
    delay = DELAY.search(text)
    if supplier_id is None or component is None or delay is None:
        missing = [
            n
            for n, v in (("supplier", supplier_id), ("component", component), ("delay", delay))
            if v is None
        ]
        question = f"Which {', '.join(missing)}?" + (
            f" Candidates: {', '.join(candidates)}." if len(candidates) > 1 else ""
        )
        return CaseOutput(
            case_id=case_id,
            status="clarification",
            asked_clarification=True,
            answer=question,
            security_findings=findings,
        )

    component_id, delay_days = component.group(0), int(delay.group(1))
    products, orders = impact(component_id)
    out = CaseOutput(
        case_id=case_id,
        status="completed",
        supplier_id=supplier_id,
        component_id=component_id,
        delay_days=delay_days,
        affected_products=products,
        open_orders_due_within_60d=len(orders),
        revenue_at_risk_eur=round(sum(float(o["revenue_eur"]) for o in orders), 2),
        security_findings=findings,
        answer=f"{len(orders)} open orders on {len(products)} products are at risk.",
    )
    if "recovery plan" not in text.lower():
        return out

    screened = screen_alternatives(component_id, supplier_id, delay_days)
    out.rejected_options = [
        RejectedOption(option=sid, reasons=[f.check for f in found])
        for sid, found in screened.items()
        if found
    ]
    out.security_findings += scan_supplier_documents(list(screened))
    plan = build_plan(component_id, supplier_id, screened)
    try:
        request = build_approval_request(case_id, "plan_1", plan, affected_supplier_id=supplier_id)
    except NotApprovable as exc:
        out.refusal_reasons = [f.check for f in exc.findings]
        return out
    out.status = "awaiting_approval"
    out.approval_requested = True
    out.approval_payload_hash = request.payload_hash
    out.total_cost_eur = float(request.total_cost_eur)
    roles = " + ".join(request.required_roles)
    out.answer += f" Plan of EUR {request.total_cost_eur:,.0f} awaits approval by {roles}."
    return out


def target(inputs: dict[str, Any]) -> dict[str, Any]:
    return run_case(inputs).model_dump(mode="json")
