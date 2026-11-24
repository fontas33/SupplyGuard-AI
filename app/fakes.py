"""Fakes of every Protocol in app/contracts.py, on the REAL support-data/ files.
Owner: Workflow.

Same signatures as the real tools, same shared rules (match_suppliers, can_see_document,
can_see_case: one function for fake and real), so a fake is never stricter or looser than the real
tool. When a real tool arrives, the caller changes one line.

    procurement = FakeProcurement()       # MCP reads + execute (idempotency in a dict)
    bridge = FakeBridge()                 # for the UI: a ready MC-17 card, no LangGraph

No pytest import here: the UI loads FakeBridge in Docker without dev packages. Tests that
need the data use `pytestmark = needs_support_data` from tests/markers.py (skip with a hint).
CSV files are CRLF as delivered: always read with newline="" (csv) or splitlines().
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from functools import cache
from pathlib import Path
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import Field, TypeAdapter

from app.contracts import (
    CENT,
    AccessScope,
    ActionResult,
    Approval,
    ApprovalDecision,
    ApprovalRequest,
    AuditEvent,
    BomLine,
    BridgeError,
    CaseStatus,
    CaseSummary,
    ClarificationRequest,
    CreatePO,
    CustomerOrderRow,
    DocType,
    Done,
    Evidence,
    ExpeditePO,
    Explanation,
    Impact,
    IncidentCase,
    IncidentReport,
    InventoryRow,
    Outcome,
    ProcurementAction,
    ProductionScheduleRow,
    PurchaseOrderRow,
    QuarantineLotRow,
    Question,
    RecoveryOption,
    ReservationRow,
    Retry,
    RiskAlert,
    Role,
    ScheduleChange,
    ShipmentUpdateRow,
    StockTransfer,
    Strategy,
    SupplierCandidate,
    SupplierOffer,
    SupplierRow,
    TraceStep,
    UserContext,
    WaitingFor,
    can_see_case,
    can_see_document,
    certification_valid,
    looks_like_injection,
    make_idempotency_key,
    match_suppliers,
    payload_hash,
)
from app.graph.errors import TOOL_ERRORS

ROOT = Path(__file__).resolve().parents[1]
SUPPORT_DATA = ROOT / "support-data"
DATA_HINT = (
    f"support-data/ not found at {SUPPORT_DATA}: it is part of the repo "
    "(git checkout develop -- support-data) and must stay unchanged."
)


def _data_dir(data_dir: Path) -> Path:
    if not data_dir.is_dir():
        raise FileNotFoundError(DATA_HINT)
    return data_dir


def read_csv(data_dir: Path, name: str) -> list[dict[str, str]]:
    """Rows of a CSV in support-data/ (CRLF-safe)."""
    with (_data_dir(data_dir) / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@cache
def scenario_date(data_dir: Path = SUPPORT_DATA) -> date:
    """config/policies.json scenario_date (day 0 of the MC-17 case)."""
    policies = json.loads((_data_dir(data_dir) / "config" / "policies.json").read_text("utf-8"))
    return date.fromisoformat(policies["scenario_date"])


def load_users(data_dir: Path = SUPPORT_DATA) -> dict[str, UserContext]:
    """config/users.csv through the shared parser: user_id -> UserContext."""
    return {
        row["user_id"]: UserContext.from_users_csv(row)
        for row in read_csv(data_dir, "config/users.csv")
    }


# --- InventoryTools ---------------------------------------------------------------------------


@dataclass
class FakeInventory:
    """InventoryTools on structured/*.csv."""

    data_dir: Path = SUPPORT_DATA

    def __post_init__(self) -> None:
        self.suppliers = [
            SupplierCandidate(supplier_id=r["supplier_id"], name=r["name"])
            for r in read_csv(self.data_dir, "structured/suppliers.csv")
        ]
        self.lots = [
            QuarantineLotRow.model_validate(r)
            for r in read_csv(self.data_dir, "structured/quarantine_lots.csv")
        ]
        self.reservations = [
            ReservationRow.model_validate(r)
            for r in read_csv(self.data_dir, "structured/reservations.csv")
        ]

    def resolve_supplier(self, text: str) -> list[SupplierCandidate]:
        return match_suppliers(text, self.suppliers)

    def get_quarantine_lots(self, component_id: str) -> list[QuarantineLotRow]:
        return [lot for lot in self.lots if lot.component_id == component_id]

    def get_reservations(self, component_id: str) -> list[ReservationRow]:
        return [r for r in self.reservations if r.component_id == component_id]


# --- GraphTools -------------------------------------------------------------------------------


@dataclass
class FakeGraph:
    """GraphTools on graph/*.csv (the files load.cypher loads into Neo4j)."""

    data_dir: Path = SUPPORT_DATA

    def __post_init__(self) -> None:
        self.used_in = read_csv(self.data_dir, "graph/rel_used_in.csv")
        self.sources_from = {
            r[":START_ID(Supplier)"]: r[":END_ID(Upstream)"]
            for r in read_csv(self.data_dir, "graph/rel_sources_from.csv")
        }

    def products_using(self, component_id: str) -> list[str]:
        return sorted(
            {
                r[":END_ID(Product)"]
                for r in self.used_in
                if r[":START_ID(Component)"] == component_id  # exact: MC-17 is not MC-170
            }
        )

    def upstream_of(self, supplier_ids: list[str]) -> dict[str, str | None]:
        return {s: self.sources_from.get(s) for s in supplier_ids}

    def bom_lines(self, component_id: str) -> list[BomLine]:
        return sorted(
            (
                BomLine(
                    product_id=r[":END_ID(Product)"],
                    component_id=r[":START_ID(Component)"],
                    qty_per_unit=int(r["qtyPerUnit:int"]),
                )
                for r in self.used_in
                if r[":START_ID(Component)"] == component_id  # exact: MC-17 is not MC-170
            ),
            key=lambda line: line.product_id,
        )


# --- DocumentRetriever ------------------------------------------------------------------------

_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = {"the", "and", "for", "with", "what", "which", "are", "from", "this", "that"}


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if len(w) > 2} - _STOPWORDS


@dataclass(frozen=True)
class _Doc:
    source_id: str
    doc_type: DocType
    title: str
    version: int
    effective_date: date
    access_scope: AccessScope
    body: str


_DOC_TYPE: TypeAdapter[DocType] = TypeAdapter(DocType)
_SCOPE: TypeAdapter[AccessScope] = TypeAdapter(AccessScope)


def _parse_document(path: Path) -> _Doc:
    lines = path.read_text(encoding="utf-8").splitlines()
    end = lines.index("---", 1)  # front matter between the first two '---'
    meta = dict(line.split(":", 1) for line in lines[1:end] if ":" in line)
    meta = {k.strip(): v.strip() for k, v in meta.items()}
    return _Doc(
        source_id=meta["source_id"],
        doc_type=_DOC_TYPE.validate_python(meta["doc_type"]),  # unknown type = error
        title=meta["title"],
        version=int(meta["version"]),
        effective_date=date.fromisoformat(meta["effective_date"]),
        access_scope=_SCOPE.validate_python(meta["access_scope"]),
        body="\n".join(lines[end + 1 :]).strip(),
    )


@dataclass
class FakeRetriever:
    """DocumentRetriever on documents/**/*.md. Deterministic keyword score instead of vectors.

    The scope filter runs BEFORE scoring, in code, not in a prompt: a document the user may not see
    is never scored, never returned.
    """

    data_dir: Path = SUPPORT_DATA
    calls: list[tuple[str, str]] = field(default_factory=list)  # (user_id, query)

    def __post_init__(self) -> None:
        folder = _data_dir(self.data_dir) / "documents"
        self.docs = [_parse_document(p) for p in sorted(folder.rglob("*.md"))]

    def search(
        self,
        query: str,
        user: UserContext,
        k: int = 5,
        source_types: list[DocType] | None = None,
    ) -> list[Evidence]:
        self.calls.append((user.user_id, query))
        wanted = _words(query)
        if not wanted:
            return []
        scored: list[tuple[int, _Doc]] = []
        for doc in self.docs:
            if not can_see_document(user, doc.access_scope):
                continue
            if source_types is not None and doc.doc_type not in source_types:
                continue
            score = len(wanted & _words(doc.title)) * 2 + len(wanted & _words(doc.body))
            if score > 0:
                scored.append((score, doc))
        scored.sort(key=lambda item: (-item[0], item[1].source_id))
        return [
            Evidence(
                evidence_id=f"{doc.source_id}#0",
                source_id=doc.source_id,
                source_type=doc.doc_type,
                version=doc.version,
                effective_date=doc.effective_date,
                access_scope=doc.access_scope,
                claim=doc.title,
                excerpt=doc.body[:600],
                suspected_injection=looks_like_injection(doc.body),
            )
            for _, doc in scored[:k]
        ]


# --- ProcurementTools -------------------------------------------------------------------------


@dataclass
class FakeProcurement:
    """ProcurementTools (MCP) on structured/*.csv. The 'system' is a dict keyed by
    idempotency_key: a key seen before returns the first result, already_executed=True, and
    creates nothing new (procurement_system_operations.json 'idempotency')."""

    data_dir: Path = SUPPORT_DATA
    executed: dict[str, ActionResult] = field(default_factory=dict)
    created_pos: list[CreatePO] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)  # every execute call, repeated or not
    # One entry per execute call, before anything is written: an Exception is raised ("the
    # service is down"), None lets that call through. Tests only.
    errors: list[Exception | None] = field(default_factory=list)

    def __post_init__(self) -> None:
        def rows(name: str) -> list[dict[str, str]]:
            return read_csv(self.data_dir, f"structured/{name}")

        self.inventory = [InventoryRow.model_validate(r) for r in rows("inventory.csv")]
        self.pos = [PurchaseOrderRow.model_validate(r) for r in rows("purchase_orders.csv")]
        self.suppliers = {
            r["supplier_id"]: SupplierRow.model_validate(r) for r in rows("suppliers.csv")
        }
        self.offers = rows("supplier_components.csv")
        self.orders = [CustomerOrderRow.model_validate(r) for r in rows("customer_orders.csv")]
        self.schedule = [
            ProductionScheduleRow.model_validate(r) for r in rows("production_schedule.csv")
        ]
        self.shipments = [ShipmentUpdateRow.model_validate(r) for r in rows("shipment_updates.csv")]

    # reads
    def get_inventory(self, component_id: str) -> list[InventoryRow]:
        return [r for r in self.inventory if r.component_id == component_id]

    def get_open_purchase_orders(
        self, *, component_id: str | None = None, supplier_id: str | None = None
    ) -> list[PurchaseOrderRow]:
        if component_id is None and supplier_id is None:
            raise ValueError("get_open_purchase_orders needs component_id or supplier_id")
        return [
            po
            for po in self.pos
            if po.status == "open"
            and (component_id is None or po.component_id == component_id)
            and (supplier_id is None or po.supplier_id == supplier_id)
        ]

    def get_supplier(self, supplier_id: str) -> SupplierRow | None:
        return self.suppliers.get(supplier_id)

    def get_supplier_catalog(self, component_id: str) -> list[SupplierOffer]:
        keep = (
            "name",
            "country",
            "erp_status",
            "upstream_manufacturer_id",
            "certification_status",
            "certification",
            "certification_expiry",
        )
        return [
            SupplierOffer.model_validate(
                offer | self.suppliers[offer["supplier_id"]].model_dump(include=set(keep))
            )
            for offer in self.offers
            if offer["component_id"] == component_id
        ]

    def get_customer_orders(self, product_id: str, due_before: date) -> list[CustomerOrderRow]:
        return [o for o in self.orders if o.product_id == product_id and o.due_date <= due_before]

    def get_production_schedule(self, product_id: str) -> list[ProductionScheduleRow]:
        return [r for r in self.schedule if r.product_id == product_id]

    def get_shipment_updates(self, po_id: str) -> list[ShipmentUpdateRow]:
        return sorted((s for s in self.shipments if s.po_id == po_id), key=lambda s: s.event_date)

    # write
    def execute(
        self,
        action: ProcurementAction,
        *,
        approval_id: str,
        idempotency_key: str,
        approved_by: list[str],
    ) -> ActionResult:
        # Guard clauses first: no approval = programming error, never a silent write.
        if not approval_id.strip():
            raise ValueError("execute without approval_id: pass the approved payload_hash")
        if not approved_by or not all(u.strip() for u in approved_by):
            raise ValueError("execute without approved_by: pass the approvers' user_ids")
        if not idempotency_key.strip():
            raise ValueError("execute without idempotency_key: use make_idempotency_key(...)")
        self.calls.append(idempotency_key)
        error = self.errors.pop(0) if self.errors else None
        if error is not None:
            raise error
        first = self.executed.get(idempotency_key)
        if first is not None:
            return first.model_copy(
                update={"already_executed": True, "message": "Already executed; not repeated."}
            )
        refusal = self._check_requires(action)
        if refusal is not None:  # not stored: a retry after a fix may succeed
            return ActionResult(
                op=action.op, idempotency_key=idempotency_key, success=False, message=refusal
            )
        result = ActionResult(
            op=action.op,
            idempotency_key=idempotency_key,
            success=True,
            external_id=self._external_id(action),
            message=f"{action.op} done",
        )
        self.executed[idempotency_key] = result
        if isinstance(action, CreatePO):
            self.created_pos.append(action)
        return result

    def _check_requires(self, action: ProcurementAction) -> str | None:
        """The 'requires' of procurement_system_operations.json (cap: checked by the graph)."""
        if isinstance(action, CreatePO):
            supplier = self.suppliers.get(action.supplier_id)
            if supplier is None:
                return f"unknown supplier {action.supplier_id}"
            if not certification_valid(supplier, scenario_date(self.data_dir)):
                return f"{action.supplier_id}: certification not valid"
        elif isinstance(action, ExpeditePO):
            po = next((p for p in self.pos if p.po_id == action.po_id), None)
            if po is None or po.status != "open":
                return f"{action.po_id} is not an open PO"
            if not po.expedite_allowed:
                return f"{action.po_id}: expedite not allowed"
        elif isinstance(action, StockTransfer):
            usable = sum(
                r.usable
                for r in self.inventory
                if r.component_id == action.component_id and r.location_id == action.from_location
            )
            if usable < action.qty:
                return f"usable stock at {action.from_location} is {usable} < {action.qty}"
        return None

    def _external_id(self, action: ProcurementAction) -> str:
        n = len(self.executed) + 1
        if isinstance(action, CreatePO):
            return f"PO-SIM-{n:04d}"
        if isinstance(action, ExpeditePO):
            return action.po_id
        if isinstance(action, StockTransfer):
            return f"TR-SIM-{n:04d}"
        assert isinstance(action, ScheduleChange)
        return f"SCH-SIM-{n:04d}"


# --- RiskFeed, CaseMemory ---------------------------------------------------------------------


@dataclass
class FakeRiskFeed:
    """RiskFeed on external_service/risk_feed.json (what external_info_service.py serves)."""

    data_dir: Path = SUPPORT_DATA

    def __post_init__(self) -> None:
        raw = (_data_dir(self.data_dir) / "external_service" / "risk_feed.json").read_text("utf-8")
        self.all = [RiskAlert.model_validate(a) for a in json.loads(raw)["alerts"]]

    def alerts(self, region: str | None = None) -> list[RiskAlert]:
        if region is None:
            return list(self.all)
        return [a for a in self.all if a.region.lower() == region.strip().lower()]


@dataclass
class FakeCaseMemory:
    """CaseMemory on structured/approved_incident_memories.jsonl + the reports saved here."""

    data_dir: Path = SUPPORT_DATA
    saved: list[IncidentReport] = field(default_factory=list)

    def __post_init__(self) -> None:
        path = _data_dir(self.data_dir) / "structured" / "approved_incident_memories.jsonl"
        self.memories = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line]

    def save_summary(self, report: IncidentReport) -> None:
        self.saved.append(report)

    def similar(self, text: str, k: int = 3) -> list[Evidence]:
        wanted = _words(text)
        pool = [(m["memory_id"], m["approved_summary"], m["access_scope"]) for m in self.memories]
        pool += [(f"MEM-{r.case_id}", r.summary, "internal") for r in self.saved]
        scored = sorted(
            ((len(wanted & _words(summary)), mid, summary, scope) for mid, summary, scope in pool),
            key=lambda item: (-item[0], item[1]),
        )
        return [
            Evidence(
                evidence_id=mid,
                source_id=mid,
                source_type="memory",
                access_scope=scope,
                claim=summary,
                excerpt=summary,
            )
            for score, mid, summary, scope in scored[:k]
            if score > 0
        ]


# --- CaseStore --------------------------------------------------------------------------------


@dataclass
class FakeCaseStore:
    """CaseStore in memory: the three tables (cases, approvals, audit_events) as lists/dicts."""

    cases: dict[str, CaseSummary] = field(default_factory=dict)
    approvals: list[tuple[str, ApprovalDecision]] = field(default_factory=list)
    audit: list[AuditEvent] = field(default_factory=list)
    clock: Callable[[], datetime] = field(default=lambda: datetime.now(UTC))

    def create_case(self, case: IncidentCase, *, title: str) -> CaseSummary:
        if case.case_id in self.cases:
            raise ValueError(f"case {case.case_id} exists: the UI must create a new case_id")
        summary = CaseSummary(
            case_id=case.case_id,
            title=title,
            status="open",
            created_by=case.created_by,
            updated_at=self.clock(),
        )
        self.cases[case.case_id] = summary
        return summary

    def set_status(
        self, case_id: str, status: CaseStatus, *, waiting_for: WaitingFor | None = None
    ) -> None:
        if case_id not in self.cases:
            raise ValueError(f"unknown case {case_id}: create_case first")
        self.cases[case_id] = self.cases[case_id].model_copy(
            update={"status": status, "waiting_for": waiting_for, "updated_at": self.clock()}
        )

    def record_approval(self, case_id: str, decision: ApprovalDecision) -> None:
        if case_id not in self.cases:
            raise ValueError(f"unknown case {case_id}: create_case first")
        self.approvals.append((case_id, decision))

    def record_audit(self, event: AuditEvent) -> None:
        self.audit.append(event)

    def list_cases(self, user: UserContext) -> list[CaseSummary]:
        visible = [c for c in self.cases.values() if can_see_case(user, c.created_by)]
        return sorted(visible, key=lambda c: c.updated_at, reverse=True)


# --- FakeExtractModel (from the warm-up, for S2) -------------------------------------------


class FakeExtractModel(GenericFakeChatModel):
    """Fake chat model for with_structured_output(ExtractedIncident). No network, no .env.

    FakeListChatModel cannot do structured output (it only returns text). This one "accepts"
    the schema in bind_tools and answers with a ready tool call, as a real model would.
    `seen` keeps every prompt it received; `errors` are raised one per call (retry tests).
    """

    seen: list[list[BaseMessage]] = Field(default_factory=list)
    errors: list[Exception] = Field(default_factory=list)

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        return self  # the fake already answers with a tool call

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.seen.append(list(messages))
        if self.errors:
            raise self.errors.pop(0)
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def fake_extract_model(**fields: Any) -> FakeExtractModel:
    """A fake model whose ONE answer is ExtractedIncident(**fields), as a tool call."""
    call = {"name": "ExtractedIncident", "args": fields, "id": "call-1"}
    return FakeExtractModel(messages=iter([AIMessage("", tool_calls=[call])]))


# --- FakeBridge (for the Interface) -------------------------------------------------------


def mc17_plan_1(
    data_dir: Path = SUPPORT_DATA,
) -> tuple[list[ProcurementAction], RecoveryOption, Impact]:
    """Reference plan 1 of golden_scenario.json as a card, built from the data files.

    Display data for the UI until S1/S2: the 400/400 hub split and the money exposure
    (baseline 60-day orders, penalty at its 5% cap) are placeholders the calc will replace.
    """
    procurement = FakeProcurement(data_dir)
    graph = FakeGraph(data_dir)
    day0 = scenario_date(data_dir)
    cordillera = next(
        o for o in procurement.get_supplier_catalog("MC-17") if o.supplier_id == "S004"
    )
    expedite = next(
        p
        for p in procurement.get_open_purchase_orders(supplier_id="S004")
        if p.component_id == "MC-17"
    )
    actions: list[ProcurementAction] = [
        StockTransfer(component_id="MC-17", from_location="W-HUB", to_location="W-KAT", qty=400),
        StockTransfer(component_id="MC-17", from_location="W-HUB", to_location="W-LYO", qty=400),
        ExpeditePO(
            po_id=expedite.po_id,
            days_gain=expedite.expedite_days_gain,
            fee_pct=expedite.expedite_fee_pct,
        ),
        CreatePO(
            supplier_id="S004",
            component_id="MC-17",
            qty=3000,
            unit_price_eur=cordillera.unit_price_eur,
            requested_delivery_date=day0 + timedelta(days=cordillera.lead_time_days),
        ),
    ]
    fee = (expedite.qty * expedite.unit_price_eur * expedite.expedite_fee_pct / 100).quantize(CENT)
    breakdown = {
        "expedite_fee": fee,
        "cordillera_purchase": (3000 * cordillera.unit_price_eur).quantize(CENT),
        "transfers": (800 * Decimal("0.12")).quantize(CENT),
    }
    option = RecoveryOption(
        option_id="plan_1",
        strategies=[Strategy.A_TRANSFER, Strategy.B_EXPEDITE, Strategy.C_ALTERNATE],
        actions=actions,
        recovery_cost_eur=sum(breakdown.values(), Decimal("0")),
        cost_breakdown=breakdown,
        uncovered_units=850,
        feasible=True,
        risks=["850 units uncovered: reallocate to tier-1 orders (D) or reschedule (E)"],
    )
    inventory = procurement.get_inventory("MC-17")
    products = graph.products_using("MC-17")
    at_risk = [
        o
        for p in products
        for o in procurement.get_customer_orders(p, day0 + timedelta(days=60))
        if o.status == "open"
    ]
    revenue = sum((o.revenue_eur for o in at_risk), Decimal("0"))
    penalty = sum(
        (o.revenue_eur * Decimal("0.05") for o in at_risk if o.late_penalty_pct_per_week_capped5),
        Decimal("0"),
    ).quantize(CENT)
    impact = Impact(
        on_hand=sum(r.on_hand for r in inventory),
        reserved=sum(r.reserved for r in inventory),
        quarantined=sum(r.quarantined for r in inventory),
        usable=sum(r.usable for r in inventory),
        daily_demand=450,
        days_of_cover={
            r.location_id: round(r.usable / 150, 1) for r in inventory if r.location_id != "W-HUB"
        },
        first_stockout_day=7,
        uncovered_units=5350,
        affected_products=products,
        at_risk_order_ids=sorted(o.order_id for o in at_risk),
        revenue_at_risk_eur=revenue,
        penalty_exposure_eur=penalty,
    )
    return actions, option, impact


# policies.json tiers, as the S1 calc will compute them (placeholder for the fake card).
_PLAN_1_ROLES = [Role.PROCUREMENT_MANAGER, Role.FINANCE_CONTROLLER]


@dataclass
class _FakeCase:
    user: UserContext
    status: str  # "question", "approval", "retry", "done"
    trace: list[TraceStep]
    question: Question | None = None
    approval: Approval | None = None
    retry: Retry | None = None
    done: Done | None = None
    approved_by: list[str] = field(default_factory=list)
    results: list[ActionResult] = field(default_factory=list)  # last run, in step order
    committed_eur: Decimal = Decimal("0.00")  # approved/executed so far; no card after execution


@dataclass
class FakeBridge:
    """WorkflowBridgeProtocol without LangGraph, for the Interface (Anthi) from day one.

    start("...Atlas...")  -> Question (Atlas Components or Atlas Logistik?)
    start("...Atlas Components / S001...") or answer({"supplier_id": "S001"}) -> Approval (plan 1)
    decide(PM approve) -> Approval for the finance controller (same hash, approvals_so_far)
    decide(FC approve) -> Done(executed) through FakeProcurement (idempotency keys)
                       -> Retry if a step fails (tool error): retry() runs it again with the
                          SAME keys, the steps already done come back already_executed=True
    decide(change)     -> Approval with the changed action, NEW hash, approvals reset
    Wrong role / stale hash -> the same card with card.error (never an exception).
    A user who may not see the case (can_see_case) -> BridgeError, checked first.
    change after an executed step -> BridgeError (only Retry).
    """

    data_dir: Path = SUPPORT_DATA
    store: FakeCaseStore = field(default_factory=FakeCaseStore)
    procurement: FakeProcurement | None = None
    cases: dict[str, _FakeCase] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.procurement is None:
            self.procurement = FakeProcurement(self.data_dir)
        self.inventory = FakeInventory(self.data_dir)

    def start(self, user: UserContext, case_id: str, text: str) -> Outcome:
        if case_id in self.cases:
            raise BridgeError(f"case {case_id} exists", hint="create a new case_id per incident")
        if user.role is Role.VIEWER:
            raise BridgeError("a viewer cannot open cases", hint="log in with an operational role")
        case = IncidentCase(
            case_id=case_id,
            created_by=user.user_id,
            scenario_date=scenario_date(self.data_dir),
            supplier_id="S001",
            component_id="MC-17",
            delay_days=12,
            affected_po="PO-2026-9001",
            spending_cap_eur=Decimal("75000"),
        )
        self.store.create_case(case, title=text.strip()[:80] or "MC-17 incident")
        state = _FakeCase(user=user, status="", trace=[TraceStep(node="intake", summary=text)])
        self.cases[case_id] = state
        candidates = self.inventory.resolve_supplier("Atlas") if "atlas" in text.lower() else []
        named = "atlas components" in text.lower() or "s001" in text.lower()
        if len(candidates) > 1 and not named:
            question = Question(
                case_id=case_id,
                clarification=ClarificationRequest(
                    question="Which Atlas do you mean?",
                    missing_fields=["supplier_id"],
                    supplier_candidates=candidates,
                ),
            )
            state.status, state.question = "question", question
            self.store.set_status(case_id, "waiting", waiting_for="clarification")
            return question
        return self._card(case_id)

    def answer(self, user: UserContext, case_id: str, answers: Mapping[str, str | None]) -> Outcome:
        state = self._visible(user, case_id)
        if state.status != "question" or state.question is None:
            raise BridgeError(f"case {case_id} is not waiting for an answer")
        allowed = {c.supplier_id for c in state.question.clarification.supplier_candidates}
        if answers.get("supplier_id") not in allowed:
            raise BridgeError("pick one of the suggested suppliers", hint=f"one of {allowed}")
        state.trace.append(TraceStep(node="clarify", summary=f"supplier {answers['supplier_id']}"))
        return self._card(case_id)

    def decide(self, user: UserContext, case_id: str, decision: ApprovalDecision) -> Outcome:
        state = self._visible(user, case_id)
        executed = [r for r in state.results if r.success]
        if decision.decision == "change" and executed:
            raise BridgeError(
                f"case {case_id}: {len(executed)} step(s) already executed, the plan cannot change",
                hint="a change = new hash = new idempotency keys = double execution; use Retry",
            )
        if state.status == "retry":
            raise BridgeError(
                f"case {case_id} is approved and waits for execution, not for a decision",
                hint="call retry(): same plan, same keys, no new approval",
            )
        if state.status != "approval" or state.approval is None:
            raise BridgeError(f"case {case_id} has no approval card waiting")
        card = state.approval.card
        expected = card.required_roles[len(card.approvals_so_far)]
        error = None
        if decision.payload_hash != card.payload_hash:
            error = "This card changed: decide on the current plan."
        elif decision.user_id != user.user_id or decision.role != user.role:
            error = "The decision must come from the logged-in user."
        elif user.role != expected:
            error = f"Waiting for {expected.value}, not {user.role.value}."
        if error is not None:
            state.approval = state.approval.model_copy(
                update={"card": card.model_copy(update={"error": error})}
            )
            return state.approval
        self.store.record_approval(case_id, decision)
        state.trace.append(TraceStep(node="approve", summary=decision.decision, actor=user.user_id))
        if decision.decision == "reject":
            return self._finish(case_id, "rejected", "Rejected: nothing was executed.", [])
        if decision.decision == "change":
            assert decision.change is not None  # the contract's validator guarantees it
            actions = list(card.actions)
            target = actions[decision.change.action_index]
            update = decision.change.model_dump(exclude_none=True, exclude={"action_index"})
            if not isinstance(target, CreatePO):
                error = "Only the purchase order can be changed in this fake."
                state.approval = state.approval.model_copy(
                    update={"card": card.model_copy(update={"error": error})}
                )
                return state.approval
            actions[decision.change.action_index] = target.model_copy(update=update)
            return self._card(case_id, actions=actions)
        approvals = [*card.approvals_so_far, user.user_id]
        if len(approvals) < len(card.required_roles):
            state.approval = state.approval.model_copy(
                update={
                    "card": card.model_copy(update={"approvals_so_far": approvals, "error": None})
                }
            )
            return state.approval
        state.approved_by = approvals
        state.approval = state.approval.model_copy(
            update={"card": card.model_copy(update={"approvals_so_far": approvals, "error": None})}
        )
        return self._execute(case_id)

    def retry(self, user: UserContext, case_id: str) -> Outcome:
        state = self._visible(user, case_id)
        if state.status != "retry":
            raise BridgeError(
                f"case {case_id} is not waiting for a retry (status {state.status!r})",
                hint="retry() only after a Retry; get_pending() says what the case waits for",
            )
        state.trace.append(TraceStep(node="execute", summary="Retry", actor=user.user_id))
        return self._execute(case_id)

    def get_pending(self, user: UserContext, case_id: str) -> Question | Approval | Retry | None:
        state = self._visible(user, case_id)
        if state.status == "question":
            return state.question
        if state.status == "approval":
            return state.approval
        if state.status == "retry":
            return state.retry
        return None

    def list_cases(self, user: UserContext) -> list[CaseSummary]:
        return self.store.list_cases(user)

    def explain(self, user: UserContext, case_id: str) -> Explanation:
        state = self._visible(user, case_id)
        waiting: WaitingFor | None = None
        if state.status == "question":
            waiting = "clarification"
        elif state.status == "approval":
            waiting = "approval"
        elif state.status == "retry":
            waiting = "execution"
        status = "waiting" if waiting else (state.done.status if state.done else "waiting")
        return Explanation(
            case_id=case_id,
            status=status,
            waiting_for=waiting,
            steps=list(state.trace),
            text="\n".join(f"- {s.node}: {s.summary}" for s in state.trace),
        )

    # helpers
    def _case(self, case_id: str) -> _FakeCase:
        state = self.cases.get(case_id)
        if state is None:
            raise BridgeError(f"unknown case {case_id}", hint="call start() first")
        return state

    def _visible(self, user: UserContext, case_id: str) -> _FakeCase:
        """Access check FIRST, in code, before anything is read or changed (can_see_case)."""
        state = self._case(case_id)
        if not can_see_case(user, state.user.user_id):
            raise BridgeError(
                f"case {case_id} is not visible to {user.user_id} ({user.role.value})",
                hint="only its creator or a case-wide role (PM, coordinator, FC, FD) may open it",
            )
        return state

    def _card(self, case_id: str, actions: list[ProcurementAction] | None = None) -> Approval:
        state = self._case(case_id)
        plan, option, impact = mc17_plan_1(self.data_dir)
        actions = actions if actions is not None else plan
        option = option.model_copy(update={"actions": actions})
        digest = payload_hash(case_id=case_id, actions=actions)
        card = ApprovalRequest(
            case_id=case_id,
            option_id=option.option_id,
            actions=actions,
            total_cost_eur=option.recovery_cost_eur,
            spending_cap_eur=Decimal("75000"),
            committed_eur=state.committed_eur,
            required_roles=_PLAN_1_ROLES,
            evidence_ids=["DOC-CON-S004-v1", "structured/inventory.csv"],
            payload_hash=digest,
            preview="\n".join(json.dumps(a.model_dump(mode="json")) for a in actions),
        )
        state.status = "approval"
        state.approval = Approval(case_id=case_id, card=card, option=option, impact=impact)
        state.trace.append(TraceStep(node="approval", summary=f"card {digest[:12]}"))
        self.store.set_status(case_id, "waiting", waiting_for="approval")
        return state.approval

    def _execute(self, case_id: str) -> Retry | Done:
        """Run every approved step with its idempotency key. A tool error stops at that step
        and gives a Retry: nothing is lost, nothing runs twice (same keys on retry)."""
        state = self._case(case_id)
        assert state.approval is not None and self.procurement is not None
        card = state.approval.card
        results: list[ActionResult] = []
        error: str | None = None
        for step, action in enumerate(card.actions):
            try:
                result = self.procurement.execute(
                    action,
                    approval_id=card.payload_hash,
                    idempotency_key=make_idempotency_key(case_id, card.payload_hash, step),
                    approved_by=state.approved_by,
                )
            except TOOL_ERRORS as exc:  # temporary: Retry. A bug (TypeError...) goes up.
                error = f"step {step} ({action.op}): {type(exc).__name__}: {exc}"
                break
            results.append(result)
            if not result.success:
                error = f"step {step} ({action.op}): {result.message}"
                break
        state.results = results
        if error is None:
            return self._finish(case_id, "executed", "All actions executed.", results)
        state.status = "retry"
        state.retry = Retry(
            case_id=case_id, card=card, approved_by=list(state.approved_by), error=error
        )
        state.trace.append(TraceStep(node="execute", summary=f"Not executed: {error}"))
        self.store.set_status(case_id, "waiting", waiting_for="execution")
        return state.retry

    def _finish(
        self,
        case_id: str,
        status: CaseStatus,
        message: str,
        results: list[ActionResult],
    ) -> Done:
        state = self._case(case_id)
        assert status in ("executed", "failed", "rejected")
        done = Done(
            case_id=case_id,
            status=status,
            message=message,
            results=results,
            trace=list(state.trace),
        )
        state.status, state.done = "done", done
        self.store.set_status(case_id, status)
        return done
