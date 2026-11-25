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
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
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
    FollowUpAnswer,
    FollowUpKind,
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
    match_suppliers,
)
from app.domain.calc import approval_tier
from app.domain.options import build_options
from app.graph.case_data import collect_case_data
from app.graph.change import PlanChangeError, apply_change
from app.graph.errors import (
    TOOL_ERRORS,
    failed_reason,
    gate_reason,
    internal_error,
    refused_with_status,
)
from app.graph.follow_up import (
    DATA_CHANGED,
    CaseView,
    Waiting,
    answer_protect,
    answer_resume,
    answer_what_if_cap,
    answer_why_rejected,
    check_arguments,
    no_plan,
    stale_answer,
    waits_for_user,
)
from app.graph.plan import CaseReader, action_line, check_plan
from app.graph.policies import load_policies
from app.graph.scope import case_not_available, visible_impact
from app.guardrails.approval import ApprovalRequired, NotApprovable, authorize_execution

ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)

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
class FakeUpstreamRegions:
    """UpstreamRegions (app/graph/case_data.py) on graph/nodes_upstream.csv (U01 -> TW)."""

    data_dir: Path = SUPPORT_DATA

    def __post_init__(self) -> None:
        rows = read_csv(self.data_dir, "graph/nodes_upstream.csv")
        self.country = {r["upstreamId:ID(Upstream)"]: r["country"] or None for r in rows}

    def countries_of(self, upstream_ids: list[str]) -> dict[str, str | None]:
        return {u: self.country.get(u) for u in upstream_ids}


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
    cards: dict[str, ApprovalRequest] = field(default_factory=dict)  # by payload_hash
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

    def save_card(self, card: ApprovalRequest) -> None:
        """Like PostgresCaseStore.save_card: the first card of a payload_hash wins."""
        self.cards.setdefault(card.payload_hash, card)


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


def mc17_case(case_id: str, created_by: str, data_dir: Path = SUPPORT_DATA) -> IncidentCase:
    """The golden incident (GOLD-001 facts): Atlas S001, MC-17, 12 days, PO-2026-9001, cap 75k."""
    return IncidentCase(
        case_id=case_id,
        created_by=created_by,
        scenario_date=scenario_date(data_dir),
        supplier_id="S001",
        component_id="MC-17",
        delay_days=12,
        affected_po="PO-2026-9001",
        spending_cap_eur=Decimal("75000"),
    )


def mc17_plan_1(
    data_dir: Path = SUPPORT_DATA,
) -> tuple[list[ProcurementAction], RecoveryOption, Impact, list[Role]]:
    """Reference plan 1 as the S1 calc builds it (build_options over the fakes), with its
    approval roles from the policies.json tiers. Never hand-written: the hub split is
    KAT 350 / LYO 450 (hub_transfer_split), the cost EUR 30,378.00 -> PM then FC."""
    case = mc17_case("FAKE", "fake", data_dir)
    policies = load_policies(data_dir / "config" / "policies.json")
    data = collect_case_data(
        case=case,
        procurement=FakeProcurement(data_dir),
        inventory=FakeInventory(data_dir),
        graph=FakeGraph(data_dir),
        risk=FakeRiskFeed(data_dir),
        regions=FakeUpstreamRegions(data_dir),
        policies=policies,
    )
    option = next(o for o in build_options(data.inputs) if o.option_id == "plan_1")
    roles = approval_tier(option.recovery_cost_eur, policies.tiers)
    return list(option.actions), option, data.impact, roles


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
    decisions: list[ApprovalDecision] = field(default_factory=list)  # of THIS card (last gate)
    results: list[ActionResult] = field(default_factory=list)  # last run, in step order
    committed_eur: Decimal = Decimal("0.00")  # approved/executed so far; no card after execution


def _shown(user: UserContext, outcome: Approval) -> Approval:
    """The scope filter of the real bridge (app/graph/scope.py): penalty None without
    finance-confidential. Same function, so both bridges show the same thing."""
    return outcome.model_copy(update={"impact": visible_impact(user, outcome.impact)})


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
        self.policies = load_policies(self.data_dir / "config" / "policies.json")
        # The graph's reader over fresh fakes (reads only; self.procurement keeps the writes).
        self.read = CaseReader(
            FakeProcurement(self.data_dir),
            self.inventory,
            FakeGraph(self.data_dir),
            FakeRiskFeed(self.data_dir),
            FakeUpstreamRegions(self.data_dir),
            self.policies,
        )

    def start(self, user: UserContext, case_id: str, text: str) -> Outcome:
        if user.role is Role.VIEWER:
            raise BridgeError("a viewer cannot open cases", hint="log in with an operational role")
        if case_id in self.cases:  # same text as a hidden case: no hint that the id exists
            raise case_not_available(user, case_id, "start() on a case_id in use")
        case = mc17_case(case_id, user.user_id, self.data_dir)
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
        return _shown(user, self._card(case_id))

    def answer(self, user: UserContext, case_id: str, answers: Mapping[str, str | None]) -> Outcome:
        state = self._visible(user, case_id)
        if state.status != "question" or state.question is None:
            raise BridgeError(f"case {case_id} is not waiting for an answer")
        allowed = {c.supplier_id for c in state.question.clarification.supplier_candidates}
        if answers.get("supplier_id") not in allowed:
            raise BridgeError("pick one of the suggested suppliers", hint=f"one of {allowed}")
        state.trace.append(TraceStep(node="clarify", summary=f"supplier {answers['supplier_id']}"))
        return _shown(user, self._card(case_id))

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
            return _shown(user, state.approval)
        self.store.record_approval(case_id, decision)
        if decision.decision == "approve":
            state.decisions.append(decision)
        state.trace.append(TraceStep(node="approve", summary=decision.decision, actor=user.user_id))
        if decision.decision == "reject":
            return self._finish(case_id, "rejected", "Rejected: nothing was executed.", [])
        if decision.decision == "change":
            assert decision.change is not None  # the contract's validator guarantees it
            try:  # the same pure function as the graph: each field only on its action
                actions = apply_change(card.actions, decision.change)
            except PlanChangeError as exc:
                state.approval = state.approval.model_copy(
                    update={"card": card.model_copy(update={"error": str(exc)})}
                )
                return _shown(user, state.approval)
            return _shown(user, self._card(case_id, actions=actions))
        approvals = [*card.approvals_so_far, user.user_id]
        if len(approvals) < len(card.required_roles):
            state.approval = state.approval.model_copy(
                update={
                    "card": card.model_copy(update={"approvals_so_far": approvals, "error": None})
                }
            )
            return _shown(user, state.approval)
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
        if state.status == "approval" and state.approval is not None:
            return _shown(user, state.approval)
        if state.status == "retry":
            return state.retry
        return None

    def list_cases(self, user: UserContext) -> list[CaseSummary]:
        return self.store.list_cases(user)

    def follow_up(
        self,
        user: UserContext,
        case_id: str | None,
        question: FollowUpKind,
        *,
        supplier: str | None = None,
        new_cap_eur: Decimal | None = None,
    ) -> FollowUpAnswer:
        """The same answers as WorkflowBridge.follow_up (the same functions of
        app/graph/follow_up.py), read-only. One difference, said here: the fake tools do not
        change when the fake executes, so after an execution WHAT_IF_CAP / PROTECT answer
        data_changed directly, as the real tables (written by the MCP) make the real bridge do."""
        check_arguments(question, case_id, supplier, new_cap_eur)
        if question is FollowUpKind.RESUME_LATEST:
            return answer_resume(self._waiting_for(user))
        assert case_id is not None  # check_arguments
        state = self._visible(user, case_id)
        if state.approval is None:
            raise no_plan(case_id)
        card = state.approval.card
        case = mc17_case(case_id, state.user.user_id, self.data_dir)
        data = self.read(case, committed_eur=card.committed_eur)
        options = build_options(data.inputs)
        base = next(o for o in options if o.option_id == card.option_id)
        view = CaseView(
            case=case,
            card=card,
            calc_actions=base.actions,
            rejected_reasons=[r for o in options for r in o.rejected_reasons],
        )
        if question is FollowUpKind.WHY_REJECTED:
            assert supplier is not None  # check_arguments
            return answer_why_rejected(view, data, supplier)
        if any(r.success for r in state.results):
            return stale_answer(question, case_id, DATA_CHANGED)
        if question is FollowUpKind.WHAT_IF_CAP:
            assert new_cap_eur is not None  # check_arguments
            return answer_what_if_cap(view, data, new_cap_eur, self.policies, user)
        return answer_protect(view, data, user)

    def _waiting_for(self, user: UserContext) -> list[tuple[CaseSummary, Waiting]]:
        """The visible cases that wait for THIS user now (as WorkflowBridge._waiting_for)."""
        found: list[tuple[CaseSummary, Waiting]] = []
        for summary in self.store.list_cases(user):
            state = self.cases.get(summary.case_id)
            if summary.waiting_for is None or state is None:
                continue
            if not can_see_case(user, state.user.user_id):
                continue
            pending = self.get_pending(user, summary.case_id)
            if pending is not None and waits_for_user(user, state.user.user_id, pending):
                found.append((summary, pending))
        return found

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
            text="\n".join(  # the reason too, as the graph's explanation_text
                f"- {s.node}: {s.summary}" + (f": {s.reason}" if s.reason else "")
                for s in state.trace
            ),
        )

    # helpers
    def _case(self, case_id: str) -> _FakeCase:
        """Internal: only after _visible (the case exists and the user may see it)."""
        return self.cases[case_id]

    def _visible(self, user: UserContext, case_id: str) -> _FakeCase:
        """Access check FIRST, in code, before anything is read or changed (can_see_case).
        Unknown and hidden give the SAME text, like WorkflowBridge (case_not_available)."""
        state = self.cases.get(case_id)
        if state is None:
            raise case_not_available(user, case_id, "unknown case")
        if not can_see_case(user, state.user.user_id):
            raise case_not_available(user, case_id, f"not visible to role {user.role.value}")
        return state

    def _card(self, case_id: str, actions: list[ProcurementAction] | None = None) -> Approval:
        """Plan 1, or the changed actions, through the SAME check_plan as the graph's
        challenge: cost again, option_findings, roles, hash. A block -> card.error."""
        state = self._case(case_id)
        case = mc17_case(case_id, state.user.user_id, self.data_dir)
        data = self.read(case, committed_eur=state.committed_eur)
        base = next(o for o in build_options(data.inputs) if o.option_id == "plan_1")
        checked = check_plan(
            case=case,
            data=data,
            base=base,
            actions=base.actions if actions is None else actions,
            committed=state.committed_eur,
            policies=self.policies,
            evidence_ids=["DOC-CON-S004-v1", "structured/inventory.csv"],
        )
        card = checked.card
        state.decisions = []  # a new card: its approvals start again, as in the graph
        self.store.save_card(card)  # as the graph's challenge: the MCP executes stored cards only
        state.status = "approval"
        state.approval = Approval(
            case_id=case_id, card=card, option=checked.option, impact=data.impact
        )
        state.trace.append(TraceStep(node="approval", summary=f"card {card.payload_hash[:12]}"))
        self.store.set_status(case_id, "waiting", waiting_for="approval")
        return state.approval

    def _execute(self, case_id: str) -> Retry | Done:
        """Run every approved step with its idempotency key. A tool error stops at that step
        and gives a Retry: nothing is lost, nothing runs twice (same keys on retry)."""
        state = self._case(case_id)
        assert state.approval is not None and self.procurement is not None
        card = state.approval.card
        case = mc17_case(case_id, state.user.user_id, self.data_dir)
        try:  # the SAME last gate as the graph's execute: block, never Retry
            writes = authorize_execution(
                card, card.actions, state.decisions, affected_supplier_id=case.supplier_id
            )
        except (ApprovalRequired, NotApprovable) as exc:
            state.trace.append(TraceStep(node="execute", summary="Blocked: no Retry"))
            return self._finish(case_id, "failed", gate_reason(exc), [])
        results: list[ActionResult] = []
        error: str | None = None
        for step, write in enumerate(writes):
            action = write.action
            try:
                result = self.procurement.execute(
                    action,
                    approval_id=write.approval_id,
                    idempotency_key=write.idempotency_key,
                    approved_by=write.approved_by,
                )
            except TOOL_ERRORS as exc:  # temporary: Retry
                error = f"step {step} ({action.op}): {type(exc).__name__}: {exc}"
                break
            except Exception as exc:  # a bug: failed, never Retry (same as WorkflowBridge)
                logger.exception("fake bridge: case %s stopped on a bug", case_id)
                self._fail(case_id, card.payload_hash, failed_reason(exc), results)
                raise internal_error(case_id, exc) from exc
            results.append(result)
            if not result.success:  # a refusal: failed, never a Retry (as the graph's execute)
                lines = [action_line(n, w.action) for n, w in enumerate(writes)]
                reason = refused_with_status(step, action.op, result.message, lines, results)
                state.trace.append(
                    TraceStep(node="execute", summary="Refused: no Retry", reason=reason)
                )
                return self._finish(case_id, "failed", reason, results)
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

    def _fail(
        self, case_id: str, approved_hash: str, reason: str, results: list[ActionResult]
    ) -> None:
        """Like WorkflowBridge._mark_failed: trace, status failed, audit action_failed."""
        state = self._case(case_id)
        state.results = results
        state.trace.append(TraceStep(node="report", summary=f"Stopped: {reason}", reason=reason))
        self.store.record_audit(
            AuditEvent(
                case_id=case_id,
                actor="system",
                event="action_failed",
                payload_hash=approved_hash,
                detail=f"{reason} (a bug, not a tool error: no Retry)",
                at=datetime.now(UTC),
            )
        )
        self._finish(case_id, "failed", reason, results)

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
