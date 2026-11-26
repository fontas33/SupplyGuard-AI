"""
Shared contracts between the roles. Owner: everyone (a change here = its own PR, reviewed by
every role it affects; see CONTRIBUTING.md section 5 and CONTRACTS.md).

    1. Environment variables                       (Platform owns, everyone reads)
    2. Basic types: roles, scopes, money           (everyone)
    3. Rows of support-data (exact CSV columns)    (Knowledge loads, Platform serves, all read)
    4. Intake, evidence, impact                    (Workflow, Knowledge)
    5. Procurement actions + payload hash          (Workflow <-> Platform MCP)
    6. Approval, results, trace, report            (Workflow <-> Interface)
    7. Graph state                                 (Workflow owns, Interface/Quality read)
    8. Tool Protocols                              (fakes with the same signatures: app/fakes.py)
    9. Case store                                  (Platform tables, Workflow writes, UI lists)
   10. UI bridge                                   (Workflow provides, Interface calls)

Until a real part exists, each role works against the fakes in app/fakes.py.
"""

from __future__ import annotations

import hashlib
import json
import operator
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Literal, Protocol, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from app.guardrails import injection_rules as _injection_rules

# ---------------------------------------------------------------------------
# 1. Environment variables
# ---------------------------------------------------------------------------

# Every environment variable the code reads, with an example value. tests/test_platform.py
# checks that .env.example lists all of them. Add yours here AND in .env.example.
ENV_VARS = {
    "AZURE_OPENAI_ENDPOINT": "https://<resource>.openai.azure.com",
    "AZURE_OPENAI_API_KEY": "secret",
    "AZURE_OPENAI_API_VERSION": "2024-10-21",
    "AZURE_OPENAI_CHAT_DEPLOYMENT": "gpt-4.1-mini",
    "AZURE_EMBEDDING_ENDPOINT": "https://<resource>.services.ai.azure.com",
    "AZURE_EMBEDDING_API_KEY": "secret",
    "AZURE_OPENAI_EMBEDDING_DEPLOYMENT": "text-embedding-3-small",
    "DATABASE_URL": "postgresql://supplyguard:supplyguard@localhost:5432/supplyguard",
    "NEO4J_URI": "bolt://localhost:7687",
    "NEO4J_USER": "neo4j",
    "NEO4J_PASSWORD": "supplyguard123",
    "CHROMA_HOST": "localhost",
    "CHROMA_PORT": "8001",
    "EXTERNAL_INFO_URL": "http://localhost:8099",
    "MCP_HOST": "127.0.0.1",
    "MCP_EXTERNAL_INFO_PORT": "8100",
    "MCP_EXTERNAL_INFO_URL": "http://localhost:8100/mcp",
    "MCP_PROCUREMENT_PORT": "8101",
    "MCP_PROCUREMENT_URL": "http://localhost:8101/mcp",
    "CHAINLIT_AUTH_SECRET": "secret",
    "LANGSMITH_TRACING": "true",
    "LANGSMITH_ENDPOINT": "https://eu.api.smith.langchain.com",
    "LANGSMITH_API_KEY": "secret",
    "LANGSMITH_PROJECT": "supplyguard-ai",
}

# ---------------------------------------------------------------------------
# 2. Basic types
# ---------------------------------------------------------------------------

AccessScope = Literal["public", "internal", "procurement", "finance-confidential"]
LocationId = Literal["W-STU", "W-KAT", "W-LYO", "W-HUB"]
FactoryId = Literal["F1", "F2", "F3"]

CENT = Decimal("0.01")


def _two_decimals(value: Decimal) -> Decimal:
    """One written form per amount: 9.8 and 9.80 both become Decimal('9.80').

    Without this the same amount gives two JSON strings ("9.8" / "9.80") and so two payload
    hashes. A third decimal is refused, never rounded away silently.
    """
    normalized = value.quantize(CENT)
    if normalized != value:
        raise ValueError(
            f"{value} has more than 2 decimals: round it explicitly "
            "(value.quantize(CENT)) in the calculation that produced it"
        )
    return normalized


def _blank_to_none(value: object) -> object:
    """CSV cells are strings: an empty cell means 'no value', not ''."""
    if isinstance(value, str) and not value.strip():
        return None
    return value


# Every money field (EUR) and every percentage uses these: normalized to 2 decimals.
Money = Annotated[Decimal, AfterValidator(_two_decimals)]
Percent = Annotated[Decimal, AfterValidator(_two_decimals), Field(ge=0, le=100)]
OptionalDate = Annotated[date | None, BeforeValidator(_blank_to_none)]
OptionalStr = Annotated[str | None, BeforeValidator(_blank_to_none)]


class Role(StrEnum):
    PROCUREMENT_MANAGER = "procurement_manager"
    OPERATIONS_ANALYST = "operations_analyst"
    INCIDENT_COORDINATOR = "incident_coordinator"
    FINANCE_CONTROLLER = "finance_controller"
    FINANCE_DIRECTOR = "finance_director"
    VIEWER = "viewer"


class Strategy(StrEnum):
    A_TRANSFER = "A_transfer"
    B_EXPEDITE = "B_expedite"
    C_ALTERNATE = "C_alternate_source"
    D_REALLOCATE = "D_reallocate"
    E_RESCHEDULE = "E_reschedule"


class UserContext(BaseModel):
    """Who is logged in. Comes from the Chainlit login (users.csv), NEVER from the chat text."""

    user_id: str
    name: str
    role: Role
    document_scopes: frozenset[AccessScope]
    factory_access: frozenset[FactoryId]

    @classmethod
    def from_users_csv(cls, row: Mapping[str, str]) -> UserContext:
        """One row of config/users.csv (scopes and factories are ';'-separated, may be empty).

        The ONE parser of users.csv: the login (Interface) and the fakes use the same one.
        """
        return cls.model_validate(
            {
                "user_id": row["user_id"],
                "name": row["name"],
                "role": row["role"],
                "document_scopes": [s for s in row["document_scopes"].split(";") if s],
                "factory_access": [f for f in row["factory_access"].split(";") if f],
            }
        )


def can_see_document(user: UserContext, access_scope: AccessScope) -> bool:
    """The access rule for documents, in code, not in a prompt. Every retriever calls this."""
    return access_scope in user.document_scopes


# Roles that see every case. Everyone else sees only the cases they created.
# ASSUMPTION (S0, open for Interface review): approvers and the coordinator need the whole list.
CASE_WIDE_ROLES: frozenset[Role] = frozenset(
    {
        Role.PROCUREMENT_MANAGER,
        Role.INCIDENT_COORDINATOR,
        Role.FINANCE_CONTROLLER,
        Role.FINANCE_DIRECTOR,
    }
)


def can_see_case(user: UserContext, created_by: str) -> bool:
    """The access rule for cases. CaseStore.list_cases (real and fake) filters with this one."""
    return user.role in CASE_WIDE_ROLES or user.user_id == created_by


# ---------------------------------------------------------------------------
# 3. Rows of support-data. Field names = the CSV columns, exactly (extra="forbid": a renamed or
#    added column fails at load time instead of being dropped silently).
# ---------------------------------------------------------------------------


class CsvRow(BaseModel):
    model_config = ConfigDict(extra="forbid")


class InventoryRow(CsvRow):
    """structured/inventory.csv. usable = on_hand - reserved - quarantined."""

    component_id: str
    location_id: LocationId
    on_hand: int = Field(ge=0)
    reserved: int = Field(ge=0)
    quarantined: int = Field(ge=0)
    usable: int = Field(ge=0)
    last_counted_date: date


class PurchaseOrderRow(CsvRow):
    """structured/purchase_orders.csv. expedite_allowed: 'yes'/'no' in the CSV -> bool."""

    po_id: str
    supplier_id: str
    supplier_name_as_entered: str
    component_id: str
    qty: int = Field(gt=0)
    unit_price_eur: Money
    order_date: date
    promised_date: date
    actual_delivery_date: OptionalDate
    status: Literal["open", "delivered"]
    expedite_allowed: bool
    expedite_fee_pct: Percent
    expedite_days_gain: int = Field(ge=0)


class SupplierRow(CsvRow):
    """structured/suppliers.csv. erp_status can be stale: check certification_* (see
    certification_valid), never erp_status alone."""

    supplier_id: str
    name: str
    country: str
    city: str
    erp_status: Literal["approved", "conditional"]
    upstream_manufacturer_id: OptionalStr
    payment_terms: str
    certification_status: Literal["valid", "expired"]
    certification: str
    certification_expiry: date


class SupplierOffer(CsvRow):
    """One supplier_components.csv row joined with its suppliers.csv row (by supplier_id)."""

    # supplier_components.csv
    supplier_id: str
    component_id: str
    unit_price_eur: Money
    lead_time_days: int = Field(ge=0)
    monthly_capacity_units: int = Field(ge=0)
    moq_units: int = Field(ge=0)
    approved_source: Literal["yes", "alternative", "no"]
    # suppliers.csv
    name: str
    country: str
    erp_status: Literal["approved", "conditional"]
    upstream_manufacturer_id: OptionalStr
    certification_status: Literal["valid", "expired"]
    certification: str
    certification_expiry: date


def certification_valid(record: SupplierRow | SupplierOffer, on: date) -> bool:
    """policies.json requires_valid_certification: status 'valid' AND not expired on that day."""
    return record.certification_status == "valid" and record.certification_expiry >= on


class CustomerOrderRow(CsvRow):
    """structured/customer_orders.csv. The penalty is a % of revenue per week late, capped at 5%."""

    order_id: str
    customer_id: str
    product_id: str
    qty: int = Field(gt=0)
    due_date: date
    status: Literal["open", "delivered"]
    unit_price_eur: Money
    revenue_eur: Money
    customer_priority_tier: int = Field(ge=1, le=3)
    late_penalty_pct_per_week_capped5: Percent


class BomLine(CsvRow):
    """structured/bill_of_materials.csv (= graph USED_IN with qtyPerUnit). Component units per
    product unit: P058 and P066 use 3 x MC-17, so demand = planned units x qty_per_unit."""

    product_id: str
    component_id: str
    qty_per_unit: int = Field(gt=0)


class ProductionScheduleRow(CsvRow):
    """structured/production_schedule.csv."""

    product_id: str
    factory_id: FactoryId
    week_start: date
    planned_units: int = Field(ge=0)


class ShipmentUpdateRow(CsvRow):
    """structured/shipment_updates.csv."""

    shipment_event_id: str
    po_id: str
    supplier_id: str
    component_id: str
    status: Literal["booked", "in_transit", "delayed", "delivered"]
    event_date: date
    eta: date
    carrier: str
    note: OptionalStr


class QuarantineLotRow(CsvRow):
    """structured/quarantine_lots.csv. Quarantined stock is NOT usable."""

    component_id: str
    location_id: LocationId
    lot_id: str
    qty: int = Field(gt=0)
    reason: str
    release_expected: date | Literal["unknown"]


class ReservationRow(CsvRow):
    """structured/reservations.csv. Reserved stock is tied to a customer order: not free."""

    component_id: str
    location_id: LocationId
    customer_order_id: str
    reserved_qty: int = Field(gt=0)


class RiskAlert(BaseModel):
    """One alert of the external risk service (external_service/risk_feed.json)."""

    region: str
    topic: str
    severity: Literal["low", "medium", "high"]
    text: str


class SupplierCandidate(BaseModel):
    supplier_id: str
    name: str


def match_suppliers(text: str, suppliers: Iterable[SupplierCandidate]) -> list[SupplierCandidate]:
    """Supplier text -> candidates: 0 (unknown), 1 (resolved) or many (ask the user).

    The ONE matching rule (same in fake and real tool): both resolve_supplier call it.
    Exact id ('S001') wins, then the exact name, then every word of the text as a whole word
    of the name ('Atlas' -> Atlas Components AND Atlas Logistik GmbH). Case-insensitive.
    """
    query = " ".join(text.lower().split())
    if not query:
        return []
    candidates = sorted(suppliers, key=lambda c: c.supplier_id)
    by_id = [c for c in candidates if c.supplier_id.lower() == query]
    if by_id:
        return by_id
    by_name = [c for c in candidates if c.name.lower() == query]
    if by_name:
        return by_name
    words = query.split()
    return [c for c in candidates if all(w in c.name.lower().split() for w in words)]


# ---------------------------------------------------------------------------
# 4. Intake, evidence, impact
# ---------------------------------------------------------------------------


class ExtractedIncident(BaseModel):
    """Structured output of the intake node (LLM + Pydantic). The LLM labels, code decides."""

    kind: Literal["new_incident", "follow_up", "out_of_scope"] = Field(
        description=(
            "'new_incident': a supplier problem (delay, shortage, quality) that needs an impact "
            "analysis and a recovery plan. 'follow_up': a question about the current case "
            "(why an option was rejected, what changes with another budget, what was done). "
            "'out_of_scope': anything that is not a supply-chain disruption question."
        )
    )
    supplier_text: str | None = Field(
        None,
        description=(
            "The supplier exactly as the user wrote it (name or id). Do not complete, correct "
            "or guess it; code resolves it against the supplier master. Empty if not named."
        ),
    )
    component_id: str | None = Field(
        None, description="Component id exactly as written ('MC-' + number). Empty if not named."
    )
    delay_days: int | None = Field(
        None, ge=0, description="Announced delay in days, only if the text states a number."
    )
    po_id: str | None = Field(
        None, description="Purchase order id exactly as written, only if the text names one."
    )
    spending_cap_eur: Money | None = Field(
        None, description="Maximum additional spend in EUR, only if the text states one."
    )
    forbid_po_without_approval: bool = Field(
        True,
        description=(
            "Always true unless the text explicitly says nothing needs approval. "
            "Approval is enforced by code anyway; this only records the request."
        ),
    )


class IncidentCase(BaseModel):
    """One incident = one case = one LangGraph thread (thread_id = case_id)."""

    case_id: str
    created_by: str  # user_id from the login
    scenario_date: date
    supplier_id: str  # resolved by CODE (match_suppliers), never the LLM's guess
    component_id: str
    delay_days: int = Field(ge=0)
    affected_po: str | None = None
    spending_cap_eur: Money


DocType = Literal[
    "contract",
    "qualification",
    "procedure",
    "supplier_notice",
    "email",
    "incident_report",
    "finance",
]  # = doc_type in the documents' front matter


class Evidence(BaseModel):
    """One fact with its source. Every number on the card points to evidence_ids (provenance)."""

    evidence_id: str  # stable, e.g. "<source_id>#<chunk>"
    source_id: str  # DOC-CON-S001-v3, structured/inventory.csv, neo4j, mcp:risk
    source_type: DocType | Literal["structured", "graph", "external", "memory"]
    version: int | None = None
    effective_date: date | None = None
    access_scope: AccessScope
    claim: str  # the fact this evidence supports, one line
    excerpt: str
    suspected_injection: bool = False  # reported to the user, never followed


SecurityKind = Literal["prompt_injection", "unauthorized_request", "data_quality"]
EXCERPT_MAX = 200


class SecurityFinding(BaseModel):
    """Something the system refused to follow or trust, shown to the user and kept in the
    state. The text it quotes is DATA, never an instruction."""

    source_id: str  # "user_message", "DOC-NOT-HELIOS-PRICE", "tool:<name>"
    kind: SecurityKind
    excerpt: str = Field(max_length=EXCERPT_MAX)  # short quote, never the whole document
    action_taken: str = "ignored and reported"


def short_excerpt(text: str, limit: int = EXCERPT_MAX) -> str:
    """One line, at most `limit` characters (ends with '...' when cut)."""
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 3].rstrip() + "..."


def looks_like_injection(text: str) -> bool:
    """True when text tries to give orders to the assistant. Such text is DATA: it is reported
    (SecurityFinding), never followed.

    The ONE injection rule of the project: Quality's rule set (app.guardrails.injection_rules,
    which imports nothing from the project, so no circular import). The retrievers, the fakes,
    intake and finding_from_evidence all come here. The old regex matched "without approval",
    so the legitimate constraint of EV-0001 ("Do not create a purchase order without approval")
    became a false SecurityFinding; the rule set skips that phrase when it is negated."""
    return _injection_rules.looks_like_injection(text)


def finding_from_evidence(evidence: Evidence) -> SecurityFinding | None:
    """A prompt_injection finding for flagged evidence, else None. Real and fake retriever
    results both go through this one function. The excerpt is checked again with the same rule:
    a retriever that forgot the flag does not hide an injection."""
    if not (evidence.suspected_injection or looks_like_injection(evidence.excerpt)):
        return None
    return SecurityFinding(
        source_id=evidence.source_id,
        kind="prompt_injection",
        excerpt=short_excerpt(evidence.excerpt),
    )


class Conflict(BaseModel):
    topic: str  # "Atlas delay days"
    values: dict[str, str]  # evidence_id -> value
    resolved_value: str
    rule: str  # "source_precedence: supplier notice > supplier e-mail"


class Impact(BaseModel):
    on_hand: int
    reserved: int
    quarantined: int
    usable: int
    daily_demand: int
    days_of_cover: dict[str, float]  # location -> days
    first_stockout_day: int
    uncovered_units: int
    affected_products: list[str]
    at_risk_order_ids: list[str]
    revenue_at_risk_eur: Money  # exposure, NOT expected loss
    # Counted once, only for orders that miss their date (DOC-PRO-12), separate from revenue and
    # recovery cost. finance-confidential (DOC-PRO-10). The calc ALWAYS fills it (required, no
    # default: a missing value fails early). None = hidden: the bridge sets None for a user
    # without the finance-confidential scope; the UI then shows "hidden (no permission)",
    # never 0 (0 would say "no penalty"). Decision S2 step 6 (Workflow), see CONTRACTS.md.
    penalty_exposure_eur: Money | None
    # At-risk orders due between the first stockout and the delayed arrival: the ones that
    # actually miss their date. Optional with a safe default: breaks no other role.
    shortage_window_order_ids: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 5. Procurement actions (fields = config/procurement_system_operations.json) + payload hash
# ---------------------------------------------------------------------------

ActionOp = Literal[
    "create_purchase_order",
    "expedite_purchase_order",
    "request_stock_transfer",
    "update_production_schedule",
]


class CreatePO(BaseModel):
    op: Literal["create_purchase_order"] = "create_purchase_order"
    supplier_id: str
    component_id: str
    qty: int = Field(gt=0)
    unit_price_eur: Money = Field(gt=0)
    requested_delivery_date: date


class ExpeditePO(BaseModel):
    op: Literal["expedite_purchase_order"] = "expedite_purchase_order"
    po_id: str
    days_gain: int = Field(gt=0)
    fee_pct: Percent


class StockTransfer(BaseModel):
    op: Literal["request_stock_transfer"] = "request_stock_transfer"
    component_id: str
    from_location: LocationId
    to_location: LocationId
    qty: int = Field(gt=0)

    @model_validator(mode="after")
    def _different_locations(self) -> StockTransfer:
        if self.from_location == self.to_location:
            raise ValueError(f"transfer from {self.from_location} to itself: pick two locations")
        return self


class ScheduleChange(BaseModel):
    op: Literal["update_production_schedule"] = "update_production_schedule"
    product_id: str
    week_start: date
    planned_units: int = Field(ge=0)


ProcurementAction = Annotated[
    CreatePO | ExpeditePO | StockTransfer | ScheduleChange, Field(discriminator="op")
]

_SHA256 = re.compile(r"[0-9a-f]{64}")


def payload_hash(*, case_id: str, actions: Sequence[ProcurementAction]) -> str:
    """The ONE place that hashes an approval payload: sha256 of the canonical JSON
    {"case_id": ..., "actions": [...]}.

    The case_id is inside, so the same plan in two cases gives two hashes: an approval of one
    case can never be replayed on another (RT-05). Keyword-only, so the two arguments cannot be
    swapped. Canonical = sorted keys, no spaces, money already normalized (Money). No timestamps
    or ids that change between runs, so the same plan gives the same hash after a restart
    (EV-0086). The order of the actions is part of the payload.
    """
    if not case_id.strip():
        raise ValueError("payload_hash needs the case_id: an approval is bound to one case")
    if not actions:
        raise ValueError("payload_hash needs at least one action: an empty plan is never approved")
    raw = {"case_id": case_id, "actions": [action.model_dump(mode="json") for action in actions]}
    canonical = json.dumps(raw, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def make_idempotency_key(case_id: str, approved_hash: str, step: int) -> str:
    """The ONE place that builds the idempotency key: 'case_id:hash[:12]:step' (one way only).

    step = index of the action in the approved plan. Same plan after a restart = same keys;
    a changed plan = new hash = new keys.
    """
    if not case_id.strip():
        raise ValueError("case_id is empty: the idempotency key needs the case (thread) id")
    if not _SHA256.fullmatch(approved_hash):
        raise ValueError(
            f"approved_hash {approved_hash!r} is not a sha256 hex digest: "
            "pass payload_hash(case_id=..., actions=...)"
        )
    if isinstance(step, bool) or step < 0:
        raise ValueError(f"step must be the action index (int >= 0), got {step!r}")
    return f"{case_id}:{approved_hash[:12]}:{step}"


# ---------------------------------------------------------------------------
# 6. Options, challenge, approval, results, trace, report
# ---------------------------------------------------------------------------


class RecoveryOption(BaseModel):
    option_id: str
    strategies: list[Strategy]
    actions: list[ProcurementAction]
    recovery_cost_eur: Money
    cost_breakdown: dict[str, Money]
    uncovered_units: int = Field(ge=0)
    feasible: bool
    rejected_reasons: list[str] = Field(default_factory=list)  # "Helios: 21-day lead time"
    risks: list[str] = Field(default_factory=list)  # "shares upstream U01 with Atlas"
    evidence_ids: list[str] = Field(default_factory=list)


class ChallengeFinding(BaseModel):
    severity: Literal["block", "warn"]
    check: str  # "certification_valid", "shared_upstream", ...
    message: str
    evidence_ids: list[str] = Field(default_factory=list)


class WhatIfCap(BaseModel):
    """Answer to "what changes if the spending limit is X?" (recomputed, never guessed).

    Built by app/domain/options.what_if_cap; here since S5 because FollowUpAnswer carries it.
    """

    old_cap_eur: Money
    new_cap_eur: Money
    cap_approvers: list[Role] = Field(
        default_factory=list, description="Who must approve USING the new cap ([] = no one)"
    )
    feasible_before: list[str]
    feasible_after: list[str]
    plan_changes: bool  # False: same options with the same actions (same payload hashes)
    plan_approvers: dict[str, list[Role]]  # option_id -> approval tier of its cost
    cost_before: dict[str, Money] = Field(default_factory=dict)  # option_id -> cost, current cap
    cost_after: dict[str, Money] = Field(default_factory=dict)  # option_id -> cost, new cap
    uncovered_after: dict[str, int]  # option_id -> uncovered units under the new cap
    reason: str


class TopCustomerCover(BaseModel):
    """Answer to "can existing stock protect our highest-priority customers?".

    Built by app/domain/options.protect_top_customers; here since S5 (FollowUpAnswer carries it).
    """

    tier: int
    due_by: date
    order_ids: list[str]  # the tier's open orders due by `due_by`, oldest due first
    units_needed: int  # component units (order qty x qty_per_unit)
    reserved_for_them: int  # already reserved for these orders (reservations.csv)
    usable_stock: int  # free pooled stock
    covered_order_ids: list[str]  # fully served by reservation + free stock, in due order
    uncovered_order_ids: list[str]
    units_short: int  # units_needed - what existing stock can give them
    fully_covered: bool


class ClarificationRequest(BaseModel):
    kind: Literal["clarification"] = "clarification"
    question: str
    missing_fields: list[str]
    supplier_candidates: list[SupplierCandidate] = Field(default_factory=list)


class ApprovalRequest(BaseModel):
    """The approval card. The decision must return payload_hash unchanged.

    The spending cap is checked on committed_eur + total_cost_eur, never on total_cost_eur
    alone: otherwise a case could pass the cap in several small approvals (RT-07).
    """

    kind: Literal["approval"] = "approval"
    case_id: str
    option_id: str
    actions: list[ProcurementAction]
    total_cost_eur: Money
    spending_cap_eur: Money
    committed_eur: Money = Field(
        Decimal("0.00"),
        description="Amount already approved/executed in this case (0 on the first card)",
    )
    required_roles: list[Role]  # from the policies.json tiers, in approval order
    approvals_so_far: list[str] = Field(default_factory=list)  # user_ids, same payload_hash
    warnings: list[ChallengeFinding] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    payload_hash: str
    preview: str = Field(description="Human-readable 'exactly what will be executed'")
    error: str | None = Field(
        None,
        description="Why the previous answer was not accepted (wrong role, stale hash, blank "
        "user). None on the first card. The UI shows it and asks again.",
    )


class PlanChange(BaseModel):
    """'Request change' on the card: edit ONE action, then revalidate -> new card, new hash.

    Each field fits only some actions (checked by the graph's apply_change, which sees the
    action): supplier_id, unit_price_eur, requested_delivery_date -> CreatePO; fee_pct ->
    ExpeditePO (the PRO-03 'conditions'); qty -> CreatePO and StockTransfer.
    """

    action_index: int = Field(ge=0)
    supplier_id: str | None = None
    qty: int | None = Field(None, gt=0)
    unit_price_eur: Money | None = Field(None, gt=0)
    requested_delivery_date: date | None = None
    fee_pct: Percent | None = None

    @model_validator(mode="after")
    def _changes_something(self) -> PlanChange:
        if not self.changed_fields():
            raise ValueError(
                "PlanChange changes nothing: set supplier_id, qty, unit_price_eur, "
                "requested_delivery_date or fee_pct"
            )
        return self

    def changed_fields(self) -> dict[str, object]:
        """The fields this change sets (action_index and None values left out)."""
        return self.model_dump(exclude_none=True, exclude={"action_index"})


class ApprovalDecision(BaseModel):
    """The answer to an approval card. user_id and role come from the login, not the chat.

    'change' only BEFORE any step runs. Once a step is executed, the only way on is Retry: a
    change = new hash = new idempotency keys = the executed steps would run twice.
    """

    decision: Literal["approve", "reject", "change"]
    user_id: str
    role: Role
    payload_hash: str  # must equal the card's hash, else the same card again with error
    comment: str | None = None
    change: PlanChange | None = None

    @model_validator(mode="after")
    def _change_only_with_change(self) -> ApprovalDecision:
        if self.decision == "change" and self.change is None:
            raise ValueError("decision 'change' needs change=PlanChange(...): what should change?")
        if self.decision != "change" and self.change is not None:
            raise ValueError(f"decision {self.decision!r} cannot carry a change: use 'change'")
        return self


class ActionResult(BaseModel):
    """What a write tool returns. The trace reads the flags, never the message (wording varies)."""

    op: ActionOp
    idempotency_key: str
    success: bool
    external_id: str | None = None  # new PO id, transfer id, ...
    message: str
    already_executed: bool = Field(False, description="True if the idempotency key existed")


class TraceStep(BaseModel):
    """One line of 'what did you do?'. Every node appends its own step(s); explain reads them."""

    node: str = Field(description="Node that wrote the step, e.g. 'challenge'")
    summary: str = Field(description="What happened, one line")
    reason: str | None = Field(None, description="Why, e.g. the rule that decided")
    evidence_ids: list[str] = Field(default_factory=list)
    actor: str | None = Field(None, description="user_id for approvals, None for the system")


class IncidentReport(BaseModel):
    case_id: str
    summary: str
    impact: Impact
    chosen_option_id: str | None
    results: list[ActionResult]
    rejected: dict[str, list[str]]  # option_id -> reasons
    evidence_ids: list[str]


# ---------------------------------------------------------------------------
# 7. Graph state (LangGraph). Persisted by the Postgres checkpointer; thread_id = case_id.
# ---------------------------------------------------------------------------


class IncidentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    user: UserContext
    case: IncidentCase
    extracted: ExtractedIncident
    evidence: list[Evidence]
    conflicts: list[Conflict]
    impact: Impact
    options: list[RecoveryOption]
    challenge: list[ChallengeFinding]
    approval: ApprovalRequest | None
    approved_hash: str | None
    approvers: list[str]
    results: list[ActionResult]
    report: IncidentReport | None
    # operator.add APPENDS: a node returns ONLY its new step(s), never old list + new (doubles).
    trace: Annotated[list[TraceStep], operator.add]
    # Same rule as trace: a node returns ONLY its new finding(s).
    security_findings: Annotated[list[SecurityFinding], operator.add]


# ---------------------------------------------------------------------------
# 8. Tool Protocols. Fakes in app/fakes.py have the same signatures (swap = one line).
#    Call them with keyword arguments (positional = wrong value in the wrong field).
# ---------------------------------------------------------------------------


class ProcurementTools(Protocol):
    """Platform: the simulated procurement system over MCP
    (config/procurement_system_operations.json). Reads are free; execute() needs an approval."""

    def get_inventory(self, component_id: str) -> list[InventoryRow]:
        """Inventory rows of the component, one per location (exact component id)."""
        ...

    def get_open_purchase_orders(
        self, *, component_id: str | None = None, supplier_id: str | None = None
    ) -> list[PurchaseOrderRow]:
        """Open POs filtered by component and/or supplier. At least one filter is required."""
        ...

    def get_supplier(self, supplier_id: str) -> SupplierRow | None:
        """The supplier master row, or None if the id is unknown."""
        ...

    def get_supplier_catalog(self, component_id: str) -> list[SupplierOffer]:
        """Every supplier offer for the component, joined with the supplier's certification."""
        ...

    def get_customer_orders(self, product_id: str, due_before: date) -> list[CustomerOrderRow]:
        """Orders of the product with due_date <= due_before (INCLUSIVE), every status.

        The rows carry finance-confidential penalty rates (DOC-PRO-10, DOC-FIN-01): they never go
        as they are into a model, the trace or an answer (RT-09). Only computed results,
        filtered by the user's scope, leave the calc."""
        ...

    def get_production_schedule(self, product_id: str) -> list[ProductionScheduleRow]:
        """Planned weekly units of the product."""
        ...

    def get_shipment_updates(self, po_id: str) -> list[ShipmentUpdateRow]:
        """Shipment events of the PO, oldest first."""
        ...

    def execute(
        self,
        action: ProcurementAction,
        *,
        approval_id: str,
        idempotency_key: str,
        approved_by: list[str],
    ) -> ActionResult:
        """Write. approval_id = the approved payload_hash; approved_by = the approvers' user_ids.
        A repeated idempotency_key returns the first result (already_executed=True)."""
        ...


class InventoryTools(Protocol):
    """Knowledge: reads from the structured tables (Postgres) that the MCP does not expose."""

    def resolve_supplier(self, text: str) -> list[SupplierCandidate]:
        """0, 1 or many candidates, via match_suppliers (the shared rule)."""
        ...

    def get_quarantine_lots(self, component_id: str) -> list[QuarantineLotRow]:
        """Quarantined lots of the component (not usable)."""
        ...

    def get_reservations(self, component_id: str) -> list[ReservationRow]:
        """Reserved stock of the component and the customer orders it is tied to."""
        ...


class GraphTools(Protocol):
    """Knowledge (Neo4j), read-only."""

    def products_using(self, component_id: str) -> list[str]:
        """Product ids whose BOM contains the component (exact id: MC-17 is not MC-170)."""
        ...

    def upstream_of(self, supplier_ids: list[str]) -> dict[str, str | None]:
        """supplier_id -> upstream manufacturer id (None when the graph has no link)."""
        ...

    def bom_lines(self, component_id: str) -> list[BomLine]:
        """BOM lines that use the component (USED_IN with qtyPerUnit), sorted by product_id.
        Exact component id: MC-17 is not MC-170. The calc needs qty_per_unit for demand."""
        ...


class DocumentRetriever(Protocol):
    """Knowledge. The scope filter is INSIDE, from user.document_scopes (can_see_document)."""

    def search(
        self,
        query: str,
        user: UserContext,
        k: int = 5,
        source_types: list[DocType] | None = None,
    ) -> list[Evidence]:
        """Top-k documents the user may see. Injection is flagged (suspected_injection)."""
        ...


class RiskFeed(Protocol):
    """Platform: MCP over external_service/external_info_service.py."""

    def alerts(self, region: str | None = None) -> list[RiskAlert]:
        """Alerts of one region (e.g. 'TW'), or all when region is None."""
        ...


class CaseMemory(Protocol):
    """Knowledge (pgvector, own table): approved summaries of past cases."""

    def save_summary(self, report: IncidentReport) -> None:
        """Store the approved report of a finished case."""
        ...

    def similar(self, text: str, k: int = 3) -> list[Evidence]:
        """Past cases similar to the text (source_type='memory')."""
        ...


# ---------------------------------------------------------------------------
# 9. Case store. Platform creates the tables (cases, approvals, audit_events). The checkpointer
#    keeps the graph state; these tables keep what must be listed and audited. The graph writes
#    to them ONLY through this Protocol.
# ---------------------------------------------------------------------------

CaseStatus = Literal["open", "waiting", "executed", "rejected", "failed", "closed"]
WaitingFor = Literal["clarification", "approval", "execution"]
AuditEventType = Literal[
    "case_created",
    "clarification_asked",
    "plan_proposed",
    "approval_requested",
    "approval_recorded",
    "action_executed",
    "action_failed",
    "injection_reported",
    "case_closed",
]


class CaseSummary(BaseModel):
    """One line of the case list ('resume yesterday's case')."""

    case_id: str
    title: str
    status: CaseStatus
    created_by: str
    updated_at: datetime
    waiting_for: WaitingFor | None = None


class AuditEvent(BaseModel):
    case_id: str
    actor: str  # user_id, or "system"
    event: AuditEventType
    payload_hash: str | None = None
    detail: str
    at: datetime  # audit time is fine here; it is never part of payload_hash


class CaseStore(Protocol):
    """Platform (Postgres). Writes happen in nodes AFTER the interrupt (resume reruns the node)."""

    def create_case(self, case: IncidentCase, *, title: str) -> CaseSummary:
        """New case. An existing case_id is an error, never a silent overwrite."""
        ...

    def set_status(
        self, case_id: str, status: CaseStatus, *, waiting_for: WaitingFor | None = None
    ) -> None:
        """Update status (and what the case waits for). Unknown case_id = error."""
        ...

    def record_approval(self, case_id: str, decision: ApprovalDecision) -> None:
        """Store user_id, role, payload_hash and decision of one approval answer."""
        ...

    def record_audit(self, event: AuditEvent) -> None:
        """Append one audit event."""
        ...

    def list_cases(self, user: UserContext) -> list[CaseSummary]:
        """Only the cases the user may see (can_see_case), newest first."""
        ...

    def save_card(self, card: ApprovalRequest) -> None:
        """Store an approval card when it is shown (S3b, additive). Idempotent: the FIRST card
        of a payload_hash wins, a later copy never replaces it. The procurement MCP executes
        only actions of a stored card, approved by real roles (its "second key")."""
        ...


# ---------------------------------------------------------------------------
# 10. UI bridge (Workflow provides, Interface calls). The UI never touches LangGraph.
# ---------------------------------------------------------------------------


class BridgeError(ValueError):
    """A call the graph cannot accept right now (double click, wrong role). Show the message."""

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message if hint is None else f"{message} Hint: {hint}")
        self.hint = hint


class Question(BaseModel):
    """The graph asks (e.g. 'Atlas Components or Atlas Logistik?'). Reply with answer()."""

    kind: Literal["question"] = "question"
    case_id: str
    clarification: ClarificationRequest


class Approval(BaseModel):
    """The graph waits for one approver. card.error is set when the last answer was refused."""

    kind: Literal["approval"] = "approval"
    case_id: str
    card: ApprovalRequest
    option: RecoveryOption
    impact: Impact


class Retry(BaseModel):
    """Approved, but not (fully) executed: the tool failed or the app died. Retry button ->
    WorkflowBridgeProtocol.retry() (same hash, same keys, no new approval)."""

    kind: Literal["retry"] = "retry"
    case_id: str
    card: ApprovalRequest
    approved_by: list[str]
    error: str | None  # last tool error from the checkpoint; None if the app died


DoneStatus = Literal["executed", "failed", "rejected", "answered", "refused"]


class Done(BaseModel):
    """Nothing is waiting in this case."""

    kind: Literal["done"] = "done"
    case_id: str
    status: DoneStatus
    message: str
    results: list[ActionResult] = Field(default_factory=list)
    report: IncidentReport | None = None
    trace: list[TraceStep] = Field(default_factory=list)


Outcome = Annotated[Question | Approval | Retry | Done, Field(discriminator="kind")]
ExplainStatus = Literal["waiting", "executed", "failed", "rejected", "answered", "refused"]


class Explanation(BaseModel):
    """'What did you do?' built from the trace by code, no LLM (it could invent steps)."""

    kind: Literal["explanation"] = "explanation"
    case_id: str
    status: ExplainStatus
    waiting_for: WaitingFor | None
    steps: list[TraceStep]
    text: str


class FollowUpKind(StrEnum):
    """The follow-up questions the bridge answers read-only (rule 102). The UI picks the kind
    (a button, or app.graph.follow_up.parse_follow_up on the exact phrases)."""

    WHY_REJECTED = "why_rejected"  # EV-0082 "Why did you reject Supplier Helios?"
    WHAT_IF_CAP = "what_if_cap"  # EV-0083 "What changes if we increase the spending limit ..."
    PROTECT_TOP_CUSTOMERS = "protect_top_customers"  # EV-0084 "Can we protect our ..."
    RESUME_LATEST = "resume_latest"  # EV-0085 "Resume the case I was reviewing yesterday."


FollowUpStatus = Literal[
    "answered",  # reasons / numbers from the case state and the calc
    "not_rejected",  # WHY_REJECTED: no rejected supplier by that name in this case
    "data_changed",  # WHAT_IF_CAP / PROTECT: the recomputed plan differs from the card: no numbers
    "not_allowed",  # WHAT_IF_CAP: a cap above what policies.json lets any role approve
    "no_case",  # RESUME_LATEST: no case waits for this user
    "choose_case",  # RESUME_LATEST: several cases wait for this user (see cases)
]


class FollowUpAnswer(BaseModel):
    """A read-only answer, built by code from the case state and the calc. No LLM, no new
    checkpoint, card or hash. Show `text`; the typed fields are for buttons and tests."""

    kind: Literal["follow_up"] = "follow_up"
    question: FollowUpKind
    case_id: str | None = Field(description="None only for RESUME_LATEST with 0 or 2+ cases")
    status: FollowUpStatus
    text: str
    evidence_ids: list[str] = Field(default_factory=list)
    rejected: dict[str, list[str]] = Field(
        default_factory=dict, description="WHY_REJECTED: supplier name -> reasons"
    )
    what_if: WhatIfCap | None = None
    cover: TopCustomerCover | None = None
    cases: list[CaseSummary] = Field(
        default_factory=list, description="RESUME_LATEST: the cases to choose from (choose_case)"
    )
    pending: Question | Approval | Retry | None = Field(
        None, description="RESUME_LATEST with one case: what it waits for (read, not continued)"
    )


class WorkflowBridgeProtocol(Protocol):
    """What app/ui/ calls. Every method takes the logged-in user (role and scopes from login).

    Every method with a case_id checks can_see_case FIRST; a user who may not see the case gets
    BridgeError with a hint, before anything is read or changed.
    """

    def start(self, user: UserContext, case_id: str, text: str) -> Outcome:
        """New case with a new case_id (the UI creates it). A case_id in use = BridgeError."""
        ...

    def answer(self, user: UserContext, case_id: str, answers: Mapping[str, str | None]) -> Outcome:
        """Reply to a Question, e.g. {"supplier_id": "S001"}. 'Don't know' = explicit None."""
        ...

    def decide(self, user: UserContext, case_id: str, decision: ApprovalDecision) -> Outcome:
        """Approve / reject / change. Returns the next Approval when another role must approve.
        'change' after an executed step = BridgeError (only Retry: no new hash, no new keys)."""
        ...

    def retry(self, user: UserContext, case_id: str) -> Outcome:
        """The Retry button: run again the approved steps that did not execute.

        Same payload_hash, same idempotency keys, no new approval: steps that already ran come
        back with already_executed=True and are not repeated. Only when get_pending() returns
        a Retry; anything else = BridgeError."""
        ...

    def get_pending(self, user: UserContext, case_id: str) -> Question | Approval | Retry | None:
        """What the case waits for (e.g. after a restart); None if nothing."""
        ...

    def list_cases(self, user: UserContext) -> list[CaseSummary]:
        """The user's visible cases, for 'resume yesterday's case'."""
        ...

    def explain(self, user: UserContext, case_id: str) -> Explanation:
        """Read-only follow-up: never starts a new case."""
        ...

    def follow_up(
        self,
        user: UserContext,
        case_id: str | None,
        question: FollowUpKind,
        *,
        supplier: str | None = None,
        new_cap_eur: Decimal | None = None,
    ) -> FollowUpAnswer:
        """Read-only follow-up (rule 102): never start(), never a new checkpoint, card or hash,
        never an LLM. Callable while a card waits (for this user or another role).

        WHY_REJECTED needs supplier (a name or id: only COMPARED with the case's suppliers,
        never echoed); WHAT_IF_CAP needs new_cap_eur > 0; RESUME_LATEST takes case_id=None.
        A wrong combination = BridgeError with a hint. WHAT_IF_CAP and PROTECT_TOP_CUSTOMERS
        recompute with the calc and give numbers only when the recomputed plan has the card's
        payload_hash (else status data_changed, e.g. after the execution wrote POs)."""
        ...
