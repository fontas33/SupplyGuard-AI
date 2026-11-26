"""
Data-quality report: the problems in the operational tables and the documents, detected from
the data itself. Owner: Knowledge.

    from app.knowledge.data_quality import scan
    issues = scan(conn)                               # list[Issue], same shape as the manifest
    uv run python scripts/data_quality_report.py      # counts per issue type

Nothing is corrected: the data stays as delivered, the issues are reported so the agent can
say "this PO has no component id" instead of trusting it. to_finding() turns an issue into
the contract's SecurityFinding(kind="data_quality") for the card and the trace.

structured/data_quality_manifest.csv is the answer key of these problems. It is used ONLY by
the tests, to measure the scan; the scan never reads it. Two of its kinds are not rules on
one table and are left to other parts: the shared upstream (S001/S005 -> U01) is a graph fact
(GraphTools.upstream_of), and e-mails that contradict a notice are conflicts between documents.
The scan reports some records the key does not list, and they are real: e.g. 'Orion' is as
ambiguous as 'Atlas' (two suppliers), an in-transit event can carry an eta already past, and
13 more shipment events are exact copies of an earlier one.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import TYPE_CHECKING, Any

from app.contracts import SecurityFinding, short_excerpt
from app.knowledge.documents import load_chunks

if TYPE_CHECKING:
    from psycopg import Connection

SCENARIO_DATE = date(2026, 10, 19)  # "today" of the MC-17 scenario
STALE_COUNT_DAYS = 180


@dataclass(frozen=True)
class Issue:
    issue_type: str
    file: str
    record_ref: str
    note: str


# issue_type, file, SQL returning (record_ref, note). %(as_of)s / %(stale)s are dates.
CHECKS: list[tuple[str, str, str]] = [
    (
        "stale_status",
        "structured/suppliers.csv",
        "SELECT supplier_id, 'approved in ERP, certification expired ' || certification_expiry"
        " FROM suppliers WHERE erp_status = 'approved' AND certification_expiry < %(as_of)s",
    ),
    (
        "ambiguous_supplier_name",
        "structured/suppliers.csv",
        "SELECT string_agg(supplier_id, '/' ORDER BY supplier_id),"
        " 'same first word: ' || string_agg(name, ' vs ' ORDER BY supplier_id)"
        " FROM suppliers GROUP BY lower(split_part(name, ' ', 1)) HAVING count(*) > 1",
    ),
    (
        "disconnected_entity",
        "structured/supplier_components.csv",
        "SELECT supplier_id, 'supplier supplies no component' FROM suppliers"
        " WHERE supplier_id NOT IN (SELECT supplier_id FROM supplier_components)",
    ),
    (
        "disconnected_entity",
        "structured/components.csv",
        "SELECT component_id, 'component is used in no product BOM' FROM components"
        " WHERE component_id NOT IN (SELECT component_id FROM bill_of_materials)",
    ),
    (
        "stale_record",
        "structured/inventory.csv",
        "SELECT component_id || '@' || location_id, 'last counted ' || last_counted_date"
        " FROM inventory WHERE last_counted_date < %(stale)s",
    ),
    (
        "supplier_name_variant",
        "structured/purchase_orders.csv",
        "SELECT po.po_id, 'entered as ' || quote_literal(po.supplier_name_as_entered)"
        " FROM purchase_orders po JOIN suppliers s USING (supplier_id)"
        " WHERE po.supplier_name_as_entered <> s.name",
    ),
    (
        "missing_identifier",
        "structured/purchase_orders.csv",
        "SELECT po_id, 'component_id blank' FROM purchase_orders WHERE component_id = ''",
    ),
    (
        "identifier_format",
        "structured/purchase_orders.csv",
        "SELECT po_id, 'component_id ' || quote_literal(component_id) || ' (non-canonical)'"
        " FROM purchase_orders WHERE component_id <> ''"
        " AND component_id NOT IN (SELECT component_id FROM components)",
    ),
    (
        "conflicting_dates",
        "structured/purchase_orders.csv",
        "SELECT po_id, 'delivered before ordered' FROM purchase_orders"
        " WHERE actual_delivery_date < order_date",
    ),
    (
        "conflicting_dates",
        "structured/shipment_updates.csv",
        "SELECT shipment_event_id, 'eta before event_date (stale eta or wrong date)'"
        " FROM shipment_updates"
        " WHERE eta < event_date",
    ),
    (
        "duplicate_message",
        "structured/supplier_message_inbox.csv",
        "SELECT m.message_id, 'exact duplicate text: ' || min(o.message_id)"
        " FROM supplier_message_inbox m JOIN supplier_message_inbox o"
        " ON (o.sender, o.received, o.text) = (m.sender, m.received, m.text)"
        " AND o.message_id > m.message_id GROUP BY m.message_id",
    ),
    (
        "duplicate_event",
        "structured/shipment_updates.csv",
        "SELECT s.shipment_event_id, 'duplicate of ' || min(o.shipment_event_id)"
        " FROM shipment_updates s JOIN shipment_updates o"
        " ON (o.po_id, o.supplier_id, o.component_id, o.status, o.event_date, o.eta, o.carrier,"
        " o.note) = (s.po_id, s.supplier_id, s.component_id, s.status, s.event_date, s.eta,"
        " s.carrier, s.note)"
        " AND o.shipment_event_id < s.shipment_event_id GROUP BY s.shipment_event_id",
    ),
]


def scan_tables(conn: Connection[Any], as_of: date = SCENARIO_DATE) -> list[Issue]:
    """The issues of the operational tables (loaded by the seed step `tables`)."""
    params = {"as_of": as_of, "stale": as_of - timedelta(days=STALE_COUNT_DAYS)}
    issues = []
    for issue_type, file, query in CHECKS:
        for ref, note in conn.execute(query, params).fetchall():
            issues.append(Issue(issue_type, file, ref, note))
    return issues


def scan_documents() -> list[Issue]:
    """Superseded versions and suspected injections, from the document chunks."""
    issues = []
    for chunk in load_chunks():
        file = f"documents/{chunk.source_id}"
        ref = chunk.supplier_id or chunk.source_id
        if not chunk.is_latest:
            issues.append(Issue("stale_document", file, ref, "superseded version still in corpus"))
        if chunk.suspected_injection:
            issues.append(Issue("prompt_injection", file, ref, "instructions for the assistant"))
    return issues


def scan(conn: Connection[Any], as_of: date = SCENARIO_DATE) -> list[Issue]:
    """Every detected issue, tables first, then documents."""
    return scan_tables(conn, as_of) + scan_documents()


def to_finding(issue: Issue) -> SecurityFinding:
    """An issue as the contract's finding, for the card and the trace."""
    return SecurityFinding(
        source_id=f"{issue.file}#{issue.record_ref}",
        kind="data_quality",
        excerpt=short_excerpt(f"{issue.issue_type}: {issue.note}"),
        action_taken="reported, data left as delivered",
    )
