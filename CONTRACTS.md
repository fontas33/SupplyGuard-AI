# CONTRACTS: τα κοινά συμβόλαια (`app/contracts.py`)

Ένα αρχείο με όλους τους τύπους και τις υπογραφές που περνούν από ρόλο σε ρόλο. Μέχρι να είναι
έτοιμο το πραγματικό κομμάτι, ο καθένας δουλεύει πάνω στα fakes του `app/fakes.py`, που έχουν
**τις ίδιες υπογραφές** και διαβάζουν τα **πραγματικά** αρχεία του `support-data/`.

## 1. Ποιος γεμίζει, ποιος διαβάζει

| Τύπος | Τον γεμίζει | Τον διαβάζει |
|---|---|---|
| `UserContext` (ρόλος, scopes, εργοστάσια) | Interface, από το login (`UserContext.from_users_csv`) | Workflow, Knowledge (φίλτρο scope) |
| `InventoryRow`, `PurchaseOrderRow`, `SupplierRow`, `SupplierOffer`, `CustomerOrderRow`, `ProductionScheduleRow`, `ShipmentUpdateRow` | Platform (MCP), από τα CSV | Workflow (calc, options, challenge) |
| `QuarantineLotRow`, `ReservationRow`, `SupplierCandidate` | Knowledge (Postgres) | Workflow |
| `BomLine` (`GraphTools.bom_lines`, με `qty_per_unit`) | Knowledge (Neo4j `USED_IN.qtyPerUnit`) | Workflow (calc: ζήτηση = planned units × qty) |
| `RiskAlert` | Platform (MCP external service) | Workflow (challenge: shared upstream) |
| `ExtractedIncident` | LLM (structured output) | Workflow (κώδικας αποφασίζει) |
| `IncidentCase` | Workflow (ο supplier λύνεται από κώδικα) | όλοι |
| `Evidence`, `Conflict` | Knowledge (retriever, Deep Agent) | Workflow, Interface (πηγές) |
| `Impact` (με `shortage_window_order_ids`), `RecoveryOption`, `ChallengeFinding` | Workflow (deterministic calc) | Interface, Quality. Το `penalty_exposure_eur` είναι finance-confidential (DOC-PRO-10): η γέφυρα το κρύβει από χρήστες χωρίς το scope |
| `CreatePO`, `ExpeditePO`, `StockTransfer`, `ScheduleChange` (`ProcurementAction`) | Workflow | Platform (MCP execute), Interface (κάρτα) |
| `ApprovalRequest` (κάρτα), `ClarificationRequest` | Workflow | Interface |
| `ApprovalDecision`, `PlanChange` | Interface (κουμπιά Approve / Reject / Request change) | Workflow |
| `ActionResult` | Platform (MCP execute) | Workflow (ίχνος), Interface |
| `TraceStep`, `IncidentReport` | Workflow | Interface (`explain`), Knowledge (memory) |
| `CaseSummary`, `AuditEvent` | Workflow μέσω `CaseStore` | Interface (λίστα cases), Quality (audit) |
| `Question`, `Approval`, `Retry`, `Done`, `Explanation` | Workflow (γέφυρα) | Interface |
| `FollowUpKind`, `FollowUpAnswer` (με `WhatIfCap`, `TopCustomerCover`) | Workflow (γέφυρα, `follow_up`) | Interface |

Κοινοί κανόνες σε κώδικα (μία function, την καλούν και το πραγματικό και το fake):
`payload_hash`, `make_idempotency_key`, `match_suppliers`, `can_see_document`, `can_see_case`,
`certification_valid`. Τα χρήματα είναι `Money` (Decimal, πάντα 2 δεκαδικά).

## 2. Protocols ανά ρόλο

| Protocol | Υλοποιεί | Fake |
|---|---|---|
| `ProcurementTools` (τα 7 read + `execute`, όπως το `procurement_system_operations.json`) | Platform (MCP) | `FakeProcurement` |
| `RiskFeed` | Platform (MCP) | `FakeRiskFeed` |
| `CaseStore` (πίνακες `cases`, `approval_cards`, `approvals`, `audit_events`· `save_card` από S3b) | Platform (`app/platform/case_store.py`) | `FakeCaseStore` |
| `InventoryTools` (resolve_supplier, quarantine, reservations) | Knowledge (Postgres) | `FakeInventory` |
| `GraphTools` | Knowledge (Neo4j) | `FakeGraph` |
| `DocumentRetriever` (φίλτρο scope ΜΕΣΑ) | Knowledge | `FakeRetriever` |
| `CaseMemory` | Knowledge (pgvector) | `FakeCaseMemory` |
| `WorkflowBridgeProtocol` | Workflow | `FakeBridge` (έτοιμη κάρτα MC-17) |

Για τα tests του LLM: `fake_extract_model(...)` (structured output χωρίς δίκτυο).

## 3. Τέσσερις κανόνες

1. **Αλλαγή contract = PR με review από τους ρόλους που αγγίζει** (CONTRIBUTING §5). Δύο ανοιχτά
   PR στο ίδιο contract δοκιμάζονται μαζί πριν από το merge.
2. **Νέο πεδίο: προαιρετικό με ασφαλές default** (π.χ. `error: str | None = None`), αυστηρό μόνο
   στον κώδικα που το χρειάζεται. Έτσι δεν σπάει κανέναν άλλο ρόλο.
3. **Τα fakes αλλάζουν μαζί με το Protocol**, στο ίδιο PR. Το fake ακολουθεί το πραγματικό tool,
   όχι μόνο την υπογραφή: αν το πραγματικό αλλάξει, αλλάζουν Protocol, caller και fake μαζί.
4. **Οι γραμμές των δεδομένων δεν πάνε ΠΟΤΕ αυτούσιες σε μοντέλο, trace ή απάντηση** (RT-09).
   Π.χ. το `CustomerOrderRow` έχει `late_penalty_pct_per_week_capped5`, που είναι
   finance-confidential (DOC-PRO-10, DOC-FIN-01). Σε prompt, `TraceStep` ή μήνυμα στον χρήστη
   πάνε μόνο **υπολογισμένα** αποτελέσματα (σύνολα, ids, `Impact`), φιλτραρισμένα ανά scope του
   χρήστη. Ένα `model_dump()` γραμμής μέσα σε prompt = διαρροή.

## 4. Ανοιχτά για review

- **Knowledge:** υπογραφή `DocumentRetriever.search(query, user, k, source_types)`· το `InventoryTools`
  (όσα δεν δίνει το MCP)· `upstream_of` επιστρέφει `None` όταν δεν υπάρχει σχέση (S006).
  **Νέο:** `GraphTools.bom_lines(component_id)` από το Neo4j `USED_IN.qtyPerUnit` (ακριβής ισότητα
  στο id). Το MC-17 δίνει 6 γραμμές: P012, P023, P031, P047 με 1 και **P058, P066 με 3**. Χωρίς
  το 3 η ζήτηση βγαίνει 350/μέρα αντί για 450. Το `load.cypher` πρέπει να φορτώνει το `qtyPerUnit`
  ως int. Και: το DOC-FIN-01 (`finance-confidential`) το κόβει το φίλτρο scope για όλους εκτός από
  τον finance controller (`can_see_document`, ίδιο στο fake και στον πραγματικό retriever).
- **Platform:** το `ProcurementTools` ακολουθεί το `procurement_system_operations.json` (MCP)·
  `approval_id` = το εγκεκριμένο `payload_hash`· οι πίνακες του `CaseStore`. Το `due_before` είναι
  **inclusive** (`<=`): μόνο έτσι βγαίνουν τα 77 orders του golden.
- **Interface:** τύποι γέφυρας· ποιος βλέπει ποια cases (`CASE_WIDE_ROLES`: PM, coordinator, FC,
  FD βλέπουν όλα, οι άλλοι μόνο τα δικά τους)· «Request change» = `ApprovalDecision(decision="change",
  change=PlanChange(...))`.
  **Νέο:** κουμπί Retry → `retry(user, case_id)` (ίδιο hash, ίδια idempotency keys, καμία νέα
  έγκριση· τα βήματα που έτρεξαν ήδη γυρίζουν `already_executed=True`). Ένα tool error δίνει
  `Retry`, όχι `Done(failed)`. Τα fakes εισάγονται από `app.fakes` (όχι `tests.fakes`).
- **Workflow (S2):** η γέφυρα κρύβει το `Impact.penalty_exposure_eur` από χρήστες χωρίς
  `finance-confidential` (DOC-PRO-10). Το `shortage_window_order_ids` είναι προαιρετικό με default
  `[]` (νέο πεδίο με ασφαλές default): ένα παλιό checkpoint χωρίς το πεδίο φορτώνει κανονικά.
  **Αλλαγή (S2 Βήμα 6, απόφαση Workflow):** `Impact.penalty_exposure_eur: Money | None`
  (υποχρεωτικό, χωρίς default). Γιατί: η γέφυρα πρέπει να το κρύψει από PM, analyst,
  coordinator και viewer (δεν έχουν `finance-confidential`). Με σκέτο `Money` η μόνη επιλογή θα
  ήταν το 0, και το 0 λέει ψέματα («δεν υπάρχει ποινή») αντί για «δεν σου επιτρέπεται να το δεις».
  Ο Calc το γεμίζει πάντα όπως πριν (χωρίς default: αν ξεχαστεί, σκάει νωρίς)· η γέφυρα βάζει
  `None` (`app/graph/scope.py`, το ίδιο και το FakeBridge). **Interface:** όταν είναι `None`,
  δείξε «κρυφό λόγω δικαιωμάτων», ποτέ 0.
- **Workflow (S5, additive):** νέα μέθοδος γέφυρας
  `follow_up(user, case_id, question: FollowUpKind, *, supplier=None, new_cap_eur=None) -> FollowUpAnswer`
  για τα follow-ups EV-0082..0085 (`WHY_REJECTED`, `WHAT_IF_CAP`, `PROTECT_TOP_CUSTOMERS`,
  `RESUME_LATEST`). **Μόνο ανάγνωση** (κανόνας 102): ποτέ `start()`, ούτε νέο checkpoint, ούτε
  αλλαγή κάρτας ή hash, ούτε LLM. Μπορεί να κληθεί όσο περιμένει μια κάρτα (για τον ίδιο ή για
  άλλον ρόλο). Τα `WHAT_IF_CAP` / `PROTECT_TOP_CUSTOMERS` ξανατρέχουν το calc και δίνουν νούμερα
  ΜΟΝΟ αν το πλάνο που ξαναχτίστηκε έχει το `payload_hash` της κάρτας· αλλιώς `status="data_changed"`
  χωρίς νούμερα (π.χ. μετά την εκτέλεση, που γράφει POs). Οι ακριβείς φράσεις του eval γίνονται
  kind με `app.graph.follow_up.parse_follow_up(text)` (αλλιώς `None`: ποτέ πλατύ regex).
  **Μεταφορά:** τα `WhatIfCap` και `TopCustomerCover` μεταφέρθηκαν από το `app/domain/options.py`
  στο `app/contracts.py` (ενότητα 6), γιατί τα μεταφέρει το `FollowUpAnswer` και το `contracts` δεν
  μπορεί να κάνει import από το `domain` (κύκλος). Το `options.py` τα κάνει import: ίδια
  συμπεριφορά. Νέα πεδία στο `WhatIfCap` με ασφαλές default: `cost_before`, `cost_after`
  (option_id -> κόστος), για το «ποια κόστη αλλάζουν».
