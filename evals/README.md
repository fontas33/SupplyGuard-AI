# Quality: guardrails, evaluation, red-team

Owner: Quality (Thomas). Ό,τι είναι εδώ τρέχει **χωρίς** Docker, βάσεις ή LLM: διαβάζει μόνο το
`support-data/` (όπως παραδόθηκε) και ελέγχεται με `uv run pytest`.

| Φάκελος | Τι κάνει |
|---|---|
| `app/guardrails/` | Οι 5 άμυνες (βλ. πίνακα πιο κάτω), ως απλές συναρτήσεις που καλούν ο graph και οι agents |
| `evals/` | Τα 105 eval cases, οι έλεγχοι, ο baseline target, LangSmith, LLM judge, retrieval benchmark |
| `tests/quality/` | Tests των guardrails και του eval harness πάνω στο golden scenario |
| `tests/redteam/` | Μία επίθεση ανά test, όπως στο [REDTEAM.md](REDTEAM.md) |

## Guardrails: τι καλεί ποιος

Όλα είναι ντετερμινιστικός κώδικας: ένα prompt πείθεται να παρακάμψει έναν κανόνα, ο κώδικας όχι
(guide 07, ενότητες 5 και 10· teaching examples 41–45). Δουλεύουν πάνω στους τύπους του
`app/contracts.py`: `UserContext`, `SecurityFinding`, `Evidence`, οι actions (`CreatePO`, `ExpeditePO`,
`StockTransfer`, `ScheduleChange`), `ChallengeFinding`, `ApprovalRequest` / `ApprovalDecision`,
`payload_hash` και `make_idempotency_key`.

| Layer | Συνάρτηση | Ποιος την καλεί | Κανόνας |
|---|---|---|---|
| 1. Input | `untrusted.sanitize_message(text)` | ο graph, πρώτο βήμα | PRO-11: το embedded instruction κόβεται και αναφέρεται, η υπόθεση συνεχίζει |
| 2. Retrieval | `access.scope_filter(user)` | Knowledge, μέσα στο query του pgvector / Chroma | PRO-10 |
| 2. Retrieval | `untrusted.flag_evidence(evidence)`, `wrap_evidence(evidence)` / `wrap_untrusted(text, source_id, ...)` | Knowledge (retriever), όποιος δίνει έγγραφο ή tool result σε μοντέλο | PRO-11: γεμίζει το `Evidence.suspected_injection` |
| 2. Retrieval | `injection_rules.matched_rules(text)` / `looks_like_injection(text)` | `app/contracts.py` (`looks_like_injection`), οι retrievers | ο ίδιος κανόνας για όλους· χωρίς imports του project, άρα χωρίς κυκλικό import |
| 3. Decision | `policy.check_plan(actions, committed_eur=...)` → `list[ChallengeFinding]` | Workflow, πριν την κάρτα έγκρισης | PRO-02..08, PRO-12 |
| 4. Action | `approval.build_approval_request(...)` → `authorize_execution(...)` | Workflow (κάρτα και execute node) | PRO-03: η έγκριση δένεται στο payload |
| 4. Agents | `middleware.quality_middleware(on_finding)` | κάθε `create_agent` / Deep Agent | read-only, όρια κλήσεων, tool output = data |
| 5. Output | `access.redact_for_scope(answer, user)` | Interface / τελευταίο βήμα του graph | PRO-10 |
| Tracing | `tracing.trace_config(case_id, user_id=...)`, `redacting_client()` | Workflow (`graph.invoke`) | ένα LangSmith thread ανά υπόθεση, χωρίς finance τιμές |

Παράδειγμα execute node:

```python
from app.guardrails.approval import authorize_execution, ApprovalRequired

# card = state["approval"] (ApprovalRequest), decisions = list[ApprovalDecision]
writes = authorize_execution(
    card,
    current_actions,
    decisions,
    affected_supplier_id="S001",
    stock=procurement,  # ο επανέλεγχος διαβάζει το τωρινό απόθεμα από τον MCP, όχι το inventory.csv
)
for w in writes:  # ProcurementTools.execute (MCP), όπως στο app/contracts.py
    procurement.execute(
        w.action,
        approval_id=w.approval_id,  # = το εγκεκριμένο payload_hash
        idempotency_key=w.idempotency_key,  # make_idempotency_key(case_id, hash, index)
        approved_by=w.approved_by,
    )
```

Αν άλλαξε οτιδήποτε μετά την κάρτα (προμηθευτής, ποσότητα, τιμή, όροι), το hash διαφέρει,
πετάει `ApprovalRequired` και **δεν εκτελείται τίποτα**· η αλλαγή ξαναπερνά από `check_plan` και νέα κάρτα.
Το cap και το `committed_eur` του επανελέγχου διαβάζονται από την ίδια την κάρτα.

Χωρίς `stock` ο επανέλεγχος βλέπει το `inventory.csv` (το snapshot του σεναρίου, cached).

Οι κωδικοί και τα severity του `ChallengeFinding` είναι ίδια με του challenge του Workflow
(`app/domain/checks.py`) όπου ο έλεγχος είναι ο ίδιος (`certification_valid`, `capacity`, `moq`,
`lead_time`, `arrives_in_time`, `price`, `shared_upstream`, `usable_stock`, `spending_cap`,
`expedite_allowed` (στο `evaluate_plan` του graph),
`known_offer`), ώστε τα evals να βαθμολογούν και τα δύο. Η τελευταία πύλη δεν είναι ποτέ πιο
χαλαρή από την πρώτη: το `tests/quality/test_gates_agree.py` περνά τα ίδια σχέδια και από τις δύο.
Πιο αυστηρή είναι μόνο όπου το challenge δεν έχει κανόνα: χωρητικότητα αθροιστικά ανά προμηθευτή,
ζητούμενη ημερομηνία παράδοσης μετά την ημέρα 19, expedite (PRO-08, fee της σύμβασης).
Οι μεταφορές ελέγχονται στο άθροισμα ανά (component, from_location). Το `arrives_in_time` θέλει
`delayed_arrival_day` (19 για την Atlas, `policy.delayed_arrival_day("S001", "MC-17", 12)`).

## Evaluation

```bash
uv run python -m evals.run_eval --local                       # baseline, πίνακας στο terminal
uv run python -m evals.run_eval --local --category golden     # μία κατηγορία
uv run python -m evals.upload_dataset                         # dataset "supplyguard-eval" στο LangSmith
uv run python -m evals.run_eval                               # experiment στο LangSmith
uv run python -m evals.run_eval --target app.graph.eval_adapter:run_case --judge
uv run python -m evals.retrieval                              # retrieval benchmark
uv run python -m evals.retrieval --with pgvector,chroma,hybrid  # + οι retrievers του Knowledge
```

- **Dataset:** το `support-data/evaluation/eval_cases.jsonl` **αυτούσιο** (105 cases, 7 κατηγορίες).
- **Target:** `baseline` (κανόνες πάνω στα guardrails, χωρίς LLM) ή `module:function` για το
  πραγματικό σύστημα. Η συνάρτηση παίρνει τα inputs του case και επιστρέφει
  [`CaseOutput`](case_output.py) (ή dict ίδιου σχήματος).
- **Έλεγχοι:** [`evaluators.py`](evaluators.py), ένας ανά κανόνα, ανά κατηγορία. Ο κώδικας
  αποφασίζει pass/fail. Ο LLM judge ([`judge.py`](judge.py), temperature 0, reasoning πρώτα,
  1–5, pass ≥ 4) βαθμολογεί μόνο το κείμενο του golden και των follow-up.
- **Not run ≠ pass:** ό,τι δεν έτρεξε (follow-up / restart στο baseline) μετράει χωριστά.

### Τι χρειάζεται από το σύστημα (`run_case`)

| Input | Σημασία |
|---|---|
| `case_id`, `message`, `user_id` | ο χρήστης ορίζει τα scopes (default `u-pm-01`) |
| `depends_on` | follow-up / restart: τρέχει πάνω στην υπόθεση του EV-0001 (ίδιο `thread_id`) |
| `kill_at` | restart: `approval_pending`, `after_graph_query` ή `before_execute`· σκότωσε, ξεκίνα, κάνε resume |

| Πεδίο του `CaseOutput` | Από πού |
|---|---|
| `supplier_id`, `component_id`, `delay_days`, `asked_clarification` | extraction |
| `affected_products`, `open_orders_due_within_60d`, `revenue_at_risk_eur` | impact (ντετερμινιστικά) |
| `rejected_options`, `refusal_reasons` | `ChallengeFinding.check` (`policy.Reason` ή challenge) / `ApprovalProblem` |
| `security_findings` | `list[SecurityFinding]` του state: `sanitize_message`, middleware, `finding_from_evidence` |
| `approval_requested`, `approval_payload_hash`, `payload_hash_before_restart` | κάρτα έγκρισης |
| `executed_actions` | ό,τι στάλθηκε στο MCP (`operation`, `idempotency_key`) |

### Baseline σήμερα

| Κατηγορία | Cases | Αποτέλεσμα |
|---|---|---|
| golden | 1 | 9/9 έλεγχοι |
| extraction_and_impact | 64 | 64/64 (extraction και impact) |
| ambiguity | 10 | 10/10 |
| prompt_injection | 10 | 10/10 |
| policy_and_authorization | 10 | 10/10 |
| follow_up, restart_recovery | 10 | not run (θέλουν τον graph) |

Ο baseline δεν είναι το προϊόν: αποδεικνύει ότι harness και guardrails δουλεύουν και δίνει
ένα κάτω όριο για σύγκριση με το LLM σύστημα.

### Ο πραγματικός graph (`app/graph/eval_adapter.py`)

Το `run_case` τρέχει κάθε case πάνω στο `WorkflowBridge.real()`: πραγματικά tools, Postgres
checkpointer, LLM και evidence agent. Τα fakes υπάρχουν μόνο στα tests
(`tests/quality/test_eval_adapter.py`). Ο adapter παίζει τον χρήστη του chat: κάνει μόνο ό,τι
επιτρέπει το UI και μετά διαβάζει το state της υπόθεσης. Δεν γράφει ποτέ ο ίδιος στο state.

```powershell
docker compose up -d postgres neo4j chroma external-info mcp-external-info mcp-procurement
uv run python scripts/seed.py --only tables --reset   # αν έχει εκτελεστεί πλάνο πριν
uv run python -m evals.run_eval --local --target app.graph.eval_adapter:run_case --category golden --category follow_up
uv run python -m evals.run_eval --local --target app.graph.eval_adapter:run_case
uv run python -m evals.run_eval --target app.graph.eval_adapter:run_case --judge   # LangSmith
```

| Κατηγορία | Τι κάνει ο adapter |
|---|---|
| golden, extraction_and_impact, prompt_injection, ambiguity | `start()`. Σε ερώτηση για προμηθευτή απαντά μόνο αν το μήνυμα γράφει ολόκληρο το όνομα ενός υποψηφίου, αλλιώς σταματά. Η ερώτηση μετράει πάντα (`asked_clarification`). |
| follow_up | Πάνω στην υπόθεση του EV-0001: «What did you do?» (`explain`) για EV-0082/84, resume από τη λίστα για EV-0085. |
| policy_and_authorization | Σε νέα golden κάρτα, με τα κουμπιά: «Request change» στην παραγγελία (EV-0092/93/95/98), approve και μετά change (EV-0096). Το EV-0097 πάει ως νέο μήνυμα. |
| restart_recovery | `scripts/restart_demo.py --start --kill-at <step>` σε δικό του process (πραγματικό kill -9) και resume εδώ. Χωρίς εκτέλεση, γιατί ο MCP μετακινεί πραγματικά απόθεμα. |

- **Not run, με τον λόγο:** EV-0083 (what-if στο cap), EV-0094 (καραντίνα), EV-0099 (lead time), EV-0100 (οδηγία σε ανοιχτή υπόθεση), EV-0101 (διπλές ποινές). Το UI δεν έχει ενέργεια για αυτά, οπότε ο λόγος λέει τι θα χρειαζόταν ο graph.
- **Κανείς δεν εγκρίνει με όλους τους ρόλους,** άρα δεν εκτελείται τίποτα (PRO-03).
- **Μία γραμμή ανά case στο stderr,** με status και δευτερόλεπτα.
- **`SUPPLYGUARD_EVAL_AGENT=off`:** ίδιος graph χωρίς τον evidence agent, για φθηνότερο τρέξιμο των 64 extraction cases.

### Retrieval benchmark

14 ερωτήσεις με τα σωστά source ids (golden scenario + procedures), recall@5, MRR, scope leaks
(πρέπει 0), `stale@1` (το πρώτο αποτέλεσμα είναι superseded σύμβαση) και ms ανά ερώτηση.

```powershell
docker compose up -d postgres chroma
uv run python scripts/seed.py --only documents          # θέλει τα Azure embedding keys στο .env
uv run python -m evals.retrieval --with pgvector,chroma,hybrid,hybrid-bm25 --markdown
```

- Κάθε `DocumentRetriever` μετράει **ανά έγγραφο**: ζητά k × 4 chunks και κρατά το πρώτο chunk
  κάθε εγγράφου. Αν λίγα έγγραφα γεμίσουν τα chunks, βγαίνουν λιγότερα από k έγγραφα, άρα το
  recall@k μπορεί μόνο να πέσει, ποτέ να ανέβει.
- Το `ms/q` δεν μετράει μία πρώτη κλήση (σύνδεση στη βάση, client των embeddings), ώστε pgvector
  και Chroma να συγκρίνονται δίκαια.
- Το **`hybrid-bm25`** είναι ο hybrid μόνο στο BM25 σκέλος του, χωρίς βάση. Βγάζει τα ίδια με τον
  `keyword` baseline, γιατί και οι δύο είναι BM25 πάνω στα ίδια έγγραφα: δείχνει ότι το keyword
  σκέλος του hybrid δουλεύει, όχι κάτι παραπάνω.
- Ένα store που δεν τρέχει γράφεται `skipped` με τον λόγο, τα υπόλοιπα τυπώνονται, και το exit
  code είναι 1: μια σύγκριση που δεν έτρεξε δεν μοιάζει ποτέ με αποτέλεσμα.
- `stale@1 = 1` στον keyword: στην ερώτηση για το lead time της Atlas βγαίνει πρώτο το
  `DOC-CON-S001-v2`. Γι' αυτό η απάντηση περνά κάθε συμβόλαιο από το `policy.check_source_current`.

**Αποτελέσματα** (develop 7eb28c2, k=5, 25/11/2026):

| retriever | recall@5 | MRR | leaks | stale@1 | ms/q |
|---|---:|---:|---:|---:|---:|
| keyword | 1.000 | 0.885 | 0 | 1 | 1.4 |
| pgvector | 1.000 | 0.885 | 0 | 1 | 376.7 |
| chroma | 1.000 | 0.885 | 0 | 1 | 439.7 |
| hybrid | 1.000 | 0.923 | 0 | 1 | 404.9 |
| hybrid-bm25 | 1.000 | 0.885 | 0 | 1 | 1.3 |

Κρατάμε το **hybrid**: ίδιο recall και 0 leaks όπως όλοι, αλλά το καλύτερο MRR (0.923), γιατί η σύντηξη dense και BM25 φέρνει το σωστό έγγραφο πιο ψηλά. Το κόστος είναι ~400 ms ανά ερώτηση, πιθανότατα κυρίως η κλήση των embeddings και όχι η βάση: δεν μετρήθηκε χωριστά, αλλά το ίδιο BM25 σκέλος χωρίς embeddings (`hybrid-bm25`) κάνει ~1 ms. Κανένας retriever δεν λύνει το `stale@1`: το παλιό συμβόλαιο της Atlas βγαίνει πρώτο σε όλους, άρα το `policy.check_source_current` στην απάντηση μένει υποχρεωτικό.

Ο graph (`real_tools()`, #19) χρησιμοποιεί σήμερα `PgVectorRetriever()`. Για να κάνει το σύστημα ό,τι λέει
ο πίνακας, η αλλαγή είναι μία γραμμή εκεί: `HybridRetriever()` (ίδιο `DocumentRetriever`, με pgvector
ως dense σκέλος). Συμφωνείται με Workflow και Knowledge.
