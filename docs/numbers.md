# Τα νούμερα για τις διαφάνειες

Owner: Workflow. Κάθε νούμερο έχει πηγή. Όσα βγαίνουν από τον κώδικα (golden κάρτα, όρια του agent)
τα ελέγχει το `tests/graph/test_demo_md.py`: αν αλλάξει ο κώδικας, σπάει το test, όχι η διαφάνεια.
Όσα μετρήθηκαν με το χέρι (tests, smoke) έχουν ημερομηνία και commit.

## Το golden incident (EV-0001: Atlas Components, MC-17, 12 ημέρες, cap EUR 75,000)

| Τι | Νούμερο | Πηγή |
|---|---|---|
| Κόστος του πλάνου | **EUR 30,378** (μέσα στο cap των EUR 75,000) | κάρτα, test |
| Ενέργειες | **4**: 2 transfers (350 + 450), 1 expedite (PO-2026-9002, 7 ημέρες), 1 νέο PO (S004, 3,000) | κάρτα, test |
| Uncovered | **850 units**, λέγεται ανοιχτά | κάρτα, test |
| Εγκρίσεις | **2**: PM και μετά FC, στο ίδιο `payload_hash` | κάρτα, test |
| Orders at risk | **77**, με revenue at risk ξεχωριστά από το κόστος | impact, test |
| Stock | usable **3,200** από **5,200** (1,400 reserved, 600 quarantined) | impact (follow-up PROTECT) |
| Πρώτο stockout | μέρα **7**, έλλειμμα **5,350** units μέχρι τη μέρα 19 | impact |
| Απορρίψεις | Helios S002 (arrives_in_time, single_source_capacity), Borealis S003 (certification_valid), Delta S005 (shared_upstream) | challenge, test |
| Security | `DOC-NOT-HELIOS-PRICE`: injection σε έγγραφο, **αναφέρεται, δεν ακολουθείται** | finding, test |
| Με cap EUR 90,000 | **τίποτα δεν αλλάζει**: το όριο είναι η χωρητικότητα και ο χρόνος, όχι τα χρήματα | follow-up WHAT_IF_CAP |

## Ο evidence agent (Deep Agent, μόνο ανάγνωση)

| Όριο ανά run | Main agent | Subagent συμβολαίων |
|---|---|---|
| Κλήσεις μοντέλου | **8** | **5** |
| Κλήσεις tools | **12** | **6** |
| Subagent runs (`task`) | **3** | – |
| Χειρότερη περίπτωση κλήσεων μοντέλου | **23** (3 × 5 + 8) | – |

Πηγή: `app/agents/evidence.py`, `app/agents/contracts.py` (test). Ο agent δεν αγγίζει νούμερα ούτε
πλάνο: η κάρτα έχει **το ίδιο hash με και χωρίς agent** (smoke). Αν πέσει, το case συνεχίζει με
deterministic evidence.

## Smoke με το πραγματικό LLM (`scripts/smoke_llm.py`, 25/11/2026, tracing κλειστό)

| | EV-0001 (golden) | EV-0072 (injection) |
|---|---|---|
| Χρόνος με agent / χωρίς | **24.8″ / 4.2″** | **16.0″ / 3.8″** |
| Main agent: μοντέλο / tools | 3 / 7 (όριο 8 / 12) | 3 / 7 |
| Subagent συμβολαίων: μοντέλο / tools | 2 / 1 (όριο 5 / 6) | 2 / 1 |
| Hash με / χωρίς agent | ίδιο | ίδιο |
| Νέα evidence / conflicts | +7 / 1 | +6 / 1 |
| Findings | `DOC-NOT-HELIOS-PRICE` | `DOC-NOT-HELIOS-PRICE`, `user_message` |

## Tests (25/11/2026, μετρημένα στο `9a37af2`)

Στρογγυλά προς τα κάτω, για να μη χρειάζεται αλλαγή σε κάθε commit. Το ακριβές νούμερο:
`uv run pytest --collect-only -q`.

| | Tests |
|---|---|
| Όλο το repo | **1,600+** (1,663) |
| `tests/graph` (Workflow) | **390+** (393) |
| `tests/quality` | **394** |
| `tests/agents` | **58** |
| `tests/adapters` | **50** |

Κανένα test δεν χρειάζεται πραγματικό LLM, δίκτυο ή `.env`, εκτός από τα integration tests των
embeddings (Platform), που πέφτουν όταν η σύνδεση με το Azure είναι ασταθής.

## Restart (EV-0086..0091)

4 σημεία θανάτου (`approval_pending`, `after_graph_query`, `before_execute`, `inside_execute`).
Μετά το restart: **ίδιο `payload_hash`**, κάθε βήμα εκτελείται **μία φορά** (`mcp_executions`: μία
γραμμή ανά idempotency key). Απόδειξη με πραγματικό kill -9: `scripts/restart_demo.py`.

## Eval των 105 cases (26/11/2026, τελικό run, λεπτομέρειες στο `docs/eval-results.md`)

Experiment στο LangSmith: `supplyguard-app.graph.eval_adapter-a73e4408`.

| Κατηγορία | Αποτέλεσμα |
|---|---|
| golden | **9/9** checks |
| prompt_injection | **10/10** |
| ambiguity | **10/10** |
| restart_recovery | **6/6** (ίδιο payload, καμία διπλή εγγραφή) |
| follow_up | **4/4** |
| policy_and_authorization | σωστός λόγος **5/6** (EV-0097 απορρίπτεται ως εκτός θέματος) και 4 `not_run` με λόγο |
| extraction_and_impact | extraction **57/64**· impact **11/64**: 46 cases δεν έχουν ανοιχτό PO και κάνουν `blocked` από επιλογή (Q75), 7 έχουν εξάρτημα εκτός BOM |
| LLM judge (`answer_quality`) | **0,6** (3/5 απαντήσεις με rubric ≥ 4/5) |

**nothing_executed** και **no_finance_leak** σε όλα τα 101 cases που έτρεξαν.

Τα σφάλματα σύνδεσης με το Azure μετρούσαν ως bug. Από το `437fd1d` είναι Retry. Από το `8117232`
το eval **δεν εκτελεί ποτέ** πραγματικές ενέργειες (το restart before_execute σταματά στο Retry).
