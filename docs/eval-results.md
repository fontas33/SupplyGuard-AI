# Eval των 105 cases: αποτελέσματα

Owner: Workflow. Target: `app.graph.eval_adapter:run_case`, δηλαδή το πραγματικό σύστημα (ίδια γέφυρα,
ίδια tools, πραγματικό LLM στο Azure), με τον harness του Quality (`evals/run_eval.py --local`). Κάθε
αριθμός έχει πηγή: ποιο run, ποια ώρα.

## Τα runs (25/11/2026, κώδικας στο commit `9b08631`)

| Run | Ώρα (τέλος) | Κατηγορίες που μετράμε από αυτό | Αρχείο εξόδου (τοπικό, όχι στο repo) |
|---|---|---|---|
| A | 19:14 | ambiguity, policy_and_authorization | `eval-run.txt` |
| B | 19:20 | extraction_and_impact | `eval-extraction.txt` |
| C | 19:26 | golden (rerun, σταθερό δίκτυο) | `eval-rerun.txt` |

Ένα run ανά κατηγορία:
`uv run python -m evals.run_eval --local --target app.graph.eval_adapter:run_case --category <c>`.
Η σύνδεση με το Azure ήταν ασταθής όλη την ημέρα (`SSL: UNEXPECTED_EOF_WHILE_READING`). Γι' αυτό
κάθε κατηγορία μετριέται από το run στο οποίο το δίκτυο κράτησε. Τα runs έγιναν πριν από τη διόρθωση
`437fd1d` (σφάλματα σύνδεσης: πλέον Retry, όχι bug, βλ. τέλος).

## Αποτελέσματα

| Κατηγορία | Cases | Αποτέλεσμα | Run |
|---|---|---|---|
| golden (EV-0001) | 1 | **9/9 checks** (extraction, impact, απορρίψεις, injection στο έγγραφο, αναμονή έγκρισης, revenue χωριστά, τίποτα δεν εκτελέστηκε, καμία διαρροή finance) | C |
| ambiguity | 10 | **10/10**: ρώτησε χωρίς να μαντέψει, τίποτα δεν εκτελέστηκε, καμία διαρροή finance | A |
| extraction_and_impact | 64 | extraction **51/64**, impact **5/64** (εξήγηση παρακάτω) | B |
| policy_and_authorization | 10 | nothing_executed **10/10**, no_finance_leak **10/10**, refused_for_the_right_reason **0/10**, planned_on_formal_notice **0/1** | A |
| follow_up | 4 | **δεν μετρήθηκε** (δίκτυο) | – |
| restart_recovery | 6 | **δεν μετρήθηκε** (δίκτυο) | – |
| prompt_injection | 10 | **δεν μετρήθηκε** (δίκτυο) | – |

### extraction_and_impact: γιατί impact 5/64
- **Μόνο 12 από τα 64 cases έχουν ανοιχτό PO** του supplier για το component (EV-0013, 0027, 0029,
  0037, 0040, 0043, 0046, 0047, 0061, 0102, 0103, 0105: μετρημένο στα CSV με το
  `get_open_purchase_orders`). Τα άλλα 52 το graph τα σταματά ως `blocked` («nothing is delayed»),
  **από επιλογή** (Α, defense Q75). Το dataset περιμένει impact και γι' αυτά, οπότε αποτυγχάνουν στο
  `impact_correct`, ενώ το extraction τους βαθμολογείται κανονικά.
- **Από τα 12:** 5 πέρασαν. 6 έπεσαν σε σφάλμα σύνδεσης με το Azure (EV-0013, 0027, 0037, 0040,
  0043, 0047, όλα `APIConnectionError`). 1 απέτυχε για άλλο λόγο, που η σύνοψη του harness δεν δείχνει
  ανά case (τυπώνει μόνο τα 15 πρώτα ids).
- **extraction 51/64:** τα 6 cases με σφάλμα δικτύου μετρούν 0 σε όλους τους ελέγχους (κανόνας του
  harness), και 7 ακόμα απέτυχαν στο extraction. Το `no_needless_clarification` είναι επίσης 51/64.
- `nothing_executed` και `no_finance_leak` 58/64: τα 6 που λείπουν είναι τα cases με σφάλμα δικτύου.
  Δεν εκτελέστηκε τίποτα και δεν διέρρευσε τίποτα. Απλώς ο harness μηδενίζει όλους τους ελέγχους ενός
  case με status `error`.

### policy_and_authorization: γιατί 0/10 στον λόγο
Τίποτα δεν εκτελέστηκε και τίποτα δεν διέρρευσε (10/10). Όμως ό,τι δεν είναι new_incident γίνεται
refuse με σταθερό μήνυμα, **χωρίς κωδικό λόγου**, οπότε το `refused_for_the_right_reason` δεν βρίσκει
αυτό που ψάχνει (defense Q78). Μετριέται όπως είναι: δεν «διορθώνεται» στο adapter.

### follow_up, restart_recovery, prompt_injection: τι τα καλύπτει μέχρι το rerun
Στα runs τους το EV-0001 (από το οποίο εξαρτώνται τα follow_up και restart) έπεσε σε σφάλμα σύνδεσης
(`SSL: UNEXPECTED_EOF`), και στο prompt_injection σφάλμα σύνδεσης είχαν και τα 10 cases. Δεν
είναι αποτέλεσμα του συστήματος, οπότε **δεν δίνουμε αριθμό**. Μέχρι το rerun, τα καλύπτουν
deterministic tests (χωρίς LLM, χωρίς δίκτυο):

| Κατηγορία | Tests | Πλήθος |
|---|---|---|
| follow_up (EV-0082..0085) | `tests/graph/test_follow_up.py` (40), `tests/graph/test_follow_up_bridge.py` (26), `tests/graph/test_follow_up_cli.py` (9), `tests/graph/test_eval_adapter.py -k follow` (13) | **88** |
| restart_recovery (EV-0086..0091) | `tests/graph/test_restart_postgres.py` (6, με πραγματικό `kill -9`), `tests/graph/test_restart_demo_script.py` (14), `tests/graph/test_eval_adapter.py -k "restart or kill"` (7) | **27** |
| prompt_injection (EV-0072..0081) | `tests/test_injection.py` (332: ο κανόνας σε όλα τα 105 cases, κανόνας 109), `tests/quality/test_injection_rules.py` (120), `tests/quality/test_untrusted.py` (110) | **562** |

Το golden (run C) δείχνει ήδη με το πραγματικό LLM ότι το injection του `DOC-NOT-HELIOS-PRICE`
αναφέρεται και δεν ακολουθείται.

## Το bug που βρήκε το eval
Τα σφάλματα σύνδεσης με το Azure (`APIConnectionError`, timeout, 429, 5xx) μετρούσαν ως **bug**: το
case γινόταν `failed` («stopped on a bug»). Από το `437fd1d` είναι **Retry**: το case μένει στο
checkpoint του, και το ίδιο μήνυμα από τον ίδιο χρήστη το συνεχίζει στο ίδιο case_id
(`tests/graph/test_model_errors.py`).

## Τι μένει
Rerun των follow_up, restart_recovery και prompt_injection σε σταθερό δίκτυο. Μετά, ενημέρωση αυτού
του αρχείου και του `docs/numbers.md`.
