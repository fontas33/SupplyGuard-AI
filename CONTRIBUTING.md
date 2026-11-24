# CONTRIBUTING — SupplyGuard AI

Η συμφωνία της ομάδας για το πώς δουλεύουμε. Ισχύει για όλους.
Η εκκίνηση και οι εντολές είναι στο [README](README.md). Η ροή clone → branch → PR → review είναι η ίδια με το HelpDesk Lite.
Ό,τι είναι ακόμα σε `[αγκύλες]` το αποφασίζουμε στην πορεία.

---

## 1. Ομάδα και ρόλοι

| Ρόλος | Ιδιοκτήτης | Φάκελος | Ευθύνη |
|---|---|---|---|
| Platform | Antonia Charalampaki | `docker-compose.yml`, `Dockerfile`, `.env.example`, `db/`, `app/config.py`, `pyproject.toml`, `README.md` | Όλα τα services με μία εντολή, συνδέσεις, checkpointer, [MCP servers ως services] |
| Knowledge | Christina Gkoutha | `app/knowledge/`, `scripts/` (loading) | Φόρτωση `support-data/` σε Postgres, pgvector, ChromaDB, Neo4j· retrieval (και hybrid) με φίλτρο δικαιωμάτων· data-quality |
| Workflow | Georgios Koniditsiotis | `app/graph/`, `app/agents/` | LangGraph κύκλος της υπόθεσης, interrupts, recovery· `create_agent` και Deep Agents· επιχειρησιακοί υπολογισμοί |
| Interface | Maria-Anthi Katsarou | `app/ui/` | Chainlit, login/ρόλοι, πρόοδος, αποδείξεις, κάρτα έγκρισης, follow-ups, resume |
| Quality | Thomas Papanotas | `evals/`, `tests/` | LangSmith, 105 eval cases, retrieval benchmark (pgvector / Chroma / hybrid), red-team |

> Οι ρόλοι είναι ίδιοι με το HelpDesk Lite. Οι **νέες** ευθύνες (MCP procurement server,
> υπολογισμοί κόστους, guardrails για prompt injection) σε `[αγκύλες]` μέχρι να τις μοιράσουμε.

**Συντονισμός:** δεν υπάρχει μόνιμος συντονιστής. Το daily το τρέχει **εναλλάξ** ένα μέλος κάθε μέρα, με τη σειρά
Platform → Knowledge → Workflow → Interface → Quality. Όποιος τρέχει το daily εκείνη τη μέρα κρατάει τον χρόνο,
γράφει τις αποφάσεις στο Discord και φέρνει σε επαφή όποιον έχει μπλοκάρει.

Ο ιδιοκτήτης ενός ρόλου αποφασίζει για τις τεχνικές λεπτομέρειες του φακέλου του.
Αλλαγές που επηρεάζουν άλλους περνούν από το `app/contracts.py` (βλ. §5).

---

## 2. Κοινές τεχνικές επιλογές

| Θέμα | Επιλογή |
|---|---|
| Python | 3.13 |
| Package manager | uv (`pyproject.toml` + `uv.lock` στο repo) |
| LLM | Azure OpenAI — deployment **gpt-4.1-mini**, ρυθμίζεται από το `.env` |
| Embedding model | Azure OpenAI `text-embedding-3-small` (ίδιο για pgvector και ChromaDB) |
| LangSmith project | `supplyguard-ai` |
| Formatter / linter / τύποι | ruff · mypy (`uv run mypy`) |
| Γλώσσα κώδικα & commits | Αγγλικά |
| Φιλοξενία repo | Codeberg — `codeberg.org/Antonia_Charalampaki/supplyguard-ai` |

---

## 3. Δομή repo

```
app/
  config.py      ← συνδέσεις (Platform)
  contracts.py   ← κοινά συμβόλαια (State, tools, approval, audit)
  graph/         ← Workflow (LangGraph)
  agents/        ← Workflow (create_agent, Deep Agents)
  knowledge/     ← Knowledge (retrieval, graph queries)
  ui/            ← Interface (Chainlit)
support-data/    ← το πακέτο δεδομένων της εκφώνησης, ΑΚΡΙΒΩΣ όπως παραδόθηκε
scripts/         ← loading/indexing, check_services.py
evals/           ← evaluation, benchmarks, red-team
tests/
db/init/         ← SQL που τρέχει στο πρώτο start της Postgres
docker-compose.yml · Dockerfile · .env.example · README.md · CONTRIBUTING.md
```
Δουλεύουμε κυρίως **μέσα στον φάκελο του ρόλου μας**. Έτσι τα conflicts μένουν λίγα.

---

## 4. Git workflow

### Branches
- **`develop`**: το branch ενοποίησης και **προεπιλεγμένο** στο Codeberg. Όλα τα PR πάνε εδώ.
- **`main`**: μόνο ό,τι σίγουρα δουλεύει. Αλλάζει **μόνο** με PR `develop` → `main` στα ορόσημα
  (τέλος εβδ. 1, πριν το demo), αφού περάσουν τα tests και το `docker compose up`.
- Και τα δύο είναι **προστατευμένα**: κανένα direct push, όλα με pull request και έγκριση.
- Κάθε δουλειά σε δικό της branch: `feature/<όνομα>-<θέμα>`, π.χ. `feature/christina-neo4j-seed`.
- Fixes: `fix/<όνομα>-<θέμα>`.
- Τα branches ζουν **το πολύ 2–3 μέρες**. Μικρά κομμάτια, συχνό merge.
- Νέο branch **πάντα από ενημερωμένο `develop`** (`git checkout develop`, `git pull`).
- Το «Delete branch» στο Codeberg **μόνο μετά από Merge**, ποτέ σε PR που απλώς κλείνει.

### Commits
- Μικρά και περιγραφικά, στα αγγλικά, σε προστακτική: `Add outage lookup tool`.
- Ποτέ secrets ή API keys στο repo. Μόνο στο `.env` (είναι στο `.gitignore`).

### Pull requests
- Κάθε PR χρειάζεται **τουλάχιστον 1 approval**. Το δικό σου PR δεν το εγκρίνεις εσύ.
- Reviewer είναι ο **πιο σχετικός ρόλος**, αυτός που συνδέεται άμεσα με τη δουλειά σου:

  | PR από | Review από | Γιατί |
  |---|---|---|
  | Knowledge (Christina) | Workflow (Georgios) | Ο graph καλεί τα tools της |
  | Workflow (Georgios) | Interface (Maria-Anthi) | Το UI εμφανίζει τα interrupts και κάνει resume τον graph |
  | Interface (Maria-Anthi) | Workflow (Georgios) | Το UI καλεί τον graph με `thread_id` και `Command(resume=...)` |
  | Quality (Thomas) | Knowledge (Christina) | Τα evaluation requests και οι αναμενόμενες ενέργειες βασίζονται στο dataset |
  | Platform (Antonia) | Quality (Thomas) | Ελέγχει ότι όλα σηκώνονται σε καθαρό clone, όπως λέει το Definition of Done |

- Αν το PR αγγίζει και φάκελο άλλου ρόλου, προσθέτεις **και** τον ιδιοκτήτη του.
- Αλλαγή στο `app/contracts.py` → reviewers **όλοι οι ρόλοι που επηρεάζονται**.
- Review μέσα σε **24 ώρες**. Αν αργεί, ping στο Discord.
- Στόχος μεγέθους: **< 300 γραμμές** αλλαγών ανά PR.
- Η περιγραφή του PR λέει: **τι αλλάζει, πώς το δοκίμασα, αν αγγίζει τα συμβόλαια**.
- Το merge το κάνει **ο συγγραφέας** μετά την έγκριση, και διαγράφει το branch.

---

## 5. Συμβόλαια (`app/contracts.py`)

Το `app/contracts.py` ορίζει όσα μοιράζονται οι ρόλοι: υπόθεση (incident case) και facts, State του graph,
υπογραφές tools (MCP, retrieval, graph), approval request/decision δεμένο στο payload, audit event, ονόματα env vars.

- Αλλαγή στο `contracts.py` = **ξεχωριστό PR** με review από όλους τους ρόλους που επηρεάζονται.
- Μέχρι να είναι έτοιμο το πραγματικό κομμάτι, ο καθένας δουλεύει με **mocks** που τηρούν το συμβόλαιο.
- Αν το συμβόλαιο δεν σου αρκεί, το λες στο Discord — δεν το παρακάμπτεις σιωπηλά.

---

## 6. Definition of Done

Μια δουλειά θεωρείται έτοιμη όταν:

- [ ] Τρέχει σε καθαρό clone με `docker compose up` (και ό,τι άλλο λέει το README)
- [ ] Τηρεί το `app/contracts.py`
- [ ] `uv run pytest`, `uv run ruff check .` και `uv run mypy` περνάνε (tests με service: `@pytest.mark.db` / `neo4j` / `chroma`)
- [ ] Τα runs του LLM εμφανίζονται ως traces στο LangSmith
- [ ] Δεν σπάει το σενάριο MC-17 (golden scenario) ούτε τα eval cases (όταν υπάρξουν)
- [ ] Αν χρειάζεται νέα env var, προστέθηκε στο `.env.example`
- [ ] Αν αλλάζει τον τρόπο εκκίνησης, ενημερώθηκε το README
- [ ] Πέρασε review και έγινε merge στο `develop`

---

## 7. Επικοινωνία

| Τι | Πού / πότε |
|---|---|
| Κανάλι ομάδας | Discord — https://discord.gg/Fd8dh4TN6 |
| Daily (10') | Κάθε μέρα **μετά το μάθημα** — τι έκανα, τι κάνω σήμερα, πού κόλλησα |
| Integration ραντεβού | [ημερομηνία εβδ. 1], [ημερομηνία εβδ. 2] |
| Πρόβα demo | [ημερομηνία] — περιλαμβάνει restart ενώ εκκρεμεί έγκριση |

- Αν κολλήσεις για **πάνω από 1 ώρα**, γράψε στο Discord.
- Αποφάσεις που επηρεάζουν όλους γράφονται στο Discord, όχι μόνο προφορικά.

---

## 8. Επίλυση διαφωνιών

1. Ο καθένας εξηγεί τη θέση του σύντομα.
2. Αν το θέμα αφορά έναν ρόλο → αποφασίζει ο ιδιοκτήτης του.
3. Αν αφορά όλους → ψηφοφορία (5 άτομα, άρα δεν υπάρχει ισοψηφία).
4. Οι αποφάσεις γράφονται (Discord ή `DECISIONS.md`), ώστε να εξηγούνται στο demo.

---

## 9. Κανόνες του project (από την εκφώνηση)

- **Κανένα** purchase order ή άλλη ενέργεια χωρίς έγκριση. Η έγκριση **δένεται στο payload**: αν αλλάξει
  προμηθευτής, ποσότητα, τιμή ή συνθήκη → νέος έλεγχος και **νέα** έγκριση.
- Ένα restart **δεν εκτελεί δύο φορές** μια εγκεκριμένη ενέργεια, και η υπόθεση συνεχίζει από εκεί που έμεινε.
- Κάθε αριθμός έχει **πηγή** (source id, version / effective date). Revenue at risk **χωριστά** από το κόστος ανάκαμψης.
- Το περιεχόμενο που ανακτάται **δεν** αποκτά εξουσία πάνω στον agent (prompt injection): αναφέρεται και αγνοείται.
- Ο ρόλος του χρήστη αποφασίζει ποια έγγραφα βλέπει (`support-data/config/users.csv`).
- Οι υπολογισμοί (απόθεμα, κάλυψη, κόστος) γίνονται με **ντετερμινιστικά** tools, όχι από το LLM.
- Το `support-data/` **δεν αλλάζει**: το φορτώνουμε όπως είναι και χειριζόμαστε τα προβλήματά του.
- **Όλοι** κάνουν commits και **όλοι** μπορούν να εξηγήσουν ολόκληρη τη ροή στο demo.

---

## 10. Χρονοδιάγραμμα

| Milestone | Πότε |
|---|---|
| Repo, ρόλοι, συμβόλαια | [ημερομηνία] |
| Όλα τα services και τα δεδομένα φορτωμένα σε κάθε laptop | [ημερομηνία] |
| Σενάριο MC-17 από άκρη σε άκρη, με έγκριση και restart | [ημερομηνία] |
| Evals, benchmark, red-team, πρόβα demo | [ημερομηνία] |
