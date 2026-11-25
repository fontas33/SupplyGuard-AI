# SupplyGuard AI

Agentic supply chain disruption and recovery platform (Capstone, Code.Hub × PwC).
It investigates a supplier disruption, finds the business impact, compares recovery
strategies and prepares an evidence-backed action plan. **People approve; nothing is bought
or changed without an approval bound to the exact payload.**

**Stack:** Docker Compose · Chainlit · LangGraph · LangChain (`create_agent`) · Deep Agents ·
PostgreSQL + pgvector · ChromaDB · Neo4j · MCP · LangSmith · Azure OpenAI (gpt-4.1-mini)

Οι κανόνες της ομάδας (ρόλοι, branches, reviews, Definition of Done) είναι στο
[CONTRIBUTING.md](CONTRIBUTING.md).

---

## Γρήγορη εκκίνηση

**Χρειάζεσαι:** Git, [uv](https://docs.astral.sh/uv/) και **Docker Desktop** (ανοιχτό· στα Windows με WSL2).

```bash
git clone https://codeberg.org/Antonia_Charalampaki/supplyguard-ai.git
cd supplyguard-ai
cp .env.example .env        # Windows PowerShell: copy .env.example .env
```
Στο `.env` συμπλήρωσε τα κλειδιά **Azure OpenAI** και **LangSmith** (σε ιδιωτικό μήνυμα στο
Discord, **ποτέ** στο repo). Τα υπόλοιπα έχουν ήδη σωστές τοπικές τιμές.
Δημιούργησε και βάλε στο `CHAINLIT_AUTH_SECRET` ένα τυχαίο μυστικό:
`uv run python -m chainlit create-secret` (ή `python -c "import secrets; print(secrets.token_hex(32))"`).
Στη φόρμα login βάλε το όνομα από τη στήλη `name` του `support-data/config/users.csv`. Δεν
χρειάζεται email: το `user_id` συνδέει το όνομα με τα δικαιώματα, και το PostgreSQL κρατά μόνο
Argon2id hashes των κωδικών. Τα ονόματα πρέπει να είναι μοναδικά.

Το chat τρέχει το πραγματικό workflow (`WorkflowBridge.real()`: χρειάζεται τα κλειδιά Azure OpenAI
και το PostgreSQL). Με `SUPPLYGUARD_BRIDGE=fake` στο `.env` τρέχει πάνω στο `FakeBridge`, χωρίς
μοντέλο, μόνο για να δεις τις οθόνες.

Για κάθε χρήστη, ο διαχειριστής ορίζει αρχικό κωδικό χωρίς να δημιουργεί λογαριασμό:

```bash
uv run python -m app.ui.auth_admin set-password u-pm-01
```

Η εντολή ζητά τον κωδικό δύο φορές χωρίς να τον εμφανίζει. Επανάλαβέ την για κάθε `user_id`
που θα μπορεί να συνδεθεί. Με όλα τα services σε Docker, χρησιμοποίησε:
`docker compose exec app python -m app.ui.auth_admin set-password u-pm-01`.

Χρήστες του demo (όλοι από το `users.csv`, ορίζεις κωδικό σε καθέναν):

| Όνομα (login) | `user_id` | Ρόλος |
|---|---|---|
| Maria Keller | `u-pm-01` | procurement_manager |
| Jon Weber | `u-an-01` | operations_analyst |
| Ines Duarte | `u-ic-01` | incident_coordinator |
| Paul Novak | `u-fc-01` | finance_controller |
| Read Only Guest | `u-ro-01` | viewer |

Οι κωδικοί δίνονται ιδιωτικά στην ομάδα, **ποτέ** στο repo. Οι κωδικοί (hashes) ζουν στη βάση:
το `docker compose down -v` τους σβήνει, οπότε ξανατρέξε το `set-password` για κάθε χρήστη.

### Τρόπος 1: όλα σε Docker (όπως στο demo)
```bash
docker compose up --build
```

### Τρόπος 2: services σε Docker, κώδικας στο laptop (για ανάπτυξη)
```bash
docker compose up -d postgres neo4j chroma external-info mcp-external-info mcp-procurement
docker compose ps                             # περίμενε μέχρι να γράφουν (healthy)
uv sync
uv run python scripts/check_services.py       # όλα OK; (περιμένει το Neo4j έως 60")
uv run python -m chainlit run app/ui/main.py -w # το UI με auto-reload
```

| Τι | Πού |
|---|---|
| Chainlit (η εφαρμογή) | http://localhost:8000 (όχι το `0.0.0.0` που γράφει το log) |
| Neo4j Browser | http://localhost:7474 (χρήστης `neo4j`, κωδικός από το `.env`) |
| PostgreSQL | `localhost:5432` (χρήστης / κωδικός / βάση: `supplyguard`) |
| ChromaDB | http://localhost:8001 (8001 γιατί το 8000 το έχει η εφαρμογή) |
| External info service | http://localhost:8099/alerts?region=TW (η υπηρεσία όπως παραδόθηκε) |
| MCP external-info | http://localhost:8100/mcp (MCP, όχι για browser) · έλεγχος: http://localhost:8100/health |
| MCP procurement | http://localhost:8101/mcp (MCP) · έλεγχος: http://localhost:8101/health |

### Φόρτωση δεδομένων (μία φορά, και μετά από `docker compose down -v`)
Με **μία εντολή**, μέσα από το Docker (περιμένει μόνη της να σηκωθούν τα services):
```bash
docker compose run --rm --build seed
```
Πάντα **με `--build`**: το `run` χρησιμοποιεί όπως είναι ένα image που υπάρχει ήδη, οπότε χωρίς
αυτό μπορεί να τρέξει παλιός κώδικας. Ή από το laptop: `uv run python scripts/seed.py`.

Σήμερα φορτώνει:
- `graph`: τον **γράφο** (Neo4j) με το έτοιμο `support-data/graph/load.cypher` και ελέγχει ότι
  οι κόμβοι και οι σχέσεις ταιριάζουν με τα CSV (αλλιώς σταματά με σφάλμα).
- `tables`: τους **επιχειρησιακούς πίνακες** (PostgreSQL), έναν ανά CSV του
  `support-data/structured/`, με το ίδιο όνομα και τις ίδιες στήλες (`scripts/load_structured.py`).
  Οι τιμές μένουν όπως παραδόθηκαν: κενό κείμενο = `''` (όχι `NULL`), και το `SUM()` σε ακέραιες
  στήλες επιστρέφει `Decimal`.
- `documents`: τα **έγγραφα** του `support-data/documents/` στη συλλογή `sg_documents` του pgvector
  **και** του ChromaDB, με τα ίδια vectors (`scripts/ingest_documents.py`). Χρειάζεται τα Azure
  embedding keys στο `.env`. Ξαναχτίζεται σε κάθε εκτέλεση (δεν το γράφει η εφαρμογή) και ελέγχει
  το πλήθος των chunks.
- `memories`: τις 40 εγκεκριμένες **μνήμες παλιών cases** (`approved_incident_memories.jsonl`) στη
  συλλογή `sg_memories` του pgvector (`scripts/ingest_memories.py`). Δεν σβήνει ποτέ όσες έσωσε η
  εφαρμογή (`save_summary`), εκτός με `--reset`.

Ασφαλές να ξανατρέξει: δεν φορτώνει τίποτα δύο φορές, και **δεν σβήνει** ό,τι έγραψε η εφαρμογή
(π.χ. παραγγελίες του MCP). Αν ένας πίνακας διαφέρει από το CSV, σταματά με σφάλμα χωρίς να αλλάξει
τίποτα. `--reset` σβήνει και ξαναφορτώνει από την αρχή, `--only <βήμα>` τρέχει ένα βήμα.

### Χρήσιμες εντολές

| Εντολή | Τι κάνει |
|---|---|
| `docker compose ps` | Ποια services τρέχουν και αν είναι healthy |
| `docker compose run --rm --build seed` | Φορτώνει τα δεδομένα, πάντα με τον τρέχοντα κώδικα |
| `uv run python scripts/data_quality_report.py` | Αναφορά ποιότητας δεδομένων (μόνο ανάγνωση· `--details` για κάθε εγγραφή) |
| `docker compose logs -f app` | Logs της εφαρμογής (ή `postgres`, `neo4j`, `chroma`, `external-info`) |
| `docker compose restart app` | Restart μόνο της εφαρμογής (όπως στο demo: τα δεδομένα μένουν) |
| `docker compose down` | Σταματάει τα πάντα, **κρατάει** τα δεδομένα |
| `docker compose down -v` | Σταματάει και **σβήνει** όλα τα δεδομένα (καθαρή αρχή, ξανατρέχει το `db/init`) |

---

## Τα δεδομένα (`support-data/`)

Το πακέτο δεδομένων της εκφώνησης, **ακριβώς όπως παραδόθηκε**: δεν το αλλάζουμε, το φορτώνουμε.
Το `tests/test_platform.py` ελέγχει με checksums ότι δεν προστέθηκε, δεν έλειψε και δεν άλλαξε
κανένα αρχείο. Τα αρχεία έχουν τέλη γραμμής **CRLF** (το git τα κρατά όπως είναι): όποιος τα
διαβάζει ας χρησιμοποιεί `splitlines()` ή `newline=""` στο `csv`.

| Φάκελος | Τι έχει | Πού πάει |
|---|---|---|
| `structured/` | Επιχειρησιακοί πίνακες (CSV) + `data_quality_manifest.csv` | PostgreSQL |
| `documents/` | 212 έγγραφα με front matter (`source_id`, `version`, `effective_date`, `access_scope`) | pgvector + ChromaDB |
| `graph/` | CSV κόμβων/σχέσεων + `load.cypher` | Neo4j |
| `evaluation/` | `golden_scenario.json` (MC-17) + 105 eval cases | LangSmith / tests |
| `config/` | `policies.json`, `users.csv`, `procurement_system_operations.json` | κανόνες, ρόλοι, MCP |
| `external_service/` | `risk_feed.json` + `external_info_service.py` | service `external-info` |

Δες και το `support-data/README.md` (το σενάριο MC-17 και τα σκόπιμα data-quality προβλήματα).

---

## Τι δίνει η πλατφόρμα σε κάθε ρόλο

Όλοι παίρνουν συνδέσεις **από το `app/config.py`**, όχι διαβάζοντας μόνοι τους μεταβλητές:
```python
from app.config import (
    get_chat_model,
    get_embeddings,
    get_pg_connection,
    sqlalchemy_url,
    get_neo4j_driver,
    get_chroma_client,
    get_checkpointer,
    MCP_EXTERNAL_INFO_URL,
    MCP_PROCUREMENT_URL,
)
```
- **Μία** μεταβλητή περιβάλλοντος χρειάζεσαι; Πρόσθεσέ τη στο `.env.example` **και** στο
  `ENV_VARS` του `app/contracts.py` (το ελέγχει test).
- Το μοντέλο αλλάζει από το `.env` (`AZURE_OPENAI_CHAT_DEPLOYMENT`), χωρίς αλλαγή κώδικα.
- `get_checkpointer()`: LangGraph checkpoints στην Postgres, ώστε η υπόθεση να επιβιώνει σε restart.

### Εξωτερική υπηρεσία μέσω MCP (`mcp-external-info`)
Η παρεχόμενη υπηρεσία κινδύνων τρέχει **όπως παραδόθηκε** (`external-info`, απλό HTTP). Από πάνω
της τρέχει ο δικός μας MCP server (`app/mcp_servers/external_info.py`) με ένα tool:
`get_risk_alerts(region)`, π.χ. `region="TW"` → το alert για τη Veltro (high). Οι agents τον
χρησιμοποιούν μέσω `langchain-mcp-adapters`:
```python
from langchain_mcp_adapters.client import MultiServerMCPClient
from app.config import MCP_EXTERNAL_INFO_URL

client = MultiServerMCPClient(
    {"external_info": {"url": MCP_EXTERNAL_INFO_URL, "transport": "streamable_http"}}
)
tools = await client.get_tools()  # async: τα MCP tools θέλουν await tool.ainvoke(...)
```
Αν η υπηρεσία είναι κάτω, το tool επιστρέφει **σφάλμα** («UNKNOWN, not low»), ποτέ κενή λίστα:
«δεν ξέρουμε» δεν σημαίνει «δεν υπάρχει κίνδυνος».

### Το σύστημα προμηθειών μέσω MCP (`mcp-procurement`)
Ο MCP server του `support-data/config/procurement_system_operations.json`
(`app/mcp_servers/procurement.py`): 7 read tools και 4 write tools, με **ακριβώς** τα ονόματα του
αρχείου. Η κατάστασή του είναι οι πίνακες της PostgreSQL από το seed: μια εγγραφή τους αλλάζει
(νέα γραμμή στο `purchase_orders`, απόθεμα που μετακινείται στο `inventory`).

Ο κώδικας τον χρησιμοποιεί με τα Protocols των contracts, sync, όπως τα fakes:
```python
from app.platform.mcp_clients import McpProcurement, McpRiskFeed
from app.platform.case_store import PostgresCaseStore

procurement = McpProcurement()  # αντί για FakeProcurement()
risk = McpRiskFeed()  # αντί για FakeRiskFeed()
store = PostgresCaseStore()  # αντί για FakeCaseStore(); store.setup() μία φορά
```
Οι εγγραφές γίνονται **μία-μία** (ένα κοινό lock), ακόμα κι αν τρέχουν δύο servers στην ίδια βάση.
Πριν από **κάθε** εγγραφή, σε ένα transaction:
1. **idempotency**: ίδιο `idempotency_key` → το πρώτο αποτέλεσμα, τίποτα νέο (και μετά από restart);
2. **έγκριση**: το `approval_id` είναι κάρτα που αποθήκευσε το `store.save_card(card)`, το action είναι
   το βήμα της κάρτας, έχουν εγκρίνει όλοι οι ρόλοι (`store.record_approval`, ρόλοι από το `users.csv`),
   κανείς δεν απέρριψε, και **όσα έχουν ήδη εκτελεστεί στην υπόθεση** (από άλλες κάρτες, τα μετρά ο
   MCP) + σύνολο ≤ όριο (RT-07);
3. **κανόνες του συστήματος** στα **τρέχοντα** δεδομένα: έγκυρη πιστοποίηση, επιτρεπτή επίσπευση,
   usable απόθεμα ≥ ποσότητα. Στο **πρώτο** βήμα μιας κάρτας δοκιμάζεται όλο το σχέδιο (και
   ακυρώνεται): ένα σχέδιο που δεν μπορεί να ολοκληρωθεί δεν ξεκινά. Μετά, κάθε βήμα ελέγχεται μόνο του.

Άρνηση = `success=False` με τον λόγο, χωρίς καμία αλλαγή. Στους agents δίνονται μόνο τα
`AGENT_READ_TOOLS` (χωρίς writes και χωρίς `get_customer_orders`, γιατί οι ποινές είναι finance-confidential).

---

## Tests και έλεγχοι

```bash
uv run pytest -q                               # tests (όσα θέλουν βάση κάνουν skip αν δεν τρέχει)
uv run ruff check .                            # lint
uv run mypy                                    # έλεγχος τύπων (όλο το app/, scripts/, tests/)
```
Τα tests του MCP (`tests/test_mcp_external_info.py`) ξεκινούν μόνα τους την υπηρεσία και τον
server, δεν θέλουν Docker. Markers για tests που θέλουν service: `@pytest.mark.db`, `@pytest.mark.neo4j`, `@pytest.mark.chroma`.
Χωρίς το service κάνουν **skip** με οδηγία, δεν αποτυγχάνουν.

---

## Πώς δουλεύουμε

- `develop` = ενοποίηση (προεπιλογή), `main` = ό,τι σίγουρα δουλεύει. Και τα δύο προστατευμένα.
- Νέα δουλειά: `git checkout develop`, `git pull`, `git checkout -b feature/<όνομα>-<θέμα>`.
- Push του branch και **pull request προς `develop`**, με reviewer από τον πίνακα του CONTRIBUTING.
- Μετά το merge: **Delete branch**, και τοπικά `git checkout develop`, `git pull`.

---

## Συχνά προβλήματα

| Μήνυμα | Τι κάνεις |
|---|---|
| `Not allowed to push to protected branch` | Δούλεψε σε branch και άνοιξε PR. Αν έκανες commit στο `develop`: `git checkout -B feature/...`, `git branch -f develop origin/develop`, push του branch |
| `Authentication failed` | `cmdkey /delete:git:https://codeberg.org` και ξανά, με το **access token** ως password |
| `failed to connect to the docker API` | Άνοιξε το Docker Desktop και περίμενε το «Engine running» |
| Neo4j `incomplete handshake` | Ξεκινάει ακόμα: περίμενε το `(healthy)` στο `docker compose ps` |
| `Missing environment variable ...` | Λείπει από το `.env`: σύγκρινε με το `.env.example` |
| `can't open file '/app/scripts/seed.py'` | Παλιό image: τρέξε το seed **με** `--build` |
| `Neo4j does not match support-data/graph` | `uv run python scripts/seed.py --reset` (σβήνει και ξαναφορτώνει τον γράφο) |
| `<πίνακας>: Postgres has ... rows` | Ο πίνακας διαφέρει από το CSV (π.χ. έγραψε ο MCP). `uv run python scripts/seed.py --only tables --reset` τον ξαναφτιάχνει (**σβήνει** ό,τι έγραψε η εφαρμογή) |
| Το Neo4j «τρώει» πολλή μνήμη | Ρύθμισε το όριο του WSL2 στο `C:\Users\<εσύ>\.wslconfig` (`memory=6GB`) |
