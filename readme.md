# RAG Admission Assistant (Beijing Institute of Technology)

AI assistant for university-admission questions, built as a Retrieval-Augmented Generation (RAG) system with a local LLM. It uses local admission documents, supports evidence-based refusals, and remembers dialogue history per session via Redis. Retrieval and answer checks reduce errors but do not guarantee factual correctness.

## Features

- **RAG pipeline**: chunked documents → ChromaDB vector store → bi-encoder retrieval (`bge-base-en-v1.5`) → cross-encoder reranking (`bge-reranker-v2-m3`).
- **Retrieval modes**: baseline, question rewriting, HyDE, bounded agentic retrieval, and graph retrieval.
- **Answer safeguards**: relevance filtering, a fixed refusal for `GENERAL` requests, and additional evidence checks in agentic mode.
- **Intent classifier**: `LogisticRegression` (scikit-learn) routes queries into `GENERAL` vs admission-related intents.
- **Persistent memory**: per-session dialogue history and long-term facts stored in Redis (`redis-py`, async).
- **Small talk and hand-off**: greetings, "how are you", thanks, "who are you", "can I talk to a person" and similar messages get friendly replies without calling the LLM (`src/smalltalk.py`). Questions the documents can't answer get a polite reply with the official admissions contacts.
- **Six improvements on top of standard RAG** (each can be switched off, see [Improvements](#improvements)): keyword + meaning (hybrid) search, verified answers from the study department that the assistant learns from, clarifying questions instead of guesses, spotting outdated and contradicting documents, a sentence-by-sentence fact check, and instant answers for repeated questions.
- **Readable answers**: the model answers in Markdown (lists, tables, bold dates and fees) and the web client renders it.
- **Web UI + REST API**: FastAPI backend (port 8000) and a LAN web client (port 8080) styled to fit the BIT website, with accounts, guest mode, a document viewer and an admin console.

## Tech stack

- **FastAPI / Uvicorn** — API and web client
- **LangChain** — text splitting and Chroma integration
- **ChromaDB** — vector database
- **transformers + torch + sentence-transformers** — embeddings and reranker
- **llama-cpp-python** — local GGUF LLM inference (CPU)
- **scikit-learn** — intent classifier
- **redis-py** — persistent memory layer
- **python-docx** — document parsing

## Models

| Purpose | Model | Local path |
|---|---|---|
| Embeddings | `BAAI/bge-base-en-v1.5` | `models/bge-base-en-v1.5` |
| Reranker (cross-encoder) | `BAAI/bge-reranker-v2-m3` | `models/bge-reranker-v2-m3` |
| LLM (GGUF, Q4_K_M, ~1.9 GB) | `Qwen/Qwen2.5-3B-Instruct-GGUF` | `models/qwen2.5-3b-instruct-q4_k_m.gguf` |
| Intent classifier | `LogisticRegression` (scikit-learn) | `src/models/intent_classifier.joblib` |


## Prerequisites

- **Python 3.13** (a virtualenv at `.venv` is assumed below)
- **Docker** (for Redis), or a locally installed `redis-server`
- **Windows only:** the local LLM and `torch` ship unsigned native DLLs, so **Smart App Control must be Off** (Windows Security → App & browser control → Smart App Control → Off). Otherwise DLL loading fails with `WinError 4551`.

## Setup

```bash
# 1. Create and activate a virtualenv (optional)
python -m venv .venv
.venv\Scripts\activate          # Windows

# 2. Install dependencies
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Download models (embeddings + reranker + GGUF LLM)
.venv\Scripts\python.exe scripts/download_models.py

# 4. Train the intent classifier (only if src/models/intent_classifier.joblib is missing)
.venv\Scripts\python.exe scripts/train_classifier.py

# 5. Start Redis
docker run -d --name redis-memory -p 6379:6379 redis

# 6. Build the vector index (again after changing documents or INDEX_SUBDIRS,
#    and once after updating to the table-aware version)
.venv\Scripts\python.exe src/build_index.py
```

After pulling changes to `src/training_data/raw/queries.json`, run step 4 again
(delete `src/models/intent_classifier.joblib` first) so the classifier is retrained.

## Configuration

Settings are read from environment variables; most are defined in `src/config.py`, while retrieval modules read `RAG_RETRIEVAL_MODE` and `GRAPH_PATH` directly. A `.env` file at the project root is loaded automatically. Key variables and defaults:

| Variable | Default | Description |
|---|---|---|
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection string |
| `REDIS_SESSION_TTL` | `86400` | Session history TTL, seconds (0 = no expiry) |
| `REDIS_HISTORY_LIMIT` | `20` | Max turns kept per session |
| `REDIS_FACT_TTL` | `0` | Long-term facts TTL, seconds (0 = persistent) |
| `LLM_MODEL_PATH` | `models/qwen2.5-3b-instruct-q4_k_m.gguf` | GGUF model path |
| `LLM_MAX_TOKENS` | `512` | Max generated tokens |
| `EMBEDDING_MODEL_PATH` | `models/bge-base-en-v1.5` | Embedding model path |
| `RERANK_MODEL` | `models/bge-reranker-v2-m3` | Reranker model path |
| `RAG_RETRIEVAL_MODE` | `baseline` | `baseline`, `rewrite`, `hyde`, `agentic`, or `graph` |
| `GRAPH_PATH` | `data/graph/graph.json` | Immutable graph JSON used by graph retrieval |
| `RERANK_ENABLED` | `True` | Enable cross-encoder reranking |
| `RETRIEVE_K` | `20` | Candidate count before reranking |
| `TOP_K` | `3` | Maximum selected passage count |
| `RELEVANCE_THRESHOLD` | `0.08` | Minimum accepted reranker score (0..1) |
| `DATA_DIR` | `data` | Source documents directory |
| `INDEX_SUBDIRS` | `False` | Also index subfolders of `DATA_DIR` (e.g. `data/bit`) |
| `DB_DIR` | `chroma_db` | ChromaDB persistence directory |
| `ADMIN_USERNAME` | `admin` | Admin account of the web client (created at start) |
| `ADMIN_PASSWORD` | `hesloheslo` | **Change this** before showing the site outside the team |
| `APP_DB_PATH` | `local_site/app_data/app.db` | SQLite file with accounts, conversations, question log and escalations |
| `GUEST_CLOSED_MINUTES` | `30` | Delete a guest conversation this long after the page was closed |
| `GUEST_IDLE_HOURS` | `4` | Delete a guest conversation after this long without a question while the page is open |
| `HYBRID_SEARCH` | `True` | Merge BM25 keyword search with the meaning search |
| `STAFF_ANSWERS` | `True` | Search the verified staff answers too |
| `STAFF_ANSWERS_PATH` | `knowledge/staff_answers.json` | Where the staff answers are stored (git-ignored) |
| `CLARIFY` | `True` | Ask back when the answer depends on the applicant; prefer documents for their group |
| `CONFLICT_CHECK` | `True` | Prefer current documents, report contradictions and archived sources |
| `FACT_CHECK` | `True` | Check every statement of the answer against the sources |
| `FACT_SUPPORT_THRESHOLD` | `0.1` | Statements with a lower support score are marked "weak" |
| `FACT_REMOVE_UNSUPPORTED` | `True` | Remove statements whose numbers are in no source (otherwise only mark them) |
| `ANSWER_CACHE` | `True` | Answer repeated questions instantly |
| `SMTP_HOST` / `SMTP_PORT` | empty / `465` | Mail server for password reset emails (465 = SSL, 587 = STARTTLS). Empty: emails are kept in the admin outbox instead |
| `SMTP_USER` / `SMTP_PASSWORD` / `MAIL_FROM` | empty | Mailbox login (an SMTP authorization code / app password) and sender address |
| `PUBLIC_URL` | address used to open the site | Base of the links in emails, e.g. `http://192.168.1.20:8080` |
| `CACHE_SIMILARITY` / `CACHE_TTL_HOURS` / `CACHE_MAX_ENTRIES` | `0.95` / `168` / `300` | Cache matching and size |

## Improvements

Plain RAG (search → rerank → answer) is the textbook design. On top of it the
assistant has six improvements. They work with every retrieval mode, are all
on by default, and can be switched off per request (`features` in `/query`,
the checkboxes in the admin console) or for good in `.env`, so their effect
can be measured.

| Improvement | What it does | Code |
|---|---|---|
| **Hybrid search** | The embedding search finds passages with a similar *meaning* but is weak on exact tokens (fees, years, "IELTS", course codes). BM25 keyword search over the same passages is merged with it by Reciprocal Rank Fusion; the reranker then scores the merged list. | `src/keyword_search.py` |
| **Table RAG** | Every Markdown table is indexed as a whole (with its section heading and the caption line above it, e.g. "Accommodation fee (payable once per semester upon registration):") **and** one passage per row written as a sentence that names each column ("Campus: Liangxiang campus; Room type: 4 people shared room; Price per month: CNY 500"). Rows are short, so search and reranker match them well; a selected row is replaced by its whole table before the model sees it ("small to big"), long tables by their header and the matching rows. Scholarship tables ("University accommodation: Yes") rank lower for questions that are not about scholarships. | `src/tables.py`, `src/database.py` |
| **Topic routing + official tables** | Questions everyone asks (accommodation / dorm prices, fees, insurance, deadlines, academic calendar, transcripts, language scores, documents, English-taught programs, contacts) are recognised by keywords, with common typos fixed first ("accomodation", "dormitary", "tution"). The matching official section is always given to the model, even when the search scores are low, and for prices and dates the original table is shown under the answer ("Official table"), so it appears even if the model words its answer badly. Exchange students get the exchange fact sheet, degree applicants the admission book. Read straight from the Markdown files, so no index rebuild is needed. Switch off with `TOPIC_ROUTING=false`; add topics in `TOPICS`. | `src/topics.py` |
| **Rule quotes, whole documents, named table rows** | 26 topics in all (also courses, Intensive Chinese, visa, passport, deferral, registration, scholarships, forms, results, rankings...). When the answer leaves out the key rule of its topic ("standalone program worth 20 credits", "apply online at apply.isc.bit.edu.cn"), the rule is quoted under it as **From the official document**. A request for a complete form or template is answered with its download link (and the official BIT PDF when a document gives one). A table row named in the question ("Circuits and Analog Electronics", "Fourth Prize") is always given to the model. A leading "not found" in front of a real answer is dropped, and a price question about something the table lacks (Zhuhai for exchange students) still says not found. | `src/topics.py`, `src/doc_links.py` |
| **Learning from the study department** | When the admin answers a question from the "Needs a human" inbox and ticks *Teach the assistant*, the question and answer are saved as a verified staff answer and processed like a document: split into chunks and added to the same vector and keyword index (ids `staff-<id>-<n>`, source "BIT admissions office"). Every retrieval mode therefore finds them; they go through the same reranker and are cited with their date. They are re-added after an index rebuild and replaced when edited or deleted (`knowledge/staff_answers.json` is the source of truth). | `src/staff_answers.py` |
| **Ask instead of guessing** | Rules collect the applicant's situation from the conversation (degree or exchange, semester, under 18, teaching language). If a question depends on a detail that is still unknown ("What documents do I need?"), the assistant asks one short question with clickable options and then answers the original question. Documents for another applicant group rank lower. None of the 100 benchmark questions triggers a clarification (tested). | `src/clarify.py` |
| **Outdated and contradicting documents** | Archived guides rank a little lower and are labelled in the prompt. Amounts of money are extracted from the selected passages; when two documents give non-overlapping amounts for the same fee, group and period, the newest document wins, the model is told so, and the user sees a notice. Answers that use an archived guide carry a warning. The real documents contain no contradictions (tested). | `src/conflicts.py`, `src/doc_meta.py` |
| **Fact check** | The answer is split into sentences, list items and table rows. Every number in a statement must appear in a source (or in the question); statements with an invented number are removed. The reranker also scores each statement against the passage it cites; low scores are marked "weak". The user sees "4 of 4 statements found in the sources" and can expand the list. If nothing reliable is left, the assistant refuses. | `src/fact_check.py` |
| **Instant answers** | A successful answer is kept in memory. The same question (any order, case or punctuation) or a very similar one with the same key details (numbers, semester, group, campus, negations) is answered instantly. Emptied when the index or the staff answers change. | `src/answer_cache.py` |

## Retrieval modes

The default is `baseline`. Set `RAG_RETRIEVAL_MODE` before starting the application,
or override it for a Python call with
`processor.process(question, history=history, retrieval_mode="graph")`.
The HTTP query body does not expose a per-request mode selector. All modes use
the same local answer model; they are retrieval strategies, not five different LLMs.

| Mode | How it works | Main limitations |
|---|---|---|
| `baseline` | Embeds the question, retrieves similar ChromaDB chunks, reranks them, and generates an answer from the selected passages. | Similarity can confuse related forms, applicant categories, and table rows. Top-k selection and the relevance threshold can discard necessary evidence. |
| `rewrite` | Generates a short English search query, then retrieves original passages with that query. Reranking and answering use the restored user question. | Adds a generation call and can lose constraints or change intent. It showed no accuracy gain over baseline on the fixed development corpus. |
| `hyde` | Generates a hypothetical admissions passage, embeds it, and retrieves original passages by that vector. The hypothetical passage is not supplied as evidence for the final answer. | Adds generation work and can shift retrieval toward an incorrect interpretation. Instructions against invented dates or amounts are not a correctness guarantee. It showed no gain on the fixed development corpus. |
| `agentic` | Starts with baseline retrieval, proposes an answer from focused paragraphs or table rows with headers, and audits replacements. After an unresolved refusal, it can make at most one additional targeted keyword search. | This is a bounded refinement workflow. The same LLM proposes and audits answers, so correlated mistakes remain possible. Numerical, unit, row, and qualifier checks are partial safeguards, and extra calls add time and tokens. |
| `graph` | Links question terms and aliases to graph entities, traverses up to two hops, and selects indexed source passages using node and edge provenance. Original passages are reranked before graph facts accompany them for answering. | Coverage depends on the supplied graph, lexical entity matching, provenance, and the current index. There is no automatic dense-search fallback. Relevant facts or exceptions may be omitted, and the LLM can still misread a correct table. |

### Shared history and refusal behavior

When history is provided, all five modes first restore missing question context.
The original request is retained and a short context is appended for intent
classification, retrieval, reranking, and answering. Restoration reads at most
12 recent messages and 6000 history characters. Invalid, empty, or `None`-like
context falls back to the original question. Without history, this stage makes
no model call. It does not fetch Redis itself; the caller supplies the history.

The semester is then fixed by rules, not by the model: the semester named in the
current request wins; a follow-up without a semester keeps the one the user
named last; any other semester the model copied from the history is removed.
"Winter" and "autumn" semester are mapped to BIT's fall semester and "summer
semester" to the spring semester, and the answer says which BIT semester it
means. The earlier conversation is not pasted into the answer prompt any more:
earlier answers (for example fall dates) made the model repeat them after the
user switched to spring. The restored question carries the context instead.
`tests/test_semester_followups.py` covers spring → winter → spring switches,
including a model that wrongly copies the old semester.

Requests classified as `GENERAL` receive a fixed scope refusal without retrieval
or answer generation. A request with history can still require the preceding
restoration call. This policy depends on intent classification: it does not
guarantee that every off-topic request is classified correctly.

All modes use the shared reranker and relevance threshold when reranking is
enabled. A high threshold can cause false refusals; a low threshold can admit
unrelated evidence. Scores are relevance signals, not probabilities that the
final answer is correct. Correct retrieval also does not guarantee that the
answer model follows the relevant exception or table row.

### Graph data and provenance

The supplied `data/graph/graph.json` contains 329 nodes and 537 edges and is stored
unchanged. It is manually curated reference data, not automatically regenerated
from the documents. Neo4j is not required: the graph is loaded into memory.
Source filenames in the graph must match the indexed passage metadata; graph
mode still requires the document index. Keep the graph and index consistent when
source documents change, and restart the application after replacing a graph
file because graph instances are cached.

The shared reranker scores original source text without graph supplements.
For answer generation, up to four facts with a combined 600-character budget
are added when their section overlaps the passage heading or an entity name
matches the passage. These heuristics can include unrelated facts or omit
important conditions. Facts retain their supplied values and provenance and
are marked as additions rather than quotations from the passage.

Missing graph relations do not establish negative answers. Original passages
provide conditions omitted by the graph and resolve conflicts. Shared nodes,
coarse section labels, and positive-only coverage relations require particular
care when comparing degree and exchange requirements or scholarship benefits.

### Benchmarks

| File | Questions | What it tests |
|---|---|---|
| `admissions_benchmark_v1.json` (frozen) | 50 | single questions, 10 off-topic |
| `conversational_admissions_v1.json` (frozen) | 50 | follow-ups with conversation history |
| `naive_questions_v1.json` | 32 | relevant questions asked naively ("Can I pay in bitcoin?", "Is 200 words enough?") |
| `messy_questions_v1.json` | 30 | typos, fragments, missing context ("deadline??", "dorm price liangxiang 4 ppl exchange"); asking back is correct for some |
| `mixed_accuracy_v1.json` | 100 | one complete overview: 15 off-topic, 30 well asked, 20 naive, 20 conversation, 15 messy |

The newer files are written by `python scripts/make_benchmarks.py`, which checks every evidence quote against the documents. Each case has an `expected_behaviour` (answer, refuse, decline, clarify or a combination) and `key_facts` (acceptable spellings of each fact the answer must contain). `src/grading.py` grades an answer as **correct** when the behaviour is right and every key fact is present; frozen cases take their key facts from the numbers in their expected answer. The admin console and `scripts/evaluate_benchmark.py` use the same grader.

## Evaluation scope and known failures

`data/questions/admissions_benchmark_v1.json` is the fixed general comparison
corpus: 38 standalone in-scope questions, two history follow-ups, and ten
off-topic requests. `conversational_admissions_v1.json` is the separate dialogue
regression corpus. These files are evaluation inputs, not admission sources.
Expected answers must never be added to the retrieval index.

Development comparisons used only the six documents directly in `data`, not
`data/bit` or other subdirectories. Retrieval coverage and answer correctness
were assessed separately. The manually curated graph adds human annotation,
so its comparison with dense retrieval measures representation differences as
well as the retrieval algorithm. The corpora have been used during development
and are not held-out tests.

Development runs used 20 candidates, top-3 selection, a single sigmoid, and a
relevance threshold of 0.08. The application now uses the same settings: the
reranker no longer applies a second sigmoid on top of the one
sentence-transformers already applies, and the default threshold is 0.08. This
is equivalent to the earlier default of 0.52 on double-sigmoid scores
(sigmoid(0.08) = 0.52), so refusals behave the same, but logged scores now use
the real 0..1 range. If your `.env` sets `RELEVANCE_THRESHOLD=0.52`, change it to
`0.08`. Reproducing scores still requires matching the model, threshold, index
and inference runtime.

By default only the files directly in `data` are indexed, which matches the
benchmark scope and the graph. `data/bit` holds 13 more documents (graduate,
Chinese language, pre-university programs and two legacy application guides).
Setting `INDEX_SUBDIRS=true` adds them; the legacy guides can contradict the
2026 rules, so check answers drawn from them.

Known failures include unnecessary refusals despite sufficient evidence,
mixing scholarship and exchange statement requirements, dropping language-test
exceptions, and choosing another course row or semester. In a history follow-up
changing fall exchange to spring, graph mode restored the question and retrieved
the correct spring dates but answered with the fall dates; the semester rules
and the removal of raw history from the answer prompt above target this
failure, but they have not yet been re-run on the benchmark. History restoration
and the presence of correct evidence therefore require separate checks from
final answer accuracy. Full citation precision has not been comprehensively
re-evaluated; returning a source link alone does not validate an answer.

## Running

```bash
# 1. Redis
docker run -d --name redis-memory -p 6379:6379 redis

# 2. RAG API (http://0.0.0.0:8000)
.venv\Scripts\python.exe run_api.py

# 3. LAN web client (http://0.0.0.0:8080)
.venv\Scripts\python.exe local_site\web_app.py
```

## API endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Service info |
| `GET` | `/health` | Health check (DB and LLM load status) |
| `POST` | `/query` | Main RAG query `{query, k?, session_id?, retrieval_mode?, include_trace?}`; returns the answer, sources, `mode`, `timings` (ms per step) and, with `include_trace`, the retrieved and reranked passages |
| `GET` | `/documents` | Indexed documents with passage and table counts |
| `GET` | `/download/{filename}` | Download a source document |
| `POST` | `/upload` | Upload a `.docx`, `.md`, `.txt` or `.pdf` document |
| `POST` | `/rebuild` | Rebuild the vector index from `data/` (subfolders only with `INDEX_SUBDIRS=true`) |

Additional RAG API endpoints: `POST /debug/retrieve` (`{query, retrieval_mode}` → passages with reranker scores, no answer) and `/query` also accepts `history` (a list of `{role, content}`, used instead of Redis) and `retrieval_mode: "llm_only"` (the LLM without documents, the comparison point for research question 1). `/query` returns `refused` (not in the documents) and `handoff` (the user asked for a person). The API answers one question at a time; others wait in a queue (`busy`/`waiting` in `/health`).

### Web client (port 8080)

All pages are plain HTML/CSS/JS in `local_site/static/` with no CDN, web fonts or libraries, so the site also works on a campus network without internet. Accounts, conversations and logs are kept in SQLite (`local_site/app_db.py`, standard library only).

| Page | What it does |
|---|---|
| `/` | Chat. Answers as formatted lists and tables, sources with **Open** (viewer in a new tab) and **Download**, 👍/👎 with a comment, "Ask a person", optional "How was this answered?" view, five answer methods plus LLM only |
| `/login` | Sign in / create account. The admin signs in here too and is sent to `/admin` |
| `/view?doc=…&section=…` | Document viewer with contents, opened at the section the answer cited |
| `/admin` | Admin console (admin account only) |

**Accounts.** Applicants sign in with their **email**; the name shown in the page can be changed. The account menu (top right) opens *My account* (`/account`: change name, email and password, sign out other devices, delete the account), the admin console for the admin, and *Sign out*. *Forgot your password?* on the sign-in page emails a one-time link that is valid for 30 minutes (at most 3 per hour and account). Without an SMTP server the email is not sent but kept in *System → Email*, and the admin can create a reset link for any applicant under *Users*. To send real emails, put a mailbox in `.env` (Gmail is blocked in mainland China; a QQ or 163 mailbox works there, with its SMTP authorization code as the password):

```
SMTP_HOST=smtp.qq.com
SMTP_PORT=465
SMTP_USER=your.project@qq.com
SMTP_PASSWORD=your-smtp-authorization-code
MAIL_FROM=your.project@qq.com
```

**Guests.** Before the first question a guest is told that the conversation is not kept and can sign in instead. A guest conversation is deleted `GUEST_CLOSED_MINUTES` after the page was closed (the page sends a heartbeat every minute) or after `GUEST_IDLE_HOURS` without a question while it is open. Signing in moves the guest conversation into the account. Passwords are stored as salted PBKDF2 hashes.

**Needs a human.** Every answer the documents couldn't support, every request for a person and every 👎 creates an item in the admin inbox. The admin can set a status, keep an internal note and reply; the reply appears in the applicant's conversation (always for accounts, for guests while the conversation still exists).

**Admin console sections**

- *Overview*: questions, share not found in the documents, open items, median and 90th-percentile answer time, feedback, users, questions per day, per-method table, most cited documents.
- *Needs a human*: the inbox described above, with *Teach the assistant* to save a reply as a verified staff answer.
- *Staff answers*: add, edit, switch off and delete verified answers; shows how often each one was used.
- *Question log*: every question with outcome, method, best score, time and rating; filters, full-text search, CSV export, and a detail view with the answer, sources, time per step and reranker scores.
- *Compare methods* (also a server-side test, kept in the history): one question through all methods (including LLM only) with answers, sources, scores, fact check and time side by side, what each method does, the improvements to use, and optionally "Baseline without any improvement" as a reference.
- *Retrieval inspector*: the passages a question finds, whether by meaning, keywords or both, their reranker scores against the threshold and any score adjustment (archived, other applicant group), without generating an answer (seconds instead of a minute).
- *Accuracy tests*: choose benchmarks, question groups, methods and improvements (optionally every method again without improvements); the page estimates the time. The test runs **on the server** (`local_site/jobs.py`): it continues when the page or browser is closed, *Stop* finishes the current question and stops, *Terminate* stops at once, *Resume* continues with the missing questions, and tests that were running continue after a restart of the web client. The result is an accuracy report per method and question group (right behaviour, key facts in the answer, evidence reached the model, statements found in sources, time), the hardest questions and every answer, with CSV, a standalone HTML report to send to others, and Print / PDF.
- *Test history*: every accuracy test, comparison and inspector run, with status, progress and results.
- *Evaluation results*: the newest run of `scripts/evaluate_benchmark.py`.
- *Documents*: view, download, upload and rebuild the index. *Users*: names and emails, password reset links, delete accounts. *System*: component status, settings, database size, and a warning while the default admin password is in use.

Admin tests are logged separately (`channel = admin`) so they don't distort the applicant statistics.

RAG API endpoints added for the improvements: `GET/POST /knowledge/staff`, `PUT/DELETE /knowledge/staff/{id}` (verified staff answers), `GET/DELETE /cache` (answer cache). `/query` also returns `profile`, `clarify`, `answered_question`, `fact_check`, `conflicts`, `outdated`, `cached` and `staff_answer`.

Web client API (all JSON): `/api/me`, `/api/auth/{register,login,logout}`, `/api/conversations[/{id}]`, `/api/heartbeat`, `/api/ask` (`{question, retrieval_mode, conversation_id?}`), `/api/feedback`, `/api/handoff`, `/api/doc/{file}`, `/api/download/{file}?inline=1`, `/api/documents`, `/api/health`, and under `/api/admin/`: `overview`, `escalations`, `queries`, `export.csv`, `conversations/{id}`, `users`, `ask`, `retrieve`, `benchmarks`, `upload`, `rebuild`, `system`.

## Redis memory

- **Session history** — LIST `session:{session_id}:history`, each element is JSON `{"role", "content", "ts"}`. `save_turn` appends + trims to `REDIS_HISTORY_LIMIT` + refreshes TTL; `get_history` returns the last `limit` turns oldest→newest.
- **Long-term facts** — SET `user:{user_id}:facts` (`save_fact` / `recall_facts`).

The memory module is `src/memory.py` (async, `redis.asyncio`). Redis is optional at runtime: if it is down, the API keeps working without memory.

## Logging

The query pipeline writes plain single-line records to `logs/rag_pipeline.log`
(rotated at 10 MB, 5 files kept):

```text
2026-11-12 17:05:18.123 INFO    [session=ui-check-2 req=6f2b1c9a] request start query="How much is the application fee?" k=3 history=2
2026-11-12 17:05:18.160 INFO    [session=ui-check-2 req=6f2b1c9a] intent ADMISSION intent_ms=35.0
2026-11-12 17:05:19.640 INFO    [session=ui-check-2 req=6f2b1c9a] retrieval model=bge-base-en-v1.5 candidates=20 retrieve_ms=1475.0
2026-11-12 17:05:19.641 INFO    [session=ui-check-2 req=6f2b1c9a] retrieved chunk rank=1 source=01_Undergraduate_Admission_Book_2026.md heading="Section: Duration and Fees" type=text dist=0.696 text="Section: Duration and Fees - Duration: 4 years - Application fee: CNY 600 ..."
2026-11-12 17:06:07.900 INFO    [session=ui-check-2 req=6f2b1c9a] rerank model=bge-reranker-v2-m3 kept=2 best=0.606 threshold=0.080 abstained=no rerank_ms=48200.0
2026-11-12 17:06:07.901 INFO    [session=ui-check-2 req=6f2b1c9a] reranked chunk rank=1 source=01_Undergraduate_Admission_Book_2026.md heading="Section: Duration and Fees" score=0.606 passed=yes text="Section: Duration and Fees - ..."
2026-11-12 17:06:07.905 INFO    [session=ui-check-2 req=6f2b1c9a] prompt chars=2938
2026-11-12 17:06:07.906 INFO    [session=ui-check-2 req=6f2b1c9a] prompt body text="You are an expert on university admissions ... Answer:"
2026-11-12 17:06:12.330 INFO    [session=ui-check-2 req=6f2b1c9a] answer chars=33 generate_ms=4400.0
2026-11-12 17:06:12.331 INFO    [session=ui-check-2 req=6f2b1c9a] answer body text="The application fee is CNY 500 [2], [3]."
2026-11-12 17:06:12.340 INFO    [session=ui-check-2 req=6f2b1c9a] sources count=2 files="01_Undergraduate_Admission_Book_2026.md:0.606, 11_Exchange_Fact_Sheet.md:0.580"
2026-11-12 17:06:12.350 INFO    [session=ui-check-2 req=6f2b1c9a] response sent total_ms=54230.4
```

`req=` is a short id tying together the lines of one request, `session=` is the
dialogue session (the same id Redis memory uses). Every pipeline stage gets one
line, plus `memory read/write`, `service start/stop` and `error` lines (the
latter keep the traceback below the message).

The payload is written by default: `retrieved chunk` (with the Chroma distance),
`reranked chunk` (with the cross-encoder probability and the threshold verdict),
`prompt body` and `answer body`. Text is collapsed to one line and cut at 2000
characters (chunks), 8000 (prompt), 4000 (answer). Set `RAG_LOG_PAYLOAD=0` for
one summary line per stage only.

| Variable | Default | Meaning |
|---|---|---|
| `RAG_LOG_PATH` | `logs/rag_pipeline.log` | log file path |
| `RAG_LOG_LEVEL` | `INFO` | log level |
| `RAG_LOG_PAYLOAD` | `1` | `0` disables chunk texts, prompt and answer |
| `RAG_LOG_MAX_BYTES` | `10485760` | rotation threshold |
| `RAG_LOG_BACKUPS` | `5` | rotated files kept |

## Evaluation

`scripts/evaluate_benchmark.py` runs a question benchmark through the system
and saves the results. Build the index first (Setup, step 6).

```bash
# all modes on the general benchmark (takes a long time on CPU)
.venv\Scripts\python.exe scripts/evaluate_benchmark.py

# quick check: two modes, first five questions
.venv\Scripts\python.exe scripts/evaluate_benchmark.py --modes baseline graph --limit 5

# dialogue benchmark
.venv\Scripts\python.exe scripts/evaluate_benchmark.py --benchmark data/questions/conversational_admissions_v1.json

# what the improvements change: every mode with and without them
.venv\Scripts\python.exe scripts/evaluate_benchmark.py --modes baseline --ablation

# switch single improvements off (default off: answer_cache clarify)
.venv\Scripts\python.exe scripts/evaluate_benchmark.py --modes baseline --off answer_cache clarify fact_check
```

The summary also reports the share of answer statements the fact check found in
the sources and how many statements it removed.

Modes are `llm_only` (the language model without any documents, the comparison
for research question 1), `baseline`, `rewrite`, `hyde`, `agentic` and `graph`.
Every case starts with only its own fixed history; gold answers and evidence are
never given to the model.

Measured automatically, per mode:

- whether every gold evidence quote is in the retrieved passages, and in the
  passages given to the model after reranking and the threshold;
- MRR of the evidence before and after reranking;
- answered rate for answerable questions, refusal rate for unanswerable ones,
  decline rate for off-topic requests;
- response time.

Answer correctness is graded by hand. The run writes `manual_review.csv`; two
people fill `reviewer_a` and `reviewer_b` on their own with 1 (correct and
complete), 0.5 (partly correct) or 0 (wrong, including a forbidden claim or a
wrong refusal). Then:

```bash
.venv\Scripts\python.exe scripts/summarize_reviews.py results/<run>/manual_review.csv
```

prints each reviewer's score, their mean, how often they agree and Cohen's
kappa per mode. Results are written to `results/<benchmark>_<timestamp>/`
(`results.jsonl`, `summary.csv`, `summary.md`, `manual_review.csv`). The script
warns when the index contains files outside the benchmark scope.

Evidence matching is a normalized substring check, so a quote split across two
chunks counts as not found. A few intent-classifier training examples are
close to benchmark questions (for example the application fee), which can make
off-topic detection look better than on new questions.

`scripts/evaulate.py` is a separate quick check of the embedding model: it
uses the beginning of random chunks as queries and checks that the same chunk
comes back (self-retrieval). It does not use real questions.

## Testing

```bash
.venv\Scripts\python.exe -m pytest tests -q
```
