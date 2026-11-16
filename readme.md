# RAG Admission Assistant (Beijing Institute of Technology)

AI assistant for university-admission questions, built as a Retrieval-Augmented Generation (RAG) system with a local LLM. It uses local admission documents, supports evidence-based refusals, and remembers dialogue history per session via Redis. Retrieval and answer checks reduce errors but do not guarantee factual correctness.

## Features

- **RAG pipeline**: chunked documents → ChromaDB vector store → bi-encoder retrieval (`bge-base-en-v1.5`) → cross-encoder reranking (`bge-reranker-v2-m3`).
- **Retrieval modes**: baseline, question rewriting, HyDE, bounded agentic retrieval, and graph retrieval.
- **Answer safeguards**: relevance filtering, a fixed refusal for `GENERAL` requests, and additional evidence checks in agentic mode.
- **Intent classifier**: `LogisticRegression` (scikit-learn) routes queries into `GENERAL` vs admission-related intents.
- **Persistent memory**: per-session dialogue history and long-term facts stored in Redis (`redis-py`, async).
- **Web UI + REST API**: FastAPI backend (port 8000) and a LAN chat client (port 8080).

## Tech stack

- **FastAPI / Uvicorn** — API and web client
- **LangChain** — text splitting and Chroma integration
- **ChromaDB** — vector database
- **transformers + torch + sentence-transformers** — embeddings and reranker
- **llama-cpp-python** — local GGUF LLM inference (CPU)
- **scikit-learn** — intent classifier
- **redis-py** — persistent memory layer
- **python-docx** — document parsing
- **pdfplumber** — PDF text and table extraction before in-memory parsing

## Models

| Purpose | Model | Local path |
|---|---|---|
| Embeddings | `BAAI/bge-base-en-v1.5` | `models/bge-base-en-v1.5` |
| Reranker (cross-encoder) | `BAAI/bge-reranker-v2-m3` | `models/bge-reranker-v2-m3` |
| LLM (GGUF, Q4_K_M, ~2.5 GB) | `unsloth/Qwen3-4B-Instruct-2507-GGUF` | `models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf` |
| Intent classifier | `LogisticRegression` (scikit-learn) | `src/models/intent_classifier.joblib` |

The default generator is Qwen3-4B-Instruct-2507, using the
[Unsloth Q4_K_M quantization](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/blob/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf).
`scripts/download_models.py --model llm` downloads this exact filename into
`models/`. Model weights remain outside Git. An explicit `LLM_MODEL_PATH`
environment variable or `.env` setting overrides the default.

## Original document ingestion

The parser accepts PDF, DOCX, legacy DOC, Markdown and UTF-8 text. Source metadata
and whole-file download links retain the original filename. PDF conversion uses
the shared converter in memory; generated Markdown need not be saved in `data`.
The application requirements include `requirements-pdf.txt` for PDF extraction.

Legacy DOC requires an installed LibreOffice (`soffice` on PATH or an executable
configured with `LIBREOFFICE_PATH`), or Microsoft Word and Windows PowerShell on
Windows. It is converted in a temporary directory and parsed as DOCX; the original
DOC is opened read-only and remains the download asset. The Word backend disables
macros and closes its document/application after conversion. Conversion has a
120-second timeout. Missing converters or failed conversions raise an explicit
error; this is not a pure-Python legacy DOC reader. The Word backend was exercised
in the previous Windows environment. Check converter availability on a new machine
before rebuilding a legacy DOC source; LibreOffice requires its own installation.

Horizontally merged Word cells emit their content once while retaining grid
positions. PDF heading detection avoids promoting sentence endings and tight
line continuations to headings. Short text blocks are retained, and neighboring
short sections sharing heading terms can stay together within the chunk budget.
Automatic small-chunk merging stays within source-file boundaries. These rules
preserve conditions but do not guarantee correct reading order or table layout.

Borderless multi-column layouts remain a known failure case. In the undergraduate
admission book, accommodation prices can become plain text with interleaved campus
columns, separated from the preceding `Accommodation` label. Such chunks can be
missed even though the values remain in the index. Inspect the original layout
before relying on campus/room assignments. Bilingual PDFs are not automatically
restricted to their English text; non-English headings can also enter retrieval.

To index only documents directly in `data`, excluding all subdirectories:

```python
from src.build_index import build_vector_store
from src.config import DATA_DIR

build_vector_store(DATA_DIR, recursive=False)
```

The existing builder default remains recursive. Its per-file parse errors are
logged; verify that all intended documents were indexed before using the result.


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
```

## Configuration

Settings are read from environment variables; most are defined in `src/config.py`, while retrieval modules read `RAG_RETRIEVAL_MODE` and `GRAPH_PATH` directly. A `.env` file at the project root is loaded automatically. Key variables and defaults:

| Variable | Default | Description |
|---|---|---|
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection string |
| `REDIS_SESSION_TTL` | `86400` | Session history TTL, seconds (0 = no expiry) |
| `REDIS_HISTORY_LIMIT` | `20` | Max turns kept per session |
| `REDIS_FACT_TTL` | `0` | Long-term facts TTL, seconds (0 = persistent) |
| `LLM_MODEL_PATH` | `models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf` | GGUF model path |
| `LLM_MAX_TOKENS` | `512` | Max generated tokens |
| `EMBEDDING_MODEL_PATH` | `models/bge-base-en-v1.5` | Embedding model path |
| `RERANK_MODEL` | `models/bge-reranker-v2-m3` | Reranker model path |
| `RAG_RETRIEVAL_MODE` | `baseline` | `baseline`, `rewrite`, `hyde`, `agentic`, or `graph` |
| `RAG_QUERY_PROMPT_PROFILE` | `auto` | Service prompts: infer `qwen3` or `phi4mini` from the GGUF filename; `legacy` for other models. Explicit overrides are supported. |
| `RAG_EVIDENCE_POLICY` | `source-aware` | Selected evidence policy and answer prompt for Qwen3-4B-Instruct-2507; `legacy` restores the previous pipeline |
| `RAG_EVIDENCE_THRESHOLD` | `0.04` | Single-sigmoid BGE gate for `source-aware`; independent of the legacy relevance threshold |
| `RAG_CONTEXT_SELECTION` | `augment` | Preserve the first `TOP_K` relevant reranked passages and optionally add evidence; `reranked` disables form-content/heading supplementation |
| `RAG_ANSWER_INTEGRITY` | `structured` | Source-aware post-generation grounding for complete name lists and price/payment periods; `off` retains the draft |
| `GRAPH_PATH` | `data/graph/graph.json` | Source-backed graph JSON loaded for graph retrieval |
| `RERANK_ENABLED` | `True` | Enable cross-encoder reranking |
| `RETRIEVE_K` | `20` | Candidate count before reranking |
| `TOP_K` | `3` | Primary passage count; source-aware augmentation can add up to another `TOP_K` passages |
| `RELEVANCE_THRESHOLD` | `0.52` | Legacy-only reranker gate; the default source-aware policy uses `RAG_EVIDENCE_THRESHOLD` |
| `DATA_DIR` | `data` | Source documents directory |
| `DB_DIR` | `chroma_db` | ChromaDB persistence directory |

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

### Structured list and payment answers

For the source-aware policy, `src/answer_integrity.py` checks the generated draft
before it is returned. It applies the same mechanism to all retrieval modes;
it contains no known program names, expected course counts, fees, or benchmark
question identifiers. Set `RAG_ANSWER_INTEGRITY=off` before startup to disable it.

The checker recognizes short source name inventories and row-oriented tables.
At least two distinct source labels must already occur in the draft, and exactly
one inventory must match. One optional model call distinguishes an unqualified
complete name list from a definition, filtered subset or request for additional
attributes. Python then copies every entry; the LLM does not generate the names.
Ambiguous inventories, zero/one matched entry and failed intent checks retain
the draft. Explicit predicates, numeric constraints and requested non-name table
properties also retain the draft, even if the intent classifier over-approves. This conservative rule avoids replacing an answer with a different
list merely because its topic or specialization name is similar.

Table fragments from the exact same indexed source, heading and header can be
combined, with duplicate rows removed. The English source name/title column is
selected. Supporting original chunks are added to returned references. This is
structural section expansion after retrieval, not better initial search recall.

For payment-timing questions, the charge label must match the question and a
source row or paragraph must contain both a price period and an explicit
payment-timing statement. These are rendered in separate fields directly from
the source, without an extra generation call. Periods appearing only in the
payment clause are excluded from the price basis; different rows are not
combined. Ambiguous charges and amount-only/compound amount requests retain
the ordinary answer.

The intent check adds work and tokens; full lists can produce longer responses.
Field/value forms, long instructions and unsupported structures retain the
draft. The checker cannot repair missing retrieval, a completely wrong initial
list, applicant-category confusion, PDF layout damage, arbitrary prose lists,
or unrelated numerical mistakes. Its intent classifier can still err. Graph
assertions are not treated as original list entries or payment quotes.

### Shared history and refusal behavior

Rewriting and HyDE service prompts live in `src/query_prompts.py`. The `qwen3`
profile uses selected BIT-specific prompts that preserve applicant scope and
use placeholders for unknown HyDE values. The `phi4mini` profile retains the
legacy templates: tested replacements did not improve its accuracy. Set
`RAG_QUERY_PROMPT_PROFILE=legacy` to use the original templates for either model,
or explicitly select `qwen3` or `phi4mini`. This selects retrieval instructions;
it does not change the answer model or its answer prompt. Automatic selection
uses the model filename, so renamed files may need an explicit profile.

The agent recognizes complete missing-information responses such as "Not
stated" and longer document-based refusals before attempting its existing
bounded recovery. Partial factual answers are kept separate from full refusals.
Recognition is conservative and heuristic; it does not verify answer truth or
guarantee recovery for every refusal wording.

### Default source-aware evidence policy

Ordinary startup uses Qwen3-4B-Instruct-2507, baseline retrieval, and the selected
`source-aware` policy shared by all five modes. No environment override is needed
to activate its answer prompt, evidence selection, or single-sigmoid gate.
Set `RAG_EVIDENCE_POLICY=legacy` to restore the previous prompt and score/gate
behavior. The Python constructor also accepts an explicit `evidence_policy`.
The source-aware answer profile has only been evaluated with Qwen3; when using
Phi-4-mini or another model profile, explicitly select `legacy`. Existing
environment settings or `.env` entries take precedence over these defaults.

The policy uses the previously selected concise Qwen3 answer prompt. Context
selection is non-destructive: the first `TOP_K` distinct reranked passages that
pass the relevance gate are retained in rank order. A degree/exchange filename
filter or a heading match cannot remove them. With `RAG_CONTEXT_SELECTION=augment`,
form-content and heading heuristics may add at most another `TOP_K` distinct
passages after this primary set. Scored additions must pass the same gate; a
heading match cannot bypass it. Small uniquely named forms (up to 6500 indexed
characters) can supply supplementary content within that passage limit.

Set `RAG_CONTEXT_SELECTION=reranked` to keep only the relevant reranked prefix,
without form-content expansion, filename scope filtering, or heading heuristics.
Verified whole-file form links remain available in either setting. With no
reranker scores, candidate order is retained. Restart the application after
changing this setting.

Additional context can still distract the answer model, mix applicant categories,
or confuse a monthly rate with the payment schedule. Preserving evidence is not
a guarantee of a complete or correct answer. The policy does not repair chunk
provenance or perform an independent semantic audit.

Link-only requests for a uniquely matched form return its existing whole-file
download path without query transformation or answer generation. The file must
exist directly under `DATA_DIR`; missing files, ambiguous matches and compound
requests fall back to the normal answer path. This is deterministic asset lookup,
not improved LLM generation. The source catalog is cached and refreshed after
index rebuild/reload.

Rewriting and HyDE retain both the original and transformed retrieval results,
deduplicated before reranking. Each search retrieves up to `RETRIEVE_K` passages,
so the combined pool can reach twice that size. This increases reranking work.
The policy requests full candidate rankings and explicitly applies one sigmoid;
its default gate is `RAG_EVIDENCE_THRESHOLD=0.04`. These settings must not be
interpreted on the legacy score scale.
Heading-based additions use that same gate. Explicitly matched form content is
an asset-scoped expansion rather than a scored heading exception.

Agent refinement uses the same selected answer prompt and rejects a single-source
replacement that drops supported original terms exclusive to another selected
source. This is a conservative completeness safeguard, not a semantic proof:
it can reject a useful shorter answer and cannot catch every incorrect qualifier.
When there is exactly one returned passage, short numeric citations are formatted
as `[1]`; bracketed years and long identifiers are preserved. Ambiguous numeric
references with several passages are not automatically assigned to a source.
Formatting does not establish whether a passage actually supports a claim.

Agent text focus preserves consecutive wrapped lines as one paragraph until a
blank line, heading, list item, table or thematic break. Table rows keep their
headers. This avoids cutting a condition at a physical newline; it does not
reconstruct relationships across separate list items, chunks or pages.

On the familiar fixed 50-case development corpus, the integrated policy scored
49/50 in baseline, rewrite, HyDE and agentic modes, and 50/50 in graph mode.
Three form-link requests bypass generation. The remaining non-graph failure
turned "only necessary upon further notice" into an unsupported prohibition on
earlier submission. A longer checklist prompt and a local six-layer MiniLM
reranker were tested and rejected. These development scores are not held-out
accuracy or a claim that source-aware selection is universally better.

Those historical integrated-policy figures used prepared Markdown. They are not
regression guarantees for the original PDF/DOCX/DOC corpus now in the root of
`data`, or for longer conversations with repeated clarifications.

When history is provided, all five modes first restore missing question context.
The original request is retained and a short context is appended for intent
classification, retrieval, reranking, and answering. Restoration reads at most
12 recent messages and 6000 history characters. Invalid, empty, or `None`-like
context falls back to the original question. Without history, this stage makes
no model call. It does not fetch Redis itself; the caller supplies the history.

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

The source-aligned `data/graph/graph.json` contains 338 nodes and 546 edges. It is
a curated revision of the supplied 329-node, 537-edge graph, not automatically
regenerated from the documents. Neo4j is not required: the graph is loaded into memory.
Graph references resolve to an exact indexed source name first, then to a unique
same-path filename stem across supported formats. For example, a graph reference
to `Guide.md` can match `Guide.pdf`. Ambiguous aliases are not guessed. Local
graph download paths are resolved to indexed original filenames; external URLs
and graph facts remain unchanged. Graph mode still requires the document index.
Keep the graph and index consistent when
source documents change, and restart the application after replacing a graph
file because graph instances are cached.

The revision separates form fields from compact submission requirements, uses
actual source headings for selected rules, and puts program/medium scope in
properties instead of long entity labels. MBA restrictions belong to an explicit
MBA program node. All original node IDs, course and instructor records, and fee
amounts/units are preserved. Form asset paths refer to complete local source
files; they are application routes, not claimed external document URLs.
The visa passport has its own document node, separate from the passport photo-page
copy required for the application. Its visa relation carries an exact source
quotation, preventing an application-copy label from being presented as a visa
document requirement.

Selected revised facts carry exact source quotations in `evidence` metadata.
These quotations support manual validation; the current retriever does not read
that field to select passages or construct prompts. It still uses node properties,
edges and source/section metadata. The graph schema records the original graph
hash and revision identifier.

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

### Evaluation scope and known failures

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

Earlier development runs used 20 candidates, top-3 selection, a single sigmoid,
and a relevance threshold of 0.08. Their benchmark harness supplied its own
reranker wrapper. The latest integrated source-aware results described above
use a single sigmoid and a 0.04 gate, now the application default. The 0.52 gate
is retained only for explicit legacy operation. Reproducing scores requires
matching the model, activation, threshold, index, and inference runtime.

Service-prompt development on the fixed 50-question corpus selected the legacy
templates for Phi-4-mini and revised rewriting/HyDE templates for Qwen3. These
transformations did not beat their corresponding baselines. Refusal recognition
recovered one tuition question for each agent. Comparisons used previously
selected model-specific answer prompts supplied by the evaluation harness;
the service-prompt setting alone does not install those answer templates.
The default source-aware policy separately installs the selected Qwen3 answer
template from `src/answer_prompts.py`.
Unchanged inference inputs could reuse audited historical outputs, so cached
evaluation wall times must not be reported as fresh application latency.

A graph-only generation-prompt experiment had mixed results and is not enabled
in the application. Graph-data experiments retain the original selected answer
prompts and retrieval code. Compact form summaries and shorter scoped entity
labels address some lost facts, but strict entity/section matching and the shared
600-character budget can still omit relevant information. Correct graph facts
do not guarantee that the answer model respects document scope or returns a
complete list.

Known failures include unnecessary refusals despite sufficient evidence,
mixing scholarship and exchange statement requirements, dropping language-test
exceptions, and choosing another course row or semester. In a history follow-up
changing fall exchange to spring, graph mode restored the question and retrieved
the correct spring dates but answered with the fall dates. History restoration
and the presence of correct evidence therefore require separate checks from
final answer accuracy. Full citation precision has not been comprehensively
re-evaluated; returning a source link alone does not validate an answer.

Manual multi-turn checks also exposed false accommodation refusals and a Beijing
campus clarification being restored as Zhuhai context. Explicit city/campus
constraints are not structurally validated against inferred context, and the
heading-coverage override can displace a useful higher-scoring passage. These
remain unresolved; changing the relevance threshold alone does not repair them.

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
| `POST` | `/query` | Main RAG query `{query, k?, session_id?}` |
| `GET` | `/download/{filename}` | Download a source document |
| `POST` | `/upload` | Upload a `.doc`/`.docx` document |
| `POST` | `/rebuild` | Rebuild the vector index from `data/` |

Web client endpoints (port 8080), all UI text in English:

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Chat UI |
| `POST` | `/api/ask` | Proxies the question to the RAG API and returns `{answer, files[], error}` |
| `GET` | `/api/health` | Short status of the RAG API for the header badge |
| `GET` | `/api/download/{filename}` | Downloads a source document named in an answer |

After every answer the client attaches the documents that were actually used: the
API's `sources` are deduplicated into download links (`files[]`), and a chunk
assembled from several files ("a.md / b.md") yields one link per file. Lookup
happens in `data/` first and falls back to the API's `/download/` endpoint.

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
2026-11-12 17:06:07.900 INFO    [session=ui-check-2 req=6f2b1c9a] rerank model=bge-reranker-v2-m3 kept=2 best=0.647 threshold=0.520 abstained=no rerank_ms=48200.0
2026-11-12 17:06:07.901 INFO    [session=ui-check-2 req=6f2b1c9a] reranked chunk rank=1 source=01_Undergraduate_Admission_Book_2026.md heading="Section: Duration and Fees" score=0.647 passed=yes text="Section: Duration and Fees - ..."
2026-11-12 17:06:07.905 INFO    [session=ui-check-2 req=6f2b1c9a] prompt chars=2938
2026-11-12 17:06:07.906 INFO    [session=ui-check-2 req=6f2b1c9a] prompt body text="You are an expert on university admissions ... Answer:"
2026-11-12 17:06:12.330 INFO    [session=ui-check-2 req=6f2b1c9a] answer chars=33 generate_ms=4400.0
2026-11-12 17:06:12.331 INFO    [session=ui-check-2 req=6f2b1c9a] answer body text="The application fee is CNY 500 [2], [3]."
2026-11-12 17:06:12.340 INFO    [session=ui-check-2 req=6f2b1c9a] sources count=2 files="01_Undergraduate_Admission_Book_2026.md:0.647, 11_Exchange_Fact_Sheet.md:0.641"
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

For the source-aware policy, `passed` marks chunks actually selected
for the answer, including source and section checks beyond the numeric gate.
Direct form links do not generate an LLM prompt, so they have no prompt log.

| Variable | Default | Meaning |
|---|---|---|
| `RAG_LOG_PATH` | `logs/rag_pipeline.log` | log file path |
| `RAG_LOG_LEVEL` | `INFO` | log level |
| `RAG_LOG_PAYLOAD` | `1` | `0` disables chunk texts, prompt and answer |
| `RAG_LOG_MAX_BYTES` | `10485760` | rotation threshold |
| `RAG_LOG_BACKUPS` | `5` | rotated files kept |

## Testing

```bash
.venv\Scripts\python.exe -m pytest tests/test_memory.py -q
```
