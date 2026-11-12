# RAG Admission Assistant (Beijing Institute of Technology)

AI assistant for university-admission questions, built as a Retrieval-Augmented Generation (RAG) system with a local LLM. It answers from the local admission documents, honestly refuses when the documents don't contain the answer, and remembers the dialogue history per session via Redis.

## Features

- **RAG pipeline**: chunked documents → ChromaDB vector store → bi-encoder retrieval (`bge-base-en-v1.5`) → cross-encoder reranking (`bge-reranker-v2-m3`).
- **Anti-hallucination**: relevance threshold + calibrated reranker score; the model refuses instead of inventing facts.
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
```

## Configuration

All settings live in `src/config.py` and are read from environment variables (a `.env` file at the project root is loaded automatically). Key variables and defaults:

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
| `DATA_DIR` | `data` | Source documents directory |
| `DB_DIR` | `chroma_db` | ChromaDB persistence directory |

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
