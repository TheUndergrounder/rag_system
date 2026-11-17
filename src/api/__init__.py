"""
API module for the RAG system.
"""
import asyncio
import glob
import logging
import threading
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
import shutil

from fastapi import File, UploadFile, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

import os

from src.config import (
    LLM_MODEL_PATH, DEVICE, DATA_DIR, REDIS_HISTORY_LIMIT, SUPPORTED_EXTENSIONS,
    MODEL_NAME, RERANK_MODEL, RELEVANCE_THRESHOLD, RETRIEVE_K, TOP_K, INDEX_SUBDIRS, FEATURES,
)
from src.embedding_manager import get_embedder
from src.intent_classifier import init_classifier
from src.memory import close_client, get_history, ping_memory, save_turn
from src.rag_processor import RAGProcessor
from src.api.schemas import (
    QueryRequest,
    QueryResponse,
    HealthResponse,
    DocumentInfo,
    DocumentsResponse,
    RetrieveRequest,
    Source,
    StaffAnswerIn,
    StaffAnswerUpdate,
    UploadResponse,
    RebuildResponse
)

# --- Pipeline logging (plain lines in logs/rag_pipeline.log) ---
from src.logger_utils import (
    new_request_id,
    log_request_start,
    log_response_sent,
    log_memory,
    log_service,
    log_error,
)

# --- Logging ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Lifecycle management ---

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialization on startup, cleanup on shutdown."""
    logger.info("=" * 60)
    logger.info("Initializing RAG API...")

    try:
        embedder = get_embedder(device=DEVICE)
        init_classifier(embedder)
        processor = RAGProcessor(embedder=embedder, llm_model_path=LLM_MODEL_PATH)
        app.state.processor = processor

        logger.info("✓ API initialized successfully")
        logger.info(f"  Vector DB: {'loaded' if processor.vectordb else 'not loaded'}")
        logger.info(f"  LLM: {'loaded' if processor.llm else 'not loaded'}")

        log_service(
            "start",
            vector_db="loaded" if processor.vectordb else "missing",
            llm="loaded" if processor.llm else "missing",
            reranker="on" if processor.reranker else "off",
        )
    except Exception as e:
        logger.exception("Critical error during initialization")
        log_error("-", "-", f"startup failed: {e}", traceback.format_exc())
        raise

    yield

    logger.info("Shutting down the API.")
    log_service("stop")
    try:
        await close_client()
    except Exception as e:
        logger.warning("Failed to close the Redis client cleanly: %s", e)

# --- Create the application ---

app = FastAPI(
    title="RAG Admission Assistant",
    description="API for questions about admissions and exchange at Beijing Institute of Technology",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS (allow all origins for simplicity)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Endpoints ---

@app.get("/", tags=["System"])
async def root():
    """Root endpoint with service information."""
    return {
        "service": "RAG Admission Assistant",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

def _safe(function):
    try:
        return function()
    except Exception:
        return None


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    """Service health check."""
    proc = app.state.processor
    return HealthResponse(
        status="ok",
        db_loaded=proc.vectordb is not None,
        llm_loaded=proc.llm is not None,
        redis_connected=await ping_memory(),
        settings={
            "default_mode": os.getenv("RAG_RETRIEVAL_MODE", "baseline"),
            "relevance_threshold": RELEVANCE_THRESHOLD,
            "retrieve_k": RETRIEVE_K,
            "top_k": TOP_K,
            "reranker": Path(RERANK_MODEL).name if proc.reranker else None,
            "embedding_model": Path(MODEL_NAME).name,
            "llm": Path(str(LLM_MODEL_PATH)).name,
            "index_subdirs": INDEX_SUBDIRS,
            "features": FEATURES,
            "staff_answers": _safe(lambda: len(proc.staff.list())),
            "cache": _safe(lambda: proc.cache.stats()),
            **model_queue(),
        },
    )


@app.get("/documents", response_model=DocumentsResponse, tags=["Documents"])
async def list_documents():
    """Documents in the vector index, with chunk and table counts."""
    proc = app.state.processor
    if proc.vectordb is None:
        return DocumentsResponse(total_chunks=0, documents=[])
    records = proc.vectordb.get(include=["metadatas"])
    counts = {}
    total = 0
    for metadata in records.get("metadatas") or []:
        metadata = metadata or {}
        total += 1
        for name in str(metadata.get("source", "unknown")).split(" / "):
            entry = counts.setdefault(name.strip(), {"chunks": 0, "tables": 0})
            entry["chunks"] += 1
            if metadata.get("type") == "table":
                entry["tables"] += 1
    documents = [DocumentInfo(source=name, **values) for name, values in sorted(counts.items())]
    return DocumentsResponse(total_chunks=total, documents=documents)

# The language model can answer only one question at a time. Requests wait for
# this lock in a worker thread, so /health and the document list stay
# responsive while an answer is being generated.
_model_lock = threading.Lock()
_waiting = 0


async def run_with_model(function, *args, **kwargs):
    """Run a processor call in a thread, one at a time."""
    global _waiting
    _waiting += 1

    def locked():
        global _waiting
        with _model_lock:
            _waiting -= 1
            return function(*args, **kwargs)

    # The thread always runs to the end (threads cannot be cancelled), so the
    # waiting counter is always decremented.
    return await asyncio.to_thread(locked)


def model_queue() -> dict:
    return {"busy": _model_lock.locked(), "waiting": max(0, _waiting)}


@app.post("/debug/retrieve", tags=["RAG"])
async def debug_retrieve(request: RetrieveRequest):
    """Search and rerank without generating an answer (admin retrieval inspector)."""
    proc = app.state.processor
    if proc.vectordb is None:
        raise HTTPException(status_code=503, detail="Vector database is not loaded")
    try:
        return await run_with_model(proc.retrieve_only, request.query, request.retrieval_mode, request.features)
    except Exception as e:
        logger.exception("Retrieval inspection failed")
        raise HTTPException(status_code=500, detail=f"Retrieval error: {e}")


@app.post("/query", response_model=QueryResponse, tags=["RAG"])
async def query_endpoint(request: QueryRequest):
    """
    Main endpoint for RAG queries.

    - **query**: user question
    - **k**: number of fragments to return (1-10)
    - **session_id**: optional dialogue session id (memory)
    """
    session_id = request.session_id or "default"
    request_id = new_request_id()
    started = time.perf_counter()

    # Load dialogue history. Redis is optional: a down/missing Redis must never
    # break the endpoint, so any failure degrades to a memory-less answer.
    history = []
    use_redis = request.history is None
    if not use_redis:
        history = [m.model_dump() for m in request.history][-REDIS_HISTORY_LIMIT:]
        log_memory(request_id, session_id, "history from client", turns=len(history))
    else:
        try:
            history = await get_history(session_id, limit=REDIS_HISTORY_LIMIT)
            log_memory(request_id, session_id, "read ok", turns=len(history))
        except Exception as e:
            log_memory(request_id, session_id, "read failed", level=logging.WARNING, error=e)
            logger.warning("Memory unavailable, continuing without history: %s", e)

    # Stage 0: the user asked a question.
    log_request_start(
        request_id,
        session_id,
        query=request.query,
        k=request.k,
        history_len=len(history),
    )

    try:
        proc = app.state.processor
        result = await run_with_model(
            proc.process,
            query=request.query,
            k=request.k,
            history=history,
            retrieval_mode=request.retrieval_mode,
            request_id=request_id,
            session_id=session_id,
            return_trace=request.include_trace,
            features=request.features,
        )

        # The processor logs stages 1-5 (intent, retrieval, rerank, prompt,
        # answer, sources) while it runs; see src/logger_utils.py.

        # Persist this turn. Same rule as above: memory failures are non-fatal.
        # (Not needed when the client sends the history itself.)
        if use_redis:
            try:
                await save_turn(session_id, "user", request.query)
                await save_turn(session_id, "assistant", result["answer"])
                log_memory(request_id, session_id, "write ok", turns=2)
            except Exception as e:
                log_memory(request_id, session_id, "write failed", level=logging.WARNING, error=e)
                logger.warning("Memory unavailable, turn not saved: %s", e)

        # Stage 6: the answer goes back to the client.
        total_ms = round((time.perf_counter() - started) * 1000, 1)
        log_response_sent(request_id, session_id, total_ms=total_ms)

        timings = dict(result.get("timings") or {})
        timings["total_ms"] = total_ms
        trace = result.get("trace")
        if trace is not None:
            trace = dict(trace, history_turns=len(history))
        return QueryResponse(
            query=result["query"],
            intent=result["intent"],
            answer=result["answer"],
            sources=[Source(**s) for s in result.get("sources", [])] if result.get("sources") else None,
            mode=result.get("mode"),
            timings=timings,
            trace=trace,
            refused=bool(result.get("refused")),
            handoff=bool(result.get("handoff")),
            features=result.get("features"),
            profile=result.get("profile"),
            clarify=result.get("clarify"),
            answered_question=result.get("answered_question"),
            fact_check=result.get("fact_check"),
            conflicts=result.get("conflicts"),
            outdated=result.get("outdated"),
            cached=result.get("cached"),
            staff_answer=bool(result.get("staff_answer")),
            topics=result.get("topics"),
            tables=result.get("tables"),
        )
    except Exception as e:
        log_error(
            request_id,
            session_id,
            f"{type(e).__name__}: {e}",
            traceback.format_exc(),
        )
        logger.exception("Error while processing the query")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query processing error: {str(e)}"
        )

# --- Verified answers from the study department -------------------------------------------

@app.get("/knowledge/staff", tags=["Knowledge"])
async def list_staff_answers():
    """Verified answers written by the admissions staff (the assistant cites them)."""
    return {"answers": app.state.processor.staff.list()}


@app.post("/knowledge/staff", tags=["Knowledge"])
async def add_staff_answer(item: StaffAnswerIn):
    proc = app.state.processor
    try:
        saved = proc.staff.add(item.question, item.answer, author=item.author, escalation_id=item.escalation_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    proc.knowledge_changed()
    log_service("staff answer added", id=saved["id"])
    return saved


@app.put("/knowledge/staff/{item_id}", tags=["Knowledge"])
async def update_staff_answer(item_id: int, item: StaffAnswerUpdate):
    proc = app.state.processor
    try:
        saved = proc.staff.update(item_id, **item.model_dump())
    except KeyError:
        raise HTTPException(status_code=404, detail="Staff answer not found")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    proc.knowledge_changed()
    return saved


@app.delete("/knowledge/staff/{item_id}", tags=["Knowledge"])
async def delete_staff_answer(item_id: int):
    proc = app.state.processor
    try:
        proc.staff.delete(item_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Staff answer not found")
    proc.knowledge_changed()
    return {"ok": True}


# --- Answer cache ----------------------------------------------------------------------------

@app.get("/cache", tags=["System"])
async def cache_stats():
    return app.state.processor.cache.stats()


@app.delete("/cache", tags=["System"])
async def clear_cache():
    return {"cleared": app.state.processor.cache.clear()}


def find_document(filename: str) -> Path | None:
    """Find a source document by name in DATA_DIR or its subfolders.

    Only document types are served, never the benchmark or graph JSON files.
    Returns None for unsafe names (paths, "..") and for missing files. The
    result is always inside DATA_DIR.
    """
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        return None
    if not filename.lower().endswith(SUPPORTED_EXTENSIONS):
        return None
    root = Path(DATA_DIR).resolve()
    direct = root / filename
    matches = [direct] if direct.is_file() else sorted(root.rglob(glob.escape(filename)))
    for match in matches:
        resolved = match.resolve()
        if resolved.is_file() and resolved.is_relative_to(root):
            return resolved
    return None


@app.get("/download/{filename}", tags=["Documents"])
async def download_document(filename: str):
    """
    Returns the original document by its filename.
    """
    # Path traversal protection
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename",
        )

    file_path = find_document(filename)
    if file_path is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"File {filename} not found",
        )

    return FileResponse(
        path=file_path,
        filename=filename,
        media_type="application/octet-stream",
    )

@app.post("/upload", response_model=UploadResponse, tags=["Admin"])
async def upload_file(file: UploadFile = File(...)):
    """
    Uploads a document (.docx, .md, .txt or .pdf) into the data/ folder.
    Call /rebuild afterwards to add it to the index.
    """
    # Only the types the parser can read (old .doc files are not supported).
    name = Path(file.filename or "").name
    if not name.lower().endswith(SUPPORTED_EXTENSIONS):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only these file types are allowed: " + ", ".join(SUPPORTED_EXTENSIONS)
        )

    # Create the data folder if it does not exist
    data_path = Path(DATA_DIR)
    data_path.mkdir(parents=True, exist_ok=True)

    file_path = data_path / name
    counter = 1
    while file_path.exists():
        stem = file_path.stem
        suffix = file_path.suffix
        file_path = data_path / f"{stem}_{counter}{suffix}"
        counter += 1

    # Save the file
    try:
        with file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error saving the file: {str(e)}"
        )

    return UploadResponse(
        filename=file_path.name,
        path=str(file_path),
        size=file_path.stat().st_size,
        message="File uploaded successfully"
    )


@app.post("/rebuild", response_model=RebuildResponse, tags=["Admin"])
async def rebuild_index():
    """
    Rebuilds the vector index from the supported files in the data/ folder
    (subfolders only when INDEX_SUBDIRS is true).
    After completion, the index is automatically reloaded in the processor.
    """
    proc = app.state.processor
    if proc is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The processor is not initialized yet"
        )

    try:
        # Rebuild the index
        chunks_count = proc.rebuild_index(data_folder=DATA_DIR, use_gpu=True)
        log_service("index rebuild", chunks=chunks_count)
        return RebuildResponse(
            status="ok",
            message=f"Index rebuilt. {chunks_count} chunks created.",
            chunks_count=chunks_count
        )
    except Exception as e:
        logger.exception("Error while rebuilding the index")
        log_error("-", "-", f"index rebuild failed: {e}", traceback.format_exc())
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Rebuild error: {str(e)}"
        )

__all__ = [
    "app",
    "QueryRequest",
    "QueryResponse",
    "HealthResponse",
    "Source"
]
