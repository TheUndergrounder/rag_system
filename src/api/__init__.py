"""
API module for the RAG system.
"""
import logging
from contextlib import asynccontextmanager
from pathlib import Path
import shutil

from fastapi import File, UploadFile, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from src.config import LLM_MODEL_PATH, DEVICE, DATA_DIR, REDIS_HISTORY_LIMIT
from src.embedding_manager import get_embedder
from src.intent_classifier import init_classifier
from src.memory import close_client, get_history, ping_memory, save_turn
from src.rag_processor import RAGProcessor
from src.api.schemas import (
    QueryRequest,
    QueryResponse,
    HealthResponse,
    Source,
    UploadResponse,
    RebuildResponse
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
    except Exception as e:
        logger.exception("Critical error during initialization")
        raise

    yield

    logger.info("Shutting down the API.")
    try:
        await close_client()
    except Exception as e:
        logger.warning("Failed to close the Redis client cleanly: %s", e)

# --- Create the application ---

app = FastAPI(
    title="RAG for GOST Standards",
    description="API for questions about standards and GOSTs",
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
        "service": "RAG for GOST Standards",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    """Service health check."""
    proc = app.state.processor
    return HealthResponse(
        status="ok",
        db_loaded=proc.vectordb is not None,
        llm_loaded=proc.llm is not None,
        redis_connected=await ping_memory(),
    )

@app.post("/query", response_model=QueryResponse, tags=["RAG"])
async def query_endpoint(request: QueryRequest):
    """
    Main endpoint for RAG queries.

    - **query**: user question
    - **k**: number of fragments to return (1-10)
    - **session_id**: optional dialogue session id (memory)
    """
    session_id = request.session_id or "default"

    # Load dialogue history. Redis is optional: a down/missing Redis must never
    # break the endpoint, so any failure degrades to a memory-less answer.
    history = []
    try:
        history = await get_history(session_id, limit=REDIS_HISTORY_LIMIT)
    except Exception as e:
        logger.warning("Memory unavailable, continuing without history: %s", e)

    try:
        proc = app.state.processor
        result = proc.process(
            query=request.query,
            k=request.k,
            history=history
        )

        # Persist this turn. Same rule as above: memory failures are non-fatal.
        try:
            await save_turn(session_id, "user", request.query)
            await save_turn(session_id, "assistant", result["answer"])
        except Exception as e:
            logger.warning("Memory unavailable, turn not saved: %s", e)

        return QueryResponse(
            query=result["query"],
            intent=result["intent"],
            answer=result["answer"],
            sources=[Source(**s) for s in result.get("sources", [])] if result.get("sources") else None
        )
    except Exception as e:
        logger.exception("Error while processing the query")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query processing error: {str(e)}"
        )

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

    file_path = Path(DATA_DIR) / filename
    if not file_path.exists() or not file_path.is_file():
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
    Uploads a .doc or .docx file into the data/ folder.
    """
    # Check the extension
    if not file.filename.lower().endswith(('.doc', '.docx')):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .doc and .docx files are allowed"
        )

    # Create the data folder if it does not exist
    data_path = Path(DATA_DIR)
    data_path.mkdir(parents=True, exist_ok=True)

    file_path = data_path / file.filename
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
    Rebuilds the vector index from all .docx files in the data/ folder.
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
        return RebuildResponse(
            status="ok",
            message=f"Index rebuilt. {chunks_count} chunks created.",
            chunks_count=chunks_count
        )
    except Exception as e:
        logger.exception("Error while rebuilding the index")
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
