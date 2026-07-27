"""
API модуль для RAG-системы.
"""
import logging
from contextlib import asynccontextmanager
from pathlib import Path
import shutil

from fastapi import File, UploadFile, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from src.config import LLM_MODEL_PATH, DEVICE, DATA_DIR
from src.embedding_manager import get_embedder
from src.intent_classifier import init_classifier
from src.rag_processor import RAGProcessor
from src.api.schemas import (
    QueryRequest,
    QueryResponse,
    HealthResponse,
    Source,
    UploadResponse,
    RebuildResponse
)

# --- Логирование ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Управление жизненным циклом ---

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Инициализация при старте, очистка при завершении."""
    logger.info("=" * 60)
    logger.info("Инициализация RAG API...")
    
    try:
        embedder = get_embedder(device=DEVICE)
        init_classifier(embedder)
        processor = RAGProcessor(embedder=embedder, llm_model_path=LLM_MODEL_PATH)
        app.state.processor = processor
        
        logger.info("✓ API успешно инициализирован")
        logger.info(f"  Векторная БД: {'загружена' if processor.vectordb else 'не загружена'}")
        logger.info(f"  LLM: {'загружена' if processor.llm else 'не загружена'}")
    except Exception as e:
        logger.exception("Критическая ошибка при инициализации")
        raise
    
    yield
    logger.info("Завершение работы API.")

# --- Создаём приложение ---

app = FastAPI(
    title="RAG для ГОСТов",
    description="API для вопросов по стандартам и ГОСТам",
    version="1.0.0",
    lifespan=lifespan
)

# Добавляем CORS (разрешаем все источники для простоты)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Эндпоинты ---

@app.get("/", tags=["System"])
async def root():
    """Корневой эндпоинт с информацией о сервисе."""
    return {
        "service": "RAG для ГОСТов",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    """Проверка состояния сервиса."""
    proc = app.state.processor
    return HealthResponse(
        status="ok",
        db_loaded=proc.vectordb is not None,
        llm_loaded=proc.llm is not None
    )

@app.post("/query", response_model=QueryResponse, tags=["RAG"])
async def query_endpoint(request: QueryRequest):
    """
    Основной эндпоинт для RAG-запросов.
    
    - **query**: вопрос пользователя
    - **k**: количество возвращаемых фрагментов (1–10)
    """
    try:
        proc = app.state.processor
        result = proc.process(
            query=request.query,
            k=request.k
        )
        
        return QueryResponse(
            query=result["query"],
            intent=result["intent"],
            answer=result["answer"],
            sources=[Source(**s) for s in result.get("sources", [])] if result.get("sources") else None
        )
    except Exception as e:
        logger.exception("Ошибка при обработке запроса")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка обработки запроса: {str(e)}"
        )

@app.post("/upload", response_model=UploadResponse, tags=["Admin"])
async def upload_file(file: UploadFile = File(...)):
    """
    Загружает файл .doc или .docx в папку data/.
    """
    # Проверка расширения
    if not file.filename.lower().endswith(('.doc', '.docx')):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Разрешены только файлы .doc и .docx"
        )

    # Создаём папку data, если её нет
    data_path = Path(DATA_DIR)
    data_path.mkdir(parents=True, exist_ok=True)

    file_path = data_path / file.filename
    counter = 1
    while file_path.exists():
        stem = file_path.stem
        suffix = file_path.suffix
        file_path = data_path / f"{stem}_{counter}{suffix}"
        counter += 1

    # Сохраняем файл
    try:
        with file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка сохранения файла: {str(e)}"
        )

    return UploadResponse(
        filename=file_path.name,
        path=str(file_path),
        size=file_path.stat().st_size,
        message="Файл успешно загружен"
    )


@app.post("/rebuild", response_model=RebuildResponse, tags=["Admin"])
async def rebuild_index():
    """
    Перестраивает векторный индекс по всем .docx файлам из папки data/.
    После завершения индекс автоматически перезагружается в процессоре.
    """
    proc = app.state.processor
    if proc is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Процессор ещё не инициализирован"
        )

    try:
        # Перестраиваем индекс
        chunks_count = proc.rebuild_index(data_folder=DATA_DIR, use_gpu=True)
        return RebuildResponse(
            status="ok",
            message=f"Индекс перестроен. Создано {chunks_count} чанков.",
            chunks_count=chunks_count
        )
    except Exception as e:
        logger.exception("Ошибка при перестроении индекса")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка перестроения: {str(e)}"
        )

__all__ = [
    "app",
    "QueryRequest",
    "QueryResponse",
    "HealthResponse",
    "Source"
]
