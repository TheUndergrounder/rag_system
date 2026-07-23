"""
API модуль для RAG-системы.
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from src.config import LLM_MODEL_PATH, DEVICE
from src.embedding_manager import get_embedder
from src.intent_classifier import init_classifier
from src.rag_processor import RAGProcessor
from src.api.schemas import (
    QueryRequest,
    QueryResponse,
    HealthResponse,
    Source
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

__all__ = [
    "app",
    "QueryRequest",
    "QueryResponse",
    "HealthResponse",
    "Source"
]
