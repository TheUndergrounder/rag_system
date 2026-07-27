"""
Pydantic схемы для REST API RAG-системы.
"""
from typing import Optional, List
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Запрос к RAG-системе."""
    query: str = Field(..., description="Текст запроса пользователя")
    k: int = Field(3, ge=1, le=10, description="Количество возвращаемых фрагментов")


class Source(BaseModel):
    """Информация об источнике фрагмента."""
    source: str = Field(..., description="Имя файла-источника")
    heading: str = Field(..., description="Название раздела")
    content: str = Field(..., description="Текст фрагмента (до 500 символов)")


class QueryResponse(BaseModel):
    """Ответ RAG-системы."""
    query: str = Field(..., description="Исходный запрос пользователя")
    intent: str = Field(..., description="Определённый интент (GOST или GENERAL)")
    answer: str = Field(..., description="Сгенерированный ответ")
    sources: Optional[List[Source]] = Field(None, description="Список использованных источников")


class HealthResponse(BaseModel):
    """Ответ на запрос проверки состояния."""
    status: str = Field(..., description="Статус сервиса (ok/error)")
    db_loaded: bool = Field(..., description="Загружена ли векторная база")
    llm_loaded: bool = Field(..., description="Загружена ли LLM модель")


class UploadResponse(BaseModel):
    """Ответ на загрузку файла."""
    filename: str = Field(..., description="Имя сохранённого файла")
    path: str = Field(..., description="Полный путь к файлу")
    size: int = Field(..., description="Размер файла в байтах")
    message: str = Field("Файл успешно загружен", description="Сообщение")


class RebuildResponse(BaseModel):
    """Ответ на перестроение индекса."""
    status: str = Field(..., description="Статус операции (ok/error)")
    message: str = Field(..., description="Детали")
    chunks_count: Optional[int] = Field(None, description="Количество созданных чанков")