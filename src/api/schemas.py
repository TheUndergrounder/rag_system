"""
Pydantic schemas for the RAG system REST API.
"""
from typing import Optional, List
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Request to the RAG system."""
    query: str = Field(..., description="User query text")
    k: int = Field(3, ge=1, le=10, description="Number of returned fragments")
    session_id: Optional[str] = Field(
        None, description="Optional session id for dialogue memory"
    )


class Source(BaseModel):
    """Information about a source fragment."""
    source: str = Field(..., description="Source file name")
    heading: str = Field(..., description="Section name")
    content: str = Field(..., description="Fragment text (up to 500 characters)")
    score: Optional[float] = Field(None, description="Relevance score (0..1)")
    download_url: Optional[str] = Field(
        None, description="URL to download the original document"
    )


class QueryResponse(BaseModel):
    """RAG system response."""
    query: str = Field(..., description="Original user query")
    intent: str = Field(..., description="Detected intent (ADMISSION or GENERAL)")
    answer: str = Field(..., description="Generated answer")
    sources: Optional[List[Source]] = Field(
        None, description="List of used sources"
    )


class HealthResponse(BaseModel):
    """Response to a health check request."""
    status: str = Field(..., description="Service status (ok/error)")
    db_loaded: bool = Field(..., description="Whether the vector DB is loaded")
    llm_loaded: bool = Field(..., description="Whether the LLM is loaded")
    redis_connected: bool = Field(
        False, description="Whether the Redis memory layer is reachable"
    )


class UploadResponse(BaseModel):
    """Response to a file upload."""
    filename: str = Field(..., description="Saved file name")
    path: str = Field(..., description="Full path to the file")
    size: int = Field(..., description="File size in bytes")
    message: str = Field("File uploaded successfully", description="Message")


class RebuildResponse(BaseModel):
    """Response to an index rebuild."""
    status: str = Field(..., description="Operation status (ok/error)")
    message: str = Field(..., description="Details")
    chunks_count: Optional[int] = Field(
        None, description="Number of created chunks"
    )