"""
Pydantic schemas for the REST API of the RAG system.
"""
from typing import Optional, List
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Request to the RAG system."""
    query: str = Field(..., description="User query text")
    k: int = Field(3, ge=1, le=10, description="Number of fragments to return")


class Source(BaseModel):
    """Information about the source of a fragment."""
    source: str = Field(..., description="Source file name")
    heading: str = Field(..., description="Section name")
    content: str = Field(..., description="Fragment text (up to 500 characters)")


class QueryResponse(BaseModel):
    """Response of the RAG system."""
    query: str = Field(..., description="Original user query")
    intent: str = Field(..., description="Detected intent (GOST or GENERAL)")
    answer: str = Field(..., description="Generated answer")
    sources: Optional[List[Source]] = Field(None, description="List of sources used")


class HealthResponse(BaseModel):
    """Response to the health check request."""
    status: str = Field(..., description="Service status (ok/error)")
    db_loaded: bool = Field(..., description="Whether the vector database is loaded")
    llm_loaded: bool = Field(..., description="Whether the LLM model is loaded")


class UploadResponse(BaseModel):
    """Response to a file upload."""
    filename: str = Field(..., description="Name of the saved file")
    path: str = Field(..., description="Full path to the file")
    size: int = Field(..., description="File size in bytes")
    message: str = Field("File uploaded successfully", description="Message")


class RebuildResponse(BaseModel):
    """Response to an index rebuild."""
    status: str = Field(..., description="Operation status (ok/error)")
    message: str = Field(..., description="Details")
    chunks_count: Optional[int] = Field(None, description="Number of chunks created")
