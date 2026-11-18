"""
Pydantic schemas for the RAG system REST API.
"""
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=8000)


class QueryRequest(BaseModel):
    """Request to the RAG system."""
    query: str = Field(..., description="User query text")
    k: int = Field(3, ge=1, le=10, description="Number of returned fragments")
    session_id: Optional[str] = Field(
        None, description="Optional session id for dialogue memory"
    )
    retrieval_mode: Optional[Literal["baseline", "rewrite", "hyde", "agentic", "graph", "llm_only"]] = Field(
        None, description="Retrieval mode for this request (default: RAG_RETRIEVAL_MODE); "
                          "llm_only = the model without documents, for comparisons"
    )
    history: Optional[List[HistoryMessage]] = Field(
        None, description="Conversation so far, oldest first. When given, it is used instead of "
                          "the Redis memory (the web client keeps saved conversations itself)."
    )
    include_trace: bool = Field(
        False, description="Return the retrieved and reranked passages (for the UI pipeline view)"
    )
    features: Optional[Dict[str, bool]] = Field(
        None, description="Switch improvements on/off for this request: hybrid_search, staff_answers, "
                          "clarify, conflict_check, fact_check, answer_cache (default: all from .env)"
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
    type: Optional[str] = Field(None, description="text, table, or staff (verified answer from the admissions office)")
    date: Optional[str] = Field(None, description="Date of a staff answer")


class QueryResponse(BaseModel):
    """RAG system response."""
    query: str = Field(..., description="Original user query")
    intent: str = Field(..., description="Detected intent (ADMISSION or GENERAL)")
    answer: str = Field(..., description="Generated answer")
    sources: Optional[List[Source]] = Field(
        None, description="List of used sources"
    )
    mode: Optional[str] = Field(None, description="Retrieval mode used (None for GENERAL / SMALLTALK)")
    refused: bool = Field(False, description="True when the answer is not in the documents")
    handoff: bool = Field(False, description="True when the user asked for a human")
    timings: Optional[Dict[str, float]] = Field(None, description="Milliseconds per pipeline step")
    trace: Optional[Dict[str, Any]] = Field(None, description="Pipeline passages (only with include_trace)")
    features: Optional[Dict[str, bool]] = Field(None, description="Improvements used for this answer")
    profile: Optional[List[Dict[str, Any]]] = Field(None, description="What is known about the applicant")
    clarify: Optional[Dict[str, Any]] = Field(None, description="A clarifying question with options, instead of an answer")
    answered_question: Optional[str] = Field(None, description="The original question answered after a clarification")
    fact_check: Optional[Dict[str, Any]] = Field(None, description="Statement-by-statement check of the answer")
    conflicts: Optional[List[Dict[str, Any]]] = Field(None, description="Documents that disagree")
    outdated: Optional[List[str]] = Field(None, description="Archived documents the answer used")
    cached: Optional[Dict[str, Any]] = Field(None, description="Set when the answer came from the answer cache")
    staff_answer: bool = Field(False, description="True when a verified staff answer was used")
    topics: Optional[List[str]] = Field(None, description="Key topics recognised in the question (topic routing)")
    tables: Optional[List[Dict[str, Any]]] = Field(None, description="Official tables shown under the answer")


class HealthResponse(BaseModel):
    """Response to a health check request."""
    status: str = Field(..., description="Service status (ok/error)")
    db_loaded: bool = Field(..., description="Whether the vector DB is loaded")
    llm_loaded: bool = Field(..., description="Whether the LLM is loaded")
    redis_connected: bool = Field(
        False, description="Whether the Redis memory layer is reachable"
    )
    settings: Optional[Dict[str, Any]] = Field(
        None, description="Retrieval settings shown in the UI (threshold, k, models, default mode)"
    )


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    retrieval_mode: Optional[Literal["baseline", "rewrite", "hyde", "agentic", "graph", "llm_only"]] = None
    features: Optional[Dict[str, bool]] = None


class StaffAnswerIn(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    answer: str = Field(..., min_length=1, max_length=4000)
    author: str = Field("admin", max_length=100)
    escalation_id: Optional[int] = None


class StaffAnswerUpdate(BaseModel):
    question: Optional[str] = Field(None, max_length=1000)
    answer: Optional[str] = Field(None, max_length=4000)
    active: Optional[bool] = None


class DocumentInfo(BaseModel):
    """One indexed source document."""
    source: str
    chunks: int
    tables: int


class DocumentsResponse(BaseModel):
    """Documents currently in the vector index."""
    total_chunks: int
    documents: List[DocumentInfo]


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