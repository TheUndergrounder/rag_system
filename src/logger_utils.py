"""Plain-text pipeline logging for the RAG service.

One event per line, written when it actually happens, so the file can be read
with ``tail`` and ``grep``:

    2026-11-12 17:13:20.282 INFO    [session=- req=-] service start vector_db=loaded llm=loaded reranker=on
    2026-11-12 17:13:20.911 INFO    [session=log-demo-1 req=1e8980b4] request start query="How much is the application fee?" k=3 history=0
    2026-11-12 17:13:26.401 INFO    [session=log-demo-1 req=1e8980b4] intent ADMISSION intent_ms=5591.3
    2026-11-12 17:13:27.082 INFO    [session=log-demo-1 req=1e8980b4] retrieval model=bge-base-en-v1.5 candidates=20 retrieve_ms=681.0
    2026-11-12 17:13:51.897 INFO    [session=log-demo-1 req=1e8980b4] rerank model=bge-reranker-v2-m3 kept=3 best=0.647 threshold=0.520 abstained=no rerank_ms=24815.0
    2026-11-12 17:13:51.898 INFO    [session=log-demo-1 req=1e8980b4] prompt chars=2938
    2026-11-12 17:14:41.400 INFO    [session=log-demo-1 req=1e8980b4] answer chars=65 generate_ms=49401.4
    2026-11-12 17:14:41.403 INFO    [session=log-demo-1 req=1e8980b4] sources count=3 files="01_Undergraduate_Admission_Book_2026.md:0.647, ..."
    2026-11-12 17:14:41.417 INFO    [session=log-demo-1 req=1e8980b4] response sent total_ms=80509.0

No banners ("==="), no arrows (">>>"), no indentation: every record is a single
line with ``key=value`` fields. The full pipeline payload is written by default:
the query, every retrieved chunk (with its distance), every re-ranked chunk
with its probability, the final prompt, the answer and the sources. Set
``RAG_LOG_PAYLOAD=0`` to keep only one summary line per stage.

Configuration (environment variables):

    RAG_LOG_PATH       log file, default ``<project>/logs/rag_pipeline.log``
    RAG_LOG_LEVEL      ``INFO`` (default) or ``DEBUG``
    RAG_LOG_PAYLOAD    ``1`` (default) - write chunk texts / prompt / answer;
                       ``0`` - stage summaries only
    RAG_LOG_MAX_BYTES  rotation threshold, default 10 MiB
    RAG_LOG_BACKUPS    rotated files to keep, default 5
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import os
import uuid
from pathlib import Path
from typing import Any, Iterable, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = Path(
    os.getenv("RAG_LOG_PATH", str(PROJECT_ROOT / "logs" / "rag_pipeline.log"))
)
LOG_LEVEL = os.getenv("RAG_LOG_LEVEL", "INFO").upper()
# Payload lines (chunk texts, probabilities, prompt, answer) are on by default:
# this is what makes the log useful for debugging retrieval and generation.
PAYLOAD_ENABLED = os.getenv("RAG_LOG_PAYLOAD", "1").lower() in ("1", "true", "yes", "on")
LOG_MAX_BYTES = int(os.getenv("RAG_LOG_MAX_BYTES", str(10 * 1024 * 1024)))
LOG_BACKUPS = int(os.getenv("RAG_LOG_BACKUPS", "5"))

LOGGER_NAME = "rag.pipeline"
LINE_FORMAT = "%(asctime)s.%(msecs)03d %(levelname)-7s %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_logger: Optional[logging.Logger] = None


# --- logger setup ------------------------------------------------------------


def get_logger() -> logging.Logger:
    """Return the pipeline logger, creating the rotating file handler once."""
    global _logger
    if _logger is not None:
        return _logger

    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.handlers.RotatingFileHandler(
        LOG_PATH,
        maxBytes=LOG_MAX_BYTES,
        backupCount=LOG_BACKUPS,
        encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter(LINE_FORMAT, DATE_FORMAT))
    logger.addHandler(handler)

    _logger = logger
    return logger


# --- formatting helpers ------------------------------------------------------


def new_request_id() -> str:
    """Short id used to correlate the lines of one request."""
    return uuid.uuid4().hex[:8]


def _value(value: Any, max_chars: int = 400) -> str:
    """Render one ``key=value`` field without breaking the single-line shape."""
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.3f}"
    if isinstance(value, str):
        text = " ".join(value.split())
        if len(text) > max_chars:
            text = text[: max_chars - 3] + "..."
        if not text or any(ch.isspace() for ch in text) or "=" in text:
            return json.dumps(text, ensure_ascii=False)
        return text
    return str(value)


def _prefix(request_id: Optional[str], session_id: Optional[str]) -> str:
    return f"[session={session_id or '-'} req={request_id or '-'}]"


def log_event(
    request_id: Optional[str],
    session_id: Optional[str],
    event: str,
    level: int = logging.INFO,
    max_chars: int = 400,
    detail: Optional[str] = None,
    **fields: Any,
) -> None:
    """Write one line: ``<time> <level> [session=.. req=..] <event> [detail] k=v ..."""
    details = " ".join(
        f"{name}={_value(value, max_chars)}"
        for name, value in fields.items()
        if value is not None
    )
    head = f"{event} {detail}" if detail else event
    message = f"{_prefix(request_id, session_id)} {head}"
    if details:
        message = f"{message} {details}"
    get_logger().log(level, message)


# --- request lifecycle -------------------------------------------------------


def log_request_start(
    request_id: str,
    session_id: str,
    query: str,
    k: int,
    history_len: int,
) -> None:
    """Stage 0: the user asked a question."""
    log_event(
        request_id,
        session_id,
        "request start",
        query=query,
        k=k,
        history=history_len,
    )


def log_intent(
    request_id: str,
    session_id: str,
    intent: str,
    intent_ms: Optional[float] = None,
) -> None:
    """Stage 1: the query was routed to ADMISSION or GENERAL."""
    log_event(
        request_id,
        session_id,
        "intent",
        detail=intent,
        intent_ms=intent_ms,
    )


def log_retrieval(
    request_id: str,
    session_id: str,
    model: str,
    candidates: int,
    retrieve_ms: Optional[float] = None,
) -> None:
    """Stage 2: bi-encoder retrieval of candidate chunks."""
    log_event(
        request_id,
        session_id,
        "retrieval",
        model=model,
        candidates=candidates,
        retrieve_ms=retrieve_ms,
    )


def log_rerank(
    request_id: str,
    session_id: str,
    model: str,
    kept: int,
    best_score: Optional[float],
    threshold: float,
    abstained: bool,
    rerank_ms: Optional[float] = None,
) -> None:
    """Stage 3: cross-encoder re-ranking and the relevance-threshold decision."""
    log_event(
        request_id,
        session_id,
        "rerank",
        model=model,
        kept=kept,
        best=best_score,
        threshold=threshold,
        abstained=abstained,
        rerank_ms=rerank_ms,
    )


def log_prompt(request_id: str, session_id: str, chars: int) -> None:
    """Stage 4a: the prompt is ready (length only, the body is DEBUG)."""
    log_event(request_id, session_id, "prompt", chars=chars)


def log_answer(
    request_id: str,
    session_id: str,
    chars: int,
    generate_ms: Optional[float] = None,
) -> None:
    """Stage 4b: the LLM finished generating."""
    log_event(
        request_id,
        session_id,
        "answer",
        chars=chars,
        generate_ms=generate_ms,
    )


def log_sources(
    request_id: str,
    session_id: str,
    sources: Optional[Iterable],
) -> None:
    """Stage 5: the documents returned to the client."""
    sources = list(sources or [])
    if not sources:
        log_event(request_id, session_id, "sources", count=0)
        return

    files = []
    for item in sources:
        if isinstance(item, dict):
            name = str(item.get("source", "?"))
            score = item.get("score")
            files.append(f"{name}:{_value(score)}" if score is not None else name)
        else:
            files.append(str(item))

    log_event(
        request_id,
        session_id,
        "sources",
        count=len(sources),
        files=", ".join(files),
    )


def log_response_sent(
    request_id: str,
    session_id: str,
    total_ms: float,
) -> None:
    """Stage 6: the answer went back to the client."""
    log_event(request_id, session_id, "response sent", total_ms=total_ms)


def log_memory(
    request_id: str,
    session_id: str,
    event: str,
    level: int = logging.INFO,
    **fields: Any,
) -> None:
    """Redis memory events: ``read ok``, ``write failed``, ..."""
    log_event(request_id, session_id, f"memory {event}", level=level, **fields)


def log_service(event: str, **fields: Any) -> None:
    """Service-wide events (startup / shutdown) without a session."""
    log_event(None, None, f"service {event}", **fields)


def log_error(
    request_id: str,
    session_id: str,
    message: str,
    traceback_text: Optional[str] = None,
) -> None:
    """Error line; the traceback (if any) follows below it."""
    text = f"{_prefix(request_id, session_id)} error {message}"
    if traceback_text:
        text = f"{text}\n{str(traceback_text).rstrip()}"
    get_logger().error(text)


# --- payload lines (on by default, RAG_LOG_PAYLOAD=0 disables) ----------------


def payload_enabled() -> bool:
    """Whether chunk texts, probabilities, prompt and answer are written."""
    return PAYLOAD_ENABLED


def log_retrieved_chunks(
    request_id: str,
    session_id: str,
    chunks: Iterable[dict],
) -> None:
    """One line per retrieved chunk: rank, file, section, distance, text."""
    if not payload_enabled():
        return
    for rank, chunk in enumerate(chunks, 1):
        log_event(
            request_id,
            session_id,
            "retrieved chunk",
            max_chars=2000,
            rank=rank,
            source=chunk.get("source"),
            heading=chunk.get("heading"),
            type=chunk.get("type"),
            dist=chunk.get("dist"),
            text=chunk.get("text"),
        )


def log_reranked_chunks(
    request_id: str,
    session_id: str,
    chunks: Iterable[dict],
) -> None:
    """One line per re-ranked chunk: probability, threshold verdict, text."""
    if not payload_enabled():
        return
    for rank, chunk in enumerate(chunks, 1):
        log_event(
            request_id,
            session_id,
            "reranked chunk",
            max_chars=2000,
            rank=rank,
            source=chunk.get("source"),
            heading=chunk.get("heading"),
            score=chunk.get("score"),
            passed=chunk.get("passed"),
            text=chunk.get("text"),
        )


def log_prompt_text(request_id: str, session_id: str, prompt: str) -> None:
    """The final prompt (history + documents + instructions) as one line."""
    if not payload_enabled():
        return
    log_event(
        request_id,
        session_id,
        "prompt body",
        max_chars=8000,
        text=prompt,
    )


def log_answer_text(request_id: str, session_id: str, answer: str) -> None:
    """The answer as returned to the client (and stored in Redis memory)."""
    if not payload_enabled():
        return
    log_event(
        request_id,
        session_id,
        "answer body",
        max_chars=4000,
        text=answer,
    )
