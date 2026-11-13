"""Tests for the plain-text pipeline log (``src/logger_utils.py``).

The log file must stay machine- and human-greppable: one timestamped line per
event with ``[session=... req=...]`` and ``key=value`` fields, no banners, no
arrows and no indentation. Chunk texts and the prompt are DEBUG-only.
"""

import logging
import re

import pytest

from src import logger_utils as lu

LINE_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3} "
    r"(INFO|WARNING|ERROR|DEBUG)\s+"
    r"\[session=\S+ req=\S+\] .+$"
)


@pytest.fixture()
def log_path(tmp_path, monkeypatch):
    path = tmp_path / "rag_pipeline.log"
    monkeypatch.setattr(lu, "LOG_PATH", path)
    monkeypatch.setattr(lu, "_logger", None)
    yield path

    logger = logging.getLogger(lu.LOGGER_NAME)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    monkeypatch.setattr(lu, "_logger", None)


def _lines(path):
    return path.read_text(encoding="utf-8").splitlines()


def test_request_lines_are_plain_and_contain_ids(log_path):
    request_id = lu.new_request_id()

    lu.log_request_start(
        request_id,
        "sess-1",
        query="How much is the application fee?",
        k=3,
        history_len=2,
    )
    lu.log_response_sent(request_id, "sess-1", total_ms=1234.5)

    lines = _lines(log_path)
    assert len(lines) == 2

    for line in lines:
        assert LINE_RE.match(line), line
        assert "===" not in line
        assert ">>>" not in line

    assert "request start" in lines[0]
    assert "session=sess-1" in lines[0]
    assert f"req={request_id}" in lines[0]
    assert 'query="How much is the application fee?"' in lines[0]
    assert "response sent" in lines[1]
    assert "total_ms=1234.500" in lines[1]


def test_stage_lines(log_path):
    rid, sid = "abcd1234", "sess-2"

    lu.log_intent(rid, sid, "ADMISSION", intent_ms=5591.3)
    lu.log_retrieval(rid, sid, "bge-base-en-v1.5", candidates=20, retrieve_ms=681.0)
    lu.log_rerank(
        rid,
        sid,
        "bge-reranker-v2-m3",
        kept=3,
        best_score=0.647,
        threshold=0.52,
        abstained=False,
        rerank_ms=24815.0,
    )
    lu.log_prompt(rid, sid, chars=2938)
    lu.log_answer(rid, sid, chars=65, generate_ms=49401.4)
    lu.log_sources(
        rid,
        sid,
        [
            {"source": "01_Undergraduate_Admission_Book_2026.md", "score": 0.647},
            {"source": "11_Exchange_Fact_Sheet.md", "score": 0.641},
        ],
    )

    lines = _lines(log_path)
    assert len(lines) == 6
    for line in lines:
        assert LINE_RE.match(line), line

    assert "intent ADMISSION intent_ms=5591.300" in lines[0]
    assert "candidates=20" in lines[1]
    assert "best=0.647" in lines[2]
    assert "abstained=no" in lines[2]
    assert "prompt chars=2938" in lines[3]
    assert "answer chars=65" in lines[4]
    assert "sources count=2" in lines[5]
    assert "01_Undergraduate_Admission_Book_2026.md:0.647" in lines[5]


def test_payload_is_logged_by_default(log_path):
    rid, sid = "abcd1235", "sess-3"
    chunks = [
        {
            "source": "01_book.md",
            "heading": "Fees",
            "type": "text",
            "dist": 0.6964,
            "score": 0.647,
            "passed": True,
            "text": "CHUNK BODY",
        }
    ]

    lu.log_retrieved_chunks(rid, sid, chunks)
    lu.log_reranked_chunks(rid, sid, chunks)
    lu.log_prompt_text(rid, sid, "PROMPT BODY")
    lu.log_answer_text(rid, sid, "ANSWER BODY")

    lines = _lines(log_path)
    assert len(lines) == 4
    for line in lines:
        assert LINE_RE.match(line), line

    assert "retrieved chunk" in lines[0]
    assert "dist=0.696" in lines[0]
    assert "CHUNK BODY" in lines[0]
    assert "reranked chunk" in lines[1]
    assert "score=0.647" in lines[1]
    assert "prompt body" in lines[2]
    assert "PROMPT BODY" in lines[2]
    assert "answer body" in lines[3]
    assert "ANSWER BODY" in lines[3]


def test_payload_can_be_disabled(log_path, monkeypatch):
    monkeypatch.setattr(lu, "PAYLOAD_ENABLED", False)
    chunks = [{"source": "01_book.md", "text": "CHUNK BODY"}]

    lu.log_retrieved_chunks("abcd1237", "sess-7", chunks)
    lu.log_reranked_chunks("abcd1237", "sess-7", chunks)
    lu.log_prompt_text("abcd1237", "sess-7", "PROMPT BODY")
    lu.log_answer_text("abcd1237", "sess-7", "ANSWER BODY")

    assert log_path.exists() is False or _lines(log_path) == []


def test_abstain_is_visible(log_path):
    rid, sid = "abcd1236", "sess-4"

    lu.log_rerank(
        rid,
        sid,
        "bge-reranker-v2-m3",
        kept=0,
        best_score=0.519,
        threshold=0.52,
        abstained=True,
        rerank_ms=47000.0,
    )
    lu.log_answer(rid, sid, chars=160)
    lu.log_sources(rid, sid, [])

    text = log_path.read_text(encoding="utf-8")
    assert "abstained=yes" in text
    assert "best=0.519" in text
    assert "sources count=0" in text


def test_service_and_memory_lines(log_path):
    lu.log_service("start", vector_db="loaded", llm="loaded", reranker="on")
    lu.log_memory("req0001", "sess-5", "read ok", turns=2)
    lu.log_memory("req0001", "sess-5", "write failed", level=logging.WARNING, error="Timeout")

    lines = _lines(log_path)
    assert "service start" in lines[0]
    assert "vector_db=loaded" in lines[0]
    assert "memory read ok turns=2" in lines[1]
    assert "WARNING" in lines[2]
    assert "memory write failed" in lines[2]
    for line in lines:
        assert LINE_RE.match(line), line


def test_error_line_carries_traceback(log_path):
    traceback_text = 'Traceback (most recent call last):\n  File "x.py", line 1\nValueError: boom'

    lu.log_error("rid00001", "sess-6", "ValueError: boom", traceback_text)

    lines = _lines(log_path)
    assert "error ValueError: boom" in lines[0]
    assert "ValueError: boom" in lines[-1]
    assert LINE_RE.match(lines[0])
