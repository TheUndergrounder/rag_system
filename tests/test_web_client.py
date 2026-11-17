"""Tests for the LAN web client (``local_site/web_app.py``).

Two things are pinned here:

* the client to the local RAG API must ignore the Windows system proxy
  (Clash/VPN), otherwise a loopback request returns ``503`` with an empty body;
* the documents referenced by an answer must be turned into download links.
"""

import asyncio
import os
import tempfile
from pathlib import Path

import pytest

# Keep the test accounts and conversations out of local_site/app_data.
os.environ.setdefault("APP_DB_PATH", str(Path(tempfile.mkdtemp()) / "app.db"))

httpx = pytest.importorskip("httpx")
pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

from fastapi.testclient import TestClient  # noqa: E402

from local_site import web_app  # noqa: E402


# --- proxy handling ----------------------------------------------------------


def test_api_client_ignores_system_proxy(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:10809")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:10809")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:10809")

    client = web_app._api_client()
    try:
        # httpx stores the flag and builds proxy mounts from the environment.
        assert getattr(client, "_trust_env", False) is False
        assert not getattr(client, "_mounts", {})
    finally:
        asyncio.run(client.aclose())


def test_api_client_has_generous_timeout():
    client = web_app._api_client()
    try:
        assert client.timeout.read == 600.0
    finally:
        asyncio.run(client.aclose())


# --- error formatting --------------------------------------------------------


def test_format_api_error_uses_detail_field():
    request = httpx.Request("POST", "http://127.0.0.1:8000/query")
    response = httpx.Response(
        500, json={"detail": "Query processing error: boom"}, request=request
    )

    text = web_app._format_api_error(response)

    assert "500" in text
    assert "boom" in text


def test_format_api_error_explains_empty_503():
    request = httpx.Request("POST", "http://127.0.0.1:8000/query")
    response = httpx.Response(503, content=b"", request=request)

    text = web_app._format_api_error(response)

    assert "503" in text
    assert "empty response" in text
    assert "proxy" in text.lower()


# --- sources -> downloadable files ------------------------------------------


def test_files_from_sources_deduplicates_and_splits_multi_source():
    sources = [
        {"source": "01_book.md", "heading": "Deadlines"},
        {"source": "01_book.md", "heading": "Fees"},
        {"source": "01_book.md / 03_scholarship.md", "heading": "Scholarships"},
        {"source": "unknown", "heading": ""},
        {"source": "", "heading": ""},
    ]

    files = web_app._files_from_sources(sources)

    assert [f.filename for f in files] == [
        "01_book.md",
        "03_scholarship.md",
    ]
    assert files[0].heading == "Deadlines"
    assert files[0].download_url == "/api/download/01_book.md"


def test_files_from_sources_handles_none():
    assert web_app._files_from_sources(None) == []
    assert web_app._files_from_sources([]) == []


# --- endpoints ---------------------------------------------------------------


class _FakeAsyncClient:
    """Minimal stand-in for ``httpx.AsyncClient`` used by the ask endpoint."""

    def __init__(self, response):
        self._response = response
        self.posted_json = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    async def post(self, url, json=None, **kwargs):
        self.posted_json = json
        return self._response


def test_ask_returns_answer_and_documents(monkeypatch):
    api_payload = {
        "query": "What are the deadlines?",
        "intent": "ADMISSION",
        "answer": "The deadline is 30 June [1].",
        "sources": [
            {"source": "01_Undergraduate_Admission_Book_2026.md", "heading": "Deadlines", "score": 0.9},
            {"source": "03_BIT_International_Student_Scholarship_New_Student.md", "heading": "Scholarship", "score": 0.7},
        ],
    }
    fake = _FakeAsyncClient(httpx.Response(200, json=api_payload))
    monkeypatch.setattr(web_app, "_api_client", lambda timeout=600.0: fake)

    client = TestClient(web_app.app)
    res = client.post(
        "/api/ask", json={"query": "What are the deadlines?", "session_id": "s1"}
    )

    assert res.status_code == 200
    body = res.json()
    assert body["answer"] == "The deadline is 30 June [1]."
    assert body["error"] is False
    assert [f["filename"] for f in body["files"]] == [
        "01_Undergraduate_Admission_Book_2026.md",
        "03_BIT_International_Student_Scholarship_New_Student.md",
    ]
    assert all(f["download_url"].startswith("/api/download/") for f in body["files"])
    # The web client owns the conversation: it sends its id and the history so
    # far (empty for the first question) and always asks for the trace (admin log).
    assert fake.posted_json["query"] == "What are the deadlines?"
    assert fake.posted_json["session_id"] == body["conversation_id"]
    assert fake.posted_json["history"] == []
    assert fake.posted_json["include_trace"] is True
    assert body["files"][0]["view_url"].startswith("/view?doc=01_Undergraduate_Admission_Book_2026.md")


def test_ask_marks_api_failure_as_error(monkeypatch):
    fake = _FakeAsyncClient(
        httpx.Response(500, json={"detail": "Query processing error: boom"})
    )
    monkeypatch.setattr(web_app, "_api_client", lambda timeout=600.0: fake)

    client = TestClient(web_app.app)
    body = client.post("/api/ask", json={"query": "hi"}).json()

    assert body["error"] is True
    assert "boom" in body["answer"]
    assert body["files"] == []


def test_download_rejects_path_traversal():
    client = TestClient(web_app.app)
    res = client.get("/api/download/bad..name")
    assert res.status_code == 400


def test_download_serves_a_local_document():
    if not web_app.DOCS_DIR.is_dir():
        pytest.skip("data/ directory is absent")
    documents = sorted(p for p in web_app.DOCS_DIR.iterdir() if p.is_file())
    if not documents:
        pytest.skip("no documents in data/")

    client = TestClient(web_app.app)
    res = client.get(f"/api/download/{documents[0].name}")

    assert res.status_code == 200
    assert "attachment" in res.headers["content-disposition"]


# --- new UI support ---------------------------------------------------------


def test_ask_forwards_mode_and_trace_and_returns_details(monkeypatch):
    api_payload = {
        "query": "q", "intent": "ADMISSION", "answer": "A [1].", "mode": "graph",
        "sources": [{"source": "01_book.md", "heading": "Fees", "score": 0.9}],
        "timings": {"retrieve_ms": 10.0, "total_ms": 20.0},
        "trace": {"candidates": [], "ranked": [], "selected": []},
    }
    fake = _FakeAsyncClient(httpx.Response(200, json=api_payload))
    monkeypatch.setattr(web_app, "_api_client", lambda timeout=600.0: fake)

    body = TestClient(web_app.app).post(
        "/api/ask", json={"query": "q", "session_id": "s", "retrieval_mode": "graph", "include_trace": True}
    ).json()

    assert fake.posted_json["retrieval_mode"] == "graph"
    assert fake.posted_json["include_trace"] is True
    assert body["mode"] == "graph"
    assert body["timings"]["total_ms"] == 20.0
    assert body["sources"][0]["score"] == 0.9
    assert body["trace"] == {"candidates": [], "ranked": [], "selected": []}


def test_download_refuses_benchmark_json():
    res = TestClient(web_app.app).get("/api/download/admissions_benchmark_v1.json")
    assert res.status_code == 404


def test_latest_evaluation_reads_newest_summary(tmp_path):
    assert web_app.latest_evaluation(tmp_path) == {"available": False}
    run = tmp_path / "admissions_benchmark_v1_20261116_1200"
    run.mkdir()
    (run / "summary.csv").write_text("mode,cases,median_seconds\nbaseline,50,31.0\n", encoding="utf-8")
    result = web_app.latest_evaluation(tmp_path)
    assert result["available"] is True
    assert result["run"] == run.name
    assert result["rows"] == [{"mode": "baseline", "cases": "50", "median_seconds": "31.0"}]


def test_index_page_is_served():
    res = TestClient(web_app.app).get("/")
    assert res.status_code == 200
    assert "BIT Admissions Assistant" in res.text
