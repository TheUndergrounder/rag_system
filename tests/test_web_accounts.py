"""Accounts, saved conversations, escalations and the admin console (web client).

The RAG API is replaced by a fake, so no model is needed.
"""
import os
import tempfile
from pathlib import Path

import pytest

httpx = pytest.importorskip("httpx")
pytest.importorskip("fastapi")

os.environ.setdefault("APP_DB_PATH", str(Path(tempfile.mkdtemp()) / "app.db"))

from fastapi.testclient import TestClient  # noqa: E402

from local_site import web_app  # noqa: E402
from local_site.app_db import AppDB  # noqa: E402


class FakeAPI:
    """Answers like the RAG API and remembers what it was sent."""

    def __init__(self):
        self.sent = []
        self.reply = {"intent": "ADMISSION", "mode": "baseline", "answer": "The fee is **CNY 600** [1].",
                      "sources": [{"source": "01_Undergraduate_Admission_Book_2026.md", "heading": "Fees",
                                   "content": "| Application fee | CNY 600 |", "score": 0.91}],
                      "timings": {"total_ms": 900.0}, "refused": False, "handoff": False,
                      "trace": {"search_question": "fee", "candidates": [], "ranked": [], "selected": []}}

    def __call__(self, timeout=600.0):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url, json=None, **kwargs):
        self.sent.append((url, json))
        if url.endswith("/debug/retrieve"):
            return httpx.Response(200, json={"passages": [{"source": "a.md", "score": 0.5}], "threshold": 0.08})
        return httpx.Response(200, json=dict(self.reply, query=json["query"]))

    async def get(self, url, **kwargs):
        return httpx.Response(200, json={"status": "ok", "db_loaded": True, "llm_loaded": True})


@pytest.fixture
def api(monkeypatch, tmp_path):
    fake = FakeAPI()
    monkeypatch.setattr(web_app, "_api_client", fake)
    store = AppDB(tmp_path / "app.db")
    store.ensure_admin(web_app.ADMIN_USERNAME, web_app.ADMIN_PASSWORD)
    monkeypatch.setattr(web_app, "db", store)
    web_app._failed_logins.clear()
    yield fake
    store.close()


def new_client():
    return TestClient(web_app.app)


def test_guest_conversation_continues_with_history(api):
    client = new_client()
    me = client.get("/api/me").json()
    assert me["user"] is None and me["policy"] == {"closed_minutes": 30, "idle_hours": 4}
    first = client.post("/api/ask", json={"query": "How much is the application fee?"}).json()
    cid = first["conversation_id"]
    client.post("/api/ask", json={"query": "And for exchange students?", "conversation_id": cid})
    history = api.sent[-1][1]["history"]
    assert [m["role"] for m in history] == ["user", "assistant"]
    assert history[0]["content"] == "How much is the application fee?"
    convs = client.get("/api/conversations").json()["conversations"]
    assert convs[0]["questions"] == 2 and convs[0]["title"].startswith("How much is the application fee")


def test_guests_cannot_see_each_other(api):
    alice, bob = new_client(), new_client()
    cid = alice.post("/api/ask", json={"query": "fee?"}).json()["conversation_id"]
    assert bob.get(f"/api/conversations/{cid}").status_code == 404
    # Bob asking with Alice's id starts his own conversation instead.
    assert bob.post("/api/ask", json={"query": "x", "conversation_id": cid}).json()["conversation_id"] != cid


def test_signing_up_keeps_the_guest_conversation(api):
    client = new_client()
    cid = client.post("/api/ask", json={"query": "fee?"}).json()["conversation_id"]
    res = client.post("/api/auth/register", json={"email": "anna@example.com", "password": "secret123", "name": "Anna"})
    assert res.status_code == 200 and res.json()["kept_conversations"] == 1
    assert client.get("/api/me").json()["user"]["name"] == "Anna"
    assert client.get(f"/api/conversations/{cid}").status_code == 200
    # A new browser signing in to the same account sees it too.
    other = new_client()
    assert other.post("/api/auth/login", json={"email": "anna@example.com", "password": "secret123"}).status_code == 200
    assert [c["id"] for c in other.get("/api/conversations").json()["conversations"]] == [cid]


def test_login_errors_and_reserved_admin_name(api):
    client = new_client()
    assert client.post("/api/auth/login", json={"username": "nobody", "password": "x"}).status_code == 401
    assert client.post("/api/auth/register", json={"email": "admin", "password": "secret123"}).status_code == 400


def test_admin_signs_in_through_the_login_page(api):
    client = new_client()
    assert client.get("/admin", follow_redirects=False).status_code == 303
    assert client.get("/api/admin/overview").status_code == 403
    res = client.post("/api/auth/login", json={"username": "admin", "password": "hesloheslo"}).json()
    assert res["redirect"] == "/admin"
    assert client.get("/admin").status_code == 200
    assert client.get("/api/admin/overview").status_code == 200


def test_normal_users_cannot_open_admin(api):
    client = new_client()
    client.post("/api/auth/register", json={"email": "anna@example.com", "password": "secret123"})
    assert client.get("/api/admin/escalations").status_code == 403


def admin_client():
    client = new_client()
    client.post("/api/auth/login", json={"username": "admin", "password": "hesloheslo"})
    return client


def test_refused_question_goes_to_the_inbox_and_the_reply_comes_back(api):
    api.reply = dict(api.reply, answer="I'm sorry, I couldn't find this ...", sources=[], refused=True)
    user = new_client()
    user.post("/api/auth/register", json={"email": "anna@example.com", "password": "secret123"})
    cid = user.post("/api/ask", json={"query": "Zhuhai dorm fee?"}).json()["conversation_id"]

    admin = admin_client()
    items = admin.get("/api/admin/escalations").json()["items"]
    assert items[0]["question"] == "Zhuhai dorm fee?" and items[0]["reason"] == "not_in_documents"
    result = admin.patch(f"/api/admin/escalations/{items[0]['id']}",
                         json={"reply": "Please write to study_in_bitzh@bitzh.edu.cn."}).json()
    assert result["delivered"] is True

    beat = user.post("/api/heartbeat", json={"since_staff_id": 0}).json()
    assert beat["staff"][0]["conversation_id"] == cid
    messages = user.get(f"/api/conversations/{cid}").json()["messages"]
    assert messages[-1]["role"] == "staff"


def test_feedback_and_ask_a_person(api):
    client = new_client()
    message_id = client.post("/api/ask", json={"query": "fee?"}).json()["message"]["id"]
    assert client.post("/api/feedback", json={"message_id": message_id, "rating": -1, "comment": "old"}).status_code == 200
    assert client.post("/api/handoff", json={"message_id": message_id}).status_code == 200
    reasons = {i["reason"] for i in admin_client().get("/api/admin/escalations").json()["items"]}
    assert reasons == {"negative_feedback", "asked_for_human"}
    # Someone else cannot rate this message.
    assert new_client().post("/api/feedback", json={"message_id": message_id, "rating": 1}).status_code == 404


def test_admin_tools(api):
    new_client().post("/api/ask", json={"query": "fee?"})
    admin = admin_client()
    overview = admin.get("/api/admin/overview").json()
    assert overview["questions"] == 1
    log = admin.get("/api/admin/queries").json()
    assert log["total"] == 1
    detail = admin.get(f"/api/admin/queries/{log['rows'][0]['id']}").json()
    assert detail["trace"]["search_question"] == "fee"
    compare = admin.post("/api/admin/ask", json={"query": "fee?", "retrieval_mode": "llm_only"}).json()
    assert compare["answer"] and api.sent[-1][1]["history"] == []
    assert admin.get("/api/admin/overview").json()["questions"] == 1  # admin tests are not counted
    assert admin.post("/api/admin/retrieve", json={"query": "fee?"}).json()["passages"][0]["score"] == 0.5
    assert "admissions_benchmark_v1" in {b["name"] for b in admin.get("/api/admin/benchmarks").json()["benchmarks"]}
    assert admin.get("/api/admin/benchmarks/admissions_benchmark_v1").json()["cases"]
    assert admin.get("/api/admin/benchmarks/..%2F..%2Freadme").status_code == 404
    assert "question" in admin.get("/api/admin/export.csv").text
    assert admin.get("/api/admin/users").json()["users"][0]["username"] == "admin"


def test_document_viewer_and_inline_open(api):
    client = new_client()
    doc = client.get("/api/doc/11_Exchange_Fact_Sheet.md").json()
    assert doc["kind"] == "markdown" and "Fall semester" in doc["text"]
    assert client.get("/api/doc/admissions_benchmark_v1.json").status_code == 404
    res = client.get("/api/download/11_Exchange_Fact_Sheet.md?inline=1")
    assert res.headers["content-disposition"].startswith("inline")
    assert client.get("/view").status_code == 200
