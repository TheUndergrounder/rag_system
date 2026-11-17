"""Web client side of the improvements: stored answer details, filters and teaching the assistant."""
import pytest

httpx = pytest.importorskip("httpx")
pytest.importorskip("fastapi")

from tests.test_web_accounts import FakeAPI, new_client  # noqa: E402
from local_site import web_app  # noqa: E402
from local_site.app_db import AppDB  # noqa: E402


class KnowledgeAPI(FakeAPI):
    def __init__(self):
        super().__init__()
        self.staff = []

    async def request(self, method, url, json=None, **kwargs):
        self.sent.append((method + " " + url, json))
        if method == "POST":
            item = {"id": len(self.staff) + 1, **json}
            self.staff.append(item)
            return httpx.Response(200, json=item)
        if method == "GET":
            return httpx.Response(200, json={"answers": self.staff})
        if method == "DELETE":
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(200, json=json)


@pytest.fixture
def api(monkeypatch, tmp_path):
    fake = KnowledgeAPI()
    monkeypatch.setattr(web_app, "_api_client", fake)
    store = AppDB(tmp_path / "app.db")
    store.ensure_admin(web_app.ADMIN_USERNAME, web_app.ADMIN_PASSWORD)
    monkeypatch.setattr(web_app, "db", store)
    web_app._failed_logins.clear()
    yield fake
    store.close()


def admin_client():
    client = new_client()
    client.post("/api/auth/login", json={"username": web_app.ADMIN_USERNAME, "password": web_app.ADMIN_PASSWORD})
    return client


def test_answer_details_are_kept_with_the_message_and_the_log(api):
    api.reply = dict(api.reply, fact_check={"checked": 2, "supported": 1, "weak": 0, "removed": 1, "unsupported": 1,
                                            "statements": []},
                     conflicts=[{"topic": "application fee", "values": [], "preferred": "a.md"}],
                     profile=[{"slot": "category", "label": "Exchange study"}], cached=None)
    client = new_client()
    res = client.post("/api/ask", json={"query": "How much is the exchange application fee?"}).json()
    assert res["fact_check"]["removed"] == 1 and res["message"]["meta"]["conflicts"][0]["topic"] == "application fee"
    conv = client.get(f"/api/conversations/{res['conversation_id']}").json()
    assert conv["messages"][-1]["meta"]["profile"][0]["label"] == "Exchange study"
    admin = admin_client()
    rows = admin.get("/api/admin/queries?outcome=fact_removed").json()["rows"]
    assert len(rows) == 1 and rows[0]["flags"]["removed"] == 1 and rows[0]["flags"]["conflict"]
    assert admin.get("/api/admin/queries?outcome=clarify").json()["total"] == 0
    detail = admin.get(f"/api/admin/queries/{rows[0]['id']}").json()
    assert detail["fact_check"]["checked"] == 2
    overview = admin.get("/api/admin/overview").json()
    assert overview["improvements"]["removed"] == 1 and overview["improvements"]["conflicts"] == 1


def test_clarifying_question_is_not_sent_to_the_inbox(api):
    api.reply = dict(api.reply, answer="Happy to help! Which of these describes you?", sources=[],
                     clarify={"slot": "category", "options": [{"label": "Exchange", "value": "I'm an exchange student."}]})
    res = new_client().post("/api/ask", json={"query": "What documents do I need?"}).json()
    assert res["clarify"]["slot"] == "category"
    admin = admin_client()
    assert admin.get("/api/admin/escalations").json()["items"] == []
    assert admin.get("/api/admin/queries?outcome=clarify").json()["total"] == 1


def test_admin_reply_can_teach_the_assistant(api):
    api.reply = dict(api.reply, refused=True, sources=[], answer="I couldn't find this.")
    client = new_client()
    client.post("/api/ask", json={"query": "Can I keep pets in the dormitory?"})
    admin = admin_client()
    item = admin.get("/api/admin/escalations").json()["items"][0]
    res = admin.patch(f"/api/admin/escalations/{item['id']}", json={
        "reply": "No, pets are not allowed.",
        "teach": {"question": "Can I keep pets in the dormitory?", "answer": "No, pets are not allowed in BIT dormitories."},
    }).json()
    assert res["delivered"] and res["staff_answer"]["id"] == 1
    method_url, payload = [s for s in api.sent if s[0].startswith("POST ")][-1]
    assert method_url.endswith("/knowledge/staff") and payload["escalation_id"] == item["id"]
    assert payload["author"] == web_app.ADMIN_USERNAME
    item = admin.get("/api/admin/escalations").json()["items"][0]
    assert item["staff_answer_id"] == 1 and item["status"] == "resolved"
    assert admin.get("/api/admin/knowledge").json()["answers"][0]["question"].startswith("Can I keep pets")
    assert admin.delete("/api/admin/knowledge/1").json() == {"ok": True}


def test_staff_sources_have_no_file_link(api):
    api.reply = dict(api.reply, sources=[{"source": "BIT admissions office", "heading": "Pets?", "content": "No.",
                                          "score": 0.9, "type": "staff", "date": "2026-11-17"}])
    res = new_client().post("/api/ask", json={"query": "Can I keep pets?"}).json()
    assert res["files"] == [] and res["sources"][0]["type"] == "staff"


def test_admin_tests_can_switch_improvements_off(api):
    admin_client().post("/api/admin/ask", json={"query": "fee?", "features": {"fact_check": False}})
    assert api.sent[-1][1]["features"] == {"fact_check": False}


def test_knowledge_needs_admin(api):
    assert new_client().get("/api/admin/knowledge").status_code in (401, 403)
