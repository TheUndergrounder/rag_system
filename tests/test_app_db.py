"""Accounts, conversations, guest expiry, escalations and statistics (SQLite)."""
import time

import pytest

from local_site import app_db
from local_site.app_db import AppDB, ValidationError


@pytest.fixture
def db(tmp_path):
    store = AppDB(tmp_path / "app.db")
    yield store
    store.close()


def answer(text="The fee is **CNY 600** [1].", **extra):
    return {"answer": text, "intent": "ADMISSION", "mode": "baseline",
            "sources": [{"source": "01_book.md", "score": 0.9}], "timings": {"total_ms": 1200.0}, **extra}


def test_passwords_are_hashed_and_checked(db):
    user = db.create_user("anna@example.com", "secret123", "Anna")
    stored = db._conn.execute("SELECT password_hash FROM users WHERE id = ?", (user["id"],)).fetchone()[0]
    assert "secret123" not in stored
    signed_in = db.authenticate("anna@example.com", "secret123")
    assert signed_in["email"] == "anna@example.com" and signed_in["name"] == "Anna"
    assert db.authenticate("ANNA@example.com", "secret123") is not None  # emails ignore case
    assert db.authenticate("anna@example.com", "wrong") is None


def test_registration_rules(db):
    db.create_user("anna@example.com", "secret123")
    with pytest.raises(ValidationError):
        db.create_user("Anna@Example.com", "another1")
    with pytest.raises(ValidationError):
        db.create_user("not-an-email", "secret123")
    with pytest.raises(ValidationError):
        db.create_user("bob@example.com", "123")
    with pytest.raises(ValidationError):
        db.create_user("bob@example.com", "secret123", "<script>")
    assert db.create_user("bob@example.com", "secret123")["name"] == "bob"  # name defaults to the email's first part


def test_admin_account_and_login_tokens(db):
    db.ensure_admin("admin", "hesloheslo")
    admin = db.authenticate("admin", "hesloheslo")
    assert admin["role"] == "admin"
    token = db.create_login(admin["id"])
    assert db.user_for_token(token)["username"] == "admin"
    db.logout(token)
    assert db.user_for_token(token) is None
    db.ensure_admin("admin", "newpassword")  # the configured password always wins
    assert db.authenticate("admin", "newpassword")


def test_conversation_title_history_and_claiming(db):
    cid = db.create_conversation("guest:abc")
    db.add_message(cid, "user", "How much is the application fee for undergraduates?")
    db.add_message(cid, "assistant", "CNY 600 [1].")
    assert db.list_conversations("guest:abc")[0]["title"].startswith("How much is the application fee")
    assert [m["role"] for m in db.history(cid)] == ["user", "assistant"]
    user = db.create_user("anna@example.com", "secret123")
    assert db.claim_guest("guest:abc", user["id"]) == 1
    assert db.list_conversations("guest:abc") == []
    assert len(db.list_conversations(f"user:{user['id']}")) == 1


def test_guest_conversations_expire_but_accounts_keep_theirs(db):
    now = time.time()
    closed = db.create_conversation("guest:closed")
    idle = db.create_conversation("guest:idle")
    fresh = db.create_conversation("guest:fresh")
    saved = db.create_conversation("user:1")
    db._conn.execute("UPDATE conversations SET last_seen = ? WHERE id = ?", (now - 31 * 60, closed))
    db._conn.execute("UPDATE conversations SET last_seen = ?, last_activity = ? WHERE id = ?",
                     (now, now - 4 * 3600 - 60, idle))
    db._conn.execute("UPDATE conversations SET last_seen = ?, last_activity = ? WHERE id IN (?, ?)",
                     (now - 3 * 3600, now - 5 * 3600, saved, saved))
    assert db.cleanup_guests(now) == 2
    remaining = {r[0] for r in db._conn.execute("SELECT id FROM conversations")}
    assert remaining == {fresh, saved}


def test_heartbeat_keeps_an_open_guest_page_alive(db):
    now = time.time()
    cid = db.create_conversation("guest:g")
    db._conn.execute("UPDATE conversations SET last_seen = ? WHERE id = ?", (now - 29 * 60, cid))
    db.touch_guest("guest:g")
    assert db.cleanup_guests(now + 10 * 60) == 0


def test_query_log_survives_guest_deletion(db):
    cid = db.create_conversation("guest:g")
    log_id = db.log_query(question="fee?", response=answer(), conversation_id=cid)
    db.delete_conversation(cid, "guest:g")
    assert db.query(log_id)["question"] == "fee?"
    assert db.query(log_id)["conversation_id"] is None


def test_escalation_reply_reaches_the_conversation(db):
    cid = db.create_conversation("user:7")
    db.add_message(cid, "user", "Zhuhai dorm fee?")
    log_id = db.log_query(question="Zhuhai dorm fee?", response=answer("I couldn't find this.", refused=True),
                          asker="user", conversation_id=cid)
    eid = db.escalate(log_id, "not_in_documents")
    assert db.escalate(log_id, "not_in_documents") is None  # only once
    item = db.escalations()[0]
    assert item["reason_label"] == "Not in the documents" and item["status"] == "open"
    result = db.update_escalation(eid, reply="The Zhuhai campus office can tell you: ...")
    assert result["delivered"] is True
    assert db.escalations()[0]["status"] == "resolved"
    assert db.messages(cid)[-1]["role"] == "staff"
    assert db.staff_updates("user:7")[0]["conversation_id"] == cid


def test_feedback_and_overview(db):
    first = db.log_query(question="a", response=answer())
    db.log_query(question="b", response=answer("not found", refused=True))
    db.log_query(question="hi", response={"answer": "Hello!", "intent": "SMALLTALK"})
    db.rate(first, -1, "wrong year")
    stats = db.overview()
    assert stats["questions"] == 3
    assert stats["refusal_rate"] == 0.5
    assert stats["unhelpful"] == 1
    assert stats["modes"]["baseline"]["questions"] == 2
    assert stats["documents"][0] == {"source": "01_book.md", "citations": 2}
    assert db.queries(outcome="unhelpful")["rows"][0]["question"] == "a"


def test_admin_channel_is_not_counted_as_applicant_traffic(db):
    db.log_query(question="compare", response=answer(), channel="admin")
    assert db.overview()["questions"] == 0
    assert db.queries(channel="admin")["total"] == 1


def test_policy_defaults():
    assert app_db.GUEST_CLOSED_SECONDS == 30 * 60
    assert app_db.GUEST_IDLE_SECONDS == 4 * 3600
