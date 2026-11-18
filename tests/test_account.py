"""Email sign-in, the account page and password reset by email."""
import re

import pytest

pytest.importorskip("httpx")
pytest.importorskip("fastapi")

from tests.test_web_accounts import FakeAPI, new_client  # noqa: E402
from local_site import mailer, web_app  # noqa: E402
from local_site.app_db import AppDB  # noqa: E402


@pytest.fixture
def app_db(monkeypatch, tmp_path):
    monkeypatch.setattr(web_app, "_api_client", FakeAPI())
    store = AppDB(tmp_path / "app.db")
    store.ensure_admin(web_app.ADMIN_USERNAME, web_app.ADMIN_PASSWORD)
    monkeypatch.setattr(web_app, "db", store)
    web_app._failed_logins.clear()
    web_app._reset_requests.clear()
    monkeypatch.delenv("SMTP_HOST", raising=False)
    yield store
    store.close()


def signed_up(email="anna@example.com", password="secret123", name="Anna"):
    client = new_client()
    assert client.post("/api/auth/register", json={"email": email, "password": password, "name": name}).status_code == 200
    return client


def reset_link(store):
    body = store.outbox()[0]["body"]
    return re.search(r"reset=([\w-]+)", body).group(1)


def test_forgot_password_without_an_email_server_keeps_the_mail_in_the_outbox(app_db):
    signed_up()
    res = new_client().post("/api/auth/forgot", json={"email": "anna@example.com"}).json()
    assert "If an account with this email exists" in res["message"]
    mail = app_db.outbox()[0]
    assert mail["to_addr"] == "anna@example.com" and mail["status"] == "not_sent" and "/login?reset=" in mail["body"]
    # Unknown addresses get the same answer and no email.
    assert new_client().post("/api/auth/forgot", json={"email": "nobody@example.com"}).json()["ok"]
    assert len(app_db.outbox()) == 1


def test_reset_link_sets_a_new_password_once(app_db):
    old_device = signed_up()
    new_client().post("/api/auth/forgot", json={"email": "anna@example.com"})
    token = reset_link(app_db)
    browser = new_client()
    assert browser.get(f"/api/auth/reset/{token}").json()["email"] == "anna@example.com"
    assert browser.post("/api/auth/reset", json={"token": token, "password": "brandnew1"}).status_code == 200
    assert browser.get("/api/me").json()["user"]["email"] == "anna@example.com"  # signed in right away
    assert old_device.get("/api/me").json()["user"] is None                      # other devices signed out
    assert browser.post("/api/auth/reset", json={"token": token, "password": "again123"}).status_code == 400
    assert new_client().post("/api/auth/login", json={"email": "anna@example.com", "password": "brandnew1"}).status_code == 200


def test_reset_emails_are_sent_through_smtp_when_configured(app_db, monkeypatch):
    sent = []
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("MAIL_FROM", "assistant@example.com")
    monkeypatch.setattr(mailer, "send", lambda to, subject, text, html=None: sent.append((to, subject, text)))
    signed_up()
    new_client().post("/api/auth/forgot", json={"email": "anna@example.com"})
    assert sent and sent[0][0] == "anna@example.com" and "reset" in sent[0][1].lower()
    assert app_db.outbox()[0]["status"] == "sent"


def test_account_page_changes(app_db):
    client = signed_up()
    assert client.get("/api/account").json()["name"] == "Anna"
    assert client.patch("/api/account", json={"name": "Anna K."}).json()["name"] == "Anna K."
    assert client.post("/api/account/email", json={"email": "anna.k@example.com", "password": "wrong"}).status_code == 400
    assert client.post("/api/account/email", json={"email": "anna.k@example.com", "password": "secret123"}).json()["email"] == "anna.k@example.com"
    assert client.post("/api/account/password", json={"current": "secret123", "new": "evenbetter1"}).status_code == 200
    assert client.get("/api/me").json()["user"]["name"] == "Anna K."  # this device stays signed in
    assert new_client().post("/api/auth/login", json={"email": "anna.k@example.com", "password": "evenbetter1"}).status_code == 200
    assert client.post("/api/account/delete", json={"password": "evenbetter1"}).status_code == 200
    assert new_client().post("/api/auth/login", json={"email": "anna.k@example.com", "password": "evenbetter1"}).status_code == 401


def test_account_needs_sign_in_and_admin_can_make_reset_links(app_db):
    assert new_client().get("/api/account").status_code == 401
    assert new_client().get("/account", follow_redirects=False).status_code == 303
    signed_up()
    admin = new_client()
    admin.post("/api/auth/login", json={"email": "admin", "password": web_app.ADMIN_PASSWORD})
    user = next(u for u in admin.get("/api/admin/users").json()["users"] if u["email"] == "anna@example.com")
    link = admin.post(f"/api/admin/users/{user['id']}/reset-link").json()["link"]
    assert "/login?reset=" in link
    assert admin.get("/api/admin/outbox").json()["configured"] is False
