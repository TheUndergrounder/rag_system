"""Web client for the RAG service (port 8080).

What applicants see:
    /        chat page; guests are warned that their conversation is deleted
             30 minutes after closing the page or after 4 hours without a
             question; signed-in users keep their conversations
    /login   sign in or create an account (the admin signs in here too)
    /view    read a source document in the browser, opened at the cited section

What the admin sees:
    /admin   overview, "needs a human" inbox, question log, method comparison,
             retrieval inspector, benchmark runner, documents, users, system

The pages are plain HTML/JS files in ``static/`` (no CDN, no web fonts), so
they also work on a campus network without internet access. Questions are
forwarded to the RAG API (port 8000). Accounts, conversations and the query
log are stored in SQLite (see ``app_db.py``).

The admin account is created from ADMIN_USERNAME / ADMIN_PASSWORD
(default: admin / hesloheslo). Change the password in .env before any real use.
"""
from __future__ import annotations

import asyncio
import csv
import glob
import io
import json
import mimetypes
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Literal, Optional
from urllib.parse import quote

import httpx
import uvicorn
from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import sys as _sys
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in _sys.path:  # "python local_site/web_app.py": make the project packages importable
    _sys.path.insert(0, _ROOT)

try:  # works both as "python local_site/web_app.py" and "from local_site import web_app"
    from local_site.app_db import (
        AppDB, ESCALATION_REASONS, EXTRA_FIELDS, RESET_MINUTES, GUEST_CLOSED_SECONDS, GUEST_IDLE_SECONDS, ValidationError,
    )
    from local_site import jobs, mailer
    from src import grading
except ImportError:  # pragma: no cover
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from local_site.app_db import (  # type: ignore
        AppDB, ESCALATION_REASONS, EXTRA_FIELDS, RESET_MINUTES, GUEST_CLOSED_SECONDS, GUEST_IDLE_SECONDS, ValidationError,
    )
    from local_site import jobs, mailer  # type: ignore
    from src import grading  # type: ignore

# --- Configuration -----------------------------------------------------------

RAG_API_BASE = os.getenv("RAG_API_BASE", "http://127.0.0.1:8000").rstrip("/")
RAG_API_URL = f"{RAG_API_BASE}/query"
RAG_HEALTH_URL = f"{RAG_API_BASE}/health"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = Path(os.getenv("DATA_DIR", str(PROJECT_ROOT / "data"))).resolve()
QUESTIONS_DIR = PROJECT_ROOT / "data" / "questions"
RESULTS_DIR = PROJECT_ROOT / "results"
STATIC_DIR = Path(__file__).resolve().parent / "static"
# Only source documents are served (never the benchmark or graph JSON files).
DOC_EXTENSIONS = (".docx", ".md", ".txt", ".pdf")

ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "hesloheslo")
AUTH_COOKIE = "rag_auth"
GUEST_COOKIE = "rag_guest"
HISTORY_LIMIT = int(os.getenv("REDIS_HISTORY_LIMIT", 20))
CLEANUP_SECONDS = 300
MODES = ("baseline", "rewrite", "hyde", "agentic", "graph", "llm_only")

db: AppDB | None = None


def store() -> AppDB:
    """The SQLite store, opened on first use (APP_DB_PATH changes its location)."""
    global db
    if db is None:
        db = AppDB()
        db.ensure_admin(ADMIN_USERNAME, ADMIN_PASSWORD)
    return db


async def _rag_query(payload: dict) -> dict:
    """One /query call for a test job. Raises when the API cannot be reached."""
    async with _api_client(timeout=1800.0) as client:
        res = await client.post(RAG_API_URL, json=payload)
    if res.status_code != 200:
        return {"error": _format_api_error(res), "answer": ""}
    return res.json()


runner = jobs.Runner(lambda: store(), lambda payload: _rag_query(payload))


@asynccontextmanager
async def lifespan(app: FastAPI):
    store()
    resumed = store().recover_jobs()
    if resumed:
        print(f"Continuing {resumed} test(s) that were running before the restart.")
    tasks = [asyncio.create_task(_cleanup_loop()), asyncio.create_task(runner.worker())]
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()


async def _cleanup_loop():
    while True:
        try:
            removed = store().cleanup_guests()
            if removed:
                print(f"Deleted {removed} expired guest conversation(s).")
        except Exception as e:  # never stop the loop
            print(f"Guest cleanup failed: {e}")
        await asyncio.sleep(CLEANUP_SECONDS)


app = FastAPI(title="BIT Admissions Assistant - web client", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# --- Helpers kept from the first version -------------------------------------

def _api_client(timeout: float = 600.0) -> httpx.AsyncClient:
    """Async HTTP client for the local RAG API.

    ``trust_env=False`` is required: httpx reads the Windows system proxy
    (Clash / v2ray / VPN stores it in the registry) and would send even a
    request to ``127.0.0.1`` through that proxy, which answers ``503`` with an
    empty body. A local call must never use a proxy.
    """
    return httpx.AsyncClient(timeout=timeout, trust_env=False)


def _format_api_error(res: httpx.Response) -> str:
    """Human-readable text for a non-200 response from the RAG API."""
    detail = ""
    try:
        payload = res.json()
        if isinstance(payload, dict):
            detail = payload.get("detail") or ""
            if not isinstance(detail, str):
                detail = json.dumps(detail, ensure_ascii=False)
    except Exception:
        detail = ""

    text = (detail or res.text or "").strip()
    if not text:
        text = "empty response"
        if res.status_code == 503:
            text += (
                " - the request to the local API probably went through a system "
                "proxy (Clash/VPN). Restart the web client with the current code."
            )
    return f"RAG API returned error {res.status_code}: {text}"


class FileMeta(BaseModel):
    filename: str
    download_url: str
    view_url: str = ""
    heading: str = ""


def _files_from_sources(sources: Optional[List[dict]]) -> List[FileMeta]:
    """Turn the API ``sources`` list into open/download links for the UI.

    One chunk may be assembled from several files ("a.md / b.md"), so the
    ``source`` value is split on " / ". ``unknown`` and duplicates are dropped.
    """
    files: List[FileMeta] = []
    seen: set[str] = set()
    for source in sources or []:
        if source.get("type") == "staff":
            continue  # verified staff answers have no file
        raw = str(source.get("source") or "").strip()
        if not raw or raw == "unknown":
            continue
        heading = str(source.get("heading") or "").strip()
        for name in raw.split(" / "):
            name = name.strip()
            if not name or name == "unknown" or name in seen:
                continue
            seen.add(name)
            files.append(FileMeta(
                filename=name,
                download_url=f"/api/download/{quote(name)}",
                view_url=f"/view?doc={quote(name)}" + (f"&section={quote(heading)}" if heading else ""),
                heading=heading,
            ))
    return files


def _page(name: str) -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / name).read_text(encoding="utf-8"),
                        headers={"Cache-Control": "no-store"})


# --- Who is asking --------------------------------------------------------------

def current_user(request: Request) -> dict | None:
    return store().user_for_token(request.cookies.get(AUTH_COOKIE))


def owner_of(request: Request, response: Response | None = None) -> tuple[str, dict | None]:
    """'user:<id>' for a signed-in user, else 'guest:<random id from a cookie>'."""
    user = current_user(request)
    if user:
        return f"user:{user['id']}", user
    guest = request.cookies.get(GUEST_COOKIE)
    if not guest or len(guest) > 64:
        guest = os.urandom(12).hex()
        if response is not None:
            response.set_cookie(GUEST_COOKIE, guest, max_age=86400, httponly=True, samesite="lax")
    return f"guest:{guest}", None


def require_admin(request: Request) -> dict:
    user = current_user(request)
    if not user or user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Admin sign-in required")
    return user


def _set_login(response: Response, user_id: int) -> None:
    token = store().create_login(user_id)
    response.set_cookie(AUTH_COOKIE, token, max_age=30 * 86400, httponly=True, samesite="lax")


_failed_logins: dict[str, list[float]] = {}


def _too_many_attempts(key: str) -> bool:
    now = time.time()
    recent = [t for t in _failed_logins.get(key, []) if now - t < 600]
    _failed_logins[key] = recent
    return len(recent) >= 10


# --- Pages -----------------------------------------------------------------------

# Kept for backwards compatibility with code that imported it.
HTML_PAGE = (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
async def get_index():
    return _page("index.html")


@app.get("/login", response_class=HTMLResponse)
async def get_login():
    return _page("login.html")


@app.get("/admin", response_class=HTMLResponse)
async def get_admin(request: Request):
    user = current_user(request)
    if not user or user["role"] != "admin":
        return RedirectResponse("/login?next=admin", status_code=303)
    return _page("admin.html")


@app.get("/view", response_class=HTMLResponse)
async def get_viewer():
    return _page("view.html")


# --- Status ------------------------------------------------------------------------

@app.get("/api/health")
async def api_health():
    """Status of the RAG API, Redis and the retrieval settings."""
    try:
        async with _api_client(timeout=10.0) as client:
            res = await client.get(RAG_HEALTH_URL)
        if res.status_code != 200:
            return JSONResponse({"online": False, "error": f"API returned {res.status_code}"})
        payload = res.json()
        payload["online"] = True
        return JSONResponse(payload)
    except Exception as e:
        return JSONResponse({"online": False, "error": str(e)})


@app.get("/api/me")
async def api_me(request: Request, response: Response):
    owner, user = owner_of(request, response)
    return {
        "user": _user_json(user) if user else None,
        "policy": {"closed_minutes": GUEST_CLOSED_SECONDS // 60, "idle_hours": GUEST_IDLE_SECONDS / 3600},
    }


# --- Accounts ----------------------------------------------------------------------

class Credentials(BaseModel):
    email: Optional[str] = Field(None, max_length=120)
    username: Optional[str] = Field(None, max_length=120)   # older clients / the admin account
    password: str = Field(..., max_length=200)
    name: Optional[str] = Field(None, max_length=80)

    @property
    def login(self) -> str:
        return (self.email or self.username or "").strip()


def _user_json(user: dict) -> dict:
    return {"name": user["name"], "email": user.get("email"), "username": user["username"], "role": user["role"]}


@app.post("/api/auth/register")
async def api_register(body: Credentials, request: Request, response: Response):
    guest_owner, _ = owner_of(request)
    try:
        user = store().create_user(body.login, body.password, body.name or "",
                                   reserved=(ADMIN_USERNAME, "admin", "administrator"))
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))
    kept = store().claim_guest(guest_owner, user["id"]) if guest_owner.startswith("guest:") else 0
    _set_login(response, user["id"])
    return {"user": _user_json(user), "kept_conversations": kept, "redirect": "/"}


@app.post("/api/auth/login")
async def api_login(body: Credentials, request: Request, response: Response):
    key = request.client.host if request.client else "local"
    if _too_many_attempts(key):
        raise HTTPException(status_code=429, detail="Too many failed attempts. Please wait 10 minutes.")
    user = store().authenticate(body.login, body.password)
    if not user:
        _failed_logins.setdefault(key, []).append(time.time())
        raise HTTPException(status_code=401, detail="Wrong email or password.")
    guest_owner, _ = owner_of(request)
    kept = 0
    if user["role"] != "admin" and guest_owner.startswith("guest:"):
        kept = store().claim_guest(guest_owner, user["id"])
    _set_login(response, user["id"])
    return {"user": _user_json(user), "kept_conversations": kept,
            "redirect": "/admin" if user["role"] == "admin" else "/"}


@app.post("/api/auth/logout")
async def api_logout(request: Request, response: Response):
    store().logout(request.cookies.get(AUTH_COOKIE))
    response.delete_cookie(AUTH_COOKIE)
    return {"ok": True}


# --- Password reset by email ---------------------------------------------------------

_reset_requests: dict[str, list[float]] = {}


def _public_url(request: Request) -> str:
    """Base URL for links in emails: PUBLIC_URL, or the address the user opened the site with."""
    return (os.getenv("PUBLIC_URL") or str(request.base_url)).rstrip("/")


async def _deliver(to: str, subject: str, text: str, html: str | None, kind: str) -> str:
    """Send an email if SMTP is configured; always keep it in the outbox. Returns the status."""
    mail_id = store().queue_mail(to, subject, text, kind)
    if not mailer.configured():
        store().mark_mail(mail_id, "not_sent", "No email server configured (SMTP_HOST in .env).")
        print(f"[outbox] email to {to} not sent (no SMTP server configured):\n{text}\n", flush=True)
        return "not_sent"
    try:
        await asyncio.to_thread(mailer.send, to, subject, text, html)
        store().mark_mail(mail_id, "sent")
        return "sent"
    except Exception as e:
        store().mark_mail(mail_id, "failed", f"{type(e).__name__}: {e}")
        print(f"[outbox] sending to {to} failed: {e}", flush=True)
        return "failed"


class ForgotIn(BaseModel):
    email: str = Field(..., max_length=120)


@app.post("/api/auth/forgot")
async def api_forgot(body: ForgotIn, request: Request):
    """Email a reset link. The answer is the same whether or not the account exists."""
    key = request.client.host if request.client else "local"
    now = time.time()
    recent = [t for t in _reset_requests.get(key, []) if now - t < 3600]
    if len(recent) >= 10:
        raise HTTPException(status_code=429, detail="Too many requests. Please try again later.")
    _reset_requests[key] = recent + [now]
    created = store().create_reset(body.email)
    if created:
        user, token = created
        link = f"{_public_url(request)}/login?reset={token}"
        subject, text, html = mailer.reset_email(user["name"], link, RESET_MINUTES)
        await _deliver(user["email"], subject, text, html, "password_reset")
    return {"ok": True, "message": "If an account with this email exists, we sent a link to reset the password. "
                                   "Check your inbox and spam folder."}


class ResetIn(BaseModel):
    token: str = Field(..., max_length=200)
    password: str = Field(..., max_length=200)


@app.get("/api/auth/reset/{token}")
async def api_reset_check(token: str):
    user = store().check_reset(token)
    if not user:
        raise HTTPException(status_code=400, detail="This link has expired or was already used. Please ask for a new one.")
    return {"email": user["email"], "name": user["name"]}


@app.post("/api/auth/reset")
async def api_reset(body: ResetIn, response: Response):
    try:
        user = store().reset_password(body.token, body.password)
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _set_login(response, user["id"])
    return {"user": _user_json(user), "redirect": "/"}


# --- My account ------------------------------------------------------------------------

def require_user(request: Request) -> dict:
    user = current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Please sign in.")
    return user


@app.get("/account", response_class=HTMLResponse)
async def get_account(request: Request):
    if not current_user(request):
        return RedirectResponse("/login?next=account", status_code=303)
    return _page("account.html")


@app.get("/api/account")
async def api_account(user: dict = Depends(require_user)):
    return store().account(user["id"])


class NameIn(BaseModel):
    name: str = Field("", max_length=80)


class EmailIn(BaseModel):
    email: str = Field(..., max_length=120)
    password: str = Field(..., max_length=200)


class PasswordIn(BaseModel):
    current: str = Field(..., max_length=200)
    new: str = Field(..., max_length=200)


class ConfirmIn(BaseModel):
    password: str = Field(..., max_length=200)


def _account_call(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.patch("/api/account")
async def api_account_name(body: NameIn, user: dict = Depends(require_user)):
    return _user_json(_account_call(store().update_name, user["id"], body.name))


@app.post("/api/account/email")
async def api_account_email(body: EmailIn, user: dict = Depends(require_user)):
    return _user_json(_account_call(store().change_email, user["id"], body.email, body.password))


@app.post("/api/account/password")
async def api_account_password(body: PasswordIn, request: Request, user: dict = Depends(require_user)):
    _account_call(store().change_password, user["id"], body.current, body.new, request.cookies.get(AUTH_COOKIE))
    return {"ok": True}


@app.post("/api/account/logout-all")
async def api_account_logout_all(request: Request, user: dict = Depends(require_user)):
    return {"signed_out": store().logout_all(user["id"], request.cookies.get(AUTH_COOKIE))}


@app.post("/api/account/delete")
async def api_account_delete(body: ConfirmIn, response: Response, user: dict = Depends(require_user)):
    if user["role"] == "admin":
        raise HTTPException(status_code=400, detail="The admin account cannot be deleted.")
    _account_call(store().delete_account, user["id"], body.password)
    response.delete_cookie(AUTH_COOKIE)
    return {"ok": True}


# --- Conversations -----------------------------------------------------------------

@app.get("/api/conversations")
async def api_conversations(request: Request, response: Response):
    owner, _ = owner_of(request, response)
    return {"conversations": store().list_conversations(owner)}


@app.get("/api/conversations/{cid}")
async def api_conversation(cid: str, request: Request, response: Response):
    owner, _ = owner_of(request, response)
    conversation = store().get_conversation(cid, owner)
    if not conversation:
        raise HTTPException(status_code=404, detail="This conversation no longer exists.")
    return {"conversation": conversation, "messages": store().messages(cid)}


@app.delete("/api/conversations/{cid}")
async def api_delete_conversation(cid: str, request: Request):
    owner, _ = owner_of(request)
    if not store().delete_conversation(cid, owner):
        raise HTTPException(status_code=404, detail="This conversation no longer exists.")
    return {"ok": True}


class Heartbeat(BaseModel):
    since_staff_id: int = 0


@app.post("/api/heartbeat")
async def api_heartbeat(body: Heartbeat, request: Request, response: Response):
    """Sent every minute while a chat page is open."""
    owner, user = owner_of(request, response)
    if owner.startswith("guest:"):
        store().cleanup_guests()
        store().touch_guest(owner)
    return {
        "conversations": [c["id"] for c in store().list_conversations(owner)],
        "staff": store().staff_updates(owner, body.since_staff_id),
        "signed_in": user is not None,
    }


# --- Asking --------------------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    conversation_id: Optional[str] = None
    session_id: Optional[str] = None  # old clients
    retrieval_mode: Optional[Literal["baseline", "rewrite", "hyde", "agentic", "graph", "llm_only"]] = None
    include_trace: bool = False


async def _call_api(payload: dict) -> dict:
    """POST /query; returns the API answer or an error answer."""
    try:
        async with _api_client() as client:
            res = await client.post(RAG_API_URL, json=payload)
        if res.status_code == 200:
            data = res.json()
            data["answer"] = data.get("answer") or data.get("response") or data.get("result") or ""
            data["error"] = False
            return data
        return {"answer": _format_api_error(res), "error": True}
    except httpx.ConnectError:
        return {"answer": "Cannot connect to the RAG API on port 8000. Make sure run_api.py is running "
                          "(it needs about a minute to load the models).", "error": True}
    except Exception as e:
        return {"answer": f"Connection error: {e}", "error": True}


@app.post("/api/ask")
async def ask_rag(req: QueryRequest, request: Request, response: Response):
    owner, user = owner_of(request, response)
    cid = req.conversation_id or req.session_id
    if not cid or not store().get_conversation(cid, owner):
        cid = store().create_conversation(owner)
    history = store().history(cid, HISTORY_LIMIT)
    user_message_id = store().add_message(cid, "user", req.query)

    payload = {"query": req.query, "session_id": cid, "include_trace": True, "history": history}
    if req.retrieval_mode:
        payload["retrieval_mode"] = req.retrieval_mode
    data = await _call_api(payload)

    log_id = store().log_query(question=req.query, response=data, asker="user" if user else "guest",
                          conversation_id=cid)
    if not data.get("error"):
        if data.get("refused"):
            store().escalate(log_id, "not_in_documents")
        if data.get("handoff"):
            store().escalate(log_id, "asked_for_human")
    files = _files_from_sources(data.get("sources"))
    meta = {
        "intent": data.get("intent"), "mode": data.get("mode"), "refused": bool(data.get("refused")),
        "handoff": bool(data.get("handoff")), "error": bool(data.get("error")),
        "sources": data.get("sources") or [], "files": [f.model_dump() for f in files],
        "timings": data.get("timings"),
        **{key: data[key] for key in EXTRA_FIELDS if data.get(key)},
    }
    message_id = store().add_message(cid, "assistant", data["answer"], meta, log_id=log_id)
    conversation = store().get_conversation(cid, owner)
    return {
        "conversation_id": cid,
        "title": conversation["title"] if conversation else "",
        "user_message_id": user_message_id,
        "message": {"id": message_id, "role": "assistant", "content": data["answer"], "meta": meta, "rating": None},
        # Flat fields (first version of the page and the tests).
        "answer": data["answer"], "files": [f.model_dump() for f in files], "error": bool(data.get("error")),
        "intent": data.get("intent"), "mode": data.get("mode"), "sources": data.get("sources") or [],
        "timings": data.get("timings"), "refused": bool(data.get("refused")), "handoff": bool(data.get("handoff")),
        "trace": data.get("trace") if req.include_trace else None,
        **{key: data[key] for key in EXTRA_FIELDS if data.get(key)},
    }


class Feedback(BaseModel):
    message_id: int
    rating: Literal[1, -1]
    comment: Optional[str] = Field(None, max_length=1000)


@app.post("/api/feedback")
async def api_feedback(body: Feedback, request: Request):
    owner, _ = owner_of(request)
    found = store().message_owner_log(body.message_id, owner)
    if not found or not found["log_id"]:
        raise HTTPException(status_code=404, detail="Message not found")
    store().rate(found["log_id"], body.rating, body.comment)
    if body.rating == -1:
        store().escalate(found["log_id"], "negative_feedback")
    return {"ok": True}


class Handoff(BaseModel):
    message_id: int


@app.post("/api/handoff")
async def api_handoff(body: Handoff, request: Request):
    """The applicant pressed "Ask a person" under an answer."""
    owner, user = owner_of(request)
    found = store().message_owner_log(body.message_id, owner)
    if not found or not found["log_id"]:
        raise HTTPException(status_code=404, detail="Message not found")
    store().escalate(found["log_id"], "asked_for_human")
    return {"ok": True, "signed_in": user is not None}


# --- Documents ------------------------------------------------------------------------

def _find_local_document(filename: str) -> Path | None:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    if not filename.lower().endswith(DOC_EXTENSIONS):
        return None
    direct = (DOCS_DIR / filename).resolve()
    candidates = [direct] if direct.is_file() else sorted(DOCS_DIR.rglob(glob.escape(filename)))
    for match in candidates:
        resolved = match.resolve()
        if resolved.is_file() and resolved.is_relative_to(DOCS_DIR):
            return resolved
    return None


@app.get("/api/doc/{filename}")
async def api_doc(filename: str):
    """Text of a Markdown/text document for the in-browser viewer."""
    path = _find_local_document(filename)
    if path is None:
        raise HTTPException(status_code=404, detail=f"Document not found: {filename}")
    if path.suffix.lower() in (".md", ".txt"):
        return {"filename": path.name, "kind": "markdown" if path.suffix.lower() == ".md" else "text",
                "text": path.read_text(encoding="utf-8", errors="replace")}
    return {"filename": path.name, "kind": "file", "text": ""}


@app.get("/api/documents")
async def api_documents():
    """Documents in the vector index (proxied from the RAG API)."""
    try:
        async with _api_client(timeout=30.0) as client:
            res = await client.get(f"{RAG_API_BASE}/documents")
        if res.status_code == 200:
            return JSONResponse(res.json())
        return JSONResponse({"error": f"API returned {res.status_code}"}, status_code=502)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=502)


@app.get("/api/download/{filename}")
async def download_file(filename: str, inline: bool = False):
    """Serve a source document; ``?inline=1`` opens it in the browser (PDF, text)."""
    if not filename.lower().endswith(DOC_EXTENSIONS):
        if "/" in filename or "\\" in filename or ".." in filename:
            raise HTTPException(status_code=400, detail="Invalid filename")
        raise HTTPException(status_code=404, detail=f"Document not found: {filename}")
    local_path = _find_local_document(filename)
    disposition = "inline" if inline else "attachment"

    if local_path is not None:
        media_type = mimetypes.guess_type(local_path.name)[0] or "application/octet-stream"
        if local_path.suffix.lower() in (".md", ".txt"):
            media_type = "text/plain; charset=utf-8"
        return FileResponse(path=local_path, filename=local_path.name, media_type=media_type,
                            content_disposition_type=disposition)

    # The API may keep its documents elsewhere, so ask it as a fallback.
    try:
        async with _api_client(timeout=120.0) as client:
            res = await client.get(f"{RAG_API_BASE}/download/{quote(filename)}")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"RAG API unavailable: {e}")
    if res.status_code == 404:
        raise HTTPException(status_code=404, detail=f"Document not found: {filename}")
    if res.status_code != 200:
        raise HTTPException(status_code=502, detail=f"RAG API returned {res.status_code}")
    return Response(
        content=res.content,
        media_type=res.headers.get("content-type", "application/octet-stream"),
        headers={"Content-Disposition": f'{disposition}; filename="{filename}"'},
    )


# --- Evaluation results ------------------------------------------------------------------

def latest_evaluation(results_dir: Path = None) -> dict:
    """The newest summary.csv written by scripts/evaluate_benchmark.py."""
    results_dir = results_dir or RESULTS_DIR
    runs = sorted(results_dir.glob("*/summary.csv"), key=lambda p: p.stat().st_mtime) if results_dir.is_dir() else []
    if not runs:
        return {"available": False}
    latest = runs[-1]
    with latest.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    notes = ""
    summary_md = latest.with_name("summary.md")
    if summary_md.is_file():
        lines = [l for l in summary_md.read_text(encoding="utf-8").splitlines() if l and not l.startswith("|")]
        notes = " ".join(lines)
    return {"available": True, "run": latest.parent.name, "rows": rows, "notes": notes}


@app.get("/api/evaluation")
async def api_evaluation(admin: dict = Depends(require_admin)):
    try:
        return JSONResponse(latest_evaluation())
    except Exception as e:
        return JSONResponse({"available": False, "error": str(e)})


# --- Admin ---------------------------------------------------------------------------------

@app.get("/api/admin/overview")
async def admin_overview(admin: dict = Depends(require_admin)):
    return store().overview()


@app.get("/api/admin/escalations")
async def admin_escalations(status: str = "", admin: dict = Depends(require_admin)):
    return {"items": store().escalations(status), "reasons": ESCALATION_REASONS}


class Teach(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    answer: str = Field(..., min_length=1, max_length=4000)


class EscalationUpdate(BaseModel):
    status: Optional[Literal["open", "in_progress", "resolved", "dismissed"]] = None
    note: Optional[str] = Field(None, max_length=4000)
    reply: Optional[str] = Field(None, max_length=4000)
    teach: Optional[Teach] = None


@app.patch("/api/admin/escalations/{eid}")
async def admin_update_escalation(eid: int, body: EscalationUpdate, admin: dict = Depends(require_admin)):
    """Save status/note, deliver a reply, and optionally teach the assistant the answer."""
    try:
        result = store().update_escalation(eid, status=body.status, note=body.note, reply=body.reply)
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if body.teach:
        saved = await _knowledge_request("POST", "", {"question": body.teach.question, "answer": body.teach.answer,
                                                      "author": admin["username"], "escalation_id": eid})
        store().link_staff_answer(eid, saved["id"])
        result["staff_answer"] = saved
    return result


# --- Verified staff answers (stored by the RAG API) -------------------------------------

async def _knowledge_request(method: str, path: str, payload: Optional[dict] = None) -> dict:
    try:
        async with _api_client(timeout=60.0) as client:
            res = await client.request(method, f"{RAG_API_BASE}/knowledge/staff{path}", json=payload)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"RAG API unavailable: {e}")
    if res.status_code != 200:
        raise HTTPException(status_code=res.status_code if res.status_code < 500 else 502,
                            detail=_format_api_error(res))
    return res.json()


class StaffAnswerIn(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    answer: str = Field(..., min_length=1, max_length=4000)


class StaffAnswerUpdate(BaseModel):
    question: Optional[str] = Field(None, max_length=1000)
    answer: Optional[str] = Field(None, max_length=4000)
    active: Optional[bool] = None


@app.get("/api/admin/knowledge")
async def admin_knowledge(admin: dict = Depends(require_admin)):
    return await _knowledge_request("GET", "")


@app.post("/api/admin/knowledge")
async def admin_knowledge_add(body: StaffAnswerIn, admin: dict = Depends(require_admin)):
    return await _knowledge_request("POST", "", {**body.model_dump(), "author": admin["username"]})


@app.put("/api/admin/knowledge/{item_id}")
async def admin_knowledge_update(item_id: int, body: StaffAnswerUpdate, admin: dict = Depends(require_admin)):
    return await _knowledge_request("PUT", f"/{item_id}", body.model_dump())


@app.delete("/api/admin/knowledge/{item_id}")
async def admin_knowledge_delete(item_id: int, admin: dict = Depends(require_admin)):
    return await _knowledge_request("DELETE", f"/{item_id}")


@app.get("/api/admin/cache")
async def admin_cache(admin: dict = Depends(require_admin)):
    try:
        async with _api_client(timeout=30.0) as client:
            res = await client.get(f"{RAG_API_BASE}/cache")
        return res.json()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"RAG API unavailable: {e}")


@app.delete("/api/admin/cache")
async def admin_cache_clear(admin: dict = Depends(require_admin)):
    try:
        async with _api_client(timeout=30.0) as client:
            res = await client.delete(f"{RAG_API_BASE}/cache")
        return res.json()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"RAG API unavailable: {e}")


@app.get("/api/admin/queries")
async def admin_queries(search: str = "", mode: str = "", intent: str = "", outcome: str = "",
                        channel: str = "chat", limit: int = 50, offset: int = 0,
                        admin: dict = Depends(require_admin)):
    return store().queries(search=search, mode=mode, intent=intent, outcome=outcome, channel=channel,
                      limit=max(1, min(limit, 200)), offset=max(0, offset))


@app.get("/api/admin/queries/{log_id}")
async def admin_query(log_id: int, admin: dict = Depends(require_admin)):
    item = store().query(log_id)
    if not item:
        raise HTTPException(status_code=404, detail="Not found")
    return item


@app.get("/api/admin/export.csv")
async def admin_export(admin: dict = Depends(require_admin)):
    rows = store().export_rows()
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]) if rows else ["id"])
    writer.writeheader()
    writer.writerows(rows)
    return StreamingResponse(iter(["﻿" + buffer.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": 'attachment; filename="question_log.csv"'})


@app.get("/api/admin/conversations/{cid}")
async def admin_conversation(cid: str, admin: dict = Depends(require_admin)):
    return {"messages": store().messages(cid)}


@app.get("/api/admin/users")
async def admin_users(admin: dict = Depends(require_admin)):
    return {"users": store().list_users()}


@app.post("/api/admin/users/{user_id}/reset-link")
async def admin_reset_link(user_id: int, request: Request, send: bool = False, admin: dict = Depends(require_admin)):
    """A password reset link for an applicant (to pass on by hand, or to email when SMTP is set up)."""
    try:
        user, token = store().admin_reset_link(user_id)
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))
    link = f"{_public_url(request)}/login?reset={token}"
    status = None
    if send and user.get("email"):
        subject, text, html = mailer.reset_email(user["name"], link, RESET_MINUTES)
        status = await _deliver(user["email"], subject, text, html, "password_reset")
    return {"link": link, "minutes": RESET_MINUTES, "email": user.get("email"), "status": status}


@app.get("/api/admin/outbox")
async def admin_outbox(admin: dict = Depends(require_admin)):
    return {"configured": mailer.configured(), "sender": mailer.settings()["sender"], "emails": store().outbox()}


@app.delete("/api/admin/users/{user_id}")
async def admin_delete_user(user_id: int, admin: dict = Depends(require_admin)):
    try:
        store().delete_user(user_id)
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"ok": True}


class AdminAsk(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    retrieval_mode: Literal["baseline", "rewrite", "hyde", "agentic", "graph", "llm_only"] = "baseline"
    history: List[dict] = []
    features: Optional[Dict[str, bool]] = None


@app.post("/api/admin/ask")
async def admin_ask(body: AdminAsk, admin: dict = Depends(require_admin)):
    """One question in one mode, without any conversation memory (comparison, benchmark)."""
    payload = {"query": body.query, "session_id": f"admin-{body.retrieval_mode}", "include_trace": True,
               "retrieval_mode": body.retrieval_mode, "history": body.history}
    if body.features:
        payload["features"] = body.features
    data = await _call_api(payload)
    data["log_id"] = store().log_query(question=body.query, response=data, channel="admin", asker="admin")
    return data


class AdminRetrieve(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    retrieval_mode: Literal["baseline", "rewrite", "hyde", "agentic", "graph", "llm_only"] = "baseline"
    features: Optional[Dict[str, bool]] = None


@app.post("/api/admin/retrieve")
async def admin_retrieve(body: AdminRetrieve, admin: dict = Depends(require_admin)):
    result = await _admin_retrieve(body)
    job_id = store().create_job("inspect", body.query, {"query": body.query, "mode": body.retrieval_mode,
                                                         "features": body.features}, 1, admin["username"], status="done")
    store().add_job_result(job_id, 0, {"response": result})
    store().update_job(job_id, started_at=time.time(), finished_at=time.time())
    result["job_id"] = job_id
    return result


async def _admin_retrieve(body: AdminRetrieve) -> dict:
    try:
        async with _api_client(timeout=300.0) as client:
            res = await client.post(f"{RAG_API_BASE}/debug/retrieve",
                                    json={"query": body.query, "retrieval_mode": body.retrieval_mode,
                                          "features": body.features})
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"RAG API unavailable: {e}")
    if res.status_code != 200:
        raise HTTPException(status_code=502, detail=_format_api_error(res))
    return res.json()


@app.get("/api/admin/benchmarks")
async def admin_benchmarks(admin: dict = Depends(require_admin)):
    items = []
    for path in sorted(QUESTIONS_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            items.append({"name": path.stem, "cases": len(data.get("cases", [])),
                          "description": data.get("metadata", {}).get("description", "")})
        except Exception:
            continue
    return {"benchmarks": items}


@app.get("/api/admin/benchmarks/{name}")
async def admin_benchmark(name: str, admin: dict = Depends(require_admin)):
    path = (QUESTIONS_DIR / f"{name}.json").resolve()
    if not path.is_file() or not path.is_relative_to(QUESTIONS_DIR.resolve()):
        raise HTTPException(status_code=404, detail="Benchmark not found")
    return json.loads(path.read_text(encoding="utf-8"))


@app.post("/api/admin/upload")
async def admin_upload(file: UploadFile = File(...), admin: dict = Depends(require_admin)):
    content = await file.read()
    try:
        async with _api_client(timeout=120.0) as client:
            res = await client.post(f"{RAG_API_BASE}/upload",
                                    files={"file": (file.filename, content, file.content_type or "application/octet-stream")})
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"RAG API unavailable: {e}")
    if res.status_code != 200:
        raise HTTPException(status_code=res.status_code, detail=_format_api_error(res))
    return res.json()


@app.post("/api/admin/rebuild")
async def admin_rebuild(admin: dict = Depends(require_admin)):
    try:
        async with _api_client(timeout=1800.0) as client:
            res = await client.post(f"{RAG_API_BASE}/rebuild")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"RAG API unavailable: {e}")
    if res.status_code != 200:
        raise HTTPException(status_code=502, detail=_format_api_error(res))
    return res.json()


@app.get("/api/admin/system")
async def admin_system(admin: dict = Depends(require_admin)):
    health = (await api_health()).body
    return {
        "api": json.loads(health),
        "database_file": str(store().path),
        "database_size_kb": round(store().path.stat().st_size / 1024, 1) if store().path.exists() else 0,
        "admin_username": ADMIN_USERNAME,
        "default_admin_password": ADMIN_PASSWORD == "hesloheslo",
        "policy": {"guest_closed_minutes": GUEST_CLOSED_SECONDS // 60, "guest_idle_hours": GUEST_IDLE_SECONDS / 3600},
        "rag_api": RAG_API_BASE,
        "mail": {"configured": mailer.configured(), "host": mailer.settings()["host"],
                 "sender": mailer.settings()["sender"]},
        "public_url": os.getenv("PUBLIC_URL") or None,
    }


# --- Test jobs (run on the server, kept in the history) -------------------------------------

class JobIn(BaseModel):
    kind: Literal["compare", "benchmark"]
    title: Optional[str] = Field(None, max_length=200)
    params: dict


def _job_params(body: JobIn) -> tuple[str, dict]:
    p = body.params or {}
    if body.kind == "compare":
        query = str(p.get("query") or "").strip()
        runs = [r for r in p.get("runs") or [] if r.get("mode") in MODES]
        if not query or not runs:
            raise jobs.JobError("Write a question and choose at least one method.")
        return body.title or query, {"query": query[:2000], "runs": runs, "history": p.get("history") or []}
    params = jobs.benchmark_params(QUESTIONS_DIR, p)
    title = body.title or f"{', '.join(params['benchmarks'])} · {len(params['cases'])} questions × {len(params['modes'])} methods"
    return title, params


@app.post("/api/admin/jobs/estimate")
async def admin_job_estimate(body: JobIn, admin: dict = Depends(require_admin)):
    try:
        title, params = _job_params(body)
    except jobs.JobError as e:
        raise HTTPException(status_code=400, detail=str(e))
    est = jobs.estimate({"kind": body.kind, "params": params}, store().mode_seconds())
    queued = [j for j in store().jobs(limit=50) if j["status"] in ("queued", "running", "stopping")]
    return {**est, "title": title, "questions": len(params.get("cases") or []), "ahead": len(queued)}


@app.post("/api/admin/jobs")
async def admin_job_create(body: JobIn, admin: dict = Depends(require_admin)):
    try:
        title, params = _job_params(body)
    except jobs.JobError as e:
        raise HTTPException(status_code=400, detail=str(e))
    total = len(jobs.steps({"kind": body.kind, "params": params}))
    job_id = store().create_job(body.kind, title, params, total, admin["username"])
    runner.wake()
    return {"id": job_id, "total": total}


@app.get("/api/admin/jobs")
async def admin_jobs(kind: str = "", admin: dict = Depends(require_admin)):
    items = store().jobs(kind=kind)
    return {"jobs": items, "active": [j["id"] for j in items if j["status"] in ("queued", "running", "stopping")]}


@app.get("/api/admin/jobs/{job_id}")
async def admin_job(job_id: int, since: int = -1, admin: dict = Depends(require_admin)):
    job = store().job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Test not found")
    results = store().job_results(job_id, since)
    out = {"job": job, "results": results}
    if job["status"] in ("running", "queued", "stopping"):
        remaining = jobs.estimate(job, store().mode_seconds())["seconds"] * max(0, job["total"] - job["done"]) / max(1, job["total"])
        out["remaining_seconds"] = round(remaining)
    if job["kind"] == "benchmark":
        out["report"] = grading.report(store().job_results(job_id) if since >= 0 else results)
        out["job"]["params"] = {k: v for k, v in job["params"].items() if k != "cases"} | {
            "case_count": len(job["params"].get("cases") or [])}
    return out


@app.post("/api/admin/jobs/{job_id}/{action}")
async def admin_job_action(job_id: int, action: Literal["stop", "terminate", "resume"], admin: dict = Depends(require_admin)):
    try:
        status = getattr(runner, action)(job_id)
    except jobs.JobError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"status": status}


@app.delete("/api/admin/jobs/{job_id}")
async def admin_job_delete(job_id: int, admin: dict = Depends(require_admin)):
    job = store().job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Test not found")
    if job["status"] in ("running", "stopping"):
        raise HTTPException(status_code=400, detail="Stop or terminate the test first.")
    store().delete_job(job_id)
    return {"ok": True}


@app.get("/api/admin/jobs/{job_id}/results.csv")
async def admin_job_csv(job_id: int, admin: dict = Depends(require_admin)):
    job = store().job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Test not found")
    rows = store().job_results(job_id)
    buffer = io.StringIO()
    if job["kind"] == "benchmark":
        fields = ["benchmark", "id", "group", "mode", "question", "expected", "got", "behaviour_ok", "facts_found",
                  "facts_total", "missing_facts", "correct", "evidence_ok", "statements_checked", "statements_supported",
                  "statements_removed", "seconds", "answer", "expected_answer"]
    else:
        fields = ["mode", "name", "seconds", "answer"]
        rows = [{**r, "answer": (r.get("response") or {}).get("answer")} for r in rows]
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: (", ".join(v) if isinstance(v, list) else v) for k, v in r.items()})
    return Response("\ufeff" + buffer.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="test_{job_id}.csv"'})


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
