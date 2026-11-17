"""Storage for the web client: accounts, conversations, feedback, escalations, query log.

One SQLite file (``local_site/app_data/app.db`` by default, set ``APP_DB_PATH``
to change it). Python's built-in ``sqlite3`` is used, so nothing extra has to
be installed.

Two kinds of data are kept apart on purpose:

* **Conversations** belong to a user or to a guest and are what the person sees.
  Guest conversations are deleted automatically (see ``cleanup_guests``).
* **The query log** is what the admin sees: every question and answer with its
  details. It is kept when a guest conversation is deleted, but it holds no
  username, only whether the asker was a guest or a signed-in user.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import statistics
import threading
import time
from contextlib import contextmanager
from pathlib import Path

# Extra answer details stored with each logged question (improvements).
EXTRA_FIELDS = ("clarify", "profile", "fact_check", "conflicts", "outdated", "cached", "staff_answer",
                "answered_question", "features", "topics", "tables")

DEFAULT_DB = Path(__file__).resolve().parent / "app_data" / "app.db"

# Guest conversations are deleted 30 minutes after the page was last open, or
# after 4 hours without a new question while the page stays open.
GUEST_CLOSED_SECONDS = int(os.getenv("GUEST_CLOSED_MINUTES", 30)) * 60
GUEST_IDLE_SECONDS = int(float(os.getenv("GUEST_IDLE_HOURS", 4)) * 3600)
LOGIN_DAYS = int(os.getenv("LOGIN_DAYS", 30))

USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]+\.[^@\s]{2,}$")
NAME_MAX = 40
RESET_MINUTES = 30
PASSWORD_MIN = 6
_ITERATIONS = 200_000

ESCALATION_REASONS = {
    "not_in_documents": "Not in the documents",
    "asked_for_human": "Asked for a person",
    "negative_feedback": "Marked as unhelpful",
    "error": "System error",
}
ESCALATION_STATUSES = ("open", "in_progress", "resolved", "dismissed")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'user',
    created_at REAL NOT NULL,
    last_login REAL
);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    params TEXT NOT NULL,
    status TEXT NOT NULL,
    total INTEGER NOT NULL DEFAULT 0,
    done INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL,
    created_by TEXT,
    error TEXT
);
CREATE TABLE IF NOT EXISTS job_results (
    job_id INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    created_at REAL NOT NULL,
    data TEXT NOT NULL,
    PRIMARY KEY (job_id, idx)
);
CREATE TABLE IF NOT EXISTS password_resets (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    used_at REAL
);
CREATE TABLE IF NOT EXISTS outbox (
    id INTEGER PRIMARY KEY,
    created_at REAL NOT NULL,
    to_addr TEXT NOT NULL,
    subject TEXT NOT NULL,
    body TEXT NOT NULL,
    kind TEXT,
    status TEXT NOT NULL DEFAULT 'queued',
    error TEXT
);
CREATE TABLE IF NOT EXISTS auth_sessions (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT 'New conversation',
    created_at REAL NOT NULL,
    last_activity REAL NOT NULL,
    last_seen REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conversations_owner ON conversations(owner);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    meta TEXT,
    log_id INTEGER,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id);
CREATE TABLE IF NOT EXISTS query_log (
    id INTEGER PRIMARY KEY,
    created_at REAL NOT NULL,
    channel TEXT NOT NULL DEFAULT 'chat',
    asker TEXT NOT NULL DEFAULT 'guest',
    conversation_id TEXT,
    question TEXT NOT NULL,
    search_question TEXT,
    answer TEXT,
    intent TEXT,
    mode TEXT,
    refused INTEGER NOT NULL DEFAULT 0,
    handoff INTEGER NOT NULL DEFAULT 0,
    error INTEGER NOT NULL DEFAULT 0,
    max_score REAL,
    total_ms REAL,
    sources TEXT,
    timings TEXT,
    trace TEXT,
    rating INTEGER,
    comment TEXT
);
CREATE INDEX IF NOT EXISTS idx_query_log_created ON query_log(created_at);
CREATE TABLE IF NOT EXISTS escalations (
    id INTEGER PRIMARY KEY,
    log_id INTEGER REFERENCES query_log(id),
    conversation_id TEXT,
    question TEXT NOT NULL,
    answer TEXT,
    reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    note TEXT,
    reply TEXT,
    asker TEXT NOT NULL DEFAULT 'guest',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    UNIQUE(log_id, reason)
);
"""


# --------------------------------------------------------------------------
# Passwords and tokens
# --------------------------------------------------------------------------

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _ITERATIONS)
    return f"pbkdf2_sha256${_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, iterations, salt_hex, digest_hex = stored.split("$")
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iterations))
        return hmac.compare_digest(digest.hex(), digest_hex)
    except Exception:
        return False


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _title_from(question: str) -> str:
    title = re.sub(r"\s+", " ", question).strip()
    return title if len(title) <= 60 else title[:57].rstrip() + "…"


class ValidationError(ValueError):
    """A user-facing problem with the input (shown in the page)."""


class AppDB:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path or os.getenv("APP_DB_PATH") or DEFAULT_DB)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.executescript(SCHEMA)
        self._migrate()
        self._conn.commit()

    def _migrate(self) -> None:
        """Columns added after the first version (an older app.db keeps working)."""
        for table, column, kind in (("query_log", "extras", "TEXT"), ("escalations", "staff_answer_id", "INTEGER"),
                                    ("users", "email", "TEXT"), ("users", "display_name", "TEXT")):
            existing = {r[1] for r in self._conn.execute(f"PRAGMA table_info({table})")}
            if column not in existing:
                self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
        self._conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS users_email ON users (email COLLATE NOCASE)")

    @contextmanager
    def tx(self):
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def close(self):
        self._conn.close()

    # ------------------------------------------------------------------ users

    def ensure_admin(self, username: str, password: str) -> None:
        """Create the admin account, or reset its password to the configured one."""
        now = time.time()
        with self.tx() as db:
            row = db.execute("SELECT id FROM users WHERE username = ?", (username,)).fetchone()
            if row:
                db.execute("UPDATE users SET password_hash = ?, role = 'admin' WHERE id = ?",
                           (hash_password(password), row["id"]))
            else:
                db.execute("INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, 'admin', ?)",
                           (username, hash_password(password), now))

    @staticmethod
    def _public(row) -> dict:
        row = dict(row)
        return {"id": row["id"], "username": row["username"], "email": row.get("email"),
                "name": row.get("display_name") or (row.get("email") or row["username"]).split("@")[0],
                "role": row["role"]}

    @staticmethod
    def _check_email(email: str) -> str:
        email = (email or "").strip().lower()
        if not EMAIL_RE.match(email) or len(email) > 120:
            raise ValidationError("Please enter a valid email address.")
        return email

    @staticmethod
    def _check_name(name: str) -> str:
        name = re.sub(r"\s+", " ", (name or "").strip())
        if len(name) > NAME_MAX:
            raise ValidationError(f"The name can have at most {NAME_MAX} characters.")
        if re.search(r"[<>]", name):
            raise ValidationError("The name cannot contain < or >.")
        return name

    @staticmethod
    def _check_password(password: str) -> None:
        if len(password or "") < PASSWORD_MIN:
            raise ValidationError(f"The password needs at least {PASSWORD_MIN} characters.")

    def create_user(self, email: str, password: str, name: str = "", reserved: tuple[str, ...] = ()) -> dict:
        """A new applicant account; the email is the login, the name is shown in the page."""
        email = self._check_email(email)
        name = self._check_name(name)
        if email.split("@")[0] in {r.lower() for r in reserved} and email.endswith("@localhost"):
            raise ValidationError("This email address is not available.")
        self._check_password(password)
        with self.tx() as db:
            if db.execute("SELECT 1 FROM users WHERE email = ? OR username = ?", (email, email)).fetchone():
                raise ValidationError("An account with this email already exists. Sign in, or reset the password.")
            cur = db.execute("INSERT INTO users (username, email, display_name, password_hash, role, created_at) "
                             "VALUES (?, ?, ?, ?, 'user', ?)", (email, email, name or None, hash_password(password), time.time()))
            return self._public(db.execute("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)).fetchone())

    def authenticate(self, login: str, password: str) -> dict | None:
        """Sign in with the email (applicants) or the username (the admin account)."""
        login = (login or "").strip()
        with self.tx() as db:
            row = db.execute("SELECT * FROM users WHERE email = ? COLLATE NOCASE OR username = ? COLLATE NOCASE",
                             (login, login)).fetchone()
            if not row or not verify_password(password or "", row["password_hash"]):
                return None
            db.execute("UPDATE users SET last_login = ? WHERE id = ?", (time.time(), row["id"]))
            return self._public(row)

    def user(self, user_id: int) -> dict | None:
        with self.tx() as db:
            row = db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            return self._public(row) if row else None

    def account(self, user_id: int) -> dict:
        with self.tx() as db:
            row = db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            if not row:
                raise ValidationError("Account not found.")
            info = self._public(row)
            info.update({
                "created_at": row["created_at"], "last_login": row["last_login"],
                "conversations": db.execute("SELECT COUNT(*) FROM conversations WHERE owner = ?",
                                            (f"user:{user_id}",)).fetchone()[0],
                "sessions": db.execute("SELECT COUNT(*) FROM auth_sessions WHERE user_id = ? AND expires_at > ?",
                                       (user_id, time.time())).fetchone()[0],
            })
            return info

    def _verify(self, db, user_id: int, password: str):
        row = db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if not row or not verify_password(password or "", row["password_hash"]):
            raise ValidationError("The current password is not correct.")
        return row

    def update_name(self, user_id: int, name: str) -> dict:
        name = self._check_name(name)
        with self.tx() as db:
            db.execute("UPDATE users SET display_name = ? WHERE id = ?", (name or None, user_id))
        return self.user(user_id)

    def change_email(self, user_id: int, email: str, password: str) -> dict:
        email = self._check_email(email)
        with self.tx() as db:
            row = self._verify(db, user_id, password)
            if row["role"] == "admin":
                raise ValidationError("The admin account signs in with its username.")
            if db.execute("SELECT 1 FROM users WHERE (email = ? OR username = ?) AND id != ?", (email, email, user_id)).fetchone():
                raise ValidationError("Another account already uses this email address.")
            db.execute("UPDATE users SET email = ?, username = ? WHERE id = ?", (email, email, user_id))
        return self.user(user_id)

    def change_password(self, user_id: int, current: str, new: str, keep_token: str | None = None) -> None:
        """New password; every other signed-in device is signed out."""
        self._check_password(new)
        with self.tx() as db:
            self._verify(db, user_id, current)
            db.execute("UPDATE users SET password_hash = ? WHERE id = ?", (hash_password(new), user_id))
            db.execute("DELETE FROM auth_sessions WHERE user_id = ? AND token_hash != ?",
                       (user_id, _token_hash(keep_token) if keep_token else ""))

    def logout_all(self, user_id: int, keep_token: str | None = None) -> int:
        with self.tx() as db:
            cur = db.execute("DELETE FROM auth_sessions WHERE user_id = ? AND token_hash != ?",
                             (user_id, _token_hash(keep_token) if keep_token else ""))
            return cur.rowcount

    def delete_account(self, user_id: int, password: str) -> None:
        with self.tx() as db:
            self._verify(db, user_id, password)
        self.delete_user(user_id)

    # ------------------------------------------------------------ password reset
    def create_reset(self, email: str) -> tuple[dict, str] | None:
        """A one-time reset token for the account with this email (None if there is none).

        At most 3 links per account and hour, so the form cannot flood a mailbox.
        """
        try:
            email = self._check_email(email)
        except ValidationError:
            return None
        now = time.time()
        with self.tx() as db:
            row = db.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
            if not row or row["role"] == "admin":
                return None
            recent = db.execute("SELECT COUNT(*) FROM password_resets WHERE user_id = ? AND created_at > ?",
                                (row["id"], now - 3600)).fetchone()[0]
            if recent >= 3:
                return None
            token = secrets.token_urlsafe(32)
            db.execute("INSERT INTO password_resets VALUES (?, ?, ?, ?, NULL)",
                       (_token_hash(token), row["id"], now, now + RESET_MINUTES * 60))
            return self._public(row), token

    def admin_reset_link(self, user_id: int) -> tuple[dict, str]:
        """A reset token created by the admin (no rate limit), e.g. when no email can be sent."""
        now = time.time()
        with self.tx() as db:
            row = db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            if not row or row["role"] == "admin":
                raise ValidationError("No such applicant account.")
            token = secrets.token_urlsafe(32)
            db.execute("INSERT INTO password_resets VALUES (?, ?, ?, ?, NULL)",
                       (_token_hash(token), row["id"], now, now + RESET_MINUTES * 60))
            return self._public(row), token

    def check_reset(self, token: str) -> dict | None:
        with self.tx() as db:
            row = db.execute("SELECT u.* FROM password_resets r JOIN users u ON u.id = r.user_id "
                             "WHERE r.token_hash = ? AND r.used_at IS NULL AND r.expires_at > ?",
                             (_token_hash(token or ""), time.time())).fetchone()
            return self._public(row) if row else None

    def reset_password(self, token: str, password: str) -> dict:
        self._check_password(password)
        now = time.time()
        with self.tx() as db:
            row = db.execute("SELECT * FROM password_resets WHERE token_hash = ? AND used_at IS NULL AND expires_at > ?",
                             (_token_hash(token or ""), now)).fetchone()
            if not row:
                raise ValidationError("This link has expired or was already used. Please ask for a new one.")
            db.execute("UPDATE users SET password_hash = ? WHERE id = ?", (hash_password(password), row["user_id"]))
            db.execute("UPDATE password_resets SET used_at = ? WHERE user_id = ? AND used_at IS NULL", (now, row["user_id"]))
            db.execute("DELETE FROM auth_sessions WHERE user_id = ?", (row["user_id"],))
            return self._public(db.execute("SELECT * FROM users WHERE id = ?", (row["user_id"],)).fetchone())

    # ------------------------------------------------------------ test jobs (admin)
    def create_job(self, kind: str, title: str, params: dict, total: int, created_by: str = "",
                   status: str = "queued") -> int:
        with self.tx() as db:
            return db.execute("INSERT INTO jobs (kind, title, params, status, total, created_at, created_by) "
                              "VALUES (?, ?, ?, ?, ?, ?, ?)",
                              (kind, title[:200], json.dumps(params), status, total, time.time(), created_by)).lastrowid

    @staticmethod
    def _job(row, with_params: bool = True) -> dict:
        item = dict(row)
        item["params"] = json.loads(item["params"]) if with_params else None
        return item

    def job(self, job_id: int) -> dict | None:
        with self.tx() as db:
            row = db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return self._job(row) if row else None

    def jobs(self, kind: str = "", limit: int = 200) -> list[dict]:
        sql = "SELECT * FROM jobs" + (" WHERE kind = ?" if kind else "") + " ORDER BY id DESC LIMIT ?"
        with self.tx() as db:
            rows = db.execute(sql, ([kind] if kind else []) + [limit]).fetchall()
        out = []
        for row in rows:
            item = self._job(row)
            params = item.pop("params") or {}
            item["summary"] = {k: params.get(k) for k in ("query", "benchmarks", "modes", "features", "mode") if k in params}
            out.append(item)
        return out

    def update_job(self, job_id: int, **fields) -> None:
        allowed = {"status", "done", "total", "started_at", "finished_at", "error", "title"}
        sets = {k: v for k, v in fields.items() if k in allowed}
        if not sets:
            return
        with self.tx() as db:
            db.execute(f"UPDATE jobs SET {', '.join(f'{k} = ?' for k in sets)} WHERE id = ?", [*sets.values(), job_id])

    def add_job_result(self, job_id: int, idx: int, data: dict) -> None:
        with self.tx() as db:
            db.execute("INSERT OR REPLACE INTO job_results VALUES (?, ?, ?, ?)", (job_id, idx, time.time(), json.dumps(data)))
            done = db.execute("SELECT COUNT(*) FROM job_results WHERE job_id = ?", (job_id,)).fetchone()[0]
            db.execute("UPDATE jobs SET done = ? WHERE id = ?", (done, job_id))

    def job_results(self, job_id: int, since: int = -1) -> list[dict]:
        with self.tx() as db:
            rows = db.execute("SELECT idx, created_at, data FROM job_results WHERE job_id = ? AND idx > ? ORDER BY idx",
                              (job_id, since)).fetchall()
        return [{"idx": r["idx"], "at": r["created_at"], **json.loads(r["data"])} for r in rows]

    def job_done_indices(self, job_id: int) -> set[int]:
        with self.tx() as db:
            return {r[0] for r in db.execute("SELECT idx FROM job_results WHERE job_id = ?", (job_id,)).fetchall()}

    def next_queued_job(self) -> dict | None:
        with self.tx() as db:
            row = db.execute("SELECT * FROM jobs WHERE status = 'queued' ORDER BY id LIMIT 1").fetchone()
            return self._job(row) if row else None

    def delete_job(self, job_id: int) -> None:
        with self.tx() as db:
            db.execute("DELETE FROM job_results WHERE job_id = ?", (job_id,))
            db.execute("DELETE FROM jobs WHERE id = ?", (job_id,))

    def recover_jobs(self) -> int:
        """After a restart: jobs that were running continue (queued again); "stopping" ones are stopped."""
        with self.tx() as db:
            db.execute("UPDATE jobs SET status = 'stopped', finished_at = ? WHERE status = 'stopping'", (time.time(),))
            return db.execute("UPDATE jobs SET status = 'queued' WHERE status = 'running'").rowcount

    def mode_seconds(self) -> dict[str, float]:
        """Median seconds per answer method from finished test steps (for time estimates)."""
        import statistics
        times: dict[str, list[float]] = {}
        with self.tx() as db:
            rows = db.execute("SELECT data FROM job_results ORDER BY created_at DESC LIMIT 3000").fetchall()
        for (data,) in rows:
            item = json.loads(data)
            mode, seconds = item.get("mode"), item.get("seconds")
            if mode and seconds:
                times.setdefault(mode, []).append(seconds)
        return {m: statistics.median(v) for m, v in times.items() if len(v) >= 3}

    # ------------------------------------------------------------ outgoing email
    def queue_mail(self, to: str, subject: str, body: str, kind: str = "") -> int:
        with self.tx() as db:
            return db.execute("INSERT INTO outbox (created_at, to_addr, subject, body, kind) VALUES (?, ?, ?, ?, ?)",
                              (time.time(), to, subject, body, kind)).lastrowid

    def mark_mail(self, mail_id: int, status: str, error: str | None = None) -> None:
        with self.tx() as db:
            db.execute("UPDATE outbox SET status = ?, error = ? WHERE id = ?", (status, error, mail_id))

    def outbox(self, limit: int = 100) -> list[dict]:
        with self.tx() as db:
            return [dict(r) for r in db.execute("SELECT * FROM outbox ORDER BY id DESC LIMIT ?", (limit,)).fetchall()]

    def create_login(self, user_id: int) -> str:
        token = secrets.token_urlsafe(32)
        now = time.time()
        with self.tx() as db:
            db.execute("DELETE FROM auth_sessions WHERE expires_at < ?", (now,))
            db.execute("INSERT INTO auth_sessions VALUES (?, ?, ?, ?)",
                       (_token_hash(token), user_id, now, now + LOGIN_DAYS * 86400))
            db.execute("UPDATE users SET last_login = ? WHERE id = ?", (now, user_id))
        return token

    def user_for_token(self, token: str | None) -> dict | None:
        if not token:
            return None
        with self.tx() as db:
            row = db.execute(
                "SELECT u.* FROM auth_sessions s JOIN users u ON u.id = s.user_id "
                "WHERE s.token_hash = ? AND s.expires_at > ?", (_token_hash(token), time.time())).fetchone()
            return self._public(row) if row else None

    def logout(self, token: str | None) -> None:
        if token:
            with self.tx() as db:
                db.execute("DELETE FROM auth_sessions WHERE token_hash = ?", (_token_hash(token),))

    def list_users(self) -> list[dict]:
        with self.tx() as db:
            rows = db.execute(
                "SELECT u.id, u.username, u.email, u.display_name, u.role, u.created_at, u.last_login, "
                "(SELECT COUNT(*) FROM conversations c WHERE c.owner = 'user:' || u.id) AS conversations, "
                "(SELECT COUNT(*) FROM messages m JOIN conversations c ON c.id = m.conversation_id "
                " WHERE c.owner = 'user:' || u.id AND m.role = 'user') AS questions "
                "FROM users u ORDER BY u.created_at DESC").fetchall()
            return [dict(r) for r in rows]

    def delete_user(self, user_id: int) -> None:
        with self.tx() as db:
            role = db.execute("SELECT role FROM users WHERE id = ?", (user_id,)).fetchone()
            if role and role["role"] == "admin":
                raise ValidationError("The admin account cannot be deleted.")
            db.execute("DELETE FROM conversations WHERE owner = ?", (f"user:{user_id}",))
            db.execute("DELETE FROM users WHERE id = ?", (user_id,))

    # ---------------------------------------------------------- conversations

    def claim_guest(self, guest_owner: str, user_id: int) -> int:
        """Move a guest's conversations to the account that just signed in."""
        with self.tx() as db:
            cur = db.execute("UPDATE conversations SET owner = ? WHERE owner = ?", (f"user:{user_id}", guest_owner))
            return cur.rowcount

    def create_conversation(self, owner: str, title: str = "New conversation") -> str:
        cid = secrets.token_urlsafe(12)
        now = time.time()
        with self.tx() as db:
            db.execute("INSERT INTO conversations VALUES (?, ?, ?, ?, ?, ?)", (cid, owner, title, now, now, now))
        return cid

    def get_conversation(self, cid: str, owner: str) -> dict | None:
        with self.tx() as db:
            row = db.execute("SELECT * FROM conversations WHERE id = ? AND owner = ?", (cid, owner)).fetchone()
            return dict(row) if row else None

    def list_conversations(self, owner: str) -> list[dict]:
        with self.tx() as db:
            rows = db.execute(
                "SELECT c.id, c.title, c.created_at, c.last_activity, "
                "(SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id AND m.role = 'user') AS questions "
                "FROM conversations c WHERE owner = ? ORDER BY last_activity DESC", (owner,)).fetchall()
            return [dict(r) for r in rows]

    def delete_conversation(self, cid: str, owner: str) -> bool:
        with self.tx() as db:
            db.execute("UPDATE query_log SET conversation_id = NULL WHERE conversation_id = ?", (cid,))
            return db.execute("DELETE FROM conversations WHERE id = ? AND owner = ?", (cid, owner)).rowcount > 0

    def add_message(self, cid: str, role: str, content: str, meta: dict | None = None,
                    log_id: int | None = None) -> int:
        now = time.time()
        with self.tx() as db:
            cur = db.execute(
                "INSERT INTO messages (conversation_id, role, content, meta, log_id, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (cid, role, content, json.dumps(meta) if meta is not None else None, log_id, now))
            if role == "user":
                count = db.execute("SELECT COUNT(*) FROM messages WHERE conversation_id = ? AND role = 'user'",
                                   (cid,)).fetchone()[0]
                if count == 1:
                    db.execute("UPDATE conversations SET title = ? WHERE id = ?", (_title_from(content), cid))
            db.execute("UPDATE conversations SET last_activity = ?, last_seen = ? WHERE id = ?", (now, now, cid))
            return cur.lastrowid

    def messages(self, cid: str) -> list[dict]:
        with self.tx() as db:
            rows = db.execute(
                "SELECT m.id, m.role, m.content, m.meta, m.log_id, m.created_at, q.rating "
                "FROM messages m LEFT JOIN query_log q ON q.id = m.log_id "
                "WHERE m.conversation_id = ? ORDER BY m.id", (cid,)).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["meta"] = json.loads(item["meta"]) if item["meta"] else None
            out.append(item)
        return out

    def history(self, cid: str, limit: int = 20) -> list[dict]:
        """The last ``limit`` user/assistant messages for the model, oldest first."""
        with self.tx() as db:
            rows = db.execute(
                "SELECT role, content FROM messages WHERE conversation_id = ? AND role IN ('user', 'assistant') "
                "ORDER BY id DESC LIMIT ?", (cid, limit)).fetchall()
        return [dict(r) for r in reversed(rows)]

    def message_owner_log(self, message_id: int, owner: str) -> dict | None:
        """The query-log row of an assistant message, if it belongs to ``owner``."""
        with self.tx() as db:
            row = db.execute(
                "SELECT m.log_id, m.conversation_id FROM messages m JOIN conversations c ON c.id = m.conversation_id "
                "WHERE m.id = ? AND c.owner = ? AND m.role = 'assistant'", (message_id, owner)).fetchone()
            return dict(row) if row else None

    def touch_guest(self, owner: str) -> None:
        """The guest's page is open: postpone the 30-minute deletion."""
        with self.tx() as db:
            db.execute("UPDATE conversations SET last_seen = ? WHERE owner = ?", (time.time(), owner))

    def cleanup_guests(self, now: float | None = None) -> int:
        """Delete guest conversations that were closed for 30 min or idle for 4 h."""
        now = now or time.time()
        with self.tx() as db:
            ids = [r["id"] for r in db.execute(
                "SELECT id FROM conversations WHERE owner LIKE 'guest:%' AND (last_seen < ? OR last_activity < ?)",
                (now - GUEST_CLOSED_SECONDS, now - GUEST_IDLE_SECONDS)).fetchall()]
            for cid in ids:
                db.execute("UPDATE query_log SET conversation_id = NULL WHERE conversation_id = ?", (cid,))
                db.execute("DELETE FROM conversations WHERE id = ?", (cid,))
            return len(ids)

    def staff_updates(self, owner: str, since_id: int = 0) -> list[dict]:
        """Staff replies newer than ``since_id`` in the owner's conversations."""
        with self.tx() as db:
            rows = db.execute(
                "SELECT m.id, m.conversation_id FROM messages m JOIN conversations c ON c.id = m.conversation_id "
                "WHERE c.owner = ? AND m.role = 'staff' AND m.id > ? ORDER BY m.id", (owner, since_id)).fetchall()
            return [dict(r) for r in rows]

    # -------------------------------------------------------------- query log

    def log_query(self, *, question: str, response: dict, channel: str = "chat", asker: str = "guest",
                  conversation_id: str | None = None) -> int:
        sources = response.get("sources") or []
        trace = response.get("trace")
        scores = [s.get("score") for s in sources if s.get("score") is not None]
        if trace and trace.get("ranked"):
            scores += [p.get("score") for p in trace["ranked"] if p.get("score") is not None]
        timings = response.get("timings") or {}
        extras = {key: response[key] for key in EXTRA_FIELDS if response.get(key)}
        with self.tx() as db:
            cur = db.execute(
                "INSERT INTO query_log (created_at, channel, asker, conversation_id, question, search_question, answer, "
                "intent, mode, refused, handoff, error, max_score, total_ms, sources, timings, trace, extras) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (time.time(), channel, asker, conversation_id, question,
                 (trace or {}).get("search_question"), response.get("answer"), response.get("intent"),
                 response.get("mode"), int(bool(response.get("refused"))), int(bool(response.get("handoff"))),
                 int(bool(response.get("error"))), max(scores) if scores else None, timings.get("total_ms"),
                 json.dumps(sources), json.dumps(timings), json.dumps(trace) if trace else None,
                 json.dumps(extras) if extras else None))
            return cur.lastrowid

    def rate(self, log_id: int, rating: int, comment: str | None = None) -> None:
        with self.tx() as db:
            db.execute("UPDATE query_log SET rating = ?, comment = ? WHERE id = ?",
                       (rating, (comment or "").strip()[:1000] or None, log_id))

    def query(self, log_id: int) -> dict | None:
        with self.tx() as db:
            row = db.execute("SELECT * FROM query_log WHERE id = ?", (log_id,)).fetchone()
        if not row:
            return None
        item = dict(row)
        for key in ("sources", "timings", "trace", "extras"):
            item[key] = json.loads(item[key]) if item.get(key) else None
        item.update(item.pop("extras") or {})
        return item

    def queries(self, *, search: str = "", mode: str = "", intent: str = "", outcome: str = "",
                channel: str = "chat", limit: int = 50, offset: int = 0) -> dict:
        where, args = ["1=1"], []
        if channel:
            where.append("channel = ?"); args.append(channel)
        if search:
            where.append("(question LIKE ? OR answer LIKE ?)"); args += [f"%{search}%", f"%{search}%"]
        if mode:
            where.append("mode = ?"); args.append(mode)
        if intent:
            where.append("intent = ?"); args.append(intent)
        if outcome == "refused":
            where.append("refused = 1")
        elif outcome == "handoff":
            where.append("handoff = 1")
        elif outcome == "unhelpful":
            where.append("rating = -1")
        elif outcome == "helpful":
            where.append("rating = 1")
        elif outcome == "error":
            where.append("error = 1")
        elif outcome == "clarify":
            where.append("json_extract(extras, '$.clarify') IS NOT NULL")
        elif outcome == "cached":
            where.append("json_extract(extras, '$.cached') IS NOT NULL")
        elif outcome == "fact_removed":
            where.append("json_extract(extras, '$.fact_check.unsupported') > 0")
        elif outcome == "conflict":
            where.append("(json_array_length(json_extract(extras, '$.conflicts')) > 0 "
                         "OR json_array_length(json_extract(extras, '$.outdated')) > 0)")
        elif outcome == "staff":
            where.append("json_extract(extras, '$.staff_answer') = 1")
        sql_where = " AND ".join(where)
        with self.tx() as db:
            total = db.execute(f"SELECT COUNT(*) FROM query_log WHERE {sql_where}", args).fetchone()[0]
            rows = db.execute(
                f"SELECT id, created_at, channel, asker, question, answer, intent, mode, refused, handoff, error, "
                f"max_score, total_ms, rating, extras FROM query_log WHERE {sql_where} ORDER BY id DESC LIMIT ? OFFSET ?",
                args + [limit, offset]).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            extras = json.loads(item.pop("extras") or "null") or {}
            fc = extras.get("fact_check") or {}
            item["flags"] = {
                "cached": bool(extras.get("cached")), "clarify": bool(extras.get("clarify")),
                "staff": bool(extras.get("staff_answer")),
                "conflict": bool(extras.get("conflicts")) or bool(extras.get("outdated")),
                "checked": fc.get("checked"), "supported": fc.get("supported"), "removed": fc.get("unsupported"),
            }
            out.append(item)
        return {"total": total, "rows": out}

    def export_rows(self) -> list[dict]:
        with self.tx() as db:
            rows = db.execute(
                "SELECT id, datetime(created_at, 'unixepoch', 'localtime') AS time, channel, asker, question, "
                "search_question, answer, intent, mode, refused, handoff, error, max_score, total_ms, rating, comment "
                "FROM query_log ORDER BY id").fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------ escalations

    def escalate(self, log_id: int, reason: str) -> int | None:
        """Add a question to the 'needs a human' inbox (once per reason)."""
        if reason not in ESCALATION_REASONS:
            raise ValueError(reason)
        now = time.time()
        with self.tx() as db:
            row = db.execute("SELECT question, answer, asker, conversation_id FROM query_log WHERE id = ?",
                             (log_id,)).fetchone()
            if not row:
                return None
            cur = db.execute(
                "INSERT OR IGNORE INTO escalations (log_id, conversation_id, question, answer, reason, asker, "
                "created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (log_id, row["conversation_id"], row["question"], row["answer"], reason, row["asker"], now, now))
            return cur.lastrowid if cur.rowcount else None

    def escalations(self, status: str = "") -> list[dict]:
        with self.tx() as db:
            if status:
                rows = db.execute("SELECT e.*, q.mode, q.max_score FROM escalations e LEFT JOIN query_log q "
                                  "ON q.id = e.log_id WHERE e.status = ? ORDER BY e.id DESC", (status,)).fetchall()
            else:
                rows = db.execute("SELECT e.*, q.mode, q.max_score FROM escalations e LEFT JOIN query_log q "
                                  "ON q.id = e.log_id ORDER BY (e.status = 'open') DESC, e.id DESC").fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["reason_label"] = ESCALATION_REASONS.get(item["reason"], item["reason"])
            item["conversation_open"] = bool(item["conversation_id"]) and self._conversation_exists(item["conversation_id"])
            out.append(item)
        return out

    def _conversation_exists(self, cid: str) -> bool:
        with self.tx() as db:
            return db.execute("SELECT 1 FROM conversations WHERE id = ?", (cid,)).fetchone() is not None

    def update_escalation(self, eid: int, *, status: str | None = None, note: str | None = None,
                          reply: str | None = None) -> dict:
        with self.tx() as db:
            row = db.execute("SELECT * FROM escalations WHERE id = ?", (eid,)).fetchone()
            if not row:
                raise ValidationError("This item does not exist.")
            if status is not None and status not in ESCALATION_STATUSES:
                raise ValidationError("Unknown status.")
            delivered = False
            now = time.time()
            if reply and reply.strip():
                reply = reply.strip()[:4000]
                if row["conversation_id"] and db.execute(
                        "SELECT 1 FROM conversations WHERE id = ?", (row["conversation_id"],)).fetchone():
                    db.execute("INSERT INTO messages (conversation_id, role, content, meta, created_at) "
                               "VALUES (?, 'staff', ?, ?, ?)",
                               (row["conversation_id"], reply, json.dumps({"escalation_id": eid}), now))
                    delivered = True
                status = status or "resolved"
            db.execute(
                "UPDATE escalations SET status = COALESCE(?, status), note = COALESCE(?, note), "
                "reply = COALESCE(?, reply), updated_at = ? WHERE id = ?",
                (status, note, reply if reply else None, now, eid))
            return {"delivered": delivered}

    def link_staff_answer(self, eid: int, staff_answer_id: int) -> None:
        with self.tx() as db:
            db.execute("UPDATE escalations SET staff_answer_id = ? WHERE id = ?", (staff_answer_id, eid))

    def escalation(self, eid: int) -> dict | None:
        with self.tx() as db:
            row = db.execute("SELECT * FROM escalations WHERE id = ?", (eid,)).fetchone()
        return dict(row) if row else None

    # ------------------------------------------------------------ statistics

    def overview(self, days: int = 14) -> dict:
        now = time.time()
        with self.tx() as db:
            rows = [dict(r) for r in db.execute(
                "SELECT created_at, intent, mode, refused, handoff, error, total_ms, rating, sources, max_score, extras "
                "FROM query_log WHERE channel = 'chat'").fetchall()]
            users = db.execute("SELECT COUNT(*) FROM users WHERE role = 'user'").fetchone()[0]
            guests_active = db.execute("SELECT COUNT(DISTINCT owner) FROM conversations WHERE owner LIKE 'guest:%'").fetchone()[0]
            conversations = db.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            open_escalations = db.execute("SELECT COUNT(*) FROM escalations WHERE status IN ('open', 'in_progress')").fetchone()[0]

        total = len(rows)
        today_start = now - (now % 86400)
        answered = [r for r in rows if r["intent"] not in ("GENERAL", "SMALLTALK") and not r["error"]]
        times = [r["total_ms"] for r in rows if r["total_ms"] and r["intent"] not in ("SMALLTALK",)]
        per_day = {}
        for i in range(days - 1, -1, -1):
            day = time.strftime("%Y-%m-%d", time.localtime(now - i * 86400))
            per_day[day] = {"questions": 0, "refused": 0}
        for r in rows:
            day = time.strftime("%Y-%m-%d", time.localtime(r["created_at"]))
            if day in per_day:
                per_day[day]["questions"] += 1
                per_day[day]["refused"] += r["refused"]
        modes, intents, documents = {}, {}, {}
        for r in rows:
            intents[r["intent"] or "unknown"] = intents.get(r["intent"] or "unknown", 0) + 1
            if r["mode"]:
                m = modes.setdefault(r["mode"], {"questions": 0, "refused": 0, "times": [], "up": 0, "down": 0})
                m["questions"] += 1
                m["refused"] += r["refused"]
                if r["total_ms"]:
                    m["times"].append(r["total_ms"])
                m["up"] += r["rating"] == 1
                m["down"] += r["rating"] == -1
            for s in json.loads(r["sources"] or "[]"):
                name = s.get("source")
                if name:
                    documents[name] = documents.get(name, 0) + 1
        for m in modes.values():
            m["median_ms"] = statistics.median(m["times"]) if m["times"] else None
            del m["times"]
        improvements = {"cached": 0, "clarify": 0, "staff": 0, "conflicts": 0, "outdated": 0,
                        "checked": 0, "supported": 0, "weak": 0, "removed": 0, "cached_ms": [], "fresh_ms": []}
        for r in rows:
            extras = json.loads(r.get("extras") or "null") or {}
            fc = extras.get("fact_check") or {}
            improvements["cached"] += bool(extras.get("cached"))
            improvements["clarify"] += bool(extras.get("clarify"))
            improvements["staff"] += bool(extras.get("staff_answer"))
            improvements["conflicts"] += bool(extras.get("conflicts"))
            improvements["outdated"] += bool(extras.get("outdated"))
            for key in ("checked", "supported", "weak"):
                improvements[key] += fc.get(key) or 0
            improvements["removed"] += fc.get("unsupported") or 0
            if r["total_ms"] and r["intent"] not in ("SMALLTALK", "GENERAL") and not extras.get("clarify"):
                improvements["cached_ms" if extras.get("cached") else "fresh_ms"].append(r["total_ms"])
        for key in ("cached_ms", "fresh_ms"):
            values = improvements.pop(key)
            improvements["median_" + key] = statistics.median(values) if values else None
        return {
            "improvements": improvements,
            "questions": total,
            "questions_today": sum(1 for r in rows if r["created_at"] >= today_start),
            "registered_users": users,
            "active_guests": guests_active,
            "conversations": conversations,
            "open_escalations": open_escalations,
            "refusal_rate": round(sum(r["refused"] for r in answered) / len(answered), 3) if answered else None,
            "handoffs": sum(r["handoff"] for r in rows),
            "errors": sum(r["error"] for r in rows),
            "helpful": sum(1 for r in rows if r["rating"] == 1),
            "unhelpful": sum(1 for r in rows if r["rating"] == -1),
            "median_ms": statistics.median(times) if times else None,
            "p90_ms": sorted(times)[int(0.9 * (len(times) - 1))] if times else None,
            "per_day": [{"day": d, **v} for d, v in per_day.items()],
            "modes": modes,
            "intents": intents,
            "documents": sorted(({"source": k, "citations": v} for k, v in documents.items()),
                                key=lambda x: -x["citations"])[:10],
            "policy": {"guest_closed_minutes": GUEST_CLOSED_SECONDS // 60,
                       "guest_idle_hours": GUEST_IDLE_SECONDS / 3600},
        }
