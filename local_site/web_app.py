"""LAN web client for the RAG service.

A single-page chat UI (port 8080) that proxies questions to the FastAPI RAG
service (port 8000) and hands back the source documents of the answer, so the
user can download them right from the page.

Everything the user sees is English.
"""

import json
import mimetypes
import os
from pathlib import Path
from typing import List, Optional
from urllib.parse import quote

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel

# --- Configuration -----------------------------------------------------------

RAG_API_BASE = os.getenv("RAG_API_BASE", "http://127.0.0.1:8000").rstrip("/")
RAG_API_URL = f"{RAG_API_BASE}/query"
RAG_HEALTH_URL = f"{RAG_API_BASE}/health"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# The API keeps its source documents here; the client serves them directly and
# only falls back to the API if the file is not found locally.
DOCS_DIR = Path(os.getenv("DATA_DIR", str(PROJECT_ROOT / "data"))).resolve()

app = FastAPI(title="RAG LAN Web Client")


def _api_client(timeout: float = 600.0) -> httpx.AsyncClient:
    """Async HTTP client for the local RAG API.

    ``trust_env=False`` is required: httpx reads the Windows system proxy
    (Clash / v2ray / VPN stores it in the registry) through
    ``urllib.request.getproxies()`` and would send even a request to
    ``127.0.0.1`` through that proxy. The proxy cannot reach a loopback
    address and answers ``503`` with an empty body, which used to surface in
    the UI as an empty "RAG API returned error (503)" message. A local call
    must never use a proxy.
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


def _files_from_sources(sources: Optional[List[dict]]) -> List["FileMeta"]:
    """Turn the API ``sources`` list into download links for the UI.

    One chunk may be assembled from several files ("a.md / b.md"), so the
    ``source`` value is split on " / ". ``unknown`` and duplicates are dropped,
    and the first section heading is kept as a tooltip.
    """
    files: List[FileMeta] = []
    seen: set[str] = set()

    for source in sources or []:
        raw = str(source.get("source") or "").strip()
        if not raw or raw == "unknown":
            continue
        heading = str(source.get("heading") or "").strip()

        for name in raw.split(" / "):
            name = name.strip()
            if not name or name == "unknown" or name in seen:
                continue
            seen.add(name)
            files.append(
                FileMeta(
                    filename=name,
                    download_url=f"/api/download/{quote(name)}",
                    heading=heading,
                )
            )

    return files


class QueryRequest(BaseModel):
    query: str
    session_id: Optional[str] = None


class FileMeta(BaseModel):
    filename: str
    download_url: str
    heading: str = ""


class QueryResponse(BaseModel):
    answer: str
    files: List[FileMeta] = []
    error: bool = False


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>RAG Assistant</title>
  <style>
    :root {
      --bg: #09090b;
      --card: #141418;
      --border: #27272a;
      --text: #f4f4f5;
      --text-muted: #a1a1aa;
      --primary: #3b82f6;
      --primary-hover: #2563eb;
      --ok: #22c55e;
      --bad: #ef4444;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
      display: flex;
      flex-direction: column;
      height: 100dvh;
      overflow: hidden;
    }
    header {
      padding: 16px 24px;
      border-bottom: 1px solid var(--border);
      background: var(--card);
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
    }
    .brand { font-weight: 600; }
    .badge {
      font-size: 0.75rem;
      padding: 4px 10px;
      border-radius: 999px;
      background: rgba(161, 161, 170, 0.15);
      color: var(--text-muted);
      font-family: monospace;
      white-space: nowrap;
    }
    .badge.ok { background: rgba(34, 197, 94, 0.15); color: var(--ok); }
    .badge.bad { background: rgba(239, 68, 68, 0.15); color: var(--bad); }
    #chat {
      flex: 1;
      overflow-y: auto;
      padding: 24px;
      display: flex;
      flex-direction: column;
      gap: 16px;
      max-width: 860px;
      width: 100%;
      margin: 0 auto;
    }
    .msg {
      max-width: 85%;
      line-height: 1.6;
      font-size: 0.95rem;
    }
    .msg.user {
      align-self: flex-end;
      background: var(--primary);
      color: #fff;
      padding: 12px 18px;
      border-radius: 16px 16px 2px 16px;
      white-space: pre-wrap;
    }
    .msg.assistant {
      align-self: flex-start;
      background: var(--card);
      border: 1px solid var(--border);
      padding: 18px 20px;
      border-radius: 16px 16px 16px 2px;
      width: 100%;
    }
    .msg.assistant.error { border-color: rgba(239, 68, 68, 0.5); color: #fca5a5; }
    .msg.assistant.pending { color: var(--text-muted); font-style: italic; }
    .msg.assistant p { margin-bottom: 10px; }
    .msg.assistant p:last-child { margin-bottom: 0; }
    .msg.assistant ul, .msg.assistant ol { margin: 8px 0 12px 24px; }
    .msg.assistant li { margin-bottom: 4px; }
    .msg.assistant strong { color: #fff; }
    .msg.assistant pre {
      background: #000;
      padding: 12px;
      border-radius: 6px;
      overflow-x: auto;
      margin: 10px 0;
      font-family: monospace;
    }
    .msg.assistant code {
      background: #27272a;
      padding: 2px 5px;
      border-radius: 4px;
      font-family: monospace;
      font-size: 0.85em;
    }
    .files-list {
      margin-top: 14px;
      padding-top: 12px;
      border-top: 1px solid var(--border);
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }
    .files-label {
      width: 100%;
      font-size: 0.78rem;
      color: var(--text-muted);
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    .download-link {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      background: #1e293b;
      color: #f8fafc;
      text-decoration: none;
      padding: 6px 12px;
      border-radius: 6px;
      font-size: 0.85rem;
      border: 1px solid var(--border);
      font-family: monospace;
    }
    .download-link:hover { border-color: var(--primary); background: #334155; }
    footer {
      padding: 16px 24px;
      border-top: 1px solid var(--border);
      background: var(--card);
    }
    form {
      max-width: 860px;
      margin: 0 auto;
      display: flex;
      gap: 12px;
    }
    textarea {
      flex: 1;
      background: var(--bg);
      border: 1px solid var(--border);
      color: var(--text);
      padding: 12px 16px;
      border-radius: 8px;
      resize: none;
      height: 48px;
      font-family: inherit;
      outline: none;
      font-size: 0.95rem;
    }
    textarea:focus { border-color: var(--primary); }
    button {
      background: var(--primary);
      color: #fff;
      border: none;
      padding: 0 22px;
      border-radius: 8px;
      font-weight: 500;
      cursor: pointer;
      font-size: 0.95rem;
    }
    button:hover:not(:disabled) { background: var(--primary-hover); }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
  </style>
</head>
<body>
  <header>
    <div class="brand">RAG Assistant</div>
    <div class="badge" id="status">Checking API...</div>
  </header>

  <div id="chat">
    <div class="msg assistant">
      Ask a question about admissions. Answers are built from the local document
      knowledge base, and the documents used for the answer are attached below it
      for download.
    </div>
  </div>

  <footer>
    <form id="chat-form" onsubmit="sendQuery(event)">
      <textarea id="input" placeholder="Type your question..." onkeydown="handleKey(event)"></textarea>
      <button id="send-btn" type="submit">Send</button>
    </form>
  </footer>

  <script>
    const chat = document.getElementById('chat');
    const input = document.getElementById('input');
    const btn = document.getElementById('send-btn');
    const statusEl = document.getElementById('status');

    // Stable session id: stored in localStorage so the browser keeps sending
    // the same id after the web server restarts and the dialogue is remembered.
    function getSessionId() {
      let sid = localStorage.getItem('rag_session_id');
      if (sid) return sid;
      sid = (typeof crypto !== 'undefined' && crypto.randomUUID)
        ? crypto.randomUUID()
        : 'sess-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2);
      localStorage.setItem('rag_session_id', sid);
      return sid;
    }
    const sessionId = getSessionId();

    // Minimal standalone Markdown parser (no external libraries).
    function parseSimpleMarkdown(md) {
      if (!md) return '';
      let html = md
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/```([\\s\\S]*?)```/g, '<pre><code>$1</code></pre>')
        .replace(/`([^`]+)`/g, '<code>$1</code>')
        .replace(/\\*\\*([^\\*]+)\\*\\*/g, '<strong>$1</strong>')
        .replace(/\\*([^\\*]+)\\*/g, '<em>$1</em>')
        .replace(/^\\s*[-*]\\s+(.*)$/gm, '<li>$1</li>');

      html = html.replace(/(<li>.*<\\/li>)/s, '<ul>$1</ul>');
      html = html.split(/\\n\\n+/).map(p => {
        p = p.trim();
        if (p.startsWith('<ul>') || p.startsWith('<pre>')) return p;
        return `<p>${p.replace(/\\n/g, '<br>')}</p>`;
      }).join('');

      return html;
    }

    function handleKey(e) {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendQuery(e);
      }
    }

    function appendMsg(text, role) {
      const el = document.createElement('div');
      el.className = `msg ${role}`;
      el.textContent = text;
      chat.appendChild(el);
      chat.scrollTop = chat.scrollHeight;
      return el;
    }

    function renderFiles(container, files) {
      if (!files || !files.length) return;

      const box = document.createElement('div');
      box.className = 'files-list';

      const label = document.createElement('div');
      label.className = 'files-label';
      label.textContent = 'Source documents';
      box.appendChild(label);

      files.forEach(f => {
        const a = document.createElement('a');
        a.className = 'download-link';
        a.href = f.download_url;
        a.setAttribute('download', f.filename);
        a.textContent = '\\u2B07 ' + f.filename;
        if (f.heading) a.title = 'Section: ' + f.heading;
        box.appendChild(a);
      });

      container.appendChild(box);
    }

    async function refreshStatus() {
      try {
        const res = await fetch('/api/health');
        const data = await res.json();
        if (!data.online) {
          statusEl.textContent = 'RAG API offline';
          statusEl.className = 'badge bad';
        } else if (!data.llm_loaded || !data.db_loaded) {
          statusEl.textContent = 'RAG API starting...';
          statusEl.className = 'badge';
        } else {
          statusEl.textContent = data.redis_connected ? 'RAG API online - memory on' : 'RAG API online - memory off';
          statusEl.className = 'badge ok';
        }
      } catch (err) {
        statusEl.textContent = 'RAG API offline';
        statusEl.className = 'badge bad';
      }
    }

    async function sendQuery(e) {
      e.preventDefault();
      const query = input.value.trim();
      if (!query) return;

      appendMsg(query, 'user');
      input.value = '';
      btn.disabled = true;

      const aiMsg = appendMsg('Searching the knowledge base...', 'assistant');
      aiMsg.classList.add('pending');

      try {
        const res = await fetch('/api/ask', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ query, session_id: sessionId })
        });

        if (!res.ok) {
          throw new Error('HTTP ' + res.status + ': ' + res.statusText);
        }

        const data = await res.json();

        aiMsg.classList.remove('pending');
        if (data.error) {
          aiMsg.classList.add('error');
          aiMsg.textContent = data.answer;
        } else {
          aiMsg.innerHTML = parseSimpleMarkdown(data.answer || 'No answer found.');
          renderFiles(aiMsg, data.files);
        }
      } catch (err) {
        aiMsg.classList.remove('pending');
        aiMsg.classList.add('error');
        aiMsg.textContent = 'Error: ' + err.message;
      } finally {
        btn.disabled = false;
        chat.scrollTop = chat.scrollHeight;
        refreshStatus();
      }
    }

    refreshStatus();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def get_index():
    return HTMLResponse(content=HTML_PAGE)


@app.get("/api/health")
async def api_health():
    """Short status of the RAG API for the header badge."""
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


@app.post("/api/ask", response_model=QueryResponse)
async def ask_rag(req: QueryRequest):
    answer = ""
    files: List[FileMeta] = []
    is_error = False

    try:
        async with _api_client() as client:
            res = await client.post(
                RAG_API_URL,
                json={"query": req.query, "session_id": req.session_id},
            )

        if res.status_code == 200:
            data = res.json()
            answer = (
                data.get("answer")
                or data.get("response")
                or data.get("result")
                or str(data)
            )
            files = _files_from_sources(data.get("sources"))
        else:
            answer = _format_api_error(res)
            is_error = True
    except httpx.ConnectError:
        answer = (
            "Cannot connect to the RAG API on port 8000. "
            "Make sure run_api.py is running (it needs about a minute to load the models)."
        )
        is_error = True
    except Exception as e:
        answer = f"Connection error: {e}"
        is_error = True

    return QueryResponse(answer=answer, files=files, error=is_error)


@app.get("/api/download/{filename}")
async def download_file(filename: str):
    """Serve a source document: from the local data dir, else via the API."""
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    local_path = (DOCS_DIR / filename).resolve()
    try:
        local_path.relative_to(DOCS_DIR)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid filename")

    if local_path.is_file():
        media_type = mimetypes.guess_type(local_path.name)[0] or "application/octet-stream"
        return FileResponse(path=local_path, filename=local_path.name, media_type=media_type)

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

    media_type = res.headers.get("content-type", "application/octet-stream")
    return Response(
        content=res.content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
