from pathlib import Path
from typing import List

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

RAG_API_URL = "http://127.0.0.1:8000/query"
DATA_DIR = Path(__file__).resolve().parent / "data"

app = FastAPI(title="RAG LAN Web Client")


class QueryRequest(BaseModel):
    query: str


class FileMeta(BaseModel):
    filename: str
    download_url: str


class QueryResponse(BaseModel):
    answer: str
    files: List[FileMeta] = []


HTML_PAGE = """<!DOCTYPE html>
<html lang="ru">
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
    }
    .badge {
      font-size: 0.75rem;
      padding: 4px 10px;
      border-radius: 999px;
      background: rgba(34, 197, 94, 0.15);
      color: #22c55e;
      font-family: monospace;
    }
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
    button:disabled { opacity: 0.5; cursor: not-allowed; }
  </style>
</head>
<body>
  <header>
    <div style="font-weight: 600;">RAG Assistant</div>
    <div class="badge">LAN Online</div>
  </header>

  <div id="chat">
    <div class="msg assistant">Задайте вопрос. Ответ будет сформирован на основе базы знаний.</div>
  </div>

  <footer>
    <form id="chat-form" onsubmit="sendQuery(event)">
      <textarea id="input" placeholder="Введите ваш запрос..." onkeydown="handleKey(event)"></textarea>
      <button id="send-btn" type="submit">Отправить</button>
    </form>
  </footer>

  <script>
    const chat = document.getElementById('chat');
    const input = document.getElementById('input');
    const btn = document.getElementById('send-btn');

    // Автономный парсер Markdown без сторонних внешних библиотек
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

    async function sendQuery(e) {
      e.preventDefault();
      const query = input.value.trim();
      if (!query) return;

      appendMsg(query, 'user');
      input.value = '';
      btn.disabled = true;

      const aiMsg = appendMsg('Поиск информации...', 'assistant');

      try {
        const res = await fetch('/api/ask', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ query })
        });

        if (!res.ok) {
          throw new Error('HTTP ' + res.status + ': ' + res.statusText);
        }

        const data = await res.json();

        // Используем встроенный парсер
        aiMsg.innerHTML = parseSimpleMarkdown(data.answer || 'Ответ не найден.');

        if (data.files && data.files.length > 0) {
          const filesBox = document.createElement('div');
          filesBox.className = 'files-list';
          data.files.forEach(f => {
            const a = document.createElement('a');
            a.className = 'download-link';
            a.href = f.download_url;
            a.download = f.filename;
            a.textContent = '⬇ ' + f.filename;
            filesBox.appendChild(a);
          });
          aiMsg.appendChild(filesBox);
        }
      } catch (err) {
        aiMsg.innerHTML = `<span style="color: #ef4444;">Ошибка: ${err.message}</span>`;
      } finally {
        btn.disabled = false;
        chat.scrollTop = chat.scrollHeight;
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
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def get_index():
    return HTMLResponse(content=HTML_PAGE)


@app.post("/api/ask", response_model=QueryResponse)
async def ask_rag(req: QueryRequest):
    raw_answer = ""
    downloadable_files = []

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            res = await client.post(RAG_API_URL, json={"query": req.query})
            if res.status_code == 200:
                data = res.json()
                raw_answer = (
                        data.get("answer")
                        or data.get("response")
                        or data.get("result")
                        or str(data)
                )
            else:
                raw_answer = f"RAG API вернул ошибку ({res.status_code}): {res.text}"
    except httpx.ConnectError:
        raw_answer = "Не удалось подключиться к RAG API на порту 8000. Проверьте, запущен ли run_api.py."
    except Exception as e:
        raw_answer = f"Ошибка связи с сервером: {str(e)}"

    # Прикрепляем доступные файлы из каталога data/
    if DATA_DIR.exists():
        for f in DATA_DIR.iterdir():
            if f.is_file() and not f.name.startswith("."):
                downloadable_files.append(
                    FileMeta(
                        filename=f.name,
                        download_url=f"/api/download/{f.name}",
                    )
                )

    return QueryResponse(answer=raw_answer, files=downloadable_files)


@app.get("/api/download/{filename}")
async def download_file(filename: str):
    safe_path = (DATA_DIR / filename).resolve()
    if (
            not str(safe_path).startswith(str(DATA_DIR))
            or not safe_path.exists()
            or not safe_path.is_file()
    ):
        raise HTTPException(status_code=404, detail="Файл не найден")

    return FileResponse(
        path=safe_path,
        filename=filename,
        media_type="application/octet-stream",
    )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)