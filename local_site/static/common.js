/* Shared helpers for all pages: a small Markdown renderer (lists, tables,
   bold, links, citations), API calls, theme, toasts, method descriptions and
   the "how was this answered" pipeline view. No libraries. */
(function () {
  "use strict";

  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  /* ---------------- Markdown ---------------- */

  function inline(text, opts) {
    // text is already HTML-escaped
    let s = text;
    const codes = [];
    s = s.replace(/`([^`]+)`/g, (m, c) => { codes.push(c); return "\u0000" + (codes.length - 1) + "\u0000"; });
    s = s.replace(/\[([^\]]+)\]\(((?:https?:\/\/|\/|#)[^)\s]+)\)/g, (m, label, url) =>
      `<a href="${url.replace(/^\/download\//, "/api/download/")}"${/^https?:/.test(url) ? ' target="_blank" rel="noopener"' : (/^\/download\//.test(url) ? " download" : "")}>${label}</a>`);
    s = s.replace(/(^|[\s(])((?:https?:\/\/)[^\s<)]+[^\s<).,;:])/g, (m, pre, url) =>
      `${pre}<a href="${url}" target="_blank" rel="noopener">${url}</a>`);
    s = s.replace(/(^|[\s(])([\w.+-]+@[\w-]+(?:\.[\w-]+)+)/g, (m, pre, mail) => `${pre}<span class="mail">${mail}</span>`);
    s = s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/__(.+?)__/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^\w*])\*(?!\s)([^*]+?)\*(?!\w)/g, "$1<em>$2</em>");
    if (opts && opts.cite) {
      s = s.replace(/\[(\s*\d+(?:\s*[,–-]\s*\d+)*\s*)\]/g, (m, nums) =>
        nums.split(/[,–-]/).map((n) => n.trim()).filter(Boolean).map((n) => opts.cite(+n)).join(""));
    }
    s = s.replace(/\u0000(\d+)\u0000/g, (m, i) => `<code>${codes[+i]}</code>`);
    return s;
  }

  function isTableSep(line) { return /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(line); }
  function splitRow(line) {
    let t = line.trim();
    if (t.startsWith("|")) t = t.slice(1);
    if (t.endsWith("|")) t = t.slice(0, -1);
    return t.split("|").map((c) => c.trim());
  }

  function renderMarkdown(src, opts) {
    const lines = esc(String(src ?? "").replace(/\r\n?/g, "\n")).split("\n");
    const out = [];
    let i = 0;
    const listRe = /^(\s*)([-*+•]|\d+[.)])\s+(.*)$/;

    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) { i++; continue; }

      if (/^\s*```/.test(line)) {
        const buf = []; i++;
        while (i < lines.length && !/^\s*```/.test(lines[i])) buf.push(lines[i++]);
        i++;
        out.push(`<pre><code>${buf.join("\n")}</code></pre>`);
        continue;
      }
      const h = line.match(/^\s*(#{1,6})\s+(.*?)\s*#*\s*$/);
      if (h) {
        const level = Math.min(4, h[1].length + (opts && opts.shiftHeadings ? 1 : 0));
        const id = opts && opts.headingIds ? ` id="${slug(h[2])}"` : "";
        out.push(`<h${level}${id}>${inline(h[2], opts)}</h${level}>`);
        i++; continue;
      }
      if (/^\s*([-*_])\s*\1\s*\1[\s\1]*$/.test(line)) { out.push("<hr>"); i++; continue; }
      if (line.includes("|") && i + 1 < lines.length && isTableSep(lines[i + 1])) {
        const head = splitRow(line); i += 2;
        const rows = [];
        while (i < lines.length && lines[i].includes("|") && lines[i].trim()) rows.push(splitRow(lines[i++]));
        out.push(`<div class="table-wrap"><table><thead><tr>${head.map((c) => `<th>${inline(c, opts)}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${head.map((_, k) => `<td>${inline(r[k] ?? "", opts)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`);
        continue;
      }
      if (/^\s*&gt;/.test(line)) {
        const buf = [];
        while (i < lines.length && /^\s*&gt;/.test(lines[i])) buf.push(lines[i++].replace(/^\s*&gt;\s?/, ""));
        out.push(`<blockquote>${renderMarkdown(buf.join("\n").replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&#39;/g, "'"), opts)}</blockquote>`);
        continue;
      }
      if (listRe.test(line)) {
        // Nested lists by indentation.
        const items = [];
        while (i < lines.length && (listRe.test(lines[i]) || (lines[i].trim() && /^\s{2,}/.test(lines[i]) && items.length))) {
          const m = lines[i].match(listRe);
          if (m) items.push({ indent: m[1].replace(/\t/g, "    ").length, ordered: /\d/.test(m[2]), text: m[3] });
          else items[items.length - 1].text += " " + lines[i].trim();
          i++;
        }
        let pos = 0;
        while (pos < items.length) { const built = buildList(items, pos, opts); out.push(built.html); pos = built.next; }
        continue;
      }
      const buf = [];
      while (i < lines.length && lines[i].trim() && !listRe.test(lines[i]) && !/^\s*(#{1,6}\s|```|&gt;)/.test(lines[i])
             && !(lines[i].includes("|") && i + 1 < lines.length && isTableSep(lines[i + 1]))) buf.push(lines[i++].trim());
      out.push(`<p>${inline(buf.join("<br>"), opts)}</p>`);
    }
    return out.join("");
  }

  function buildList(items, start, opts) {
    const base = items[start].indent;
    const tag = items[start].ordered ? "ol" : "ul";
    let html = `<${tag}>`;
    let i = start;
    while (i < items.length && items[i].indent >= base
           && !(items[i].indent === base && items[i].ordered !== items[start].ordered)) {
      if (items[i].indent > base) {
        const nested = buildList(items, i, opts);
        html = html.replace(/<\/li>$/, nested.html + "</li>");
        i = nested.next; continue;
      }
      html += `<li>${inline(items[i].text, opts)}</li>`;
      i++;
    }
    return { html: html + `</${tag}>`, next: i };
  }

  function slug(text) {
    return String(text).replace(/<[^>]+>/g, "").toLowerCase().replace(/&[a-z#0-9]+;/g, "").replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
  }

  /* ---------------- API ---------------- */

  async function api(path, options = {}) {
    const opts = { credentials: "same-origin", ...options };
    if (opts.json !== undefined) {
      opts.method = opts.method || "POST";
      opts.headers = { "Content-Type": "application/json", ...(opts.headers || {}) };
      opts.body = JSON.stringify(opts.json);
      delete opts.json;
    }
    const res = await fetch(path, opts);
    let data = null;
    try { data = await res.json(); } catch { data = null; }
    if (!res.ok) {
      const message = (data && (data.detail || data.error)) || `Request failed (${res.status})`;
      const err = new Error(typeof message === "string" ? message : JSON.stringify(message));
      err.status = res.status;
      throw err;
    }
    return data;
  }

  /* ---------------- Small UI helpers ---------------- */

  function toast(text, ms = 3200) {
    const el = document.createElement("div");
    el.className = "toast"; el.textContent = text;
    document.body.appendChild(el);
    setTimeout(() => el.remove(), ms);
  }

  const store = {
    get(k, d) { try { const v = localStorage.getItem(k); return v === null ? d : JSON.parse(v); } catch { return d; } },
    set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch {} },
  };

  function initTheme(button) {
    const saved = store.get("rag.theme", null);
    if (saved) document.documentElement.dataset.theme = saved;
    if (!button) return;
    button.addEventListener("click", () => {
      const dark = document.documentElement.dataset.theme
        ? document.documentElement.dataset.theme === "dark"
        : matchMedia("(prefers-color-scheme: dark)").matches;
      document.documentElement.dataset.theme = dark ? "light" : "dark";
      store.set("rag.theme", document.documentElement.dataset.theme);
      document.dispatchEvent(new Event("themechange"));
    });
  }

  const fmtMs = (ms) => ms == null ? "–" : ms < 1000 ? Math.round(ms) + " ms" : (ms >= 10000 ? (ms / 1000).toFixed(0) : (ms / 1000).toFixed(1)) + " s";
  const fmtDate = (t) => {
    if (!t) return "–";
    const d = new Date(t * 1000), now = new Date();
    const same = d.toDateString() === now.toDateString();
    return same ? d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : d.toLocaleDateString([], { day: "numeric", month: "short" }) + " " + d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  };
  const docTitle = (name) => String(name || "").split("/").pop().replace(/\.(md|txt|pdf|docx)$/i, "").replace(/^\d+_/, "").replace(/_/g, " ");
  const color = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  const MODES = [
    { id: "baseline", name: "Baseline", short: "Search by meaning, rerank, answer.",
      long: "Finds passages whose meaning is close to the question, scores each one with a second model (reranker) and answers from the best passages. Fast and reliable; the reference method." },
    { id: "rewrite", name: "Rewrite", short: "Rewrites the question before searching.",
      long: "The language model first turns the question into a clearer search query. Helps with vague or very short questions; costs one extra model call." },
    { id: "hyde", name: "HyDE", short: "Imagines an answer passage and searches with it.",
      long: "Hypothetical Document Embeddings: the model writes what an answer passage might look like and searches with that text. Can find passages that use different words than the question." },
    { id: "agentic", name: "Agentic", short: "Checks its own answer and may search again.",
      long: "Answers like Baseline, then checks whether the answer is really supported. If not, it narrows the passage or searches once more. Slowest, but catches some mistakes." },
    { id: "graph", name: "Graph", short: "Follows a knowledge graph of admissions facts.",
      long: "Uses a hand-built graph of 329 admissions entities (programs, fees, deadlines and how they connect) to find the right passages, plus the normal search." },
    { id: "llm_only", name: "LLM only", short: "The model alone, without documents.",
      long: "The same language model answers from its own knowledge, with no documents. This is the comparison point for research question 1: how much the documents help." },
  ];
  const modeInfo = (id) => MODES.find((m) => m.id === id) || { id, name: id || "–", short: "", long: "" };

  /* ---------------- Pipeline view ---------------- */
  const STEPS = [
    ["context_ms", "Context", "#7a8a83"], ["intent_ms", "Topic check", "#2f5d8a"], ["cache_ms", "Cache", "#c7a24a"],
    ["retrieve_ms", "Search", "#046a38"], ["keyword_ms", "Keywords", "#3fa36c"],
    ["rerank_ms", "Rerank", "#b8892b"], ["generate_ms", "Answer", "#7a4fa3"], ["refine_ms", "Self-check", "#b3403a"],
    ["check_ms", "Fact check", "#2a8c8c"],
  ];

  function scoreChart(passages, threshold, max = 8) {
    const list = (passages || []).filter((p) => p.score != null).slice(0, max);
    if (!list.length) return "";
    const w = 360, rowH = 24, top = 20, h = top + list.length * rowH + 20, left = 132, right = 40, bw = w - left - right;
    const x = (v) => left + Math.max(0, Math.min(1, v)) * bw;
    const rows = list.map((p, k) => {
      const y = top + k * rowH, pass = threshold == null || p.score >= threshold;
      const label = docTitle(p.source);
      return `<text x="0" y="${y + 14}">${esc(label.length > 22 ? label.slice(0, 21) + "…" : label)}</text>
        <rect x="${left}" y="${y + 4}" width="${bw}" height="12" rx="6" fill="var(--line)"/>
        <rect x="${left}" y="${y + 4}" width="${Math.max(2, x(p.score) - left)}" height="12" rx="6" fill="${pass ? "var(--green)" : "var(--muted)"}" opacity="${pass ? 1 : .45}"/>
        <text x="${w - 2}" y="${y + 14}" text-anchor="end" class="strong">${p.score.toFixed(2)}</text>`;
    }).join("");
    const tx = threshold == null ? null : x(threshold);
    const line = tx == null ? "" : `<line x1="${tx}" x2="${tx}" y1="${top - 4}" y2="${h - 16}" stroke="var(--gold)" stroke-width="2" stroke-dasharray="3 3"/><text x="${tx - 4}" y="11" style="fill:var(--gold)">threshold ${threshold}</text>`;
    const ticks = [0, 0.5, 1].map((v) => `<text x="${x(v)}" y="${h - 3}" text-anchor="middle">${v}</text>`).join("");
    return `<svg class="chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="Relevance score of each passage">${rows}${ticks}${line}</svg>`;
  }

  function timeBar(timings) {
    const t = timings || {};
    const keys = STEPS.filter(([k]) => t[k] != null);
    if (!keys.length) return "";
    const sum = keys.reduce((a, [k]) => a + t[k], 0) || 1;
    return `<div class="timebar">${keys.map(([k, n, c]) => `<span style="width:${(t[k] / sum) * 100}%;background:${c}" title="${n} ${fmtMs(t[k])}"></span>`).join("")}</div>
      <div class="legend">${keys.map(([k, n, c]) => `<span><i style="background:${c}"></i>${n} <b class="num">${fmtMs(t[k])}</b></span>`).join("")}</div>`;
  }

  /* Account button in the band: "Sign in" for guests, a menu (My account, Admin console, Sign out) when signed in. */
  const ACCOUNT_ICONS = {
    user: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/></svg>',
    gear: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z"/></svg>',
    chart: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/></svg>',
    chat: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1.1-4.6A8 8 0 1 1 21 12z"/></svg>',
    out: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4M16 17l5-5-5-5M21 12H9"/></svg>',
    chev: '<svg class="chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="m6 9 6 6 6-6"/></svg>',
  };
  function accountMenu(el, user, { onSignOut, here } = {}) {
    if (!el) return;
    if (!user) {
      el.innerHTML = `<a class="ghost" href="/login">${ACCOUNT_ICONS.user}<span class="txt">Sign in</span></a>`;
      return;
    }
    const initial = esc((user.name || user.email || "?").trim().charAt(0));
    el.className = "acct";
    el.innerHTML = `<button class="ghost" type="button" aria-haspopup="menu" aria-expanded="false"><span class="avatar">${initial}</span><span class="txt">${esc(user.name)}</span>${ACCOUNT_ICONS.chev}</button>
      <div class="acct-menu" role="menu" hidden>
        <div class="who"><b>${esc(user.name)}</b><span>${esc(user.email || (user.role === "admin" ? "Administrator" : ""))}</span></div>
        ${here !== "chat" ? `<a role="menuitem" href="/">${ACCOUNT_ICONS.chat}Ask a question</a>` : ""}
        ${here !== "account" ? `<a role="menuitem" href="/account">${ACCOUNT_ICONS.gear}My account</a>` : ""}
        ${user.role === "admin" && here !== "admin" ? `<a role="menuitem" href="/admin">${ACCOUNT_ICONS.chart}Admin console</a>` : ""}
        <button role="menuitem" type="button" class="danger" data-signout>${ACCOUNT_ICONS.out}Sign out</button>
      </div>`;
    const button = el.querySelector("button"), menu = el.querySelector(".acct-menu");
    const close = () => { menu.hidden = true; button.setAttribute("aria-expanded", "false"); };
    button.addEventListener("click", (e) => { e.stopPropagation(); menu.hidden = !menu.hidden; button.setAttribute("aria-expanded", String(!menu.hidden)); });
    document.addEventListener("click", (e) => { if (!el.contains(e.target)) close(); });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") close(); });
    menu.querySelector("[data-signout]").addEventListener("click", async () => {
      await api("/api/auth/logout", { method: "POST" });
      if (onSignOut) onSignOut(); else location.href = "/";
    });
  }

  window.RAG = { accountMenu, esc, renderMarkdown, slug, api, toast, store, initTheme, fmtMs, fmtDate, docTitle, color, MODES, modeInfo, scoreChart, timeBar, STEPS };
})();
