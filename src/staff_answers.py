"""Verified answers from the study department ("the assistant learns from staff").

When the assistant cannot answer a question, it goes to the admin inbox. When
an admin replies and ticks "Teach the assistant", the question and the reply are
saved here as a verified answer. Each answer is then processed like a document:
split into chunks (one chunk for a short answer) and added to the same vector
index and keyword index as the documents, with the source "BIT admissions
office" and its date. So every retrieval mode finds it, it goes through the
same reranker and threshold, and it is cited in the answer. Each unanswered
question therefore makes the assistant better.

The answers are stored in one JSON file (``STAFF_ANSWERS_PATH``), which is the
source of truth: after an index rebuild, or when an answer is added, edited or
deleted, the staff chunks in the index are replaced from this file.
"""
from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from src.keyword_search import BM25, rrf_fuse

STAFF_SOURCE = "BIT admissions office"


CHUNK_CHARS = 900


def split_answer(answer: str, size: int = CHUNK_CHARS) -> list[str]:
    """Paragraph-based chunks of at most ``size`` characters (long paragraphs are cut at sentences)."""
    pieces, current = [], ""
    for para in [p.strip() for p in (answer or "").split("\n\n") if p.strip()]:
        while len(para) > size:
            cut = para.rfind(". ", 0, size)
            cut = cut + 1 if cut > size // 3 else size
            pieces.append(para[:cut].strip())
            para = para[cut:].strip()
        if current and len(current) + len(para) + 2 > size:
            pieces.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        pieces.append(current)
    return pieces or [answer or ""]


class _Entry:
    """One chunk of a staff answer as a passage (duck-typed like a LangChain Document)."""

    def __init__(self, item: dict, part: str | None = None, n: int = 0, total: int = 1):
        self.id = f"staff-{item['id']}-{n}"
        date = datetime.fromtimestamp(item.get("updated_at") or item["created_at"], tz=timezone.utc).strftime("%Y-%m-%d")
        label = f" (part {n + 1} of {total})" if total > 1 else ""
        self.page_content = (f"Section: Verified answer from the BIT admissions office ({date})\n"
                             f"Question: {item['question']}\nAnswer{label}: {part if part is not None else item['answer']}")
        self.metadata = {"source": STAFF_SOURCE, "heading": item["question"], "type": "staff",
                         "staff_id": item["id"], "date": date, "chunk": n}

    def model_copy(self, update=None):
        copy = _Entry.__new__(_Entry)
        copy.__dict__.update(self.__dict__)
        copy.__dict__.update(update or {})
        return copy


def _as_document(entry: _Entry):
    try:
        from langchain_core.documents import Document
        return Document(page_content=entry.page_content, metadata=entry.metadata, id=entry.id)
    except Exception:
        return entry


class StaffAnswers:
    def __init__(self, path: str | os.PathLike, embed=None):
        self.path = Path(path)
        self.embed = embed  # callable(list[str]) -> list[vector], optional
        self._lock = threading.Lock()
        self._items: list[dict] | None = None
        self._index = None
        self._vectors: dict[int, list[float]] = {}
        self.version = 0

    # --- storage ------------------------------------------------------------------------
    def _load(self) -> list[dict]:
        if self._items is None:
            try:
                self._items = json.loads(self.path.read_text(encoding="utf-8")).get("answers", [])
            except FileNotFoundError:
                self._items = []
            except Exception:
                self._items = []
        return self._items

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"answers": self._items}, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)
        self._index = None
        self.version += 1

    def list(self) -> list[dict]:
        with self._lock:
            return [dict(i) for i in self._load()]

    def add(self, question: str, answer: str, *, author: str = "admin", escalation_id: int | None = None) -> dict:
        question, answer = (question or "").strip(), (answer or "").strip()
        if not question or not answer:
            raise ValueError("Both the question and the answer are needed.")
        with self._lock:
            items = self._load()
            now = time.time()
            item = {"id": max((i["id"] for i in items), default=0) + 1, "question": question[:1000],
                    "answer": answer[:4000], "author": author, "escalation_id": escalation_id,
                    "active": True, "created_at": now, "updated_at": now, "used": 0}
            items.append(item)
            self._save()
            return dict(item)

    def update(self, item_id: int, **changes) -> dict:
        with self._lock:
            for item in self._load():
                if item["id"] == item_id:
                    for key in ("question", "answer", "active"):
                        if changes.get(key) is not None:
                            item[key] = changes[key].strip() if isinstance(changes[key], str) else changes[key]
                    if not item["question"] or not item["answer"]:
                        raise ValueError("Both the question and the answer are needed.")
                    item["updated_at"] = time.time()
                    self._vectors.pop(item_id, None)
                    self._save()
                    return dict(item)
        raise KeyError(item_id)

    def delete(self, item_id: int) -> None:
        with self._lock:
            items = self._load()
            before = len(items)
            self._items = [i for i in items if i["id"] != item_id]
            if len(self._items) == before:
                raise KeyError(item_id)
            self._vectors.pop(item_id, None)
            self._save()

    def mark_used(self, item_ids: list[int]) -> None:
        if not item_ids:
            return
        with self._lock:
            for item in self._load():
                if item["id"] in item_ids:
                    item["used"] = item.get("used", 0) + 1
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps({"answers": self._items}, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass

    # --- chunks for the index ---------------------------------------------------------------
    def documents(self) -> list:
        """Every active staff answer as index chunks (ids "staff-<id>-<n>")."""
        out = []
        for item in self.list():
            if not item.get("active", True):
                continue
            parts = split_answer(item["answer"])
            out.extend(_as_document(_Entry(item, part, n, len(parts))) for n, part in enumerate(parts))
        return out

    def sync_index(self, vectordb) -> int:
        """Replace the staff chunks in the vector index with the current answers.

        Returns the number of staff chunks now in the index. Staff answers are
        few, so removing and re-adding all of them is simple and cheap.
        """
        if vectordb is None or not hasattr(vectordb, "add_documents"):
            return 0
        try:
            existing = vectordb.get(where={"type": "staff"}).get("ids") or []
        except Exception:
            existing = []
        if existing:
            vectordb.delete(ids=list(existing))
        docs = self.documents()
        if docs:
            vectordb.add_documents(docs, ids=[d.id for d in docs])
        return len(docs)

    # --- search (fallback when the index cannot store staff chunks) ------------------------
    def search(self, query: str, k: int = 2) -> list:
        """The k staff answers closest to the question (keywords + meaning), as passages."""
        with self._lock:
            active = [i for i in self._load() if i.get("active", True)]
            if not active:
                return []
            if self._index is None or len(self._index[0]) != len(active):
                entries = [_Entry(i) for i in active]
                self._index = (entries, BM25(entries))
            entries, bm25 = self._index
            missing = [i for i in active if i["id"] not in self._vectors]
        keyword = bm25.search(query, k)
        lists = [keyword]
        if self.embed is not None:
            try:
                if missing:
                    vectors = self.embed([f"{i['question']}\n{i['answer']}" for i in missing])
                    for i, v in zip(missing, vectors):
                        self._vectors[i["id"]] = list(v)
                q = self.embed([query])[0]
                scored = []
                for entry in entries:
                    v = self._vectors.get(entry.metadata["staff_id"])
                    if v is not None:
                        dot = sum(a * b for a, b in zip(q, v))
                        norm = (sum(a * a for a in q) ** 0.5) * (sum(b * b for b in v) ** 0.5) or 1.0
                        scored.append((dot / norm, entry))
                scored.sort(key=lambda pair: -pair[0])
                lists.append([e for _, e in scored[:k]])
            except Exception:
                pass
        return [_as_document(e) for e in rrf_fuse(*lists, k=k)]
