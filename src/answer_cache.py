"""Instant answers for questions that were asked before.

On a laptop CPU an answer takes 30-60 seconds, and applicants ask the same
things again and again ("What is the application fee?"). After a successful
answer, the result is kept in memory. A later question is served from the
cache when

* its words are the same (order, case, punctuation and filler words ignored), or
* its meaning is almost the same (embedding cosine >= ``CACHE_SIMILARITY``)
  **and** the details that change the answer are identical: numbers, semester,
  applicant category, campus and negations. "spring deadline" never gets the
  "fall deadline" answer even though the two sentences are very similar.

The key also contains the answer method and the switched-on features. Refusals,
clarifying questions and errors are never cached. The cache is emptied after
an index rebuild and whenever the staff answers change, so it never serves an
answer the current knowledge would not give.
"""
from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict

from src.keyword_search import tokenize

_CRITICAL = re.compile(
    r"\b(?:fall|autumn|winter|spring|summer|undergraduate|bachelor\w*|exchange|master\w*|ph\.?d|doctoral|graduate"
    r"|chinese|english|zhongguancun|liangxiang|zhuhai|xishan|not|no|never|without|except|under|over|both"
    r"|single|double|month\w*|year\w*|half|day\w*)\b|\d+",
    re.I,
)


def critical_terms(text: str) -> frozenset:
    return frozenset(m.group(0).lower() for m in _CRITICAL.finditer(text or ""))


def word_key(text: str) -> str:
    return " ".join(sorted(set(tokenize(text))))


class AnswerCache:
    def __init__(self, max_entries: int = 300, ttl_seconds: float = 7 * 24 * 3600, similarity: float = 0.95):
        self.max_entries, self.ttl, self.similarity = max_entries, ttl_seconds, similarity
        self._items: OrderedDict[str, dict] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    @staticmethod
    def _scope(mode: str, features: dict) -> str:
        flags = ",".join(sorted(k for k, v in (features or {}).items() if v and k != "answer_cache"))
        return f"{mode}|{flags}"

    def get(self, question: str, mode: str, features: dict, embed=None) -> dict | None:
        scope = self._scope(mode, features)
        key = f"{scope}|{word_key(question)}"
        now = time.time()
        with self._lock:
            for k in [k for k, v in self._items.items() if now - v["created_at"] > self.ttl]:
                del self._items[k]
            entry = self._items.get(key)
            match = "same words" if entry else None
            candidates = None if entry else [v for v in self._items.values() if v["scope"] == scope]
        if entry is None and candidates and embed is not None:
            try:
                vector = embed(question)
                crit = critical_terms(question)
                best, best_sim = None, 0.0
                for item in candidates:
                    if item["critical"] != crit or item.get("vector") is None:
                        continue
                    sim = _cosine(vector, item["vector"])
                    if sim > best_sim:
                        best, best_sim = item, sim
                if best is not None and best_sim >= self.similarity:
                    entry, match = best, f"similar question ({best_sim:.2f})"
            except Exception:
                entry = None
        with self._lock:
            if entry is None:
                self.misses += 1
                return None
            self.hits += 1
            entry["hits"] += 1
            self._items.move_to_end(entry["key"])
            return {"result": entry["result"], "match": match, "question": entry["question"],
                    "age_s": round(now - entry["created_at"]), "hits": entry["hits"]}

    def put(self, question: str, mode: str, features: dict, result: dict, embed=None) -> None:
        scope = self._scope(mode, features)
        key = f"{scope}|{word_key(question)}"
        vector = None
        if embed is not None:
            try:
                vector = embed(question)
            except Exception:
                vector = None
        with self._lock:
            self._items[key] = {"key": key, "scope": scope, "question": question, "critical": critical_terms(question),
                                "vector": vector, "result": result, "created_at": time.time(), "hits": 0}
            self._items.move_to_end(key)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)

    def clear(self) -> int:
        with self._lock:
            n = len(self._items)
            self._items.clear()
            return n

    def stats(self) -> dict:
        with self._lock:
            total = self.hits + self.misses
            return {"entries": len(self._items), "hits": self.hits, "misses": self.misses,
                    "hit_rate": round(self.hits / total, 3) if total else None,
                    "top": sorted(({"question": v["question"].split("\n")[0][:160], "hits": v["hits"]}
                                   for v in self._items.values()), key=lambda x: -x["hits"])[:10]}


def _cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0
