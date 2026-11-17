"""Keyword search (BM25) and hybrid fusion with the meaning-based search.

The embedding model finds passages with a similar *meaning*, but it is weak on
exact tokens: fee amounts, years, course codes, "IELTS", "CSCA", "X1 visa".
BM25 scores passages by the exact words they share with the question, weighted
by how rare each word is. The two ranked lists are merged with Reciprocal Rank
Fusion (RRF): a passage gets 1 / (60 + rank) from each list it appears in, so
passages found by both searches rise to the top. The reranker then scores the
merged list as before.

Pure Python, no extra dependency. The index is built from the passages that are
already in ChromaDB, so it always matches the vector index.
"""
from __future__ import annotations

import math
import re
from collections import Counter

STOPWORDS = frozenset("""
a an the and or but if then than of to in on at by for from with without about into over under
is are was were be been being am do does did done have has had having can could should would will
shall may might must i me my we our you your he she it its they them their this that these those
what which who whom whose when where why how there here as so not no yes also just only very
please tell give show want need know let get any some all each per such up out
""".split())

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def _stem(word: str) -> str:
    """A very light English stemmer: fees -> fee, applying -> apply, studies -> study."""
    if word.isdigit() or len(word) <= 3:
        return word
    for suffix, replacement in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            if suffix == "es" and not word.endswith(("ses", "xes", "ches", "shes")):
                return word[:-1]
            return word[: len(word) - len(suffix)] + replacement
    return word


def tokenize(text: str) -> list[str]:
    """Lowercase word and number tokens; "1,800" -> "1800", stopwords removed."""
    tokens = []
    for raw in _TOKEN.findall((text or "").lower()):
        if re.fullmatch(r"\d{1,3}(,\d{3})+", raw):
            raw = raw.replace(",", "")
        raw = raw.strip(".,")
        if not raw or raw in STOPWORDS:
            continue
        tokens.append(_stem(raw))
    return tokens


class BM25:
    """Okapi BM25 over a fixed list of documents (k1=1.5, b=0.75)."""

    def __init__(self, docs: list, k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        self.tfs = []
        df = Counter()
        lengths = []
        for doc in docs:
            tokens = tokenize(getattr(doc, "page_content", "") + " " + str((doc.metadata or {}).get("heading", "")))
            tf = Counter(tokens)
            self.tfs.append(tf)
            df.update(tf.keys())
            lengths.append(len(tokens))
        self.lengths = lengths
        self.avgdl = (sum(lengths) / len(lengths)) if lengths else 0.0
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = [t for t in set(tokenize(query)) if t in self.idf]
        out = []
        for tf, length in zip(self.tfs, self.lengths):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * length / (self.avgdl or 1))
            for t in terms:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            out.append(s)
        return out

    def search(self, query: str, k: int) -> list:
        """Top-k documents with a positive score, best first."""
        scored = [(s, i) for i, s in enumerate(self.scores(query)) if s > 0]
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [self.docs[i] for _, i in scored[:k]]


def doc_key(doc) -> str:
    """Identity of a passage across the two searches."""
    if getattr(doc, "id", None):
        return str(doc.id)
    meta = doc.metadata or {}
    return f"{meta.get('source', '')}|{doc.page_content[:200]}"


def rrf_fuse(*ranked_lists: list, k: int, c: int = 60) -> list:
    """Reciprocal Rank Fusion of several ranked lists, top-k unique documents."""
    scores, first = {}, {}
    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked, 1):
            key = doc_key(doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (c + rank)
            first.setdefault(key, doc)
    order = sorted(scores, key=lambda key: -scores[key])
    return [first[key] for key in order[:k]]


class KeywordIndex:
    """BM25 over every passage in the vector store; rebuilt after an index rebuild."""

    def __init__(self):
        self._bm25 = None
        self._size = None

    def reset(self) -> None:
        self._bm25 = None

    def _load(self, vectordb):
        records = vectordb.get(include=["documents", "metadatas"])
        texts = records.get("documents") or []
        metas = records.get("metadatas") or []
        ids = records.get("ids") or [None] * len(texts)
        try:
            from langchain_core.documents import Document
        except Exception:  # pragma: no cover - only without langchain
            Document = None
        docs = []
        for text, meta, doc_id in zip(texts, metas, ids):
            if Document is not None:
                try:
                    docs.append(Document(page_content=text or "", metadata=meta or {}, id=doc_id))
                    continue
                except TypeError:
                    pass
            from types import SimpleNamespace
            docs.append(SimpleNamespace(page_content=text or "", metadata=meta or {}, id=doc_id))
        return BM25(docs)

    def search(self, vectordb, query: str, k: int) -> list:
        if self._bm25 is None:
            self._bm25 = self._load(vectordb)
        return self._bm25.search(query, k)

    @property
    def size(self) -> int:
        return len(self._bm25.docs) if self._bm25 else 0
