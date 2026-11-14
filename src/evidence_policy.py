"""Source-aware evidence selection and verified complete-form links."""
import math
import os
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from langchain_core.documents import Document

_STOP = set(
    "a an and are as at be bit by can could do does for from has have how i in is it me my of on or "
    "please should so that the their these this to university what when where which who with would "
    "you your student students applicant applicants beijing institute technology international "
    "undergraduate degree exchange english taught complete full required requirement apply applying "
    "application admission admissions about".split()
)


def _words(text):
    return {word.removesuffix("s") for word in re.findall(r"[a-z]+", text.lower().replace("_", " "))
            if word not in _STOP}


def _compatible(question, metadata):
    exchange = bool(re.search(r"\bexchange\b|\bvisiting student", question, re.I))
    degree = bool(re.search(r"\bdegree\b|\bbachelor|\bundergraduate", question, re.I))
    comparison = exchange and degree and bool(re.search(r"\b(?:versus|vs|compare|difference|both)\b", question, re.I))
    if comparison or not (exchange or degree):
        return True
    opposite = "undergraduate" if exchange else "exchange"
    return not all(opposite in name for name in metadata.get("source", "").lower().split(" / "))


def _link_only(question):
    locating = bool(re.search(
        r"\b(?:where\b.{0,80}\b(?:download|find|get)|(?:give|send|provide|share)\b.{0,50}\blink|download link|link to)\b",
        question, re.I,
    ))
    content = bool(re.search(r"\band\s+(?:what|which|how|who|when|does|do|must|should)\b", question, re.I))
    return locating and not content


class EvidenceCatalog:
    """Cache indexed source metadata; rebuild this catalog when the index changes."""

    def __init__(self, vectordb, source_dir, *, selection=None):
        self.selection = selection or os.getenv("RAG_CONTEXT_SELECTION", "augment")
        if self.selection not in {"reranked", "augment"}:
            raise ValueError(f"Unsupported context selection: {self.selection!r}")
        self.source_dir = Path(source_dir).resolve()
        records = vectordb.get(include=["documents", "metadatas"])
        self.docs = {
            key: Document(id=key, page_content=text, metadata=metadata or {})
            for key, text, metadata in zip(records["ids"], records["documents"], records["metadatas"], strict=True)
            if text
        }
        by_source = {}
        for doc in self.docs.values():
            source = doc.metadata.get("source", "")
            if " / " not in source:
                by_source.setdefault(source, []).append(doc)
        self.forms = {}
        for source, docs in by_source.items():
            title = source.replace("_", " ")
            headings = [doc.metadata.get("heading", "") for doc in docs]
            standalone_titles = [line.strip() for doc in docs for line in doc.page_content.splitlines()
                                 if len(line.strip()) < 180 and not line.lstrip().startswith(("|", "Section:", "###"))]
            if re.search(r"\b(?:template|physical examination record)\b", title, re.I) or any(
                re.search(r"\b(?:application form|medical form)\b", heading, re.I) for heading in headings
            ) or any(
                re.match(r"application form\b", line, re.I) for line in standalone_titles
            ):
                self.forms[source] = _words(title) - {"md", "txt", "pdf", "doc", "docx", "template"}
        self.heading_counts = Counter(term for doc in self.docs.values()
                                      for term in _words(doc.metadata.get("heading", "")))
        self.order_keys = {key: hashlib.sha256(json.dumps(
            [doc.page_content, doc.metadata], sort_keys=True).encode()).hexdigest()[:20]
            for key, doc in self.docs.items()}

    def form_source(self, question):
        if not re.search(r"\b(?:form|template|record|personal statement)\b", question, re.I):
            return None
        matches = sorted(((len(_words(question) & terms), source) for source, terms in self.forms.items()),
                         reverse=True)
        if not matches or matches[0][0] < 2 or (len(matches) > 1 and matches[0][0] == matches[1][0]):
            return None
        return matches[0][1]

    def form_link(self, question):
        source = self.form_source(question)
        if not source or not _link_only(question) or Path(source).name != source:
            return None
        path = (self.source_dir / source).resolve()
        if path.parent != self.source_dir or not path.is_file():
            return None
        doc = next((doc for doc in self.docs.values() if doc.metadata.get("source") == source), None)
        return (f"The complete form is available here: /download/{source}", [(doc, None)]) if doc else None

    def select(self, question, ranked, threshold=.04, top_k=3):
        """Keep the reranked prefix; optional supplements never replace it.

        ``top_k`` is the primary passage count. Augmentation can add at most
        another ``top_k`` passages, using the same relevance threshold.
        Verified complete-form links are handled separately by ``form_link``.
        """
        if top_k <= 0:
            return [], "ranked"
        selected, seen = [], set()

        def identity(doc):
            return doc.id or hashlib.sha256(json.dumps(
                [doc.page_content, doc.metadata], sort_keys=True).encode()).hexdigest()

        for doc, score in ranked:
            key = identity(doc)
            if key not in seen and (score is None or score >= threshold):
                selected.append((doc, score))
                seen.add(key)
                if len(selected) == top_k:
                    break
        if self.selection == "reranked":
            return selected, "ranked"
        supplemental, route = self._supplemental(question, ranked, threshold, top_k)
        added = False
        for doc, score in supplemental:
            key = identity(doc)
            if key not in seen and (score is None or score >= threshold):
                selected.append((doc, score))
                seen.add(key)
                added = True
                if len(selected) == 2 * top_k:
                    break
        return selected, "ranked+" + route if added else "ranked"

    def _supplemental(self, question, ranked, threshold=.04, top_k=3):
        """Find optional form/heading evidence without controlling the primary set."""
        source = self.form_source(question)
        if source:
            scoped = [doc for doc in self.docs.values() if source in doc.metadata.get("source", "").split(" / ")]
            if sum(len(doc.page_content) for doc in scoped) <= 6500:
                return [(doc, None) for doc in scoped], "named_form"
        allowed = [(doc, score) for doc, score in ranked if _compatible(question, doc.metadata)]
        pool = {doc.id: doc for doc, _ in allowed}
        numeric = [(doc.id, 1.0 if score is None else score) for doc, score in allowed]
        scores = {doc.id: score for doc, score in allowed}
        selected = [key for key, score in numeric[:top_k] if score >= threshold]
        query = _words(question)

        def heading_score(key):
            return sum(math.log1p(len(self.docs) / (1 + self.heading_counts[term]))
                       for term in _words(self.docs[key].metadata.get("heading", "")) & query)

        anchors = sorted(((heading_score(key), self.order_keys[key], key)
                          for key, score in numeric if score >= .01), reverse=True)
        if not anchors or anchors[0][0] < 2.5:
            return [(pool[key], scores[key]) for key in selected], "ranked"
        anchor = anchors[0][2]
        chosen = [anchor]
        covered = _words(self.docs[anchor].page_content) & query
        for key, score in numeric:
            if key in chosen or score < threshold:
                continue
            novel = (_words(self.docs[key].page_content) & query) - covered
            if novel:
                chosen.append(key)
                covered |= novel
            if len(chosen) == top_k:
                break
        return [(pool[key], scores[key]) for key in chosen], "heading_coverage"


def merge_candidates(primary, original):
    """Keep both retrieval views before reranking; do not replace the original query."""
    merged, seen = [], set()
    for doc in [*primary, *original]:
        key = doc.id or (doc.metadata.get("source"), doc.page_content)
        if key not in seen:
            merged.append(doc)
            seen.add(key)
    return merged


def normalize_single_source_references(answer, source_count):
    """Repair outer passage citations only when there is one possible passage."""
    if source_count != 1:
        return answer
    # Leave bracketed years and long identifiers untouched.
    return re.sub(r"\[\s*\d{1,2}(?:\s*,\s*\d{1,2})*\s*\]", "[1]", answer)
