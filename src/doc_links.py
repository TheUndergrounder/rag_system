"""Requests for a whole document: "Can I have the complete file?", "Send me a link to the form".

The model cannot attach files, and the search returns passages, not documents.
So a request for a complete form or template is answered directly: the link to
download the document from this site, plus the official BIT download address
when one of the documents gives it (e.g. the Physical Examination Record PDF).
The document is found by its name in the question or, for "that form", in the
earlier conversation.
"""
from __future__ import annotations

import re
from pathlib import Path

from src.config import DATA_DIR

WANTS_FILE = re.compile(
    r"\b(?:download|links?|pdf|docx?)\b"
    r"|\b(?:complete|full|entire|whole|original|blank|empty)\s+(?:[\w-]+\s+){0,4}(?:file|form|document|template|version|copy)\b"
    r"|\b(?:send|give|share|attach)\s+(?:me\s+)?(?:the|a|this|that)\s+(?:[\w-]+\s+){0,5}(?:file|form|document|template)\b"
    r"|\bcan i (?:have|get|see)\s+(?:the|a|this|that)\s+(?:[\w-]+\s+){0,5}(?:file|form|document|template)\b"
    r"|\bwhere (?:can|do) i (?:find|get|download)\s+(?:the|a|this|that)\s+(?:[\w-]+\s+){0,5}(?:file|form|document|template)\b",
    re.I,
)
NOT_FILE = re.compile(r"\bwebsite\b.*\bapply\b|\bapply\b.*\bwebsite\b|\bvideo\b|\bfile size\b", re.I)

# Other names people use for each document (the file name and title are used as well).
ALIASES = {
    "01_": ["admission book", "admission guide", "admission brochure", "undergraduate admission", "admissions handbook"],
    "02_": ["personal statement", "statement template", "personal statement form", "personal statement template"],
    "03_": ["scholarship application form", "scholarship form", "new-student scholarship", "new student scholarship",
            "scholarship application"],
    "04_": ["physical examination", "medical record", "medical form", "health form", "medical examination",
            "health check form", "physical exam", "foreigner physical", "medical check"],
    "11_": ["exchange fact sheet", "fact sheet", "exchange guide"],
    "12_": ["course catalogue", "course catalog", "course list", "exchange catalogue", "list of courses"],
}
_STOP = set("the a an and or of to in for at by with bit form file document template full complete pdf new".split())


def _title(path: Path) -> str:
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                return line[2:].strip()
    except OSError:
        pass
    return path.stem.split("_", 1)[-1].replace("_", " ")


def documents(data_dir: str | None = None) -> list[dict]:
    out = []
    for path in sorted(Path(data_dir or DATA_DIR).glob("*.md")):
        aliases = next((names for prefix, names in ALIASES.items() if path.name.startswith(prefix)), [])
        out.append({"file": path.name, "title": _title(path), "aliases": aliases})
    return out


def _score(text: str, doc: dict) -> float:
    low = text.casefold().replace("-", " ")
    best = 0.0
    for alias in doc["aliases"]:
        if alias.replace("-", " ") in low:
            best = max(best, 2.0 + len(alias) / 100)
    words = {w for w in re.findall(r"[a-z]+", (doc["title"] + " " + doc["file"]).casefold()) if w not in _STOP and len(w) > 2}
    asked = {w for w in re.findall(r"[a-z]+", low) if w not in _STOP}
    if words:
        best = max(best, len(words & asked) / len(words) * 1.5)
    return best


def find_document(texts: list[str], data_dir: str | None = None) -> dict | None:
    """The document named in the first text that names one (the question, then earlier turns)."""
    docs = documents(data_dir)
    for text in texts:
        scored = sorted(((_score(text, d), d) for d in docs), key=lambda x: -x[0])
        if scored and scored[0][0] >= 1.0:
            return scored[0][1]
    return None


def official_urls(doc: dict, data_dir: str | None = None) -> list[str]:
    """Official BIT download addresses given for this document in the other documents."""
    names = [doc["title"].split("(")[0].strip().casefold()] + [a.casefold() for a in doc["aliases"]]
    urls = []
    for path in sorted(Path(data_dir or DATA_DIR).glob("*.md")):
        if path.name == doc["file"]:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        for line in text.splitlines():
            low = line.casefold()
            if any(n and n in low for n in names) and re.search(r"https?://\S+\.(?:pdf|docx?)\b", line):
                for url in re.findall(r"https?://\S+?\.(?:pdf|docx?)\b", line):
                    if url not in urls:
                        urls.append(url)
    return urls


def answer(question: str, history_texts: list[str], data_dir: str | None = None) -> dict | None:
    """{"answer", "file", "title"} when the question asks for a whole document, else None."""
    plain = (question or "").split("\nContext for the request:")[0]
    if not WANTS_FILE.search(plain) or NOT_FILE.search(plain):
        return None
    doc = find_document([plain] + list(reversed(history_texts or [])) + [question], data_dir)
    if doc is None:
        return None
    lines = [f"Here is the complete document **{doc['title']}**: [download {doc['file']}](/download/{doc['file']}) "
             f"(you can also open it in **Official documents** at the top of the page)."]
    urls = official_urls(doc, data_dir)
    if urls:
        lines.append("")
        lines.append("The official BIT version can be downloaded here: " + ", ".join(urls))
    return {"answer": "\n".join(lines), "file": doc["file"], "title": doc["title"]}
