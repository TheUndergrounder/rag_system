"""What the system knows about each source document, from its file name.

* **year**: the newest year in the name ("..._2025_2026.md" -> 2026), or None.
* **legacy**: archived guides ("..._Legacy.md", or "Archived" at the top of the file).
* **category**: which applicants the document is for (undergraduate, exchange,
  graduate, chinese_language, pre_university) or "general" for documents that
  apply to everyone.

Used to prefer newer documents, to warn about archived ones, to spot documents
that disagree, and to prefer documents for the applicant's own category.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

CATEGORIES = {
    "undergraduate": "undergraduate degree",
    "exchange": "exchange study",
    "graduate": "master's or PhD degree",
    "chinese_language": "Chinese language program",
    "pre_university": "pre-university program",
}

# Order matters: "Exchange_Graduate_Course_Catalogue" is an exchange document,
# and the intensive Chinese syllabus belongs to the exchange program.
_CATEGORY_PATTERNS = [
    ("exchange", re.compile(r"exchange|intensive_chinese", re.I)),
    ("pre_university", re.compile(r"pre[_-]?university", re.I)),
    ("chinese_language", re.compile(r"chinese_language", re.I)),
    ("graduate", re.compile(r"(?<!under)graduate", re.I)),
    ("undergraduate", re.compile(r"undergraduate|personal_statement", re.I)),
]

_LEGACY = re.compile(r"legacy|archiv", re.I)
_YEAR = re.compile(r"(?<!\d)(20\d{2})(?!\d)")


def _first_lines(source: str) -> str:
    """The first lines of a document in DATA_DIR, if it can be found (for 'Archived')."""
    try:
        from src.config import DATA_DIR
        root = Path(DATA_DIR)
        name = Path(source).name
        for path in [root / source, *root.rglob(name)]:
            if path.is_file():
                with path.open(encoding="utf-8", errors="ignore") as f:
                    return f.read(600)
    except Exception:
        pass
    return ""


@lru_cache(maxsize=512)
def doc_info(source: str) -> dict:
    """Year, archived flag and applicant category of one source file."""
    name = Path(str(source or "")).name
    years = [int(y) for y in _YEAR.findall(name)]
    legacy = bool(_LEGACY.search(name)) or bool(re.search(r"^>?\s*archived", _first_lines(source), re.I | re.M))
    category = "general"
    for key, pattern in _CATEGORY_PATTERNS:
        if pattern.search(name):
            category = key
            break
    return {"year": max(years) if years else None, "legacy": legacy, "category": category}


def sources_of(source_field: str) -> list[str]:
    """One chunk can come from several files: "a.md / b.md"."""
    return [s.strip() for s in str(source_field or "").split(" / ") if s.strip() and s.strip() != "unknown"]


def passage_info(metadata: dict) -> dict:
    """doc_info for a passage; with several files, the newest and least archived one counts."""
    infos = [doc_info(s) for s in sources_of((metadata or {}).get("source", ""))]
    if not infos:
        return {"year": None, "legacy": False, "category": "general"}
    infos.sort(key=lambda i: (i["legacy"], -(i["year"] or 0)))
    best = dict(infos[0])
    specific = [i["category"] for i in infos if i["category"] != "general"]
    best["category"] = specific[0] if specific else "general"
    return best


def freshness_key(metadata: dict) -> tuple:
    """Sort key: current documents first, then newer years."""
    info = passage_info(metadata)
    return (info["legacy"], -(info["year"] or 0))
