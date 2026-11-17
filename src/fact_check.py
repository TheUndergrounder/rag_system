"""Sentence-by-sentence fact check of a generated answer.

The answer is split into statements: sentences, list items and table rows.
Each factual statement is checked against the passages the model was given:

1. **Numbers** (fees, dates, scores, credits, ages): every number in the
   statement must appear in one of the passages (or in the user's question).
   An invented number is the most harmful hallucination for applicants, and
   this check is exact, so such statements are *removed* from the answer.
2. **Support score**: the cross-encoder reranker scores the statement against
   the passage(s) it cites (all passages if it cites none). Below
   ``FACT_SUPPORT_THRESHOLD`` the statement is kept but marked "weak".

Greetings, lead-ins ending with ":" and other non-factual sentences are not
checked. The result is shown to the user ("5 of 5 statements found in the
sources") and logged, so the share of supported statements can be measured
on the benchmark.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

_CITATION = re.compile(r"\[(\d+)\]")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_COURTESY = re.compile(
    r"^(good luck|hope (this|that) helps|feel free|let me know|you'?re welcome|happy to help|"
    r"i hope|please (contact|check|note that you can)|best of luck|have a (great|nice))",
    re.I,
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9*\"(])")
_ABBREVIATIONS = re.compile(r"\b(e\.g|i\.e|etc|approx|no|vs|Dr|Mr|Ms|St)\.$", re.I)


def normalize_numbers(text: str) -> set[str]:
    """Numbers in a text: "1,800" -> "1800", "3.0" -> "3", "15th" -> "15"."""
    out = set()
    for raw in _NUMBER.findall(text or ""):
        value = raw
        if re.fullmatch(r"\d{1,3}(,\d{3})+", value):
            value = value.replace(",", "")
        value = value.replace(",", ".")
        if re.fullmatch(r"\d+\.0+", value):
            value = value.split(".")[0]
        value = value.lstrip("0") or "0"
        out.add(value)
    return out


def _plain(text: str) -> str:
    text = _CITATION.sub("", text)
    text = re.sub(r"\*\*|__|`", "", text)
    return re.sub(r"\s+", " ", text).strip(" -|")


@dataclass
class Statement:
    text: str            # as written in the answer (Markdown)
    plain: str           # without Markdown and citations
    cites: list[int]
    line: int            # line index in the answer
    kind: str            # sentence | item | row
    status: str = "skipped"
    score: float | None = None
    missing: list[str] = field(default_factory=list)


def split_statements(answer: str) -> list[Statement]:
    """Statements of a Markdown answer, with the line each one is on."""
    lines = (answer or "").split("\n")
    out: list[Statement] = []
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith(">"):
            continue
        if stripped.startswith("|"):
            if re.fullmatch(r"\|?[\s:|-]+\|?", stripped):
                continue  # separator row
            nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
            if re.fullmatch(r"\|?[\s:|-]+\|?", nxt) and "-" in nxt:
                continue  # header row
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            text = " | ".join(c for c in cells if c)
            out.append(Statement(stripped, _plain(text), [int(n) for n in _CITATION.findall(text)], i, "row"))
            continue
        item = re.match(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$", line)
        if item:
            body = item.group(3)
            out.append(Statement(body, _plain(body), [int(n) for n in _CITATION.findall(body)], i, "item"))
            continue
        # A paragraph line: split into sentences, keeping abbreviations together.
        parts, buffer = [], ""
        for piece in _SENTENCE_SPLIT.split(stripped):
            buffer = f"{buffer} {piece}".strip() if buffer else piece
            if not _ABBREVIATIONS.search(buffer):
                parts.append(buffer)
                buffer = ""
        if buffer:
            parts.append(buffer)
        for part in parts:
            out.append(Statement(part, _plain(part), [int(n) for n in _CITATION.findall(part)], i, "sentence"))
    return out


def is_factual(statement: Statement) -> bool:
    plain = statement.plain
    if not plain or plain.endswith(":") or _COURTESY.search(plain):
        return False
    words = re.findall(r"[A-Za-z]{3,}", plain)
    return bool(_NUMBER.search(plain)) or len(words) >= 4


def check_answer(answer: str, passages: list[str], *, question: str = "", scorer=None,
                 threshold: float = 0.1, remove_unsupported: bool = True) -> tuple[str, dict]:
    """Check every statement; returns (answer without unsupported statements, report).

    ``passages`` are the texts given to the model, in citation order ([1] is
    passages[0]). ``scorer(pairs)`` returns a 0..1 support score for each
    (statement, passage) pair; without it only the numbers are checked.
    """
    start = time.perf_counter()
    statements = split_statements(answer)
    known_numbers = set().union(*(normalize_numbers(p) for p in passages)) if passages else set()
    known_numbers |= normalize_numbers(question)
    factual = [s for s in statements if is_factual(s)]

    for s in factual:
        missing = sorted(normalize_numbers(s.plain) - known_numbers, key=lambda v: (len(v), v))
        # Citation markers and list numbers are not facts.
        s.missing = [m for m in missing if not (len(m) == 1 and s.kind == "item" and s.plain.startswith(m))]
        s.status = "unsupported" if s.missing else "supported"

    # Support scores for the statements whose numbers were found.
    to_score = [s for s in factual if s.status == "supported"]
    if scorer is not None and to_score and passages:
        pairs, owners = [], []
        for s in to_score:
            cited = [n for n in s.cites if 1 <= n <= len(passages)]
            for n in cited or range(1, len(passages) + 1):
                pairs.append([s.plain, passages[n - 1]])
                owners.append(s)
        try:
            scores = list(scorer(pairs))
            best: dict[int, float] = {}
            for s, score in zip(owners, scores):
                best[id(s)] = max(best.get(id(s), 0.0), float(score))
            for s in to_score:
                s.score = round(best.get(id(s), 0.0), 3)
                if s.score < threshold:
                    s.status = "weak"
        except Exception:
            pass

    new_answer = answer
    removed = [s for s in factual if s.status == "unsupported"]
    if remove_unsupported and removed:
        lines = answer.split("\n")
        for s in removed:
            if s.kind in ("item", "row"):
                lines[s.line] = None
            elif lines[s.line] is not None:
                lines[s.line] = lines[s.line].replace(s.text, "").strip()
        kept = [l for l in lines if l is not None]
        new_answer = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()

    report = {
        "checked": len(factual),
        "supported": sum(s.status == "supported" for s in factual),
        "weak": sum(s.status == "weak" for s in factual),
        "removed": len(removed) if remove_unsupported else 0,
        "unsupported": len(removed),
        "threshold": threshold,
        "statements": [
            {"text": s.plain, "status": s.status, "score": s.score, "missing": s.missing, "cites": s.cites}
            for s in factual
        ],
        "ms": round((time.perf_counter() - start) * 1000, 1),
    }
    return new_answer, report


def has_content(answer: str) -> bool:
    """Whether anything factual is left after removing statements."""
    return any(is_factual(s) for s in split_statements(answer))
