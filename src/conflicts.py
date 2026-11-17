"""Spot outdated and contradicting documents instead of guessing between them.

The document folder mixes the 2026 admission books with archived ("Legacy")
portal guides, and the same fee can appear in several documents. This module:

* **adjusts scores**: passages from archived guides lose a little relevance
  (``LEGACY_PENALTY``), and passages written for another applicant category
  than the user's lose more (``CATEGORY_PENALTY``), so current documents for
  the right group are preferred when both are relevant;
* **labels documents** for the prompt (year, archived, verified staff answer);
* **finds contradictions** between the selected passages: the same fee for the
  same group (and the same period, degree level, teaching language, room type)
  with amounts that do not overlap in two different documents. The newest
  document wins, and the user is told that the documents disagree;
* **flags outdated sources** when an answer uses an archived guide.
"""
from __future__ import annotations

import re

from src.doc_meta import passage_info, sources_of

LEGACY_PENALTY = 0.85
CATEGORY_PENALTY = 0.6
# Scholarship tables list what a scholarship *covers* ("University accommodation: Yes",
# "Tuition: 50% of tuition"); they answer cost questions wrongly unless the user asks
# about scholarships.
SCHOLARSHIP_PENALTY = 0.6
_SCHOLARSHIP_SECTION = re.compile(r"scholarship|\bprize\b", re.I)
_ASKS_ABOUT_FUNDING = re.compile(r"scholarship|\bprize|grant|funding|funded|stipend|\bfree\b|cover|waive|financial aid|csc\b", re.I)

TOPICS = {
    "application fee": r"application fee",
    "tuition": r"tuition",
    "accommodation": r"accommodation|dorm\w*|room",
    "health insurance": r"insurance",
    "residence permit": r"residence permit|residential permit",
    "physical examination": r"physical exam\w*|medical check",
    "deposit": r"deposit",
    "stipend": r"stipend|living allowance",
}
_TOPIC_RE = re.compile("|".join(f"(?P<t{i}>{p})" for i, p in enumerate(TOPICS.values())), re.I)
_TOPIC_NAMES = list(TOPICS)
_MONEY = re.compile(
    r"(?:CNY|RMB|¥|yuan)\s*(\d[\d,]*(?:\s*[-–]\s*\d[\d,]*)?)|(\d[\d,]*(?:\s*[-–]\s*\d[\d,]*)?)\s*(?:CNY|RMB|yuan)",
    re.I)
_PERIODS = [("half year", r"half[- ]a?[- ]?year|semester|6 months"), ("year", r"per year|/\s*year|a year|annual|yearly"),
            ("month", r"month"), ("day", r"per day|/\s*day|a day|daily")]
_QUALIFIERS = {
    "master": r"master", "phd": r"ph\.?\s?d|doctoral", "bachelor": r"bachelor|undergraduate",
    "english-taught": r"english[- ]taught", "chinese-taught": r"chinese[- ]taught",
    "degree": r"(?<!non-)\bdegree program", "non-degree": r"non-degree",
    "single": r"single", "double": r"double|2 people|two people|2-person", "triple": r"3 people|three people|3-person",
    "quad": r"4 people|four people|4-person", "zhongguancun": r"zhongguancun", "liangxiang": r"liangxiang",
    "zhuhai": r"zhuhai", "online": r"online", "scholarship": r"scholarship|prize",
}


def _range(text: str) -> tuple[float, float]:
    nums = [float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*", text)]
    return (min(nums), max(nums))


def _context_tags(text: str) -> tuple[str | None, frozenset]:
    period = next((name for name, p in _PERIODS if re.search(p, text, re.I)), None)
    quals = frozenset(name for name, p in _QUALIFIERS.items() if re.search(p, text, re.I))
    return period, quals


def _lines(text: str) -> list[str]:
    """Plain lines; table cells get their column header in front ("Application fee: CNY 500")."""
    out, header = [], None
    rows = (text or "").split("\n")
    for i, row in enumerate(rows):
        s = row.strip()
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if all(re.fullmatch(r":?-+:?", c or "-") for c in cells):
                continue
            nxt = rows[i + 1].strip() if i + 1 < len(rows) else ""
            if re.fullmatch(r"\|?[\s:|-]+\|?", nxt) and "-" in nxt:
                header = cells
                continue
            if header and len(header) == len(cells):
                # Every cell that is not an amount describes the row (campus, room type, item).
                label = " ".join(c for c in cells if not _MONEY.search(c))
                out.extend(f"{label} {h}: {c}" for h, c in zip(header, cells) if _MONEY.search(c))
            else:
                out.append(" ".join(cells))
        else:
            header = None if not s else header
            if s:
                out.append(s)
    return out


def extract_facts(text: str) -> list[tuple]:
    """(topic, period, qualifiers, (low, high)) for every amount of money in a passage."""
    facts = []
    for line in _lines(text):
        amounts = list(_MONEY.finditer(line))
        for n, money in enumerate(amounts):
            before = line[: money.start()]
            topics = list(_TOPIC_RE.finditer(before))
            if not topics:
                continue
            last = topics[-1]
            topic = _TOPIC_NAMES[int(last.lastgroup[1:])]
            # Qualifiers and period: from the topic (or the previous amount) to this
            # amount, plus what follows it up to the next amount or ";".
            prev_end = amounts[n - 1].end() if n else 0
            leading = line[max(last.start(), prev_end): money.start()].split(";")[-1]
            next_start = amounts[n + 1].start() if n + 1 < len(amounts) else len(line)
            trailing = line[money.end(): min(next_start, money.end() + 30)].split(";")[0]
            if len(amounts) == 1:
                window = line  # one amount on the line (e.g. a table row): the whole line describes it
            else:
                window = (line[last.start(): last.end()] + " " if prev_end > last.start() else "") + leading + money.group(0) + trailing
            period, quals = _context_tags(window)
            facts.append((topic, period, quals, _range(money.group(1) or money.group(2))))
    return facts


def _overlap(a, b) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def _fmt(r) -> str:
    lo, hi = (f"{int(v):,}" if v == int(v) else str(v) for v in r)
    return f"CNY {lo}" if lo == hi else f"CNY {lo}–{hi}"


def label(metadata: dict) -> dict:
    """What the prompt and the UI say about a passage's document."""
    metadata = metadata or {}
    if metadata.get("type") == "staff":
        return {"kind": "staff", "year": None, "legacy": False, "category": "general",
                "note": f"verified answer from the BIT admissions office ({metadata.get('date', '')})".strip()}
    info = passage_info(metadata)
    if info["legacy"]:
        note = "archived older guide; may be outdated"
    elif info["year"]:
        note = f"current document ({info['year']})"
    else:
        note = ""
    return {"kind": "document", **info, "note": note}


def adjust(ranked: list[tuple], profile: dict | None, *, legacy: bool = True, category: bool = True,
           question: str | None = None) -> list[tuple]:
    """Lower the scores of archived documents, of documents for another applicant
    group, and of scholarship sections when the question is not about scholarships.

    Returns [(doc, score, note)] sorted by the adjusted score.
    """
    wanted = (profile or {}).get("category")
    funding_question = bool(question and _ASKS_ABOUT_FUNDING.search(question.split("\nContext")[0]))
    out = []
    for doc, score in ranked:
        note = ""
        if score is not None:
            meta = doc.metadata or {}
            info = label(meta)
            factor = 1.0
            if legacy and info.get("legacy"):
                factor *= LEGACY_PENALTY
                note = "archived guide"
            if category and wanted and info.get("category") not in ("general", wanted, None):
                factor *= CATEGORY_PENALTY
                note = (note + ", " if note else "") + f"for {info['category'].replace('_', ' ')} applicants"
            if (legacy and question is not None and not funding_question and meta.get("type") != "staff"
                    and (_SCHOLARSHIP_SECTION.search(str(meta.get("heading", "")))
                         or _SCHOLARSHIP_SECTION.search(str(meta.get("source", ""))))):
                factor *= SCHOLARSHIP_PENALTY
                note = (note + ", " if note else "") + "scholarship section"
            if factor != 1.0:
                score = score * factor
        out.append((doc, score, note))
    out.sort(key=lambda item: -(item[1] if item[1] is not None else 1.0))
    return out


def _source_name(meta: dict) -> str:
    if (meta or {}).get("type") == "staff":
        return "BIT admissions office"
    return " / ".join(sources_of((meta or {}).get("source", ""))) or "unknown"


def find_conflicts(selected_docs: list) -> list[dict]:
    """Contradicting amounts between different documents among the selected passages."""
    by_key: dict[tuple, dict[str, dict]] = {}
    for position, doc in enumerate(selected_docs, 1):
        meta = doc.metadata or {}
        info = label(meta)
        group = info.get("category") or "general"
        name = _source_name(meta)
        for topic, period, quals, value in extract_facts(doc.page_content):
            key = (topic, period, quals, group)
            entry = by_key.setdefault(key, {}).setdefault(name, {
                "source": name, "values": [], "legacy": info.get("legacy", False), "year": info.get("year"),
                "staff": info["kind"] == "staff", "passage": position})
            entry["values"].append(value)
    conflicts = []
    for (topic, period, quals, group), docs in by_key.items():
        names = list(docs)
        clash = False
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = docs[names[i]]["values"], docs[names[j]]["values"]
                if not any(_overlap(x, y) for x in a for y in b):
                    clash = True
        if not clash:
            continue
        ordered = sorted(docs.values(), key=lambda d: (not d["staff"], d["legacy"], -(d["year"] or 0)))
        what = topic + (f" per {period}" if period else "")
        if quals:
            what += " (" + ", ".join(sorted(quals)) + ")"
        conflicts.append({
            "topic": what,
            "group": group,
            "values": [{"source": d["source"], "value": ", ".join(_fmt(v) for v in d["values"]),
                        "legacy": d["legacy"], "year": d["year"], "staff": d["staff"], "passage": d["passage"]}
                       for d in ordered],
            "preferred": ordered[0]["source"],
        })
    return conflicts


def outdated_sources(selected_docs: list) -> list[str]:
    names = []
    for doc in selected_docs:
        meta = doc.metadata or {}
        if label(meta).get("legacy"):
            for s in sources_of(meta.get("source", "")):
                if s not in names:
                    names.append(s)
    return names


def prompt_notes(conflicts: list[dict]) -> list[str]:
    """Short instructions for the model about contradicting documents."""
    notes = []
    for c in conflicts:
        best = c["values"][0]
        others = "; ".join(f"[{v['passage']}] says {v['value']}" for v in c["values"][1:])
        notes.append(f"The documents disagree about the {c['topic']}: [{best['passage']}] says {best['value']} "
                     f"and is the most recent or official source; {others}. Use [{best['passage']}] and mention "
                     f"briefly that an older document gives a different amount.")
    return notes
