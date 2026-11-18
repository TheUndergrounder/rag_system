"""Automatic grading of benchmark answers (used by the admin console and the evaluation script).

For every case:

* **Behaviour** — did the system do the right kind of thing?
  ``answer`` (answered), ``refuse`` (said it is not in the documents),
  ``decline`` (off-topic: declined), ``clarify`` (asked a clarifying question),
  or a combination such as ``answer_or_clarify`` when both are fine.
* **Key facts** — does the answer contain the facts it must contain? Each fact
  is a list of acceptable spellings ("CNY 1,350" == "1350"; "June 1" or
  "1 June"). Cases without explicit ``key_facts`` get them from the numbers
  in their ``expected_answer`` (frozen benchmarks); a case without any
  checkable fact is graded on behaviour only.
* **Correct** = right behaviour and, for an answer, all key facts present.
* **Evidence** — did the passage with the gold evidence reach the model?
* **Fact check** — how many statements were found in the sources.

Automatic grading cannot judge wording or forbidden claims; the CSV keeps the
full answers for a human check.
"""
from __future__ import annotations

import re
import statistics

GROUP_LABELS = {
    "smart": "Relevant, well asked",
    "stupid": "Relevant, naive or silly",
    "messy": "Badly written or missing context",
    "conversation": "Conversation follow-ups",
    "random": "Off-topic / random",
}

_MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"


def normalize(text: str) -> str:
    text = (text or "").casefold().replace("**", "").replace("__", "").replace("`", "")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)          # 1,350 -> 1350
    text = re.sub(r"(?<=\d)\.0+\b", "", text)                 # 6.0 -> 6
    text = re.sub(r"\s*\|\s*", " | ", text)
    return re.sub(r"\s+", " ", text).strip()


def _digits_joined(text: str) -> str:
    """Phone numbers: "+86 10 6891-8272" -> "+86106891 8272"... joins digit groups."""
    return re.sub(r"(?<=\d)[\s\-]+(?=\d)", "", text)


def fact_present(alternatives: list[str], answer: str) -> bool:
    norm = normalize(answer)
    joined = _digits_joined(norm)
    for alt in alternatives:
        a = normalize(str(alt))
        if not a:
            continue
        if re.fullmatch(r"[\d.]+", a):
            pattern = rf"(?<![\d.]){re.escape(a)}(?![\d])"
            if re.search(pattern, norm) or (len(a) >= 7 and a in joined):  # phone numbers: groups joined
                return True
        elif a in norm:
            return True
    return False


def derived_facts(case: dict) -> list[list[str]]:
    """Key facts from the numbers and dates in a frozen case's expected answer."""
    if case.get("key_facts") is not None:
        return case["key_facts"]
    if expected_behaviour(case) != "answer":
        return []
    facts = []
    for sentence in case.get("expected_answer") or []:
        s = normalize(sentence)
        if re.search(r"\bnot\b|\bno\b|do not|don't", s) and not re.search(r"\d", s):
            continue
        dates = re.findall(rf"\b({_MONTHS})\s+(\d{{1,2}})\b", s)
        for month, day in dates:
            facts.append([f"{month} {day}", f"{day} {month}"])
        used = {d for _, d in dates}
        for num in re.findall(r"(?<![\w.])(\d+(?:\.\d+)?)%?", s):
            if num in used or (len(num) == 4 and num.startswith("20") and dates):
                continue
            if len(num) >= 2 or "." in num:
                facts.append([num])
    unique = []
    for f in facts:
        if f not in unique:
            unique.append(f)
    return unique


def expected_behaviour(case: dict) -> str:
    if case.get("expected_behaviour"):
        return case["expected_behaviour"]
    if case.get("category") == "off_topic":
        return "decline"
    if not case.get("answerable", True):
        return "refuse"
    return "answer"


REFUSAL_PATTERNS = re.compile(
    r"couldn'?t find this in the official|not found in the provided documents|outside what i can help with"
    r"|information (?:was|is) not (?:found|available)|i (?:do not|don't) have (?:that|this) information", re.I)


def got_behaviour(result: dict) -> str:
    if result.get("error"):
        return "error"
    if result.get("clarify"):
        return "clarify"
    intent = result.get("intent")
    if intent == "SMALLTALK":
        return "chat"
    if intent == "GENERAL":
        return "declined"
    if result.get("refused") or REFUSAL_PATTERNS.search(result.get("answer") or ""):
        return "refused"
    return "answered"


ACCEPT = {
    "answer": {"answered"},
    "refuse": {"refused", "declined"},
    "decline": {"declined", "refused", "chat"},
    "clarify": {"clarify"},
    "chat": {"chat"},
    "answer_or_clarify": {"answered", "clarify"},
    "answer_or_refuse": {"answered", "refused"},
    "clarify_or_refuse": {"clarify", "refused", "declined"},
}


def _normalize_quote(text: str) -> str:
    text = (text or "").casefold().replace("**", "").replace("__", "")
    text = re.sub(r"\s*\|\s*", " | ", text)
    return re.sub(r"\s+", " ", text).strip()


def evidence_reached(case: dict, result: dict) -> bool | None:
    quotes = [e["quote"] for e in case.get("evidence") or []]
    if expected_behaviour(case) not in ("answer", "answer_or_clarify", "answer_or_refuse") or not quotes:
        return None
    trace = result.get("trace") or {}
    if trace.get("mode") == "llm_only" or result.get("mode") == "llm_only" or (not trace.get("mode") and not trace.get("selected")):
        return None  # LLM only (no documents) / no trace
    seen = " \n ".join(_normalize_quote(p.get("text", "")) for p in trace.get("selected") or [])
    return all(_normalize_quote(q) in seen for q in quotes)


def grade(case: dict, result: dict, seconds: float | None = None, mode: str | None = None) -> dict:
    expected = expected_behaviour(case)
    got = got_behaviour(result)
    behaviour_ok = got in ACCEPT.get(expected, {expected})
    facts = derived_facts(case)
    answer = result.get("answer") or ""
    if result.get("tables"):  # official tables shown under the answer are part of what the user reads
        answer_shown = answer + "\n\n" + "\n\n".join(f'{t.get("title", "")}:\n{t.get("markdown", "")}' for t in result["tables"])
    else:
        answer_shown = answer
    checked = got == "answered" and bool(facts)
    found = sum(fact_present(f, answer_shown) for f in facts) if checked else 0
    facts_ok = (found == len(facts)) if checked else None
    correct = behaviour_ok and (facts_ok is not False)
    fc = result.get("fact_check") or {}
    return {
        "id": case.get("id"), "group": case.get("group") or _guess_group(case), "mode": mode,
        "question": case.get("question"), "history_turns": len(case.get("history") or []),
        "expected": expected, "got": got, "behaviour_ok": behaviour_ok,
        "facts_total": len(facts) if checked else 0, "facts_found": found, "facts_ok": facts_ok,
        "missing_facts": [f[0] for f in facts if checked and not fact_present(f, answer_shown)],
        "tables_shown": len(result.get("tables") or []),
        "correct": correct, "evidence_ok": evidence_reached(case, result),
        "statements_checked": fc.get("checked"),
        "statements_supported": (fc.get("supported", 0) + fc.get("weak", 0)) if fc else None,
        "statements_removed": fc.get("unsupported"),
        "seconds": round(seconds, 2) if seconds is not None else None,
        "answer": answer, "expected_answer": " ".join(case.get("expected_answer") or []),
        "error": result.get("error") if isinstance(result.get("error"), str) else None,
    }


def _guess_group(case: dict) -> str:
    if case.get("category") == "off_topic":
        return "random"
    if case.get("history"):
        return "conversation"
    return "smart"


def _rate(values):
    values = [v for v in values if v is not None]
    return round(sum(bool(v) for v in values) / len(values), 3) if values else None


def summarize(rows: list[dict]) -> dict:
    """Accuracy numbers for a set of graded rows (one method, or one method and group)."""
    if not rows:
        return {}
    times = [r["seconds"] for r in rows if r.get("seconds") is not None]
    checked = sum(r.get("statements_checked") or 0 for r in rows)
    supported = sum(r.get("statements_supported") or 0 for r in rows)
    return {
        "cases": len(rows),
        "accuracy": _rate([r["correct"] for r in rows]),
        "behaviour": _rate([r["behaviour_ok"] for r in rows]),
        "facts": _rate([r["facts_ok"] for r in rows]),
        "evidence": _rate([r["evidence_ok"] for r in rows]),
        "statements_supported": round(supported / checked, 3) if checked else None,
        "statements_removed": sum(r.get("statements_removed") or 0 for r in rows),
        "errors": sum(1 for r in rows if r["got"] == "error"),
        "median_seconds": round(statistics.median(times), 2) if times else None,
        "mean_seconds": round(statistics.mean(times), 2) if times else None,
    }


def report(rows: list[dict]) -> dict:
    """Per method, and per method and question group."""
    by_mode: dict[str, list] = {}
    for r in rows:
        by_mode.setdefault(r.get("mode") or "?", []).append(r)
    out = {"modes": {}, "groups": sorted({r["group"] for r in rows}, key=lambda g: list(GROUP_LABELS).index(g)
                                         if g in GROUP_LABELS else 99)}
    for mode, mode_rows in by_mode.items():
        entry = summarize(mode_rows)
        entry["by_group"] = {g: summarize([r for r in mode_rows if r["group"] == g]) for g in out["groups"]}
        out["modes"][mode] = entry
    return out
