"""
Summarize the hand grading in manual_review.csv (made by evaluate_benchmark.py).

Each reviewer grades every answer on their own, without looking at the other
column: 1 = correct and complete, 0.5 = partly correct, 0 = wrong (including a
wrong refusal or a forbidden claim).

Usage:
    python scripts/summarize_reviews.py results/<run>/manual_review.csv

Prints, per mode and per expected behaviour, the average score of each
reviewer, their mean, how often they gave the same grade, and Cohen's kappa
(agreement corrected for chance). Also writes review_summary.md next to the CSV.
"""
from __future__ import annotations

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

GRADES = ("0", "0.5", "1")


def parse_grade(value: str) -> str | None:
    value = (value or "").strip().replace(",", ".")
    if value in {"0", "0.0"}:
        return "0"
    if value in {"0.5", ".5"}:
        return "0.5"
    if value in {"1", "1.0"}:
        return "1"
    return None


def cohen_kappa(pairs: list[tuple[str, str]]) -> float | None:
    if not pairs:
        return None
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    count_a = Counter(a for a, _ in pairs)
    count_b = Counter(b for _, b in pairs)
    expected = sum(count_a[g] * count_b[g] for g in GRADES) / (n * n)
    if expected == 1:
        return 1.0
    return round((observed - expected) / (1 - expected), 3)


def summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for row in rows:
        a, b = parse_grade(row.get("reviewer_a")), parse_grade(row.get("reviewer_b"))
        if a is None or b is None:
            continue
        for group in ((row["mode"], "all"), (row["mode"], row.get("expected", ""))):
            groups[group].append((a, b))

    table = []
    for (mode, expected), pairs in sorted(groups.items()):
        score_a = sum(float(a) for a, _ in pairs) / len(pairs)
        score_b = sum(float(b) for _, b in pairs) / len(pairs)
        table.append({
            "mode": mode,
            "questions": expected,
            "graded": len(pairs),
            "reviewer_a": round(score_a, 3),
            "reviewer_b": round(score_b, 3),
            "mean_score": round((score_a + score_b) / 2, 3),
            "same_grade": round(sum(a == b for a, b in pairs) / len(pairs), 3),
            "cohen_kappa": cohen_kappa(pairs),
        })
    return table


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    path = Path(sys.argv[1])
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ungraded = sum(1 for r in rows if parse_grade(r.get("reviewer_a")) is None
                   or parse_grade(r.get("reviewer_b")) is None)
    table = summarize(rows)
    if not table:
        sys.exit("No row has both reviewer_a and reviewer_b filled with 0, 0.5 or 1.")

    keys = list(table[0])
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join("n/a" if r[k] is None else str(r[k]) for k in keys) + " |" for r in table]
    text = "\n".join(lines)
    if ungraded:
        text += f"\n\n{ungraded} rows were skipped because a grade is missing."
    print(text)
    (path.parent / "review_summary.md").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
