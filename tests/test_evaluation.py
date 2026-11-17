"""Tests for the evaluation helpers (no models, no index needed)."""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import evaluate_benchmark as eb  # noqa: E402
import summarize_reviews as sr  # noqa: E402


def test_evidence_rank_ignores_table_spacing_and_case():
    quote = "| Spring semester | November 15 | October 15 to December 1 of the previous year |"
    passages = ["other text", "|Spring semester|November 15|  October 15 to December 1 of the PREVIOUS year|"]
    assert eb.evidence_rank([quote], passages) == 2


def test_evidence_rank_needs_every_quote():
    assert eb.evidence_rank(["fee", "deadline"], ["the fee", "x", "the deadline"]) == 3
    assert eb.evidence_rank(["missing"], ["a", "b"]) is None
    assert eb.evidence_rank([], ["a"]) == 0


def test_refusal_detection():
    fixed = ["No information.", "I can help with undergraduate admissions."]
    assert eb.is_refusal("No information.", fixed)
    assert eb.is_refusal("The information was not found in the provided documents. [1]", fixed)
    assert not eb.is_refusal("The application fee is CNY 600 [1].", fixed)


def test_every_benchmark_quote_is_in_its_source():
    benchmark = json.loads((PROJECT_ROOT / "data/questions/admissions_benchmark_v1.json").read_text(encoding="utf-8"))
    for case in benchmark["cases"]:
        for evidence in case["evidence"]:
            text = (PROJECT_ROOT / "data" / evidence["source"]).read_text(encoding="utf-8")
            assert eb.normalize(evidence["quote"]) in eb.normalize(text), case["id"]


def test_summary_metrics():
    def row(**changes):
        base = dict(mode="baseline", expected="answer", n_evidence=1, rank_candidates=1, rank_ranked=2,
                    rank_selected=1, refused=False, seconds=1.0, error=None)
        return {**base, **changes}

    summary = eb.summarize([
        row(),
        row(rank_candidates=None, rank_ranked=None, rank_selected=None, refused=True),
        row(expected="decline", n_evidence=0, refused=True),
    ])
    assert summary["evidence_retrieved"] == 0.5
    assert summary["mrr_after_rerank"] == 0.25
    assert summary["answered_when_answerable"] == 0.5
    assert summary["declined_off_topic"] == 1.0


def test_review_agreement():
    rows = [
        dict(mode="baseline", expected="answer", reviewer_a="1", reviewer_b="1"),
        dict(mode="baseline", expected="answer", reviewer_a="0", reviewer_b="0.5"),
        dict(mode="baseline", expected="answer", reviewer_a="", reviewer_b="1"),  # skipped
    ]
    overall = [r for r in sr.summarize(rows) if r["questions"] == "all"][0]
    assert overall["graded"] == 2
    assert overall["mean_score"] == 0.625
    assert overall["same_grade"] == 0.5
