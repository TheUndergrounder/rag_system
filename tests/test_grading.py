"""The automatic grader and the benchmark files."""
import json
import re
from pathlib import Path

import pytest

from src import clarify, grading

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "data" / "questions"
NEW = ["naive_questions_v1", "messy_questions_v1", "mixed_accuracy_v1"]


def load(name):
    return json.loads((QUESTIONS / f"{name}.json").read_text(encoding="utf-8"))


def test_facts_match_numbers_and_spellings():
    assert grading.fact_present(["1350"], "Zhongguancun: **CNY 1,350** per month")
    assert not grading.fact_present(["500"], "It costs CNY 1,500.")
    assert grading.fact_present(["6"], "IELTS 6.0 or higher")
    assert grading.fact_present(["68918272"], "Call +86 10 6891 8272")
    assert grading.fact_present(["june 1", "1 june"], "The deadline is 1 June 2026.")
    assert grading.fact_present(["non-refundable", "not refundable"], "The fee is not refundable.")


def test_frozen_cases_get_facts_from_their_expected_answer():
    q01 = next(c for c in load("admissions_benchmark_v1")["cases"] if c["id"] == "Q01")
    assert grading.derived_facts(q01) == [["600"]]
    q02 = next(c for c in load("admissions_benchmark_v1")["cases"] if c["id"] == "Q02")
    assert grading.derived_facts(q02) == [["june 1", "1 june"]]


def test_grade_combines_behaviour_and_facts():
    case = {"id": "X", "question": "fee?", "expected_behaviour": "answer", "key_facts": [["600"]], "evidence": []}
    right = grading.grade(case, {"answer": "The fee is CNY 600 [1].", "intent": "ADMISSION"}, 12.0, "baseline")
    wrong = grading.grade(case, {"answer": "The fee is CNY 500 [1].", "intent": "ADMISSION"}, 12.0, "baseline")
    refused = grading.grade(case, {"answer": "I couldn't find this in the official BIT documents", "refused": True}, 1, "baseline")
    assert right["correct"] and right["facts_ok"]
    assert not wrong["correct"] and wrong["missing_facts"] == ["600"]
    assert refused["got"] == "refused" and not refused["correct"]
    ask = {"id": "Y", "question": "deadline??", "expected_behaviour": "clarify", "key_facts": []}
    assert grading.grade(ask, {"answer": "Happy to help!", "clarify": {"slot": "category"}})["correct"]
    off = {"id": "Z", "question": "pancakes", "category": "off_topic", "answerable": False}
    assert grading.grade(off, {"answer": "outside", "intent": "GENERAL"})["correct"]


def test_report_groups_by_method_and_question_group():
    rows = [dict(grading.grade({"id": str(i), "question": "q", "expected_behaviour": "answer", "key_facts": [["600"]],
                                "group": g}, {"answer": a}, 10, m))
            for i, (g, a, m) in enumerate([("smart", "600", "baseline"), ("stupid", "500", "baseline"),
                                           ("smart", "600", "hyde")])]
    rep = grading.report(rows)
    assert rep["modes"]["baseline"]["accuracy"] == 0.5 and rep["modes"]["hyde"]["accuracy"] == 1.0
    assert rep["modes"]["baseline"]["by_group"]["stupid"]["accuracy"] == 0.0


@pytest.mark.parametrize("name", NEW)
def test_new_benchmarks_are_well_formed_and_quotes_are_real(name):
    data = load(name)
    sources = {s: grading._normalize_quote((ROOT / "data" / s).read_text(encoding="utf-8")) for s in data["metadata"]["source_files"]}
    ids = [c["id"] for c in data["cases"]]
    assert len(ids) == len(set(ids)) == data["metadata"]["cases"]
    for c in data["cases"]:
        assert grading.expected_behaviour(c) in grading.ACCEPT, c["id"]
        assert c["group"] in grading.GROUP_LABELS
        for e in c.get("evidence") or []:
            assert grading._normalize_quote(e["quote"]) in sources[e["source"]], c["id"]


def test_mixed_benchmark_has_the_planned_mix():
    from collections import Counter
    groups = Counter(c["group"] for c in load("mixed_accuracy_v1")["cases"])
    assert groups == {"smart": 30, "stupid": 20, "conversation": 20, "random": 15, "messy": 15}


def test_asking_back_matches_every_benchmark_expectation():
    for name in ["admissions_benchmark_v1", "conversational_admissions_v1"] + NEW:
        for c in load(name)["cases"]:
            texts = [h["content"] for h in c.get("history", []) if h["role"] == "user"] + [c["question"]]
            asks = clarify.needed(c["question"], clarify.build_profile(texts)) is not None
            expected = grading.expected_behaviour(c)
            if expected in ("answer", "refuse", "decline", "answer_or_refuse"):
                assert not asks, (name, c["id"])
            if expected == "clarify":
                assert asks, (name, c["id"])
