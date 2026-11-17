"""The six improvements: keyword search, staff answers, clarifying questions,
outdated/contradicting documents, the fact check and the answer cache.

Everything runs with fakes (no model, no index), like test_processor_behaviour.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_processor_behaviour import Doc, FakeLLM, rp  # sets up the stand-in modules

from src import clarify, conflicts, fact_check  # noqa: E402
from src.answer_cache import AnswerCache  # noqa: E402
from src.config import ABSTAIN_MESSAGE, resolve_features  # noqa: E402
from src.keyword_search import BM25, KeywordIndex, rrf_fuse, tokenize  # noqa: E402
from src.query_transform import retrieve_candidates  # noqa: E402
from src.staff_answers import StaffAnswers  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


# --- Keyword search ------------------------------------------------------------------------

def test_tokenize_keeps_numbers_and_stems_words():
    assert tokenize("What are the fees? CNY 1,800 for IELTS 6.5") == ["fee", "cny", "1800", "ielt", "6.5"]


def test_bm25_prefers_the_passage_with_the_exact_term():
    docs = [Doc("The campus has a large library and sports fields.", {"heading": "Campus"}),
            Doc("Applicants need IELTS 6.0 or TOEFL 80 for English-taught programs.", {"heading": "Language"}),
            Doc("The application must be submitted online.", {"heading": "Apply"})]
    assert BM25(docs).search("minimum IELTS score", 2)[0] is docs[1]


def test_rrf_puts_passages_found_by_both_searches_first():
    a, b, c = Doc("a", id="a"), Doc("b", id="b"), Doc("c", id="c")
    assert [d.id for d in rrf_fuse([a, b], [b, c], k=3)] == ["b", "a", "c"]


class FakeStore:
    def __init__(self, docs):
        self.docs = docs

    def similarity_search(self, query, k):
        return self.docs[:1]

    def get(self, include=None):
        return {"documents": [d.page_content for d in self.docs], "metadatas": [d.metadata for d in self.docs],
                "ids": [d.id for d in self.docs]}


def test_hybrid_search_adds_keyword_matches_and_times_them():
    docs = [Doc("General information about studying at BIT.", {"source": "x.md"}, id="1"),
            Doc("Course code 0400123 Data Structures, 3 credits.", {"source": "y.md"}, id="2")]
    timings = {}
    found = retrieve_candidates("credits for 0400123", 5, vectordb=FakeStore(docs), embeddings=None, generate=None,
                                mode="baseline", keyword_index=KeywordIndex(), timings=timings)
    assert {d.page_content for d in found} == {d.page_content for d in docs}
    assert "keyword_ms" in timings
    only_dense = retrieve_candidates("credits for 0400123", 5, vectordb=FakeStore(docs), embeddings=None,
                                     generate=None, mode="baseline")
    assert len(only_dense) == 1


# --- Fact check ----------------------------------------------------------------------------

PASSAGES = ["| Application fee | CNY 600 |\nStep 2: Pay the application fee after passing the preliminary examination.",
            "Application deadline: June 1, 2026."]


def test_invented_numbers_are_removed_and_supported_ones_kept():
    answer = ("The application fee is **CNY 600** [1].\n\n"
              "- Deadline: **June 1, 2026** [2]\n"
              "- Late fee: **CNY 150** [1]\n\n"
              "Good luck with your application!")
    new, report = fact_check.check_answer(answer, PASSAGES)
    assert "CNY 150" not in new and "CNY 600" in new and "June 1, 2026" in new and "Good luck" in new
    assert report["checked"] == 3 and report["supported"] == 2 and report["removed"] == 1
    removed = [s for s in report["statements"] if s["status"] == "unsupported"][0]
    assert removed["missing"] == ["150"]


def test_numbers_from_the_question_are_allowed():
    new, report = fact_check.check_answer("Because you are 17, you need a guardian letter [1].",
                                          ["Applicants under 18 must submit a guardian letter."],
                                          question="I'm 17, what do I need?")
    assert report["unsupported"] == 0


def test_table_rows_are_checked_one_by_one():
    answer = "| Item | Cost |\n|---|---|\n| Application fee | CNY 600 [1] |\n| Visa | CNY 999 [1] |"
    new, report = fact_check.check_answer(answer, PASSAGES)
    assert "CNY 999" not in new and "CNY 600" in new and "| Item | Cost |" in new
    assert report["checked"] == 2


def test_low_support_score_marks_statement_weak():
    _, report = fact_check.check_answer("Applicants must also pass an interview at the embassy [1].", PASSAGES,
                                        scorer=lambda pairs: [0.01 for _ in pairs], threshold=0.1)
    assert report["statements"][0]["status"] == "weak"


# --- Clarifying questions ------------------------------------------------------------------

def test_ambiguous_questions_get_a_clarifying_question():
    profile = clarify.build_profile(["What documents do I need to apply?"])
    need = clarify.needed("What documents do I need to apply?", profile)
    assert need["slot"] == "category" and need["answer"].startswith(clarify.MARKER)
    assert {o["slot"] for o in need["options"]} >= {"undergraduate", "exchange"}


def test_exchange_deadline_asks_for_the_semester():
    profile = clarify.build_profile(["I'm an exchange student.", "When is the nomination deadline?"])
    assert clarify.needed("When is the nomination deadline?", profile)["slot"] == "semester"
    profile = clarify.build_profile(["I'm an exchange student for spring.", "When is the nomination deadline?"])
    assert clarify.needed("When is the nomination deadline?", profile) is None


def test_benchmark_questions_are_never_interrupted():
    for name in ("admissions_benchmark_v1", "conversational_admissions_v1"):
        cases = json.loads((ROOT / "data" / "questions" / f"{name}.json").read_text(encoding="utf-8"))["cases"]
        for case in cases:
            texts = [h["content"] for h in case.get("history", []) if h["role"] == "user"] + [case["question"]]
            assert clarify.needed(case["question"], clarify.build_profile(texts)) is None, case["id"]


def test_profile_latest_mention_wins():
    p = clarify.build_profile(["I'm 17 and want a bachelor's degree", "Actually I'm an exchange student, spring"])
    assert p == {"category": "exchange", "semester": "spring", "under_18": True, "teaching_language": None}


def test_reply_to_clarification_resumes_the_original_question():
    history = [{"role": "user", "content": "What documents do I need?"},
               {"role": "assistant", "content": clarify.MARKER + " The answer depends..."}]
    original, rest = clarify.resume("I'm an exchange student from a partner university.", history)
    assert original == "What documents do I need?" and rest == []
    assert clarify.resume("Something else entirely, what is the weather like in Beijing in May?", history)[0] is None


# --- Outdated and contradicting documents --------------------------------------------------

NEW = Doc("- Application fee: CNY 600", {"source": "01_Undergraduate_Admission_Book_2026.md", "heading": "Fees"}, id="n")
OLD = Doc("Application fee: CNY 400", {"source": "113_Undergraduate_Application_Guide_Legacy.md", "heading": "Fees"}, id="o")
EXCH = Doc("| Application fee | CNY 500 (online) |", {"source": "11_Exchange_Fact_Sheet.md", "heading": "Costs"}, id="e")


def test_contradiction_between_documents_is_found_and_newest_preferred():
    found = conflicts.find_conflicts([OLD, NEW])
    assert len(found) == 1 and found[0]["preferred"] == NEW.metadata["source"]
    assert found[0]["values"][1]["legacy"] is True
    assert "disagree" in conflicts.prompt_notes(found)[0]
    assert conflicts.outdated_sources([OLD, NEW]) == [OLD.metadata["source"]]


def test_different_groups_are_not_a_contradiction():
    assert conflicts.find_conflicts([NEW, EXCH]) == []


def test_real_documents_do_not_contradict_each_other():
    docs = [Doc(p.read_text(encoding="utf-8"), {"source": p.name}) for p in sorted((ROOT / "data").rglob("*.md"))]
    assert conflicts.find_conflicts(docs) == []


def test_archived_and_other_group_documents_rank_lower():
    adjusted = conflicts.adjust([(OLD, 0.80), (NEW, 0.75), (EXCH, 0.79)], {"category": "undergraduate"})
    assert [d.id for d, _, _ in adjusted] == ["n", "o", "e"]
    assert adjusted[1][2] == "archived guide" and "exchange" in adjusted[2][2]


# --- Staff answers ------------------------------------------------------------------------

def test_staff_answers_are_stored_searched_and_edited(tmp_path):
    staff = StaffAnswers(tmp_path / "staff.json")
    item = staff.add("Can I keep pets in the dormitory?", "No, pets are not allowed in BIT dormitories.")
    staff.add("Is there a gym on campus?", "Yes, at both campuses.")
    found = staff.search("Are pets allowed in the dorms?", k=1)
    assert found[0].metadata["type"] == "staff" and found[0].metadata["staff_id"] == item["id"]
    assert "pets are not allowed" in found[0].page_content
    assert StaffAnswers(tmp_path / "staff.json").list()[0]["question"].startswith("Can I keep pets")
    staff.update(item["id"], active=False)
    assert all(d.metadata["staff_id"] != item["id"] for d in staff.search("pets dormitory", k=2))
    staff.delete(item["id"])
    assert len(staff.list()) == 1
    with pytest.raises(ValueError):
        staff.add("", "x")


# --- Answer cache --------------------------------------------------------------------------

def test_cache_matches_same_words_but_not_a_different_semester():
    cache = AnswerCache()
    feats = resolve_features()
    cache.put("What is the spring nomination deadline?", "baseline", feats, {"answer": "15 October"},
              embed=lambda q: [1.0, 0.0])
    hit = cache.get("what is the SPRING nomination deadline", "baseline", feats, embed=lambda q: [1.0, 0.0])
    assert hit["result"]["answer"] == "15 October" and hit["match"] == "same words"
    # Nearly identical meaning, but another semester: never served.
    assert cache.get("What is the fall nomination deadline?", "baseline", feats, embed=lambda q: [1.0, 0.0]) is None
    # Same details, different wording, very similar meaning: served.
    assert cache.get("Spring nomination deadline please", "baseline", feats, embed=lambda q: [0.99, 0.05])
    # Other answer method: separate.
    assert cache.get("What is the spring nomination deadline?", "hyde", feats) is None
    assert cache.clear() == 1 and cache.stats()["entries"] == 0


# --- The whole pipeline ----------------------------------------------------------------------

class ScoringReranker:
    """Scores a passage by how many words it shares with the query (0..1)."""

    def rerank(self, query, docs, top_k=3):
        q = set(tokenize(query))
        scored = [(d, min(1.0, len(q & set(tokenize(d.page_content))) / max(1, len(q)) * 1.5)) for d in docs]
        scored.sort(key=lambda p: -p[1])
        return scored[:top_k]

    def score_pairs(self, pairs):
        return [0.9 for _ in pairs]


def make(monkeypatch, tmp_path, docs, answer):
    proc = rp.RAGProcessor.__new__(rp.RAGProcessor)
    proc.llm = FakeLLM(answer)
    proc.reranker = ScoringReranker()
    proc.vectordb = FakeStore(docs)
    proc.manager = SimpleNamespace(embeddings=None)
    proc._staff = StaffAnswers(tmp_path / "staff.json")
    monkeypatch.setattr(rp, "get_intent", lambda q: "ADMISSION")
    monkeypatch.setattr(rp, "retrieve_candidates", lambda *a, **k: list(docs))
    return proc


def test_pipeline_asks_back_then_answers_the_original_question(monkeypatch, tmp_path):
    proc = make(monkeypatch, tmp_path, [NEW, EXCH], "The application fee is **CNY 500** [1].")
    first = proc.process("How much is the application fee?", retrieval_mode="baseline")
    assert first["clarify"]["slot"] == "category" and proc.llm.prompts == []
    history = [{"role": "user", "content": "How much is the application fee?"},
               {"role": "assistant", "content": first["answer"]}]
    second = proc.process("I'm an exchange student from a partner university.", history=history, retrieval_mode="baseline")
    assert second["answered_question"] == "How much is the application fee?"
    assert "CNY 500" in second["answer"] and not second.get("clarify")
    assert {"slot": "category", "label": "Exchange study"} in second["profile"]
    assert "exchange study" in proc.llm.prompts[-1]


def test_pipeline_removes_invented_numbers(monkeypatch, tmp_path):
    proc = make(monkeypatch, tmp_path, [NEW], "The undergraduate application fee is **CNY 600** [1].\n\n"
                                               "- A late fee of **CNY 250** applies [1].")
    result = proc.process("How much is the undergraduate application fee?", retrieval_mode="baseline")
    assert "CNY 250" not in result["answer"] and "CNY 600" in result["answer"]
    assert result["fact_check"]["removed"] == 1 and "check_ms" in result["timings"]


def test_pipeline_refuses_when_nothing_reliable_is_left(monkeypatch, tmp_path):
    proc = make(monkeypatch, tmp_path, [NEW], "The undergraduate application fee is **CNY 999** [1].")
    result = proc.process("How much is the undergraduate application fee?", retrieval_mode="baseline")
    assert result["refused"] and result["answer"] == ABSTAIN_MESSAGE


def test_pipeline_reports_contradictions_and_archived_sources(monkeypatch, tmp_path):
    proc = make(monkeypatch, tmp_path, [OLD, NEW], "The undergraduate application fee is **CNY 600** [1].")
    result = proc.process("How much is the undergraduate application fee?", retrieval_mode="baseline")
    assert result["conflicts"][0]["preferred"] == NEW.metadata["source"]
    assert "disagree" in proc.llm.prompts[-1] and "archived older guide" in proc.llm.prompts[-1]


def test_pipeline_learns_from_a_staff_answer(monkeypatch, tmp_path):
    unrelated = Doc("The library opens at 8:00.", {"source": "11_Exchange_Fact_Sheet.md", "heading": "Library"})
    proc = make(monkeypatch, tmp_path, [unrelated], "No, pets are not allowed at BIT [1].")
    question = "Can I bring my pet cat to BIT?"
    before = proc.process(question, retrieval_mode="baseline")
    assert before["refused"]
    proc.staff.add("Can I bring my pet cat to BIT?", "No, pets are not allowed at BIT.")
    proc.knowledge_changed()
    after = proc.process(question, retrieval_mode="baseline")
    assert not after["refused"] and after["staff_answer"]
    assert after["sources"][0]["type"] == "staff" and after["sources"][0]["download_url"] is None
    assert proc.staff.list()[0]["used"] == 1


def test_pipeline_serves_repeated_questions_from_the_cache(monkeypatch, tmp_path):
    proc = make(monkeypatch, tmp_path, [NEW], "The undergraduate application fee is **CNY 600** [1].")
    proc.process("How much is the undergraduate application fee?", retrieval_mode="baseline")
    calls = len(proc.llm.prompts)
    again = proc.process("how much is the undergraduate application fee", retrieval_mode="baseline")
    assert len(proc.llm.prompts) == calls and again["cached"]["match"] == "same words"
    assert "CNY 600" in again["answer"]
    off = proc.process("How much is the undergraduate application fee?", retrieval_mode="baseline",
                       features={"answer_cache": False})
    assert "cached" not in off and len(proc.llm.prompts) == calls + 1


def test_every_improvement_can_be_switched_off(monkeypatch, tmp_path):
    proc = make(monkeypatch, tmp_path, [OLD, NEW], "The application fee is **CNY 999** [1].")
    off = {name: False for name in resolve_features()}
    result = proc.process("How much is the application fee?", retrieval_mode="baseline", features=off)
    assert "CNY 999" in result["answer"]  # no fact check, no clarification
    assert "fact_check" not in result and "conflicts" not in result and not result.get("clarify")
