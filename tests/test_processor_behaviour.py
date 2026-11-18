"""The answer pipeline with a fake model, fake search and fake reranker.

Checks small talk, polite off-topic replies, refusals with contacts, the
LLM-only comparison mode and the retrieval inspector, without loading any
real model or index.
"""
import importlib
import sys
import types
from dataclasses import dataclass, field

import pytest


def _ensure_module(name, **attrs):
    """Use the real module when it can be imported, a tiny stand-in otherwise."""
    try:
        return importlib.import_module(name)
    except Exception:
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        sys.modules[name] = module
        return module


@dataclass
class Doc:
    page_content: str
    metadata: dict = field(default_factory=dict)
    id: str | None = None

    def model_copy(self, update=None):
        return Doc(**{**self.__dict__, **(update or {})})


_ensure_module("langchain_core")
_ensure_module("langchain_core.documents", Document=Doc)
_ensure_module("src.database", VectorStoreManager=object)
_ensure_module("src.llm_wrapper", LocalLLM=object)
_ensure_module("src.intent_classifier", get_intent=lambda q: "ADMISSION", init_classifier=lambda e: None)

rp = importlib.import_module("src.rag_processor")
from src.config import ABSTAIN_MESSAGE  # noqa: E402


class FakeLLM:
    def __init__(self, answer):
        self.answer = answer
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return self.answer


class FakeReranker:
    def __init__(self, scores):
        self.scores = scores

    def rerank(self, query, docs, top_k=3):
        scored = list(zip(docs, self.scores))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]


FEE = Doc("Section: Fees\n| Item | Amount |\n|---|---|\n| Application fee | CNY 600 |",
          {"source": "01_Undergraduate_Admission_Book_2026.md", "heading": "Fees"})
OTHER = Doc("Section: Campus\nThe campus has a library.", {"source": "11_Exchange_Fact_Sheet.md", "heading": "Campus"})


def make_processor(monkeypatch, *, llm_answer="The application fee is **CNY 600** [1].", scores=(0.9, 0.01),
                   intent="ADMISSION"):
    proc = rp.RAGProcessor.__new__(rp.RAGProcessor)
    proc.llm = FakeLLM(llm_answer)
    proc.reranker = FakeReranker(list(scores))
    proc.vectordb = object()
    proc.manager = types.SimpleNamespace(embeddings=None)
    from src.staff_answers import StaffAnswers
    import tempfile, os
    proc._staff = StaffAnswers(os.path.join(tempfile.mkdtemp(), "staff.json"))
    monkeypatch.setattr(rp, "get_intent", lambda q: intent)
    monkeypatch.setattr(rp, "retrieve_candidates", lambda *a, **k: [FEE, OTHER])
    return proc


@pytest.mark.parametrize("message", ["Hello, how are you?", "hi", "Thanks a lot!", "What can you do?", "bye"])
def test_small_talk_is_answered_without_the_model(monkeypatch, message):
    proc = make_processor(monkeypatch)
    result = proc.process(message)
    assert result["intent"] == "SMALLTALK"
    assert result["answer"] and not result["refused"]
    assert proc.llm.prompts == []  # no model call, no search


def test_hello_how_are_you_gets_a_friendly_reply(monkeypatch):
    result = make_processor(monkeypatch).process("Hello, how are you?")
    assert result["answer"].startswith("Hello!")
    assert "doing well" in result["answer"]


def test_asking_for_a_person_hands_off(monkeypatch):
    result = make_processor(monkeypatch).process("Can I talk to a human?")
    assert result["handoff"] is True
    assert "incoming_exchange@bit.edu.cn" in result["answer"]


def test_question_with_greeting_still_searches(monkeypatch):
    proc = make_processor(monkeypatch)
    result = proc.process("Hi! How much is the undergraduate application fee?", retrieval_mode="baseline")
    assert result["intent"] == "ADMISSION"
    assert "CNY 600" in result["answer"]
    assert result["sources"][0]["source"] == "01_Undergraduate_Admission_Book_2026.md"


def test_off_topic_reply_is_polite(monkeypatch):
    result = make_processor(monkeypatch, intent="GENERAL").process("Give me a pancake recipe.")
    assert result["intent"] == "GENERAL"
    assert "outside what I can help with" in result["answer"]


def test_nothing_relevant_gives_the_refusal_with_contacts(monkeypatch):
    proc = make_processor(monkeypatch, scores=(0.01, 0.02))
    result = proc.process("Is there a swimming pool on the Zhuhai campus?", retrieval_mode="baseline")
    assert result["refused"] is True
    assert result["answer"] == ABSTAIN_MESSAGE
    assert "undergraduate@bit.edu.cn" in result["answer"]
    assert proc.llm.prompts == []  # refused before calling the model


def test_model_saying_not_found_becomes_the_friendly_refusal(monkeypatch):
    proc = make_processor(monkeypatch, llm_answer="The information was not found in the provided documents.")
    result = proc.process("What is the parking fee?", retrieval_mode="baseline")
    assert result["refused"] is True
    assert result["answer"] == ABSTAIN_MESSAGE
    assert result["sources"] == []


def test_answer_prompt_asks_for_lists_tables_and_a_friendly_tone(monkeypatch):
    proc = make_processor(monkeypatch)
    proc.process("How much is the undergraduate application fee?", retrieval_mode="baseline")
    prompt = proc.llm.prompts[-1]
    assert "Markdown table" in prompt and "bulleted" in prompt and "warm and polite" in prompt


def test_llm_only_mode_uses_no_documents(monkeypatch):
    proc = make_processor(monkeypatch, llm_answer="Probably around CNY 800.")
    result = proc.process("How much is the application fee?", retrieval_mode="llm_only")
    assert result["mode"] == "llm_only"
    assert result["sources"] == []
    assert "Application fee | CNY 600" not in proc.llm.prompts[-1]


def test_retrieval_inspector_scores_every_passage(monkeypatch):
    proc = make_processor(monkeypatch)
    report = proc.retrieve_only("How much is the application fee?", "baseline")
    assert [p["source"] for p in report["passages"]] == [
        "01_Undergraduate_Admission_Book_2026.md", "11_Exchange_Fact_Sheet.md"]
    assert report["passages"][0]["passes"] is True and report["passages"][1]["passes"] is False
    assert report["passages"][0]["search_rank"] == 1
