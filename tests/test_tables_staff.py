"""Table RAG (rows indexed separately, expanded to their table) and staff answers as index chunks."""
from types import SimpleNamespace

from tests.test_processor_behaviour import Doc, FakeLLM, rp  # sets up the stand-in modules

from src import clarify, conflicts, tables  # noqa: E402
from src.keyword_search import tokenize  # noqa: E402
from src.staff_answers import StaffAnswers, split_answer  # noqa: E402

ACCOMMODATION = """### Table: Preparation Before Arrival > Estimated Costs
Accommodation fee (payable once per semester upon registration):
| Campus | Room type | Price per month |
|---|---|---|
| Zhongguancun campus | 2 people shared room | CNY 1,350 |
| Liangxiang campus | 4 people shared room | CNY 500 |"""

META = {"source": "11_Exchange_Fact_Sheet.md", "heading": "Preparation Before Arrival > Estimated Costs",
        "type": "table", "table_id": "t1"}


def rows():
    return tables.row_documents(lambda c, m: Doc(c, m), ACCOMMODATION, {**META, "table": ACCOMMODATION},
                                "Accommodation fee (payable once per semester upon registration):")


def test_every_row_becomes_a_sentence_naming_its_columns():
    out = rows()
    assert len(out) == 2 and out[1].metadata["type"] == "table_row" and out[1].metadata["row_index"] == 1
    text = out[1].page_content
    assert "Campus: Liangxiang campus; Room type: 4 people shared room; Price per month: CNY 500." in text
    assert "Accommodation fee (payable once per semester upon registration)" in text
    assert "| Liangxiang campus | 4 people shared room | CNY 500 |" in text  # the original row, for evidence checks


def test_caption_detection():
    assert tables.is_caption("Accommodation fee (payable once per semester upon registration):")
    assert not tables.is_caption("Students do not need to book in advance.")


def test_selected_rows_expand_to_the_whole_table_once():
    r = rows()
    other = Doc("Some text", {"source": "x.md", "type": "text"})
    out = tables.expand([(r[1], 0.9), (other, 0.5), (r[0], 0.7)])
    assert len(out) == 2 and out[0][1] == 0.9 and out[1][0] is other
    assert out[0][0].page_content == ACCOMMODATION and out[0][0].metadata["type"] == "table"
    assert out[0][0].metadata["expanded_rows"] == 2 and "table" not in out[0][0].metadata


def test_long_tables_keep_only_the_matching_rows():
    body = "\n".join(f"| {i} | Course {i} | 3 |" for i in range(200))
    big = f"### Table: Catalogue\n| No. | Course | Credits |\n|---|---|---|\n{body}"
    docs = tables.row_documents(lambda c, m: Doc(c, m), big, {"source": "c.md", "heading": "Catalogue", "type": "table",
                                                             "table_id": "big", "table": big})
    (doc, _), = tables.expand([(docs[150], 0.8)])
    assert "| 150 | Course 150 | 3 |" in doc.page_content and "| 3 | Course 3 |" not in doc.page_content
    assert "Only 1 of the 200 rows" in doc.page_content


def test_scholarship_tables_rank_lower_for_cost_questions():
    price = Doc("| Liangxiang campus | 4 people shared room | CNY 500 |", {"source": "01_Undergraduate_Admission_Book_2026.md",
                "heading": "Duration and Fees > Accommodation", "type": "table_row"})
    grant = Doc("Type: Third Prize; Tuition: 50% of tuition; University accommodation: No",
                {"source": "01_Undergraduate_Admission_Book_2026.md", "heading": "Scholarships > (4) BIT International Student Scholarship",
                 "type": "table_row"})
    order = conflicts.adjust([(grant, 0.8), (price, 0.6)], {}, question="How much should I pay for accommodation?")
    assert order[0][0] is price and order[1][2] == "scholarship section"
    order = conflicts.adjust([(grant, 0.8), (price, 0.6)], {}, question="Does the Third Prize scholarship cover accommodation?")
    assert order[0][0] is grant


def test_exchange_undergraduate_is_an_exchange_student():
    assert clarify.build_profile(["What fees should exchange undergraduate students pay?"])["category"] == "exchange"


def test_lone_citation_joins_the_line_before():
    assert rp.tidy_answer("- Insurance: CNY 400\n\n[1]") == "- Insurance: CNY 400 [1]"
    assert rp.tidy_answer("Text [1].") == "Text [1]."


# --- Staff answers as chunks in the index --------------------------------------------------

class IndexStore:
    """A vector store fake that can hold added chunks, like Chroma."""

    def __init__(self, docs):
        self.docs = list(docs)

    def similarity_search(self, query, k):
        return list(self.docs)[:k]

    def get(self, include=None, where=None):
        docs = [d for d in self.docs if not where or all((d.metadata or {}).get(k) == v for k, v in where.items())]
        return {"documents": [d.page_content for d in docs], "metadatas": [d.metadata for d in docs],
                "ids": [d.id for d in docs]}

    def add_documents(self, documents, ids=None):
        for doc, doc_id in zip(documents, ids or [None] * len(documents)):
            doc.id = doc_id
            self.docs.append(doc)

    def delete(self, ids=None):
        self.docs = [d for d in self.docs if d.id not in set(ids or [])]


def test_long_staff_answers_are_split_into_chunks():
    parts = split_answer("First paragraph. " * 40 + "\n\n" + "Second paragraph. " * 40, size=400)
    assert len(parts) >= 3 and all(len(p) <= 400 for p in parts)


def test_staff_answers_are_added_to_and_removed_from_the_index(tmp_path):
    store = IndexStore([Doc("The library opens at 8:00.", {"source": "11_Exchange_Fact_Sheet.md"}, id="doc-1")])
    staff = StaffAnswers(tmp_path / "staff.json")
    item = staff.add("Can I bring my pet cat to BIT?", "No, pets are not allowed at BIT.")
    assert staff.sync_index(store) == 1
    added = [d for d in store.docs if d.metadata.get("type") == "staff"]
    assert added[0].id == f"staff-{item['id']}-0" and "pets are not allowed" in added[0].page_content
    staff.update(item["id"], answer="No pets. Assistance animals: ask the office.")
    staff.sync_index(store)
    assert [d.page_content.split("Answer: ")[1] for d in store.docs if d.metadata.get("type") == "staff"] == \
        ["No pets. Assistance animals: ask the office."]
    staff.delete(item["id"])
    staff.sync_index(store)
    assert [d.id for d in store.docs] == ["doc-1"]


def test_pipeline_finds_a_taught_answer_through_the_normal_search(monkeypatch, tmp_path):
    unrelated = Doc("The library opens at 8:00.", {"source": "11_Exchange_Fact_Sheet.md", "heading": "Library"}, id="d1")
    store = IndexStore([unrelated])

    class Reranker:
        def rerank(self, query, docs, top_k=3):
            q = set(tokenize(query))
            scored = sorted(((d, min(1.0, 1.5 * len(q & set(tokenize(d.page_content))) / max(1, len(q)))) for d in docs),
                            key=lambda p: -p[1])
            return scored[:top_k]

        def score_pairs(self, pairs):
            return [0.9 for _ in pairs]

    proc = rp.RAGProcessor.__new__(rp.RAGProcessor)
    proc.llm, proc.reranker, proc.vectordb = FakeLLM("No, pets are not allowed [1]."), Reranker(), store
    proc.manager = SimpleNamespace(embeddings=None)
    proc._staff = StaffAnswers(tmp_path / "staff.json")
    monkeypatch.setattr(rp, "get_intent", lambda q: "ADMISSION")
    monkeypatch.setattr(rp, "retrieve_candidates", lambda *a, **k: list(store.docs))
    assert proc.process("Can I bring my pet cat to BIT?", retrieval_mode="baseline")["refused"]
    proc.staff.add("Can I bring my pet cat to BIT?", "No, pets are not allowed at BIT.")
    proc.knowledge_changed()
    assert any(d.metadata.get("type") == "staff" for d in store.docs)
    result = proc.process("Can I bring my pet cat to BIT?", retrieval_mode="baseline")
    assert not result["refused"] and result["sources"][0]["type"] == "staff"
    off = proc.process("Can I bring my pet cat to BIT?", retrieval_mode="baseline",
                       features={"staff_answers": False, "answer_cache": False})
    assert off["refused"]


def test_pipeline_gives_the_model_the_whole_table_for_a_row(monkeypatch, tmp_path):
    r = rows()
    proc = rp.RAGProcessor.__new__(rp.RAGProcessor)
    proc.llm = FakeLLM("| Campus | Room type | Price per month |\n|---|---|---|\n| Liangxiang campus | 4 people shared room | CNY 500 [1] |")
    proc.reranker = SimpleNamespace(rerank=lambda q, docs, top_k=3: [(d, 0.9 - i * 0.1) for i, d in enumerate(docs)][:top_k],
                                    score_pairs=lambda pairs: [0.9] * len(pairs))
    proc.vectordb = IndexStore(r)
    proc.manager = SimpleNamespace(embeddings=None)
    proc._staff = StaffAnswers(tmp_path / "staff.json")
    monkeypatch.setattr(rp, "get_intent", lambda q: "ADMISSION")
    monkeypatch.setattr(rp, "retrieve_candidates", lambda *a, **k: list(r))
    result = proc.process("How much is a 4-person room at Liangxiang for exchange students?", retrieval_mode="baseline",
                          return_trace=True, features={"topic_routing": False})
    prompt = proc.llm.prompts[-1]
    assert prompt.count("Zhongguancun campus | 2 people shared room | CNY 1,350") == 1  # whole table, once
    assert "payable once per semester" in prompt and len(result["sources"]) == 1
    assert result["fact_check"]["unsupported"] == 0
