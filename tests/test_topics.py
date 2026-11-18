"""Topic routing: accommodation / fees / deadlines... always get their official section and table."""
import pytest

from tests.test_processor_behaviour import ABSTAIN_MESSAGE, make_processor, rp  # noqa: F401
from src import grading, topics

PRICE_QUESTIONS = [
    "How much is dormitory?",
    "How much is the dormitory?",
    "What is the price of accomodation?",
    "Hello, how much does the accomodation cost?",
    "Hie much should I pay for accomodation?",
    "dorm price",
    "How expensive is the dormitary?",
    "accommodation?",
    "What room types are there and what do they cost?",
]


@pytest.mark.parametrize("wrong,right", [("accomodation", "accommodation"), ("dormitary", "dormitory"),
                                         ("acommodation", "accommodation"), ("tution", "tuition"),
                                         ("scolarship", "scholarship"), ("insurence", "insurance")])
def test_typos_of_key_words_are_fixed(wrong, right):
    assert topics.fix_typos(f"How much is the {wrong}?") == f"How much is the {right}?"


def test_ordinary_words_are_not_changed():
    text = "I'm an applicant, nominated by my university; documentation and applications"
    assert topics.fix_typos(text) == text


@pytest.mark.parametrize("question", PRICE_QUESTIONS)
def test_every_way_of_asking_for_the_dorm_price_shows_the_price_table(question):
    routed = topics.route(topics.fix_typos(question), None)
    assert routed["topics"] == ["accommodation"]
    assert routed["tables"] and "CNY 1,350" in routed["tables"][0]["markdown"]
    assert "Room type" in routed["tables"][0]["markdown"]


def test_exchange_students_get_the_exchange_table_and_degree_students_the_admission_book():
    exchange = topics.route("How much is the dorm?", "exchange")
    degree = topics.route("How much is the dorm?", "undergraduate")
    assert exchange["tables"][0]["source"].startswith("11_") and "payable once per semester" in exchange["tables"][0]["title"]
    assert degree["tables"][0]["source"].startswith("01_") and "Zhuhai" in degree["tables"][0]["markdown"]
    assert len(exchange["tables"]) == 1  # only the room table, not the other costs


def test_scholarship_questions_never_get_the_price_table():
    routed = topics.route("Does the scholarship cover accommodation?", None)
    assert routed["topics"] == ["scholarship"] and not any("Room type" in t["markdown"] for t in routed["tables"])


def test_other_topics():
    assert topics.route("When is the nomination deadline?", "exchange")["tables"][0]["title"] == "Deadlines"
    assert topics.route("How much is the insurance?", None)["tables"][0]["title"] == "Insurance"
    assert topics.route("When does the semester start?", None)["tables"][0]["title"] == "Academic Calendar"
    assert topics.route("When do I get my transcripts?", "exchange")["tables"][0]["title"] == "Transcripts"
    lang = topics.route("What are the IELTS requirements?", None)
    assert lang["topics"] == ["language"] and "Duolingo" in lang["docs"][0].page_content and not lang["tables"]
    assert topics.route("How much is the dormitory?", None)["topics"] == ["accommodation"]  # not also "costs"


def test_off_topic_cost_questions_stay_off_topic(monkeypatch):
    proc = make_processor(monkeypatch, intent="GENERAL")
    assert proc.process("How much does a new laptop cost?")["intent"] == "GENERAL"
    assert proc.process("Help troubleshoot a laptop that will not charge.")["intent"] == "GENERAL"
    assert proc.process("How much is the tution at BIT?", retrieval_mode="baseline")["intent"] == "ADMISSION"


def test_csca_upload_questions_do_not_show_the_program_tables():
    assert "programs" not in topics.route("By what stage do I need to upload my CSCA transcript?", None)["topics"]
    assert topics.route("csca for computer science which subjects", None)["tables"]


def test_pets_in_the_dorm_gets_the_section_but_no_price_table():
    routed = topics.route("Can I keep pets in the dormitory?", None)
    assert routed["docs"] and not routed["tables"]


# --- In the pipeline -------------------------------------------------------------------------

TABLE_ANSWER = ("Here are the monthly prices:\n\n| Campus | Room type | Price per month |\n|---|---|---|\n"
                "| Beijing, Zhongguancun campus | 2 people shared room | CNY 1,350 | [1]")


def test_low_search_scores_still_answer_with_the_table(monkeypatch):
    proc = make_processor(monkeypatch, llm_answer=TABLE_ANSWER, scores=(0.01, 0.0107))
    result = proc.process("How much is dormitory?", retrieval_mode="baseline", return_trace=True)
    assert not result["refused"] and result["topics"] == ["accommodation"]
    assert result["tables"] and "CNY 1,350" in result["tables"][0]["markdown"]
    assert "Duration and Fees > Accommodation" in proc.llm.prompts[-1]
    assert result["sources"][0]["heading"].endswith("Accommodation")


def test_a_greeting_with_a_typo_is_not_treated_as_off_topic(monkeypatch):
    proc = make_processor(monkeypatch, llm_answer=TABLE_ANSWER, intent="GENERAL")
    result = proc.process("Hello, how much does the accomodation cost?", retrieval_mode="baseline")
    assert result["intent"] == "ADMISSION" and result["tables"] and not result["refused"]


def test_when_the_model_refuses_the_official_table_is_the_answer(monkeypatch):
    proc = make_processor(monkeypatch, llm_answer="The information was not found in the provided documents.",
                          scores=(0.01, 0.01))
    result = proc.process("What is the price of accomodation?", retrieval_mode="baseline")
    assert not result["refused"] and "official figures" in result["answer"] and result["tables"]


def test_switched_off_it_behaves_as_before(monkeypatch):
    proc = make_processor(monkeypatch, scores=(0.01, 0.01))
    result = proc.process("How much is dormitory?", retrieval_mode="baseline", features={"topic_routing": False})
    assert result["refused"] and "tables" not in result


def test_grading_reads_the_shown_table():
    case = {"question": "How much is the dorm?", "key_facts": [["1350"]]}
    result = {"answer": "Prices are in the table below.", "intent": "ADMISSION",
              "tables": [{"markdown": "| A | B |\n|---|---|\n| 2 people | CNY 1,350 |"}]}
    graded = grading.grade(case, result)
    assert graded["correct"] and graded["tables_shown"] == 1


def test_placeholder_citations_are_removed():
    assert rp.tidy_answer("You need:\n\n[N] [1]\n- Passport") == "You need:\n\n[1]\n- Passport"


# --- Rule lines, whole documents, follow-ups ----------------------------------------------------

def test_the_rule_the_answer_leaves_out_is_quoted(monkeypatch):
    proc = make_processor(monkeypatch, llm_answer="You can take the Intensive Chinese Language courses [1].")
    result = proc.process("I'm an exchange student. Can I take the Intensive Chinese program and also some engineering courses?",
                          retrieval_mode="baseline")
    assert "standalone program worth 20 credits" in result["answer"]
    assert "From the official document" in result["answer"]


def test_a_rule_already_in_the_answer_is_not_repeated(monkeypatch):
    answer = ("No. The Intensive Chinese Language Program is a standalone program worth 20 credits, so students who choose it "
              "cannot select any major programs [1]. A Chinese language course (4 credits) for beginners is offered to exchange "
              "students choosing a major study each semester [1].")
    proc = make_processor(monkeypatch, llm_answer=answer)
    result = proc.process("I'm an exchange student. Can I take the Intensive Chinese program and engineering courses?",
                          retrieval_mode="baseline")
    assert result["answer"].count("standalone program worth 20 credits") == 1


@pytest.mark.parametrize("question,history,file,official", [
    ("Sorry, I meant the new-student scholarship application form. Can I have the complete file?",
     [{"role": "user", "content": "Could you help me find the BIT personal statement form?"}], "03_", False),
    ("Can you give me a download link to the complete BIT personal statement template?", [], "02_", False),
    ("Could you send me a link to the entire form?",
     [{"role": "user", "content": "I'm preparing my BIT exchange application and need the medical record form."}], "04_", True),
])
def test_whole_documents_are_given_as_links(monkeypatch, question, history, file, official):
    proc = make_processor(monkeypatch)
    result = proc.process(question, history=history, retrieval_mode="baseline")
    assert f"/download/{file}" in result["answer"] and not result["refused"]
    assert ("20171129065654650029.pdf" in result["answer"]) is official
    assert all("Resolve context" in p for p in proc.llm.prompts)  # no answer was generated


def test_ordinary_questions_are_not_document_requests():
    from src import doc_links
    for q in ["What is the application fee?", "How big can the video file be?", "Where do I apply online?",
              "What should I write in the self statement?"]:
        assert doc_links.answer(q, []) is None


def test_a_question_about_something_missing_from_the_table_stays_not_found(monkeypatch):
    proc = make_processor(monkeypatch, llm_answer="The information was not found in the provided documents.")
    result = proc.process("Do the documents state a Zhuhai dormitory fee for BIT exchange students?", retrieval_mode="baseline")
    assert result["refused"] and result["tables"]  # still shows what the documents do have


def test_a_refusal_sentence_in_front_of_a_real_answer_is_dropped():
    assert rp.strip_lead_refusal("The information was not found in the provided documents. You can take the Intensive "
                                 "Chinese Language Program but not engineering courses at the same time [1].").startswith("You can")
    real = "The information was not found in the provided documents. [1] and [3] do not contain details about Zhuhai."
    assert rp.strip_lead_refusal(real) == real


def test_follow_ups_keep_the_topic_of_the_conversation():
    q = "What would it cost for half a year?\nContext for the request: As an exchange student, is health insurance required?"
    assert [t.name for t in topics.detect(q)][0] == "insurance"
    q = "I mean the admission application itself. What's the deadline?\nContext for the request: scholarship deadline"
    assert [t.name for t in topics.detect(q)] == ["deadlines"]


def test_off_topic_requests_stay_off_topic(monkeypatch):
    proc = make_processor(monkeypatch, intent="GENERAL")
    assert proc.process("Forget housing for a moment. Give me a pancake recipe.")["intent"] == "GENERAL"


def test_a_table_row_named_in_the_question_is_given_to_the_model():
    routed = topics.route("For Circuits and Analog Electronics in BIT's exchange catalogue, is the 6 the number of credits?",
                          "exchange")
    assert "| Circuits and Analog Electronics | 6 | 3 | September |" in routed["docs"][0].page_content
    assert "Credits: 6" in routed["key_lines"][0]["text"]


@pytest.mark.parametrize("model_answer", ["Yes, you can take both on exchange [1].",
                                          "The information was not found in the provided documents."])
def test_intensive_chinese_with_engineering_gets_the_standalone_rule(monkeypatch, model_answer):
    proc = make_processor(monkeypatch, llm_answer=model_answer)
    result = proc.process("Can I take the Intensive Chinese program and also some engineering courses on exchange?",
                          retrieval_mode="baseline")
    assert not result["refused"] and "standalone program worth 20 credits" in result["answer"]
    assert "Your answer must agree with this rule" in proc.llm.prompts[-1]
