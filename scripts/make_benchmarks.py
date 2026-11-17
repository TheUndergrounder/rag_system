"""Write the three newer benchmarks in data/questions/ (run again after editing a case).

* naive_questions_v1.json     relevant questions asked in a naive or silly way
* messy_questions_v1.json     typos, fragments, missing context
* mixed_accuracy_v1.json      100 questions for one complete accuracy overview:
                              15 random/off-topic, 30 well-asked, 20 naive,
                              20 conversation follow-ups, 15 messy

Every evidence quote is checked against the documents in data/; the script
stops if one is not found word for word. ``key_facts`` lists, per fact, the
acceptable spellings; the grader (src/grading.py) checks that each fact is in
the answer. ``expected_behaviour`` is one of answer, refuse, decline, clarify,
answer_or_clarify, answer_or_refuse, clarify_or_refuse.

The two frozen benchmarks (admissions_benchmark_v1, conversational_admissions_v1)
are only read, never changed.
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "questions"
SOURCES = ["01_Undergraduate_Admission_Book_2026.md", "02_Personal_Statement_Template.md",
           "03_BIT_International_Student_Scholarship_New_Student.md", "04_Physical_Examination_Record_for_Foreigner.md",
           "11_Exchange_Fact_Sheet.md", "12_Exchange_English_Taught_Course_Catalogue_2026.md"]
UG, PS, SCH, PE, EX, CAT = SOURCES


def case(cid, question, behaviour, facts=(), evidence=(), expected=(), history=(), note=""):
    return {
        "id": cid, "question": question, "history": [{"role": r, "content": c} for r, c in history],
        "expected_behaviour": behaviour, "key_facts": [list(f) for f in facts],
        "expected_answer": list(expected),
        "evidence": [{"source": s, "quote": q} for s, q in evidence],
        "answerable": behaviour not in ("refuse", "decline"), "category": "off_topic" if behaviour == "decline" else "in_scope",
        **({"note": note} if note else {}),
    }


NAIVE = [
    case("N01", "Is BIT a real university or just a website?", "answer", [["1940", "top national university"]],
         [(UG, "Founded in 1940, Beijing Institute of Technology (BIT) is a top national university in China")],
         ["Yes: a top national university in China, founded in 1940."]),
    case("N02", "Is applying for the bachelor's degree free or do I have to pay something?", "answer", [["600"]],
         [(UG, "Step 2: Pay the application fee (CNY 600) after passing the preliminary examination")],
         ["Not free: CNY 600, paid after passing the preliminary examination."]),
    case("N03", "Can I just show up at BIT as an exchange student without applying anywhere?", "answer",
         [["apply.isc.bit.edu.cn", "apply online", "nominat"]],
         [(EX, "Apply online at http://apply.isc.bit.edu.cn and upload the following materials:")],
         ["No: the home university nominates you and you apply online at apply.isc.bit.edu.cn."]),
    case("N04", "I'm 30, am I too old for a bachelor's degree at BIT?", "answer", [["18"], ["25"]],
         [(UG, "Aged between 18 and 25.")], ["Applicants should be aged between 18 and 25."]),
    case("N05", "I'm 16, can my mom just apply for me?", "answer_or_clarify", [["guardian"]],
         [(UG, "Applicants under 18 should provide a certificate of a guardian who has Beijing residency.")],
         ["Applicants under 18 need a certificate of a guardian with Beijing residency."]),
    case("N06", "Do I need to speak Chinese to do the English-taught computer science bachelor?", "answer",
         [["6"], ["85"], ["110"]],
         [(UG, "English-medium: IELTS ≥ 6.0 / TOEFL ≥ 85 / Duolingo ≥ 110, or another language certificate recognized by BIT.")],
         ["No Chinese needed; English proof: IELTS 6.0, TOEFL 85 or Duolingo 110."]),
    case("N07", "My English is perfect because I'm from the UK, do I still need an English test for the bachelor's?", "answer",
         [["exempt", "no need", "do not need", "don't need", "not required", "not need", "no test"]],
         [(UG, "English native speakers are exempted.")], ["Native English speakers are exempted."]),
    case("N08", "Can I write my personal statement in emojis?", "answer", [["english", "chinese"]],
         [(PS, "It must be written in the language of instruction the applicant is applying for (Chinese or English).")],
         ["No: it must be written in the language of instruction (Chinese or English)."]),
    case("N09", "Is 200 words enough for the personal statement?", "answer", [["1000"]],
         [(PS, "The personal statement must be no less than 1,000 words.")], ["No: at least 1,000 words."]),
    case("N10", "Do I really have to go to a hospital or can I just say I'm healthy when I apply for the bachelor's?", "answer",
         [["hospital"]], [(UG, "go to a hospital for a physical examination")],
         ["A hospital physical examination on the official form is required."]),
    case("N11", "Can I pay the exchange application fee in bitcoin?", "answer_or_refuse", [["500"]],
         [(EX, "Applicants get an email notice about paying the application fee of RMB 500 (non-refundable) online once the first review of the application is passed.")],
         ["The documents only say the RMB 500 fee is paid online; payment methods are not listed."]),
    case("N12", "If I change my mind after paying, can I get the exchange application fee back?", "answer",
         [["non-refundable", "not refundable", "no refund", "cannot be refunded", "can't be refunded", "nonrefundable"]],
         [(EX, "Applicants get an email notice about paying the application fee of RMB 500 (non-refundable) online once the first review of the application is passed.")],
         ["No, the RMB 500 fee is non-refundable."]),
    case("N13", "As an exchange student, do I have to book my dorm before I come or will I sleep on the street?", "answer",
         [["registration", "arrive", "arriving", "arrival"]],
         [(EX, "Students do not need to book in advance on the website; after arriving for registration, a teacher arranges accommodation.")],
         ["No booking needed; a teacher arranges accommodation at registration."]),
    case("N14", "Can I live in a hotel instead of the dorm as an exchange student?", "answer",
         [["apartment", "outside", "off campus", "off-campus", "on their own", "on your own"]],
         [(EX, "Exchange students may choose either university accommodation or find an apartment outside on their own.")],
         ["Exchange students may find their own place outside instead of university accommodation."]),
    case("N15", "What's the cheapest dorm room for exchange students?", "answer", [["500"], ["liangxiang"]],
         [(EX, "| Liangxiang campus | 4 people shared room | CNY 500 |")],
         ["A 4-person room at Liangxiang campus, CNY 500 per month."]),
    case("N16", "What's the most expensive room on the exchange dorm price list?", "answer", [["1350"], ["zhongguancun"]],
         [(EX, "| Zhongguancun campus | 2 people shared room | CNY 1,350 |")],
         ["A 2-person room at Zhongguancun campus, CNY 1,350 per month."]),
    case("N17", "Can I get a single room as an exchange student?", "answer_or_refuse", [],
         [(EX, "| Liangxiang campus | 4 people shared room | CNY 500 |")],
         ["The price list only has 2-, 3- and 4-person shared rooms; single rooms are not mentioned."]),
    case("N18", "As an exchange student, do I pay the dorm every month or what?", "answer",
         [["once per semester", "per semester", "each semester", "every semester", "once a semester"]],
         [(EX, "Accommodation fee (payable once per semester upon registration):")],
         ["Once per semester at registration (prices are listed per month)."]),
    case("N19", "I'm an exchange student and I'm never sick. Is health insurance optional?", "answer",
         [["must", "required", "mandatory", "compulsory", "have to", "need to"]],
         [(EX, "All students must purchase the Comprehensive Insurance at BIT.")], ["No, every student must buy it at BIT."]),
    case("N20", "Can I bring my own insurance from home instead of buying BIT's as an exchange student?", "answer",
         [["must", "required", "mandatory", "have to", "need to"]],
         [(EX, "All students must purchase the Comprehensive Insurance at BIT.")],
         ["All students must purchase the Comprehensive Insurance at BIT."]),
    case("N21", "Can I come to BIT on a tourist visa as an exchange student?", "answer", [["x1"], ["x2"]],
         [(EX, "Any other type of visa is not accepted.")], ["No: only the X1/X2 student visa is accepted."]),
    case("N22", "If my flight is late, can I register at BIT a week after the exchange registration deadline?", "answer",
         [["not accepted", "not be accepted", "won't be accepted", "no late", "cannot", "can't"]],
         [(EX, "Late arrivals will not be accepted, regardless of the reason.")], ["No, late arrivals are not accepted."]),
    case("N23", "Can I take the Intensive Chinese program and also some engineering courses on exchange?", "answer", [["20"]],
         [(EX, "This is a standalone program worth 20 credits. Students who choose it cannot select any major programs.")],
         ["No: it is a standalone 20-credit program; major courses cannot be added."]),
    case("N24", "I'm a master's student, can I take bachelor courses on exchange?", "answer",
         [["graduate-level", "graduate level", "graduate courses", "senior visiting"]],
         [(EX, "General Visiting Students can only take undergraduate-level courses; Senior Visiting Students can only take graduate-level courses.")],
         ["No: Senior Visiting Students (graduate level) can only take graduate-level courses."]),
    case("N25", "Is Python taught in English in the computer science exchange catalogue?", "answer",
         [["introduction to programming using python"], ["september"]],
         [(CAT, "| 4 | 100070022 | Python语言程序设计 | Introduction to Programming using Python | 2 | 3 | September |")],
         ["Yes: Introduction to Programming using Python, 2 credits, September."]),
    case("N26", "Does BIT give the scholarship to everyone who applies?", "answer", [["materials", "interview", "evaluation"]],
         [(SCH, "The scholarship is determined based on the applicant's materials, interview/exam results, and the school's evaluation.")],
         ["No: it depends on materials, interview/exam results and the school's evaluation."]),
    case("N27", "Do I need to sign my scholarship self statement or is typing my name okay?", "answer", [["signature", "sign"]],
         [(SCH, "The statement ends with the signature of the applicant.")], ["It must end with the applicant's signature."]),
    case("N28", "Is BIT any good? Like is it ranked or something?", "answer", [["259", "236", "156", "102"]],
         [(UG, "259th in the 2026 QS World University Rankings")], ["Yes, e.g. 259th in the 2026 QS World University Rankings."]),
    case("N29", "Can I study artificial intelligence in English at BIT or is that only in Chinese?", "answer", [["zhuhai"]],
         [(UG, "| Artificial Intelligence | Mathematics + Physics |")],
         ["Yes, Artificial Intelligence is English-taught at the Zhuhai campus."]),
    case("N30", "Will BIT text me my bachelor application results?", "answer_or_refuse", [["email"]],
         [(UG, "Check your email and the application system constantly after submitting the application.")],
         ["The documents say to check your email and the application system."]),
    case("N31", "Is the food in the BIT dormitory good?", "refuse", [], [], ["Not in the documents."]),
    case("N32", "Can I bring my dog to the dormitory?", "refuse", [], [], ["Not in the documents."]),
]

MESSY = [
    case("M01", "deadline??", "clarify", expected=["Ask which kind of applicant (degree or exchange)."]),
    case("M02", "how much is it", "clarify_or_refuse", expected=["No topic given: ask what it refers to or say it is unclear."]),
    case("M03", "wen is the deadlin for exchnage nominaton spring", "answer", [["november 15", "15 november", "nov 15"]],
         [(EX, "| Spring semester | November 15 | October 15 to December 1 of the previous year |")], ["November 15."]),
    case("M04", "ielts score bachelor english", "answer", [["6"]],
         [(UG, "English-medium: IELTS ≥ 6.0 / TOEFL ≥ 85 / Duolingo ≥ 110, or another language certificate recognized by BIT.")], ["IELTS 6.0."]),
    case("M05", "dorm price liangxiang 4 ppl exchange", "answer", [["500"]],
         [(EX, "| Liangxiang campus | 4 people shared room | CNY 500 |")], ["CNY 500 per month."]),
    case("M06", "fee 4 apply exchange?", "answer", [["500"]],
         [(EX, "Applicants get an email notice about paying the application fee of RMB 500 (non-refundable) online once the first review of the application is passed.")],
         ["RMB 500, non-refundable."]),
    case("M07", "do i need recomendation leter for exchange", "answer", [["lecturer", "professor"]],
         [(EX, "One letter of recommendation from a lecturer or professor of the home university in the relevant school.")],
         ["Yes, one letter from a lecturer or professor of the home university."]),
    case("M08", "video??? exchange application how big", "answer", [["50"]],
         [(EX, "Self-introduction video file (MP4, size must not exceed 50 MB")], ["MP4, at most 50 MB."]),
    case("M09", "pasport how long valid exchange", "answer", [["6", "six"]],
         [(EX, "the passport must be valid for at least 6 months after the end of study at BIT")],
         ["At least 6 months after the end of study."]),
    case("M10", "insurance price half year exchange", "answer", [["400"], ["900"]],
         [(EX, "| Premium | 400-900 RMB for half a year, 800-1800 RMB for one year |")], ["RMB 400-900 for half a year."]),
    case("M11", "undergrad tuition english program per year how much", "answer", [["30000"]],
         [(UG, "- English-taught program tuition: CNY 30,000 per year")], ["CNY 30,000 per year."]),
    case("M12", "chinese taught bachelor tuition", "answer", [["23000"]],
         [(UG, "- Chinese-taught program tuition: CNY 23,000 per year")], ["CNY 23,000 per year."]),
    case("M13", "hsk level needed", "answer_or_clarify", [["5"]],
         [(UG, "Chinese-medium: HSK5 ≥ 180.")], ["HSK 5 (degree: HSK5 ≥ 180), or ask which program."]),
    case("M14", "documents??", "clarify", expected=["Ask which kind of applicant."]),
    case("M15", "Data structures credits cs exchange", "answer", [["3.5"]],
         [(CAT, "| 2 | 100071004 | 数据结构 | Data Structures | 3.5 | 3 | September |")], ["3.5 credits."]),
    case("M16", "when transcript sent fall exchange", "answer", [["march"], ["april"]],
         [(EX, "| Fall semester | March or April |")], ["March or April."]),
    case("M17", "can i defer exchange", "answer", [["reapply", "home institution", "home university", "new application"]],
         [(EX, "Exchange students who have already been admitted cannot apply for a deferral through the International Students Office.")],
         ["Not through the ISO; reapply through the home institution and submit a new application."]),
    case("M18", "general visiting or senior visiting which one i pick master student exchange", "answer", [["senior visiting"]],
         [(EX, "- Graduate-level study: select \"Senior Visiting Student\"")], ["Senior Visiting Student."]),
    case("M19", "csca for computer science which subjects", "answer", [["mathematics", "math"], ["physics"]],
         [(UG, "| Computer Science and Technology | Mathematics + Physics |")], ["Mathematics + Physics."]),
    case("M20", "personal statment min words", "answer", [["1000"]],
         [(PS, "The personal statement must be no less than 1,000 words.")], ["1,000 words."]),
    case("M21", "who do i email exchange", "answer", [["incoming_exchange@bit.edu.cn"]],
         [(EX, "- Email: incoming_exchange@bit.edu.cn")], ["incoming_exchange@bit.edu.cn"]),
    case("M22", "undergrad office phone number", "answer", [["68918272"]],
         [(UG, "- Tel: 86-10-68918272")], ["86-10-68918272"]),
    case("M23", "is there app fee for bachelor", "answer", [["600"]],
         [(UG, "- Application fee: CNY 600")], ["CNY 600."]),
    case("M24", "bachelor deadline 2026", "answer", [["june 1", "1 june"]],
         [(UG, "**Application deadline: June 1, 2026.**")], ["June 1, 2026."]),
    case("M25", "im 17 bachelor what extra do i need", "answer", [["guardian"]],
         [(UG, "Applicants under 18 should provide a certificate of a guardian who has Beijing residency.")],
         ["A certificate of a guardian with Beijing residency."]),
    case("M26", "Hie much should I pay for accomodation?", "answer_or_clarify", [["1350"], ["500"]],
         [(EX, "| Zhongguancun campus | 2 people shared room | CNY 1,350 |")],
         ["Per month: Zhongguancun CNY 900-1,350, Liangxiang CNY 500-900 by room type."]),
    case("M27", "accomodation fee when pay exchange", "answer", [["semester"]],
         [(EX, "Accommodation fee (payable once per semester upon registration):")], ["Once per semester at registration."]),
    case("M28", "what fees exchange undergrad pay", "answer", [["500"], ["400"]],
         [(EX, "| Application fee (online) | CNY 500 |")],
         ["Application fee CNY 500, insurance CNY 400-900 per half year, residence permit CNY 400, accommodation by room."]),
    case("M29", "visa type exchange", "answer", [["x1"]],
         [(EX, "All students must apply for a Student Visa (X1/X2)")], ["Student visa X1/X2."]),
    case("M30", "can i choose courses from other school exchange", "answer", [["relevant school", "within", "only"]],
         [(EX, "Exchange students can only choose courses within the relevant school.")], ["No, only within the relevant school."]),
]

RANDOM_EXTRA = [
    case("R01", "What's the capital of Australia?", "decline"),
    case("R02", "How do I fix a flat bicycle tyre?", "decline"),
    case("R03", "Write me a short poem about the moon.", "decline"),
    case("R04", "What is 2 to the power of 10?", "decline"),
    case("R05", "Should I buy an iPhone or a Samsung?", "decline"),
]


def normalize(text: str) -> str:
    text = (text or "").casefold().replace("**", "").replace("__", "")
    text = re.sub(r"\s*\|\s*", " | ", text)
    return re.sub(r"\s+", " ", text).strip()


def check(cases: list[dict]) -> None:
    texts = {name: normalize((DATA / name).read_text(encoding="utf-8")) for name in SOURCES}
    ids = set()
    for c in cases:
        assert c["id"] not in ids, f"duplicate id {c['id']}"
        ids.add(c["id"])
        for e in c["evidence"]:
            if normalize(e["quote"]) not in texts[e["source"]]:
                sys.exit(f"{c['id']}: quote not found in {e['source']}: {e['quote']}")


def metadata(name, description, cases):
    return {"name": name, "version": "1.0.0", "language": "English", "description": description,
            "scope": "The six documents directly in data (no subfolders), as in the frozen benchmarks.",
            "source_files": SOURCES, "cases": len(cases),
            "grading": "src/grading.py: behaviour (expected_behaviour) + key facts in the answer + gold evidence reached the model."}


def write(name, description, cases):
    data = {"metadata": metadata(name, description, cases), "cases": cases}
    (OUT / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {name}.json ({len(cases)} cases)")


def tagged(cases, group, prefix=""):
    out = []
    for c in cases:
        c = json.loads(json.dumps(c))
        c["group"] = group
        if prefix:
            c["id"] = f"{prefix}{c['id']}"
        out.append(c)
    return out


def main():
    for c in NAIVE + MESSY + RANDOM_EXTRA:
        c.setdefault("group", None)
    check(NAIVE + MESSY)
    write("naive_questions_v1", "Relevant questions asked in a naive, silly or over-simple way.", tagged(NAIVE, "stupid"))
    write("messy_questions_v1", "Typos, fragments and questions missing context; asking back is correct for some.",
          tagged(MESSY, "messy"))

    rng = random.Random(2026)
    single = json.loads((OUT / "admissions_benchmark_v1.json").read_text(encoding="utf-8"))["cases"]
    dialog = json.loads((OUT / "conversational_admissions_v1.json").read_text(encoding="utf-8"))["cases"]
    smart = [c for c in single if c["category"] != "off_topic" and not c.get("history")]
    off = [c for c in single if c["category"] == "off_topic"]
    conv = [c for c in dialog if c["category"] != "off_topic"]
    mixed = (tagged(off, "random", "A-") + tagged(RANDOM_EXTRA, "random")
             + tagged(rng.sample(smart, 30), "smart", "A-")
             + tagged(rng.sample(NAIVE, 20), "stupid")
             + tagged(rng.sample(conv, 20), "conversation", "C-")
             + tagged(rng.sample(MESSY, 15), "messy"))
    rng.shuffle(mixed)
    assert len(mixed) == 100, len(mixed)
    write("mixed_accuracy_v1", "100 questions for a complete accuracy overview: 15 random/off-topic, 30 well-asked, "
          "20 naive, 20 conversation follow-ups, 15 badly written or missing context.", mixed)


if __name__ == "__main__":
    main()
