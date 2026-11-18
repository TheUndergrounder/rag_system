"""Applicant profile and clarifying questions ("ask instead of guessing").

Many admissions answers depend on who is asking: the application deadline,
the fee, the required documents and the tuition are different for a degree
applicant and an exchange student, and exchange dates differ per semester.

* ``build_profile`` collects the applicant's situation from everything the
  user wrote (rules, no model): category, semester, under 18, teaching language.
  The latest mention wins.
* ``needed`` decides whether the current question can't be answered well
  without a missing detail. Then the assistant asks one short question with
  clickable options instead of guessing.
* ``resume`` recognises the reply to that question, so the original question is
  answered with the new detail.
* ``with_profile`` adds the known details to the search question, so search,
  reranking and the answer all use them.
"""
from __future__ import annotations

import re

from src.doc_meta import CATEGORIES
from src.query_transform import mentioned_semester

# Every clarifying question starts with this text; it marks the message in the
# conversation history so the reply can be recognised.
MARKER = "Happy to help!"

_CATEGORY_PATTERNS = {
    "exchange": re.compile(
        r"\bexchange\b|visiting student|partner universit|home universit|\bnominat|learning agreement"
        r"|semester abroad|\berasmus\b|intensive chinese", re.I),
    "undergraduate": re.compile(
        r"\bundergraduate\b|\bundergrad\b|\bbachelor|\bfull degree\b|\bhigh school\b|\bcsca\b|four-year degree", re.I),
    "graduate": re.compile(r"\bmaster'?s?\b|\bmsc\b|\bph\.?\s?d\b|\bdoctoral\b|(?<!under)\bgraduate (?:degree|program|student|school)", re.I),
    "chinese_language": re.compile(r"(?<!intensive )\bchinese language (?:program|course|student)|\blanguage student\b|\blearn(?:ing)? chinese\b", re.I),
    "pre_university": re.compile(r"\bpre-?university\b|\bfoundation (?:year|program)", re.I),
}

_UNDER_18 = re.compile(r"\b(?:i'?m|i am|aged?)\s+(1[0-7])\b|\bunder\s*18\b|\bunder the age of 18\b|\bminor\b", re.I)
_ADULT = re.compile(r"\b(?:i'?m|i am|aged?)\s+(1[89]|[2-6]\d)\b(?!\s*(?:credits?|days?|months?|weeks?|%))", re.I)
_LANGUAGE = re.compile(r"\b(english|chinese)[- ]taught\b|\btaught in (english|chinese)\b", re.I)

# Questions whose answer differs per applicant category ...
_CATEGORY_TOPIC = re.compile(
    r"\bdeadline|\bapplication (?:period|fee|process|procedure|deadline)|\bhow (?:do|can|to) (?:i )?apply\b"
    r"|\bapply\b|\b(?:required|which|what) (?:documents|materials|papers)\b|\bdocuments? (?:do|should|must) i\b"
    r"|\brequirements?\b|\beligib|\btuition\b|\bhow much (?:does it|will it|is it) cost\b|\bcosts?\b"
    r"|^\W*(?:documents?|materials|papers|requirements?|fees?|deadlines?|costs?)\W*$"
    r"|\blanguage (?:test|requirement|score)|\bielts\b|\btoefl\b|\bhsk\b|\bduolingo\b|\bwhen (?:does|do) .*\bstart\b",
    re.I)
# ... unless it is about something that is the same for everyone or names its own scope.
_NO_CATEGORY_NEEDED = re.compile(
    r"scholarship|\bprize\b|\bform\b|template|download|\blink\b|\bcourse\b|credit|catalogue|catalog|\bdorm|\broom\b"
    r"|accommodation|insurance|\bvisa\b|physical exam|medical|residence permit|campus|under 18|guardian|passport",
    re.I)
# Exchange questions whose answer differs per semester.
_SEMESTER_TOPIC = re.compile(
    r"\bdeadline|\bnominat|application period|\bapply by\b|\bwhen (?:can|should|do|does|must|is)\b.*\b(?:apply|arrive|start|begin|register|due|open)"
    r"|\bregistration (?:date|period|day|time)|\borientation\b|\bstart date|\bsemester dates|\bacademic calendar", re.I)

# Rules that are the same in both semesters (e.g. "late arrivals are not accepted").
_SAME_FOR_EVERY_SEMESTER = re.compile(r"\blate\b|\bmiss(?:ed)?\b|after the .*deadline|\bdefer", re.I)

CATEGORY_OPTIONS = [
    {"slot": "undergraduate", "label": "Bachelor's degree", "value": "I'm applying for a full undergraduate (bachelor's) degree."},
    {"slot": "exchange", "label": "Exchange semester", "value": "I'm an exchange student from a partner university."},
    {"slot": "graduate", "label": "Master's or PhD", "value": "I'm applying for a master's or PhD degree."},
    {"slot": "chinese_language", "label": "Chinese language program", "value": "I'm applying for the Chinese language program."},
]
SEMESTER_OPTIONS = [
    {"slot": "fall", "label": "Fall semester (Sep – Jan)", "value": "I'm coming for the fall semester."},
    {"slot": "spring", "label": "Spring semester (Feb – Jun)", "value": "I'm coming for the spring semester."},
    {"slot": "both", "label": "Both semesters", "value": "Please tell me for both semesters."},
]


def _last_match(patterns: dict, text: str):
    best, pos = None, -1
    for key, pattern in patterns.items():
        for m in pattern.finditer(text or ""):
            if m.start() >= pos:
                best, pos = key, m.start()
    return best


def build_profile(user_texts: list[str]) -> dict:
    """The applicant's situation from what they wrote, oldest text first."""
    profile = {"category": None, "semester": None, "under_18": None, "teaching_language": None}
    for text in user_texts:
        if not text:
            continue
        # "exchange undergraduate student" is an exchange student: exchange wins within one message.
        category = "exchange" if _CATEGORY_PATTERNS["exchange"].search(text) else _last_match(_CATEGORY_PATTERNS, text)
        if category:
            profile["category"] = category
        semester = mentioned_semester(text)
        if semester:
            profile["semester"] = semester
        if re.search(r"\bboth semesters\b", text, re.I):
            profile["semester"] = "both"
        if _UNDER_18.search(text):
            profile["under_18"] = True
        elif _ADULT.search(text):
            profile["under_18"] = False
        lang = _LANGUAGE.search(text)
        if lang:
            profile["teaching_language"] = (lang.group(1) or lang.group(2)).lower()
    return profile


def describe(profile: dict) -> list[dict]:
    """Short labels for the UI ("Exchange study", "Spring semester")."""
    out = []
    if profile.get("category"):
        out.append({"slot": "category", "label": CATEGORIES[profile["category"]].capitalize()})
    if profile.get("semester"):
        out.append({"slot": "semester", "label": "Both semesters" if profile["semester"] == "both"
                    else f"{profile['semester'].capitalize()} semester"})
    if profile.get("teaching_language"):
        out.append({"slot": "teaching_language", "label": f"{profile['teaching_language'].capitalize()}-taught"})
    if profile.get("under_18"):
        out.append({"slot": "under_18", "label": "Under 18"})
    return out


def with_profile(search_question: str, profile: dict) -> str:
    """Append the known details that the search question does not mention yet."""
    notes = []
    category = profile.get("category")
    if category and not re.search(re.escape(category.replace("_", " ")), search_question, re.I):
        notes.append(f"applicant category: {CATEGORIES[category]}")
    semester = profile.get("semester")
    if semester and semester != "both" and not re.search(rf"\b{semester}\b", search_question, re.I):
        notes.append(f"semester: {semester}")
    if profile.get("under_18") and not re.search(r"under\s*18|minor", search_question, re.I):
        notes.append("the applicant is under 18")
    if not notes:
        return search_question
    if "Context for the request:" in search_question:
        return search_question + "; " + "; ".join(notes)
    return search_question + "\nContext for the request: " + "; ".join(notes)


def needed(question: str, profile: dict) -> dict | None:
    """The clarifying question to ask before answering, or None."""
    if not question or _NO_CATEGORY_NEEDED.search(question):
        return None
    if profile.get("category") is None and _CATEGORY_TOPIC.search(question):
        return {
            "slot": "category",
            "question": question,
            "answer": (f"{MARKER} The answer depends on how you're coming to BIT, because deadlines, "
                       "fees and documents are different for each group. Which of these describes you?\n\n"
                       + "\n".join(f"- {o['label']}" for o in CATEGORY_OPTIONS)),
            "options": CATEGORY_OPTIONS,
        }
    if (profile.get("category") == "exchange" and profile.get("semester") is None and _SEMESTER_TOPIC.search(question)
            and not _SAME_FOR_EVERY_SEMESTER.search(question)):
        return {
            "slot": "semester",
            "question": question,
            "answer": (f"{MARKER} Exchange dates are different for each semester. Which semester are you "
                       "planning to come for? BIT's fall semester runs from early September to mid January, "
                       "the spring semester from late February to late June.\n\n"
                       + "\n".join(f"- {o['label']}" for o in SEMESTER_OPTIONS)),
            "options": SEMESTER_OPTIONS,
        }
    return None


def is_clarification(message: str) -> bool:
    return isinstance(message, str) and message.startswith(MARKER)


def resume(query: str, history: list[dict] | None):
    """If the user is answering our clarifying question, return
    (original question, history before it); otherwise (None, history).

    Any reply counts: if it names a category or semester, the profile picks it
    up; if not, the original question is answered with what is known.
    """
    history = list(history or [])
    if len(history) >= 2:
        last, before = history[-1], history[-2]
        if (str(last.get("role")).lower() == "assistant" and is_clarification(last.get("content", ""))
                and str(before.get("role")).lower() == "user"):
            reply_is_new_question = bool(re.search(r"\?\s*$", query or "")) and len(query.split()) > 6
            if not reply_is_new_question:
                return before.get("content", ""), history[:-2]
    return None, history


def last_was_clarification(history: list[dict] | None) -> bool:
    for item in reversed(history or []):
        if str(item.get("role")).lower() == "assistant":
            return is_clarification(item.get("content", ""))
    return False
