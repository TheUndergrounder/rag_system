"""Topic routing: important questions always get the right official section.

Some questions are asked all the time but are hard for the search: "How much
is the dormitory?" shares almost no words with the price table ("Campus |
Room type | Price per month"), and typos ("accomodation", "dormitary") make it
worse. For those topics this module

1. fixes common misspellings of key words ("accomodation" -> "accommodation"),
2. recognises the topic from keywords ("dorm", "housing", "room" + "how much"...),
3. adds search words so the search finds the right passages,
4. *pins* the official section(s) for that topic, so the model always gets
   them, whatever the search scores were, and
5. for price and date tables returns the table itself, which the web page shows
   under the answer ("From the official document"), so the figures appear even
   if the model words its answer badly.

The sections are read straight from the Markdown documents in ``DATA_DIR``,
so this works without rebuilding the index. Which section is pinned depends on
the applicant: exchange students get the exchange fact sheet, degree
applicants the undergraduate admission book.

To add a topic, add a ``Topic`` to ``TOPICS`` below.
"""
from __future__ import annotations

import difflib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from src.config import DATA_DIR

# --- 1. Typos -------------------------------------------------------------------------------

# Long key words that are often misspelled. Only these are corrected.
KEY_WORDS = (
    "accommodation", "accommodations", "dormitory", "dormitories", "tuition", "scholarship", "scholarships",
    "insurance", "nomination", "transcript", "transcripts", "calendar", "deadline", "deadlines",
    "expensive", "semester", "semesters", "university", "requirements", "residence", "passport",
    "examination", "certificate", "guardian", "deferral", "registration", "recommendation", "intensive",
    "statement", "personal", "letter", "visiting", "catalogue",
)
_WORD = re.compile(r"[A-Za-z]{6,}")


def fix_typos(text: str) -> str:
    """"How much is the accomodation in the dormitary?" -> "... accommodation in the dormitory?"."""
    if not text:
        return text

    def repl(m):
        word = m.group(0)
        low = word.lower()
        if low in KEY_WORDS:
            return word
        match = difflib.get_close_matches(low, KEY_WORDS, n=1, cutoff=0.85)
        return match[0] if match else word

    return _WORD.sub(repl, text)


# --- 2. Topics ------------------------------------------------------------------------------

HOUSING = re.compile(
    r"\b(?:accommodations?|accommodate|dorms?|dormitor(?:y|ies)|housing|hostels?|rooms?|roommates?|apartments?"
    r"|rent|bed|where (?:will|would|do|can|should|shall) (?:i|we|students) (?:live|stay|sleep)"
    r"|live on campus|living on campus|stay on campus)\b", re.I)
COST = re.compile(
    r"\b(?:how much|price|prices|pricing|priced|costs?|costing|fees?|pay|paying|paid|expensive|cheap|cheaper"
    r"|cheapest|afford|affordable|cny|rmb|yuan|budget|per month|monthly)\b", re.I)


@dataclass
class Pin:
    """One official section. ``file`` is the start of the file name, ``heading`` the heading path
    ("Preparation Before Arrival > Estimated Costs"). ``table`` picks one table of the section
    (a regular expression on its caption and header); ``show`` shows that table to the user.
    ``who`` = applicant groups it is for: exchange, degree (all other groups) or unknown."""
    file: str
    heading: str
    table: str | None = None
    show: bool = False
    who: tuple = ("exchange", "degree", "unknown")


@dataclass
class Topic:
    name: str
    label: str
    pattern: re.Pattern
    search_words: str
    pins: list = field(default_factory=list)
    requires: re.Pattern | None = None      # must also match
    excludes: re.Pattern | None = None      # must not match
    show_when: re.Pattern | None = None     # show tables only when this matches (None = always)
    yields_to: tuple = ()                   # skip when one of these topics matched
    admissions_words: re.Pattern | None = None  # only these make an "off-topic" question an admissions one
    key: re.Pattern | None = None           # the rule lines quoted under the answer when it misses them
    key_when: re.Pattern | None = None      # ...only for questions like this (None = always)
    key_always: bool = False                # quote the key lines even if the question shares no words with them


TOPICS = [
    Topic(
        "accommodation", "Accommodation", HOUSING,
        "accommodation dormitory room type price per month campus shared room",
        [
            Pin("11_", "Preparation Before Arrival > Accommodation", who=("exchange", "unknown")),
            Pin("11_", "Preparation Before Arrival > Estimated Costs", table=r"room type", show=True, who=("exchange",)),
            Pin("11_", "Preparation Before Arrival > Estimated Costs", table=r"room type", who=("unknown",)),
            Pin("01_", "Duration and Fees > Accommodation", show=True, who=("degree", "unknown")),
        ],
        excludes=re.compile(r"\bscholarship", re.I),
        key=re.compile(r"do not need to book|either university accommodation|payable once per semester", re.I),
        key_when=re.compile(r"\bmonth|\bsemester|\bwhen\b|\bhow often|\bbook|\breserv|\bin advance\b|\bbefore i (?:come|arrive)|\bonline\b|\boutside\b|\boff[- ]campus"
                            r"|\bapartment|\bhotel|\bown place|\bstreet\b|\bguaranteed\b", re.I),
        # The price table is shown for price questions, room types and short questions ("dorm price?").
        show_when=re.compile(COST.pattern + r"|\broom types?\b|\btypes? of (?:rooms?|accommodation|dorms?)|\bshared\b"
                             r"|\boptions\b|\bcampus(?:es)?\b|^\W*\w+(?:\W+\w+){0,3}\W*$", re.I),
    ),
    Topic(
        "insurance", "Insurance", re.compile(r"\binsurance\b|\binsured\b", re.I),
        "comprehensive insurance premium",
        [
            Pin("11_", "Preparation Before Arrival > Insurance", show=True, who=("exchange", "unknown")),
            Pin("01_", "Duration and Fees", who=("degree",)),
        ],
        excludes=re.compile(r"\bscholarship", re.I),
        key=re.compile(r"must purchase", re.I),
    ),
    Topic(
        "costs", "Fees and costs",
        re.compile(r"\btuition\b|\bapplication fee\b|\bresidence permit\b|" + COST.pattern, re.I),
        "fees tuition application fee costs CNY",
        [
            Pin("11_", "Nomination and Application > After applying", who=("exchange",)),
            Pin("11_", "Preparation Before Arrival > Estimated Costs", table=r"\bitem\b", show=True, who=("exchange",)),
            Pin("01_", "Duration and Fees", who=("degree", "unknown")),
            Pin("01_", "Application Procedure", who=("degree", "unknown")),
        ],
        excludes=re.compile(r"\bscholarship|\bstipend", re.I),
        key=re.compile(r"application fee|tuition|insurance fee|residence permit fee", re.I),
        yields_to=("accommodation", "insurance"),
        # "How much does a laptop cost?" stays off-topic; "tuition" or "application fee" does not.
        admissions_words=re.compile(r"\btuition\b|\bapplication fee\b|\bresidence permit\b|\bbit\b|\bapply", re.I),
    ),
    Topic(
        "deadlines", "Deadlines",
        re.compile(r"\bdeadlines?\b|\bdue date|\bnomination (?:deadline|period|date)s?\b|\bwhen\b.*\bnominat|\bnominat\w*\b.*\b(?:due|when)\b|\bwhen is (?:that|it) due\b|\bapplication (?:period|window)|\bwhen (?:can|should|do|must) i apply"
                   r"|\b(?:apply|application) (?:by|until|before)\b|\blast day to apply|\bwhen (?:does|do) (?:the )?applications? (?:open|close)",
                   re.I),
        "deadline nomination deadline application period",
        [
            Pin("11_", "Nomination and Application > Deadlines", show=True, who=("exchange",)),
            Pin("01_", "Application Procedure", who=("degree",)),
        ],
        excludes=re.compile(r"\bscholarship|\bregist", re.I),
        key=re.compile(r"deadline", re.I),
    ),
    Topic(
        "calendar", "Academic calendar",
        re.compile(r"\bacademic calendar\b|\bcalendar\b|\bsemesters? (?:start|starts|begin|begins|end|ends|dates?|period)"
                   r"|\bwhen (?:does|do|will) (?:the )?(?:fall |spring )?(?:semester|term|classes|school|lectures)", re.I),
        "academic calendar fall semester spring semester period",
        [Pin("11_", "Academic Calendar", show=True, who=("exchange", "unknown"))],
    ),
    Topic(
        "transcripts", "Transcripts",
        re.compile(r"\btranscripts?\b", re.I),
        "transcripts will be sent in exchange period",
        [Pin("11_", "Upon Arrival > Transcripts", show=True, who=("exchange",))],
        requires=re.compile(r"\bwhen\b|\bsent\b|\bsend\b|\breceive\b|\bget (?:my|the)\b|\bafter\b", re.I),
    ),
    Topic(
        "language", "Language requirements",
        re.compile(r"\bielts\b|\btoefl\b|\bduolingo\b|\bhsk\b|\blanguage (?:requirements?|tests?|certificates?|proficiency|scores?|level)"
                   r"|\benglish (?:level|tests?|requirements?|certificates?|scores?|proficiency|assessment)|\bnative (?:english )?speakers?\b"
                   r"|\b(?:need|take|do) (?:a|an|any) (?:english |language )?(?:test|exam)\b|\bassess\w* my english|\bmy english\b"
                   r"|\bspeak chinese\b|\bknow chinese\b|\bchinese (?:level|skills?|required|requirement)\b", re.I),
        "language proficiency IELTS TOEFL Duolingo HSK",
        [
            Pin("11_", "Nomination and Application > Application and Supporting Documents", who=("exchange",)),
            Pin("01_", "Application Materials (* = required)", who=("degree", "unknown")),
        ],
        key=re.compile(r"native speakers?|exempt|IELTS|HSK|during the interview", re.I),
    ),
    Topic(
        "documents", "Application documents",
        re.compile(r"\b(?:what|which|required) (?:documents|materials|papers)\b|\bdocuments? (?:do|should|must|shall) i\b"
                   r"|\bapplication materials\b|\bwhat (?:do|should|must) i (?:need to )?(?:submit|upload|prepare|send)\b"
                   r"|\bwhat do i need (?:to apply|for (?:the|my) application)|\bwhat (?:else|extra) do i need\b|\bdiploma\b|\bnotari[sz]\w*"
                   r"|\bcertified\b|\bhard[- ]?cop(?:y|ies)\b|\bpaper (?:copy|copies|documents)\b|\bfinancial guarantee\b|\bnon-?criminal\b"
                   r"|\brecommendation\b|\breference letter\b|\bcsca\b(?![^.?]*\bsubjects?\b)|\bbank (?:proof|statements?)\b|\bpolice (?:record|certificate)\b|\bcriminal record\b|\bwhich papers\b", re.I),
        "application materials required documents",
        [
            Pin("11_", "Nomination and Application > Application and Supporting Documents", who=("exchange",)),
            Pin("11_", "Nomination and Application > After applying", who=("exchange",)),
            Pin("01_", "Application Materials (* = required)", who=("degree", "unknown")),
            Pin("01_", "Application Procedure", who=("degree", "unknown")),
        ],
        key=re.compile(r"only necessary when|no longer need hard-copy|certified|notari|under 18|if not yet available"
                       r"|needs to be uploaded before|letter of recommendation", re.I),
    ),
    Topic(
        "programs", "English-taught programs",
        re.compile(r"\b(?:which|what|list of|all(?: the)?) (?:english[- ]taught )?(?:programs|programmes|majors|bachelors?|degrees)\b"
                   r"|\benglish[- ]taught (?:programs|programmes|majors)\b|\bcsca subjects?\b|\bwhich subjects\b|\bsubjects? (?:do|should|must) i\b.*\bcsca\b"
                   r"|\b(?:study|studying|major in|degree in|programs? in|bachelor in)\b.*\bin english\b|\btaught in english\b|\bonly in chinese\b", re.I),
        "English-taught programs CSCA required subjects campus",
        [
            Pin("01_", "English-Taught Programs > Beijing campus", show=True, who=("degree", "unknown")),
            Pin("01_", "English-Taught Programs > Zhuhai campus", show=True, who=("degree", "unknown")),
        ],
        excludes=re.compile(r"\bexchange\b|\bcourses?\b", re.I),
    ),
    Topic(
        "contacts", "Contacts",
        re.compile(r"\bcontacts?\b|\bphone\b|\btelephone\b|\bemail address\b"
                   r"|\bwho (?:can|should|do|does|could) (?:i|we|they|he|she|my \w+) (?:ask|contact|write|email|e-mail|call|talk)"
                   r"|\b(?:admission|admissions) (?:office|officer)\b", re.I),
        "contact office email telephone admission officer",
        [
            Pin("11_", "Admission Officer", who=("exchange", "unknown")),
            Pin("01_", "Contact > Beijing campus", who=("degree", "unknown")),
            Pin("01_", "Contact > Zhuhai campus", who=("degree",)),
        ],
        key=re.compile(r"^(?:Email|Tel):", re.I),
        key_always=True,
    ),
]
# Topics found in the questions applicants actually ask (see data/questions). The section names
# are the headings of the official documents.
MORE_TOPICS = [
    Topic(
        "apply_how", "How to apply",
        re.compile(r"\bhow (?:do|can|should|to|would) (?:i |we )?apply\b|\bwhere (?:do|can|should) i apply\b|\bapply (?:online|where)\b"
                   r"|\bapplication (?:process|procedure|system|website|portal|steps)\b|\bwithout applying\b|\bshow up\b"
                   r"|\bjust (?:come|turn up|arrive)\b|\bapply anywhere\b|\bhow (?:does|do) (?:the )?(?:application|applying) work"
                   r"|\bsteps to apply\b|\bwhere is the application\b", re.I),
        "apply online application system nomination",
        [
            Pin("11_", "Nomination and Application > Nomination", who=("exchange",)),
            Pin("11_", "Nomination and Application > Application and Supporting Documents", who=("exchange",)),
            Pin("01_", "Application Procedure", who=("degree", "unknown")),
        ],
        key=re.compile(r"apply online|apply\.isc\.bit\.edu\.cn|nomination form", re.I),
    ),
    Topic(
        "intensive_chinese", "Intensive Chinese Language Program",
        re.compile(r"\bintensive chinese\b|\bchinese (?:language )?(?:program|programme|course|courses|class|classes|lessons)\b"
                   r"|\blearn(?:ing)? chinese\b", re.I),
        "Intensive Chinese Language Program standalone credits major programs",
        [
            Pin("11_", "Upon Arrival > Reminders for Intensive Chinese Language Programs", who=("exchange", "unknown")),
            Pin("11_", "Upon Arrival > Courses available", who=("exchange", "unknown")),
            Pin("11_", "Upon Arrival > Reminders for major programs", who=("exchange", "unknown")),
        ],
        key=re.compile(r"standalone|Chinese language course \(4 credits\)", re.I),
        key_always=True,
    ),
    Topic(
        "exchange_courses", "Courses for exchange students",
        re.compile(r"\b(?:bachelor|undergraduate|graduate|master'?s?|major|engineering|which|what|any|more|extra|other) (?:level |-level )?courses?\b"
                   r"|\bcourses? (?:can|may|do|should|could) i\b|\bvisiting students?\b|\blearning agreement\b|\bcourse (?:selection|registration|places?|list)\b"
                   r"|\bguarantee\w* (?:me )?(?:a )?(?:place|seat|spot|courses?)|\btake (?:graduate|bachelor|undergraduate|master)"
                   r"|\b(?:general|senior) visiting\b|\b(?:choose|pick|select|take) (?:\w+ )?courses?\b", re.I),
        "courses exchange General Visiting Student Senior Visiting Student learning agreement",
        [
            Pin("11_", "Upon Arrival > Reminders for major programs", who=("exchange",)),
            Pin("11_", "Nomination and Application > Application type in the system", who=("exchange",)),
            Pin("11_", "Upon Arrival > Learning Agreement", who=("exchange",)),
        ],
        excludes=re.compile(r"\bintensive chinese\b|\bcredits?\b.*\bsemester\b", re.I),
        key=re.compile(r"can only (?:take|choose)|cannot guarantee", re.I),
    ),
    Topic(
        "passport", "Passport",
        re.compile(r"\bpassport\b", re.I),
        "passport valid at least 6 months",
        [
            Pin("11_", "Nomination and Application > Application and Supporting Documents", who=("exchange",)),
            Pin("11_", "Nomination and Application > Eligibility", who=("exchange",)),
            Pin("01_", "Qualification", who=("degree", "unknown")),
        ],
        key=re.compile(r"passport must be valid", re.I),
        key_always=True,
    ),
    Topic(
        "visa", "Visa",
        re.compile(r"\bvisas?\b|\bx1\b|\bx2\b|\bjw ?202\b|\bdq form\b", re.I),
        "student visa X1 X2 admission letter JW202",
        [
            Pin("11_", "Preparation Before Arrival > Visa application", who=("exchange", "unknown", "degree")),
            Pin("11_", "Nomination and Application > After applying", who=("exchange", "unknown")),
        ],
        key=re.compile(r"Student Visa \(X1/X2\)|Any other type of visa|no longer need hard-copy", re.I),
    ),
    Topic(
        "deferral", "Deferral",
        re.compile(r"\bdefer\w*|\bpostpon\w*|\bstart (?:a )?(?:semester )?later\b|\bnext semester instead\b|\bmove my exchange\b", re.I),
        "deferral reapply nomination new application",
        [Pin("11_", "Nomination and Application > Deferral", who=("exchange", "unknown"))],
        key=re.compile(r"cannot apply for a deferral|Reapply|new application", re.I),
        key_always=True,
    ),
    Topic(
        "registration", "Registration and arrival",
        re.compile(r"\bregist(?:er|ration)\b.*\b(?:late|after|deadline|miss|week)|\blate (?:arrival|arrive)|\barrive (?:late|after|later)"
                   r"|\bflight\b|\bmiss(?:ed)? (?:the )?registration|\bcome (?:late|later)\b", re.I),
        "registration deadline late arrivals",
        [Pin("11_", "Upon Arrival > Registration", who=("exchange", "unknown"))],
        key=re.compile(r"Late arrivals will not be accepted", re.I),
        key_always=True,
    ),
    Topic(
        "video", "Self-introduction video",
        re.compile(r"\bvideos?\b", re.I),
        "self-introduction video MP4 50 MB",
        [Pin("11_", "Nomination and Application > Application and Supporting Documents", who=("exchange", "unknown"))],
        key=re.compile(r"video file", re.I),
        key_always=True,
    ),
    Topic(
        "eligibility", "Who can apply",
        re.compile(r"\beligib\w*|\bwho can apply\b|\bsemesters?\b.*\b(?:home (?:university|institution)|before applying|complete)"
                   r"|\bqualif\w*|\bage limit|\bhow old\b|\btoo old\b|\bchinese citizens?\b|\bpartner (?:university|institution)", re.I),
        "eligibility semesters home institution qualification age",
        [
            Pin("11_", "Nomination and Application > Eligibility", who=("exchange",)),
            Pin("01_", "Qualification", who=("degree", "unknown")),
        ],
        excludes=re.compile(r"\bscholarship", re.I),
        key=re.compile(r"at least two semesters|Aged between", re.I),
        key_always=True,
    ),
    Topic(
        "guardian", "Applicants under 18",
        re.compile(r"\bguardian\b|\bunder 18\b|\b(?:i'?m|i am|im) 1[4-7]\b|\b1[4-7] (?:years? old|yo)\b|\bminor\b", re.I),
        "under 18 certificate of a guardian Beijing residency",
        [
            Pin("01_", "Qualification", who=("degree", "unknown", "exchange")),
            Pin("01_", "Application Materials (* = required)", who=("degree", "unknown")),
        ],
        key=re.compile(r"under 18", re.I),
        key_always=True,
    ),
    Topic(
        "scholarship", "Scholarships",
        re.compile(r"\bscholarships?\b|\bprizes?\b|\bstipend\b|\bannual review\b|\bfunding\b|\bfree tuition\b", re.I),
        "scholarship tuition university accommodation stipend prize annual review",
        [
            Pin("01_", "Scholarships > (4) BIT International Student Scholarship", who=("degree", "unknown")),
            Pin("03_", "Application requirements", who=("degree", "unknown")),
            Pin("01_", "Scholarships > (1) Chinese Government Scholarship (only for Chinese-taught programs)", who=("degree", "unknown")),
            Pin("01_", "Scholarships > (2) Beijing Government Scholarship (only for Beijing campus)", who=("degree", "unknown")),
            Pin("01_", "Scholarships > (3) Guangdong Government Outstanding International Student Scholarship (only for Zhuhai campus)",
                who=("degree", "unknown")),
        ],
        excludes=re.compile(r"\bself[- ]statement\b|\bform\b", re.I),
        key=re.compile(r"annual review|determined based on|only for", re.I),
    ),
    Topic(
        "scholarship_form", "Scholarship application form",
        re.compile(r"\bself[- ]statement\b|\bscholarship (?:application )?form\b|\bupload (?:formats?|it)\b|\bpdf or jpg\b"
                   r"|\bformats? (?:are )?accepted\b", re.I),
        "scholarship application form self statement PDF JPG",
        [
            Pin("03_", "Self Statement"),
            Pin("03_", "Application requirements"),
        ],
        key=re.compile(r"PDF or JPG|describes in detail|signature", re.I),
    ),
    Topic(
        "personal_statement", "Personal statement",
        re.compile(r"\bpersonal statement\b|\bstatement of purpose\b|\bhow (?:long|many words)\b.*\bstatement|\bwords?\b.*\bstatement", re.I),
        "personal statement 1,000 words language of instruction",
        [
            Pin("02_", "Requirements", who=("degree", "unknown")),
            Pin("11_", "Nomination and Application > Application and Supporting Documents", who=("exchange",)),
        ],
        key=re.compile(r"no less than 1,?000 words|minimum of 1000 words|language of instruction", re.I),
        key_always=True,
    ),
    Topic(
        "physical_exam", "Physical examination",
        re.compile(r"\bphysical exam\w*|\bmedical\b|\bhealth (?:check|certificate|form|record|exam\w*)\b|\bhospital\b|\bhealthy\b"
                   r"|\bdoctor\b|\bphysician\b", re.I),
        "Physical Examination Record for Foreigner hospital",
        [
            Pin("04_", "Section 5: Sign-off"),
            Pin("04_", "Section 3: Physical examination (filled in by the physician)"),
            Pin("01_", "Application Materials (* = required)", who=("degree", "unknown")),
            Pin("11_", "Nomination and Application > Application and Supporting Documents", who=("exchange",)),
        ],
        excludes=re.compile(r"\binsurance\b", re.I),
        key=re.compile(r"hospital|Physical Examination Record", re.I),
    ),
    Topic(
        "results", "Application results",
        re.compile(r"\b(?:application|admission) (?:results?|decision|status)\b|\bresults?\b.*\b(?:application|admission|accepted)\b"
                   r"|\btext me\b|\bhear back\b|\bnotif\w*|\badmission letter\b|\b(?:how|when) will i know\b|\bget (?:accepted|admitted)\b", re.I),
        "check your email application system admission letter",
        [
            Pin("01_", "Application Procedure", who=("degree", "unknown")),
            Pin("11_", "Nomination and Application > After applying", who=("exchange",)),
        ],
        excludes=re.compile(r"\bcsca\b|\bvisa\b", re.I),
        key=re.compile(r"Check your email|sent electronically", re.I),
    ),
    Topic(
        "ranking", "About BIT and rankings",
        re.compile(r"\brank\w*|\bany good\b|\breputation\b|\bqs\b|\bfamous\b|\bgood (?:university|school)\b|\bhow good\b"
                   r"|\btop universit\w*|\babout bit\b|\bwhat is bit\b|\btell me about bit\b|\breal university\b|\blegit\w*", re.I),
        "BIT rankings QS ARWU reputation",
        [Pin("01_", "About BIT")],
        key=re.compile(r"QS World University Rankings|^Founded in 1940", re.I),
        admissions_words=re.compile(r"\bbit\b|\bbeijing institute", re.I),
        key_always=True,
    ),
]

_ORDER = ["accommodation", "insurance", "deadlines", "calendar", "transcripts", "intensive_chinese", "exchange_courses",
          "scholarship_form", "scholarship", "personal_statement", "physical_exam", "guardian", "deferral", "registration",
          "visa", "video", "passport", "apply_how", "eligibility", "results", "ranking", "language", "programs",
          "contacts", "documents", "costs"]
TOPICS = sorted(TOPICS + MORE_TOPICS, key=lambda t: _ORDER.index(t.name) if t.name in _ORDER else 99)
MAX_PINNED = 4          # official sections per question
PINNED_CHARS = 3600     # ...and at most this much text, so the search results still fit the model's window
GENERIC_TOPICS = {"costs", "documents", "results", "apply_how"}
# Clearly unrelated requests are never turned into admissions questions by a topic word.
_OFF_TOPIC = re.compile(r"\b(?:recipes?|pancakes?|cook|weather|jokes?|poem|laptop|movie|song|football|bitcoin price|homework)\b", re.I)
_BACK_REFERENCE = re.compile(r"\b(?:those|that|this|it|same|they|them|these|there)\b", re.I)
TOPIC_NAMES = tuple(t.name for t in TOPICS)


def group_of(category: str | None) -> str:
    if category == "exchange":
        return "exchange"
    return "unknown" if not category else "degree"


def detect(question: str) -> list[Topic]:
    """Topics the question is about (typos already fixed)."""
    full = question or ""
    # The user's own question decides first; the added "Context for the request: ..." line
    # (earlier turns) only when the question itself names no topic ("Six months from what?").
    plain = full.split("\nContext for the request:")[0]

    def matching(text):
        found = []
        for topic in TOPICS:
            if not topic.pattern.search(text):
                continue
            if topic.requires is not None and not topic.requires.search(text):
                continue
            if topic.excludes is not None and topic.excludes.search(text):
                continue
            found.append(topic)
        names = {t.name for t in found}
        return [t for t in found if not any(other in names for other in t.yields_to)]

    found = matching(plain)
    if plain != full:
        context = full.split("\nContext for the request:", 1)[1]
        earlier = [t for t in matching(context) if t.name not in GENERIC_TOPICS and t not in found]
        # "What would it cost for half a year?" after insurance, "Which of those pays for...":
        # the topic of the earlier turns comes first.
        if earlier and (not found or all(t.name in GENERIC_TOPICS for t in found) or _BACK_REFERENCE.search(plain)):
            found = earlier[:1] + found
        elif not found:
            found = matching(full)[:1]
    names = {t.name for t in found}
    return [t for t in found if not any(other in names for other in t.yields_to)]


def makes_admissions_question(topics_found: list[Topic], question: str) -> bool:
    """Should a question the topic filter called off-topic be answered after all?"""
    plain = (question or "").split("\nContext for the request:")[0]
    if _OFF_TOPIC.search(plain):
        return False
    return any(t.admissions_words is None or t.admissions_words.search(plain) for t in topics_found)


def search_question(question: str, topics: list[Topic]) -> str:
    """The question with the topic's search words, so meaning and keyword search find the section."""
    if not topics:
        return question
    words = " ".join(t.search_words for t in topics)
    return f"{question}\n(Topic: {words})"


# --- 3. Sections and tables from the documents ----------------------------------------------

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
_sections_cache: dict = {}


def _documents(data_dir: str | None = None) -> list[Path]:
    folder = Path(data_dir or DATA_DIR)
    return sorted(p for p in folder.glob("*.md") if p.is_file())


def sections(data_dir: str | None = None) -> dict:
    """{(file name, heading path): text} for every section of every top-level document.

    Cached; re-read when a file changes (an admin uploads a new version)."""
    files = _documents(data_dir)
    stamp = tuple((p.name, p.stat().st_mtime_ns) for p in files)
    key = str(data_dir or DATA_DIR)
    cached = _sections_cache.get(key)
    if cached and cached[0] == stamp:
        return cached[1]
    out = {}
    for path in files:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        stack: list[tuple[int, str]] = []
        current, body = None, []

        def flush():
            if current is not None:
                text = "\n".join(body).strip()
                if text:
                    out[(path.name, current)] = text

        for line in lines:
            m = _HEADING.match(line)
            if m:
                flush()
                level, title = len(m.group(1)), m.group(2)
                stack = [(lv, t) for lv, t in stack if lv < level] + [(level, title)]
                current = " > ".join(t for lv, t in stack if lv >= 2) or title
                body = []
            else:
                body.append(line)
        flush()
    _sections_cache[key] = (stamp, out)
    return out


def tables_in(text: str) -> list[dict]:
    """[{caption, markdown}] for every Markdown table in a section."""
    out, block, caption, last_text = [], [], "", ""
    for line in (text or "").splitlines() + [""]:
        if line.strip().startswith("|"):
            if not block:
                caption = last_text if last_text.endswith(":") else ""
            block.append(line.strip())
            continue
        if block:
            out.append({"caption": caption.rstrip(":").strip(), "markdown": "\n".join(block)})
            block = []
        if line.strip():
            last_text = line.strip()
    return out


def _find(pin: Pin, all_sections: dict):
    for (name, heading), text in all_sections.items():
        if name.startswith(pin.file) and heading == pin.heading:
            return name, heading, text
    for (name, heading), text in all_sections.items():  # tolerate small heading changes
        if name.startswith(pin.file) and heading.lower().endswith(pin.heading.split(" > ")[-1].lower()):
            return name, heading, text
    return None


def _make_doc(source: str, heading: str, text: str, kind: str):
    meta = {"source": source, "heading": heading, "type": kind, "pinned": True}
    content = f"Section: {heading}\n{text}"
    try:
        from langchain_core.documents import Document
        return Document(page_content=content, metadata=meta, id=f"pinned::{source}::{heading}")
    except Exception:  # pragma: no cover - only without langchain
        from types import SimpleNamespace
        return SimpleNamespace(page_content=content, metadata=meta, id=f"pinned::{source}::{heading}")


def route(question: str, category: str | None, data_dir: str | None = None) -> dict:
    """Everything topic routing adds for one question.

    Returns {"topics": [names], "docs": [Document], "tables": [shown tables]}."""
    topics = detect(question)
    all_sections = sections(data_dir)
    if not topics:
        rows = _named_rows(question, all_sections)
        return {"topics": ["table_row"] if rows else [], "docs": rows, "tables": [], "key_lines": _row_lines(rows)}
    who = group_of(category)
    docs, shown, seen = [], [], set()
    plain = question.split("\nContext for the request:")[0]
    row_docs = _named_rows(question, all_sections)
    key_lines = _row_lines(row_docs)
    for row_doc in row_docs:
        docs.append(row_doc)
        seen.add((row_doc.metadata["source"], row_doc.metadata["heading"] + "#row"))
    q_stems = _stems(plain)
    for topic in topics:
        show_tables = topic.show_when is None or bool(topic.show_when.search(plain))
        # Several sections for a topic: the ones that share words with the question first.
        pins = sorted(enumerate(topic.pins), key=lambda ip: (-_pin_overlap(ip[1], all_sections, q_stems), ip[0]))
        for _, pin in pins:
            if who not in pin.who:
                continue
            found = _find(pin, all_sections)
            if not found:
                continue
            source, heading, text = found
            tables = tables_in(text)
            if pin.table:
                tables = [t for t in tables if re.search(pin.table, t["caption"] + "\n" + t["markdown"].split("\n")[0], re.I)]
            key = (source, heading)
            if key not in seen:
                if len(docs) >= MAX_PINNED or sum(len(d.page_content) for d in docs) + len(text) > PINNED_CHARS + 400:
                    continue
                seen.add(key)
                docs.append(_make_doc(source, heading, text, "table" if tables_in(text) else "text"))
                if topic.key is not None and (topic.key_when is None or topic.key_when.search(plain)):
                    for line in text.splitlines():
                        clean = re.sub(r"^\s*(?:[-*]|\d+\.)\s*", "", line).strip()
                        if clean and not clean.startswith("|") and topic.key.search(clean):
                            key_lines.append({"text": clean, "source": source, "heading": heading, "topic": topic.name,
                                              "always": topic.key_always})
            if pin.show and show_tables:
                for t in tables:
                    if any(s["markdown"] == t["markdown"] for s in shown):
                        continue
                    shown.append({
                        "topic": topic.name,
                        "title": t["caption"] or heading.split(" > ")[-1],
                        "heading": heading,
                        "source": source,
                        "markdown": t["markdown"],
                    })
    return {"topics": [t.name for t in topics], "docs": docs, "tables": shown, "key_lines": key_lines}


# --- 4. Rule lines the answer must not miss -------------------------------------------------

_STOP = set("the a an and or of to in on for at by with is are be can i my me you your do does it this that as from will "
            "must should have has not no if any all only than then there their they we our was were".split())


def _stems(text: str) -> set:
    return {w[:5] for w in re.findall(r"[a-z0-9]+", (text or "").casefold()) if w not in _STOP and len(w) > 1}


def _anchors(line: str) -> list[str]:
    """The checkable bits of a rule line: web addresses and numbers."""
    urls = re.findall(r"https?://\S+|\b[\w-]+(?:\.[\w-]+){2,}\b", line)
    nums = [n.replace(",", "") for n in re.findall(r"\b\d[\d,]*\b", line) if len(n.replace(",", "")) >= 2]
    return [u.rstrip(".,);").casefold().removeprefix("http://").removeprefix("https://") for u in urls] + nums


def covered(line: str, answer: str) -> bool:
    """Does the answer already say what the rule line says?"""
    low = (answer or "").casefold().replace(",", "")
    anchors = _anchors(line)
    if anchors:
        return all(a in low for a in anchors)
    words = _stems(line)
    said = _stems(answer)
    # "must", "not", "only"... carry the rule: the answer has to say them too.
    rule = re.compile(r"\b(?:must|not|cannot|can't|only|never|required|mandatory|compulsory)\b", re.I)
    if {w.casefold() for w in rule.findall(line)} - {w.casefold() for w in rule.findall(answer or "")}:
        return False
    return bool(words) and len(words & said) / len(words) >= 0.75


def missing_rules(key_lines: list[dict], question: str, answer: str, limit: int = 2) -> list[dict]:
    """The official rule lines (most related to the question first) that the answer does not state."""
    q = _stems(question)
    scored = []
    for index, item in enumerate(key_lines or []):
        if covered(item["text"], answer):
            continue
        overlap = len(q & _stems(item["text"]))
        if item.get("always"):
            scored.append((1000 - index, item))  # the topic's own rules, in the document's order
        elif overlap:
            scored.append((overlap, item))
    keep = [item for _, item in sorted(scored, key=lambda x: -x[0])]
    out, seen = [], set()
    for item in keep:
        if item["text"] not in seen:
            seen.add(item["text"])
            out.append(item)
    return out[:limit]


def with_rules(answer: str, rules: list[dict]) -> str:
    """The answer with the missing official rule lines quoted under it."""
    if not rules:
        return answer
    lines = "\n".join(f"> {r['text']}" for r in rules)
    return f"{answer.rstrip()}\n\n**From the official document:**\n{lines}"


def _pin_overlap(pin: Pin, all_sections: dict, q_stems: set) -> int:
    found = _find(pin, all_sections)
    if not found:
        return 0
    # Heading words count double: "Chinese Government Scholarship" in the question picks that section.
    return len(q_stems & _stems(found[1])) * 2 + min(len(q_stems & _stems(found[2])), 3)


def _named_rows(question: str, all_sections: dict, limit: int = 2) -> list:
    """Table rows whose name is written in the question or conversation ("Circuits and Analog Electronics"),
    with their table header - the exact row, whatever the search found."""
    low = " ".join((question or "").casefold().split())
    counts: dict = {}
    for text in all_sections.values():
        for table in tables_in(text):
            for row in table["markdown"].splitlines()[2:]:
                for cell in row.strip().strip("|").split("|"):
                    name = " ".join(cell.casefold().split())
                    counts[name] = counts.get(name, 0) + 1
    out = []
    for (source, heading), text in all_sections.items():
        for table in tables_in(text):
            lines = table["markdown"].splitlines()
            if len(lines) < 3:
                continue
            for row in lines[2:]:
                cells = [c.strip() for c in row.strip().strip("|").split("|")]
                for cell in cells:
                    name = " ".join(cell.casefold().split())
                    named = (len(name) >= 14 and len(name.split()) >= 3) or (len(name) >= 10 and len(name.split()) == 2
                                                                             and counts.get(name, 0) == 1)
                    if named and re.search(r"[a-z]{3}", name) and re.search(rf"\b{re.escape(name)}\b", low):
                        content = "\n".join([f"(Table row from {heading})", lines[0], lines[1], row])
                        doc = _make_doc(source, heading, content, "table_row")
                        doc.metadata["heading"] = heading
                        out.append(doc)
                        break
                if len(out) >= limit:
                    return out
    return out


def _row_lines(row_docs: list) -> list[dict]:
    """ "Fourth Prize - Tuition: 25% of tuition; University accommodation: No" for each named row."""
    out = []
    for doc in row_docs:
        lines = [l for l in doc.page_content.splitlines() if l.strip().startswith("|")]
        if len(lines) < 3:
            continue
        header = [c.strip() for c in lines[0].strip().strip("|").split("|")]
        cells = [c.strip() for c in lines[2].strip().strip("|").split("|")]
        pairs = [(h, c) for h, c in zip(header, cells) if c]
        label = next((c for h, c in pairs if re.search(r"[A-Za-z]{3}", c) and not re.search(r"[\u4e00-\u9fff]", c)), cells[0])
        text = f"{label} - " + "; ".join(f"{h}: {c}" for h, c in pairs if c != label and not re.search(r"[\u4e00-\u9fff]", c))
        out.append({"text": text, "source": doc.metadata["source"], "heading": doc.metadata["heading"], "topic": "table_row",
                     "always": True})
    return out


def same_section(doc, pinned_docs) -> bool:
    meta = doc.metadata or {}
    return any(meta.get("source") == (p.metadata or {}).get("source")
               and (meta.get("heading") or "").startswith((p.metadata or {}).get("heading") or "\0")
               for p in pinned_docs)


def merge(pinned_docs: list, selected: list, threshold: float, limit: int) -> list:
    """Pinned sections first (scored at least ``threshold``), then the search results that are
    not the same section, ``limit`` passages at most (pinned ones always stay)."""
    if not pinned_docs:
        return list(selected)
    best = max([s for _, s in selected if s is not None] or [threshold])
    # A verified answer from the admissions office that the search found stays in front.
    staff = [(d, s) for d, s in selected if (d.metadata or {}).get("type") == "staff"]
    pairs = staff + [(d, max(best, threshold)) for d in pinned_docs]
    rest = [(d, s) for d, s in selected
            if (d.metadata or {}).get("type") != "staff" and not same_section(d, pinned_docs)]
    room = max(limit - len(pairs), 1)
    return pairs + rest[:room]


def tables_markdown(tables: list[dict]) -> str:
    return "\n\n".join(f"{t['title']}:\n{t['markdown']}" for t in tables or [])


def enabled_by_default() -> bool:
    return os.getenv("TOPIC_ROUTING", "True").lower() in ("true", "1", "t", "yes")


_QUALIFIERS = re.compile(r"\b(?:zhuhai|liangxiang|zhongguancun|xishan|single|private|en[- ]suite)\b"
                         r"|\b(?:[1-9]|one|two|three|four|five|six)[- ](?:person|people|bed)", re.I)
_NUMBER_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6"}


def asks_beyond_tables(question: str, tables: list[dict]) -> bool:
    """Does the question name something the shown tables do not have ("Zhuhai" for exchange students)?

    Then "not found" from the model is right and stays; the tables are still shown."""
    plain = (question or "").split("\nContext for the request:")[0]
    text = " ".join(t.get("markdown", "") + " " + t.get("title", "") for t in tables or []).casefold()
    for m in _QUALIFIERS.finditer(plain):
        word = re.split(r"[- ]", m.group(0).casefold())[0]
        word = _NUMBER_WORDS.get(word, word)
        probe = f"{word} people" if word.isdigit() else word
        if probe not in text:
            return True
    return False



def prompt_rules(key_lines: list[dict], question: str) -> list[str]:
    """Notes for the model: the official rules it has to agree with."""
    return [f'Official rule for this question: "{r["text"]}" Your answer must agree with this rule.'
            for r in missing_rules(key_lines, question, "")]


def rescue(key_lines: list[dict], question: str) -> list[dict]:
    """When the model wrongly says "not found": the topic's own rules that clearly answer the question."""
    plain = _stems((question or "").split("\nContext for the request:")[0])
    rules = [r for r in missing_rules(key_lines, question, "") if r.get("always") and r.get("topic") != "table_row"]
    # The topic's rules (all of them, in order) - but only when one clearly matches the question.
    return rules if any(len(plain & _stems(r["text"])) >= 2 for r in rules) else []
