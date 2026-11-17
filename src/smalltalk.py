"""
Friendly replies to everyday conversation ("Hello", "How are you?", "Thanks",
"What can you do?", "Can I talk to a person?").

These are answered with fixed, polite texts instead of the language model:
instant, always correct, and they never trigger a document search. A message
counts as small talk only when it contains nothing else, so "Hi, what is the
application fee?" still goes to the normal search.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Official contacts, copied from the documents in data/ (Undergraduate Admission
# Book 2026, contact section, and the Exchange Fact Sheet, "Admission Officer").
CONTACTS = (
    "- **Undergraduate degree applicants:** Office of International Students, "
    "undergraduate@bit.edu.cn, tel. +86 10 6891 8272\n"
    "- **Exchange students:** incoming_exchange@bit.edu.cn, tel. +86 10 6891 0992\n"
    "- **Website:** http://isc.bit.edu.cn"
)

CAPABILITIES = (
    "I can answer questions about **undergraduate admission** and **exchange study** at "
    "Beijing Institute of Technology, using the official BIT documents. For example:\n\n"
    "- application deadlines and the online application period\n"
    "- required documents, language requirements and the application fee\n"
    "- tuition, scholarships, accommodation and insurance\n"
    "- exchange nomination, courses and the academic calendar\n\n"
    "Every answer shows the document it comes from, so you can check it."
)


@dataclass(frozen=True)
class SmallTalk:
    kind: str
    answer: str
    handoff: bool = False  # the user asked for a human


# Order matters: the first matching rule decides the reply.
_RULES: list[tuple[str, str, str, bool]] = [
    ("human",
     r"(?:talk|speak|chat|write)\s+(?:to|with)\s+(?:a\s+|an\s+|some\s*)?(?:human|person|people|someone|staff|real person|officer|advisor|adviser)"
     r"|(?:human|real person|live)\s+(?:agent|support|help)|contact\s+(?:a\s+)?(?:human|person|staff|the office|admissions?)"
     r"|(?:need|want)\s+(?:a\s+)?(?:human|person|real person)",
     "Of course. I've passed your question to the admissions team, and you can also contact them directly:\n\n"
     + CONTACTS + "\n\nIf you are signed in, a staff reply will appear in this conversation.",
     True),
    ("how_are_you",
     r"how\s+(?:are|r)\s+(?:you|u)(?:\s+doing)?|how(?:'s|\s+is)\s+it\s+going|how\s+do\s+you\s+do|what(?:'?s|\s+is)\s+up|how\s+have\s+you\s+been",
     "I'm doing well, thank you for asking! I hope your application planning is going smoothly too. "
     "What would you like to know about studying at BIT?",
     False),
    ("who_are_you",
     r"who\s+(?:are|r)\s+(?:you|u)|what\s+(?:are|r)\s+(?:you|u)|what(?:'s|\s+is)\s+your\s+name|introduce\s+yourself",
     "I'm the **BIT Admissions Assistant**, an AI helper built by a student team at Beijing Institute "
     "of Technology. I answer questions about undergraduate admission and exchange study using the "
     "official BIT documents, and I show the source for every answer.",
     False),
    ("capabilities",
     r"what\s+can\s+(?:you|u|i)\s+(?:do|ask|help(?:\s+(?:me|with))?)|how\s+can\s+you\s+help|what\s+do\s+you\s+know"
     r"|what\s+(?:should|can)\s+i\s+ask|^help(?:\s+me)?$|what\s+are\s+you\s+for",
     CAPABILITIES,
     False),
    ("human_or_bot",
     r"are\s+you\s+(?:a\s+)?(?:human|real|person|bot|robot|ai|machine|chatgpt)",
     "I'm an AI assistant, not a person. I answer from the official BIT admission documents. "
     "If you need a person, just ask to talk to someone and I'll show you how to reach the admissions office.",
     False),
    ("who_made_you",
     r"who\s+(?:made|built|created|developed|programmed)\s+(?:you|u|this)",
     "I was built by a student team as a project for the *Introduction to AI* course at Beijing "
     "Institute of Technology. I'm a retrieval-augmented assistant: I search the official documents "
     "first and answer only from what I find.",
     False),
    ("how_it_works",
     r"how\s+do\s+you\s+work|how\s+does\s+(?:this|it)\s+work|where\s+do\s+(?:you|your\s+answers)\s+(?:get|come)"
     r"|what\s+(?:are\s+)?your\s+sources|can\s+i\s+trust\s+you",
     "Here is how I answer:\n\n"
     "1. I search the official BIT admission documents for passages that match your question.\n"
     "2. A second model scores how relevant each passage really is, and weak ones are dropped.\n"
     "3. I write the answer only from the passages that are left, and cite them like [1].\n\n"
     "If nothing relevant is found, I tell you so instead of guessing.",
     False),
    ("official",
     r"(?:is\s+this|are\s+you)\s+(?:an?\s+)?official|official\s+(?:bit\s+)?(?:site|website|service)",
     "I'm a student project, not an official BIT service. My answers come from official BIT documents "
     "and show their sources, but for decisions please confirm with the admissions office:\n\n" + CONTACTS,
     False),
    ("language",
     r"(?:do|can)\s+you\s+speak|what\s+languages?|(?:in|speak)\s+(?:chinese|czech|russian|english)",
     "I work best in **English**, because the documents I search are in English. "
     "Please ask your question in English and I'll do my best to help.",
     False),
    ("thanks",
     r"thank(?:s|\s+you)(?:\s+(?:so|very)\s+much)?|thx|ty|cheers|many\s+thanks|appreciate\s+it|xie\s*xie|谢谢|děkuji|diky|díky",
     "You're very welcome! If anything else comes up about your application, just ask. Good luck!",
     False),
    ("compliment",
     r"(?:good|great|nice)\s+(?:job|work|answer|bot)|you(?:'re|\s+are)\s+(?:great|helpful|awesome|amazing|smart|the\s+best)|(?:very\s+)?helpful",
     "Thank you, that's kind of you! I'm happy I could help.",
     False),
    ("bye",
     r"(?:good)?\s*bye|see\s+(?:you|ya)|goodnight|good\s+night|have\s+a\s+(?:nice|good)\s+day|take\s+care|zai\s*jian|再见|na\s+shledanou",
     "Goodbye, and good luck with your application to BIT! Come back any time you have a question.",
     False),
    ("sorry",
     r"sorry|my\s+(?:bad|mistake)|excuse\s+me",
     "No problem at all! What would you like to know?",
     False),
    ("joke",
     r"tell\s+(?:me\s+)?a\s+joke|make\s+me\s+laugh|something\s+funny",
     "Here's one: why did the applicant bring a ladder to BIT? Because they heard the admission "
     "requirements were *high*. 😄 Now, how can I help with your application?",
     False),
    ("greeting",
     r"hello|hi|hey|hiya|howdy|greetings|good\s+(?:morning|afternoon|evening|day)|yo|ni\s*hao|你好|您好|ahoj|dobr[ýy]\s+den|čau|cau|zdravo|hallo|hola|bonjour|privet|привет|здравствуйте",
     "Hello, and welcome! 👋 I'm the BIT Admissions Assistant. I can help with undergraduate "
     "admission and exchange study at Beijing Institute of Technology. What would you like to know?",
     False),
    ("ack",
     r"ok(?:ay)?|cool|great|nice|perfect|got\s+it|i\s+see|understood|alright|fine|sure|yes|no|wow|awesome",
     "Great! Is there anything else you'd like to know about admission or exchange study at BIT?",
     False),
]

_COMPILED = [(kind, re.compile(rf"(?<![\w]){pattern}(?![\w])", re.IGNORECASE), answer, handoff)
             for kind, pattern, answer, handoff in _RULES]

# Words that may surround small talk without making it a real question.
_FILLER = {
    "please", "pls", "there", "again", "so", "much", "very", "a", "lot", "and", "also", "just", "the",
    "assistant", "bot", "bit", "buddy", "friend", "dear", "sir", "madam", "mate", "everyone", "all",
    "today", "morning", "evening", "oh", "well", "um", "uh", "hmm", "then", "for", "your", "help",
    "you", "me", "i", "to", "it", "is", "that", "this", "really", "doing", "how", "are", "what",
    "can", "could", "may", "would", "like", "want", "need", "d", "id", "let", "do", "with", "now",
}


def detect(message: str) -> SmallTalk | None:
    """Return a fixed friendly reply when the whole message is small talk."""
    text = (message or "").strip()
    if not text or len(text) > 160:
        return None
    hits = [(kind, answer, handoff, pattern) for kind, pattern, answer, handoff in _COMPILED if pattern.search(text)]
    if not hits:
        return None

    # Anything left after removing the small-talk phrases must be filler,
    # otherwise the message contains a real question.
    rest = text
    for _, _, _, pattern in hits:
        rest = pattern.sub(" ", rest)
    words = re.findall(r"[^\W\d_]+", rest.lower())
    if any(word not in _FILLER for word in words):
        return None

    kind, answer, handoff, _ = hits[0]
    # "Hello, how are you?" -> greet and answer the question.
    kinds = {h[0] for h in hits}
    if kind == "how_are_you" and "greeting" in kinds:
        answer = "Hello! " + answer
    return SmallTalk(kind=kind, answer=answer, handoff=handoff)


def off_topic_reply() -> str:
    """Polite reply for a question that is not about BIT admission or exchange."""
    return (
        "That's a bit outside what I can help with. I'm the BIT Admissions Assistant, so I only know "
        "about **undergraduate admission** and **exchange study** at Beijing Institute of Technology. "
        "Is there anything about applying to BIT I can help you with?"
    )


_HUMAN = next(pattern for kind, pattern, _, _ in _COMPILED if kind == "human")


def asks_for_human(message: str) -> bool:
    """True when the message asks for a person, even inside a longer question."""
    return bool(_HUMAN.search(message or ""))
