"""Refine RAG answers with focused evidence and one targeted search."""

import math
import re
from collections import Counter
from dataclasses import dataclass

from langchain_core.documents import Document

from src.search import make_prompt


_REFUSAL = re.compile(
    r"(?:the information (?:was|is) not found in the provided documents|"
    r"the provided documents do not (?:contain|specify) (?:this|that|the requested) information)"
    r"[.\s]*(?:\[\s*(?:N\d*|\d+(?:\s*,\s*\d+)*)\s*\][, .\s]*)*",
    re.IGNORECASE,
)
_MISSING_INFORMATION = re.compile(
    r"\b(?:not\s+(?:explicitly\s+)?(?:stated|specified|provided|found|mentioned|described)|"
    r"(?:do|does)\s+not\s+(?:contain|state|specify|provide|mention|describe)|"
    r"no\s+(?:information|details|evidence)\s+(?:is|are|was|were)?\s*(?:provided|available))\b",
    re.IGNORECASE,
)
_POSITIVE_ANSWER = re.compile(
    r"\b(?:covers|includes|requires|exempt(?:ed)?|eligible)\b|"
    r"\bcosts\s+(?:CNY|RMB|USD|EUR|GBP|one|two|three|four|five|six|seven|eight|nine|ten|nothing)\b|"
    r"\b(?:is|are)\s+(?:required|optional|mandatory|available|allowed|permitted|prohibited)\b|"
    r"\b(?:must|should|can)\s+(?:submit|upload|provide|apply|take|pay)\b|"
    r"\bonly\s+(?:when|for|after|before)\b",
    re.IGNORECASE,
)
_EVIDENCE_DESCRIPTION = re.compile(
    r"^(?:the\s+)?(?:available\s+(?:parts|sources|passages|documents)|"
    r"provided\s+(?:excerpts|sources|passages|documents)|excerpts|sources|passages|documents)\b",
    re.IGNORECASE,
)
_FIELDS = re.compile(r"ANSWER:\s*([^\r\n]+)\s+SOURCE:\s*([^\r\n]+)\s+QUOTE:\s*(.+)", re.DOTALL)
_TOKEN = re.compile(r"\w+(?:[.,]\d+)*|[≥≤<>+%]")
_HEADING = re.compile(r"(?:Section:\s*|#{1,6}\s+(?:Table:\s*)?)(.+)")
_TABLE_SEPARATOR = re.compile(r"\|(?:\s*:?-+:?\s*\|)+")
_LIST_ITEM = re.compile(
    r"(?:[-+*\u2022\u2023\u25aa]\s+|"
    r"(?:\*\s*)?(?:\(\d+\)|\d+\)|\([A-Za-z]\))\s*|"
    r"(?:\d+|[A-Za-z]|[ivxlcdmIVXLCDM]+)[.)]\s+)"
)
_THEMATIC_BREAK = re.compile(r"(?:[-*_]\s*){3,}")
_CITATION = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]")
_NUMBER_WORDS = {word: value for value, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())} | {"a": 1, "an": 1}
_NUMBER = rf"(?P<number>\d+(?:,\d{{3}})*(?:\.\d+)?|{'|'.join(_NUMBER_WORDS)})"
_MEASURE = (
    r"(?:(?:classroom|contact|instructional|teaching|academic)[\s-]+)?"
    r"(?P<unit>credits?|hours?|minutes?|days?|weeks?|months?|years?)\b"
    r"(?:\s*(?:per\s+|a\s+|/)\s*(?P<period>days?|weeks?|months?|years?|semesters?))?"
)
_QUANTITY = re.compile(r"(?<![\w-])" + _NUMBER + r"[\s-]+" + _MEASURE, re.IGNORECASE)
_REQUESTED_MEASURE = re.compile(r"\b(?:how many|number of)\s+" + _MEASURE, re.IGNORECASE)
_BARE_NUMBER = re.compile(r"(?:(?:about|approximately)\s+)?" + _NUMBER + r"\.?", re.IGNORECASE)
_COURSE_CODE = re.compile(r"\b(?:[a-z]+\d[a-z0-9-]*|\d{4,})(?:\.0)?\b", re.IGNORECASE)
_CODE_REQUEST = re.compile(r"\bcodes?\b", re.IGNORECASE)
_NON_EXACT_CREDIT = re.compile(
    r"\b(?:at least|at most|more than|less than|fewer than|minimum|maximum|between)\b", re.IGNORECASE,
)
_NEGATION = {"cannot", "neither", "never", "no", "none", "not", "without"}
_DATE_BOUNDARY = {"begin", "start", "end", "finish", "open", "close"}
_DATE_FIELDS = _DATE_BOUNDARY | {"date", "time", "period", "deadline", "range", "duration"}
_STOP = set("a an the to of from with in on at by is are was were be do does did i my it me for "
            "can could will would should must have has what which when how who and or bit".split())


def is_refusal(answer, abstain_message):
    """Recognize complete abstentions without treating partial factual answers as refusals."""
    answer = answer.strip()
    if answer == abstain_message or _REFUSAL.fullmatch(answer) is not None:
        return True
    plain = re.sub(r"\[\s*(?:N\d*|\d+(?:\s*,\s*\d+)*)\s*\]", "", answer)
    plain = re.sub(r"^\s*(?:ANSWER\s*:\s*)?", "", plain, flags=re.IGNORECASE).strip(" *`\n\t")
    if not _MISSING_INFORMATION.search(plain) or _POSITIVE_ANSWER.search(plain):
        return False
    # An answer containing an actual value is partial, not a complete abstention.
    if re.search(r"\d", plain):
        return False
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", plain) if part.strip()]
    if not sentences or not _MISSING_INFORMATION.search(sentences[0]):
        return False
    return all(_MISSING_INFORMATION.search(part) or _EVIDENCE_DESCRIPTION.match(part)
               for part in sentences)


def _quote_tokens(text):
    return " " + " ".join(_TOKEN.findall(text.casefold())) + " "


def _scope(question):
    if re.search(r"\b(?:exchange|visiting student)\b", question, re.IGNORECASE):
        return "exchange"
    if re.search(r"\b(?:undergrad(?:uate)?|bachelor)\b", question, re.IGNORECASE):
        return "undergraduate"
    return None


def _in_scope(doc, scope):
    source = str(doc.metadata.get("source", "")).casefold()
    return not ((scope == "undergraduate" and "exchange" in source)
                or (scope == "exchange" and "undergraduate" in source))


def _words(text):
    return [word.removesuffix("s") for word in re.findall(r"[a-z]+|\d+(?:\.\d+)?", text.casefold())
            if word not in _STOP]


def _number_value(text):
    return _NUMBER_WORDS[text] if text in _NUMBER_WORDS else float(text.replace(",", ""))


def _measure(match):
    return match["unit"].removesuffix("s"), (match["period"] or "").removesuffix("s")


def _quantities(text):
    return {(_number_value(match["number"]), *_measure(match)) for match in _QUANTITY.finditer(text.casefold())}


def _requested_course_credits(question):
    if not _CODE_REQUEST.search(question) or _NON_EXACT_CREDIT.search(question):
        return set()
    return {value for value, unit, _ in _quantities(question) if unit == "credit"}


@dataclass(frozen=True)
class _Fragment:
    text: str
    heading: str
    position: int
    table_header: str = ""
    table_start: int = -1


def _fragments(doc):
    """Keep wrapped text together until a structural paragraph boundary."""
    heading = doc.metadata.get("heading", "")
    lines = [line.strip() for line in doc.page_content.splitlines()]
    paragraph = []
    paragraph_start = 0
    index = 0
    while index < len(lines):
        line = lines[index]
        section = _HEADING.fullmatch(line)
        thematic_break = _THEMATIC_BREAK.fullmatch(line)
        # A physical newline can be a PDF soft wrap. Only structural markers split it.
        if paragraph and (not line or section or thematic_break or line.startswith("|")
                          or _LIST_ITEM.match(line)):
            yield _Fragment("\n".join(paragraph), heading, paragraph_start)
            paragraph = []
        if section:
            heading = section[1]
        elif (line.startswith("|") and index + 1 < len(lines)
              and _TABLE_SEPARATOR.fullmatch(lines[index + 1])):
            table_start = index
            header = "\n".join(lines[index:index + 2])
            index += 2
            while index < len(lines) and lines[index].startswith("|"):
                yield _Fragment(lines[index], heading, index, header, table_start)
                index += 1
            continue
        elif line and not line.startswith("|") and not thematic_break:
            if not paragraph:
                paragraph_start = index
            paragraph.append(line)
        index += 1
    if paragraph:
        yield _Fragment("\n".join(paragraph), heading, paragraph_start)


def _table_cells(fragment):
    if not fragment.table_header:
        return {}
    headers = re.split(r"(?<!\\)\|", fragment.table_header.splitlines()[0].strip("|"))
    values = re.split(r"(?<!\\)\|", fragment.text.strip("|"))
    if len(headers) != len(values):
        return {}
    return {" ".join(_words(header)): value.strip() for header, value in zip(headers, values, strict=True)}


def _row_credit_values(cells):
    return {value for value, _, _ in _quantities(cells.get("credit", "") + " credits")}


def _focused_context(question, selected):
    """Select one paragraph or up to three matching rows from one table."""
    scope = _scope(question)
    query_words = [word for word in _words(question) if word != scope]
    query = set(query_words)
    query_text = " " + " ".join(query_words) + " "
    date_boundary = query & _DATE_BOUNDARY
    required_credits = _requested_course_credits(question)
    candidates = [(doc, score, fragment, set(_words(fragment.text)))
                  for doc, score in selected if _in_scope(doc, scope)
                  for fragment in _fragments(doc)]
    frequency = Counter(term for _, _, _, terms in candidates for term in terms)

    def weight(terms):
        return sum(math.log1p(len(candidates) / (1 + frequency[term])) for term in sorted(terms))

    def anchors(fragment):
        cells = [_words(cell) for cell in fragment.text.strip("|").split("|")]
        return {term for cell in cells if cell and " " + " ".join(cell) + " " in query_text for term in cell}

    matches = []
    for doc, score, fragment, terms in candidates:
        if required_credits and fragment.table_header:
            cells = _table_cells(fragment)
            if "course code" in cells and not required_credits & _row_credit_values(cells):
                continue
        body = query & terms
        title = query & set(_words(fragment.heading))
        columns = query & set(_words(fragment.table_header))
        row_anchors = anchors(fragment) if fragment.table_header else set()
        if not body or (not row_anchors and len(body | title | columns) < min(2, len(query))):
            continue
        relevance = weight(body) + 0.35 * weight((title - body) | columns) + 0.75 * weight(row_anchors)
        if date_boundary and fragment.table_header:
            fields = (set(_words(cell)) for cell in fragment.table_header.splitlines()[0].split("|"))
            # A date column for another event is not a match for the requested period.
            if any(field & _DATE_FIELDS and field <= query | _DATE_FIELDS for field in fields):
                relevance += 0.5 * weight(date_boundary)
        matches.append((relevance, doc, score, fragment, row_anchors))
    if not matches:
        return None

    matches.sort(key=lambda candidate: candidate[0], reverse=True)
    _, doc, score, best, covered = matches[0]
    text = best.text
    if best.table_header:
        table = [(fragment, terms) for _, source, _, fragment, terms in matches
                 if source is doc and fragment.table_start == best.table_start]
        repeated = Counter(term for _, terms in table for term in terms)
        rows = [best]
        for fragment, terms in table[1:]:
            if any(repeated[term] == 1 for term in terms - covered):
                rows.append(fragment)
                covered.update(terms)
            if len(rows) == 3:
                break
        rows.sort(key=lambda fragment: fragment.position)
        text = best.table_header + "\n" + "\n".join(fragment.text for fragment in rows)

    metadata = dict(doc.metadata, heading=best.heading, type="table" if best.table_header else "text")
    return doc.model_copy(update={"page_content": text, "metadata": metadata}), score


def _targeted_search(question, vectordb, scope, ranked, limit):
    """Search matching sources by keyword and retain useful candidates from the first pass."""
    records = vectordb.get(include=["documents", "metadatas"])
    candidates = [
        Document(id=idx, page_content=content, metadata=metadata or {})
        for idx, content, metadata in zip(records["ids"], records["documents"], records["metadatas"], strict=True)
        if content
    ]
    scoped = [doc for doc in candidates if _in_scope(doc, scope)]
    words = {doc.id: set(_words(doc.metadata.get("heading", "") + " " + doc.page_content)) for doc in scoped}
    frequency = Counter(term for terms in words.values() for term in terms)
    query = set(_words(question))

    def relevance(doc):
        return sum(math.log1p(len(scoped) / (1 + frequency[term]))
                   for term in sorted(query & words[doc.id]))

    keyword_hits = [doc for doc in sorted(scoped, key=relevance, reverse=True) if relevance(doc) > 0]
    result = []
    if keyword_hits:
        result.append((keyword_hits[0], None))
    for doc, score in [*ranked, *((item, None) for item in keyword_hits[1:])]:
        if _in_scope(doc, scope) and all(doc.id != existing.id for existing, _ in result):
            result.append((doc, score))
        if len(result) >= limit:
            break
    return result


@dataclass(frozen=True)
class Recovery:
    answer: str
    source: tuple


def _claims_match_evidence(question, answer, doc, quote=None):
    evidence = doc.page_content if quote is None else quote
    evidence_tokens = _quote_tokens(evidence)
    rows = []
    for fragment in _fragments(doc):
        if not fragment.table_header:
            continue
        row_tokens = _quote_tokens(fragment.text)
        if quote is None or row_tokens in evidence_tokens or evidence_tokens in row_tokens:
            rows.append(_table_cells(fragment))

    supported = _quantities(evidence)
    for cells in rows:
        for header, value in cells.items():
            supported.update(_quantities(f"{value} {header}"))
    claims = _quantities(answer)
    requested = _REQUESTED_MEASURE.search(question.casefold())
    if requested and _measure(requested) not in {(unit, period) for _, unit, period in claims}:
        bare = _BARE_NUMBER.fullmatch(answer.casefold().strip())
        if not bare:
            return False
        claims.add((_number_value(bare["number"]), *_measure(requested)))
    if not claims <= supported:
        return False

    required_credits = _requested_course_credits(question)
    if required_credits:
        proposed_codes = {code.casefold().removesuffix(".0") for code in _COURSE_CODE.findall(answer)}
        matching_codes = {cells["course code"].casefold().removesuffix(".0") for cells in rows
                          if "course code" in cells and required_credits & _row_credit_values(cells)}
        return bool(proposed_codes) and proposed_codes <= matching_codes
    return True


def _audit_answer(question, proposal, doc, generate, *, original=None, quote=None, preserve_qualifiers=False):
    if not _claims_match_evidence(question, proposal, doc, quote):
        return False
    source = f"Source: {doc.metadata.get('source', '')} | {doc.metadata.get('heading', '')}\n"
    if original is not None:
        qualifier_check = (
            "Reject a replacement that drops an essential qualifier, such as whose role it is or which program applies. "
            if preserve_qualifiers else ""
        )
        prompt = (
            "Audit a proposed replacement for a university admissions answer. Reply YES only if the "
            "replacement directly and fully answers the question, every factual claim is supported by the "
            "excerpt, and the original either declines to answer, omits a requested fact, or contradicts "
            "the excerpt. Check the program and exceptions. For a table, the cited column must report "
            "the property or event asked about. A matching row label alone is insufficient. Do not replace a "
            "correct and complete original. Extra details in the original alone do not warrant replacement. "
            f"{qualifier_check}If uncertain, reply NO. Reply with only YES or NO.\n\n"
            f"Question: {question}\nOriginal answer: {original}\nProposed answer: {proposal}\n"
            f"{source}Excerpt:\n{doc.page_content}"
        )
    else:
        prompt = (
            "Audit this proposed university admissions answer. Reply YES only if the proposal fully answers "
            "every part of the question and the evidence supports each claim. Check whose role it is, which "
            "program it applies to, and any exceptions or conditions. Match each number to its unit and time "
            "period. In a table, use the row that satisfies the question and the column for the requested "
            "property. A similar label, another row, or an example is insufficient. Reject guesses or missing "
            "qualifications. If uncertain, reply NO. Reply with only YES or NO.\n\n"
            f"Question: {question}\nProposed answer: {proposal}\nExact quote: {quote}\n"
            f"{source}Document context:\n{doc.page_content}"
        )
    decision = generate(prompt)
    return decision.strip().casefold().rstrip(".") == "yes"


def focus_answer(question, answer, selected, *, generate, abstain_message, prompt_factory=None,
                 preserve_context=False):
    """Accept a focused answer only if it is supported and improves the original."""
    focused = _focused_context(question, selected)
    if focused is None:
        return None
    doc, _ = focused
    draft = generate((prompt_factory or make_prompt)([doc], question)).strip()
    if not draft or is_refusal(draft, abstain_message):
        return None
    citations = _CITATION.findall(draft)
    if not citations or any(re.findall(r"\d+", citation) != ["1"] for citation in citations):
        return None
    proposal = _CITATION.sub("", draft).strip()
    original = _CITATION.sub("", answer)
    proposed_terms, original_terms = set(_words(proposal)), set(_words(original))
    if preserve_context and not is_refusal(answer, abstain_message):
        parent_terms = set().union(*(
            set(_words(parent.page_content)) for parent, _ in selected if parent.id == doc.id
        ))
        other_terms = set().union(*(
            set(_words(parent.page_content)) for parent, _ in selected if parent.id != doc.id
        ))
        # A single-source refinement must retain supported facts from other selected sources.
        if (original_terms & (other_terms - parent_terms)) - proposed_terms:
            return None
    if proposed_terms <= original_terms and not (original_terms - proposed_terms) & _NEGATION:
        return None
    if not _audit_answer(question, proposal, doc, generate, original=answer,
                         preserve_qualifiers=not is_refusal(answer, abstain_message)):
        return None
    return Recovery(draft, focused)


def _answer_from_context(question, context, generate):
    if not context:
        return None
    passages = "\n\n".join(
        f"[{number}] {doc.metadata.get('source', '')} | {doc.metadata.get('heading', '')}\n{doc.page_content}"
        for number, (doc, _) in enumerate(context, 1)
    )
    response = generate(
        "Find the specific fact in these university documents. Read tables by matching the row label "
        "and its column headings. Read exceptions literally. Answer the question directly, even if a "
        "previous response did not find the information. A document for another program or applicant "
        "type cannot answer the question. Return UNKNOWN if the exact fact is absent. Otherwise return "
        "exactly these three lines, with one verbatim supporting passage copied from the chosen document:\n"
        "ANSWER: short factual answer\nSOURCE: document number\nQUOTE: exact supporting text\n\n"
        f"Question: {question}\n\nDocuments:\n{passages}"
    )
    match = _FIELDS.fullmatch(response.strip())
    if not match:
        return None
    answer, source, quote = match.groups()
    if answer.strip(" .").casefold() in {"", "unknown", "short factual answer"}:
        return None
    source = source.strip().strip('[]"`').casefold()
    quote = quote.strip().strip('"`')
    tokens = _quote_tokens(quote)
    if len(tokens.split()) < 3 or re.search(r"\[\d+\]", answer):
        return None
    matches = []
    for number, (doc, score) in enumerate(context, 1):
        files = str(doc.metadata.get("source", "")).casefold().split(" / ")
        if (source == str(number) or source in files) and tokens in _quote_tokens(doc.page_content):
            matches.append((doc, score))
    if len(matches) != 1:
        return None
    doc, score = matches[0]
    if not _audit_answer(question, answer, doc, generate, quote=quote):
        return None
    return Recovery(f"{answer.strip()} [1]", (doc, score))


def recover_answer(question, selected, ranked, *, vectordb, limit, generate):
    """Try the original context, then make at most one differently ranked search."""
    scope = _scope(question)
    original = [(doc, score) for doc, score in selected if _in_scope(doc, scope)]
    recovery = _answer_from_context(question, original, generate)
    if recovery:
        return recovery

    targeted = _targeted_search(question, vectordb, scope, ranked, limit)
    if [doc.id for doc, _ in targeted] == [doc.id for doc, _ in original]:
        return None
    return _answer_from_context(question, targeted, generate)
