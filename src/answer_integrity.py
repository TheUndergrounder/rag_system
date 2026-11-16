"""Render complete source lists and keep price periods separate from payment timing.

Source labels identify an unambiguous inventory already started in the draft.
The model only classifies enumeration intent, never supplies entries or amounts.
This is conservative structural grounding, not a general semantic answer proof.
"""
from dataclasses import dataclass, field
import html
import logging
import re

logger = logging.getLogger(__name__)
_ITEM = re.compile(r'^\s*(?:\d+[.)]|[-*•])\s+(.+)$')
_MONEY = re.compile(r'\b(?:CNY|RMB|USD|EUR|GBP)\s*[\d,]|[$€£]\s*\d', re.I)
_RATE = re.compile(r'(?:(?:/|\bper\s+)(month|year|week|day|semester|term))\b', re.I)
_PAYMENT = re.compile(r'\b(?:payable|payment|pay|paid|due)\b', re.I)
_TIMING = re.compile(r'\b(?:once|upon|registration|installment|instalment|in advance|each semester)\b', re.I)


def _clean(value):
    value = re.sub(r'<br\s*/?>', '\n', value, flags=re.I)
    return html.unescape(value).replace('\\*', '*').strip()


def _text(doc):
    return doc.metadata.get('graph_original_text', doc.page_content)


def _key(doc):
    return doc.id or (doc.metadata.get('source', ''), _text(doc))


def _cells(line):
    return [_clean(value) for value in re.split(r'(?<!\\)\|', line.strip().strip('|'))]


def _separator(cells):
    return cells and all(re.fullmatch(r':?-{3,}:?', cell.strip()) for cell in cells)


def _name_columns(group):
    candidates = []
    for index, heading in enumerate(group.headers):
        if not re.search(r'\b(?:name|title|label)\b', heading, re.I):
            continue
        values = ' '.join(row[index] for row in group.items[:3])
        latin = len(re.findall(r'[A-Za-z]', values))
        non_latin = len(re.findall(r'[^\x00-\x7F]', values))
        candidates.append((bool(re.search(r'\bEnglish\b', heading, re.I)), latin-non_latin, index))
    return [max(candidates)[2]] if candidates else list(range(len(group.headers)))


def _entity_list(group):
    """Conservatively distinguish name inventories from instructions and field/value forms."""
    if group.headers:
        names = [h for h in group.headers if re.search(r'\b(?:name|title|label)\b', h, re.I)]
        ordinal = all(re.fullmatch(r'\d+', row[0]) for row in group.items)
        return bool(names) and (ordinal or len(group.headers) >= 3
                                or any(re.fullmatch(r'(?:name|title|label)', h, re.I) for h in names))
    return bool(group.items) and all(len(item) <= 200 and len(item.split()) <= 16
                                     and not re.search(r'[.!?]\s', item) for item in group.items)


@dataclass
class EvidenceList:
    identifier: str
    source: str
    heading: str
    items: list
    documents: list
    headers: list = field(default_factory=list)

@dataclass
class PaymentEvidence:
    identifier: str
    document: object
    label: str
    rate_periods: list
    payment_quote: str
    rate_text: str

@dataclass
class CheckedAnswer:
    answer: str
    added_documents: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    error: str | None = None


def collect_evidence(selected, indexed=()):
    """Expand exact source/section table siblings; never search by benchmark terms."""
    selected_keys = {_key(doc) for doc in selected}
    table_sections = {(d.metadata.get('source'), d.metadata.get('heading')) for d in selected
                      if d.metadata.get('type') == 'table'}
    docs = list(selected)
    for doc in indexed:
        if (_key(doc) not in selected_keys and doc.metadata.get('type') == 'table'
                and (doc.metadata.get('source'), doc.metadata.get('heading')) in table_sections):
            docs.append(doc)
            selected_keys.add(_key(doc))
    groups, tables, payments = [], {}, []
    for doc in docs:
        source = doc.metadata.get('source', '')
        heading = doc.metadata.get('heading', '')
        lines = _text(doc).splitlines()
        numbered, active_heading = [], heading
        last_ordinal = 0

        def flush():
            nonlocal numbered
            if len(numbered) >= 2:
                groups.append(EvidenceList('', source, active_heading, numbered, [doc]))
            numbered = []

        index = 0
        while index < len(lines):
            line = lines[index].strip()
            if line.startswith('Section:'):
                flush()
                active_heading = line.partition(':')[2].strip()
            elif line.startswith('|'):
                flush()
                rows = []
                while index < len(lines) and lines[index].strip().startswith('|'):
                    row = _cells(lines[index])
                    if not _separator(row):
                        rows.append(row)
                    index += 1
                index -= 1
                if len(rows) >= 2 and not any(_MONEY.search(cell) for cell in rows[0]):
                    headers = rows[0]
                    identity = source, active_heading, tuple(headers)
                    group = tables.setdefault(identity, EvidenceList('', source, active_heading, [], [], headers))
                    if _key(doc) not in {_key(d) for d in group.documents}:
                        group.documents.append(doc)
                    for row in rows[1:]:
                        if len(row) == len(headers) and row not in group.items:
                            group.items.append(row)
                for row in rows:
                    label = next((cell for cell in row if cell), active_heading)
                    _collect_payment(payments, doc, label, '\n'.join(dict.fromkeys(row)))
            elif line.endswith(':') and not _ITEM.match(line):
                flush()
                active_heading = line[:-1].strip()
                last_ordinal = 0
            else:
                match = _ITEM.match(line)
                if match:
                    ordinal = re.match(r'^\s*(\d+)[.)]', line)
                    if ordinal and int(ordinal.group(1)) <= last_ordinal:
                        flush()
                    last_ordinal = int(ordinal.group(1)) if ordinal else 0
                    numbered.append(_clean(match.group(1)))
                elif numbered and line and not line.startswith(('#', '|')):
                    numbered[-1] += ' ' + _clean(line)
                else:
                    flush()
            index += 1
        flush()
        for paragraph in re.split(r'\n\s*\n', _text(doc)):
            if '|' not in paragraph:
                _collect_payment(payments, doc, heading, paragraph)
    for group in tables.values():
        if group.items and all(re.fullmatch(r'\d+', row[0]) for row in group.items):
            group.items.sort(key=lambda row: int(row[0]))
        if len(group.items) >= 2:
            groups.append(group)
    for index, group in enumerate(groups):
        group.identifier = 'L' + str(index + 1)
    for index, payment in enumerate(payments):
        payment.identifier = 'P' + str(index + 1)
    return groups, payments


def _collect_payment(payments, doc, label, text):
    cleaned = _clean(text)
    timing, rate_lines = [], []
    for line in cleaned.splitlines():
        payment = _PAYMENT.search(line)
        if payment and _TIMING.search(line):
            timing.append(re.sub(r'^[\s*\\•-]+', '', line[payment.start():]).strip())
            rate_lines.append(line[:payment.start()])
        else:
            rate_lines.append(line)
    periods = list(dict.fromkeys(match.group(1).lower()
                                for match in _RATE.finditer('\n'.join(rate_lines))))
    if not periods or not timing or not _MONEY.search(cleaned):
        return
    quote = ' '.join(timing)
    if any(_key(p.document) == _key(doc) and p.payment_quote == quote and p.label == label for p in payments):
        return
    payments.append(PaymentEvidence('', doc, label, periods, quote, cleaned))


def _label(value):
    value = re.sub(r"\([^)]*\)", "", value)
    return " ".join(re.findall(r"[a-z0-9]+", _clean(value).lower()))


def review_answer(question, draft, selected, *, indexed=(), generate):
    """Complete one identified name inventory or separate a grounded payment period.

    Two distinct source labels must already occur in the draft. Ambiguous or
    unsupported matches retain the draft. The optional model call determines
    whether the request is an unfiltered name enumeration, not the list values.
    """
    groups, payments = collect_evidence(selected, indexed)
    wants_payment = bool(_PAYMENT.search(question) and
                         re.search(r"\b(?:when|how often|monthly|annually|semester|registration)\b", question, re.I))
    if wants_payment:
        stop = {"fee", "cost", "payment", "rate", "charge", "the", "of", "for", "and"}
        question_words = {_word.removesuffix("s") for _word in re.findall(r"[a-z]+", question.lower())}
        matching = [p for p in payments if ({_word.removesuffix("s") for _word in
                    re.findall(r"[a-z]+", p.label.lower())} - stop) & question_words]
        if len(matching) != 1 or re.search(r"\b(?:how much|amount|total)\b", question, re.I):
            return CheckedAnswer(draft)
        payment = matching[0]
        reference = next((i+1 for i, doc in enumerate(selected) if _key(doc) == _key(payment.document)),
                         len(selected)+1)
        added = [payment.document] if reference > len(selected) else []
        answer = (payment.label + ":\nPrice basis: " + ", ".join("per "+period for period in payment.rate_periods) +
                  ".\nPayment timing: " + payment.payment_quote + f"\n[{reference}]")
        return CheckedAnswer(answer, added, actions=[{"type":"separate_price_and_payment",
            "price_basis":payment.rate_periods,"payment_quote":payment.payment_quote}])

    normalized_draft = " " + _label(draft) + " "
    matching = []
    for group in groups:
        if not _entity_list(group):
            continue
        columns = _name_columns(group)
        labels = ["; ".join(row[column] for column in columns) for row in group.items] if group.headers else group.items
        names = {_label(value) for value in labels if _label(value)}
        found = {name for name in names if " "+name+" " in normalized_draft}
        if len(found) >= 2:
            matching.append((group, labels))
    if len(matching) != 1:
        return CheckedAnswer(draft)
    # A subset or additional-attribute request must not become a whole inventory.
    if re.search(r'\b(?:only|with|whose|having|have|has|contain|contains|containing|matching|except|excluding|that)\b|\d',
                 question, re.I):
        return CheckedAnswer(draft)
    group, entries = matching[0]
    normalized_question = ' ' + _label(question) + ' '
    name_columns = set(_name_columns(group))
    properties = {_label(header) for i, header in enumerate(group.headers) if i not in name_columns}
    if any(label not in {'', 'no', 'id'} and ' '+label+' ' in normalized_question for label in properties):
        return CheckedAnswer(draft)
    try:
        request = generate(
            "Classify the latest request. Reply with exactly ENUMERATION or OTHER. "
            "ENUMERATION means a complete unqualified list of available names or choices, including "
            "a continued list request resolved from history. OTHER means a definition, yes/no question, "
            "explanation, an individual item, a filtered subset, or a request for additional attributes "
            "beyond the names. Do not answer the request.\nLatest request: " + question).strip().upper()
        if request != "ENUMERATION":
            return CheckedAnswer(draft)
        references = {_key(doc):i+1 for i,doc in enumerate(selected)}
        added = []
        for doc in group.documents:
            if _key(doc) not in references:
                added.append(doc)
                references[_key(doc)] = len(selected) + len(added)
        citations = "".join(f"[{references[_key(doc)]}]" for doc in group.documents)
        answer = group.heading + ":\n" + "\n".join("- "+entry.replace("\n", " ") for entry in entries) + "\n" + citations
        return CheckedAnswer(answer, added, [{"type":"complete_list","count":len(entries),
            "source":group.source,"heading":group.heading}])
    except Exception as error:
        logger.warning("Structured answer verification failed; retaining the draft: %s", type(error).__name__)
        return CheckedAnswer(draft, error=type(error).__name__)
