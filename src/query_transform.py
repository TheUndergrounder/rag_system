"""Query-time transformations for dense retrieval."""

import json
import logging
import os
import re
from collections.abc import Callable

logger = logging.getLogger(__name__)

# BIT has two semesters: fall (early September - mid January) and spring (late
# February - late June). Users often use their home university's names, e.g.
# "winter semester" (= fall) or "summer semester" (= spring).
_SEMESTER_WORDS = {
    "fall": re.compile(
        r"\b(?:fall|autumn)\b"
        r"|\bwinter\b(?!\s+(?:vacation|holidays?|break|camp|school|clothes|clothing|coat))",
        re.IGNORECASE,
    ),
    "spring": re.compile(
        r"\bspring\b(?!\s+(?:festival|break|vacation|holidays?))"
        r"|\bsummer\s+(?:semester|term)\b",
        re.IGNORECASE,
    ),
}
_SEMESTER_ALIASES = re.compile(r"\b(?:autumn|winter|summer)\b", re.IGNORECASE)


def mentioned_semester(text: str) -> str | None:
    """'fall' or 'spring' for the semester named LAST in the text, else None."""
    last, position = None, -1
    for semester, pattern in _SEMESTER_WORDS.items():
        for match in pattern.finditer(text or ""):
            if match.start() > position:
                last, position = semester, match.start()
    return last


def _semester_note(semester: str, said: str) -> str:
    note = f"semester: {semester}"
    alias = _SEMESTER_ALIASES.search(said or "")
    if alias and not re.search(rf"\b{semester}\b", said, re.IGNORECASE):
        note += f" (BIT calls the {alias.group(0).lower()} semester the {semester} semester)"
    return note


def _strip_other_semester(context: str, semester: str) -> str:
    """Remove a stale semester the model copied from the history."""
    other = "spring" if semester == "fall" else "fall"
    cleaned = _SEMESTER_WORDS[other].sub("", context)
    return re.sub(r"\s{2,}", " ", cleaned).strip(" ,;-")


def apply_semester(query: str, context: str, earlier_user_text: str, *, follow_up: bool) -> str:
    """Make the semester explicit and consistent with the latest user choice.

    The semester named in the current request always wins. Otherwise, for a
    follow-up, the semester the user named most recently is kept. Any other
    semester in the model-written context is removed.
    """
    current = mentioned_semester(query)
    semester = current or (mentioned_semester(earlier_user_text) if follow_up else None)
    if semester is None:
        return context
    context = _strip_other_semester(context, semester) if context else ""
    said = query if current else earlier_user_text
    note = _semester_note(semester, said)
    return f"{context}; {note}" if context else note


def restore_question(
    query: str,
    history: list[dict] | None,
    *,
    generate: Callable[[str], str] | None,
) -> str:
    """Resolve follow-ups using up to 12 recent messages and 6000 history characters.

    The language model only proposes the missing subject. The semester (fall or
    spring) is then fixed by rules: the latest semester the user named wins,
    and "winter"/"autumn"/"summer semester" are mapped to BIT's names.
    """
    if not history or generate is None:
        context = apply_semester(query, "", "", follow_up=False)
        return f"{query}\nContext for the request: {context}" if context else query

    messages = []
    remaining = 6000
    for item in reversed(history[-12:]):
        role = str(item.get("role", "")).strip().lower()
        content = item.get("content", "")
        if role not in {"user", "assistant"} or not isinstance(content, str) or not content.strip():
            continue
        messages.append({"role": role, "content": content[-remaining:]})
        remaining -= len(messages[-1]["content"])
        if remaining == 0:
            break
    if not messages:
        context = apply_semester(query, "", "", follow_up=False)
        return f"{query}\nContext for the request: {context}" if context else query
    messages.reverse()
    earlier_user_text = "\n".join(item["content"] for item in messages if item["role"] == "user")

    prompt = (
        "Resolve context for the LAST user request. Do not answer it. Return JSON only, "
        'with one field: {"context": "short missing subject and applicant category"}. '
        "The original request will be kept verbatim, so do not rewrite it. "
        "Copy the missing subject from the conversation. Include the student's category "
        "(undergraduate degree or exchange), campus and program when applicable. "
        "The latest correction overrides earlier details: if the user switched to another semester, "
        "program or category, use only the newest one. Never add fees, scores, dates or answers. "
        'For a self-contained request or a switch to an unrelated topic, return {"context": ""}. '
        "Examples:\n"
        'History: undergraduate degree application fee. Last: How much is it? '
        'Output: {"context":"BIT undergraduate degree application fee"}\n'
        'History: exchange insurance. Last: What does it cost for half a year? '
        'Output: {"context":"BIT exchange student insurance"}\n'
        'History: admissions. Last: Write a pancake recipe. Output: {"context":""}\n'
        'History: 4-credit language course. Last: I mean the separate intensive program. '
        'Output: {"context":"BIT exchange Intensive Chinese Language Program"}\n'
        'History: spring exchange application period, then fall. Last: And back to spring, what was the deadline? '
        'Output: {"context":"BIT exchange nomination deadline, spring semester"}\n'
        f"Conversation: {json.dumps(messages, ensure_ascii=False)}\n"
        f"Last user request: {json.dumps(query, ensure_ascii=False)}"
    )
    try:
        response = generate(prompt).strip()
        if response.startswith("```"):
            response = response.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        data = json.loads(response)
        context = data.get("context") if isinstance(data, dict) else None
        if not isinstance(context, str) or context.strip().lower() in {"", "none", "null", "n/a"}:
            # Self-contained request or topic switch: no remembered context,
            # but a semester alias in the request itself is still resolved.
            context = apply_semester(query, "", earlier_user_text, follow_up=False)
            return f"{query}\nContext for the request: {context}" if context else query
        context = context.strip()
        if len(context) > 500:
            return query
        context = apply_semester(query, context, earlier_user_text, follow_up=True)
        # Explicit user category labels survive a lossy model completion.
        user_text = "\n".join(item["content"] for item in messages if item["role"] == "user")
        categories = re.findall(
            r"\b(undergraduate|exchange|graduate|master|doctoral|phd)\b",
            user_text + "\n" + query,
            flags=re.IGNORECASE,
        )
        if categories:
            category = categories[-1].lower()
            if not re.search(r"\b" + category + r"\b", query + " " + context, re.IGNORECASE):
                context += f"; applicant category: {category}"
        return f"{query}\nContext for the request: {context}"
    except Exception:
        logger.warning("Question restoration failed; using the original question.", exc_info=True)
        context = apply_semester(query, "", earlier_user_text, follow_up=False)
        return f"{query}\nContext for the request: {context}" if context else query


def retrieve_candidates(
    query: str,
    k: int,
    *,
    vectordb,
    embeddings,
    generate: Callable[[str], str] | None,
    mode: str | None = None,
    keyword_index=None,
    timings: dict | None = None,
):
    """Retrieve original source passages with dense, transformed, or graph search.

    With a ``keyword_index`` (hybrid search), the meaning-based results are
    merged with BM25 keyword results for the original question by Reciprocal
    Rank Fusion. Graph mode keeps its own retrieval.
    """
    if mode is None:
        mode = os.getenv("RAG_RETRIEVAL_MODE", "baseline")
    dense = _dense_candidates(query, k, vectordb=vectordb, embeddings=embeddings, generate=generate, mode=mode)
    if keyword_index is None or mode == "graph":
        return dense
    import time
    from src.keyword_search import rrf_fuse
    start = time.perf_counter()
    try:
        keyword = keyword_index.search(vectordb, query, k)
    except Exception:
        logger.warning("Keyword search failed; using the meaning-based search only.", exc_info=True)
        return dense
    if timings is not None:
        timings["keyword_ms"] = round((time.perf_counter() - start) * 1000, 1)
    return rrf_fuse(dense, keyword, k=k)


def _dense_candidates(query, k, *, vectordb, embeddings, generate, mode):
    if mode == "baseline":
        return vectordb.similarity_search(query, k=k)
    if mode == "graph":
        from src.graph_retrieval import retrieve_graph_candidates
        return retrieve_graph_candidates(query, k, vectordb=vectordb)
    if mode not in {"rewrite", "hyde"}:
        raise ValueError(f"Unsupported retrieval mode: {mode!r}")
    if generate is None:
        raise RuntimeError(f"Retrieval mode {mode!r} requires a language model")

    if mode == "rewrite":
        search_query = generate(
            "Rewrite the question as one short English search query for university admissions documents. "
            "Use the terminology of an admissions guide. Preserve the institution, program, year, "
            "applicant category, numbers, and every constraint stated in the question. "
            "Keep the original intent. Output only the rewritten query without answering it.\n"
            f"Question: {json.dumps(query, ensure_ascii=False)}"
        ).strip() or query
        return vectordb.similarity_search(search_query, k=k)

    passage = generate(
        "Write one short hypothetical excerpt from an English university admissions guide that "
        "would contain the information sought by the search query. Use admissions terminology "
        "and preserve the stated scope. Do not invent exact deadlines, fees, scores, or eligibility "
        "rules. Output only the excerpt.\n"
        f"Search query: {json.dumps(query, ensure_ascii=False)}"
    ).strip()
    if passage:
        vector = embeddings.embed_documents([passage])[0]
        return vectordb.similarity_search_by_vector(vector, k=k)

    return vectordb.similarity_search(query, k=k)
