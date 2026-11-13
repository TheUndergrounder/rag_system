"""Query-time transformations for dense retrieval."""

import json
import logging
import os
import re
from collections.abc import Callable

logger = logging.getLogger(__name__)


def restore_question(
    query: str,
    history: list[dict] | None,
    *,
    generate: Callable[[str], str] | None,
) -> str:
    """Resolve follow-ups using up to 12 recent messages and 6000 history characters."""
    if not history or generate is None:
        return query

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
        return query
    messages.reverse()

    prompt = (
        "Resolve context for the LAST user request. Do not answer it. Return JSON only, "
        'with one field: {"context": "short missing subject and applicant category"}. '
        "The original request will be kept verbatim, so do not rewrite it. "
        "Copy the missing subject from the conversation. Include the student's category "
        "(undergraduate degree or exchange), campus and program when applicable. "
        "The latest correction overrides earlier details. Never add fees, scores or answers. "
        'For a self-contained request or a switch to an unrelated topic, return {"context": ""}. '
        "Examples:\n"
        'History: undergraduate degree application fee. Last: How much is it? '
        'Output: {"context":"BIT undergraduate degree application fee"}\n'
        'History: exchange insurance. Last: What does it cost for half a year? '
        'Output: {"context":"BIT exchange student insurance"}\n'
        'History: admissions. Last: Write a pancake recipe. Output: {"context":""}\n'
        'History: 4-credit language course. Last: I mean the separate intensive program. '
        'Output: {"context":"BIT exchange Intensive Chinese Language Program"}\n'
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
            return query
        context = context.strip()
        if len(context) > 500:
            return query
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
        return query


def retrieve_candidates(
    query: str,
    k: int,
    *,
    vectordb,
    embeddings,
    generate: Callable[[str], str] | None,
    mode: str | None = None,
):
    """Retrieve original source passages with dense, transformed, or graph search."""
    if mode is None:
        mode = os.getenv("RAG_RETRIEVAL_MODE", "baseline")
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
