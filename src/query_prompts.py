"""Model-specific service prompts for English-language BIT document retrieval."""

import json
import os
from pathlib import Path


_LEGACY = {
    "rewrite": (
        "Rewrite the question as one short English search query for university admissions documents. "
        "Use the terminology of an admissions guide. Preserve the institution, program, year, "
        "applicant category, numbers, and every constraint stated in the question. "
        "Keep the original intent. Output only the rewritten query without answering it.\n"
        "Question: {query}"
    ),
    "hyde": (
        "Write one short hypothetical excerpt from an English university admissions guide that "
        "would contain the information sought by the search query. Use admissions terminology "
        "and preserve the stated scope. Do not invent exact deadlines, fees, scores, or eligibility "
        "rules. Output only the excerpt.\n"
        "Search query: {query}"
    ),
}

_QWEN3 = {
    "rewrite": (
        "Rewrite this request as one concise English-language search query for BIT documents. "
        "The collection covers Beijing Institute of Technology in China: international degree admission, "
        "student exchange, forms, scholarships, and exchange course catalogues. "
        "Keep the institution, applicant category, program, campus, requested event, units, and every "
        "constraint actually present in the request. Use its appended context to resolve references. "
        "Do not add a year, applicant status, date, amount, requirement, or answer. "
        "If the request has no year, the query must have no year. "
        "Output only the search query, without commentary.\nRequest: {query}"
    ),
    "hyde": (
        "Write a short hypothetical BIT document passage in English for vector retrieval, not a user answer. "
        "BIT means Beijing Institute of Technology in China; English is the language of the passage. "
        "Its documents cover international degree admission, exchange, forms, scholarships, fees, and "
        "exchange course catalogues. Course-credit and semester questions are in scope. "
        "Keep the request's exact applicant type, program, campus, event, and constraints. "
        "You do not know the answer. Put unknown values in placeholders such as [amount], [date], "
        "[credits], or [semester]. Do not invent numbers, years, currency, eligibility rules, URLs "
        "or country assumptions. Do not refuse or discuss the task. "
        "Return only two short source-like sentences.\nRequest: {query}"
    ),
}

# Phi-4-mini retains the legacy prompts after development comparison.
_MODEL_PROMPTS = {"qwen3": _QWEN3, "phi4mini": _LEGACY}


def resolve_profile(model_path=None, requested=None):
    """Allow an explicit override and otherwise infer the tested model family."""
    profile = requested or os.getenv("RAG_QUERY_PROMPT_PROFILE", "auto")
    if profile != "auto":
        if profile not in {"legacy", *_MODEL_PROMPTS}:
            raise ValueError(f"Unsupported query prompt profile: {profile!r}")
        return profile
    name = Path(model_path or os.getenv("LLM_MODEL_PATH", "")).name.lower().replace("_", "-")
    if "phi-4-mini" in name:
        return "phi4mini"
    return "qwen3" if "qwen3" in name else "legacy"


def transformation_prompt(mode, query, *, profile="legacy"):
    """Return a frozen service prompt; no document facts or expected answers are injected."""
    if mode not in _LEGACY:
        raise ValueError(f"Unsupported transformation: {mode!r}")
    if profile != "legacy" and profile not in _MODEL_PROMPTS:
        raise ValueError(f"Unsupported query prompt profile: {profile!r}")
    template = (_LEGACY if profile == "legacy" else _MODEL_PROMPTS[profile])[mode]
    return template.format(query=json.dumps(query, ensure_ascii=False))
