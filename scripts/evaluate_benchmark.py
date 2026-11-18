"""
Run a question benchmark through the RAG system and save the results.

Usage (from the project root, with the index already built):

    python scripts/evaluate_benchmark.py
    python scripts/evaluate_benchmark.py --modes baseline graph --limit 5
    python scripts/evaluate_benchmark.py --benchmark data/questions/conversational_admissions_v1.json

Modes:
    llm_only   the language model alone, without any documents (research question 1)
    baseline   dense search + reranker + answer
    rewrite    the question is rewritten before search
    hyde       a hypothetical passage is used for search
    agentic    baseline + answer check + one extra targeted search
    graph      search through the curated knowledge graph

What is measured automatically:
    * Retrieval: are all gold evidence quotes inside the retrieved passages
      (before reranking), inside the passages given to the model (after
      reranking and the threshold), and at which rank (MRR).
    * Behaviour: off-topic questions declined, unanswerable questions refused,
      answerable questions answered (not refused), response time.

What is NOT measured automatically:
    * Whether the answer text is correct. Gold answers are free text, so
      answers are written to manual_review.csv for two reviewers to grade
      independently (see scripts/summarize_reviews.py).

Output folder (default results/<benchmark>_<timestamp>/):
    results.jsonl       one line per (mode, case) with answer, sources and trace
    summary.csv         one row per mode with the automatic metrics
    summary.md          the same table in Markdown, ready for the report
    manual_review.csv   answers to grade by hand (reviewer_a / reviewer_b columns)

Gold answers, evidence and standalone questions are never given to the model.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

ALL_MODES = ["llm_only", "baseline", "rewrite", "hyde", "agentic", "graph"]
DEFAULT_BENCHMARK = PROJECT_ROOT / "data" / "questions" / "admissions_benchmark_v1.json"

# Phrases that mean the system did not answer. The exact fixed messages are
# added at runtime from src.config / src.search.
_REFUSAL_PATTERNS = [
    r"information (?:was|is) not found in the provided documents",
    r"provided documents do not (?:contain|specify|state|mention)",
    r"documents do not contain information",
    r"i can help with undergraduate admissions",
    r"outside (?:the scope|my scope)",
    r"i (?:can only|only) help with",
    r"couldn'?t find this in the official",
    r"outside what i can help with",
]


# --------------------------------------------------------------------------
# Small helpers (no model needed; unit-testable)
# --------------------------------------------------------------------------

def normalize(text: str) -> str:
    """Lower-case, drop Markdown emphasis, collapse whitespace (also around table pipes)."""
    text = (text or "").casefold().replace("**", "").replace("__", "")
    text = re.sub(r"\s*\|\s*", " | ", text)
    return re.sub(r"\s+", " ", text).strip()


def evidence_rank(quotes: list[str], passages: list[str]) -> int | None:
    """Smallest k such that every quote appears in one of the first k passages.

    Returns None when some quote is never found. Returns 0 when there are no
    quotes (nothing to find).
    """
    if not quotes:
        return 0
    wanted = [normalize(q) for q in quotes]
    found = [False] * len(wanted)
    for rank, passage in enumerate(passages, 1):
        body = normalize(passage)
        for i, quote in enumerate(wanted):
            if not found[i] and quote in body:
                found[i] = True
        if all(found):
            return rank
    return None


def is_refusal(answer: str, fixed_messages: list[str]) -> bool:
    """True when the answer declines instead of answering."""
    clean = (answer or "").strip()
    if not clean:
        return True
    if any(clean == message.strip() for message in fixed_messages if message):
        return True
    lowered = clean.casefold()
    return any(re.search(pattern, lowered) for pattern in _REFUSAL_PATTERNS)


def expected_behaviour(case: dict) -> str:
    """'decline' for off-topic, 'refuse' for unanswerable, 'answer' otherwise
    (newer benchmarks may also expect 'clarify' or a combination, see src/grading.py)."""
    from src.grading import expected_behaviour as expected
    value = expected(case)
    return "answer" if value.startswith("answer") else value


def _mean(values):
    values = [v for v in values if v is not None]
    return round(statistics.mean(values), 3) if values else None


def _rate(flags):
    flags = [f for f in flags if f is not None]
    return round(sum(flags) / len(flags), 3) if flags else None


def summarize(rows: list[dict]) -> dict:
    """Automatic metrics for one mode."""
    answerable = [r for r in rows if r["expected"] == "answer"]
    with_evidence = [r for r in answerable if r["n_evidence"] > 0]
    off_topic = [r for r in rows if r["expected"] == "decline"]
    unanswerable = [r for r in rows if r["expected"] == "refuse"]

    llm_only = rows[0]["mode"] == "llm_only"
    checked = sum(r.get("statements_checked") or 0 for r in rows)
    supported = sum(r.get("statements_supported") or 0 for r in rows)

    def mrr(key):
        if llm_only or not with_evidence:
            return None
        return round(statistics.mean(1 / r[key] if r[key] else 0 for r in with_evidence), 3)
    return {
        "mode": rows[0]["mode"],
        "cases": len(rows),
        "accuracy": _rate([r.get("correct") for r in rows]),
        "behaviour_ok": _rate([r.get("behaviour_ok") for r in rows]),
        "key_facts_ok": _rate([r.get("facts_ok") for r in rows]),
        "evidence_retrieved": None if llm_only else _rate([r["rank_candidates"] is not None for r in with_evidence]),
        "evidence_given_to_model": None if llm_only else _rate([r["rank_selected"] is not None for r in with_evidence]),
        "mrr_before_rerank": mrr("rank_candidates"),
        "mrr_after_rerank": mrr("rank_ranked"),
        "answered_when_answerable": _rate([not r["refused"] for r in answerable]),
        "refused_when_unanswerable": _rate([r["refused"] for r in unanswerable]),
        "declined_off_topic": _rate([r["refused"] for r in off_topic]),
        "statements_supported": round(supported / checked, 3) if checked else None,
        "statements_removed": sum(r.get("statements_unsupported") or 0 for r in rows) if checked else None,
        "mean_seconds": _mean([r["seconds"] for r in rows]),
        "median_seconds": round(statistics.median(r["seconds"] for r in rows), 3) if rows else None,
        "errors": sum(1 for r in rows if r["error"]),
    }


SUMMARY_LABELS = {
    "mode": "Mode",
    "cases": "Cases",
    "accuracy": "Accuracy (right behaviour + key facts)",
    "behaviour_ok": "Right behaviour",
    "key_facts_ok": "Key facts in the answer",
    "evidence_retrieved": "Evidence in retrieved passages",
    "evidence_given_to_model": "Evidence given to the model",
    "mrr_before_rerank": "MRR before rerank",
    "mrr_after_rerank": "MRR after rerank",
    "answered_when_answerable": "Answered (answerable)",
    "refused_when_unanswerable": "Refused (unanswerable)",
    "declined_off_topic": "Declined (off-topic)",
    "statements_supported": "Statements found in sources",
    "statements_removed": "Statements removed",
    "mean_seconds": "Mean time (s)",
    "median_seconds": "Median time (s)",
    "errors": "Errors",
}


def markdown_table(summaries: list[dict]) -> str:
    keys = list(SUMMARY_LABELS)
    lines = ["| " + " | ".join(SUMMARY_LABELS[k] for k in keys) + " |",
             "|" + "---|" * len(keys)]
    for summary in summaries:
        cells = ["n/a" if summary[k] is None else str(summary[k]) for k in keys]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Running the system
# --------------------------------------------------------------------------

def _format_history(history):
    lines = []
    for item in history or []:
        role = str(item.get("role", "")).lower()
        if role in {"user", "assistant"}:
            lines.append(f"{role.capitalize()}: {item.get('content', '')}")
    return ("Conversation history:\n" + "\n".join(lines) + "\n\n") if lines else ""


def run_llm_only(processor, case):
    """The language model alone: same question and history, no documents."""
    prompt = (
        _format_history(case.get("history"))
        + "Answer this question about admissions and exchange at Beijing Institute of "
        "Technology (BIT) concisely, in 2-4 sentences. If you do not know, say so.\n\n"
        f"Question: {case['question']}\nAnswer:"
    )
    answer = processor.llm.generate(prompt)
    return {"intent": "n/a", "answer": answer, "sources": [], "trace": None}


IMPROVEMENTS = ("hybrid_search", "staff_answers", "clarify", "conflict_check", "fact_check", "answer_cache")
# Off by default in evaluations: a cached answer would hide the real time, and a
# clarifying question would count as "not answered" (the benchmark questions are complete).
DEFAULT_OFF = ("answer_cache", "clarify")


def run_case(processor, mode, case, features=None):
    if mode == "llm_only":
        return run_llm_only(processor, case)
    return processor.process(
        case["question"],
        features=features,
        history=case.get("history") or None,
        retrieval_mode=mode,
        return_trace=True,
        session_id=f"eval-{mode}",
        request_id=f"{mode}-{case['id']}",
    )


def indexed_sources(vectordb) -> set[str]:
    try:
        records = vectordb.get(include=["metadatas"])
    except Exception:
        return set()
    names = set()
    for metadata in records.get("metadatas") or []:
        for name in str((metadata or {}).get("source", "")).split(" / "):
            if name.strip():
                names.add(name.strip())
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", default=str(DEFAULT_BENCHMARK))
    parser.add_argument("--modes", nargs="+", default=ALL_MODES, choices=ALL_MODES)
    parser.add_argument("--cases", nargs="+", help="only these case ids, e.g. Q01 Q23")
    parser.add_argument("--limit", type=int, help="only the first N cases (quick test)")
    parser.add_argument("--out", help="output folder (default results/<benchmark>_<timestamp>)")
    parser.add_argument("--off", nargs="+", default=list(DEFAULT_OFF), choices=IMPROVEMENTS,
                        help="improvements to switch off (default: answer_cache clarify)")
    parser.add_argument("--ablation", action="store_true",
                        help="run every mode twice: with the improvements and with none of them")
    args = parser.parse_args()

    benchmark_path = Path(args.benchmark)
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    cases = benchmark["cases"]
    if args.cases:
        cases = [c for c in cases if c["id"] in set(args.cases)]
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        sys.exit("No cases selected.")

    out = Path(args.out) if args.out else (
        PROJECT_ROOT / "results" / f"{benchmark_path.stem}_{datetime.now():%Y%m%d_%H%M}"
    )
    out.mkdir(parents=True, exist_ok=True)

    # Heavy imports only after the arguments are valid.
    from src.config import ABSTAIN_MESSAGE, DEVICE, LLM_MODEL_PATH, RELEVANCE_THRESHOLD, RETRIEVE_K, TOP_K
    from src.embedding_manager import get_embedder
    from src.intent_classifier import init_classifier
    from src.rag_processor import RAGProcessor
    from src.search import get_general_response
    from src import grading

    embedder = get_embedder(device=DEVICE)
    init_classifier(embedder)
    processor = RAGProcessor(embedder=embedder, llm_model_path=LLM_MODEL_PATH)
    if processor.vectordb is None:
        sys.exit("The vector index is missing. Build it first: python src/build_index.py")

    expected_sources = set(benchmark.get("metadata", {}).get("source_files", []))
    in_index = indexed_sources(processor.vectordb)
    extra = sorted(in_index - expected_sources) if expected_sources else []
    missing = sorted(expected_sources - in_index) if expected_sources else []
    if extra or missing:
        print("WARNING: the index does not match the benchmark scope.")
        if extra:
            print(f"  Indexed but not in the benchmark scope: {', '.join(extra)}")
        if missing:
            print(f"  In the benchmark scope but not indexed: {', '.join(missing)}")
        print("  Results are still saved, but note this in the report.")

    fixed_messages = [ABSTAIN_MESSAGE, get_general_response("")]
    rows_by_mode: dict[str, list[dict]] = {}
    with_features = {name: name not in args.off for name in IMPROVEMENTS}
    runs = [(mode, mode, with_features) for mode in args.modes]
    if args.ablation:
        none = {name: False for name in IMPROVEMENTS}
        runs += [(f"{mode} (no improvements)", mode, none) for mode in args.modes if mode != "llm_only"]
    total = len(cases) * len(runs)
    done = 0

    with (out / "results.jsonl").open("w", encoding="utf-8") as jsonl:
        for label, mode, features in runs:
            rows = []
            for case in cases:
                done += 1
                print(f"[{done}/{total}] {label} {case['id']}", flush=True)
                started = time.perf_counter()
                error = None
                try:
                    result = run_case(processor, mode, case, features)
                except Exception as exc:  # keep going; record the failure
                    result = {"intent": "error", "answer": "", "sources": [], "trace": None}
                    error = f"{type(exc).__name__}: {exc}"
                seconds = round(time.perf_counter() - started, 2)

                trace = result.get("trace") or {}
                quotes = [e["quote"] for e in case.get("evidence", [])]
                candidates = [p["text"] for p in trace.get("candidates", [])]
                ranked = [p["text"] for p in trace.get("ranked", [])]
                selected = [p["text"] for p in trace.get("selected", [])]
                answer = result.get("answer") or ""

                fc = result.get("fact_check") or {}
                row = {
                    "mode": label,
                    "id": case["id"],
                    "category": case.get("category"),
                    "subtype": case.get("subtype"),
                    "expected": expected_behaviour(case),
                    "question": case["question"],
                    "history_turns": len(case.get("history") or []),
                    "intent": result.get("intent"),
                    "answer": answer,
                    "refused": bool(result.get("refused")) or result.get("intent") == "GENERAL"
                    or is_refusal(answer, fixed_messages),
                    "sources": [s.get("source") for s in result.get("sources") or []],
                    "n_evidence": len(quotes),
                    "rank_candidates": evidence_rank(quotes, candidates) if trace else None,
                    "rank_ranked": evidence_rank(quotes, ranked) if trace else None,
                    "rank_selected": evidence_rank(quotes, selected) if trace else None,
                    "search_question": trace.get("search_question"),
                    "statements_checked": fc.get("checked"),
                    "statements_supported": (fc.get("supported", 0) + fc.get("weak", 0)) if fc else None,
                    "statements_unsupported": fc.get("unsupported"),
                    "conflicts": len(result.get("conflicts") or []),
                    "staff_answer": bool(result.get("staff_answer")),
                    "seconds": seconds,
                    "error": error,
                }
                graded = grading.grade(case, {**result, "trace": trace, "error": error}, seconds, label)
                row.update({key: graded[key] for key in ("group", "behaviour_ok", "facts_ok", "missing_facts", "correct")})
                rows.append(row)
                jsonl.write(json.dumps({**row, "trace": trace}, ensure_ascii=False) + "\n")
                jsonl.flush()
            rows_by_mode[label] = rows

    summaries = [summarize(rows) for rows in rows_by_mode.values()]
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(SUMMARY_LABELS))
        writer.writeheader()
        writer.writerows(summaries)

    settings = (
        f"Benchmark: {benchmark_path.name} ({len(cases)} cases). "
        f"Settings: RETRIEVE_K={RETRIEVE_K}, TOP_K={TOP_K}, RELEVANCE_THRESHOLD={RELEVANCE_THRESHOLD}. "
        f"Improvements off: {', '.join(args.off) or 'none'}{' (plus runs with none, --ablation)' if args.ablation else ''}. "
        f"Run: {datetime.now():%Y-%m-%d %H:%M}."
    )
    notes = [settings]
    if extra or missing:
        notes.append(f"Index scope differs from the benchmark (extra: {extra or 'none'}; missing: {missing or 'none'}).")
    notes.append("Answer correctness is graded by hand in manual_review.csv.")
    (out / "summary.md").write_text(markdown_table(summaries) + "\n\n" + "\n".join(notes) + "\n", encoding="utf-8")

    cases_by_id = {c["id"]: c for c in cases}
    with (out / "manual_review.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["mode", "id", "expected", "question", "history", "expected_answer",
                         "forbidden_claims", "answer", "sources", "reviewer_a", "reviewer_b", "notes"])
        for rows in rows_by_mode.values():
            for row in rows:
                case = cases_by_id[row["id"]]
                writer.writerow([
                    row["mode"], row["id"], row["expected"], row["question"],
                    " | ".join(f"{h['role']}: {h['content']}" for h in case.get("history") or []),
                    " ".join(case.get("expected_answer", [])),
                    " ".join(case.get("forbidden_claims", [])),
                    row["answer"], ", ".join(row["sources"]), "", "", "",
                ])

    print("\n" + markdown_table(summaries))
    print(f"\nSaved to {out}")
    print("Next: two people fill reviewer_a / reviewer_b in manual_review.csv with")
    print("1 (correct and complete), 0.5 (partly correct) or 0 (wrong), then run")
    print(f"python scripts/summarize_reviews.py {out / 'manual_review.csv'}")


if __name__ == "__main__":
    main()
