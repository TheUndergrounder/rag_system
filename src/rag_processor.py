"""
Business logic for RAG query processing.
Used both in the CLI and in the API.

Each stage writes one line to the pipeline log (``src.logger_utils``). The
optional ``request_id`` / ``session_id`` arguments are only used to tag those
lines; without them the processor works exactly as before (CLI, scripts,
tests) and the lines are tagged with ``-``.
"""
import logging
import os
import re
import time
from pathlib import Path
from typing import List, Dict, Any, Optional

from src.agentic_rag import focus_answer, is_refusal, recover_answer
from src.database import VectorStoreManager
from src.llm_wrapper import LocalLLM
from src.intent_classifier import get_intent
from src import smalltalk
from src.query_transform import restore_question, retrieve_candidates
from src.search import make_prompt, get_general_response
from src import clarify, conflicts, doc_links, fact_check, tables, topics
from src.config import (
    RERANK_ENABLED, RETRIEVE_K, TOP_K, RELEVANCE_THRESHOLD, ABSTAIN_MESSAGE,
    MODEL_NAME, RERANK_MODEL, STAFF_ANSWERS_PATH, FACT_SUPPORT_THRESHOLD, FACT_REMOVE_UNSUPPORTED,
    CACHE_MAX_ENTRIES, CACHE_TTL_HOURS, CACHE_SIMILARITY, resolve_features, DATA_DIR,
)
from src.logger_utils import (
    log_intent,
    log_retrieval,
    log_rerank,
    log_prompt,
    log_answer,
    log_answer_text,
    log_sources,
    log_retrieved_chunks,
    log_reranked_chunks,
    log_prompt_text,
)

logger = logging.getLogger(__name__)


def _ms(start: float) -> float:
    """Milliseconds since ``start`` (a ``time.perf_counter()`` value)."""
    return round((time.perf_counter() - start) * 1000, 1)


_LEAD_REFUSAL = re.compile(
    r"^\s*(?:the information (?:was|is) not found in the provided documents|"
    r"the provided documents do not (?:contain|specify) (?:this|that|the requested) information)"
    r"[.\s]*(?:\[\s*(?:N\d*|\d+(?:\s*,\s*\d+)*)\s*\][, .\s]*)*", re.I)
_SAYS_MISSING = re.compile(
    r"\b(?:do(?:es)? not (?:contain|mention|specify|include|state|provide|say|give)|no (?:specific )?(?:information|details|mention)"
    r"|not (?:mentioned|specified|stated|provided|available|found)|(?:is|are) not (?:in|part of) the)\b", re.I)


def strip_lead_refusal(answer):
    """Remove a leading "The information was not found..." when a real answer follows it."""
    m = _LEAD_REFUSAL.match(answer or "")
    if not m:
        return answer
    rest = answer[m.end():].strip()
    if len(re.sub(r"\[\d+\]", "", rest).strip()) < 25 or _SAYS_MISSING.search(rest):
        return answer
    return rest


def tidy_answer(answer: str | None) -> str | None:
    """Small layout fixes: a citation alone on the last line joins the line before it."""
    if not answer:
        return answer
    answer = re.sub(r"\[N\]\s*", "", answer)  # a placeholder the model sometimes copies from the prompt
    answer = re.sub(r"\n\s*\n?\s*((?:\[\d+\]\s*)+)\s*$", lambda m: " " + m.group(1).strip(), answer.rstrip())
    return answer


class RAGProcessor:
    def __init__(self, embedder, llm_model_path, vectordb=None):
        """
        Args:
            embedder: LocalEmbeddings instance
            llm_model_path: path to the LLM model
            vectordb: loaded vector database (if None, it will be loaded)
        """
        self.embedder = embedder
        self.llm = LocalLLM(llm_model_path) if llm_model_path else None
        self.manager = VectorStoreManager(embedder=embedder)
        self.vectordb = vectordb or self.manager.load()

        if self.vectordb is None:
            logger.warning("Vector database is not loaded. Create the index first.")

        # Reranker (cross-encoder) - optional; if it fails to load, run without it.
        self.reranker = None
        if RERANK_ENABLED:
            try:
                from src.reranker import get_reranker
                self.reranker = get_reranker()
            except Exception as e:
                logger.warning(f"Reranker failed to load, running without it: {e}")

    @staticmethod
    def _build_download_url(filename: str) -> Optional[str]:
        """Returns the API download URL for a source document."""
        if not filename or filename == "unknown":
            return None
        return f"/download/{filename}"

    @staticmethod
    def _format_history(history: Optional[List[dict]]) -> str:
        """
        Formats dialogue history into a plain-text "Conversation history"
        block with User:/Assistant: lines. Returns an empty string when the
        history is None or empty, leaving the prompt unchanged.
        """
        if not history:
            return ""
        lines = ["Conversation history:"]
        for item in history:
            role = str(item.get("role", "")).strip().lower()
            content = item.get("content", "")
            if role == "user":
                lines.append(f"User: {content}")
            elif role == "assistant":
                lines.append(f"Assistant: {content}")
        if len(lines) == 1:
            return ""
        return "\n".join(lines) + "\n\n"

    def _answer_without_documents(self, question, history_block, result, timings, request_id, session_id):
        """The language model alone, without any documents (for comparisons only)."""
        if self.llm is None:
            raise RuntimeError("The LLM-only mode requires a language model")
        prompt = (
            history_block
            + "You are an assistant for applicants to Beijing Institute of Technology (BIT). "
            "Answer the question concisely in 2-4 sentences. If you do not know, say so.\n\n"
            f"Question: {question}\nAnswer:"
        )
        log_prompt(request_id, session_id, len(prompt))
        start = time.perf_counter()
        answer = self.llm.generate(prompt)
        timings["generate_ms"] = _ms(start)
        log_answer(request_id, session_id, len(answer or ""), timings["generate_ms"])
        log_answer_text(request_id, session_id, answer or "")
        log_sources(request_id, session_id, [])
        result["answer"] = answer
        return result

    def retrieve_only(self, query: str, retrieval_mode: str | None = None,
                      features: Optional[Dict[str, bool]] = None) -> Dict[str, Any]:
        """Search and rerank without writing an answer (fast; for the admin inspector).

        Uses the same search as an answer: meaning (+ keyword) search, staff
        answers and the score adjustments for archived / other-group documents.
        """
        if self.vectordb is None:
            raise RuntimeError("Vector database is not loaded")
        feats = resolve_features(features)
        self._ensure_staff_indexed()
        mode = retrieval_mode or os.getenv("RAG_RETRIEVAL_MODE", "baseline")
        search_mode = "baseline" if mode in ("agentic", "llm_only") else mode
        profile = clarify.build_profile([query])
        timings = {}
        start = time.perf_counter()
        candidates = retrieve_candidates(
            query,
            k=RETRIEVE_K if self.reranker else TOP_K,
            vectordb=self.vectordb,
            embeddings=self.manager.embeddings,
            generate=self.llm.generate if self.llm else None,
            mode=search_mode,
            keyword_index=self.keyword_index if feats["hybrid_search"] else None,
            timings=timings,
        )
        dense_only = None
        if feats["hybrid_search"] and search_mode != "graph":
            from src.keyword_search import doc_key
            dense_only = {doc_key(d) for d in retrieve_candidates(
                query, k=RETRIEVE_K if self.reranker else TOP_K, vectordb=self.vectordb,
                embeddings=self.manager.embeddings, generate=self.llm.generate if self.llm else None,
                mode=search_mode)}
            try:
                keyword_only = {doc_key(d) for d in self.keyword_index.search(
                    self.vectordb, query, RETRIEVE_K if self.reranker else TOP_K)}
            except Exception:
                keyword_only = set()
        candidates = self._with_staff(candidates, query, feats["staff_answers"])
        timings["retrieve_ms"] = round(_ms(start) - timings.get("keyword_ms", 0), 1)
        start = time.perf_counter()
        if self.reranker:
            scored = self.reranker.rerank(query, candidates, top_k=len(candidates))
        else:
            scored = [(doc, None) for doc in candidates]
        if feats["conflict_check"] or feats["clarify"]:
            adjusted = conflicts.adjust(scored, profile, legacy=feats["conflict_check"], category=feats["clarify"],
                                        question=query)
        else:
            adjusted = [(doc, score, "") for doc, score in scored]
        timings["rerank_ms"] = _ms(start)
        position = {id(doc): i for i, doc in enumerate(candidates, 1)}
        passages = []
        for doc, score, note in adjusted:
            metadata = doc.metadata or {}
            found_by = "staff" if metadata.get("type") == "staff" else None
            if found_by is None and dense_only is not None:
                from src.keyword_search import doc_key
                key = doc_key(doc)
                found_by = ("both" if key in dense_only and key in keyword_only
                            else "meaning" if key in dense_only else "keywords")
            passages.append({
                **self._trace_item(doc, score),
                "search_rank": position.get(id(doc)),
                "passes": score is None or score >= RELEVANCE_THRESHOLD,
                "type": metadata.get("type", "text"),
                "adjusted": note,
                "found_by": found_by,
                "document": conflicts.label(metadata).get("note", ""),
            })
        return {
            "query": query, "mode": search_mode, "threshold": RELEVANCE_THRESHOLD,
            "top_k": TOP_K, "timings": timings, "passages": passages, "features": feats,
            "conflicts": conflicts.find_conflicts([d for d, s, _ in adjusted[:TOP_K]
                                                   if s is None or s >= RELEVANCE_THRESHOLD])
            if feats["conflict_check"] else [],
        }

    @staticmethod
    def _trace_item(doc, score=None) -> dict:
        """Full passage text and metadata for the evaluation trace."""
        metadata = doc.metadata or {}
        return {
            "source": metadata.get("source", "unknown"),
            "heading": metadata.get("heading", ""),
            # Graph mode appends graph facts; evidence is checked on the original passage.
            "text": metadata.get("graph_original_text", doc.page_content),
            "score": round(float(score), 4) if score is not None else None,
        }

    # --- Helpers for the improvements (created lazily, so tests can build a bare processor) ---

    @property
    def keyword_index(self):
        if "_keyword_index" not in self.__dict__:
            from src.keyword_search import KeywordIndex
            self._keyword_index = KeywordIndex()
        return self._keyword_index

    @property
    def staff(self):
        if "_staff" not in self.__dict__:
            from src.staff_answers import StaffAnswers
            embeddings = getattr(getattr(self, "manager", None), "embeddings", None)
            embed = embeddings.embed_documents if embeddings is not None and hasattr(embeddings, "embed_documents") else None
            self._staff = StaffAnswers(STAFF_ANSWERS_PATH, embed=embed)
        return self._staff

    @property
    def cache(self):
        if "_cache" not in self.__dict__:
            from src.answer_cache import AnswerCache
            self._cache = AnswerCache(CACHE_MAX_ENTRIES, CACHE_TTL_HOURS * 3600, CACHE_SIMILARITY)
        return self._cache

    def _embed_question(self):
        embeddings = getattr(getattr(self, "manager", None), "embeddings", None)
        if embeddings is None or not hasattr(embeddings, "embed_query"):
            return None
        return embeddings.embed_query

    def knowledge_changed(self) -> None:
        """Documents or staff answers changed: re-index the staff answers as chunks,
        rebuild the keyword index and forget stored answers."""
        self._sync_staff()
        self.cache.clear()

    def _sync_staff(self) -> None:
        try:
            self.staff.sync_index(getattr(self, "vectordb", None))
            self._staff_synced = True
            self.keyword_index.reset()
        except Exception:
            logger.warning("Could not add the staff answers to the index.", exc_info=True)

    def _ensure_staff_indexed(self) -> None:
        """Once per start: make sure the index holds the current staff answers."""
        if not self.__dict__.get("_staff_synced"):
            self._sync_staff()

    def _staff_in_index(self) -> bool:
        return hasattr(getattr(self, "vectordb", None), "add_documents")

    def _with_staff(self, candidates: list, query: str, enabled: bool) -> list:
        """Staff answers are chunks in the index; drop them when switched off.
        Without an index that can store them, search the staff answers directly."""
        if not enabled:
            return [d for d in candidates if (d.metadata or {}).get("type") != "staff"]
        if self._staff_in_index():
            return candidates
        try:
            return list(self.staff.search(query, k=2)) + list(candidates)
        except Exception:
            logger.warning("Staff answer search failed.", exc_info=True)
            return candidates

    def _rank_candidates(self, query, candidates, *, profile=None, features=None):
        """Rerank all candidates, adjust for archived / other-group documents, keep TOP_K.

        Returns [(doc, score, note)], where note says why a score was lowered.
        """
        features = features or {}
        if self.reranker is not None and candidates:
            graph_candidates = {
                doc.id: doc for doc in candidates if "graph_original_text" in (doc.metadata or {})
            }
            ranking_candidates = [
                doc.model_copy(update={"page_content": doc.metadata["graph_original_text"]})
                if "graph_original_text" in (doc.metadata or {}) else doc
                for doc in candidates
            ]
            ranked = self.reranker.rerank(query, ranking_candidates, top_k=len(ranking_candidates))
            ranked = [(graph_candidates.get(doc.id, doc), score) for doc, score in ranked]
        else:
            ranked = [(doc, None) for doc in candidates]
        if features.get("conflict_check") or features.get("clarify"):
            adjusted = conflicts.adjust(ranked, profile, legacy=bool(features.get("conflict_check")),
                                        category=bool(features.get("clarify")), question=query)
        else:
            adjusted = [(doc, score, "") for doc, score in ranked]
        return adjusted[:TOP_K]

    @staticmethod
    def _document_text(filename):
        try:
            return (Path(DATA_DIR) / filename).read_text(encoding="utf-8")[:3000]
        except OSError:
            return ""

    @staticmethod
    def _pin(pinned_docs, selected):
        """[(doc, score, note)] with the pinned sections first (see ``topics.merge``)."""
        notes = {id(doc): note for doc, _, note in selected}
        merged = topics.merge(pinned_docs, [(doc, score) for doc, score, _ in selected],
                              RELEVANCE_THRESHOLD, TOP_K + 1)
        return [(doc, score, notes.get(id(doc), "")) for doc, score in merged]

    @staticmethod
    def _relevant(ranked):
        if ranked and ranked[0][1] is not None:
            return [item for item in ranked if item[1] >= RELEVANCE_THRESHOLD]
        return ranked

    @staticmethod
    def _source(doc, score):
        metadata = doc.metadata or {}
        source_name = metadata.get("source", "unknown")
        staff = metadata.get("type") == "staff"
        return {
            "source": source_name,
            "heading": metadata.get("heading", ""),
            "content": doc.page_content[:500],
            "score": round(score, 4) if score is not None else None,
            "download_url": None if staff else RAGProcessor._build_download_url(source_name),
            "type": metadata.get("type", "text"),
            "date": metadata.get("date"),
        }

    def process(
        self,
        query: str,
        k: int = 3,
        history: Optional[List[dict]] = None,
        *,
        retrieval_mode: str | None = None,
        request_id: Optional[str] = None,
        session_id: Optional[str] = None,
        return_trace: bool = False,
        features: Optional[Dict[str, bool]] = None,
    ) -> Dict[str, Any]:
        """
        Main query processing method.
        Returns a dict with the answer and the source fragments.

        Steps: small talk -> (reply to a clarifying question?) -> complete the
        question from the conversation -> applicant profile -> topic check ->
        ask back if a detail is missing -> answer cache -> meaning + keyword
        search (+ staff answers) -> rerank, prefer current documents for the
        right group -> spot contradictions -> answer -> fact check every
        statement -> store in the cache.

        ``features`` switches the improvements on or off for this request (see
        ``src.config.FEATURES``). With ``return_trace=True`` the result also
        holds a ``trace`` dict with the full text of every retrieved, reranked
        and selected passage.
        """
        feats = resolve_features(features)
        history_block = self._format_history(history)
        timings = {}

        # 0. Everyday conversation ("Hello, how are you?") gets a fixed,
        # friendly reply without searching or calling the model.
        chat = smalltalk.detect(query)
        if chat is not None:
            log_intent(request_id, session_id, "SMALLTALK", 0.0)
            log_answer_text(request_id, session_id, chat.answer)
            result = {
                "query": query, "intent": "SMALLTALK", "answer": chat.answer, "sources": [],
                "mode": None, "timings": timings, "refused": False, "handoff": chat.handoff,
                "smalltalk": chat.kind, "features": feats,
            }
            if return_trace:
                result["trace"] = {"search_question": query, "mode": None, "candidates": [], "ranked": [], "selected": []}
            return result

        # 1. Is this the reply to our clarifying question? Then answer the
        # original question with the new detail.
        # Common misspellings of key words ("accomodation", "dormitary") are fixed first.
        asked = topics.fix_typos(query) if feats["topic_routing"] else query
        question, search_history = asked, history
        resumed = None
        if feats["clarify"]:
            original, rest = clarify.resume(asked, history)
            if original:
                resumed, search_history = original, rest
                question = topics.fix_typos(original) if feats["topic_routing"] else original
        user_texts = [str(m.get("content", "")) for m in (history or []) if str(m.get("role")).lower() == "user"]
        profile = clarify.build_profile(user_texts + [asked])

        start = time.perf_counter()
        search_question = restore_question(
            question, search_history, generate=self.llm.generate if self.llm else None,
        )
        if feats["clarify"]:
            search_question = clarify.with_profile(search_question, profile)
        timings["context_ms"] = _ms(start)

        start = time.perf_counter()
        intent = get_intent(search_question)
        timings["intent_ms"] = _ms(start)
        # Topic routing: key topics always get their official section (and table).
        routed = (topics.route(search_question, profile.get("category")) if feats["topic_routing"]
                  else {"topics": [], "docs": [], "tables": [], "key_lines": []})
        wanted_file = (doc_links.answer(question, [str(m.get("content", "")) for m in (search_history or [])])
                       if feats["topic_routing"] else None)
        if wanted_file and intent == "GENERAL":
            intent = "ADMISSION"
        if routed["topics"] and intent == "GENERAL" and topics.makes_admissions_question(
                topics.detect(search_question), search_question):
            intent = "ADMISSION"  # "Hello, how much does the accommodation cost?" is an admissions question
        log_intent(request_id, session_id, intent, timings["intent_ms"])
        result = {
            "query": query,
            "intent": intent,
            "answer": None,
            "sources": [],
            "mode": None,
            "timings": timings,
            "refused": False,
            "handoff": smalltalk.asks_for_human(query),
            "features": feats,
            "profile": clarify.describe(profile) if feats["clarify"] else [],
        }
        if resumed:
            result["answered_question"] = resumed
        trace = {
            "search_question": search_question,
            "mode": None,
            "candidates": [],
            "ranked": [],
            "selected": [],
        }
        if routed["topics"]:
            result["topics"] = routed["topics"]
            trace["topics"] = routed["topics"]
        if return_trace:
            result["trace"] = trace

        if intent == "GENERAL":
            prompt = history_block + get_general_response(query)
            log_prompt(request_id, session_id, len(prompt))
            log_prompt_text(request_id, session_id, prompt)

            start = time.perf_counter()
            result["answer"] = get_general_response(search_question)
            log_answer(request_id, session_id, len(result["answer"] or ""), _ms(start))
            log_answer_text(request_id, session_id, result["answer"] or "")

            log_sources(request_id, session_id, [])
            return result

        if self.vectordb is None:
            result["answer"] = "Vector database is not loaded. Please contact the administrator."
            log_answer(request_id, session_id, len(result["answer"]))
            log_answer_text(request_id, session_id, result["answer"])
            log_sources(request_id, session_id, [])
            return result
        mode = os.getenv("RAG_RETRIEVAL_MODE", "baseline") if retrieval_mode is None else retrieval_mode
        trace["mode"] = mode
        result["mode"] = mode
        if mode == "llm_only":
            return self._answer_without_documents(search_question, history_block, result, timings,
                                                  request_id, session_id)
        agentic = mode == "agentic"
        if agentic and self.llm is None:
            raise RuntimeError("Agentic retrieval requires a language model")

        # 1b. "Can I have the complete form?": the download link, no search needed.
        if wanted_file:
            result["answer"] = wanted_file["answer"]
            result["sources"] = [{"source": wanted_file["file"], "heading": wanted_file["title"], "content": "",
                                  "score": None, "download_url": self._build_download_url(wanted_file["file"]),
                                  "type": "document", "date": None}]
            result["document_link"] = wanted_file["file"]
            trace["selected"] = [{"source": wanted_file["file"], "heading": wanted_file["title"],
                                  "text": self._document_text(wanted_file["file"])}]
            log_answer_text(request_id, session_id, result["answer"])
            log_sources(request_id, session_id, result["sources"])
            return result

        # 2. Ask back instead of guessing when the answer depends on a missing detail.
        if feats["clarify"] and not resumed and not clarify.last_was_clarification(history):
            need = clarify.needed(question, profile)
            if need:
                result["answer"] = need["answer"]
                result["clarify"] = {"slot": need["slot"], "question": need["question"], "options": need["options"]}
                log_answer_text(request_id, session_id, result["answer"])
                log_sources(request_id, session_id, [])
                return result

        # 3. A question asked before is answered instantly.
        if feats["answer_cache"]:
            start = time.perf_counter()
            hit = self.cache.get(search_question, mode, feats, embed=self._embed_question())
            if hit:
                timings["cache_ms"] = _ms(start)
                cached = hit["result"]
                result.update({key: cached[key] for key in ("answer", "sources", "fact_check", "conflicts", "outdated", "tables")
                               if key in cached})
                result["cached"] = {"match": hit["match"], "age_s": hit["age_s"], "hits": hit["hits"],
                                    "question": hit["question"].split("\n")[0]}
                if return_trace:
                    trace.update(cached.get("trace") or {})
                    trace["search_question"] = search_question
                log_answer_text(request_id, session_id, result["answer"] or "")
                log_sources(request_id, session_id, result["sources"])
                return result
            timings["cache_ms"] = _ms(start)

        # 4. Broad candidate retrieval: meaning search (+ keywords); staff answers are chunks in the index
        self._ensure_staff_indexed()
        start = time.perf_counter()
        candidate_k = RETRIEVE_K if self.reranker else max(k, TOP_K)
        candidates = retrieve_candidates(
            topics.search_question(search_question, topics.detect(search_question)) if routed["topics"] else search_question,
            k=candidate_k,
            vectordb=self.vectordb,
            embeddings=self.manager.embeddings,
            generate=self.llm.generate if self.llm else None,
            mode="baseline" if agentic else mode,
            keyword_index=self.keyword_index if feats["hybrid_search"] else None,
            timings=timings,
        )
        candidates = self._with_staff(candidates, search_question, feats["staff_answers"])
        retrieve_ms = round(_ms(start) - timings.get("keyword_ms", 0), 1)
        timings["retrieve_ms"] = retrieve_ms
        log_retrieval(
            request_id, session_id, Path(MODEL_NAME).name, len(candidates), retrieve_ms
        )
        log_retrieved_chunks(
            request_id,
            session_id,
            [
                {
                    "source": (d.metadata or {}).get("source", "?"),
                    "heading": (d.metadata or {}).get("heading", ""),
                    "type": (d.metadata or {}).get("type", "text"),
                    "text": d.page_content,
                }
                for d in candidates
            ],
        )

        if return_trace:
            trace["candidates"] = [self._trace_item(d) for d in candidates]

        # 5. Rerank -> [(doc, score 0..1, note)] by relevance, current documents preferred
        start = time.perf_counter()
        ranked = self._rank_candidates(search_question, candidates, profile=profile, features=feats)
        rerank_ms = _ms(start)
        timings["rerank_ms"] = rerank_ms

        best_score = ranked[0][1] if ranked and ranked[0][1] is not None else None
        selected = self._relevant(ranked)
        if routed["docs"]:
            # The pinned official sections go first and are never dropped for a low score.
            selected = [(doc, score, "matched topic" if (doc.metadata or {}).get("pinned") else note)
                        for doc, score, note in self._pin(routed["docs"], selected)]
        abstained = not selected

        log_rerank(
            request_id,
            session_id,
            Path(RERANK_MODEL).name if self.reranker else "(disabled)",
            kept=len(selected),
            best_score=round(best_score, 4) if best_score is not None else None,
            threshold=RELEVANCE_THRESHOLD,
            abstained=abstained,
            rerank_ms=rerank_ms,
        )
        log_reranked_chunks(
            request_id,
            session_id,
            [
                {
                    "source": (d.metadata or {}).get("source", "?"),
                    "heading": (d.metadata or {}).get("heading", ""),
                    "score": round(float(s), 4) if s is not None else None,
                    "passed": s is not None and s >= RELEVANCE_THRESHOLD,
                    "text": d.page_content,
                }
                for d, s, _ in ranked
            ],
        )

        if return_trace:
            trace["ranked"] = [dict(self._trace_item(d, s), adjusted=note) if note else self._trace_item(d, s)
                               for d, s, note in ranked]

        # 6. Contradictions between the selected documents
        # Table rows -> their whole table (rows of one table become one passage)
        expanded = tables.expand([(doc, score) for doc, score, _ in selected])
        selected_docs = [doc for doc, _ in expanded]
        found_conflicts = conflicts.find_conflicts(selected_docs) if feats["conflict_check"] and selected_docs else []

        # 7. Abstain without an LLM call when nothing relevant was found
        if abstained:
            result["refused"] = True
            answer = ABSTAIN_MESSAGE
            log_answer(request_id, session_id, len(answer))
            log_answer_text(request_id, session_id, answer)
        else:
            # The earlier conversation is NOT pasted into the answer prompt: old
            # answers (e.g. fall dates) made the model repeat them after the user
            # switched to spring. Everything needed from the history is already
            # in search_question ("Context for the request: ...").
            prompt = make_prompt(selected_docs, search_question, max_docs=max(TOP_K, len(selected_docs)),
                                 notes=conflicts.prompt_notes(found_conflicts)
                                 + topics.prompt_rules(routed.get("key_lines"), search_question))
            log_prompt(request_id, session_id, len(prompt))
            log_prompt_text(request_id, session_id, prompt)
            start = time.perf_counter()
            answer = self.llm.generate(prompt)
            timings["generate_ms"] = _ms(start)
            log_answer(request_id, session_id, len(answer or ""), timings["generate_ms"])
            log_answer_text(request_id, session_id, answer or "")

        # 8. Agentic refinement / recovery
        selected_pairs = list(expanded)
        if agentic:
            refine_start = time.perf_counter()
            try:
                recovery = focus_answer(
                    search_question,
                    answer,
                    selected_pairs,
                    generate=self.llm.generate,
                    abstain_message=ABSTAIN_MESSAGE,
                )
            except Exception:
                logger.warning("Focused answer refinement failed.", exc_info=True)
                recovery = None
            if recovery is None and is_refusal(answer, ABSTAIN_MESSAGE):
                try:
                    recovery = recover_answer(
                        search_question,
                        selected_pairs,
                        [(doc, score) for doc, score, _ in ranked],
                        vectordb=self.vectordb,
                        limit=TOP_K,
                        generate=self.llm.generate,
                    )
                except Exception:
                    logger.warning(
                        "Agentic recovery failed; returning the initial refusal.",
                        exc_info=True,
                    )
            timings["refine_ms"] = _ms(refine_start)
            trace["refined"] = bool(recovery)
            if recovery:
                answer, selected_pairs = recovery.answer, tables.expand([recovery.source])
                log_answer(request_id, session_id, len(answer or ""))
                log_answer_text(request_id, session_id, answer or "")

        sources = [self._source(doc, score) for doc, score in selected_pairs]

        # "The information was not found... You can take X but not Y [1]": the model
        # did answer; drop the needless refusal sentence in front.
        answer = strip_lead_refusal(answer or "")
        # A plain "The information was not found..." from the model becomes the
        # friendly refusal with the admissions office contacts.
        if is_refusal(answer or "", ABSTAIN_MESSAGE):
            result["refused"] = True
            if answer != ABSTAIN_MESSAGE:
                answer = ABSTAIN_MESSAGE
                sources = []

        # 9. Fact check: every statement against the passages it was written from
        if feats["fact_check"] and not result["refused"] and selected_pairs:
            start = time.perf_counter()
            scorer = getattr(self.reranker, "score_pairs", None)
            checked, report = fact_check.check_answer(
                answer or "", [doc.page_content for doc, _ in selected_pairs], question=search_question,
                scorer=scorer, threshold=FACT_SUPPORT_THRESHOLD, remove_unsupported=FACT_REMOVE_UNSUPPORTED,
            )
            timings["check_ms"] = _ms(start)
            if report["removed"] and not fact_check.has_content(checked):
                # Nothing reliable is left: refuse instead of answering.
                result["refused"] = True
                answer, sources = ABSTAIN_MESSAGE, []
            else:
                answer = checked
            result["fact_check"] = report

        # The model said "not found" although the topic's own rule answers the question.
        if result["refused"] and not abstained and routed.get("key_lines"):
            rules = topics.rescue(routed["key_lines"], search_question)
            if rules:
                result["refused"] = False
                answer = "According to the official documents:\n\n" + "\n".join(f"> {r['text']}" for r in rules)
                sources = [self._source(doc, score) for doc, score in expanded if (doc.metadata or {}).get("pinned")]
                result.pop("fact_check", None)
                routed["key_lines"] = []
        # A topic with an official table never ends in "not found": the table is the answer.
        if routed["tables"] and result["refused"] and not topics.asks_beyond_tables(search_question, routed["tables"]):
            result["refused"] = False
            answer = ("Here are the official figures from the BIT documents. "
                      "If anything is unclear, the admissions office is happy to help.")
            sources = [self._source(doc, score) for doc, score in expanded if (doc.metadata or {}).get("pinned")]
            result.pop("fact_check", None)
        if routed["tables"]:
            result["tables"] = routed["tables"]
        # The official rule lines for the topic that the answer leaves out are quoted under it
        # ("This is a standalone program worth 20 credits...").
        if not result["refused"] and routed.get("key_lines"):
            rules = topics.missing_rules(routed["key_lines"], search_question, answer)
            if rules:
                answer = topics.with_rules(answer, rules)
                result["rules_quoted"] = len(rules)

        if feats["conflict_check"] and not result["refused"]:
            used = [doc for doc, _ in selected_pairs]
            result["conflicts"] = found_conflicts
            result["outdated"] = conflicts.outdated_sources(used)

        staff_ids = [doc.metadata.get("staff_id") for doc, _ in selected_pairs
                     if (doc.metadata or {}).get("type") == "staff" and not result["refused"]]
        if staff_ids:
            try:
                self.staff.mark_used(staff_ids)
            except Exception:
                pass
            result["staff_answer"] = True

        result["answer"] = tidy_answer(answer)
        result["sources"] = sources
        if return_trace:
            trace["selected"] = [self._trace_item(d, s) for d, s in selected_pairs]
        log_sources(request_id, session_id, sources)

        # 10. Keep a good answer for the next time someone asks the same thing.
        if feats["answer_cache"] and not result["refused"] and not result.get("handoff") and answer:
            self.cache.put(search_question, mode, feats, {
                key: result[key] for key in ("answer", "sources", "fact_check", "conflicts", "outdated", "tables") if key in result
            } | ({"trace": {k: trace[k] for k in ("candidates", "ranked", "selected")}} if return_trace else {}),
                embed=self._embed_question())
        return result

    def rebuild_index(self, data_folder: str, use_gpu: bool = False) -> int:
        """
        Rebuilds the vector database from the supported files in data_folder,
        then reloads it in the current instance.
        Returns the number of created chunks.
        """
        from src.build_index import build_vector_store

        # Build the index
        new_db = build_vector_store(folder_path=data_folder, use_gpu=use_gpu)
        if new_db is None:
            raise RuntimeError("Failed to build the index: no data or parsing error")

        # Reload the database in the manager
        self.vectordb = new_db
        self.manager.vectordb = new_db
        self.keyword_index.reset()
        self.knowledge_changed()

        try:
            count = len(new_db.get()['ids'])
        except:
            count = 0

        return count

    def reload_db(self) -> None:
        """Reloads the vector database from the existing folder."""
        self.vectordb = self.manager.load()
        self.keyword_index.reset()
        self.knowledge_changed()
