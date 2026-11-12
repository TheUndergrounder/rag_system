"""
Business logic for RAG query processing.
Used both in the CLI and in the API.

Each stage writes one line to the pipeline log (``src.logger_utils``). The
optional ``request_id`` / ``session_id`` arguments are only used to tag those
lines; without them the processor works exactly as before (CLI, scripts,
tests) and the lines are tagged with ``-``.
"""
import logging
import time
from pathlib import Path
from typing import List, Dict, Any, Optional

from src.database import VectorStoreManager
from src.llm_wrapper import LocalLLM
from src.intent_classifier import get_intent
from src.search import make_prompt, get_general_response
from src.config import (
    RERANK_ENABLED, RETRIEVE_K, TOP_K, RELEVANCE_THRESHOLD, ABSTAIN_MESSAGE,
    MODEL_NAME, RERANK_MODEL,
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

    def process(self, query: str, k: int = 3,
                history: Optional[List[dict]] = None,
                request_id: Optional[str] = None,
                session_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Main query processing method.
        Returns a dict with the answer and the source fragments.
        """
        history_block = self._format_history(history)

        start = time.perf_counter()
        intent = get_intent(query)
        log_intent(request_id, session_id, intent, _ms(start))

        result = {
            "query": query,
            "intent": intent,
            "answer": None,
            "sources": [],
        }

        if intent == "GENERAL":
            prompt = history_block + get_general_response(query)
            log_prompt(request_id, session_id, len(prompt))
            log_prompt_text(request_id, session_id, prompt)

            start = time.perf_counter()
            result["answer"] = self.llm.generate(prompt) if self.llm else prompt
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

        # 1. Broad candidate retrieval with the bi-encoder
        start = time.perf_counter()
        pairs = self.vectordb.similarity_search_with_score(
            query, k=RETRIEVE_K if self.reranker else max(k, TOP_K)
        )
        retrieve_ms = _ms(start)
        candidates = [doc for doc, _ in pairs]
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
                    "dist": round(float(score), 4),
                    "text": d.page_content,
                }
                for d, score in pairs
            ],
        )

        # 2. Rerank with the cross-encoder -> [(doc, score 0..1)] by relevance
        start = time.perf_counter()
        if self.reranker is not None and candidates:
            ranked = self.reranker.rerank(query, candidates, top_k=TOP_K)
        else:
            # Fallback without reranker: take the top results as-is, score unknown (None)
            ranked = [(d, None) for d in candidates[:TOP_K]]
        rerank_ms = _ms(start)

        best_score = ranked[0][1] if ranked and ranked[0][1] is not None else None
        abstained = best_score is not None and best_score < RELEVANCE_THRESHOLD

        # 3. Into the prompt - only relevant chunks (above the threshold), at least the best one.
        if best_score is not None:
            selected = [(d, s) for d, s in ranked if s >= RELEVANCE_THRESHOLD] or [ranked[0]]
        else:
            selected = ranked

        log_rerank(
            request_id,
            session_id,
            Path(RERANK_MODEL).name if self.reranker else "(disabled)",
            kept=0 if abstained else len(selected),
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
                for d, s in ranked
            ],
        )

        # 4. Relevance threshold: if even the best candidate is irrelevant -
        #    honest refusal WITHOUT calling the LLM (the model doesn't make things up from junk context).
        if abstained:
            result["answer"] = ABSTAIN_MESSAGE
            log_answer(request_id, session_id, len(ABSTAIN_MESSAGE))
            log_answer_text(request_id, session_id, ABSTAIN_MESSAGE)
            log_sources(request_id, session_id, [])
            return result

        docs = [d for d, _ in selected]
        prompt = history_block + make_prompt(docs, query)
        log_prompt(request_id, session_id, len(prompt))
        log_prompt_text(request_id, session_id, prompt)

        start = time.perf_counter()
        answer = self.llm.generate(prompt)
        log_answer(request_id, session_id, len(answer or ""), _ms(start))
        log_answer_text(request_id, session_id, answer or "")

        sources = []
        for doc, score in selected:
            source_name = doc.metadata.get("source", "unknown")
            sources.append({
                "source": source_name,
                "heading": doc.metadata.get("heading", ""),
                "content": doc.page_content[:500],
                "score": round(score, 4) if score is not None else None,
                "download_url": self._build_download_url(source_name),
            })

        result["answer"] = answer
        result["sources"] = sources
        log_sources(request_id, session_id, sources)
        return result

    def rebuild_index(self, data_folder: str, use_gpu: bool = False) -> int:
        """
        Rebuilds the vector database from all .docx files in data_folder,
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

        try:
            count = len(new_db.get()['ids'])
        except:
            count = 0

        return count

    def reload_db(self) -> None:
        """Reloads the vector database from the existing folder."""
        self.vectordb = self.manager.load()
