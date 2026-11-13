"""
Business logic for RAG query processing.
Used both in the CLI and in the API.
"""
import logging
import os
from typing import List, Dict, Any, Optional

from src.agentic_rag import focus_answer, is_refusal, recover_answer
from src.database import VectorStoreManager
from src.llm_wrapper import LocalLLM
from src.intent_classifier import get_intent
from src.query_transform import restore_question, retrieve_candidates
from src.query_prompts import resolve_profile
from src.search import make_prompt, get_general_response
from src.config import (
    RERANK_ENABLED, RETRIEVE_K, TOP_K, RELEVANCE_THRESHOLD, ABSTAIN_MESSAGE,
)

logger = logging.getLogger(__name__)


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
        self.query_prompt_profile = resolve_profile(llm_model_path)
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

    def _rank_candidates(self, query, candidates):
        if self.reranker is not None and candidates:
            graph_candidates = {
                doc.id: doc for doc in candidates if "graph_original_text" in doc.metadata
            }
            ranking_candidates = [
                doc.model_copy(update={"page_content": doc.metadata["graph_original_text"]})
                if "graph_original_text" in doc.metadata else doc
                for doc in candidates
            ]
            ranked = self.reranker.rerank(query, ranking_candidates, top_k=TOP_K)
            return [(graph_candidates.get(doc.id, doc), score) for doc, score in ranked]
        return [(doc, None) for doc in candidates[:TOP_K]]

    @staticmethod
    def _relevant(ranked):
        if ranked and ranked[0][1] is not None:
            return [(doc, score) for doc, score in ranked if score >= RELEVANCE_THRESHOLD]
        return ranked

    def process(
        self,
        query: str,
        k: int = 3,
        history: Optional[List[dict]] = None,
        *,
        retrieval_mode: str | None = None,
    ) -> Dict[str, Any]:
        """
        Main query processing method.
        Returns a dict with the answer and sources.
        """
        history_block = self._format_history(history)
        search_question = restore_question(
            query, history, generate=self.llm.generate if self.llm else None,
        )

        intent = get_intent(search_question)
        result = {
            "query": query,
            "intent": intent,
            "answer": None,
            "sources": []
        }

        if intent == "GENERAL":
            result["answer"] = get_general_response(search_question)
            return result

        if self.vectordb is None:
            result["answer"] = "Vector database is not loaded. Please contact the administrator."
            return result

        mode = os.getenv("RAG_RETRIEVAL_MODE", "baseline") if retrieval_mode is None else retrieval_mode
        agentic = mode == "agentic"
        if agentic and self.llm is None:
            raise RuntimeError("Agentic retrieval requires a language model")
        candidate_k = RETRIEVE_K if self.reranker else max(k, TOP_K)
        candidates = retrieve_candidates(
            search_question,
            k=candidate_k,
            vectordb=self.vectordb,
            embeddings=self.manager.embeddings,
            generate=self.llm.generate if self.llm else None,
            mode="baseline" if agentic else mode,
            prompt_profile=self.query_prompt_profile,
        )
        ranked = self._rank_candidates(search_question, candidates)
        selected = self._relevant(ranked)
        if not selected:
            answer = ABSTAIN_MESSAGE
        else:
            prompt = history_block + make_prompt([doc for doc, _ in selected], search_question)
            answer = self.llm.generate(prompt)

        if agentic:
            try:
                recovery = focus_answer(
                    search_question, answer, selected, generate=self.llm.generate, abstain_message=ABSTAIN_MESSAGE,
                )
            except Exception:
                logger.warning("Focused answer refinement failed.", exc_info=True)
                recovery = None
            if recovery is None and is_refusal(answer, ABSTAIN_MESSAGE):
                try:
                    recovery = recover_answer(
                        search_question, selected, ranked, vectordb=self.vectordb, limit=TOP_K,
                        generate=self.llm.generate,
                    )
                except Exception:
                    logger.warning("Agentic recovery failed; returning the initial refusal.", exc_info=True)
            if recovery:
                answer, selected = recovery.answer, [recovery.source]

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
