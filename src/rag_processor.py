"""
Бизнес-логика RAG-обработки запросов.
Используется как в CLI, так и в API.
"""
import logging
from typing import List, Dict, Any, Optional

from src.database import VectorStoreManager
from src.llm_wrapper import LocalLLM
from src.intent_classifier import get_intent
from src.search import make_prompt, get_general_response
from src.config import (
    RERANK_ENABLED, RETRIEVE_K, TOP_K, RELEVANCE_THRESHOLD, ABSTAIN_MESSAGE,
)

logger = logging.getLogger(__name__)


class RAGProcessor:
    def __init__(self, embedder, llm_model_path, vectordb=None):
        """
        Args:
            embedder: экземпляр LocalEmbeddings
            llm_model_path: путь к LLM модели
            vectordb: загруженная векторная база (если None, будет загружена)
        """
        self.embedder = embedder
        self.llm = LocalLLM(llm_model_path) if llm_model_path else None
        self.manager = VectorStoreManager(embedder=embedder)
        self.vectordb = vectordb or self.manager.load()

        if self.vectordb is None:
            logger.warning("Векторная база не загружена. Сначала создайте индекс.")

        # Реранкер (cross-encoder) — опционально; если не загрузится, работаем без него.
        self.reranker = None
        if RERANK_ENABLED:
            try:
                from src.reranker import get_reranker
                self.reranker = get_reranker()
            except Exception as e:
                logger.warning(f"Реранкер не загрузился, работаю без него: {e}")

    def process(self, query: str, k: int = 3) -> Dict[str, Any]:
        """
        Основной метод обработки запроса.
        Возвращает словарь с ответом и источниками.
        """
        intent = get_intent(query)
        result = {
            "query": query,
            "intent": intent,
            "answer": None,
            "sources": []
        }

        if intent == "GENERAL":
            # Раньше отдавали СЫРОЙ промпт get_general_response(query) без генерации —
            # пользователь видел текст промпта. Теперь прогоняем через модель.
            prompt = get_general_response(query)
            result["answer"] = self.llm.generate(prompt) if self.llm else prompt
            return result

        if self.vectordb is None:
            result["answer"] = "Векторная база не загружена. Обратитесь к администратору."
            return result

        # 1. Широкий ретрив кандидатов e5 (bi-encoder)
        candidates = self.vectordb.similarity_search(query, k=RETRIEVE_K if self.reranker else max(k, TOP_K))

        # 2. Реранк cross-encoder'ом -> [(doc, score 0..1)] по релевантности
        if self.reranker is not None and candidates:
            ranked = self.reranker.rerank(query, candidates, top_k=TOP_K)
        else:
            # фолбэк без реранкера: берём топ e5 как есть, скор неизвестен (None)
            ranked = [(d, None) for d in candidates[:TOP_K]]

        best_score = ranked[0][1] if ranked and ranked[0][1] is not None else None

        # 3. Порог релевантности: если даже лучший кандидат нерелевантен —
        #    честный отказ БЕЗ вызова LLM (модель не выдумывает по мусорному контексту).
        if best_score is not None and best_score < RELEVANCE_THRESHOLD:
            result["answer"] = ABSTAIN_MESSAGE
            result["sources"] = []
            return result

        # 4. В промпт — только релевантные чанки (выше порога), минимум один лучший.
        if best_score is not None:
            selected = [(d, s) for d, s in ranked if s >= RELEVANCE_THRESHOLD] or [ranked[0]]
        else:
            selected = ranked

        docs = [d for d, _ in selected]
        prompt = make_prompt(docs, query)
        answer = self.llm.generate(prompt)

        sources = []
        for doc, score in selected:
            sources.append({
                "source": doc.metadata.get("source", "unknown"),
                "heading": doc.metadata.get("heading", ""),
                "content": doc.page_content[:500],
                "score": round(score, 4) if score is not None else None,
            })

        result["answer"] = answer
        result["sources"] = sources
        return result

    def rebuild_index(self, data_folder: str, use_gpu: bool = False) -> int:
        """
        Перестраивает векторную базу из всех .docx файлов в data_folder,
        затем перезагружает её в текущем экземпляре.
        Возвращает количество созданных чанков.
        """
        from src.build_index import build_vector_store

        # Строим индекс
        new_db = build_vector_store(folder_path=data_folder, use_gpu=use_gpu)
        if new_db is None:
            raise RuntimeError("Не удалось построить индекс: нет данных или ошибка парсинга")

        # Перезагружаем базу в менеджере
        self.vectordb = new_db
        self.manager.vectordb = new_db

        try:
            count = len(new_db.get()['ids'])
        except:
            count = 0

        return count

    def reload_db(self) -> None:
        """Перезагружает векторную базу из существующей папки."""
        self.vectordb = self.manager.load()