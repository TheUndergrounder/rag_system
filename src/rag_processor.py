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

        # Поиск (без фильтрации)
        docs = self.vectordb.similarity_search(query, k=k)

        # Формируем промпт и генерируем ответ
        prompt = make_prompt(docs, query)
        answer = self.llm.generate(prompt)

        # Собираем источники
        sources = []
        for doc in docs:
            sources.append({
                "source": doc.metadata.get("source", "unknown"),
                "heading": doc.metadata.get("heading", ""),
                "content": doc.page_content[:500]  # ограничим длину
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