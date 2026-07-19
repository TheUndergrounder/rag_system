# main.py
import sys
import logging
from pathlib import Path

# Настройка логирования
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

from src.build_index import build_vector_store
from src.search import make_prompt, get_general_response
from src.intent_classifier import init_classifier, get_intent
from src.database import VectorStoreManager
from src.config import DEVICE
from src.llm_wrapper import LocalLLM
from src.embedding_manager import get_embedder


def main():
    try:
        # 1. Создаём единый эмбеддер
        embedder = get_embedder(device=DEVICE)

        # 2. Инициализируем классификатор с этим эмбеддером
        init_classifier(embedder)

        # 3. Загружаем или создаём базу
        manager = VectorStoreManager(embedder=embedder)
        vectordb = manager.load()

        if vectordb is None:
            logger.info("База не найдена. Создаём...")
            vectordb = build_vector_store()
            if vectordb is None:
                logger.error("Не удалось создать базу.")
                return

        # 4. Загружаем LLM
        #from src.config import LLM_MODEL_PATH
        #logger.info("Загрузка LLM...")
        #llm = LocalLLM(LLM_MODEL_PATH)

        # 5. Запрос (для примера)
        query = "Процесс оптимизации и балансировки портфеля"
        # query = "Привет, как дела?"  # для теста GENERAL

        # Определяем интент
        intent = get_intent(query)
        logger.info(f"Интент: {intent}")

        if intent == "GENERAL":
            print(get_general_response(query))
            return

        # Поиск
        results = vectordb.similarity_search(query, k=3)
        prompt = make_prompt(results, query)
        print("\n=== ПРОМПТ ===\n", prompt)

        # Генерация ответа
        #answer = llm.generate(prompt)
        #print("\n=== ОТВЕТ LLM ===\n", answer)

    except Exception as e:
        logger.exception("Критическая ошибка в main")
        sys.exit(1)


if __name__ == "__main__":
    main()