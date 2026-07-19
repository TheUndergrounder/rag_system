# main.py
from src.build_index import build_vector_store
from src.search import make_prompt, get_general_response
from src.intent_classifier import get_intent
from src.database import VectorStoreManager
from src.config import DB_DIR, LLM_MODEL_PATH
from src.llm_wrapper import LocalLLM
import os


def main():
    # Загружаем или создаём базу
    manager = VectorStoreManager(use_gpu=False)
    vectordb = manager.load()

    if vectordb is None:
        print("База не найдена. Создаём...")
        vectordb = build_vector_store()
        if vectordb is None:
            return

    # Загружаем LLM
    print("Загрузка LLM...")
    llm = LocalLLM(LLM_MODEL_PATH)

    query = "Процесс оптимизации и балансировки портфеля"
    # query = "Привет, как дела?"  # для теста GENERAL

    # Определяем интент
    intent = get_intent(query)
    print(f"Интент: {intent}")

    if intent == "GENERAL":
        print(get_general_response(query))
        return

    # Поиск
    results = vectordb.similarity_search(query, k=3)
    prompt = make_prompt(results, query)
    print("\n=== ПРОМПТ ===\n", prompt)

    # Генерация ответа
    answer = llm.generate(prompt)
    print("\n=== ОТВЕТ LLM ===\n", answer)


if __name__ == "__main__":
    main()