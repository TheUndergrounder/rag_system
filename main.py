from src.build_index import build_vector_store
from src.search import make_prompt
from src.intent_classifier import get_intent
from src.database import VectorStoreManager
from src.config import DB_DIR
import os


def main():
    manager = VectorStoreManager(use_gpu=False)
    vectordb = manager.load()

    if vectordb is None:
        print("База не найдена. Создаём")
        vectordb = build_vector_store()
        if vectordb is None:
            return

    query = "Процесс оптимизации и балансировки портфеля"
    # query = "Привет, что ты умеешь?"

    intent = get_intent(query)
    print(f"Интент: {intent}")

    if intent == "GENERAL":
        print("Я могу помочь с вопросами по ГОСТам и управлению проектами.")
        return

    results = vectordb.similarity_search(query, k=3)
    final_prompt = make_prompt(results, query)
    print(final_prompt)

if __name__ == "__main__":
    main()