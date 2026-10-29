# main.py
import sys
import logging
from pathlib import Path

# Logging setup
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
        # 1. Create a single shared embedder
        embedder = get_embedder(device=DEVICE)

        # 2. Initialize the classifier with this embedder
        init_classifier(embedder)

        # 3. Load or create the database
        manager = VectorStoreManager(embedder=embedder)
        vectordb = manager.load()

        if vectordb is None:
            logger.info("Database not found. Creating...")
            vectordb = build_vector_store()
            if vectordb is None:
                logger.error("Failed to create the database.")
                return

        # 4. Load the LLM
        from src.config import LLM_MODEL_PATH
        logger.info("Loading LLM...")
        llm = LocalLLM(LLM_MODEL_PATH)

        # 5. Query (for example)
        query = "Portfolio optimization and balancing process"
        # query = "Hi, how are you?"  # to test GENERAL

        # Determine the intent
        intent = get_intent(query)
        logger.info(f"Intent: {intent}")

        if intent == "GENERAL":
            print(get_general_response(query))
            return

        # Search
        results = vectordb.similarity_search(query, k=3)
        prompt = make_prompt(results, query)
        print("\n=== PROMPT ===\n", prompt)

        # Generate the answer
        #answer = llm.generate(prompt)
        #print("\n=== LLM ANSWER ===\n", answer)

    except Exception as e:
        logger.exception("Critical error in main")
        sys.exit(1)


if __name__ == "__main__":
    main()
