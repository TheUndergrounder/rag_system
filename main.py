"""
Ask the RAG assistant one question from the command line (no Redis, no web UI).

Usage:
    python main.py "How much is the application fee for an undergraduate degree?"
    python main.py --mode graph "When is the spring exchange application period?"
"""
import argparse
import logging
import sys

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Ask the RAG admission assistant one question.")
    parser.add_argument("question", nargs="?", default="What is the 2026 application deadline for a BIT undergraduate degree?")
    parser.add_argument("--mode", choices=["baseline", "rewrite", "hyde", "agentic", "graph"],
                        help="retrieval mode (default: RAG_RETRIEVAL_MODE or baseline)")
    args = parser.parse_args()

    from src.build_index import build_vector_store
    from src.config import DEVICE, LLM_MODEL_PATH
    from src.embedding_manager import get_embedder
    from src.intent_classifier import init_classifier
    from src.rag_processor import RAGProcessor

    try:
        embedder = get_embedder(device=DEVICE)
        init_classifier(embedder)
        processor = RAGProcessor(embedder=embedder, llm_model_path=LLM_MODEL_PATH)
        if processor.vectordb is None:
            logger.info("Index not found. Building it...")
            processor.vectordb = build_vector_store()
            processor.manager.vectordb = processor.vectordb
            if processor.vectordb is None:
                logger.error("Failed to build the index.")
                sys.exit(1)

        result = processor.process(args.question, retrieval_mode=args.mode)
    except Exception:
        logger.exception("Critical error in main")
        sys.exit(1)

    print("\nQuestion:", args.question)
    print("Intent:  ", result["intent"])
    print("\nAnswer:\n" + (result["answer"] or ""))
    if result["sources"]:
        print("\nSources:")
        for number, source in enumerate(result["sources"], 1):
            print(f"  [{number}] {source['source']} | {source['heading']} (score {source['score']})")


if __name__ == "__main__":
    main()
