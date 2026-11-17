"""
Module for determining the intent of a query (ADMISSION or GENERAL).
Uses an ML classifier trained on embeddings.
"""
import joblib

from src.config import INTENT_CLASSIFIER_PATH
from src.embeddings import LocalEmbeddings

_classifier = None
_embedder = None


def init_classifier(embedder: LocalEmbeddings) -> None:
    """
    Initializes the classifier with the given embedder.
    """
    global _classifier, _embedder
    _embedder = embedder

    if not INTENT_CLASSIFIER_PATH.exists():
        raise FileNotFoundError(
            f"Classifier not found: {INTENT_CLASSIFIER_PATH}. "
            f"Run scripts/train_classifier.py"
        )
    print(f"Loading intent classifier from {INTENT_CLASSIFIER_PATH}...")
    _classifier = joblib.load(INTENT_CLASSIFIER_PATH)
    print("Classifier loaded.")


def get_intent(text: str) -> str:
    """
    Determines the intent of the query.
    """
    if not text or not text.strip():
        return "GENERAL"

    if _embedder is None or _classifier is None:
        raise RuntimeError(
            "Classifier is not initialized."
        )

    vector = _embedder.encode([text])  # (1, dim)
    prediction = _classifier.predict(vector)[0]  # string "ADMISSION" or "GENERAL"
    return prediction
