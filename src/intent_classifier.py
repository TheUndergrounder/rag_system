"""
Модуль для определения интента запроса (GOST или GENERAL).
Использует ML-классификатор, обученный на эмбеддингах.
"""
import joblib

from src.config import INTENT_CLASSIFIER_PATH
from src.embeddings import LocalEmbeddings

_classifier = None
_embedder = None


def init_classifier(embedder: LocalEmbeddings) -> None:
    """
    Инициализирует классификатор с переданным эмбеддером.
    """
    global _classifier, _embedder
    _embedder = embedder

    if not INTENT_CLASSIFIER_PATH.exists():
        raise FileNotFoundError(
            f"Классификатор не найден: {INTENT_CLASSIFIER_PATH}. "
            f"Запустите scripts/train_classifier.py"
        )
    print(f"Загрузка классификатора интентов из {INTENT_CLASSIFIER_PATH}...")
    _classifier = joblib.load(INTENT_CLASSIFIER_PATH)
    print("Классификатор загружен.")


def get_intent(text: str) -> str:
    """
    Определяет интент запроса.
    """
    if not text or not text.strip():
        return "GENERAL"

    if _embedder is None or _classifier is None:
        raise RuntimeError(
            "Классификатор не инициализирован."
        )

    vector = _embedder.encode([text])  # (1, dim)
    prediction = _classifier.predict(vector)[0]  # строка "GOST" или "GENERAL"
    return prediction