"""
Модуль для определения интента запроса (GOST или GENERAL).
Использует быстрые правила и ML-классификатор.
"""
import re
import joblib
import numpy as np
from pathlib import Path

from src.config import INTENT_CLASSIFIER_PATH, MODEL_NAME
from src.database import LocalEmbeddings

# Глобальные переменные для ленивой загрузки
_embedder = None
_classifier = None


def _load_models():
    """Загружает эмбеддер и классификатор при первом вызове."""
    global _embedder, _classifier
    if _embedder is None:
        print("Загрузка модели эмбеддингов для классификатора...")
        _embedder = LocalEmbeddings(MODEL_NAME, device="cpu")
    if _classifier is None:
        if not INTENT_CLASSIFIER_PATH.exists():
            raise FileNotFoundError(
                f"Классификатор не найден: {INTENT_CLASSIFIER_PATH}. "
                f"Запустите scripts/train_classifier.py"
            )
        print("Загрузка классификатора интентов...")
        _classifier = joblib.load(INTENT_CLASSIFIER_PATH)
    return _embedder, _classifier


def get_intent(text: str) -> str:
    """
    Определяет интент запроса:
    - "GOST"   – запрос связан с ГОСТами, стандартами, управлением проектами
    - "GENERAL" – общий запрос (приветствие, погода и т.п.)
    """
    if not text or not text.strip():
        return "GENERAL"

    embedder, clf = _load_models()
    vector = embedder.encode([text])  # (1, dim)
    prediction = clf.predict(vector)[0]  # строка "GOST" или "GENERAL"
    return prediction