"""
Скрипт для обучения классификатора интентов на основе эмбеддингов.
Сохраняет модель в src/models/intent_classifier.joblib
"""
import sys
import os
import json
import joblib
import numpy as np
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import TRAINING_DATA_DIR, INTENT_CLASSIFIER_PATH, MODEL_NAME
from src.database import LocalEmbeddings
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


def load_data(json_path):
    """Загружает данные из JSON."""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    texts = [item['text'] for item in data]
    labels = [item['label'] for item in data]
    return texts, labels


def main():
    print("=== Обучение классификатора интентов ===")

    data_file = TRAINING_DATA_DIR / "queries.json"
    if not data_file.exists():
        print(f"Файл данных не найден: {data_file}")
        return

    texts, labels = load_data(data_file)
    print(f"Загружено {len(texts)} примеров")

    # Инициализация эмбеддера (используем ту же модель, что в поиске)
    print(f"Загрузка модели эмбеддингов из {MODEL_NAME}...")
    embedder = LocalEmbeddings(MODEL_NAME, device="cpu")

    # Генерация эмбеддингов
    print("Генерация эмбеддингов")
    X = embedder.encode(texts)  # numpy array (n_samples, dim)
    y = np.array(labels)

    # Разделение на train/val (20% validation)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Обучение логистической регрессии
    print("Обучение классификатора...")
    clf = LogisticRegression(
        max_iter=1000,
        class_weight='balanced',
        random_state=42
    )
    clf.fit(X_train, y_train)

    # Оценка на валидации
    y_pred = clf.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    print(f"Точность на валидации: {acc:.4f}")
    print("\nОтчёт по классам:\n", classification_report(y_val, y_pred))

    # Сохранение модели
    INTENT_CLASSIFIER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, INTENT_CLASSIFIER_PATH)
    print(f"Модель сохранена в {INTENT_CLASSIFIER_PATH}")


if __name__ == "__main__":
    main()