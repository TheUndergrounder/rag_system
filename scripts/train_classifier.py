"""
Script for training the intent classifier based on embeddings.
Saves the model to src/models/intent_classifier.joblib
"""
import sys
import os
import json
import joblib
import numpy as np
from pathlib import Path

# Add the project root to the path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import DATA_DIR_CLASS, INTENT_CLASSIFIER_PATH
from src.embedding_manager import get_embedder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


def load_data(json_path):
    """Loads data from JSON."""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    texts = [item['text'] for item in data]
    labels = [item['label'] for item in data]
    return texts, labels


def main():
    print("=== Training the intent classifier ===")

    data_file = Path(DATA_DIR_CLASS) / "training_data" / "raw" / "queries.json"
    if not data_file.exists():
        print(f"Data file not found: {data_file}")
        return

    texts, labels = load_data(data_file)
    print(f"Loaded {len(texts)} examples")

    # Use the shared embedder singleton (loaded once)
    embedder = get_embedder()

    # Generate embeddings
    print("Generating embeddings...")
    X = embedder.encode(texts)  # numpy array (n_samples, dim)
    y = np.array(labels)

    # Split into train/val (20% validation)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train logistic regression
    print("Training the classifier...")
    clf = LogisticRegression(
        max_iter=1000,
        class_weight='balanced',
        random_state=42
    )
    clf.fit(X_train, y_train)

    # Evaluate on validation set
    y_pred = clf.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    print(f"Validation accuracy: {acc:.4f}")
    print("\nClassification report:\n", classification_report(y_val, y_pred))

    # Save the model
    INTENT_CLASSIFIER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, INTENT_CLASSIFIER_PATH)
    print(f"Model saved to {INTENT_CLASSIFIER_PATH}")


if __name__ == "__main__":
    main()
