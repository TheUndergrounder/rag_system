import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent

DB_DIR = str(PROJECT_ROOT / "chroma_db")
DATA_DIR = str(PROJECT_ROOT / "data")

LOCAL_MODEL_PATH = PROJECT_ROOT / "models" / "multilingual-e5-base"
MODEL_NAME = str(LOCAL_MODEL_PATH.resolve()).replace('\\', '/')

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 300

INTENT_CLASSIFIER_PATH = PROJECT_ROOT / "src" / "models" / "intent_classifier.joblib"
TRAINING_DATA_DIR = PROJECT_ROOT / "src" / "training_data" / "raw"