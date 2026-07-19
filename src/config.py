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

LLM_MODEL_PATH = PROJECT_ROOT / "models" / "saiga_llama3_8b"
# Настройки инференса
LLM_DEVICE_MAP = "auto"          # автоматическое распределение по GPU
LLM_MAX_TOKENS = 512             # максимальная длина ответа
LLM_TEMPERATURE = 0.1            # низкая температура для точных ответов
LLM_DO_SAMPLE = False            # детерминированная генерация (жадный поиск)