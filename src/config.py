import os
from pathlib import Path
from dotenv import load_dotenv

# Загружаем .env из корня проекта
env_path = Path(__file__).parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

PROJECT_ROOT = Path(__file__).parent.parent

# Пути
DATA_DIR = os.getenv("DATA_DIR", str(PROJECT_ROOT / "data"))
DB_DIR = os.getenv("DB_DIR", str(PROJECT_ROOT / "chroma_db"))
DATA_DIR_CLASS = os.getenv("DATA_DIR_CLASS", str(PROJECT_ROOT / "src"))

# Модели эмбеддингов
EMBEDDING_MODEL_PATH = Path(os.getenv("EMBEDDING_MODEL_PATH",
                                      str(PROJECT_ROOT / "models" / "multilingual-e5-base")))
MODEL_NAME = str(EMBEDDING_MODEL_PATH.resolve())

# LLM
LLM_MODEL_PATH = Path(os.getenv("LLM_MODEL_PATH",
                                str(PROJECT_ROOT / "models" / "saiga_llama3_8b")))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", 512))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", 0.1))
LLM_DO_SAMPLE = os.getenv("LLM_DO_SAMPLE", "False").lower() in ("true", "1", "t")

# Классификатор
INTENT_CLASSIFIER_PATH = Path(os.getenv("INTENT_CLASSIFIER_PATH",
                                        str(PROJECT_ROOT / "src" / "models" / "intent_classifier.joblib")))

# Общие настройки
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 300

# Устройство (CPU/GPU)
DEVICE = os.getenv("DEVICE", "cuda")

# --- Ретрив-качество / анти-галлюцинация ---
# Реранкер: широкий ретрив e5 -> cross-encoder переранжирует -> топ-K.
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "True").lower() in ("true", "1", "t")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
RETRIEVE_K = int(os.getenv("RETRIEVE_K", 20))   # сколько кандидатов достаём e5 до реранка
TOP_K = int(os.getenv("TOP_K", 3))              # сколько чанков идёт в промпт после реранка
# Порог релевантности (sigmoid-скор реранкера 0..1): если лучший кандидат ниже —
# честный отказ БЕЗ вызова LLM (не даём модели выдумывать по нерелевантному контексту).
# Откалибровано на bge-reranker-v2-m3 + этот корпус: релевантное ≥0.6, мусор ≈0.50.
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", 0.52))
ABSTAIN_MESSAGE = os.getenv(
    "ABSTAIN_MESSAGE",
    "В доступных ГОСТах нет информации для точного ответа на этот вопрос. "
    "Уточните формулировку или проверьте, покрывается ли тема загруженными стандартами."
)
