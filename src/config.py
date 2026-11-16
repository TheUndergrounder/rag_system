import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from the project root
env_path = Path(__file__).parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

PROJECT_ROOT = Path(__file__).parent.parent

# Paths
DATA_DIR = os.getenv("DATA_DIR", str(PROJECT_ROOT / "data"))
DB_DIR = os.getenv("DB_DIR", str(PROJECT_ROOT / "chroma_db"))
DATA_DIR_CLASS = os.getenv("DATA_DIR_CLASS", str(PROJECT_ROOT / "src"))

# Embedding model
EMBEDDING_MODEL_PATH = Path(os.getenv(
    "EMBEDDING_MODEL_PATH",
    str(PROJECT_ROOT / "models" / "bge-base-en-v1.5")
))
MODEL_NAME = str(EMBEDDING_MODEL_PATH.resolve())

# LLM (GGUF)
LLM_MODEL_PATH = Path(os.getenv(
    "LLM_MODEL_PATH",
    str(PROJECT_ROOT / "models" / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", 512))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", 0.1))

# --- llama-cpp-python parameters ---
# n_ctx: context window size in tokens. 4096 is enough for 3-7 chunks of 1000 chars each.
LLM_N_CTX = int(os.getenv("LLM_N_CTX", 4096))
# n_threads: number of CPU threads. Recommended to set to the number of physical cores.
LLM_N_THREADS = int(os.getenv("LLM_N_THREADS", os.cpu_count() or 4))
# n_gpu_layers: 0 = fully CPU (default for this setup). If GPU becomes available later,
# set to -1 (all layers) or a positive number (how many layers to offload).
LLM_N_GPU_LAYERS = int(os.getenv("LLM_N_GPU_LAYERS", 0))

# Intent classifier
INTENT_CLASSIFIER_PATH = Path(os.getenv(
    "INTENT_CLASSIFIER_PATH",
    str(PROJECT_ROOT / "src" / "models" / "intent_classifier.joblib")
))

# Chunking settings
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 300

# Device for embeddings / reranker (does not affect LLM in llama-cpp-python)
DEVICE = os.getenv("DEVICE", "cpu")

# --- Retrieval / anti-hallucination ---
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "True").lower() in ("true", "1", "t")
# Local path to the reranker (downloaded via scripts/download_models.py)
RERANK_MODEL = os.getenv(
    "RERANK_MODEL",
    str(PROJECT_ROOT / "models" / "bge-reranker-v2-m3")
)
RETRIEVE_K = int(os.getenv("RETRIEVE_K", 20))
TOP_K = int(os.getenv("TOP_K", 3))
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", 0.52))
ABSTAIN_MESSAGE = os.getenv(
    "ABSTAIN_MESSAGE",
    "The available admission documents do not contain information to answer this question accurately. "
    "Please rephrase your question or check whether the topic is covered by the loaded documents."
)

# --- Redis memory ---
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
# Session history expiry in seconds; 0 = no expiry.
REDIS_SESSION_TTL = int(os.getenv("REDIS_SESSION_TTL", 86400))
# Maximum number of turns kept per session.
REDIS_HISTORY_LIMIT = int(os.getenv("REDIS_HISTORY_LIMIT", 20))
# Long-term fact expiry in seconds; 0 = persistent.
REDIS_FACT_TTL = int(os.getenv("REDIS_FACT_TTL", 0))
# Socket connect/read timeout in seconds. Keeps a hung Redis from stalling a
# request: the API degrades to a memory-less answer instead.
REDIS_TIMEOUT = float(os.getenv("REDIS_TIMEOUT", 2.0))
