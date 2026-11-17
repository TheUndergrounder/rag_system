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
# Index subfolders of DATA_DIR too (e.g. data/bit). Off by default: the
# question benchmarks and the knowledge graph cover only the files directly in data/.
INDEX_SUBDIRS = os.getenv("INDEX_SUBDIRS", "False").lower() in ("true", "1", "t")
# File types the parser can read (used by indexing and by the upload endpoint).
SUPPORTED_EXTENSIONS = (".docx", ".md", ".txt", ".pdf")

# Embedding model
EMBEDDING_MODEL_PATH = Path(os.getenv(
    "EMBEDDING_MODEL_PATH",
    str(PROJECT_ROOT / "models" / "bge-base-en-v1.5")
))
MODEL_NAME = str(EMBEDDING_MODEL_PATH.resolve())

# LLM (GGUF)
LLM_MODEL_PATH = Path(os.getenv(
    "LLM_MODEL_PATH",
    str(PROJECT_ROOT / "models" / "qwen2.5-3b-instruct-q4_k_m.gguf")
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
# Minimum reranker score (0..1) a passage needs to be used. 0.08 is the value
# from the development runs. It equals the old default of 0.52, which was
# applied to scores that had been passed through a sigmoid twice
# (sigmoid(0.08) = 0.52). Change any RELEVANCE_THRESHOLD=0.52 in your .env to 0.08.
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", 0.08))
from src.smalltalk import CONTACTS  # noqa: E402  (official contacts from the documents)

ABSTAIN_MESSAGE = os.getenv(
    "ABSTAIN_MESSAGE",
    "I'm sorry, I couldn't find this in the official BIT admission documents, so I'd rather not guess. "
    "The admissions team can answer it for you:\n\n" + CONTACTS +
    "\n\nYou can also try asking in a different way."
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
# --- Improvements (each can be switched off for comparisons) ---
def _flag(name: str, default: str = "True") -> bool:
    return os.getenv(name, default).lower() in ("true", "1", "t", "yes")


# Default state of each improvement; a request can override them ("features").
FEATURES = {
    "hybrid_search": _flag("HYBRID_SEARCH"),      # keyword (BM25) + meaning search
    "staff_answers": _flag("STAFF_ANSWERS"),      # verified answers from the study department
    "clarify": _flag("CLARIFY"),                  # ask back when the question depends on the applicant
    "conflict_check": _flag("CONFLICT_CHECK"),    # prefer current documents, spot contradictions
    "fact_check": _flag("FACT_CHECK"),            # check every statement of the answer
    "answer_cache": _flag("ANSWER_CACHE"),        # instant answers for repeated questions
    "topic_routing": _flag("TOPIC_ROUTING"),      # key topics (accommodation, fees...) always get their official section and table
}
FEATURE_NAMES = tuple(FEATURES)


def resolve_features(overrides: dict | None = None) -> dict:
    """The defaults above with a request's overrides applied (unknown keys ignored)."""
    features = dict(FEATURES)
    for key, value in (overrides or {}).items():
        if key in features and value is not None:
            features[key] = bool(value)
    return features


STAFF_ANSWERS_PATH = os.getenv("STAFF_ANSWERS_PATH", str(PROJECT_ROOT / "knowledge" / "staff_answers.json"))
# Statements of an answer whose support score is below this are marked "weak".
FACT_SUPPORT_THRESHOLD = float(os.getenv("FACT_SUPPORT_THRESHOLD", 0.1))
# Remove statements whose numbers appear in none of the sources (otherwise only mark them).
FACT_REMOVE_UNSUPPORTED = _flag("FACT_REMOVE_UNSUPPORTED")
CACHE_MAX_ENTRIES = int(os.getenv("CACHE_MAX_ENTRIES", 300))
CACHE_TTL_HOURS = float(os.getenv("CACHE_TTL_HOURS", 168))
CACHE_SIMILARITY = float(os.getenv("CACHE_SIMILARITY", 0.95))
