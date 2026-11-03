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

# Embedding models
EMBEDDING_MODEL_PATH = Path(os.getenv("EMBEDDING_MODEL_PATH",
                                      str(PROJECT_ROOT / "models" / "bge-base-en-v1.5")))
MODEL_NAME = str(EMBEDDING_MODEL_PATH.resolve())

# LLM
LLM_MODEL_PATH = Path(os.getenv("LLM_MODEL_PATH",
                                str(PROJECT_ROOT / "models" / "Llama-3.2-3B-Instruct")))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", 512))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", 0.1))
LLM_DO_SAMPLE = os.getenv("LLM_DO_SAMPLE", "False").lower() in ("true", "1", "t")

# Classifier
INTENT_CLASSIFIER_PATH = Path(os.getenv("INTENT_CLASSIFIER_PATH",
                                        str(PROJECT_ROOT / "src" / "models" / "intent_classifier.joblib")))

# Common settings
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 300

# Device (CPU/GPU)
DEVICE = os.getenv("DEVICE", "cuda")

# --- Retrieval quality / anti-hallucination ---
# Reranker: broad e5 retrieval -> cross-encoder reranks -> top-K.
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "True").lower() in ("true", "1", "t")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
RETRIEVE_K = int(os.getenv("RETRIEVE_K", 20))   # how many candidates e5 retrieves before reranking
TOP_K = int(os.getenv("TOP_K", 3))              # how many chunks go into the prompt after reranking
# Relevance threshold (reranker sigmoid score 0..1): if the best candidate is below it,
# return an honest refusal WITHOUT calling the LLM (don't let the model make things up from irrelevant context).
# Calibrated on bge-reranker-v2-m3 + this corpus: relevant >=0.6, junk ~0.50.
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", 0.52))
ABSTAIN_MESSAGE = os.getenv(
    "ABSTAIN_MESSAGE",
    "The available admission documents do not contain information to answer this question accurately. "
    "Please rephrase your question or check whether the topic is covered by the loaded documents."
)
