import logging
from llama_cpp import Llama
from src.config import (
    LLM_MODEL_PATH,
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
    LLM_N_CTX,
    LLM_N_THREADS,
    LLM_N_GPU_LAYERS,
)

logger = logging.getLogger(__name__)


class LocalLLM:
    """
    Wrapper around llama-cpp-python for GGUF model inference.
    Defaults to running entirely on CPU (n_gpu_layers=0).
    """

    def __init__(self, model_path: str | None = None):
        path = str(model_path or LLM_MODEL_PATH)
        logger.info(f"Loading GGUF model from: {path}")

        self.llm = Llama(
            model_path=path,
            n_ctx=LLM_N_CTX,
            n_threads=LLM_N_THREADS,
            n_gpu_layers=LLM_N_GPU_LAYERS,
            verbose=False,
        )
        logger.info("GGUF model loaded.")

    def generate(self, prompt: str) -> str:
        """
        Generates a response from a text prompt.
        Uses the chat-completion API so the model correctly interprets roles.
        """
        response = self.llm.create_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful assistant for university admissions. "
                        "Answer in English, concisely and to the point."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=LLM_MAX_TOKENS,
            temperature=LLM_TEMPERATURE,
        )
        return response["choices"][0]["message"]["content"].strip()