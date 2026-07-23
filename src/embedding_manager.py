"""
Менеджер единого экземпляра модели эмбеддингов.
"""
import torch
from typing import Optional

from src.config import MODEL_NAME, DEVICE
from src.embeddings import LocalEmbeddings

_embedder: Optional[LocalEmbeddings] = None


def get_embedder(device: Optional[str] = None) -> LocalEmbeddings:
    """
    Возвращает синглтон эмбеддера.
    """
    global _embedder
    if _embedder is None:
        if device is None:
            device = DEVICE
        if device == "cuda" and not torch.cuda.is_available():
            print("CUDA недоступна, переключаемся на CPU")
            device = "cpu"
        print(f"Инициализация эмбеддера на устройстве: {device}")
        _embedder = LocalEmbeddings(MODEL_NAME, device=device)
    return _embedder
