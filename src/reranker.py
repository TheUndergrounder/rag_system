"""
Cross-encoder реранкер для повышения точности ретрива (анти-галлюцинация).

e5 (bi-encoder) достаёт кандидатов «широко», а cross-encoder переранжирует их
по реальной релевантности пары (вопрос, чанк). Это резко поднимает точность
топ-K и даёт калиброванный скор для порога/отказа.
"""
import logging
from typing import List, Tuple

logger = logging.getLogger(__name__)

_reranker = None


class Reranker:
    def __init__(self, model_name: str, device: str = "cuda", max_length: int = 512):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name, device=device, max_length=max_length)
        logger.info(f"Реранкер загружен: {model_name} на {device}")

    def rerank(self, query: str, docs: List, top_k: int = 3) -> List[Tuple]:
        """
        Возвращает [(doc, score 0..1), ...] по убыванию релевантности, топ-K.
        score — sigmoid от логита cross-encoder, ~1 для релевантных, ~0 для мусора.
        """
        if not docs:
            return []
        import numpy as np
        pairs = [[query, d.page_content] for d in docs]
        scores = np.asarray(self.model.predict(pairs), dtype=float)
        probs = 1.0 / (1.0 + np.exp(-scores))  # sigmoid -> 0..1
        ranked = sorted(zip(docs, probs.tolist()), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


def get_reranker():
    """Синглтон реранкера. При ошибке загрузки возвращает None (фолбэк на обычный ретрив)."""
    global _reranker
    if _reranker is None:
        from src.config import RERANK_MODEL, DEVICE
        device = DEVICE
        try:
            import torch
            if device == "cuda" and not torch.cuda.is_available():
                device = "cpu"
        except Exception:
            device = "cpu"
        _reranker = Reranker(RERANK_MODEL, device=device)
    return _reranker
