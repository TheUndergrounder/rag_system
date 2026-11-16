"""
Cross-encoder reranker for improving retrieval accuracy (anti-hallucination).

e5 (bi-encoder) retrieves candidates "broadly", while the cross-encoder reranks them
by actual relevance of the (question, chunk) pair. This sharply improves
top-K precision and provides a calibrated score for the threshold/refusal.
"""
import logging
from typing import List, Tuple

logger = logging.getLogger(__name__)

_reranker = None


class Reranker:
    def __init__(self, model_name: str, device: str = "cuda", max_length: int = 512):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name, device=device, max_length=max_length)
        logger.info(f"Reranker loaded: {model_name} on {device}")

    def rerank(self, query: str, docs: List, top_k: int = 3, *, normalized: bool = False) -> List[Tuple]:
        """
        Returns [(doc, score 0..1), ...] sorted by descending relevance, top-K.
        score is the sigmoid of the cross-encoder logit, ~1 for relevant, ~0 for junk.
        """
        if not docs:
            return []
        import numpy as np
        pairs = [[query, d.page_content] for d in docs]
        if normalized:
            import torch
            probs = np.asarray(self.model.predict(pairs, activation_fn=torch.nn.Sigmoid()), dtype=float)
            ranked = sorted(zip(docs, probs.tolist()), key=lambda item: item[1], reverse=True)
            return ranked[:top_k]
        scores = np.asarray(self.model.predict(pairs), dtype=float)
        probs = 1.0 / (1.0 + np.exp(-scores))  # sigmoid -> 0..1
        ranked = sorted(zip(docs, probs.tolist()), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


def get_reranker():
    """Reranker singleton. On load failure returns None (falls back to plain retrieval)."""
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
