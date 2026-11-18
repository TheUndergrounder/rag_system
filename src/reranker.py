"""
Cross-encoder reranker for improving retrieval accuracy (anti-hallucination).

The bi-encoder (bge-base-en-v1.5) retrieves candidates "broadly", while the
cross-encoder reranks them by the actual relevance of the (question, chunk)
pair. This improves top-K precision and gives a 0..1 relevance score for the
threshold/refusal. The score is a relevance signal, not the probability that
the final answer is correct.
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

    def score_pairs(self, pairs: List[List[str]]) -> List[float]:
        """0..1 relevance score for each (text, passage) pair."""
        if not pairs:
            return []
        import numpy as np
        scores = np.asarray(self.model.predict(pairs), dtype=float)
        # sentence-transformers already applies a sigmoid for single-output
        # rerankers such as bge-reranker-v2-m3, so the scores are in 0..1.
        # Applying a second sigmoid squeezed every score into 0.50..0.73.
        # Only raw logits (an older or differently configured model) need it.
        if scores.size and (scores.min() < 0.0 or scores.max() > 1.0):
            scores = 1.0 / (1.0 + np.exp(-scores))
        return scores.tolist()

    def rerank(self, query: str, docs: List, top_k: int = 3) -> List[Tuple]:
        """
        Returns [(doc, score 0..1), ...] sorted by descending relevance, top-K.
        score is the sigmoid of the cross-encoder logit, ~1 for relevant, ~0 for junk.
        """
        if not docs:
            return []
        probs = self.score_pairs([[query, d.page_content] for d in docs])
        ranked = sorted(zip(docs, probs), key=lambda x: x[1], reverse=True)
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
