"""The hardware expert predictor proposed on slide 17.

For every pair of adjacent layers, a table counts how often expert ``i`` chosen at layer N
is followed by expert ``j`` at layer N+1 for the same token. To predict layer N+1, the
rows of the experts actually chosen at layer N are added up and the ``m`` highest
columns are prefetched. Ties go to the expert that is more popular at layer N+1.

In hardware this is a table of ``(L-1) * E * E`` small counters next to the memory
controller. For OLMoE that is 15 * 64 * 64 = 61,440 counters, about 60 KB at 8 bits
each. It needs no retraining of the model, unlike Pre-gated MoE.
"""

from __future__ import annotations

import numpy as np


def one_hot(experts: np.ndarray, num_experts: int) -> np.ndarray:
    """``(tokens, k)`` expert ids -> ``(tokens, num_experts)`` 0/1 matrix."""
    out = np.zeros((experts.shape[0], num_experts), dtype=np.float64)
    np.put_along_axis(out, experts, 1.0, axis=1)
    return out


class TransitionPredictor:
    def __init__(self, num_layers: int, num_experts: int):
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.counts = np.zeros((num_layers - 1, num_experts, num_experts))
        self.popularity = np.zeros((num_layers, num_experts))

    def fit(self, experts: np.ndarray) -> TransitionPredictor:
        """``experts``: ``(tokens, layers, k)`` array from the training part of a trace."""
        hot = [one_hot(experts[:, layer], self.num_experts) for layer in range(self.num_layers)]
        for layer in range(self.num_layers):
            self.popularity[layer] += hot[layer].sum(axis=0)
        for layer in range(self.num_layers - 1):
            self.counts[layer] += hot[layer].T @ hot[layer + 1]
        return self

    def scores(self, layer: int, chosen: np.ndarray) -> np.ndarray:
        """Score every expert at ``layer + 1`` given the experts ``chosen`` at ``layer``."""
        tie_break = self.popularity[layer + 1] / (self.popularity[layer + 1].sum() + 1.0)
        return self.counts[layer][np.asarray(chosen)].sum(axis=0) + 1e-3 * tie_break

    def predict(self, layer: int, chosen: np.ndarray, m: int) -> np.ndarray:
        """The ``m`` experts at ``layer + 1`` most likely to follow ``chosen`` at ``layer``."""
        return np.argsort(-self.scores(layer, chosen), kind="stable")[:m]

    def predict_batch(self, layer: int, chosen: np.ndarray, m: int) -> np.ndarray:
        """Row-wise ``predict`` for ``chosen`` of shape ``(tokens, k)``; returns ``(tokens, m)``."""
        tie_break = self.popularity[layer + 1] / (self.popularity[layer + 1].sum() + 1.0)
        scores = one_hot(chosen, self.num_experts) @ self.counts[layer] + 1e-3 * tie_break
        return np.argsort(-scores, axis=1, kind="stable")[:, :m]

    def usage_probability(self, layer: int, chosen: np.ndarray, top_k: int) -> np.ndarray:
        """Probability that each layer+1 expert is used by at least one token of a batch.

        ``chosen`` is ``(tokens, k)``. Each token's scores are turned into per-expert
        probabilities summing to ``top_k`` (each capped at 1), then combined over tokens
        as ``1 - prod(1 - p)``.
        """
        scores = one_hot(chosen, self.num_experts) @ self.counts[layer]
        totals = scores.sum(axis=1, keepdims=True)
        p = np.where(totals > 0, scores / np.maximum(totals, 1e-12) * top_k, 0.0)
        p = np.clip(p, 0.0, 1.0)
        return 1.0 - np.prod(1.0 - p, axis=0)
