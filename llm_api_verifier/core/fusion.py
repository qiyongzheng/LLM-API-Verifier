"""Probability fusion strategies for combining multiple method outputs.

Currently uses a simple WeightedAverageFusion (linear opinion pool)
P(m) = Σ_i  w_i · P_i(m)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Set


def _collect_keys(distributions: List[Dict[str, float]]) -> Set[str]:
    keys: Set[str] = set()
    for d in distributions:
        keys.update(d.keys())
    return keys


def _normalise_weights(weights: Optional[List[float]], n: int) -> List[float]:
    if weights is None:
        return [1.0 / n] * n
    w_sum = sum(weights)
    return [w / w_sum for w in weights]


class FusionStrategy(ABC):
    """Abstract base for probability fusion."""

    @abstractmethod
    def fuse(
        self,
        distributions: List[Dict[str, float]],
        weights: Optional[List[float]] = None,
    ) -> Dict[str, float]:
        """Combine per-method probability distributions into one.

        Args:
            distributions: One dict per method, {model_name: probability}.
            weights: Optional per-method importance weights.

        Returns:
            Fused probability distribution (sums to ≈1).
        """


class WeightedAverageFusion(FusionStrategy):
    """Linear opinion pool: P(m) = Σ_i  w_i · P_i(m)."""

    def fuse(
        self,
        distributions: List[Dict[str, float]],
        weights: Optional[List[float]] = None,
    ) -> Dict[str, float]:
        if not distributions:
            return {}
        w = _normalise_weights(weights, len(distributions))
        all_keys = _collect_keys(distributions)
        return {
            key: sum(wi * d.get(key, 0.0) for wi, d in zip(w, distributions))
            for key in all_keys
        }
