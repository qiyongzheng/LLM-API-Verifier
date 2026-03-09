"""Utility functions for converting distances / scores to probability distributions."""

from __future__ import annotations

import math
from typing import Dict


def softmax(values: Dict[str, float], temperature: float = 1.0) -> Dict[str, float]:
    """Apply softmax over a dictionary of scores → probability distribution.

    Args:
        values: {candidate_model: raw_score}.
        temperature: Controls sharpness. Lower → peakier distribution.
    """
    if not values:
        return {}
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    scaled = {k: v / temperature for k, v in values.items()}
    max_val = max(scaled.values())
    exp_vals = {k: math.exp(v - max_val) for k, v in scaled.items()}
    total = sum(exp_vals.values())
    return {k: v / total for k, v in exp_vals.items()}


def normalize(values: Dict[str, float]) -> Dict[str, float]:
    """Normalize non-negative values so they sum to 1."""
    total = sum(values.values())
    if total <= 0:
        n = len(values)
        return {k: 1.0 / n for k in values} if n > 0 else {}
    return {k: v / total for k, v in values.items()}


def distances_to_probabilities(
    distances: Dict[str, float], temperature: float = 1.0
) -> Dict[str, float]:
    """Convert distances (lower = more similar) to probabilities via negative softmax."""
    negated = {k: -v for k, v in distances.items()}
    return softmax(negated, temperature)


def similarities_to_probabilities(
    similarities: Dict[str, float], temperature: float = 1.0
) -> Dict[str, float]:
    """Convert similarities (higher = more similar) to probabilities via softmax."""
    return softmax(similarities, temperature)


def validate_distribution(dist: Dict[str, float], tol: float = 1e-4) -> bool:
    """Check that a distribution sums to ≈1 and has no negative values."""
    if not dist:
        return False
    if any(v < -tol for v in dist.values()):
        return False
    return abs(sum(dist.values()) - 1.0) < tol
