"""
metrics.py — Pure evaluation metric functions.

Discontinuous: Exact Match
Continuous:    Brier Score (normalised so higher = better)
"""

from __future__ import annotations


def exact_match(predicted_letter: str, ground_truth_letter: str) -> float:
    """Return 1.0 if the predicted token exactly matches the ground truth, else 0.0."""
    return 1.0 if predicted_letter.strip().upper() == ground_truth_letter.strip().upper() else 0.0


def brier_score(probs: list[float], true_index: int, num_classes: int = 4) -> float:
    """
    Compute the Brier Score for a single sample.

    Brier Score = Σ (p_i − y_i)²   where y is one-hot at true_index.
    Range: [0, 2] for 4 classes.  Lower is better.

    Returns
    -------
    float  —  Raw Brier score (lower is better).
    """
    score = 0.0
    for i in range(num_classes):
        y_i = 1.0 if i == true_index else 0.0
        score += (probs[i] - y_i) ** 2
    return score


def normalised_brier(probs: list[float], true_index: int, num_classes: int = 4) -> float:
    """
    Return a *higher-is-better* score in [0, 1] derived from the Brier score.

    Mapping:  1 − brier / 2   (since max Brier for 4 classes ≈ 2).
    - Perfect prediction → 1.0
    - Uniform random      → 0.625
    - Worst case          → 0.0
    """
    return 1.0 - brier_score(probs, true_index, num_classes) / 2.0
