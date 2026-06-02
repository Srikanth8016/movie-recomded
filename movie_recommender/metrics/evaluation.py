"""Evaluation metrics for measuring recommendation quality."""

from __future__ import annotations

from typing import Any

import math

from movie_recommender.exceptions import DimensionMismatchError


def rmse(predicted: list[float], actual: list[float]) -> float:
    """Compute Root Mean Square Error between predicted and actual ratings.

    RMSE = sqrt( mean( (predicted_i - actual_i)^2 ) )

    Args:
        predicted: List of predicted rating values.
        actual: List of actual (ground-truth) rating values.

    Returns:
        A non-negative float representing the RMSE. Returns 0.0 when
        *predicted* and *actual* are identical.

    Raises:
        DimensionMismatchError: If *predicted* and *actual* have different
                                 lengths.
    """
    if len(predicted) != len(actual):
        raise DimensionMismatchError(len(predicted), len(actual))

    if len(predicted) == 0:
        return 0.0

    total = sum((p - a) ** 2 for p, a in zip(predicted, actual))
    return math.sqrt(total / len(predicted))


def precision_at_k(
    recommended: list[Any],
    relevant: set[Any],
    k: int,
) -> float:
    """Compute Precision@K for a ranked recommendation list.

    Precision@K = (number of relevant items in top-K recommendations) / K

    Args:
        recommended: Ordered list of recommended item identifiers.
        relevant: Set of item identifiers that are considered relevant.
        k: Number of top recommendations to consider.

    Returns:
        A float in [0.0, 1.0] representing the precision at K.
        Returns 0.0 if *k* is 0 or *recommended* is empty.
    """
    if k <= 0 or not recommended:
        return 0.0

    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / k
