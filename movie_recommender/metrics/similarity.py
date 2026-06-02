"""Similarity metrics for computing distances between feature vectors."""

from __future__ import annotations

import numpy as np

from movie_recommender.exceptions import DimensionMismatchError, ZeroVectorError


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors.

    Cosine similarity is the cosine of the angle between two vectors,
    computed as dot(a, b) / (norm(a) * norm(b)).

    Args:
        a: First vector (1D NumPy array).
        b: Second vector (1D NumPy array).

    Returns:
        A float in the range [-1.0, 1.0] representing the similarity.

    Raises:
        DimensionMismatchError: If *a* and *b* have different lengths.
        ZeroVectorError: If either *a* or *b* is a zero vector.
    """
    if len(a) != len(b):
        raise DimensionMismatchError(len(a), len(b))

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0.0 or norm_b == 0.0:
        raise ZeroVectorError

    return float(np.dot(a, b) / (norm_a * norm_b))


def pearson_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Pearson correlation coefficient between two vectors.

    The Pearson correlation measures linear correlation between two vectors,
    computed by subtracting the mean from each vector then computing cosine
    similarity on the centered vectors.

    Args:
        a: First vector (1D NumPy array).
        b: Second vector (1D NumPy array).

    Returns:
        A float in the range [-1.0, 1.0] representing the correlation.

    Raises:
        DimensionMismatchError: If *a* and *b* have different lengths.
    """
    if len(a) != len(b):
        raise DimensionMismatchError(len(a), len(b))

    if len(a) == 0:
        return 0.0

    a_centered = a - np.mean(a)
    b_centered = b - np.mean(b)

    norm_a = np.linalg.norm(a_centered)
    norm_b = np.linalg.norm(b_centered)

    # Handle constant vectors (zero variance)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return float(np.dot(a_centered, b_centered) / (norm_a * norm_b))


def top_k_similar(
    query: np.ndarray,
    corpus: np.ndarray,
    k: int,
) -> list[tuple[int, float]]:
    """Find the top-K most similar items from a corpus relative to a query.

    Similarity is measured using cosine similarity. Results are sorted in
    descending order of similarity score.

    Args:
        query: Query vector (1D NumPy array of shape (d,)).
        corpus: Corpus of vectors (2D NumPy array of shape (n, d)).
                Each row is a feature vector.
        k: Number of top results to return.

    Returns:
        A list of (index, similarity) tuples, sorted descending by similarity.
        The list has at most min(k, n) elements.

    Raises:
        DimensionMismatchError: If query and corpus vectors have different
                                 feature dimensions.
        ZeroVectorError: If the query is a zero vector.
    """
    if corpus.ndim != 2:
        msg = f"corpus must be 2D, got shape {corpus.shape}"
        raise ValueError(msg)

    if len(query) != corpus.shape[1]:
        raise DimensionMismatchError(len(query), corpus.shape[1])

    norm_query = np.linalg.norm(query)
    if norm_query == 0.0:
        raise ZeroVectorError

    # Compute cosine similarity for all corpus vectors at once
    norms_corpus = np.linalg.norm(corpus, axis=1)
    # Avoid division by zero for any corpus vectors that are zero
    with np.errstate(divide="ignore", invalid="ignore"):
        similarities = np.dot(corpus, query) / (norms_corpus * norm_query)
    # Replace NaN (from 0/0) with 0.0
    similarities = np.nan_to_num(similarities, nan=0.0)

    # Get indices of top k in descending order
    top_indices = np.argsort(similarities)[::-1][:k]

    return [(int(idx), float(similarities[idx])) for idx in top_indices]
