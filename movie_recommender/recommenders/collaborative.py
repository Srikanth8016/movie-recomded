"""Collaborative filtering recommender using truncated SVD matrix factorization."""

from __future__ import annotations

import numpy as np
import scipy.sparse.linalg

from movie_recommender.data.models import Recommendation, UserItemMatrix
from movie_recommender.exceptions import UnknownUserError
from movie_recommender.serialization.model_io import load_model, save_model


class CollaborativeFilteringRecommender:
    """Recommends movies for a user via SVD-based matrix factorization.

    Workflow:
        1. Call ``fit(matrix)`` to factorize the User-Item Matrix.
        2. Call ``recommend(user_id, n)`` to get top-N predicted movies.
        3. Optionally call ``save(path)`` / ``load(path)`` for persistence.
    """

    def __init__(self, n_factors: int = 50) -> None:
        """
        Args:
            n_factors: Number of latent factors for truncated SVD.
        """
        self._n_factors = n_factors
        self._user_factors: np.ndarray | None = None   # shape (n_users, k)
        self._item_factors: np.ndarray | None = None   # shape (n_movies, k)
        self._user_ids: list[int] = []
        self._movie_ids: list[int] = []
        self._movie_id_to_title: dict[int, str] = {}
        self._user_id_to_idx: dict[int, int] = {}
        # Sparse matrix stored to identify already-rated movies per user
        self._matrix: scipy.sparse.csr_matrix | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, matrix: UserItemMatrix) -> None:
        """Factorize *matrix* into latent user and item factor matrices.

        Uses ``scipy.sparse.linalg.svds`` (truncated SVD).  The number of
        factors is clamped to ``min(n_factors, min(n_users, n_movies) - 1)``
        to satisfy scipy's requirements.

        Args:
            matrix: A populated UserItemMatrix instance.
        """
        self._user_ids = list(matrix.user_ids)
        self._movie_ids = list(matrix.movie_ids)
        self._movie_id_to_title = dict(matrix.movie_id_to_title)
        self._user_id_to_idx = {uid: i for i, uid in enumerate(self._user_ids)}
        self._matrix = matrix.matrix.astype(float)

        n_users, n_movies = self._matrix.shape
        k = min(self._n_factors, min(n_users, n_movies) - 1)
        k = max(k, 1)

        U, sigma, Vt = scipy.sparse.linalg.svds(self._matrix, k=k)

        # Absorb singular values into both factor matrices
        sqrt_sigma = np.sqrt(np.maximum(sigma, 0))
        self._user_factors = U * sqrt_sigma          # (n_users, k)
        self._item_factors = (Vt.T * sqrt_sigma)     # (n_movies, k)

    def recommend(self, user_id: int, n: int = 10) -> list[Recommendation]:
        """Return top-N unrated movie recommendations for *user_id*.

        Predicted ratings are computed as the dot product of the user's
        latent factor vector with all item factor vectors.  Movies the user
        has already rated are excluded from the results.

        Args:
            user_id: ID of the user to generate recommendations for.
            n: Number of recommendations to return.

        Returns:
            List of Recommendation objects sorted by predicted score
            descending, excluding already-rated movies.

        Raises:
            UnknownUserError: If *user_id* was not present in the training data.
            RuntimeError: If ``fit`` has not been called yet.
        """
        self._ensure_fitted()

        if user_id not in self._user_id_to_idx:
            raise UnknownUserError(user_id)

        user_idx = self._user_id_to_idx[user_id]
        user_vec = self._user_factors[user_idx]  # (k,)

        # Predicted ratings for all movies
        predicted = self._item_factors @ user_vec  # (n_movies,)

        # Identify movies this user has already rated (non-zero in sparse row)
        rated_indices = set(self._matrix[user_idx].indices.tolist())

        # Build sorted list excluding already-rated movies
        ranked = sorted(
            (
                (j, float(predicted[j]))
                for j in range(len(self._movie_ids))
                if j not in rated_indices
            ),
            key=lambda x: x[1],
            reverse=True,
        )

        results: list[Recommendation] = []
        for rank, (movie_idx, score) in enumerate(ranked[:n]):
            movie_id = self._movie_ids[movie_idx]
            title = self._movie_id_to_title.get(movie_id, str(movie_id))
            results.append(Recommendation(rank=rank + 1, title=title, score=score))

        return results

    def save(self, path: str) -> None:
        """Serialize the fitted model to *path* using joblib.

        Raises:
            RuntimeError: If ``fit`` has not been called yet.
        """
        self._ensure_fitted()
        state = {
            "n_factors": self._n_factors,
            "user_factors": self._user_factors,
            "item_factors": self._item_factors,
            "user_ids": self._user_ids,
            "movie_ids": self._movie_ids,
            "movie_id_to_title": self._movie_id_to_title,
            "user_id_to_idx": self._user_id_to_idx,
            "matrix": self._matrix,
        }
        save_model(state, path)

    def load(self, path: str) -> None:
        """Deserialize a previously saved model from *path*."""
        state = load_model(path)
        self._n_factors = state["n_factors"]
        self._user_factors = state["user_factors"]
        self._item_factors = state["item_factors"]
        self._user_ids = state["user_ids"]
        self._movie_ids = state["movie_ids"]
        self._movie_id_to_title = state["movie_id_to_title"]
        self._user_id_to_idx = state["user_id_to_idx"]
        self._matrix = state["matrix"]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _ensure_fitted(self) -> None:
        if self._user_factors is None or self._item_factors is None:
            raise RuntimeError(
                "CollaborativeFilteringRecommender has not been fitted. "
                "Call fit() first."
            )
