"""Content-based movie recommender using TF-IDF and cosine similarity."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine_similarity

from movie_recommender.data.models import MovieMetadata, Recommendation
from movie_recommender.exceptions import UnknownItemError
from movie_recommender.serialization.model_io import load_model, save_model


class ContentBasedRecommender:
    """Recommends movies similar to a query title using TF-IDF + cosine similarity.

    Workflow:
        1. Call ``fit(movies)`` to build the TF-IDF index from movie metadata.
        2. Call ``recommend(title, n)`` to retrieve the top-N similar movies.
        3. Optionally call ``save(path)`` / ``load(path)`` for persistence.
    """

    def __init__(self) -> None:
        self._vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix: np.ndarray | None = None  # shape (n_movies, n_features)
        self._titles: list[str] = []
        self._title_to_idx: dict[str, int] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, movies: list[MovieMetadata]) -> None:
        """Build the TF-IDF index from movie metadata.

        Each movie is represented by a document that concatenates its title
        tokens and genre labels (pipe-separated genres are split into
        individual tokens).

        Args:
            movies: List of MovieMetadata objects to index.
        """
        self._titles = [m.title for m in movies]
        self._title_to_idx = {m.title: i for i, m in enumerate(movies)}

        documents = [self._build_document(m) for m in movies]

        self._vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1, 2))
        self._tfidf_matrix = self._vectorizer.fit_transform(documents).toarray()

    def recommend(self, title: str, n: int = 10) -> list[Recommendation]:
        """Return the top-N movies most similar to *title*.

        Args:
            title: Title of the query movie (must exist in the fitted dataset).
            n: Number of recommendations to return.

        Returns:
            List of Recommendation objects sorted by similarity score
            descending (query movie excluded).

        Raises:
            UnknownItemError: If *title* is not present in the fitted dataset.
            RuntimeError: If ``fit`` has not been called yet.
        """
        self._ensure_fitted()

        if title not in self._title_to_idx:
            raise UnknownItemError(title)

        query_idx = self._title_to_idx[title]
        query_vec = self._tfidf_matrix[query_idx].reshape(1, -1)

        # Cosine similarity between query and all movies
        scores = sk_cosine_similarity(query_vec, self._tfidf_matrix)[0]

        # Build sorted list excluding the query movie itself
        ranked = sorted(
            (
                (i, float(scores[i]))
                for i in range(len(self._titles))
                if i != query_idx
            ),
            key=lambda x: x[1],
            reverse=True,
        )

        return [
            Recommendation(rank=rank + 1, title=self._titles[idx], score=score)
            for rank, (idx, score) in enumerate(ranked[:n])
        ]

    def save(self, path: str) -> None:
        """Serialize the fitted model to *path* using joblib.

        Args:
            path: Filesystem path where the model will be saved.

        Raises:
            RuntimeError: If ``fit`` has not been called yet.
        """
        self._ensure_fitted()
        state = {
            "vectorizer": self._vectorizer,
            "tfidf_matrix": self._tfidf_matrix,
            "titles": self._titles,
            "title_to_idx": self._title_to_idx,
        }
        save_model(state, path)

    def load(self, path: str) -> None:
        """Deserialize a previously saved model from *path*.

        Args:
            path: Filesystem path of the saved model file.
        """
        state = load_model(path)
        self._vectorizer = state["vectorizer"]
        self._tfidf_matrix = state["tfidf_matrix"]
        self._titles = state["titles"]
        self._title_to_idx = state["title_to_idx"]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_document(self, movie: MovieMetadata) -> str:
        """Create a text document from a movie's title and genres."""
        genre_tokens = " ".join(movie.genres)
        return f"{movie.title} {genre_tokens}".strip()

    def _ensure_fitted(self) -> None:
        if self._tfidf_matrix is None or self._vectorizer is None:
            raise RuntimeError(
                "ContentBasedRecommender has not been fitted. Call fit() first."
            )
