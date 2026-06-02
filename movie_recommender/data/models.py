"""Core data model dataclasses for the Movie Recommender system."""

from __future__ import annotations

from dataclasses import dataclass, field

import scipy.sparse


@dataclass
class MovieMetadata:
    """Represents a single movie's metadata from the MovieLens dataset.

    Attributes:
        movie_id: Unique integer identifier for the movie.
        title: Human-readable movie title (may include release year).
        genres: List of genre strings (e.g. ["Action", "Comedy"]).
    """

    movie_id: int
    title: str
    genres: list[str] = field(default_factory=list)


@dataclass
class Recommendation:
    """A single ranked recommendation entry returned by a recommender.

    Attributes:
        rank: 1-based position in the recommendation list.
        title: Movie title of the recommended item.
        score: Similarity or predicted rating score for this recommendation.
    """

    rank: int
    title: str
    score: float


@dataclass
class UserItemMatrix:
    """Sparse user-item rating matrix with index mappings.

    Attributes:
        matrix: Sparse CSR matrix of shape (n_users, n_movies).
                Non-zero entries are ratings in [1.0, 5.0].
        user_ids: Ordered list of user IDs corresponding to matrix rows.
        movie_ids: Ordered list of movie IDs corresponding to matrix columns.
        movie_id_to_title: Mapping from movie_id to movie title string.
    """

    matrix: scipy.sparse.csr_matrix
    user_ids: list[int]
    movie_ids: list[int]
    movie_id_to_title: dict[int, str]
