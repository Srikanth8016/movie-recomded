"""DataLoader: parses MovieLens CSV files into structured data models."""

from __future__ import annotations

import os

import pandas as pd
import scipy.sparse

from movie_recommender.data.models import MovieMetadata, UserItemMatrix
from movie_recommender.exceptions import DataLoadError, ValidationError

_MOVIES_FILE = "movies.csv"
_RATINGS_FILE = "ratings.csv"

_RATING_MIN = 1.0
_RATING_MAX = 5.0


class DataLoader:
    """Loads and preprocesses the MovieLens dataset from a directory."""

    def load(self, data_dir: str) -> tuple[list[MovieMetadata], pd.DataFrame]:
        """Parse movies.csv and ratings.csv from *data_dir*.

        Args:
            data_dir: Path to the directory containing MovieLens CSV files.

        Returns:
            A tuple of (movies, ratings_df) where movies is a list of
            MovieMetadata objects and ratings_df is the raw ratings DataFrame.

        Raises:
            DataLoadError: If a required file is missing or cannot be parsed.
            ValidationError: If any rating value is outside [1.0, 5.0].
        """
        movies_path = os.path.join(data_dir, _MOVIES_FILE)
        ratings_path = os.path.join(data_dir, _RATINGS_FILE)

        movies_df = self._read_csv(movies_path, _MOVIES_FILE)
        ratings_df = self._read_csv(ratings_path, _RATINGS_FILE)

        movies = self._parse_movies(movies_df)
        self._validate_ratings(ratings_df)

        return movies, ratings_df

    def build_user_item_matrix(
        self,
        ratings: pd.DataFrame,
        movie_id_to_title: dict[int, str] | None = None,
    ) -> UserItemMatrix:
        """Construct a sparse User-Item Matrix from a ratings DataFrame.

        The matrix has shape (n_unique_users, n_unique_movies).  Rows map to
        users in the order they first appear after sorting by userId; columns
        map to movies in the order they first appear after sorting by movieId.

        Args:
            ratings: DataFrame with at least columns ``userId``, ``movieId``,
                     and ``rating``.
            movie_id_to_title: Optional mapping from movieId to title string.
                               If omitted, titles default to str(movie_id).

        Returns:
            A populated UserItemMatrix instance.
        """
        user_ids: list[int] = sorted(ratings["userId"].unique().tolist())
        movie_ids: list[int] = sorted(ratings["movieId"].unique().tolist())

        user_index = {uid: i for i, uid in enumerate(user_ids)}
        movie_index = {mid: j for j, mid in enumerate(movie_ids)}

        rows = ratings["userId"].map(user_index).tolist()
        cols = ratings["movieId"].map(movie_index).tolist()
        data = ratings["rating"].tolist()

        sparse_matrix = scipy.sparse.csr_matrix(
            (data, (rows, cols)),
            shape=(len(user_ids), len(movie_ids)),
        )

        if movie_id_to_title is None:
            movie_id_to_title = {mid: str(mid) for mid in movie_ids}

        return UserItemMatrix(
            matrix=sparse_matrix,
            user_ids=user_ids,
            movie_ids=movie_ids,
            movie_id_to_title=movie_id_to_title,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _read_csv(self, path: str, filename: str) -> pd.DataFrame:
        """Read a CSV file, raising DataLoadError on any failure."""
        if not os.path.exists(path):
            raise DataLoadError(filename, "file not found")
        try:
            return pd.read_csv(path)
        except Exception as exc:  # noqa: BLE001
            raise DataLoadError(filename, str(exc)) from exc

    def _parse_movies(self, df: pd.DataFrame) -> list[MovieMetadata]:
        """Convert the movies DataFrame into a list of MovieMetadata objects."""
        required = {"movieId", "title", "genres"}
        missing = required - set(df.columns)
        if missing:
            raise DataLoadError(
                _MOVIES_FILE,
                f"missing required columns: {sorted(missing)}",
            )

        movies: list[MovieMetadata] = []
        for row in df.itertuples(index=False):
            raw_genres: str = str(row.genres) if pd.notna(row.genres) else ""
            genres = (
                [g.strip() for g in raw_genres.split("|") if g.strip()]
                if raw_genres not in ("", "(no genres listed)")
                else []
            )
            movies.append(
                MovieMetadata(
                    movie_id=int(row.movieId),
                    title=str(row.title).strip(),
                    genres=genres,
                )
            )
        return movies

    def _validate_ratings(self, df: pd.DataFrame) -> None:
        """Raise ValidationError if any rating is outside [1.0, 5.0]."""
        required = {"userId", "movieId", "rating"}
        missing = required - set(df.columns)
        if missing:
            raise DataLoadError(
                _RATINGS_FILE,
                f"missing required columns: {sorted(missing)}",
            )

        invalid = df.loc[
            (df["rating"] < _RATING_MIN) | (df["rating"] > _RATING_MAX),
            "rating",
        ]
        if not invalid.empty:
            offending = invalid.iloc[0]
            raise ValidationError(
                f"Rating value {offending} is outside the valid range "
                f"[{_RATING_MIN}, {_RATING_MAX}]"
            )
