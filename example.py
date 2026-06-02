"""Example script: load MovieLens, train both recommenders, print results.

Usage:
    python example.py <path_to_movielens_directory>

The directory must contain movies.csv and ratings.csv in MovieLens format.
Download the small dataset from https://grouplens.org/datasets/movielens/latest/
"""

from __future__ import annotations

import sys

from movie_recommender import (
    CollaborativeFilteringRecommender,
    ContentBasedRecommender,
    DataLoader,
    format_recommendations,
    format_user_item_matrix,
    rmse,
)


def main(data_dir: str) -> None:
    # ── 1. Load data ────────────────────────────────────────────────────
    print(f"Loading MovieLens data from: {data_dir}\n")
    loader = DataLoader()
    movies, ratings_df = loader.load(data_dir)

    movie_id_to_title = {m.movie_id: m.title for m in movies}
    matrix = loader.build_user_item_matrix(ratings_df, movie_id_to_title)

    print(f"Loaded {len(movies)} movies and {len(ratings_df)} ratings.")
    print(f"User-Item Matrix shape: {matrix.matrix.shape}\n")

    # ── 2. Content-based recommender ────────────────────────────────────
    print("=== Content-Based Recommender ===")
    cb = ContentBasedRecommender()
    cb.fit(movies)

    sample_title = movies[0].title
    cb_recs = cb.recommend(sample_title, n=5)
    print(f"Movies similar to '{sample_title}':")
    print(format_recommendations(cb_recs))
    print()

    # ── 3. Collaborative filtering recommender ──────────────────────────
    print("=== Collaborative Filtering Recommender ===")
    cf = CollaborativeFilteringRecommender(n_factors=20)
    cf.fit(matrix)

    sample_user = matrix.user_ids[0]
    cf_recs = cf.recommend(sample_user, n=5)
    print(f"Top recommendations for user {sample_user}:")
    print(format_recommendations(cf_recs))
    print()

    # ── 4. RMSE on a small held-out sample ──────────────────────────────
    print("=== Evaluation (RMSE on first 100 ratings) ===")
    sample = ratings_df.head(100)
    predicted: list[float] = []
    actual: list[float] = []

    dense = matrix.matrix.toarray()
    user_idx_map = {uid: i for i, uid in enumerate(matrix.user_ids)}
    movie_idx_map = {mid: j for j, mid in enumerate(matrix.movie_ids)}

    for row in sample.itertuples(index=False):
        uid = int(row.userId)
        mid = int(row.movieId)
        if uid in user_idx_map and mid in movie_idx_map:
            predicted.append(dense[user_idx_map[uid], movie_idx_map[mid]])
            actual.append(float(row.rating))

    if predicted:
        score = rmse(predicted, actual)
        print(f"RMSE (training data, {len(predicted)} samples): {score:.4f}")
    else:
        print("No overlapping samples found for RMSE calculation.")

    # ── 5. Pretty-print matrix sample ───────────────────────────────────
    print("\n=== User-Item Matrix (first 5 users × 5 movies) ===")
    import dataclasses
    import scipy.sparse

    small_matrix = dataclasses.replace(
        matrix,
        matrix=scipy.sparse.csr_matrix(matrix.matrix.toarray()[:5, :5]),
        user_ids=matrix.user_ids[:5],
        movie_ids=matrix.movie_ids[:5],
    )
    print(format_user_item_matrix(small_matrix, max_movies=5))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python example.py <path_to_movielens_directory>")
        sys.exit(1)
    main(sys.argv[1])
