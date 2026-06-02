# Implementation Plan

- [x] 1. Set up project structure and dependencies



  - Create the `movie_recommender/` package with all sub-packages (`data/`, `metrics/`, `recommenders/`, `serialization/`, `display/`)
  - Create `tests/` directory
  - Create `requirements.txt` with dependencies: `numpy`, `scipy`, `pandas`, `scikit-learn`, `hypothesis`, `pytest`, `joblib`
  - Create `setup.py` or `pyproject.toml` for the package
  - Define all custom exception classes in `movie_recommender/exceptions.py` (`MovieRecommenderError`, `DataLoadError`, `ValidationError`, `UnknownItemError`, `UnknownUserError`, `DimensionMismatchError`, `ZeroVectorError`)
  - _Requirements: 1.3, 2.4, 3.4, 4.3, 4.4, 5.4_








- [ ] 2. Implement data models and DataLoader
  - [ ] 2.1 Define core data model dataclasses in `data/models.py`
    - Implement `MovieMetadata`, `Recommendation`, `UserItemMatrix` dataclasses as specified in the design
    - _Requirements: 1.1, 1.2_
  - [ ] 2.2 Implement `DataLoader` in `data/loader.py`
    - Parse `movies.csv` and `ratings.csv` from a given directory path
    - Validate rating values are in [1.0, 5.0]; raise `ValidationError` on violation
    - Raise `DataLoadError` on missing or malformed files
    - Implement `build_user_item_matrix` to produce a sparse `UserItemMatrix`
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5_
  - [ ]* 2.3 Write property test for User-Item Matrix shape invariant
    - **Property 1: User-Item Matrix shape invariant**
    - **Validates: Requirements 1.2**
    - Use Hypothesis to generate random rating DataFrames and verify matrix shape equals (unique_users, unique_movies)
  - [ ]* 2.4 Write property test for rating value bounds
    - **Property 2: Rating value bounds**




    - **Validates: Requirements 1.5**
    - Use Hypothesis to generate rating data and verify all stored non-zero values are in [1.0, 5.0]
  - [ ]* 2.5 Write unit tests for DataLoader
    - Test successful load with valid CSV fixtures
    - Test `DataLoadError` on missing file
    - Test `ValidationError` on out-of-range rating
    - _Requirements: 1.3, 1.4, 1.5_

- [ ] 3. Implement similarity metrics
  - [ ] 3.1 Implement `cosine_similarity`, `pearson_correlation`, and `top_k_similar` in `metrics/similarity.py`
    - Raise `DimensionMismatchError` for unequal-length vectors
    - Raise `ZeroVectorError` for zero vector input to cosine similarity
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5_
  - [ ]* 3.2 Write property test for cosine similarity bounds
    - **Property 8: Cosine similarity bounds**
    - **Validates: Requirements 4.1**
    - Use Hypothesis to generate non-zero equal-length vectors and verify result in [-1.0, 1.0]
  - [ ]* 3.3 Write property test for Pearson correlation bounds
    - **Property 9: Pearson correlation bounds**
    - **Validates: Requirements 4.2**
    - Use Hypothesis to generate equal-length vectors and verify result in [-1.0, 1.0]
  - [x]* 3.4 Write property test for top_k_similar ordering





    - **Property 10: top_k_similar ordering**
    - **Validates: Requirements 4.5**
    - Use Hypothesis to generate a query vector and corpus and verify results are sorted in descending order of similarity score
  - [ ]* 3.5 Write property test for unequal-length error
    - **Property 15: Unequal length raises error**
    - **Validates: Requirements 4.3**
    - Use Hypothesis to generate pairs of vectors with different lengths and verify `DimensionMismatchError` is raised
  - [ ]* 3.6 Write unit tests for similarity metrics
    - Test known cosine similarity values
    - Test zero vector raises `ZeroVectorError`
    - _Requirements: 4.1, 4.2, 4.3, 4.4_

- [x] 4. Implement evaluation metrics







  - [ ] 4.1 Implement `rmse` and `precision_at_k` in `metrics/evaluation.py`
    - Raise `DimensionMismatchError` when lists have unequal lengths in `rmse`
    - _Requirements: 5.1, 5.2, 5.3, 5.4_
  - [ ]* 4.2 Write property test for RMSE non-negativity and zero case
    - **Property 11: RMSE non-negativity and zero case**
    - **Validates: Requirements 5.1, 5.3**
    - Use Hypothesis: verify `rmse(x, x) == 0.0` and `rmse(predicted, actual) >= 0.0` for all equal-length inputs
  - [ ]* 4.3 Write property test for Precision@K bounds
    - **Property 12: Precision@K bounds**
    - **Validates: Requirements 5.2**
    - Use Hypothesis to generate recommendation lists and relevant sets; verify result in [0.0, 1.0]
  - [ ]* 4.4 Write unit tests for evaluation metrics
    - Test `rmse` with known values
    - Test `DimensionMismatchError` on unequal lists





    - Test `precision_at_k` edge cases (empty relevant set, k=0)
    - _Requirements: 5.3, 5.4_

- [ ] 5. Checkpoint — Ensure all tests pass, ask the user if questions arise.

- [ ] 6. Implement content-based recommender
  - [ ] 6.1 Implement `ContentBasedRecommender` in `recommenders/content_based.py`
    - `fit`: build TF-IDF vectors from genres and title tokens using scikit-learn `TfidfVectorizer`
    - `recommend`: return top-N similar movies by cosine similarity, excluding the query movie
    - Raise `UnknownItemError` for unrecognized title
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5_
  - [ ]* 6.2 Write property test for content-based exclusion
    - **Property 3: Content-based exclusion**
    - **Validates: Requirements 2.3**





    - Use Hypothesis to generate random movie datasets and query titles; verify query title never appears in results
  - [ ]* 6.3 Write property test for content-based result completeness
    - **Property 4: Content-based result completeness**
    - **Validates: Requirements 2.2, 2.5**
    - Use Hypothesis: verify results are sorted descending by score, each item has non-empty title and score in [0.0, 1.0], and at most N items returned
  - [ ]* 6.4 Write unit tests for content-based recommender
    - Test with known small movie set; verify specific expected recommendations
    - Test `UnknownItemError` on unrecognized title
    - _Requirements: 2.1, 2.2, 2.4_

- [x] 7. Implement collaborative filtering recommender







  - [ ] 7.1 Implement `CollaborativeFilteringRecommender` in `recommenders/collaborative.py`
    - `fit`: factorize the User-Item Matrix using `scipy.sparse.linalg.svds` (truncated SVD)
    - `recommend`: predict ratings for all unrated movies for a user; return top-N by predicted score
    - Raise `UnknownUserError` for unrecognized userId
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5_
  - [ ]* 7.2 Write property test for collaborative filtering exclusion
    - **Property 5: Collaborative filtering exclusion**
    - **Validates: Requirements 3.3**
    - Use Hypothesis to generate random user-item matrices; verify no already-rated movie appears in recommendations
  - [x]* 7.3 Write property test for collaborative result completeness



    - **Property 6: Collaborative result completeness**
    - **Validates: Requirements 3.2, 3.5**



    - Use Hypothesis: verify results are sorted descending by predicted score and each item has a non-empty title and a score value
  - [ ]* 7.4 Write unit tests for collaborative recommender
    - Test with a small known matrix and verify recommendations exclude rated movies
    - Test `UnknownUserError` on unrecognized userId
    - _Requirements: 3.1, 3.2, 3.4_

- [ ] 8. Implement model serialization
  - [ ] 8.1 Implement `save_model` and `load_model` in `serialization/model_io.py` using `joblib`
    - Both `ContentBasedRecommender` and `CollaborativeFilteringRecommender` must call these via their `.save()` and `.load()` methods
    - _Requirements: 2.6, 3.6_
  - [ ]* 8.2 Write property test for content-based model serialization round-trip
    - **Property 7: Content-based model round-trip**
    - **Validates: Requirements 2.6**
    - Use Hypothesis to generate random movie datasets; fit, save, load, and verify recommendations are identical
  - [ ]* 8.3 Write property test for collaborative model serialization round-trip
    - **Property 8: Collaborative model round-trip**
    - **Validates: Requirements 3.6**
    - Use Hypothesis to generate random user-item matrices; fit, save, load, and verify recommendations are identical
  - [ ]* 8.4 Write unit tests for serialization
    - Test save/load cycle produces identical model state for both recommenders
    - _Requirements: 2.6, 3.6_

- [ ] 9. Checkpoint — Ensure all tests pass, ask the user if questions arise.

- [ ] 10. Implement pretty-printer and parser
  - [ ] 10.1 Implement `format_recommendations`, `parse_recommendations`, and `format_user_item_matrix` in `display/pretty_print.py`
    - `format_recommendations`: render rank, title, and score per line in a consistent parseable format
    - `parse_recommendations`: inverse of `format_recommendations`
    - `format_user_item_matrix`: tabular rendering of users × movies with rating values
    - _Requirements: 6.1, 6.2, 6.3_
  - [ ]* 10.2 Write property test for recommendation pretty-print round-trip
    - **Property 13: Recommendation pretty-print round-trip**
    - **Validates: Requirements 6.2**
    - Use Hypothesis to generate random `Recommendation` lists; verify `parse_recommendations(format_recommendations(recs)) == recs`
  - [ ]* 10.3 Write unit tests for pretty-printer
    - Test `format_recommendations` output contains rank, title, and score strings
    - Test `format_user_item_matrix` output contains user and movie identifiers
    - _Requirements: 6.1, 6.3_

- [ ] 11. Wire everything together with an integration entry point
  - Create `movie_recommender/__init__.py` that exports `DataLoader`, `ContentBasedRecommender`, `CollaborativeFilteringRecommender`, and all metric functions
  - Write an `example.py` script that loads the MovieLens dataset, trains both recommenders, generates and prints recommendations, and reports RMSE
  - _Requirements: 1.1, 2.2, 3.2_

- [ ] 12. Final Checkpoint — Ensure all tests pass, ask the user if questions arise.
