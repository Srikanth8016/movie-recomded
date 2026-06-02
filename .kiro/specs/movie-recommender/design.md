# Design Document: Movie Recommendation System

## Overview

The Movie Recommendation System is a Python library that provides two complementary recommendation strategies — content-based filtering and collaborative filtering — built on the MovieLens dataset. It exposes a clean programmatic API for loading data, training models, generating recommendations, evaluating quality, and serializing/deserializing trained models.

The system is structured as a set of composable modules: a data layer, a metrics utilities layer, and two recommender engines. Both engines share a common interface pattern to allow interchangeable use.

---

## Architecture

```mermaid
graph TD
    A[MovieLens Dataset] --> B[DataLoader]
    B --> C[MovieMetadata]
    B --> D[UserItemMatrix]

    C --> E[ContentBasedRecommender]
    D --> F[CollaborativeFilteringRecommender]

    E --> G[Recommendations]
    F --> G

    H[SimilarityMetrics] --> E
    H --> F

    G --> I[PrettyPrinter]
    G --> J[EvaluationMetrics]

    E --> K[Model Serializer]
    F --> K
```

### Module Structure

```
movie_recommender/
├── __init__.py
├── data/
│   ├── __init__.py
│   ├── loader.py          # DataLoader: parses MovieLens files
│   └── models.py          # MovieMetadata, UserItemMatrix data classes
├── metrics/
│   ├── __init__.py
│   ├── similarity.py      # cosine_similarity, pearson_correlation, top_k_similar
│   └── evaluation.py      # rmse, precision_at_k
├── recommenders/
│   ├── __init__.py
│   ├── content_based.py   # ContentBasedRecommender
│   └── collaborative.py   # CollaborativeFilteringRecommender
├── serialization/
│   ├── __init__.py
│   └── model_io.py        # save_model / load_model using pickle or joblib
└── display/
    ├── __init__.py
    └── pretty_print.py    # format_recommendations, format_user_item_matrix
tests/
├── test_loader.py
├── test_similarity.py
├── test_evaluation.py
├── test_content_based.py
├── test_collaborative.py
├── test_serialization.py
└── test_pretty_print.py
```

---

## Components and Interfaces

### DataLoader (`data/loader.py`)

```python
class DataLoader:
    def load(self, data_dir: str) -> tuple[list[MovieMetadata], pd.DataFrame]:
        """Parses movies.csv and ratings.csv from data_dir."""

    def build_user_item_matrix(self, ratings: pd.DataFrame) -> UserItemMatrix:
        """Constructs a sparse User-Item Matrix from the ratings DataFrame."""
```

### ContentBasedRecommender (`recommenders/content_based.py`)

```python
class ContentBasedRecommender:
    def fit(self, movies: list[MovieMetadata]) -> None:
        """Builds TF-IDF vectors from movie metadata."""

    def recommend(self, title: str, n: int = 10) -> list[Recommendation]:
        """Returns top-N similar movies by cosine similarity."""

    def save(self, path: str) -> None
    def load(self, path: str) -> None
```

### CollaborativeFilteringRecommender (`recommenders/collaborative.py`)

```python
class CollaborativeFilteringRecommender:
    def fit(self, matrix: UserItemMatrix) -> None:
        """Factorizes the User-Item Matrix via truncated SVD."""

    def recommend(self, user_id: int, n: int = 10) -> list[Recommendation]:
        """Returns top-N unrated movies for user_id by predicted rating."""

    def save(self, path: str) -> None
    def load(self, path: str) -> None
```

### Similarity Metrics (`metrics/similarity.py`)

```python
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float: ...
def pearson_correlation(a: np.ndarray, b: np.ndarray) -> float: ...
def top_k_similar(query: np.ndarray, corpus: np.ndarray, k: int) -> list[tuple[int, float]]: ...
```

### Evaluation Metrics (`metrics/evaluation.py`)

```python
def rmse(predicted: list[float], actual: list[float]) -> float: ...
def precision_at_k(recommended: list[Any], relevant: set[Any], k: int) -> float: ...
```

### PrettyPrinter (`display/pretty_print.py`)

```python
def format_recommendations(recs: list[Recommendation]) -> str: ...
def parse_recommendations(text: str) -> list[Recommendation]: ...
def format_user_item_matrix(matrix: UserItemMatrix) -> str: ...
```

---

## Data Models

```python
@dataclass
class MovieMetadata:
    movie_id: int
    title: str
    genres: list[str]

@dataclass
class Recommendation:
    rank: int
    title: str
    score: float

@dataclass
class UserItemMatrix:
    matrix: scipy.sparse.csr_matrix   # shape: (n_users, n_movies)
    user_ids: list[int]
    movie_ids: list[int]
    movie_id_to_title: dict[int, str]
```

---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

---

Property 1: User-Item Matrix shape invariant
*For any* valid ratings DataFrame, the User-Item Matrix produced by `build_user_item_matrix` SHALL have a number of rows equal to the count of unique users and a number of columns equal to the count of unique movies.
**Validates: Requirements 1.2**

---

Property 2: Rating value bounds
*For any* loaded ratings dataset, every rating value stored in the User-Item Matrix SHALL be either 0.0 (absent) or in the range [1.0, 5.0].
**Validates: Requirements 1.5**

---

Property 3: Content-based exclusion
*For any* movie title present in the dataset, the top-N recommendations returned by `ContentBasedRecommender.recommend` SHALL NOT include the query movie itself.
**Validates: Requirements 2.3**

---

Property 4: Content-based result completeness
*For any* recommendation result from the content-based recommender, every item SHALL include a non-empty title and a similarity score in the range [0.0, 1.0].
**Validates: Requirements 2.5**

---

Property 5: Collaborative filtering exclusion
*For any* userId present in the training data, the top-N recommendations from `CollaborativeFilteringRecommender.recommend` SHALL NOT include any movie already rated by that user.
**Validates: Requirements 3.3**

---

Property 6: Model serialization round-trip (content-based)
*For any* trained `ContentBasedRecommender`, saving the model to disk and loading it back SHALL produce a model that returns identical recommendations for any query title.
**Validates: Requirements 2.6**

---

Property 7: Model serialization round-trip (collaborative)
*For any* trained `CollaborativeFilteringRecommender`, saving the model to disk and loading it back SHALL produce a model that returns identical recommendations for any userId.
**Validates: Requirements 3.6**

---

Property 8: Cosine similarity bounds
*For any* two non-zero numerical vectors of equal length, `cosine_similarity` SHALL return a value in the range [-1.0, 1.0].
**Validates: Requirements 4.1**

---

Property 9: Pearson correlation bounds
*For any* two numerical vectors of equal length, `pearson_correlation` SHALL return a value in the range [-1.0, 1.0].
**Validates: Requirements 4.2**

---

Property 10: top_k_similar ordering
*For any* query vector and corpus of vectors, `top_k_similar` SHALL return results sorted in descending order of similarity score.
**Validates: Requirements 4.5**

---

Property 11: RMSE non-negativity and zero case
*For any* list of predicted ratings, `rmse(predicted, predicted)` SHALL return 0.0, and `rmse(predicted, actual)` SHALL return a value >= 0.0 for any predicted and actual lists of equal length.
**Validates: Requirements 5.1, 5.3**

---

Property 12: Precision@K bounds
*For any* recommendation list and relevant set, `precision_at_k` SHALL return a value in the range [0.0, 1.0].
**Validates: Requirements 5.2**

---

Property 13: Recommendation pretty-print round-trip
*For any* list of `Recommendation` objects, `parse_recommendations(format_recommendations(recs))` SHALL produce an equivalent list with identical rank, title, and score values.
**Validates: Requirements 6.2**

---

## Error Handling

| Condition | Component | Behavior |
|---|---|---|
| Missing or malformed dataset file | DataLoader | Raise `DataLoadError` with filename and reason |
| Rating out of [1.0, 5.0] range | DataLoader | Raise `ValidationError` with offending value |
| Unknown movie title | ContentBasedRecommender | Raise `UnknownItemError` with title |
| Unknown userId | CollaborativeFilteringRecommender | Raise `UnknownUserError` with userId |
| Unequal vector lengths | similarity.py / evaluation.py | Raise `DimensionMismatchError` |
| Zero vector to cosine_similarity | similarity.py | Raise `ZeroVectorError` |
| Unequal list lengths to RMSE | evaluation.py | Raise `DimensionMismatchError` |

All custom exceptions inherit from a base `MovieRecommenderError` for easy catching.

---

## Testing Strategy

### Property-Based Testing

The project uses **Hypothesis** (Python property-based testing library) for all correctness property tests.

- Each property test runs a minimum of **100 iterations** via `@settings(max_examples=100)`.
- Each property-based test is tagged with a comment in the format:
  `# Feature: movie-recommender, Property {N}: {property_text}`
- Each correctness property is implemented by exactly one property-based test.

### Unit Testing

Standard **pytest** unit tests cover:
- Specific known examples (e.g., a known movie returns expected similar movies)
- Edge cases (empty genres, single-user matrix, k=1 recommendations)
- Error condition paths (bad file path, unknown user, zero vector)

### Complementary Coverage

| What | How |
|---|---|
| Universal behaviors (bounds, ordering, round-trips) | Hypothesis property tests |
| Concrete correct behavior | pytest unit tests |
| Error paths | pytest unit tests |
| Integration (load → train → recommend) | pytest integration test |
