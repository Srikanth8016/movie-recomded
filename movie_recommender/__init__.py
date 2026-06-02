"""Movie Recommender — public API."""

from movie_recommender.data.loader import DataLoader
from movie_recommender.data.models import MovieMetadata, Recommendation, UserItemMatrix
from movie_recommender.display.pretty_print import (
    format_recommendations,
    format_user_item_matrix,
    parse_recommendations,
)
from movie_recommender.exceptions import (
    DataLoadError,
    DimensionMismatchError,
    MovieRecommenderError,
    UnknownItemError,
    UnknownUserError,
    ValidationError,
    ZeroVectorError,
)
from movie_recommender.metrics.evaluation import precision_at_k, rmse
from movie_recommender.metrics.similarity import (
    cosine_similarity,
    pearson_correlation,
    top_k_similar,
)
from movie_recommender.recommenders.collaborative import CollaborativeFilteringRecommender
from movie_recommender.recommenders.content_based import ContentBasedRecommender
from movie_recommender.serialization.model_io import load_model, save_model

__all__ = [
    # Data
    "DataLoader",
    "MovieMetadata",
    "Recommendation",
    "UserItemMatrix",
    # Recommenders
    "ContentBasedRecommender",
    "CollaborativeFilteringRecommender",
    # Metrics
    "cosine_similarity",
    "pearson_correlation",
    "top_k_similar",
    "rmse",
    "precision_at_k",
    # Display
    "format_recommendations",
    "parse_recommendations",
    "format_user_item_matrix",
    # Serialization
    "save_model",
    "load_model",
    # Exceptions
    "MovieRecommenderError",
    "DataLoadError",
    "ValidationError",
    "UnknownItemError",
    "UnknownUserError",
    "DimensionMismatchError",
    "ZeroVectorError",
]
