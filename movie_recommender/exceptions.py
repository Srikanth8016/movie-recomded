"""Custom exceptions for the Movie Recommender system."""


class MovieRecommenderError(Exception):
    """Base exception for all Movie Recommender errors."""


class DataLoadError(MovieRecommenderError):
    """Raised when a dataset file is missing or malformed.

    Args:
        filename: The name of the file that failed to load.
        reason: A description of why the load failed.
    """

    def __init__(self, filename: str, reason: str) -> None:
        self.filename = filename
        self.reason = reason
        super().__init__(f"Failed to load '{filename}': {reason}")


class ValidationError(MovieRecommenderError):
    """Raised when a data value fails validation constraints.

    Args:
        message: Description of the validation failure.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)


class UnknownItemError(MovieRecommenderError):
    """Raised when a movie title is not found in the dataset.

    Args:
        title: The unrecognized movie title.
    """

    def __init__(self, title: str) -> None:
        self.title = title
        super().__init__(f"Movie title not found in dataset: '{title}'")


class UnknownUserError(MovieRecommenderError):
    """Raised when a userId is not found in the training data.

    Args:
        user_id: The unrecognized user identifier.
    """

    def __init__(self, user_id: int) -> None:
        self.user_id = user_id
        super().__init__(f"User ID not found in training data: {user_id}")


class DimensionMismatchError(MovieRecommenderError):
    """Raised when inputs have incompatible dimensions.

    Args:
        expected: Expected dimension or length.
        got: Actual dimension or length received.
    """

    def __init__(self, expected: int, got: int) -> None:
        self.expected = expected
        self.got = got
        super().__init__(f"Dimension mismatch: expected length {expected}, got {got}")


class ZeroVectorError(MovieRecommenderError):
    """Raised when a zero vector is provided where a non-zero vector is required."""

    def __init__(self) -> None:
        super().__init__("Zero vector provided; cosine similarity is undefined for zero vectors")
