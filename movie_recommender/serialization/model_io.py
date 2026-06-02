"""Model serialization utilities using joblib.

Both ContentBasedRecommender and CollaborativeFilteringRecommender delegate
their save()/load() methods to these functions, which use joblib's efficient
binary format (based on pickle + optional compression).

File format:
    A single joblib-serialized Python dict containing the model's internal
    state. Files are saved with a `.joblib` extension by convention but any
    path is accepted.
"""

from __future__ import annotations

from typing import Any

import joblib


def save_model(model: Any, path: str) -> None:
    """Serialize *model* to *path* using joblib.

    Args:
        model: Any Python object to serialize (typically a recommender
               instance or its state dict).
        path: Filesystem path where the serialized model will be written.
    """
    joblib.dump(model, path)


def load_model(path: str) -> Any:
    """Deserialize and return the object stored at *path*.

    Args:
        path: Filesystem path of a file previously written by
              :func:`save_model`.

    Returns:
        The deserialized Python object.
    """
    return joblib.load(path)
