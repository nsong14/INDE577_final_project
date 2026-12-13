"""Input validation shared by the estimators."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def feature_matrix(X: ArrayLike) -> NDArray[np.float64]:
    features = np.asarray(X, dtype=float)
    if features.ndim != 2 or 0 in features.shape:
        raise ValueError("X must be a nonempty two-dimensional feature matrix")
    if not np.isfinite(features).all():
        raise ValueError("X must contain only finite values")
    return features


def classification_target(y: ArrayLike, n_samples: int) -> NDArray:
    labels = np.asarray(y)
    if labels.shape != (n_samples,):
        raise ValueError("y must contain one class label per sample")
    if labels.dtype.kind not in "biufU" or (
        labels.dtype.kind == "f" and not np.isfinite(labels).all()
    ):
        raise ValueError("Class labels must be finite numbers or strings")
    return labels


def positive_integer(value: int, name: str) -> None:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < 1
    ):
        raise ValueError(f"{name} must be a positive integer")


def prediction_features(X: ArrayLike, n_features: int | None) -> NDArray[np.float64]:
    if n_features is None:
        raise RuntimeError("Call fit before inference")
    features = feature_matrix(X)
    if features.shape[1] != n_features:
        raise ValueError(f"X must have {n_features} features")
    return features
