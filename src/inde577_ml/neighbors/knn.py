"""Nearest-neighbor classification."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._validation import classification_target, feature_matrix


class KNNClassifier:
    """Classify by a uniform vote among Euclidean nearest neighbors.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of training observations to include in each vote.
        Equal distances are resolved in training order. Vote ties go to the
        first class in sorted label order.

    Attributes
    ----------
    classes_ : ndarray
        Sorted class labels corresponding to probability columns.
    """

    def __init__(self, n_neighbors: int = 5) -> None:
        if type(n_neighbors) is not int or n_neighbors < 1:
            raise ValueError("n_neighbors must be a positive integer")
        self.n_neighbors = n_neighbors
        self.n_features_in_: int | None = None

    def fit(self, X: ArrayLike, y: ArrayLike) -> "KNNClassifier":
        """Store a copy of the training observations and encode the labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite training features.
        y : array-like of shape (n_samples,)
            Class labels.

        Returns
        -------
        KNNClassifier
            The fitted estimator.
        """
        features = feature_matrix(X)
        labels = classification_target(y, len(features))
        if self.n_neighbors > len(features):
            raise ValueError("n_neighbors cannot exceed the training sample count")
        self.classes_, self._label_indices = np.unique(labels, return_inverse=True)
        self._training_features = features.copy()
        self.n_features_in_ = features.shape[1]
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Compute the fraction of neighbors voting for each class.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite features in training column order.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            Vote fractions in classes_ order.
        """
        if self.n_features_in_ is None:
            raise RuntimeError("Call fit before predict_proba")
        features = feature_matrix(X)
        if features.shape[1] != self.n_features_in_:
            raise ValueError(f"X must have {self.n_features_in_} features")
        probabilities = np.empty((len(features), len(self.classes_)))
        for index, row in enumerate(features):
            distances = np.sum((self._training_features - row) ** 2, axis=1)
            neighbors = np.argsort(distances, kind="stable")[: self.n_neighbors]
            votes = np.bincount(
                self._label_indices[neighbors], minlength=len(self.classes_)
            )
            probabilities[index] = votes / self.n_neighbors
        return probabilities

    def predict(self, X: ArrayLike) -> NDArray:
        """Predict the majority class among each row's neighbors.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite features in training column order.

        Returns
        -------
        ndarray of shape (n_samples,)
            The winning class per row.
        """
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]
