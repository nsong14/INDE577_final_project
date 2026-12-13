"""Discrete multiclass AdaBoost with weighted classification stumps."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._validation import (
    classification_target,
    feature_matrix,
    positive_integer,
    prediction_features,
)
from ..trees import DecisionTreeClassifier


class AdaBoostClassifier:
    """Fit a SAMME ensemble of weighted decision stumps.

    Parameters
    ----------
    n_estimators : int, default=50
        Maximum number of boosting rounds.
    learning_rate : float, default=1.0
        Positive multiplier for each stump's vote.

    Attributes
    ----------
    classes_ : ndarray
        Sorted class labels.
    estimators_ : list of DecisionTreeClassifier
        Accepted stumps.
    estimator_weights_ : ndarray
        Voting weights.
    """

    def __init__(self, n_estimators: int = 50, learning_rate: float = 1.0) -> None:
        positive_integer(n_estimators, "n_estimators")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.n_features_in_: int | None = None

    def fit(self, X: ArrayLike, y: ArrayLike) -> "AdaBoostClassifier":
        """Fit successive stumps with increased weight on mistakes.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite training features.
        y : array-like of shape (n_samples,)
            Labels with at least two distinct values.

        Returns
        -------
        AdaBoostClassifier
            The fitted ensemble.
        """
        features = feature_matrix(X)
        labels = classification_target(y, len(features))
        classes, encoded = np.unique(labels, return_inverse=True)
        n_classes = len(classes)
        if n_classes < 2:
            raise ValueError("AdaBoost requires at least two classes")

        weights = np.full(len(features), 1 / len(features))
        estimators, votes = [], []
        for _ in range(self.n_estimators):
            stump = DecisionTreeClassifier(max_depth=1).fit(features, encoded, weights)
            misses = stump.predict(features) != encoded
            error = float(weights[misses].sum())
            if error >= 1 - 1 / n_classes:
                break
            if not misses.any():
                # A perfect learner has an infinite SAMME vote in the limit.
                estimators, votes = [stump], [1.0]
                break
            error = max(error, np.finfo(float).tiny)
            vote = self.learning_rate * (
                np.log1p(-error) - np.log(error) + np.log(n_classes - 1)
            )
            if not np.isfinite(vote):
                raise ValueError("Boosting weight overflowed. Reduce learning_rate")
            estimators.append(stump)
            votes.append(vote)
            log_weights = np.log(np.maximum(weights, np.finfo(float).tiny))
            log_weights[misses] += vote
            weights = np.exp(log_weights - log_weights.max())
            weights /= weights.sum()

        self.classes_ = classes
        self.estimators_ = estimators
        self.estimator_weights_ = np.asarray(votes)
        self._majority_class_index = np.bincount(encoded).argmax()
        self.n_features_in_ = features.shape[1]
        return self

    def predict(self, X: ArrayLike) -> NDArray:
        """Predict the weighted plurality class for each row.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features in training column order.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted labels. The training majority class is used if no
            stump performed better than uniform guessing.
        """
        features = prediction_features(X, self.n_features_in_)
        if not self.estimators_:
            return np.repeat(self.classes_[self._majority_class_index], len(features))
        scores = np.zeros((len(features), len(self.classes_)))
        rows = np.arange(len(features))
        for stump, vote in zip(self.estimators_, self.estimator_weights_, strict=True):
            scores[rows, stump.predict(features)] += (
                vote / self.estimator_weights_.max()
            )
        return self.classes_[scores.argmax(axis=1)]
