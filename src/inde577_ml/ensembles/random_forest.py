"""Random forest classification over bootstrapped decision trees."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._validation import (
    classification_target,
    feature_matrix,
    positive_integer,
    prediction_features,
)
from ..trees import DecisionTreeClassifier


class RandomForestClassifier:
    """Average class probabilities from randomized classification trees.

    Parameters
    ----------
    n_estimators : int, default=50
        Number of trees trained on independently bootstrapped rows.
    max_depth : int or None, default=None
        Maximum depth per tree.
    min_samples_leaf : int, default=1
        Minimum number of bootstrap observations in each child.
    max_features : int or None, default=None
        Candidate features per split. None uses the floored square root
        of the feature count, with a minimum of one.
    random_state : int or None, default=None
        Seed for bootstrap sampling and feature selection.

    Attributes
    ----------
    estimators_ : list of DecisionTreeClassifier
        Fitted bootstrap trees.
    classes_ : ndarray
        Sorted class labels.
    feature_importances_ : ndarray
        Normalized mean of the individual tree importances.
    """

    def __init__(
        self,
        n_estimators: int = 50,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        max_features: int | None = None,
        random_state: int | None = None,
    ) -> None:
        positive_integer(n_estimators, "n_estimators")
        if max_depth is not None:
            positive_integer(max_depth, "max_depth")
        positive_integer(min_samples_leaf, "min_samples_leaf")
        if max_features is not None:
            positive_integer(max_features, "max_features")
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.n_features_in_: int | None = None

    def fit(self, X: ArrayLike, y: ArrayLike) -> "RandomForestClassifier":
        """Fit the component trees.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite training features.
        y : array-like of shape (n_samples,)
            Training labels.

        Returns
        -------
        RandomForestClassifier
            The fitted ensemble.
        """
        features = feature_matrix(X)
        labels = classification_target(y, len(features))
        classes, encoded = np.unique(labels, return_inverse=True)
        rng = np.random.default_rng(self.random_state)
        max_features = self.max_features or max(1, int(np.sqrt(features.shape[1])))
        estimators = []
        for _ in range(self.n_estimators):
            indices = rng.integers(len(features), size=len(features))
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=max_features,
                random_state=int(rng.integers(2**32)),
            )
            estimators.append(tree.fit(features[indices], encoded[indices]))

        importances = np.mean(
            [tree.feature_importances_ for tree in estimators], axis=0
        )
        total = importances.sum()
        self.feature_importances_ = importances / total if total else importances
        self.estimators_ = estimators
        self.classes_ = classes
        self.n_features_in_ = features.shape[1]
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Average the trees' class probabilities.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features in training column order.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            Probabilities in classes_ order.
        """
        features = prediction_features(X, self.n_features_in_)
        probabilities = np.zeros((len(features), len(self.classes_)))
        for tree in self.estimators_:
            probabilities[:, tree.classes_] += tree.predict_proba(features)
        return probabilities / len(self.estimators_)

    def predict(self, X: ArrayLike) -> NDArray:
        """Predict the class with the largest averaged probability.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features in training column order.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted class labels.
        """
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]
