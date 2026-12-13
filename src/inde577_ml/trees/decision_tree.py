"""Greedy binary classification and regression trees."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._validation import (
    classification_target,
    feature_matrix,
    positive_integer,
    prediction_features,
)


@dataclass
class _Node:
    value: float | NDArray
    feature: int = 0
    threshold: float = 0.0
    left: "_Node | None" = None
    right: "_Node | None" = None


def _grow(
    X: NDArray,
    statistics: NDArray,
    values: NDArray,
    max_depth: int | None,
    min_leaf: int,
    max_features: int,
    rng: np.random.Generator,
) -> tuple[_Node, NDArray]:
    # Each row holds sufficient statistics for a weighted leaf.
    def score(totals: NDArray) -> NDArray:
        return np.sum(totals[..., 1:] ** 2, axis=-1) / totals[..., 0]

    def make_node(rows: NDArray) -> _Node:
        totals = statistics[rows].sum(axis=0)
        value = totals[1:] / totals[0]
        return _Node(float(value[0]) if values.ndim == 1 else value)

    indices = np.arange(len(X))
    root = make_node(indices)
    pending = [(root, indices, 0)]
    importances = np.zeros(X.shape[1])
    while pending:
        node, rows, depth = pending.pop()
        if len(rows) < 2 * min_leaf or (max_depth is not None and depth >= max_depth):
            continue
        if np.all(values[rows] == values[rows[0]]):
            continue

        parent_score = score(statistics[rows].sum(axis=0))
        best_gain = -np.inf
        best = None
        columns = np.arange(X.shape[1])
        if max_features < len(columns):
            columns = np.sort(rng.choice(columns, max_features, replace=False))
        for column in columns:
            order = rows[np.argsort(X[rows, column], kind="stable")]
            sorted_values = X[order, column]
            positions = np.flatnonzero(sorted_values[:-1] < sorted_values[1:]) + 1
            positions = positions[
                (positions >= min_leaf) & (positions <= len(rows) - min_leaf)
            ]
            if not len(positions):
                continue
            cumulative = np.cumsum(statistics[order], axis=0)
            left = cumulative[positions - 1]
            right = cumulative[-1] - left
            valid = (left[:, 0] > 0) & (right[:, 0] > 0)
            positions, left, right = positions[valid], left[valid], right[valid]
            if not len(positions):
                continue
            gains = score(left) + score(right) - parent_score
            index = gains.argmax()
            if gains[index] > best_gain:
                cut = positions[index]
                lower, upper = sorted_values[cut - 1], sorted_values[cut]
                threshold = lower / 2 + upper / 2
                if threshold >= upper:
                    threshold = lower
                best = column, threshold, order[:cut], order[cut:]
                best_gain = gains[index]

        if best is None or best_gain < -1e-12 * abs(parent_score):
            continue
        node.feature, node.threshold, left_rows, right_rows = best
        node.left, node.right = make_node(left_rows), make_node(right_rows)
        importances[node.feature] += max(0.0, best_gain)
        pending.extend(
            [(node.right, right_rows, depth + 1), (node.left, left_rows, depth + 1)]
        )
    total = importances.sum()
    return root, importances / total if total else importances


class _DecisionTree:
    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        max_features: int | None = None,
        random_state: int | None = None,
    ) -> None:
        if max_depth is not None:
            positive_integer(max_depth, "max_depth")
        positive_integer(min_samples_leaf, "min_samples_leaf")
        if max_features is not None:
            positive_integer(max_features, "max_features")
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.n_features_in_: int | None = None

    def _fit_tree(self, X: NDArray, statistics: NDArray, values: NDArray) -> None:
        max_features = (
            self.max_features if self.max_features is not None else X.shape[1]
        )
        if max_features > X.shape[1]:
            raise ValueError("max_features cannot exceed the feature count")
        self.tree_, self.feature_importances_ = _grow(
            X,
            statistics,
            values,
            self.max_depth,
            self.min_samples_leaf,
            max_features,
            np.random.default_rng(self.random_state),
        )
        self.n_features_in_ = X.shape[1]

    def _predict_values(self, X: ArrayLike) -> NDArray:
        features = prediction_features(X, self.n_features_in_)
        values = []
        for row in features:
            node = self.tree_
            while node.left is not None:
                node = node.left if row[node.feature] <= node.threshold else node.right
            values.append(node.value)
        return np.asarray(values)


class DecisionTreeClassifier(_DecisionTree):
    """Fit a binary partition tree with weighted Gini impurity.

    Parameters
    ----------
    max_depth : int or None, default=None
        Maximum depth, with the root at depth zero.
    min_samples_leaf : int, default=1
        Minimum number of positive-weight samples in each child.
    max_features : int or None, default=None
        Number of randomly selected features considered at each split.
        None uses all features.
    random_state : int or None, default=None
        Seed for selecting candidate features.

    Attributes
    ----------
    classes_ : ndarray
        Sorted class labels.
    tree_ : object
        Root of the fitted tree.
    feature_importances_ : ndarray
        Normalized reductions in weighted Gini impurity.
    """

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        sample_weight: ArrayLike | None = None,
    ) -> "DecisionTreeClassifier":
        """Fit a classification tree.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite training features.
        y : array-like of shape (n_samples,)
            Training labels.
        sample_weight : array-like of shape (n_samples,), optional
            Nonnegative finite weights with positive total. Zero-weight rows
            are omitted from split calculations.

        Returns
        -------
        DecisionTreeClassifier
            The fitted estimator.
        """
        features = feature_matrix(X)
        labels = classification_target(y, len(features))
        weights = (
            np.ones(len(features))
            if sample_weight is None
            else np.asarray(sample_weight, dtype=float)
        )
        if (
            weights.shape != (len(features),)
            or not np.isfinite(weights).all()
            or np.any(weights < 0)
            or not np.any(weights > 0)
        ):
            raise ValueError(
                "sample_weight must contain nonnegative finite weights with positive total"
            )
        classes, encoded = np.unique(labels, return_inverse=True)
        active = weights > 0
        weights = weights[active] / weights.max()
        indicators = np.eye(len(classes))[encoded[active]]
        statistics = np.column_stack((weights, indicators * weights[:, None]))
        self._fit_tree(features[active], statistics, indicators)
        self.classes_ = classes
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return weighted class proportions for the leaves reached by X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features in training column order.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            Class probabilities in classes_ order.
        """
        return self._predict_values(X)

    def predict(self, X: ArrayLike) -> NDArray:
        """Predict the most frequent weighted class per row.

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


class DecisionTreeRegressor(_DecisionTree):
    """Fit a binary partition tree by minimizing squared error.

    Parameters
    ----------
    max_depth : int or None, default=None
        Maximum depth, with the root at depth zero.
    min_samples_leaf : int, default=1
        Minimum number of samples in each child.
    max_features : int or None, default=None
        Number of randomly selected features considered at each split.
        None uses all features.
    random_state : int or None, default=None
        Seed for selecting candidate features.

    Attributes
    ----------
    tree_ : object
        Root of the fitted tree.
    feature_importances_ : ndarray
        Normalized reductions in squared error.
    """

    def fit(self, X: ArrayLike, y: ArrayLike) -> "DecisionTreeRegressor":
        """Fit a regression tree with one continuous target.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite training features.
        y : array-like of shape (n_samples,)
            Finite training targets.

        Returns
        -------
        DecisionTreeRegressor
            The fitted estimator.
        """
        features = feature_matrix(X)
        target = np.asarray(y, dtype=float)
        if target.shape != (len(features),) or not np.isfinite(target).all():
            raise ValueError("y must contain one finite target per sample")
        offset = float(target.mean())
        centered = target - offset
        statistics = np.column_stack((np.ones(len(target)), centered))
        self._fit_tree(features, statistics, centered)
        self._target_offset = offset
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Predict the training target mean of the leaf reached by each row.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features in training column order.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted targets.
        """
        return self._predict_values(X) + self._target_offset
