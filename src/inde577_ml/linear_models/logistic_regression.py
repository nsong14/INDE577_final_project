"""Multinomial logistic regression using batch gradient descent."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._numerics import softmax
from .._validation import classification_target, feature_matrix


class LogisticRegression:
    """Minimize mean multinomial cross-entropy with optional L2 regularization.

    Parameters
    ----------
    learning_rate : float, default=0.1
        Positive gradient descent step size. Scale input features to help
        gradient descent converge.
    n_iterations : int, default=1000
        Number of full-batch updates.
    l2 : float, default=0.0
        Strength of the weight penalty. Intercepts are unpenalized.

    Attributes
    ----------
    classes_ : ndarray
        Sorted class labels corresponding to the probability columns.
    coef_ : ndarray of shape (n_classes, n_features)
        Feature weights for each class.
    intercept_ : ndarray of shape (n_classes,)
        Bias for each class.
    """

    def __init__(
        self, learning_rate: float = 0.1, n_iterations: int = 1000, l2: float = 0.0
    ) -> None:
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        if type(n_iterations) is not int or n_iterations < 1:
            raise ValueError("n_iterations must be a positive integer")
        if not np.isfinite(l2) or l2 < 0:
            raise ValueError("l2 must be nonnegative and finite")
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.l2 = l2
        self.n_features_in_: int | None = None

    def fit(self, X: ArrayLike, y: ArrayLike) -> "LogisticRegression":
        """Estimate class weights and intercepts.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite training features.
        y : array-like of shape (n_samples,)
            Class labels with at least two distinct values.

        Returns
        -------
        LogisticRegression
            The fitted estimator.
        """
        features = feature_matrix(X)
        labels = classification_target(y, len(features))
        classes, indices = np.unique(labels, return_inverse=True)
        if len(classes) < 2:
            raise ValueError("Logistic regression requires at least two classes")

        coefficients = np.zeros((len(classes), features.shape[1]))
        intercepts = np.zeros(len(classes))
        rows = np.arange(len(features))
        with np.errstate(over="ignore", invalid="ignore"):
            for _ in range(self.n_iterations):
                errors = softmax(features @ coefficients.T + intercepts)
                errors[rows, indices] -= 1
                gradient = (errors.T @ features) / len(features)
                coefficients -= self.learning_rate * (gradient + self.l2 * coefficients)
                intercepts -= self.learning_rate * errors.mean(axis=0)
        if not np.isfinite(coefficients).all() or not np.isfinite(intercepts).all():
            raise ValueError("Optimization diverged. Scale X or reduce learning_rate")

        self.classes_ = classes
        self.coef_ = coefficients
        self.intercept_ = intercepts
        self.n_features_in_ = features.shape[1]
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Estimate class probabilities.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite features in training column order.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            Probabilities in classes_ order.
        """
        if self.n_features_in_ is None:
            raise RuntimeError("Call fit before predict_proba")
        features = feature_matrix(X)
        if features.shape[1] != self.n_features_in_:
            raise ValueError(f"X must have {self.n_features_in_} features")
        return softmax(features @ self.coef_.T + self.intercept_)

    def predict(self, X: ArrayLike) -> NDArray:
        """Predict the class of each row.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite features in training column order.

        Returns
        -------
        ndarray of shape (n_samples,)
            The most probable class per row.
        """
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]
