"""Ordinary least-squares linear regression."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._validation import feature_matrix


class LinearRegression:
    """Fit a single continuous target by minimizing squared residuals.

    Parameters
    ----------
    fit_intercept : bool, default=True
        Whether to estimate an intercept.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Estimated feature coefficients.
    intercept_ : float
        Estimated intercept, or zero if disabled.
    n_features_in_ : int
        Number of features seen during fitting.
    """

    def __init__(self, fit_intercept: bool = True) -> None:
        self.fit_intercept = fit_intercept
        self.n_features_in_: int | None = None

    def fit(self, X: ArrayLike, y: ArrayLike) -> "LinearRegression":
        """Estimate coefficients using a least-squares solver.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite training features.
        y : array-like of shape (n_samples,)
            Finite training targets.

        Returns
        -------
        LinearRegression
            The fitted estimator.
        """
        features = feature_matrix(X)
        target = np.asarray(y, dtype=float)
        if target.shape != (features.shape[0],) or not np.isfinite(target).all():
            raise ValueError("y must contain one finite target per sample")

        if self.fit_intercept:
            # Centering separates the intercept from the feature coefficients.
            feature_mean = features.mean(axis=0)
            target_mean = target.mean()
            coefficients = np.linalg.lstsq(
                features - feature_mean, target - target_mean, rcond=None
            )[0]
            intercept = float(target_mean - feature_mean @ coefficients)
        else:
            coefficients = np.linalg.lstsq(features, target, rcond=None)[0]
            intercept = 0.0

        self.coef_ = coefficients
        self.intercept_ = intercept
        self.n_features_in_ = features.shape[1]
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Predict one continuous target per row.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite features in training column order.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted values.
        """
        if self.n_features_in_ is None:
            raise RuntimeError("Call fit before predict")
        features = feature_matrix(X)
        if features.shape[1] != self.n_features_in_:
            raise ValueError(f"X must have {self.n_features_in_} features")
        return features @ self.coef_ + self.intercept_
