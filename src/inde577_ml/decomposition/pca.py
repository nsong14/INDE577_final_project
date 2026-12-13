"""Principal component analysis via singular value decomposition."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._validation import feature_matrix, positive_integer, prediction_features


class PCA:
    """Project centered features onto orthogonal directions of largest variance.

    Parameters
    ----------
    n_components : int
        Number of directions to retain.

    Attributes
    ----------
    components_ : ndarray
        Principal axes, in descending order of explained variance.
    mean_ : ndarray
        Training feature means.
    explained_variance_ratio_ : ndarray
        Fraction of total sample variance explained by each retained axis.
    """

    def __init__(self, n_components: int) -> None:
        positive_integer(n_components, "n_components")
        self.n_components = n_components
        self.n_features_in_: int | None = None

    def fit(self, X: ArrayLike) -> "PCA":
        """Estimate principal axes from training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite observations with at least two rows.

        Returns
        -------
        PCA
            The fitted transformer.
        """
        features = feature_matrix(X)
        if len(features) < 2 or self.n_components > min(features.shape):
            raise ValueError(
                "PCA requires two samples and at most min(X.shape) components"
            )
        mean = features.mean(axis=0)
        _, singular_values, axes = np.linalg.svd(features - mean, full_matrices=False)
        components = axes[: self.n_components]
        pivots = np.abs(components).argmax(axis=1)
        components *= np.sign(components[np.arange(self.n_components), pivots])[:, None]
        variances = singular_values**2 / (len(features) - 1)
        self.components_ = components
        self.mean_ = mean
        self.explained_variance_ = variances[: self.n_components]
        total = variances.sum()
        self.explained_variance_ratio_ = (
            self.explained_variance_ / total if total else np.zeros(self.n_components)
        )
        self.n_features_in_ = features.shape[1]
        return self

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Project observations onto the fitted axes.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features in training column order.

        Returns
        -------
        ndarray of shape (n_samples, n_components)
            Coordinates in principal component space.
        """
        features = prediction_features(X, self.n_features_in_)
        return (features - self.mean_) @ self.components_.T
