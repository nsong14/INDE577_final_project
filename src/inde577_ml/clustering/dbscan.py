"""Density-based spatial clustering."""

from collections import deque

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._validation import feature_matrix, positive_integer


class DBSCAN:
    """Find connected regions of dense Euclidean neighborhoods.

    Parameters
    ----------
    eps : float, default=0.5
        Inclusive neighborhood radius.
    min_samples : int, default=5
        Minimum neighbors for a core point, including the point itself.

    Attributes
    ----------
    labels_ : ndarray
        One label per input row. Noise has label -1.
    core_sample_indices_ : ndarray
        Input row indices of core points.
    """

    def __init__(self, eps: float = 0.5, min_samples: int = 5) -> None:
        if not np.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be positive and finite")
        positive_integer(min_samples, "min_samples")
        self.eps = eps
        self.min_samples = min_samples

    def fit(self, X: ArrayLike) -> "DBSCAN":
        """Expand clusters from core points and label border points.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite observations.

        Returns
        -------
        DBSCAN
            The fitted estimator.
        """
        features = feature_matrix(X)
        neighborhoods = [
            np.flatnonzero(np.hypot.reduce(features - row, axis=1) <= self.eps)
            for row in features
        ]
        core = np.array(
            [len(neighbors) >= self.min_samples for neighbors in neighborhoods]
        )
        labels = np.full(len(features), -1, dtype=np.intp)
        cluster = 0
        for seed in np.flatnonzero(core):
            if labels[seed] != -1:
                continue
            labels[seed] = cluster
            pending = deque([seed])
            while pending:
                for neighbor in neighborhoods[pending.popleft()]:
                    if labels[neighbor] == -1:
                        labels[neighbor] = cluster
                        if core[neighbor]:
                            pending.append(neighbor)
            cluster += 1
        self.labels_ = labels
        self.core_sample_indices_ = np.flatnonzero(core)
        return self

    def fit_predict(self, X: ArrayLike) -> NDArray[np.intp]:
        """Fit and return labels for the supplied observations.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite observations.

        Returns
        -------
        ndarray of shape (n_samples,)
            Cluster labels, with -1 for noise.
        """
        return self.fit(X).labels_
