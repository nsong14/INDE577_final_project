"""K-means clustering using Lloyd's algorithm."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._validation import feature_matrix, positive_integer, prediction_features


def _assign(X: NDArray, centers: NDArray) -> tuple[NDArray, NDArray]:
    distances = np.column_stack(
        [np.sum((X - center) ** 2, axis=1) for center in centers]
    )
    labels = distances.argmin(axis=1)
    return labels, distances[np.arange(len(X)), labels]


class KMeans:
    """Minimize squared Euclidean distances to nearest cluster centers.

    Parameters
    ----------
    n_clusters : int
        Number of clusters.
    n_init : int, default=10
        Number of random initializations. Keep the lowest-inertia result.
    max_iter : int, default=300
        Maximum Lloyd iterations for each initialization.
    random_state : int or None, default=None
        Seed for sampling distinct initial observations.

    Attributes
    ----------
    cluster_centers_ : ndarray
        Fitted centers.
    labels_ : ndarray
        Nearest-center assignment of each training row.
    inertia_ : float
        Sum of squared distances to assigned centers.
    """

    def __init__(
        self,
        n_clusters: int,
        n_init: int = 10,
        max_iter: int = 300,
        random_state: int | None = None,
    ) -> None:
        positive_integer(n_clusters, "n_clusters")
        positive_integer(n_init, "n_init")
        positive_integer(max_iter, "max_iter")
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.random_state = random_state
        self.n_features_in_: int | None = None

    def fit(self, X: ArrayLike) -> "KMeans":
        """Fit centers to finite training features.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Observations with at least n_clusters distinct rows.

        Returns
        -------
        KMeans
            The fitted estimator.
        """
        features = feature_matrix(X)
        distinct = np.unique(features, axis=0)
        if len(distinct) < self.n_clusters:
            raise ValueError("n_clusters cannot exceed the number of distinct rows")
        rng = np.random.default_rng(self.random_state)
        best_inertia = np.inf
        for _ in range(self.n_init):
            centers = distinct[
                rng.choice(len(distinct), self.n_clusters, replace=False)
            ]
            for _ in range(self.max_iter):
                labels, errors = _assign(features, centers)
                updated = centers.copy()
                # Re-seed empty clusters with badly represented observations.
                outliers = iter(np.argsort(-errors, kind="stable"))
                for index in range(self.n_clusters):
                    members = features[labels == index]
                    updated[index] = (
                        members.mean(axis=0)
                        if len(members)
                        else features[next(outliers)]
                    )
                if np.array_equal(updated, centers):
                    break
                centers = updated
            labels, errors = _assign(features, centers)
            inertia = float(errors.sum())
            if not np.isfinite(inertia):
                raise ValueError("Squared distances overflowed. Rescale X")
            if inertia < best_inertia:
                best_inertia = inertia
                best_centers, best_labels = centers, labels
        self.cluster_centers_ = best_centers
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        self.n_features_in_ = features.shape[1]
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.intp]:
        """Assign observations to their nearest fitted center.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features in training column order.

        Returns
        -------
        ndarray of shape (n_samples,)
            Zero-based cluster labels.
        """
        features = prediction_features(X, self.n_features_in_)
        return _assign(features, self.cluster_centers_)[0]
