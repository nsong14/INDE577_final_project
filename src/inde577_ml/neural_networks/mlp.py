"""A single-hidden-layer neural network trained via backpropagation."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._numerics import softmax
from .._validation import (
    classification_target,
    feature_matrix,
    positive_integer,
    prediction_features,
)


class MLPClassifier:
    """Train a tanh hidden layer and softmax output with batch gradient descent.

    Parameters
    ----------
    hidden_units : int, default=16
        Number of hidden units.
    learning_rate : float, default=0.1
        Positive gradient descent step size.
    n_iterations : int, default=1000
        Number of full-batch updates.
    random_state : int or None, default=None
        Seed for Glorot uniform initialization.

    Attributes
    ----------
    classes_ : ndarray
        Sorted class labels corresponding to the probability columns.
    coefs_ : tuple of ndarray
        Hidden and output weight matrices, respectively.
    intercepts_ : tuple of ndarray
        Hidden and output bias vectors, respectively.
    loss_curve_ : list of float
        Mean cross-entropy measured before each update.
    """

    def __init__(
        self,
        hidden_units: int = 16,
        learning_rate: float = 0.1,
        n_iterations: int = 1000,
        random_state: int | None = None,
    ) -> None:
        positive_integer(hidden_units, "hidden_units")
        positive_integer(n_iterations, "n_iterations")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        self.hidden_units = hidden_units
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.random_state = random_state
        self.n_features_in_: int | None = None

    def fit(self, X: ArrayLike, y: ArrayLike) -> "MLPClassifier":
        """Fit the weights by backpropagating multiclass cross-entropy.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite training features. Standardized inputs typically train faster.
        y : array-like of shape (n_samples,)
            Labels with at least two distinct values.

        Returns
        -------
        MLPClassifier
            The fitted network.
        """
        features = feature_matrix(X)
        labels = classification_target(y, len(features))
        classes, indices = np.unique(labels, return_inverse=True)
        if len(classes) < 2:
            raise ValueError("MLP classification requires at least two classes")
        rng = np.random.default_rng(self.random_state)
        n_samples, n_features = features.shape
        hidden_bound = np.sqrt(6 / (n_features + self.hidden_units))
        output_bound = np.sqrt(6 / (self.hidden_units + len(classes)))
        hidden_weights = rng.uniform(
            -hidden_bound, hidden_bound, (n_features, self.hidden_units)
        )
        output_weights = rng.uniform(
            -output_bound, output_bound, (self.hidden_units, len(classes))
        )
        hidden_bias = np.zeros(self.hidden_units)
        output_bias = np.zeros(len(classes))
        rows = np.arange(n_samples)
        losses = []
        with np.errstate(over="ignore", invalid="ignore"):
            for _ in range(self.n_iterations):
                hidden = np.tanh(features @ hidden_weights + hidden_bias)
                scores = hidden @ output_weights + output_bias
                shifted = scores - scores.max(axis=1, keepdims=True)
                weights = np.exp(shifted)
                normalizers = weights.sum(axis=1)
                loss = np.mean(np.log(normalizers) - shifted[rows, indices])
                if not np.isfinite(loss):
                    raise ValueError(
                        "Optimization diverged. Scale X or reduce learning_rate"
                    )
                losses.append(float(loss))

                output_error = weights / normalizers[:, None]
                output_error[rows, indices] -= 1
                output_error /= n_samples
                hidden_error = (output_error @ output_weights.T) * (1 - hidden**2)
                output_weights -= self.learning_rate * (hidden.T @ output_error)
                output_bias -= self.learning_rate * output_error.sum(axis=0)
                hidden_weights -= self.learning_rate * (features.T @ hidden_error)
                hidden_bias -= self.learning_rate * hidden_error.sum(axis=0)

        if not all(
            np.isfinite(array).all()
            for array in (
                hidden_weights,
                output_weights,
                hidden_bias,
                output_bias,
            )
        ):
            raise ValueError("Optimization diverged. Scale X or reduce learning_rate")
        self.coefs_ = (hidden_weights, output_weights)
        self.intercepts_ = (hidden_bias, output_bias)
        self.loss_curve_ = losses
        self.classes_ = classes
        self.n_features_in_ = n_features
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Use a forward pass to predict class probabilities.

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
        hidden = np.tanh(features @ self.coefs_[0] + self.intercepts_[0])
        return softmax(hidden @ self.coefs_[1] + self.intercepts_[1])

    def predict(self, X: ArrayLike) -> NDArray:
        """Predict the most probable class per row.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features in training column order.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted labels.
        """
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]
