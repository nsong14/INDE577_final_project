import numpy as np
import pytest

from inde577_ml.neural_networks import MLPClassifier


def test_mlp_learns_xor_and_is_repeatable_with_seed():
    X = [[-1, -1], [-1, 1], [1, -1], [1, 1]]
    y = ["equal", "different", "different", "equal"]
    model = MLPClassifier(hidden_units=8, random_state=577).fit(X, y)
    repeated = MLPClassifier(hidden_units=8, random_state=577).fit(X, y)
    np.testing.assert_array_equal(model.predict(X), y)
    probabilities = model.predict_proba(X)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    np.testing.assert_array_equal(probabilities, repeated.predict_proba(X))
    assert model.loss_curve_[-1] < 0.05 * model.loss_curve_[0]


def test_mlp_supports_multiclass_and_validates_inputs():
    model = MLPClassifier(random_state=7)
    with pytest.raises(RuntimeError, match="fit"):
        model.predict([[1, 2]])
    with pytest.raises(ValueError, match="two classes"):
        model.fit([[1, 2]], [1])
    X = [[-2, 0], [0, 2], [2, 0]]
    y = [10, 20, 30]
    model.fit(X, y)
    assert model.predict_proba(X).shape == (3, 3)
    np.testing.assert_array_equal(model.predict(X), y)
    with pytest.raises(ValueError, match="features"):
        model.predict([[1]])
