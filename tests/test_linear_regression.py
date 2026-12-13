import numpy as np
import pytest
from sklearn.linear_model import LinearRegression as ReferenceLinearRegression

from inde577_ml.linear_models import LinearRegression


@pytest.mark.parametrize("fit_intercept", [True, False])
def test_recovers_known_solution(fit_intercept):
    features = [[0, 0], [1, 0], [0, 1], [2, 3]]
    intercept = 4 if fit_intercept else 0
    target = np.array([0, 2, -3, -5]) + intercept
    model = LinearRegression(fit_intercept).fit(features, target)

    np.testing.assert_allclose(model.coef_, [2, -3])
    assert model.intercept_ == pytest.approx(intercept)
    assert model.predict([[3, 2]]).shape == (1,)
    np.testing.assert_allclose(model.predict([[3, 2]]), [intercept], atol=1e-12)


def test_matches_reference_on_rank_deficient_features():
    features = [[1, 2], [2, 4], [3, 6], [4, 8]]
    target = [1, 5, 8, 9]
    model = LinearRegression().fit(features, target)
    reference = ReferenceLinearRegression().fit(features, target)

    np.testing.assert_allclose(model.coef_, reference.coef_)
    np.testing.assert_allclose(model.predict(features), reference.predict(features))


@pytest.mark.parametrize(
    ("features", "target"),
    [([1, 2], [1, 2]), ([[1], [2]], [1]), ([[np.inf]], [1]), ([[1]], [np.nan])],
)
def test_rejects_invalid_training_data(features, target):
    with pytest.raises(ValueError):
        LinearRegression().fit(features, target)


def test_requires_fit_and_matching_feature_count():
    model = LinearRegression()
    with pytest.raises(RuntimeError, match="fit"):
        model.predict([[1]])
    model.fit([[1], [2]], [3, 5])
    with pytest.raises(ValueError, match="features"):
        model.predict([[1, 2]])
