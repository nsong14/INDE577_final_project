import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier as ReferenceClassifier
from sklearn.tree import DecisionTreeRegressor as ReferenceRegressor

from inde577_ml.ensembles import AdaBoostClassifier, RandomForestClassifier
from inde577_ml.trees import DecisionTreeClassifier, DecisionTreeRegressor


def test_classification_tree_matches_weighted_reference():
    X = [[0], [1], [2], [3], [4]]
    y = ["a", "a", "b", "a", "b"]
    weights = [1, 1, 2, 1, 1]
    model = DecisionTreeClassifier(max_depth=1).fit(X, y, weights)
    reference = ReferenceClassifier(max_depth=1).fit(X, y, sample_weight=weights)
    np.testing.assert_allclose(model.predict_proba(X), reference.predict_proba(X))
    np.testing.assert_array_equal(model.predict(X), reference.predict(X))


def test_classification_tree_can_split_zero_gain_to_learn_xor():
    X = [[0, 0], [0, 1], [1, 0], [1, 1]]
    y = [0, 1, 1, 0]
    np.testing.assert_array_equal(
        DecisionTreeClassifier(max_depth=2).fit(X, y).predict(X), y
    )


def test_regression_tree_matches_reference_leaf_means():
    X = [[0], [1], [2], [3]]
    y = [1, 3, 10, 14]
    model = DecisionTreeRegressor(max_depth=1, min_samples_leaf=2).fit(X, y)
    reference = ReferenceRegressor(max_depth=1, min_samples_leaf=2).fit(X, y)
    np.testing.assert_allclose(model.predict(X), [2, 2, 12, 12])
    np.testing.assert_allclose(model.predict(X), reference.predict(X))
    np.testing.assert_array_equal(model.feature_importances_, [1])


def test_forest_averages_probabilities_with_classes_absent_from_bootstraps():
    X = [[0], [1], [2]]
    y = ["a", "b", "c"]
    model = RandomForestClassifier(20, random_state=9).fit(X, y)
    other = RandomForestClassifier(20, random_state=9).fit(X, y)
    assert any(len(tree.classes_) < 3 for tree in model.estimators_)
    probabilities = model.predict_proba(X)
    expected = np.zeros((3, 3))
    for tree in model.estimators_:
        expected[np.arange(3), tree.predict(X)] += 1 / len(model.estimators_)
    np.testing.assert_allclose(probabilities, expected)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    np.testing.assert_array_equal(probabilities, other.predict_proba(X))


def test_adaboost_fits_perfect_stump_and_handles_chance_level():
    X = [[0], [1], [2], [3]]
    y = ["a", "a", "b", "b"]
    model = AdaBoostClassifier().fit(X, y)
    assert len(model.estimators_) == 1
    np.testing.assert_array_equal(model.predict(X), y)
    fallback = AdaBoostClassifier().fit([[0]] * 4, y)
    assert not fallback.estimators_
    np.testing.assert_array_equal(fallback.predict([[1], [2]]), ["a", "a"])


def test_adaboost_first_multiclass_vote_matches_samme_formula():
    X = [[0], [1], [2], [3], [4], [5]]
    y = [0, 0, 1, 1, 2, 2]
    model = AdaBoostClassifier(n_estimators=3).fit(X, y)
    assert len(model.estimators_) == 3
    assert model.estimator_weights_[0] == pytest.approx(np.log(4))
    np.testing.assert_array_equal(model.predict(X), y)


@pytest.mark.parametrize(
    "model",
    [
        DecisionTreeClassifier(),
        DecisionTreeRegressor(),
        RandomForestClassifier(3),
        AdaBoostClassifier(),
    ],
)
def test_tree_estimators_validate_inference_and_targets(model):
    with pytest.raises(RuntimeError, match="fit"):
        model.predict([[1]])
    with pytest.raises(ValueError, match="y"):
        model.fit([[1], [2]], [1])
    model.fit([[1], [2]], [0, 1])
    with pytest.raises(ValueError, match="features"):
        model.predict([[1, 2]])
    assert model.predict([[1]]).shape == (1,)
