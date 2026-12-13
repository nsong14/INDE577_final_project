import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression as ReferenceLogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from inde577_ml.linear_models import LogisticRegression
from inde577_ml.neighbors import KNNClassifier


def test_logistic_first_gradient_step():
    model = LogisticRegression(learning_rate=1, n_iterations=1).fit([[-1], [1]], [0, 1])
    np.testing.assert_allclose(model.coef_, [[-0.5], [0.5]])
    np.testing.assert_allclose(model.intercept_, [0, 0])
    np.testing.assert_allclose(model.predict_proba([[0]]), [[0.5, 0.5]])


def test_multiclass_logistic_matches_reference():
    X = [[-3, 0], [-2, 0], [0, 2], [0, 3], [2, 0], [3, 0]]
    y = ["a", "a", "b", "b", "c", "c"]
    probe = [[-2, 1], [0, 2.5], [2, 1], [0, 0]]
    model = LogisticRegression(l2=0.2).fit(X, y)
    reference = ReferenceLogisticRegression(alpha=len(X) * 0.2, tol=1e-10).fit(X, y)
    np.testing.assert_allclose(
        model.predict_proba(probe), reference.predict_proba(probe), atol=1e-4
    )
    np.testing.assert_array_equal(model.predict(X), y)


def test_knn_matches_reference():
    X = [[0], [1], [2], [3], [4]]
    y = ["a", "a", "b", "b", "b"]
    probe = [[0.3], [3.6]]
    model = KNNClassifier(3).fit(X, y)
    reference = KNeighborsClassifier(3).fit(X, y)
    np.testing.assert_allclose(model.predict_proba(probe), reference.predict_proba(probe))
    np.testing.assert_array_equal(model.predict(probe), ["a", "b"])


def test_knn_breaks_distance_and_vote_ties_deterministically():
    assert KNNClassifier(1).fit([[-1], [1]], ["b", "a"]).predict([[0]])[0] == "b"
    assert KNNClassifier(2).fit([[-1], [1]], ["b", "a"]).predict([[0]])[0] == "a"


@pytest.mark.parametrize("model_class", [LogisticRegression, KNNClassifier])
def test_classification_input_contract(model_class):
    model = model_class() if model_class is LogisticRegression else model_class(1)
    with pytest.raises(RuntimeError, match="fit"):
        model.predict([[0]])
    with pytest.raises(ValueError, match="label"):
        model.fit([[0], [1]], ["a"])
    model.fit([[0], [1]], ["a", "b"])
    with pytest.raises(ValueError, match="features"):
        model.predict([[0, 1]])
    assert model.predict_proba([[0]]).shape == (1, 2)


def test_rejects_unsupported_training_configuration():
    with pytest.raises(ValueError, match="two classes"):
        LogisticRegression().fit([[0], [1]], [0, 0])
    with pytest.raises(ValueError, match="sample count"):
        KNNClassifier(3).fit([[0], [1]], [0, 1])
