import numpy as np
import pytest
from sklearn.cluster import DBSCAN as ReferenceDBSCAN
from sklearn.decomposition import PCA as ReferencePCA

from inde577_ml.clustering import DBSCAN, KMeans
from inde577_ml.decomposition import PCA


def test_pca_matches_reference_projection_and_variance():
    X = [[1, -1, 2], [2, 0, 1], [3, 0, 1], [5, 2, 3]]
    model = PCA(2).fit(X)
    reference = ReferencePCA(n_components=2).fit(X)
    np.testing.assert_allclose(
        model.explained_variance_ratio_, reference.explained_variance_ratio_
    )
    np.testing.assert_allclose(model.transform(X), reference.transform(X))
    np.testing.assert_allclose(model.transform(X).mean(axis=0), 0, atol=1e-12)


def test_pca_constant_data_and_input_contract():
    model = PCA(1)
    with pytest.raises(RuntimeError, match="fit"):
        model.transform([[1]])
    with pytest.raises(ValueError, match="two samples"):
        model.fit([[1]])
    model.fit([[1], [1]])
    np.testing.assert_array_equal(model.explained_variance_ratio_, [0])
    with pytest.raises(ValueError, match="features"):
        model.transform([[1, 1]])


def test_kmeans_has_expected_centers_inertia_and_seeded_labels():
    X = [[0], [2], [10], [12]]
    first = KMeans(2, random_state=42).fit(X)
    second = KMeans(2, random_state=42).fit(X)
    np.testing.assert_allclose(np.sort(first.cluster_centers_.ravel()), [1, 11])
    assert first.inertia_ == pytest.approx(4)
    np.testing.assert_array_equal(first.labels_, first.predict(X))
    np.testing.assert_array_equal(first.labels_, second.labels_)


def test_kmeans_validates_training_and_inference():
    model = KMeans(2)
    with pytest.raises(RuntimeError, match="fit"):
        model.predict([[1]])
    with pytest.raises(ValueError, match="distinct"):
        model.fit([[1], [1]])


def test_dbscan_matches_reference_and_distinguishes_border_from_noise():
    X = [[-0.1], [0], [0.1], [0.2], [0.39], [3], [3.1], [3.2], [3.3], [7]]
    model = DBSCAN(eps=0.21, min_samples=4).fit(X)
    reference = ReferenceDBSCAN(eps=0.21, min_samples=4, algorithm="kd_tree").fit(X)
    np.testing.assert_array_equal(model.labels_, reference.labels_)
    np.testing.assert_array_equal(
        model.core_sample_indices_, reference.core_sample_indices_
    )
    assert 4 not in model.core_sample_indices_
    assert model.labels_[4] == model.labels_[0]
    assert model.labels_[-1] == -1


def test_dbscan_counts_point_itself_and_validates_inputs():
    np.testing.assert_array_equal(DBSCAN(min_samples=1).fit_predict([[0], [2]]), [0, 1])
    with pytest.raises(ValueError, match="eps"):
        DBSCAN(eps=0)
    with pytest.raises(ValueError, match="finite"):
        DBSCAN().fit([[np.nan]])
