# INDE 577 final project

This project implements 11 machine learning estimators and transformers in
NumPy. Five teaching notebooks use them to study diabetes progression, wine
cultivar recognition, and handwritten digit recognition. The notebooks use
scikit-learn for dataset loading, preprocessing, and evaluation. The tests
also use scikit-learn as a reference where appropriate.

## Install and run

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run
these commands from the project root. The project selects Python 3.12 and
installs the local package with the dependencies recorded in `uv.lock`.

```sh
uv sync --locked
uv run --locked jupyter lab
```

In JupyterLab, open a notebook from `examples/`, choose the Python 3 kernel,
and run all cells. The datasets are bundled with scikit-learn and need no
separate download. To execute all notebooks and write the rendered copies to
a separate directory, run the following command.

```sh
uv run --locked jupyter nbconvert --to notebook --execute --output-dir executed examples/*.ipynb
```

## Package and examples

Implementation code lives in `src/inde577_ml/`. Tests live in `tests/`.
Supervised estimators use `fit(X, y)` and `predict(X)`, PCA uses `fit(X)`
and `transform(X)`, and cluster labels are available as `labels_` after
fitting. Inputs are finite numeric feature matrices.

| Algorithm | Import | Notebook |
| --- | --- | --- |
| Ordinary least squares | `inde577_ml.linear_models.LinearRegression` | [Linear regression](examples/01_linear_regression.ipynb) |
| Multinomial logistic regression | `inde577_ml.linear_models.LogisticRegression` | [Wine classification](examples/02_classification.ipynb) |
| K-nearest neighbors | `inde577_ml.neighbors.KNNClassifier` | [Wine classification](examples/02_classification.ipynb) |
| Multilayer perceptron | `inde577_ml.neural_networks.MLPClassifier` | [Neural network](examples/03_neural_network.ipynb) |
| Classification tree | `inde577_ml.trees.DecisionTreeClassifier` | [Trees and ensembles](examples/04_trees_and_ensembles.ipynb) |
| Regression tree | `inde577_ml.trees.DecisionTreeRegressor` | [Trees and ensembles](examples/04_trees_and_ensembles.ipynb) |
| Random forest | `inde577_ml.ensembles.RandomForestClassifier` | [Trees and ensembles](examples/04_trees_and_ensembles.ipynb) |
| AdaBoost (SAMME) | `inde577_ml.ensembles.AdaBoostClassifier` | [Trees and ensembles](examples/04_trees_and_ensembles.ipynb) |
| PCA | `inde577_ml.decomposition.PCA` | [PCA and clustering](examples/05_pca_and_clustering.ipynb) |
| K-means | `inde577_ml.clustering.KMeans` | [PCA and clustering](examples/05_pca_and_clustering.ipynb) |
| DBSCAN | `inde577_ml.clustering.DBSCAN` | [PCA and clustering](examples/05_pca_and_clustering.ipynb) |

## Tests and reproducibility

```sh
uv run --locked pytest -q
uv run --locked ruff check src tests
```

The test suite covers known solutions, reference comparisons, fitted-state
and input contracts, deterministic seeds, and notebook structure. GitHub
Actions is configured to install the locked dependencies and run these
checks on pushes and pull requests. CI also executes all five notebooks
in a clean checkout. The notebooks record their split and
model seeds and fit preprocessing on training data before using held-out
rows. See [data provenance](data/README.md) for source citations, licensing,
and loader details.

## Limitations

These are dense, in-memory implementations for small teaching examples.
KNN scans its training data at prediction time, DBSCAN compares all pairs
of observations during fitting, and the logistic and neural classifiers
use full-batch gradient descent with a fixed update count. The notebook
results describe the sampled datasets and fixed experimental settings.
Performance on different writers, populations, or production conditions
requires separate evaluation.
