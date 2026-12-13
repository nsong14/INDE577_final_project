# Data provenance

## Diabetes progression

[Scikit-learn's diabetes dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset)
contains 442 observations and ten baseline variables. It cites the [NCSU data
page](https://www4.stat.ncsu.edu/~boos/var.select/diabetes.html) and Efron et al.,
*Least Angle Regression* (2004). The continuous target measures disease
progression one year after baseline.

The [linear regression](../examples/01_linear_regression.ipynb) and
[trees and ensembles](../examples/04_trees_and_ensembles.ipynb) notebooks load the bundled copy with `load_diabetes(scaled=False)`. This requires
scikit-learn and no separate download. The source documentation does not
identify a dataset-specific redistribution license. This project does not
redistribute the raw files. The small historical sample and limited cohort
metadata constrain claims about other populations and demographic subgroups.

## Wine cultivar recognition

[Aeberhard and Forina's Wine dataset](https://archive.ics.uci.edu/dataset/109/wine)
contains chemical measurements for 178 wines from three cultivars grown in
one region of Italy. UCI lists the dataset under CC BY 4.0.
The [classification](../examples/02_classification.ipynb),
[trees and ensembles](../examples/04_trees_and_ensembles.ipynb), and
[PCA and clustering](../examples/05_pca_and_clustering.ipynb) notebooks use
scikit-learn's bundled `load_wine()` copy, which requires no separate
download. The narrow geographic sample limits claims about wines from other
regions or production conditions.

## Optical recognition of handwritten digits

[Alpaydin and Kaynak (1998)](https://doi.org/10.24432/C50P49) contributed this
dataset to UCI, which lists it under CC BY 4.0. The
[neural network notebook](../examples/03_neural_network.ipynb) uses
scikit-learn's bundled `load_digits()` copy of the original test subset.
It contains 1,797 images represented as 64 intensity features, with one
digit label per image. The loader requires no separate download. The
notebook draws its own train and test rows from this bundled subset.
Writer metadata are unavailable in the loader, which prevents a
writer-disjoint evaluation.
