"""Synthetic boundary checks for the independent sklearn KNN reference."""

import numpy as np
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def test_validation_mutation_does_not_change_knn_fit_state() -> None:

    training = np.array([
        [0.0, 1.0, np.nan],
        [1.0, 3.0, np.nan],
        [2.0, 5.0, np.nan],
    ])
    transformer = Pipeline([
        ("pre_distance_scale", StandardScaler()),
        ("impute", KNNImputer(
            n_neighbors=2, weights="uniform", metric="nan_euclidean",
            keep_empty_features=True,
        )),
    ]).fit(training)
    scaler_mean = transformer.named_steps["pre_distance_scale"].mean_.copy()
    reference_rows = transformer.named_steps["impute"]._fit_X.copy()

    ordinary = transformer.transform(np.array([[1.0, np.nan, np.nan]]))
    extreme = transformer.transform(np.array([[100000.0, np.nan, np.nan]]))

    np.testing.assert_array_equal(
        transformer.named_steps["pre_distance_scale"].mean_, scaler_mean
    )
    np.testing.assert_array_equal(
        transformer.named_steps["impute"]._fit_X, reference_rows
    )
    assert ordinary.shape == extreme.shape == (1, 3)
    assert np.isfinite(ordinary).all() and np.isfinite(extreme).all()
    assert ordinary[0, 2] == extreme[0, 2] == 0.0


def test_knn_schema_is_fixed_by_training_fold() -> None:

    training = np.array([[0.0, np.nan], [1.0, 2.0], [2.0, 4.0]])
    transformer = Pipeline([
        ("pre_distance_scale", StandardScaler()),
        ("impute", KNNImputer(
            n_neighbors=2, weights="uniform", metric="nan_euclidean",
            keep_empty_features=True,
        )),
    ]).fit(training)

    first = transformer.transform(np.array([[np.nan, 3.0]]))
    second = transformer.transform(np.array([[3.0, np.nan]]))

    assert first.shape == second.shape == (1, 2)
    assert np.isfinite(first).all() and np.isfinite(second).all()
