"""Synthetic-only checks for the proposed transformer interface."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import NotFittedError

from examples.median_imputer import ExampleMedianImputer


def test_example_is_cloneable_with_parameters() -> None:

    original = ExampleMedianImputer(add_indicator=True)
    copied = clone(original)

    assert copied is not original
    assert copied.get_params() == {"add_indicator": True}
    assert not hasattr(copied, "imputer_")
    assert copied.set_params(add_indicator=False).get_params() == {"add_indicator": False}


def test_fit_transform_and_new_rows_use_training_state() -> None:

    train = np.array([[1.0, np.nan], [3.0, 2.0], [5.0, 4.0]])
    validation = np.array([[np.nan, 1000.0], [7.0, np.nan]])
    imputer = ExampleMedianImputer()

    with pytest.raises(NotFittedError):
        imputer.transform(validation)

    assert imputer.fit(train) is imputer
    before = imputer.imputer_.statistics_.copy()
    transformed = imputer.transform(validation)

    np.testing.assert_array_equal(transformed, [[3.0, 1000.0], [7.0, 3.0]])
    np.testing.assert_array_equal(imputer.imputer_.statistics_, before)
    np.testing.assert_array_equal(imputer.fit_transform(train), imputer.transform(train))
    assert transformed.shape == (2, 2)


def test_indicator_columns_and_all_missing_column_keep_stable_order() -> None:

    train = np.array([[1.0, np.nan, np.nan], [3.0, 2.0, np.nan]])
    validation = np.array([[np.nan, 8.0, 9.0], [7.0, np.nan, np.nan]])
    imputer = ExampleMedianImputer(add_indicator=True).fit(train)

    first = imputer.transform(validation)
    second = imputer.transform(validation)

    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first, [[2.0, 8.0, 9.0, 0.0, 0.0], [7.0, 2.0, 0.0, 1.0, 1.0]])
    assert first.shape == (2, 5)


def test_invalid_input_and_pipeline_compatibility() -> None:

    imputer = ExampleMedianImputer().fit(np.array([[1.0, np.nan], [3.0, 2.0]]))

    with pytest.raises(ValueError, match="Expected 2 features"):
        imputer.transform([[1.0]])

    with pytest.raises(ValueError, match="Infinite"):
        imputer.transform([[1.0, np.inf]])

    with pytest.raises(ValueError, match="2D"):
        imputer.transform([1.0, 2.0])

    X = np.array([[1.0, np.nan], [2.0, 1.0], [3.0, np.nan], [4.0, 2.0]])
    y = np.array([0, 0, 1, 1])
    pipeline = Pipeline([
        ("impute", ExampleMedianImputer()),
        ("classifier", LogisticRegression()),
    ])

    assert clone(pipeline).fit(X, y).predict([[2.5, np.nan]]).shape == (1,)


def test_example_uses_only_each_cv_training_fold() -> None:

    X = np.array([
        [1.0, 1.0],
        [2.0, np.nan],
        [3.0, 2.0],
        [4.0, 3.0],
        [5.0, 4.0],
        [1000.0, 5.0],
    ])
    y = np.array([0, 0, 0, 1, 1, 1])
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    pipeline = Pipeline([
        ("impute", ExampleMedianImputer()),
        ("classifier", LogisticRegression()),
    ])

    for train, validation in cv.split(X, y):
        fitted = clone(pipeline).fit(X[train], y[train])
        fitted_medians = fitted.named_steps["impute"].imputer_.statistics_
        expected_medians = np.nanmedian(X[train], axis=0)

        np.testing.assert_array_equal(fitted_medians, expected_medians)
        assert fitted.predict(X[validation]).shape == (len(validation),)
