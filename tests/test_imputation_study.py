"""Regression checks for single-pass sensor copies and residual imputation."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from scripts.secom_imputers import DonorFirstImputer, copy_available, training_donors


def test_training_donors_recheck_equality_variation_and_overlap() -> None:

    values = np.arange(105, dtype=float)
    train = pd.DataFrame({name: values.copy() for name in "abcdef"})
    train.loc[0:4, "b"] = np.nan
    train.loc[0:5, "c"] = np.nan
    train.loc[104, "e"] = -1
    train["f"] = 1.0
    train["g"] = 1.0
    pairs = pd.DataFrame({"sensor": ["a"] * 4 + ["f"], "partner": ["b", "c", "d", "e", "g"]})

    assert training_donors(train, pairs) == {0: [3, 1]}


def test_donors_use_original_readings_only() -> None:

    values = np.array([[np.nan, np.nan, 3.], [np.nan, 2., 4.]])
    copied = copy_available(values, {1: [2], 0: [1]})

    np.testing.assert_array_equal(copied, [[np.nan, 3., 3.], [2., 2., 4.]])
    assert np.isnan(values[0, 1])


@pytest.mark.parametrize("method", ["median", "knn", "hot_deck"])
def test_donor_first_preserves_observations_copies_and_width(method: str) -> None:

    train = np.array([[1., 1., np.nan], [3., 3., np.nan], [np.nan, 99., np.nan]])
    validation = np.array([[np.nan, 19., 8.], [3., np.nan, np.nan]])
    transformer = clone(DonorFirstImputer(method, {0: [1]})).fit(train)
    result = transformer.transform(validation, row_ids=np.array([9, 20]))

    np.testing.assert_array_equal(result[0], [19., 19., 8.])
    np.testing.assert_array_equal(result[1, [0, 2]], [3., 0.])
    assert result.shape == validation.shape
    assert np.isfinite(result).all()


def test_residuals_fit_after_copying_training_donors() -> None:

    train = np.array([[1., 1.], [np.nan, 10.], [np.nan, 100.]])
    query = np.array([[np.nan, np.nan]])
    donors = {0: [1]}

    median = DonorFirstImputer("median", donors).fit(train)
    knn = DonorFirstImputer("knn", donors).fit(train)
    hot_deck = DonorFirstImputer("hot_deck", donors).fit(train)
    assert median.transform(query)[0, 0] == 10.
    np.testing.assert_allclose(knn.residual_.scale_.mean_, [37., 37.])
    np.testing.assert_array_equal(hot_deck.residual_.pools[0], [1., 10., 100.])


def test_hot_deck_draws_are_keyed_to_row_and_feature() -> None:

    train = np.arange(300, dtype=float).reshape(100, 3)
    query = np.full((30, 3), np.nan)
    ids = np.arange(200, 230)
    model = DonorFirstImputer("hot_deck", {}, seed=43).fit(train)
    result = model.transform(query, row_ids=ids)
    np.testing.assert_array_equal(result[::-1], model.transform(query[::-1], row_ids=ids[::-1]))
    np.testing.assert_array_equal(result[:7], model.transform(query[:7], row_ids=ids[:7]))

    query[:, 0] = 777.
    changed = model.transform(query, row_ids=ids)
    np.testing.assert_array_equal(result[:, 1:], changed[:, 1:])
    for j in range(3):
        assert np.isin(result[:, j], train[:, j]).all()

    other = DonorFirstImputer("hot_deck", {}, seed=44).fit(train)
    assert not np.array_equal(other.transform(query, row_ids=ids)[:, 1:], result[:, 1:])
    with pytest.raises(ValueError, match="distinct nonnegative integer"):
        model.transform(query, row_ids=np.zeros(len(query), dtype=int))
    with pytest.raises(ValueError, match="distinct nonnegative integer"):
        model.transform(query)
