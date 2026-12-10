"""Guard the fold-fitted median variants used in the integration comparison."""

import numpy as np
from sklearn.impute import SimpleImputer


def test_median_state_is_unaffected_by_validation_values() -> None:

    training = np.array([[1.0, np.nan], [3.0, 4.0], [5.0, 6.0]])
    validation = np.array([[100000.0, np.nan]])
    imputer = SimpleImputer(
        strategy="median", keep_empty_features=True, add_indicator=True
    ).fit(training)
    before = imputer.statistics_.copy()
    first = imputer.transform(validation)
    second = imputer.transform(np.array([[-100000.0, np.nan]]))

    assert np.array_equal(imputer.statistics_, before)
    assert first.shape == second.shape == (1, 3)
    assert first[0, 1] == second[0, 1] == 5.0
    assert first[0, 2] == second[0, 2] == 1.0


def test_indicator_schema_comes_from_training_missingness() -> None:

    training = np.array([[1.0, np.nan, 7.0], [3.0, 4.0, 8.0]])
    imputer = SimpleImputer(
        strategy="median", keep_empty_features=True, add_indicator=True
    ).fit(training)
    validation = np.array([[np.nan, 5.0, np.nan]])
    transformed = imputer.transform(validation)

    assert transformed.shape == (1, 4)
    assert transformed[0, -1] == 0.0
    assert imputer.indicator_.features_.tolist() == [1]
