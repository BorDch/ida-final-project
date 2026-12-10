"""Focused checks of the supplied notebook's extracted preprocessing functions."""

import numpy as np
import pandas as pd

from run_igor_notebook_15 import notebook_functions


def test_exact_donor_requires_training_overlap_and_exact_values() -> None:

    training = pd.DataFrame({
        "sensor_000": np.r_[np.arange(110, dtype=float), np.full(10, np.nan)],
        "sensor_001": np.arange(120, dtype=float),
        "sensor_002": np.arange(120, dtype=float) + 1,
    })
    functions = notebook_functions()
    donors = functions["find_exact_donors"](training)

    assert donors[0] == [1]
    assert 2 not in donors[0]


def test_copy_uses_only_originally_observed_donors() -> None:

    original = np.array([[np.nan, 5.0, np.nan]])
    donors = {0: [1], 2: [0]}
    copied = notebook_functions()["copy_observed_donors"](original, donors)

    assert copied[0, 0] == 5.0
    assert np.isnan(copied[0, 2])
    assert np.isnan(original[0, 0])
