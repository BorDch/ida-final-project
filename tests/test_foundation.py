from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from secom_baselines.data import load_data
from secom_baselines.experiment import models, run_cv, selected_original_feature, split_indices


def test_raw_shape_labels_and_timestamp(tmp_path: Path) -> None:

    raw = tmp_path / "raw"
    raw.mkdir()
    values = np.zeros((1567, 590))
    values[0, 0] = np.nan
    np.savetxt(raw / "secom.data", values, fmt="%g")
    labels = [
        '1 "19/07/2008 11:55:00"' if i < 104 else '-1 "19/07/2008 11:55:00"'
        for i in range(1567)
    ]
    (raw / "secom_labels.data").write_text("\n".join(labels) + "\n")
    X, y, timestamps = load_data(raw)
    assert X.shape == (1567, 590)
    assert y.sum() == 104 and set(y.unique()) == {0, 1}
    assert X.isna().sum().sum() == 1
    assert timestamps.iloc[0] == "19/07/2008 11:55:00"
    assert "timestamp" not in X.columns
    invalid_labels = ['0 "19/07/2008 11:55:00"'] + labels[1:]
    (raw / "secom_labels.data").write_text("\n".join(invalid_labels) + "\n")

    with pytest.raises(ValueError, match="labels"):
        load_data(raw)


def test_split_is_deterministic_disjoint_and_reused(tmp_path: Path) -> None:

    y = pd.Series([0] * 1463 + [1] * 104)
    path = tmp_path / "indices.json"
    dev, test = split_indices(y, path)
    assert len(dev) == 1253 and len(test) == 314
    assert set(dev).isdisjoint(test)
    assert np.array_equal(np.sort(np.r_[dev, test]), np.arange(1567))
    assert abs(y.iloc[dev].mean() - y.iloc[test].mean()) < 0.01
    assert np.array_equal(dev, split_indices(y, path)[0])


def test_preprocessing_fits_training_rows_only() -> None:

    X_train = pd.DataFrame({"varying": [1.0, np.nan, 3.0, 5.0], "constant": [4.0] * 4})
    y_train = pd.Series([0, 0, 1, 1])
    X_validation = pd.DataFrame({"varying": [1000.0], "constant": [999.0]})
    fitted = models()["logistic_regression"].fit(X_train, y_train)
    assert fitted.named_steps["impute"].statistics_[0] == 3.0
    assert fitted.named_steps["filter"].get_support().tolist() == [True, False]
    assert fitted.named_steps["scale"].mean_[0] == 3.0
    assert fitted.predict_proba(X_validation).shape == (1, 2)


def test_fold_diagnostics_and_oof_cover_development_once() -> None:

    rng = np.random.default_rng(42)
    X = pd.DataFrame({
        "constant": np.ones(50),
        "signal": np.r_[np.zeros(40), np.ones(10)] + rng.normal(0, 0.05, 50),
        "noise": rng.normal(size=50),
    })
    y = pd.Series([0] * 40 + [1] * 10)
    development = np.r_[np.arange(32), np.arange(40, 48)]  # 32 negatives and 8 positives
    fitted = models()["single_attribute_logistic"].fit(X.iloc[development], y.iloc[development])
    assert selected_original_feature(fitted) == 1
    holdout = np.asarray(sorted(set(range(50)) - set(development)))
    folds, _, oof = run_cv(X, y, development, holdout)

    assert len(folds) == 25 and len(oof) == 5 * len(development)
    assert set(oof.row_index) == set(development)
    assert not set(oof.row_index) & (set(range(50)) - set(development))
    for model, group in oof.groupby("model"):
        assert group.row_index.is_unique, model

    for row in folds.itertuples(index=False):
        assert row.tp + row.fp + row.tn + row.fn == 8
        assert row.predicted_positive_rate == (row.tp + row.fp) / 8

    assert folds.loc[folds.model == "single_attribute_logistic", "selected_feature_index"].eq(1).all()
