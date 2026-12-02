"""Regression checks for data identity, split guards, and recorded metrics."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from secom_baselines.data import RAW_FILES, load_verified_data, sha256_file, validate_fingerprints
from secom_baselines.experiment import run_cv, split_indices


class RecordFitRows(TransformerMixin, BaseEstimator):
    fit_rows: list[tuple[int, ...]] = []

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "RecordFitRows":

        self.fit_rows.append(tuple(X.index))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:

        return X


def small_data() -> tuple[pd.DataFrame, pd.Series, np.ndarray, np.ndarray]:
    """Return a small binary dataset with a fixed development partition."""

    rng = np.random.default_rng(42)
    X = pd.DataFrame({"a": rng.normal(size=50), "b": rng.normal(size=50)})
    y = pd.Series([0] * 40 + [1] * 10)
    development = np.r_[np.arange(32), np.arange(40, 48)]
    holdout = np.asarray(sorted(set(range(50)) - set(development)))

    return X, y, development, holdout


def test_manifest_detects_changed_file_and_row_order(tmp_path: Path) -> None:

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    for name in RAW_FILES:
        (raw_dir / name).write_text(f"first {name}\nsecond {name}\n")

    manifest = {"files": {name: sha256_file(raw_dir / name) for name in RAW_FILES}}
    validate_fingerprints(raw_dir, manifest)

    (raw_dir / "secom_labels.data").write_text("second secom_labels.data\nfirst secom_labels.data\n")

    with pytest.raises(ValueError, match="fingerprint mismatch for secom_labels.data"):
        validate_fingerprints(raw_dir, manifest)

    (raw_dir / "secom_labels.data").write_text("first secom_labels.data\nchanged secom_labels.data\n")

    with pytest.raises(ValueError, match="fingerprint mismatch for secom_labels.data"):
        validate_fingerprints(raw_dir, manifest)


def test_actual_data_matches_versioned_manifest() -> None:

    root = Path(__file__).resolve().parents[1]
    X, y, _, _ = load_verified_data(root / "data" / "raw", root / "data" / "manifest.json")

    assert X.shape == (1567, 590)
    assert (y == 1).sum() == 104


def test_saved_split_rejects_invalid_indices_labels_and_hash(tmp_path: Path) -> None:

    y = pd.Series([0] * 1463 + [1] * 104)
    path = tmp_path / "indices.json"
    development, holdout = split_indices(y, path)
    expected_hash = sha256_file(path)

    assert np.array_equal(development, split_indices(y, path, expected_hash)[0])

    altered_labels = y.copy()
    altered_labels.iloc[0] = 1
    altered_labels.iloc[-1] = 0

    with pytest.raises(ValueError, match="differs from the seed-42"):
        split_indices(altered_labels, path)

    invalid = {"development": development.tolist(), "test": holdout.tolist()}
    invalid["development"][0] = int(holdout[0])
    path.write_text(json.dumps(invalid))

    with pytest.raises(ValueError, match="fingerprint"):
        split_indices(y, path, expected_hash)

    with pytest.raises(ValueError, match="does not partition"):
        split_indices(y, path)


def test_cv_rejects_holdout_overlap() -> None:

    X, y, development, holdout = small_data()
    mixed = development.copy()
    mixed[0] = holdout[0]

    with pytest.raises(ValueError, match="disjoint partition"):
        run_cv(X, y, mixed, holdout)


def test_cv_fits_preprocessing_on_training_rows_only(monkeypatch: pytest.MonkeyPatch) -> None:

    X, y, development, holdout = small_data()
    RecordFitRows.fit_rows = []

    monkeypatch.setattr(
        "secom_baselines.experiment.models",
        lambda: {
            "dummy": Pipeline([
                ("record_rows", RecordFitRows()),
                ("classifier", DummyClassifier(strategy="prior")),
            ])
        },
    )

    _, _, oof = run_cv(X, y, development, holdout)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    fold_indices = cv.split(X.iloc[development], y.iloc[development])

    for fitted_rows, (train, validation) in zip(RecordFitRows.fit_rows, fold_indices):
        assert set(fitted_rows) == set(development[train])
        assert set(fitted_rows).isdisjoint(development[validation])
        assert set(fitted_rows).isdisjoint(holdout)

    assert len(RecordFitRows.fit_rows) == 5
    assert set(oof.row_index) == set(development)


def test_positive_class_and_metric_known_answers() -> None:

    truth = [0, 0, 1, 1]
    probability_fail = [0.1, 0.4, 0.35, 0.8]

    assert average_precision_score(truth, probability_fail) == pytest.approx(5 / 6)
    assert roc_auc_score(truth, probability_fail) == pytest.approx(0.75)


def test_saved_artifact_metrics_and_partition_are_consistent() -> None:

    root = Path(__file__).resolve().parents[1]
    folds = pd.read_csv(root / "results" / "cv_folds.csv")
    summary = pd.read_csv(root / "results" / "cv_summary.csv")
    oof = pd.read_csv(root / "results" / "oof_probabilities.csv")
    saved = json.loads((root / "data" / "splits" / "indices.json").read_text())
    manifest = json.loads((root / "data" / "manifest.json").read_text())

    assert sha256_file(root / manifest["split_file"]) == manifest["split_sha256"]
    assert len(saved["development"]) == 1253 and len(saved["test"]) == 314
    assert len(oof) == 6265 and len(folds) == 25
    assert not set(oof.row_index) & set(saved["test"])

    for (model, fold), group in oof.groupby(["model", "fold"]):
        row = folds.loc[(folds.model == model) & (folds.fold == fold)].iloc[0]
        truth = group.y_true
        score = group.probability_fail
        prediction = group.prediction_0_5
        tn, fp, fn, tp = confusion_matrix(truth, prediction, labels=[0, 1]).ravel()

        assert row.average_precision == pytest.approx(
            average_precision_score(truth, score), abs=1e-9
        )
        assert row.roc_auc == pytest.approx(roc_auc_score(truth, score), abs=1e-9)
        assert row.balanced_accuracy == pytest.approx(
            balanced_accuracy_score(truth, prediction), abs=1e-9
        )
        assert (row.tp, row.fp, row.tn, row.fn) == (tp, fp, tn, fn)
        assert row.predicted_positive_rate == pytest.approx(prediction.mean(), abs=1e-9)

    computed = folds.groupby("model", as_index=False)[
        ["average_precision", "roc_auc", "balanced_accuracy"]
    ].agg(["mean", "std"])
    computed.columns = [
        "model" if key == "model" else f"{key}_{stat}"
        for key, stat in computed.columns
    ]

    assert_frame_equal(computed, summary, check_exact=False, atol=1e-9, rtol=0)


def test_small_cv_repeats_identically() -> None:

    X, y, development, holdout = small_data()
    first = run_cv(X, y, development, holdout)
    second = run_cv(X, y, development, holdout)

    for earlier, later in zip(first, second):
        assert_frame_equal(earlier, later)
