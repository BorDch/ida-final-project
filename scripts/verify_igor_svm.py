"""Audit Igor's archived SVM margins and fold metrics without fitting estimators."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from secom_baselines.data import load_verified_data
from secom_baselines.experiment import split_indices


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/imputation_study"


def verify() -> dict[str, int]:
    """Check fold membership, labels, metrics and seed aggregation."""

    _, labels, _, manifest = load_verified_data(
        ROOT / "data/raw", ROOT / "data/manifest.json"
    )
    development, _ = split_indices(
        labels, ROOT / "data/splits/indices.json", manifest["split_sha256"]
    )
    truth = labels.iloc[development].to_numpy()
    folds = {
        fold: validation
        for fold, (_, validation) in enumerate(
            StratifiedKFold(5, shuffle=True, random_state=42).split(development, truth),
            start=1,
        )
    }
    scores = pd.read_csv(RESULTS / "svm_oof.csv.gz", float_precision="round_trip")
    saved = pd.read_csv(RESULTS / "svm_seed_folds.csv", float_precision="round_trip")
    keys = ["fold", "scenario", "method", "seed"]
    groups = scores.groupby(keys, dropna=False)
    assert not saved.duplicated(keys).any()
    assert len(groups) == len(saved)

    for row in saved.itertuples():
        same_seed = scores.seed.isna() if pd.isna(row.seed) else scores.seed.eq(row.seed)
        part = scores.loc[
            scores.fold.eq(row.fold) & scores.scenario.eq(row.scenario)
            & scores.method.eq(row.method) & same_seed
        ]
        validation = folds[row.fold]
        np.testing.assert_array_equal(part.row_index, development[validation])
        np.testing.assert_array_equal(part.y_true, truth[validation])
        np.testing.assert_array_equal(part.prediction, part.decision_margin > 0)
        actual = (
            average_precision_score(part.y_true, part.decision_margin),
            roc_auc_score(part.y_true, part.decision_margin),
            balanced_accuracy_score(part.y_true, part.prediction),
        )
        np.testing.assert_allclose(
            actual, (row.average_precision, row.roc_auc, row.balanced_accuracy),
            rtol=0, atol=1e-12,
        )
        assert tuple(confusion_matrix(part.y_true, part.prediction).ravel()) == (
            row.tn, row.fp, row.fn, row.tp
        )

    by_fold = saved.groupby(keys[:-1]).average_precision.mean().sort_index()
    archived = pd.read_csv(RESULTS / "svm_folds.csv").set_index(keys[:-1]).sort_index()
    pd.testing.assert_series_equal(by_fold, archived.average_precision, atol=1e-12, rtol=0)
    summary = pd.read_csv(RESULTS / "svm_summary.csv").set_index(keys[1:3]).sort_index()
    by_scenario = by_fold.groupby(level=keys[1:3]).agg(["mean", "std"])
    np.testing.assert_allclose(
        by_scenario, summary[["average_precision_mean", "average_precision_std"]],
        rtol=0, atol=1e-12,
    )
    return {"prediction_rows": len(scores), "seed_fold_records": len(saved),
            "fold_records": len(archived), "summary_records": len(summary),
            "holdout_prediction_rows": 0}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
