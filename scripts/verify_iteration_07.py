"""Independently audit the single corrected PCA fold and prior artifacts."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from secom_baselines.data import load_verified_data, sha256_file
from secom_baselines.experiment import split_indices
from verify_iteration_06 import DEEP, verify as verify_prior


ROOT = Path("portable_evidence/results/experiments/pca_correction_001"
            if os.environ.get("SECOM_PORTABLE_EVIDENCE") == "1"
            else "results/experiments/pca_correction_001")


def verify() -> dict:
    """Check corrected metrics, fold isolation, hashes, and legacy integrity."""

    prior = verify_prior()
    result = json.loads((ROOT / "fold_1_result.json").read_text())
    predictions = pd.read_csv(ROOT / "fold_1_predictions.csv", float_precision="round_trip")
    fingerprints = json.loads((ROOT / "fingerprints.json").read_text())
    for name, digest in fingerprints.items():
        assert sha256_file(ROOT / name) == digest

    X, y, _, manifest = load_verified_data(Path("data/raw"), Path("data/manifest.json"))
    development, holdout = split_indices(
        y, Path("data/splits/indices.json"), manifest["split_sha256"]
    )
    train, validation = next(StratifiedKFold(
        n_splits=5, shuffle=True, random_state=42
    ).split(X.iloc[development], y.iloc[development]))
    assert result["training_row_indices"] == development[train].tolist()
    assert result["validation_row_indices"] == development[validation].tolist()
    assert predictions.row_index.tolist() == development[validation].tolist()
    assert not set(predictions.row_index) & set(holdout)
    assert not set(predictions.row_index) & set(result["training_row_indices"])
    assert (predictions.y_true.to_numpy() == y.iloc[development[validation]].to_numpy()).all()
    assert result["data_hashes"] == manifest["files"]
    assert result["split_sha256"] == manifest["split_sha256"]
    assert (result["old_sample_covariance_dimension"],
            result["exact_correlation_dimension"]) == (116, 115)

    truth = predictions.y_true.to_numpy()
    scores = predictions.score.to_numpy()
    decisions = predictions.default_prediction.to_numpy()
    metrics = result["corrected_metrics"]
    for name, actual in (
        ("ap", average_precision_score(truth, scores)),
        ("roc_auc", roc_auc_score(truth, scores)),
        ("balanced_accuracy", balanced_accuracy_score(truth, decisions)),
    ):
        assert np.isclose(metrics[name], actual, atol=1e-12)
    tn, fp, fn, tp = confusion_matrix(truth, decisions, labels=[0, 1]).ravel()
    assert [metrics[key] for key in ("tn", "fp", "fn", "tp")] == [tn, fp, fn, tp]

    old = pd.read_csv(DEEP / "pca_downstream.csv")
    kaiser = old.loc[old.rule == "kaiser"].sort_values("fold").ap.to_numpy()
    assert np.isclose(kaiser[0], result["old_sample_covariance_ap"])
    kaiser[0] = metrics["ap"]
    return {
        "status": "passed", "corrected_fold_ap": metrics["ap"],
        "corrected_fold_roc_auc": metrics["roc_auc"],
        "corrected_mean_ap": float(kaiser.mean()),
        "corrected_sample_sd_ap": float(kaiser.std(ddof=1)),
        "prior_fingerprint_checks": prior["prior_fingerprint_checks"],
        "new_fingerprint_checks": len(fingerprints),
        "holdout_prediction_rows": prior["holdout_prediction_rows"],
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
