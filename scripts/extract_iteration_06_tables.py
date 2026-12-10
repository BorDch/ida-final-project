"""Extract report table values from verified saved results without fitting."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from verify_iteration_06 import DEEP, ROOT, verify


def fold_summary(frame: pd.DataFrame, key: str) -> list[dict]:
    """Return mean, sample SD and aggregate decisions by named workflow."""

    rows = []
    for name, group in frame.groupby(key, sort=False):
        row = {key: name, "folds": len(group)}
        for metric in ("average_precision", "roc_auc", "balanced_accuracy"):
            if metric in group:
                row[f"{metric}_mean"] = float(group[metric].mean())
                row[f"{metric}_sample_sd"] = float(group[metric].std(ddof=1))
        for count in ("tp", "fp", "tn", "fn"):
            if count in group:
                row[count] = int(group[count].sum())
        rows.append(row)
    return rows


def extract() -> dict:
    """Validate saved predictions, then extract all report-facing values."""

    audit = verify()
    baseline = pd.read_csv(ROOT / "results/cv_folds.csv")
    batch_2 = pd.read_csv(ROOT / "results/experiments/batch_002/fold_results.csv")
    selected = {"E02", "E03", "E05", "R03", "F08", "N04"}
    nested = json.loads((DEEP / "nested_folds.json").read_text())
    pca = pd.read_csv(DEEP / "pca_downstream.csv")
    temporal = pd.read_csv(DEEP / "temporal_windows.csv")
    calibration = pd.read_csv(DEEP / "calibration_folds.csv")
    references = pd.read_csv(DEEP / "outer_reference_folds.csv")
    values = {
        "audit": audit,
        "baseline": {
            "source": ["results/cv_folds.csv", "results/oof_probabilities.csv"],
            "protocol": "seed-42 shuffled stratified five-fold development CV",
            "rows": fold_summary(baseline, "model"),
        },
        "exploratory_batch_2": {
            "source": ["results/experiments/batch_002/fold_results.csv",
                       "results/experiments/batch_002/oof_predictions.csv",
                       "results/experiments/batch_002/candidate_manifest.json"],
            "protocol": "same seed-42 development folds; screened candidates",
            "rows": fold_summary(batch_2[batch_2.candidate_id.isin(selected)],
                                 "candidate_id"),
        },
        "nested": {
            "source": ["results/experiments/deep_validation_001/nested_folds.json",
                       "results/experiments/deep_validation_001/nested_oof.csv"],
            "protocol": "five outer seed-20260401 folds, inner three-fold AP selection",
            "selected": [row["selected"] for row in nested],
            "outer_ap": [row["metrics"]["ap"] for row in nested],
            "outer_auc": [row["metrics"]["roc_auc"] for row in nested],
            "mean_ap": float(np.mean([row["metrics"]["ap"] for row in nested])),
            "sample_sd_ap": float(np.std([row["metrics"]["ap"] for row in nested], ddof=1)),
            "mean_auc": float(np.mean([row["metrics"]["roc_auc"] for row in nested])),
            "sample_sd_auc": float(np.std([row["metrics"]["roc_auc"] for row in nested], ddof=1)),
        },
        "pca": {
            "source": ["results/experiments/deep_validation_001/pca_descriptive.json",
                       "results/experiments/deep_validation_001/pca_fold_dimensions.csv",
                       "results/experiments/deep_validation_001/pca_downstream.csv"],
            "protocol": "development descriptive spectrum; training-fold PCA classification",
            "descriptive": json.loads((DEEP / "pca_descriptive.json").read_text()),
            "downstream": [
                {"rule": rule, "dimension_min": int(group.dimension.min()),
                 "dimension_max": int(group.dimension.max()),
                 "ap_mean": float(group.ap.mean()),
                 "ap_sample_sd": float(group.ap.std(ddof=1))}
                for rule, group in pca.groupby("rule")
            ],
        },
        "decisions": {
            "source": ["results/experiments/deep_validation_001/nested_folds.json",
                       "results/experiments/deep_validation_001/nested_oof.csv"],
            "protocol": "default versus outer-training inner-OOF BA threshold",
            "rows": [
                {"rule": rule,
                 **{count: int(sum(row[key][count] for row in nested))
                    for count in ("tp", "fp", "tn", "fn")},
                 **{f"{metric}_mean": float(np.mean([row[key][metric]
                                                     for row in nested]))
                    for metric in ("precision", "recall", "balanced_accuracy",
                                   "mcc", "predicted_positive_rate")}}
                for rule, key in (("default", "metrics"),
                                  ("training_threshold", "threshold_metrics"))
            ],
        },
        "review_budgets": {
            "source": ["results/experiments/deep_validation_001/nested_folds.json",
                       "results/experiments/deep_validation_001/nested_oof.csv"],
            "protocol": "fold-local ceiling and original-ID tie rule",
            "rows": [
                {"fraction": fraction,
                 "reviewed": int(sum(row["metrics"][f"top_{label}_k"]
                                     for row in nested)),
                 "defects_found": int(sum(row["metrics"][f"top_{label}_tp"]
                                           for row in nested)),
                 "precision_mean": float(np.mean([
                     row["metrics"][f"precision_at_top_{label}"] for row in nested])),
                 "recall_mean": float(np.mean([
                     row["metrics"][f"recall_at_top_{label}"] for row in nested]))}
                for fraction, label in ((0.05, "05"), (0.10, "10"), (0.20, "20"))
            ],
        },
        "temporal": {
            "source": ["results/experiments/deep_validation_001/temporal_windows.csv",
                       "results/experiments/deep_validation_001/temporal_predictions.csv"],
            "protocol": "chronological development-only windows",
            "rows": temporal.to_dict("records"),
        },
        "calibration": {
            "source": ["results/experiments/deep_validation_001/calibration_folds.csv",
                       "results/experiments/deep_validation_001/calibration_oof.csv"],
            "protocol": "fixed E05, outer folds, training-only full-pipeline sigmoid",
            "rows": [
                {"method": method,
                 **{f"{metric}_mean": float(group[metric].mean())
                    for metric in ("brier", "log_loss", "ap")}}
                for method, group in calibration.groupby("method")
            ],
        },
        "outer_references": {
            "source": ["results/experiments/deep_validation_001/outer_reference_folds.csv",
                       "results/experiments/deep_validation_001/outer_reference_oof.csv"],
            "protocol": "fixed candidate paired diagnostics on nested outer folds",
            "rows": [
                {"candidate_id": candidate_id, "ap_mean": float(group.ap.mean()),
                 "ap_sample_sd": float(group.ap.std(ddof=1)),
                 "roc_auc_mean": float(group.roc_auc.mean())}
                for candidate_id, group in references.groupby("candidate_id")
            ],
        },
    }
    return values


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    encoded = json.dumps(extract(), indent=2, allow_nan=False) + "\n"
    if arguments.output:
        with arguments.output.open("x") as destination:
            destination.write(encoded)
    else:
        print(encoded, end="")
