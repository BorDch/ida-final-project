"""Read-only recomputation of SECOM evidence for report consolidation."""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from secom_baselines.data import load_verified_data, sha256_file
from secom_baselines.dimensionality import dimension_criteria
from secom_baselines.experiment import split_indices


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / ("portable_evidence/results/experiments"
                   if os.environ.get("SECOM_PORTABLE_EVIDENCE") == "1"
                   else "results/experiments")
DEEP = EVIDENCE / "deep_validation_001"
BATCH_1 = EVIDENCE / "batch_001"
BATCH_2 = EVIDENCE / "batch_002"


def check_close(actual: float, saved: float, tolerance: float = 1e-10) -> None:
    """Fail on a metric discrepancy while allowing saved decimal rounding."""

    if not math.isfinite(actual) or abs(actual - saved) > tolerance:
        raise ValueError(f"Metric mismatch: recomputed {actual}, saved {saved}")


def top_k(truth: np.ndarray, scores: np.ndarray,
          row_ids: np.ndarray, fraction: float) -> tuple[int, int, float, float]:
    """Use the frozen fold-local ceiling and original-ID tie rule."""

    count = math.ceil(fraction * len(truth))
    order = np.lexsort((row_ids, -scores))
    found = int(truth[order[:count]].sum())
    return count, found, found / count, found / int(truth.sum())


def check_fold(part: pd.DataFrame, saved: dict,
               score_column: str, decision_column: str,
               ap_name: str, auc_name: str) -> None:
    """Recompute score and decision metrics from saved row predictions."""

    truth = part.y_true.to_numpy()
    scores = part[score_column].to_numpy()
    decisions = part[decision_column].to_numpy()
    check_close(average_precision_score(truth, scores), float(saved[ap_name]))
    check_close(roc_auc_score(truth, scores), float(saved[auc_name]))
    check_close(balanced_accuracy_score(truth, decisions),
                float(saved["balanced_accuracy"]))
    tn, fp, fn, tp = confusion_matrix(truth, decisions, labels=[0, 1]).ravel()
    for name, value in (("tn", tn), ("fp", fp), ("fn", fn), ("tp", tp)):
        if int(saved[name]) != int(value):
            raise ValueError(f"Confusion mismatch: {name}")


def verify() -> dict:
    """Check source identity, all reported folds, and evaluation boundaries."""

    data_manifest_path = ROOT / "data/manifest.json"
    data_manifest = json.loads(data_manifest_path.read_text())
    X, y, timestamps, _ = load_verified_data(ROOT / "data/raw", data_manifest_path)
    development, holdout = split_indices(
        y, ROOT / "data/splits/indices.json", data_manifest["split_sha256"]
    )
    development_set, holdout_set = set(development), set(holdout)
    assert not development_set & holdout_set
    summary = {
        "dataset": {
            "rows": len(X), "numeric_features": X.shape[1],
            "failures": int(y.sum()), "missing_cells": int(X.isna().sum().sum()),
            "development_rows": len(development),
            "development_failures": int(y.iloc[development].sum()),
            "development_missing_cells": int(X.iloc[development].isna().sum().sum()),
            "holdout_rows": len(holdout),
            "holdout_failures_previously_reported": 21,
            "raw_hashes_match": True, "split_hash_matches": True,
        },
        "baseline_fold_checks": 0, "batch_1_fold_checks": 0,
        "batch_2_fold_checks": 0, "nested_fold_checks": 0,
        "nested_inner_checks": 0, "calibration_fold_checks": 0,
        "temporal_checks": 0, "prior_fingerprint_checks": 0,
    }

    baseline_oof = pd.read_csv(ROOT / "results/oof_probabilities.csv",
                               float_precision="round_trip")
    baseline_folds = pd.read_csv(ROOT / "results/cv_folds.csv")
    for saved in baseline_folds.to_dict("records"):
        part = baseline_oof[(baseline_oof.model == saved["model"]) &
                             (baseline_oof.fold == saved["fold"])]
        check_fold(part, saved, "probability_fail", "prediction_0_5",
                   "average_precision", "roc_auc")
        assert set(part.row_index).issubset(development_set)
        summary["baseline_fold_checks"] += 1
    assert baseline_oof.groupby("model").row_index.nunique().eq(len(development)).all()

    final = BATCH_1 / "reports/20261205T143657Z-2ff102c6"
    batch_1_folds = pd.read_csv(final / "folds.csv")
    attempts = pd.read_csv(final / "attempts.csv")
    assert len(attempts) == 19 and attempts.status.eq("complete").all()
    for attempt in attempts.itertuples():
        # Historical attempt logs contain machine-specific absolute roots.
        # Resolve only the experiment and run IDs within this checkout.
        historical_path = Path(attempt.run_dir)
        run_path = BATCH_1 / historical_path.parts[-2] / historical_path.parts[-1]
        assert run_path.resolve().is_relative_to(BATCH_1.resolve())
        assert run_path.is_dir()
        run = json.loads((run_path / "run.json").read_text())
        assert run["candidate"] == attempt.candidate
        for filename, digest in run["checksums"].items():
            assert sha256_file(run_path / filename) == digest
        predictions = pd.read_csv(run_path / "oof.csv", float_precision="round_trip")
        assert set(predictions.row_index) == development_set
        assert not predictions.row_index.duplicated().any()
        saved_folds = batch_1_folds[batch_1_folds.candidate == attempt.candidate]
        for saved in saved_folds.to_dict("records"):
            part = predictions[predictions.fold == saved["fold"]]
            check_fold(part, saved, "probability_fail", "prediction",
                       "average_precision", "roc_auc")
            summary["batch_1_fold_checks"] += 1

    batch_2_oof = pd.read_csv(BATCH_2 / "oof_predictions.csv",
                               float_precision="round_trip")
    batch_2_folds = pd.read_csv(BATCH_2 / "fold_results.csv")
    for saved in batch_2_folds.to_dict("records"):
        part = batch_2_oof[(batch_2_oof.candidate_id == saved["candidate_id"]) &
                           (batch_2_oof.fold == saved["fold"])]
        check_fold(part, saved, "probability_fail", "prediction",
                   "average_precision", "roc_auc")
        for fraction, label in ((0.05, "05"), (0.10, "10"), (0.20, "20")):
            values = top_k(part.y_true.to_numpy(), part.probability_fail.to_numpy(),
                           part.row_index.to_numpy(), fraction)
            for name, value in zip((f"top_{label}_k", f"top_{label}_tp",
                                    f"precision_at_top_{label}",
                                    f"recall_at_top_{label}"), values):
                check_close(float(value), float(saved[name]))
        summary["batch_2_fold_checks"] += 1
    assert batch_2_oof.groupby("candidate_id").row_index.nunique().eq(len(development)).all()
    assert not set(batch_2_oof.row_index) & holdout_set

    deep_folds = json.loads((DEEP / "nested_folds.json").read_text())
    deep_oof = pd.read_csv(DEEP / "nested_oof.csv", float_precision="round_trip")
    inner = pd.read_csv(DEEP / "nested_inner_oof_verified.csv",
                        float_precision="round_trip")
    inner_results = pd.read_csv(DEEP / "nested_inner.csv")
    for saved in deep_folds:
        number = saved["outer_fold"]
        plan = json.loads((DEEP / f"nested_fold_{number}_plan.json").read_text())
        train, valid = set(plan["outer_train_ids"]), set(plan["outer_validation_ids"])
        assert train.isdisjoint(valid) and train | valid == development_set
        for inner_plan in plan["inner"]:
            inner_train = set(inner_plan["train_ids"])
            inner_valid = set(inner_plan["validation_ids"])
            assert inner_train.isdisjoint(inner_valid)
            assert inner_train | inner_valid == train
        part = deep_oof[deep_oof.outer_fold == number]
        assert set(part.row_index) == valid
        for metric_name, decision in (("metrics", "default_prediction"),
                                      ("threshold_metrics", "threshold_prediction")):
            check_fold(part, saved[metric_name], "score", decision, "ap", "roc_auc")
            predicted = part[decision].to_numpy()
            metrics = saved[metric_name]
            check_close(precision_score(part.y_true, predicted, zero_division=0),
                        metrics["precision"])
            check_close(recall_score(part.y_true, predicted, zero_division=0),
                        metrics["recall"])
            check_close(matthews_corrcoef(part.y_true, predicted), metrics["mcc"])
            check_close(float(predicted.mean()), metrics["predicted_positive_rate"])
        for fraction, label in ((0.05, "05"), (0.10, "10"), (0.20, "20")):
            values = top_k(part.y_true.to_numpy(), part.score.to_numpy(),
                           part.row_index.to_numpy(), fraction)
            for name, value in zip((f"top_{label}_k", f"top_{label}_tp",
                                    f"precision_at_top_{label}",
                                    f"recall_at_top_{label}"), values):
                check_close(float(value), float(saved["metrics"][name]))
        summary["nested_fold_checks"] += 1
    assert set(deep_oof.row_index) == development_set
    assert not deep_oof.row_index.duplicated().any()
    selected_frequency = pd.Series([fold["selected"] for fold in deep_folds]).value_counts()
    assert selected_frequency.to_dict() == {"E03": 3, "E05": 1, "R03": 1}
    summary["nested_selection_frequency"] = selected_frequency.to_dict()
    for saved in inner_results.itertuples():
        part = inner[(inner.outer_fold == saved.outer_fold) &
                     (inner.inner_fold == saved.inner_fold) &
                     (inner.candidate_id == saved.candidate_id)]
        check_close(average_precision_score(part.y_true, part.score), saved.ap)
        summary["nested_inner_checks"] += 1

    calibration = pd.read_csv(DEEP / "calibration_oof.csv", float_precision="round_trip")
    for saved in pd.read_csv(DEEP / "calibration_folds.csv").itertuples():
        part = calibration[(calibration.outer_fold == saved.outer_fold) &
                           (calibration.method == saved.method)]
        check_close(brier_score_loss(part.y_true, part.score), saved.brier)
        check_close(log_loss(part.y_true, part.score, labels=[0, 1]), saved.log_loss)
        check_close(average_precision_score(part.y_true, part.score), saved.ap)
        summary["calibration_fold_checks"] += 1
    temporal = pd.read_csv(DEEP / "temporal_predictions.csv", float_precision="round_trip")
    for saved in pd.read_csv(DEEP / "temporal_windows.csv").itertuples():
        part = temporal[(temporal.window == saved.window) &
                        (temporal.candidate_id == saved.candidate_id)]
        check_close(average_precision_score(part.y_true, part.score), saved.ap)
        check_close(roc_auc_score(part.y_true, part.score), saved.roc_auc)
        summary["temporal_checks"] += 1
    assert not set(temporal.row_index) & holdout_set

    references = pd.read_csv(DEEP / "outer_reference_folds.csv")
    reference_oof = pd.read_csv(DEEP / "outer_reference_oof.csv",
                                float_precision="round_trip")
    for saved in references.itertuples():
        part = reference_oof[(reference_oof.outer_fold == saved.outer_fold) &
                             (reference_oof.candidate_id == saved.candidate_id)]
        check_close(average_precision_score(part.y_true, part.score), saved.ap)
        check_close(roc_auc_score(part.y_true, part.score), saved.roc_auc)
    pairs = references.pivot(index="outer_fold", columns="candidate_id", values="ap")
    assert (pairs.E02 > pairs.E05).all()
    assert (pairs.E05 > pairs.R03).all()
    summary["outer_reference_fold_checks"] = len(references)
    summary["paired_e05_minus_e02"] = (pairs.E05 - pairs.E02).tolist()

    spectrum = pd.read_csv(DEEP / "pca_spectrum.csv")
    criteria = dimension_criteria(spectrum.eigenvalue.to_numpy())
    recorded = json.loads((DEEP / "pca_descriptive.json").read_text())["criteria"]
    assert criteria == recorded
    summary["pca_criteria"] = criteria
    pca_downstream = pd.read_csv(DEEP / "pca_downstream.csv")
    full = pca_downstream[pca_downstream.rule == "full"].sort_values("fold")
    logistic = baseline_folds[baseline_folds.model == "logistic_regression"].sort_values("fold")
    for pca_ap, baseline_ap in zip(full.ap, logistic.average_precision):
        check_close(pca_ap, baseline_ap)
    summary["pca_full_logistic_parity_folds"] = len(full)

    portable_hashes = {}
    if EVIDENCE != ROOT / "results/experiments":
        provenance = json.loads((ROOT / "portable_evidence/provenance.json").read_text())
        portable_hashes = {
            item["portable"]: item["portable_sha256"]
            for item in provenance["files"]
        }

    for base, filename in ((BATCH_2, "artifact_fingerprints_final.json"),
                           (DEEP, "artifact_fingerprints.json")):
        fingerprints = json.loads((base / filename).read_text())["sha256"]
        for name, digest in fingerprints.items():
            artifact = base / name
            expected = portable_hashes[str(artifact.relative_to(ROOT))] if portable_hashes else digest
            assert sha256_file(artifact) == expected
            summary["prior_fingerprint_checks"] += 1
    summary["holdout_prediction_rows"] = 0
    summary["status"] = "passed"
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    result = verify()
    encoded = json.dumps(result, indent=2) + "\n"
    if arguments.output:
        with arguments.output.open("x") as destination:
            destination.write(encoded)
    else:
        print(encoded, end="")
