"""Run the frozen development-only SECOM deep validation study."""

import argparse
import hashlib
import json
import math
import os
import time
import uuid
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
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
from sklearn.model_selection import StratifiedKFold

from secom_baselines.batch2_engine import build_pipeline, top_k_metrics
from secom_baselines.data import load_verified_data, sha256_file
from secom_baselines.experiment import split_indices
from secom_baselines.recovery import (
    apply_virtual_memory_limit, load_fold, save_fold, start_run,
)


ROOT = Path("results/experiments/deep_validation_001")
ORDER = ("F12", "E02", "E03", "R03", "E05")
START = 12825.282635559


def save_json(path: Path, value: dict | list) -> None:
    """Create an artifact once, preserving completed runs on restart."""

    with path.open("x") as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write("\n")


def publish_text(path: Path, content: str) -> None:
    """Publish a final artifact atomically; verify an existing one on resume."""

    if path.exists():
        if path.read_text() != content:
            raise ValueError(f"Existing final artifact differs: {path}")
        return
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(content)
    os.rename(temporary, path)


def save_csv(path: Path, frame: pd.DataFrame, float_format: str | None = None,
             recoverable: bool = False) -> None:
    """Create a final table, atomically in recoverable mode."""

    if recoverable:
        publish_text(path, frame.to_csv(index=False, float_format=float_format))
    else:
        with path.open("x") as output:
            frame.to_csv(output, index=False, float_format=float_format)


def update_manifest(gate: int, completed: bool = False) -> None:
    """Record resumable progress after each independently verified stage."""

    path = ROOT / "session_manifest.json"
    value = json.loads(path.read_text())
    value["current_gate"] = gate + 1 if completed else gate
    value["elapsed_seconds"] = time.monotonic() - START
    if completed and gate not in value["completed_gates"]:
        value["completed_gates"].append(gate)
    value["pending_gates"] = [number for number in range(8)
                              if number not in value["completed_gates"]]
    value["new_artifacts"] = {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in ROOT.rglob("*") if path.is_file()
        and path.name != "session_manifest.json"
    }
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def load_development() -> tuple[pd.DataFrame, pd.Series, pd.Series, np.ndarray, np.ndarray]:
    """Verify immutable identity before exposing any modeling observations."""

    features, target, timestamps, manifest = load_verified_data(
        Path("data/raw"), Path("data/manifest.json")
    )
    development, holdout = split_indices(
        target, Path("data/splits/indices.json"), manifest["split_sha256"]
    )
    return (features.iloc[development].copy(), target.iloc[development].copy(),
            timestamps.iloc[development].copy(), development, holdout)


def candidates() -> dict[str, dict]:
    """Read exact serialized configurations rather than reconstructing IDs."""

    manifest = json.loads(
        Path("results/experiments/batch_002/candidate_manifest.json").read_text()
    )
    selected = {entry["candidate_id"]: entry["config"]["candidate"]
                for entry in manifest["candidates"] if entry["candidate_id"] in ORDER}
    if set(selected) != set(ORDER):
        raise ValueError("Frozen shortlist differs from serialized registry")
    if any(item["input_mode"] != "common" or item["selector"] is not None
           for item in selected.values()):
        raise ValueError("Shortlist must use common median pipeline without selector")
    return selected


def fold_metrics(truth: np.ndarray, scores: np.ndarray,
                 decisions: np.ndarray, row_ids: np.ndarray) -> dict:
    """Compute ranking, default decisions, and fixed review budgets."""

    tn, fp, fn, tp = confusion_matrix(truth, decisions, labels=[0, 1]).ravel()
    return {
        "ap": float(average_precision_score(truth, scores)),
        "roc_auc": float(roc_auc_score(truth, scores)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, decisions)),
        "precision": float(precision_score(truth, decisions, zero_division=0)),
        "recall": float(recall_score(truth, decisions, zero_division=0)),
        "mcc": float(matthews_corrcoef(truth, decisions)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "predicted_positive_rate": float(np.mean(decisions)),
        "brier": float(brier_score_loss(truth, scores)),
        "log_loss": float(log_loss(truth, scores, labels=[0, 1])),
        **top_k_metrics(truth, scores, row_ids),
    }


def choose_threshold(truth: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Maximize training-only balanced accuracy, favoring higher ties."""

    thresholds = np.unique(np.r_[scores, 0.5])
    values = [balanced_accuracy_score(truth, scores >= threshold)
              for threshold in thresholds]
    best = max(values)
    eligible = thresholds[np.asarray(values) >= best - 1e-12]
    return float(max(eligible)), float(best)


def nested(checkpoint_root: Path | None = None, resume: bool = False) -> None:
    """Run the preregistered five-by-three restricted nested CV."""

    output_root = checkpoint_root or ROOT
    if checkpoint_root is None and resume:
        raise ValueError("Resume requires a separate checkpoint output directory")
    X, y, _, development, holdout = load_development()
    selected = candidates()
    identity_hash = None
    if checkpoint_root is not None:
        identity = {
            "experiment_id": "deep_nested_v1_recoverable",
            "candidates": selected, "order": ORDER,
            "outer_seed": 20260401, "inner_seed_rule": "20260401 + outer_fold",
            "selection": "highest mean inner AP; ORDER resolves 1e-12 ties",
            "threshold": "winner inner OOF maximum balanced accuracy; higher tie",
            "calibration": "E05 sigmoid, 3 stratified folds, ensemble=False",
            "data_manifest_sha256": sha256_file(Path("data/manifest.json")),
            "split_sha256": sha256_file(Path("data/splits/indices.json")),
            "protocol_sha256": sha256_file(Path("docs/DEEP_VALIDATION_PROTOCOL_v1.md")),
            "runner_sha256": sha256_file(Path(__file__)),
        }
        identity_hash = start_run(output_root, identity, resume)
        if not resume:
            save_json(output_root / "resource_limit.json", apply_virtual_memory_limit())
        else:
            saved_limit = json.loads((output_root / "resource_limit.json").read_text())
            if saved_limit["applied"]:
                apply_virtual_memory_limit()
    else:
        save_json(output_root / "candidate_configurations.json", selected)
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=20260401)
    start = time.monotonic()
    inner_records = []
    fold_records = []
    predictions = []
    calibration_records = []
    calibrated_predictions = []
    prior_runtime = 0.0

    for fold, (train, validation) in enumerate(outer.split(X, y), start=1):
        if checkpoint_root is not None:
            saved = load_fold(output_root, fold, identity_hash)
            if saved is not None:
                bundle = json.loads(saved["fold.json"])
                if bundle["plan"]["outer_validation_ids"] != development[validation].tolist():
                    raise ValueError("Saved fold does not match deterministic outer split")
                inner_records.extend(bundle["inner_records"])
                fold_records.append(bundle["fold_record"])
                predictions.extend(bundle["predictions"])
                calibration_records.extend(bundle["calibration_records"])
                calibrated_predictions.extend(bundle["calibrated_predictions"])
                prior_runtime += bundle["fold_runtime_seconds"]
                print(f"nested fold {fold}: verified checkpoint", flush=True)
                continue
        if prior_runtime + time.monotonic() - start > 2700:
            raise TimeoutError("Nested gate exceeded prespecified 45-minute cap")
        fold_started = time.monotonic()
        inner_begin = len(inner_records)
        prediction_begin = len(predictions)
        calibration_begin = len(calibration_records)
        calibrated_begin = len(calibrated_predictions)
        inner = StratifiedKFold(n_splits=3, shuffle=True,
                                random_state=20260401 + fold)
        inner_splits = list(inner.split(X.iloc[train], y.iloc[train]))
        if min(y.iloc[validation].sum(), *(y.iloc[train[valid]].sum()
                                          for _, valid in inner_splits)) < 16:
            raise ValueError("Insufficient validation failures")
        if any(y.iloc[train[subtrain]].sum() < 40 or
               y.iloc[train[subvalid]].sum() < 20
               for subtrain, subvalid in inner_splits):
            raise ValueError("Inner class minimum failed")

        fold_plan = {"outer_fold": fold,
                     "outer_train_ids": development[train].tolist(),
                     "outer_validation_ids": development[validation].tolist(),
                     "inner": [{"train_ids": development[train[a]].tolist(),
                                "validation_ids": development[train[b]].tolist()}
                               for a, b in inner_splits]}
        if set(fold_plan["outer_validation_ids"]) & set(fold_plan["outer_train_ids"]):
            raise ValueError("Outer overlap")
        if checkpoint_root is None:
            save_json(ROOT / f"nested_fold_{fold}_plan.json", fold_plan)

        candidate_oof = {}
        for candidate_id in ORDER:
            candidate = selected[candidate_id]
            scores = np.full(len(train), np.nan)
            ap_values = []
            for inner_fold, (subtrain, subvalid) in enumerate(inner_splits, start=1):
                model = build_pipeline(candidate)
                fit_start = time.monotonic()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    model.fit(X.iloc[train[subtrain]], y.iloc[train[subtrain]])
                    values = model.predict_proba(X.iloc[train[subvalid]])[:, 1]
                duration = time.monotonic() - fit_start
                scores[subvalid] = values
                ap = average_precision_score(y.iloc[train[subvalid]], values)
                ap_values.append(float(ap))
                inner_records.append({"outer_fold": fold, "candidate_id": candidate_id,
                                      "inner_fold": inner_fold, "ap": float(ap),
                                      "fit_predict_seconds": duration,
                                      "warnings": [str(item.message) for item in caught],
                                      "train_positive": int(y.iloc[train[subtrain]].sum()),
                                      "validation_positive": int(y.iloc[train[subvalid]].sum())})
            if not np.isfinite(scores).all():
                raise ValueError("Incomplete inner OOF predictions")
            candidate_oof[candidate_id] = scores

        means = {candidate_id: float(np.mean([
            row["ap"] for row in inner_records
            if row["outer_fold"] == fold and row["candidate_id"] == candidate_id
        ])) for candidate_id in ORDER}
        best = max(means.values())
        winner = next(candidate_id for candidate_id in ORDER
                      if means[candidate_id] >= best - 1e-12)
        threshold, training_ba = choose_threshold(
            y.iloc[train].to_numpy(), candidate_oof[winner]
        )
        model = build_pipeline(selected[winner])
        fit_start = time.monotonic()
        model.fit(X.iloc[train], y.iloc[train])
        fit_seconds = time.monotonic() - fit_start
        scores = model.predict_proba(X.iloc[validation])[:, 1]
        decisions = model.predict(X.iloc[validation])
        truth = y.iloc[validation].to_numpy()
        ids = development[validation]
        metrics = fold_metrics(truth, scores, decisions, ids)
        transferred = fold_metrics(truth, scores, (scores >= threshold).astype(int), ids)
        fold_records.append({"outer_fold": fold, "selected": winner,
                             "inner_mean_ap": means, "inner_margin": best - sorted(means.values())[-2],
                             "threshold": threshold, "training_threshold_ba": training_ba,
                             "fit_seconds": fit_seconds, "metrics": metrics,
                             "threshold_metrics": transferred,
                             "filter_features": int(model.named_steps["filter"].get_support().sum()),
                             "score_min": float(scores.min()), "score_median": float(np.median(scores)),
                             "score_max": float(scores.max())})
        for index, truth_value, score, decision in zip(ids, truth, scores, decisions):
            predictions.append({"outer_fold": fold, "row_index": int(index),
                                "y_true": int(truth_value), "score": float(score),
                                "default_prediction": int(decision),
                                "threshold_prediction": int(score >= threshold)})

        calibration = CalibratedClassifierCV(
            estimator=build_pipeline(selected["E05"]), method="sigmoid",
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=20260500 + fold),
            ensemble=False,
        )
        raw = build_pipeline(selected["E05"])
        calibration_start = time.monotonic()
        raw.fit(X.iloc[train], y.iloc[train])
        calibration.fit(X.iloc[train], y.iloc[train])
        raw_scores = raw.predict_proba(X.iloc[validation])[:, 1]
        calibrated_scores = calibration.predict_proba(X.iloc[validation])[:, 1]
        for method, values in (("raw", raw_scores), ("sigmoid", calibrated_scores)):
            calibration_records.append({"outer_fold": fold, "method": method,
                                        "brier": float(brier_score_loss(truth, values)),
                                        "log_loss": float(log_loss(truth, values, labels=[0, 1])),
                                        "ap": float(average_precision_score(truth, values))})
            for index, label, value in zip(ids, truth, values):
                calibrated_predictions.append({"outer_fold": fold, "method": method,
                                               "row_index": int(index), "y_true": int(label),
                                               "score": float(value)})
        fold_records[-1]["calibration_seconds"] = time.monotonic() - calibration_start
        if checkpoint_root is not None:
            fold_records[-1]["checkpoint_fold_seconds"] = time.monotonic() - fold_started
            bundle = {
                "plan": fold_plan,
                "inner_records": inner_records[inner_begin:],
                "fold_record": fold_records[-1],
                "predictions": predictions[prediction_begin:],
                "calibration_records": calibration_records[calibration_begin:],
                "calibrated_predictions": calibrated_predictions[calibrated_begin:],
                "fold_runtime_seconds": fold_records[-1]["checkpoint_fold_seconds"],
            }
            save_fold(output_root, fold, identity_hash, {
                "fold.json": json.dumps(bundle, indent=2, allow_nan=False) + "\n"
            })
        print(f"nested fold {fold}: selected {winner}, AP {metrics['ap']:.4f}", flush=True)
        if checkpoint_root is None:
            update_manifest(2)

    recoverable = checkpoint_root is not None
    save_csv(output_root / "nested_inner.csv", pd.DataFrame(inner_records),
             recoverable=recoverable)
    save_csv(output_root / "nested_oof.csv", pd.DataFrame(predictions), "%.17g",
             recoverable=recoverable)
    save_csv(output_root / "calibration_folds.csv", pd.DataFrame(calibration_records),
             recoverable=recoverable)
    save_csv(output_root / "calibration_oof.csv", pd.DataFrame(calibrated_predictions),
             "%.17g", recoverable=recoverable)
    metadata = {
        "experiment_id": ("deep_nested_v1_recoverable" if recoverable
                          else "deep_nested_v1"),
        "outer_seed": 20260401,
        "inner_seeds": [20260401 + fold for fold in range(1, 6)],
        "elapsed_seconds": (sum(row["checkpoint_fold_seconds"] for row in fold_records)
                            if recoverable else time.monotonic() - start),
        "development_count": len(development), "holdout_count": len(holdout),
        "data_manifest_sha256": sha256_file(Path("data/manifest.json")),
        "split_sha256": sha256_file(Path("data/splits/indices.json")),
        "protocol_sha256": sha256_file(Path("docs/DEEP_VALIDATION_PROTOCOL_v1.md")),
    }
    if recoverable:
        publish_text(output_root / "nested_folds.json", json.dumps(fold_records, indent=2) + "\n")
        publish_text(output_root / "nested_meta.json", json.dumps(metadata, indent=2) + "\n")
    else:
        save_json(output_root / "nested_folds.json", fold_records)
        save_json(output_root / "nested_meta.json", metadata)
    if checkpoint_root is None:
        update_manifest(2, completed=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("gate", choices=("nested",))
    parser.add_argument("--checkpoint-output", type=Path)
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    if arguments.gate == "nested":
        nested(arguments.checkpoint_output, arguments.resume)
