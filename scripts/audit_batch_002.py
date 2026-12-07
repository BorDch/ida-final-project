"""Independently recompute saved Batch 002 development metrics."""

import argparse
import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from secom_baselines.batch2_engine import canonical_bytes, experiment_id, sha256_file, top_k_metrics
from secom_baselines.data import load_verified_data
from secom_baselines.experiment import split_indices


def current_events(events_dir: Path) -> dict[str, dict]:
    """Resolve the newest immutable event for each candidate."""

    latest = {}
    for path in sorted(events_dir.glob("*.json")):
        event = json.loads(path.read_text())
        latest[event["candidate_id"]] = event
    return latest


def audit() -> dict:
    """Check IDs, OOF rows, metrics, checksums, and data boundaries."""

    root = Path(__file__).resolve().parents[1]
    batch_dir = root / "results" / "experiments" / "batch_002"
    manifest = json.loads((batch_dir / "candidate_manifest.json").read_text())
    environment_bytes = (batch_dir / "environment_lock.json").read_bytes()
    source_manifest = root / "data" / "manifest.json"
    split_path = root / "data" / "splits" / "indices.json"
    X, y, _timestamps, source = load_verified_data(root / "data" / "raw", source_manifest)
    development, holdout = split_indices(y, split_path, source["split_sha256"])
    y_development = y.iloc[development]
    del X, y
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(splitter.split(np.zeros(len(development)), y_development))
    expected_fold_ids = {number: development[validation].tolist()
                         for number, (_train, validation) in enumerate(folds, start=1)}
    events = current_events(batch_dir / "events")
    problems = []
    statuses = {"planned": 0, "completed": 0, "failed": 0, "skipped": 0}
    results = []
    seen_ids = set()

    if manifest["protocol_sha256"] != sha256_file(root / "docs" / "BATCH_002_PROTOCOL.md"):
        problems.append("Protocol bytes changed after candidate manifest freeze")
    if manifest["environment_lock_sha256"] != hashlib.sha256(environment_bytes).hexdigest():
        problems.append("Environment lock hash mismatch")

    for entry in manifest["candidates"]:
        candidate_id = entry["candidate_id"]
        identifier = entry["experiment_id"]
        config = entry["config"]
        if candidate_id in seen_ids:
            problems.append(f"Duplicate candidate ID: {candidate_id}")
        seen_ids.add(candidate_id)
        if experiment_id(config) != identifier:
            problems.append(f"Experiment ID mismatch: {candidate_id}")
        if config["data_manifest_sha256"] != sha256_file(source_manifest):
            problems.append(f"Data manifest hash mismatch: {candidate_id}")
        if config["split_sha256"] != sha256_file(split_path):
            problems.append(f"Split hash mismatch: {candidate_id}")
        if config["development_index_sha256"] != hashlib.sha256(
            canonical_bytes(development.tolist())
        ).hexdigest():
            problems.append(f"Development index hash mismatch: {candidate_id}")

        event = events.get(candidate_id)
        status = event["status"] if event else "planned"
        statuses[status] += 1
        if status != "completed":
            continue

        run_dir = Path(event["run_dir"])
        if not (run_dir / "complete").exists() or run_dir.parent.name != identifier:
            problems.append(f"Completion marker/path mismatch: {candidate_id}")
            continue
        config_path = run_dir.parent / "scientific_config.json"
        if config_path.read_bytes() != canonical_bytes(config):
            problems.append(f"Saved config differs: {candidate_id}")
        metadata = json.loads((run_dir / "run.json").read_text())
        if metadata["test_evaluated"] is not False:
            problems.append(f"Test evaluated flag: {candidate_id}")
        for name, expected in metadata["checksums"].items():
            if sha256_file(run_dir / name) != expected:
                problems.append(f"Checksum mismatch: {candidate_id}/{name}")

        fold_frame = pd.read_csv(run_dir / "folds.csv", float_precision="round_trip")
        oof = pd.read_csv(run_dir / "oof.csv", float_precision="round_trip")
        if len(fold_frame) != 5 or len(oof) != len(development):
            problems.append(f"Fold/OOF count mismatch: {candidate_id}")
        if (not oof.row_index.is_unique or set(oof.row_index) != set(development)
                or set(oof.row_index) & set(holdout)):
            problems.append(f"OOF row coverage or holdout overlap: {candidate_id}")

        for number, (train, validation) in enumerate(folds, start=1):
            group = oof.loc[oof.fold == number].set_index("row_index")
            ids = expected_fold_ids[number]
            if set(group.index) != set(ids):
                problems.append(f"Fold row mismatch: {candidate_id}/{number}")
                continue
            ordered = group.loc[ids]
            row = fold_frame.loc[fold_frame.fold == number]
            if len(row) != 1:
                problems.append(f"Fold record missing or duplicated: {candidate_id}/{number}")
                continue
            row = row.iloc[0]
            truth = y_development.iloc[validation].to_numpy()
            score = ordered.probability_fail.to_numpy()
            predicted = ordered.prediction.to_numpy()
            if not np.array_equal(ordered.y_true.to_numpy(), truth):
                problems.append(f"Truth mismatch: {candidate_id}/{number}")
            tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
            metrics = {
                "average_precision": average_precision_score(truth, score),
                "roc_auc": roc_auc_score(truth, score),
                "balanced_accuracy": balanced_accuracy_score(truth, predicted),
                "precision": precision_score(truth, predicted, zero_division=0),
                "recall": recall_score(truth, predicted, zero_division=0),
                "mcc": matthews_corrcoef(truth, predicted),
                "predicted_positive_rate": float(np.mean(predicted)),
                "prevalence": float(np.mean(truth)),
                **top_k_metrics(truth, score, np.asarray(ids)),
            }
            if any(abs(float(row[name]) - value) > 1e-10 for name, value in metrics.items()):
                problems.append(f"Metric mismatch: {candidate_id}/{number}")
            if (int(row.tn), int(row.fp), int(row.fn), int(row.tp)) != (tn, fp, fn, tp):
                problems.append(f"Confusion mismatch: {candidate_id}/{number}")
            if (int(row.train_positives) != int(y_development.iloc[train].sum())
                    or int(row.validation_positives) != int(truth.sum())):
                problems.append(f"Positive-count mismatch: {candidate_id}/{number}")
            pairs = {"train": development[train].tolist(), "validation": ids}
            expected_hash = hashlib.sha256(canonical_bytes(pairs)).hexdigest()
            if config["fold_plan"]["folds"][number - 1]["row_sha256"] != expected_hash:
                problems.append(f"Fold-plan hash mismatch: {candidate_id}/{number}")

        summary = json.loads((run_dir / "summary.json").read_text())
        if abs(summary["metrics"]["average_precision"]["mean"]
               - float(fold_frame.average_precision.mean())) > 1e-10:
            problems.append(f"Summary AP mismatch: {candidate_id}")
        results.append({"candidate_id": candidate_id, "experiment_id": identifier,
                        "run_dir": str(run_dir), "average_precision_mean":
                        float(fold_frame.average_precision.mean()),
                        "average_precision_sd": float(fold_frame.average_precision.std(ddof=1)),
                        "warnings": len(metadata["warnings"])})

    return {"checked_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_sha256": manifest["protocol_sha256"],
            "statuses": statuses, "problems": problems, "completed": results,
            "test_evaluated": False}


def main() -> None:
    """Save each audit checkpoint in a new no-clobber file."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="manual")
    args = parser.parse_args()
    result = audit()
    root = Path(__file__).resolve().parents[1]
    directory = root / "results" / "experiments" / "batch_002" / "audit_checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = directory / f"{stamp}_{args.checkpoint}_{uuid.uuid4().hex[:6]}.json"
    with path.open("x") as destination:
        json.dump(result, destination, indent=2)
        destination.write("\n")
    print(f"{path}: {result['statuses']}, problems={len(result['problems'])}")
    if result["problems"]:
        print("\n".join(result["problems"][:20]))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
