"""Execute the frozen Batch 002 registry on development folds only."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from secom_baselines.batch2_engine import (
    candidate_registry,
    canonical_bytes,
    experiment_id,
    run_development_candidate,
    score_fold,
    sha256_file,
)
from secom_baselines.data import load_verified_data, validate_fingerprints
from secom_baselines.experiment import split_indices


def package_versions() -> dict:
    """Record versions that affect predictions or candidate availability."""

    names = ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib",
             "imbalanced-learn", "xgboost", "lightgbm", "catboost")
    versions = {}

    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None

    return versions


def fold_plan(
    y_development: pd.Series, development: np.ndarray,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[dict]]:
    """Fix original row IDs and hash both sides of every established fold."""

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(splitter.split(np.zeros(len(y_development)), y_development))
    records = []

    for number, (train, validation) in enumerate(splits, start=1):
        pairs = {"train": development[train].tolist(),
                 "validation": development[validation].tolist()}
        records.append({"fold": number,
                        "row_sha256": hashlib.sha256(canonical_bytes(pairs)).hexdigest(),
                        "train_rows": len(train), "validation_rows": len(validation),
                        "train_positives": int(y_development.iloc[train].sum()),
                        "validation_positives": int(y_development.iloc[validation].sum())})

    return splits, records


def scientific_config(
    candidate: dict, protocol_hash: str, environment_hash: str,
    manifest_hash: str, split_hash: str, development: np.ndarray,
    fold_records: list[dict],
) -> dict:
    """Freeze a candidate's full planned science independently of its run."""

    return {
        "schema_version": 1, "protocol_version": "batch_002_v1",
        "stage": "exploratory_development_cv", "candidate": candidate,
        "protocol_sha256": protocol_hash, "environment_lock_sha256": environment_hash,
        "data_manifest_sha256": manifest_hash, "split_sha256": split_hash,
        "development_index_sha256": hashlib.sha256(
            canonical_bytes(development.tolist())
        ).hexdigest(),
        "fold_plan": {"kind": "StratifiedKFold", "n_splits": 5,
                      "shuffle": True, "random_state": 42, "folds": fold_records},
        "preprocessing": {"common": ["median_impute_keep_empty", "variance_filter_0",
                                        "standard_scale"],
                          "median": ["median_impute_keep_empty"],
                          "native_nan": []}[candidate["input_mode"]],
        "default_decision": "estimator.predict",
        "top_k": {"fractions": [0.05, 0.10, 0.20], "count": "ceil(fraction*n_fold)",
                  "order": "score_descending_then_original_row_id_ascending"},
        "metrics": ["average_precision_score", "roc_auc_score", "balanced_accuracy_score",
                    "precision_score_zero_division_0", "recall_score_zero_division_0",
                    "matthews_corrcoef", "confusion_matrix", "precision_at_top_k",
                    "recall_at_top_k"],
        "seeds": {"split": 42, "outer_cv": 42, "estimator":
                  candidate["parameters"].get("random_state",
                                              candidate["parameters"].get("random_seed")),
                  "selector": 42 if candidate["selector"] and
                  candidate["selector"]["method"] in ("mutual_info", "l1") else None,
                  "sampler": candidate["parameters"].get("sampler_random_state")},
        "selection_rule": None,
    }


def new_run_id() -> str:
    """Keep repeated executions distinct without altering scientific identity."""

    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]


def write_once(path: Path, content: bytes) -> None:
    """Create an artifact without replacing an existing byte."""

    with path.open("xb") as destination:
        destination.write(content)


def create_manifest(
    batch_dir: Path, protocol_path: Path, manifest_path: Path, split_path: Path,
    development: np.ndarray, fold_records: list[dict],
) -> list[dict]:
    """Persist the entire frozen registry before the first Batch 002 fit."""

    versions = package_versions()
    environment = {"python": platform.python_version(), "packages": versions}
    environment_bytes = canonical_bytes(environment)
    environment_hash = hashlib.sha256(environment_bytes).hexdigest()
    protocol_hash = sha256_file(protocol_path)
    entries = []

    for candidate in candidate_registry():
        config = scientific_config(
            candidate, protocol_hash, environment_hash,
            sha256_file(manifest_path), sha256_file(split_path),
            development, fold_records,
        )
        entries.append({"candidate_id": candidate["candidate_id"],
                        "experiment_id": experiment_id(config),
                        "status": "planned", "config": config})

    manifest = {"schema_version": 1, "status": "frozen_before_batch_002_fits",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "initial_count": 53, "optional_count": 6,
                "protocol_sha256": protocol_hash, "environment_lock_sha256": environment_hash,
                "candidates": entries}
    batch_dir.mkdir(parents=True, exist_ok=True)
    environment_path = batch_dir / "environment_lock.json"
    manifest_file = batch_dir / "candidate_manifest.json"

    if environment_path.exists():
        if environment_path.read_bytes() != environment_bytes:
            raise ValueError("Environment lock differs from existing Batch 002 manifest")
    else:
        write_once(environment_path, environment_bytes)

    if manifest_file.exists():
        old = json.loads(manifest_file.read_text())
        previous = [{"candidate_id": entry["candidate_id"],
                     "experiment_id": entry["experiment_id"], "config": entry["config"]}
                    for entry in old["candidates"]]
        current = [{"candidate_id": entry["candidate_id"],
                    "experiment_id": entry["experiment_id"], "config": entry["config"]}
                   for entry in entries]
        if previous != current or old["protocol_sha256"] != protocol_hash:
            raise ValueError("Frozen candidate manifest differs from current protocol or registry")
    else:
        write_once(manifest_file, canonical_bytes(manifest))

    return entries


def event_status(batch_dir: Path) -> dict[str, dict]:
    """Resolve the append-only status events for restart-safe execution."""

    latest = {}
    events_dir = batch_dir / "events"
    if not events_dir.exists():
        return latest

    for path in sorted(events_dir.glob("*.json")):
        event = json.loads(path.read_text())
        latest[event["candidate_id"]] = event

    return latest


def record_event(batch_dir: Path, candidate_id: str, status: str,
                 reason: str | None = None, run_dir: Path | None = None) -> None:
    """Append one immutable attempt outcome."""

    events_dir = batch_dir / "events"
    events_dir.mkdir(parents=True, exist_ok=True)
    event = {"candidate_id": candidate_id, "status": status,
             "reason": reason, "run_dir": str(run_dir) if run_dir else None,
             "utc": datetime.now(timezone.utc).isoformat()}
    path = events_dir / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}_{candidate_id}_{uuid.uuid4().hex[:6]}.json"
    write_once(path, canonical_bytes(event))


def batch001_oof(root: Path, source_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read a finished Batch 001 reference without refitting or editing it."""

    reports = root / "results" / "experiments" / "batch_001" / "reports"
    final_report = max(path for path in reports.iterdir() if path.is_dir())
    attempts = pd.read_csv(final_report / "attempts.csv")
    matches = attempts.loc[attempts.candidate == source_name]
    if len(matches) != 1 or matches.iloc[0].status not in ("complete", "reused"):
        raise ValueError(f"Batch 001 source unavailable: {source_name}")

    run_dir = Path(matches.iloc[0].run_dir)
    return (pd.read_csv(run_dir / "oof.csv", float_precision="round_trip"),
            pd.read_csv(run_dir / "folds.csv", float_precision="round_trip"))


def reused_candidate(
    root: Path, candidate: dict, y_development: pd.Series,
    development: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Recompute Batch 002 metrics from an immutable earlier OOF source."""

    source = candidate["source"]
    if source.startswith("batch001:"):
        old_oof, old_folds = batch001_oof(root, source.split(":", 1)[1])
        score_column = "probability_fail"
        prediction_column = "prediction"
    elif source.startswith("legacy:"):
        name = source.split(":", 1)[1]
        all_oof = pd.read_csv(root / "results" / "oof_probabilities.csv",
                              float_precision="round_trip")
        all_folds = pd.read_csv(root / "results" / "cv_folds.csv",
                                float_precision="round_trip")
        old_oof = all_oof.loc[all_oof.model == name]
        old_folds = all_folds.loc[all_folds.model == name]
        score_column = "probability_fail"
        prediction_column = "prediction_0_5"
    else:
        raise ValueError(f"Unsupported reuse source: {source}")

    rows = []
    oof_rows = []
    for number, (train, validation) in enumerate(folds, start=1):
        old = old_oof.loc[old_oof.fold == number].set_index("row_index")
        ids = development[validation]
        if set(old.index) != set(ids):
            raise ValueError(f"Reference {source} has different fold {number} rows")
        ordered = old.loc[ids]
        truth = y_development.iloc[validation].to_numpy()
        if not np.array_equal(ordered.y_true.to_numpy(), truth):
            raise ValueError(f"Reference {source} labels differ")

        selected = None
        if candidate["selector"] is not None and "selected_feature_ids" in old_folds:
            entry = old_folds.loc[old_folds.fold == number].iloc[0]
            selected = json.loads(entry.selected_feature_ids)

        row, predictions = score_fold(
            candidate, number, ids, truth,
            ordered[score_column].to_numpy(), ordered[prediction_column].to_numpy(),
            len(train), int(y_development.iloc[train].sum()),
            0.0, 0.0, selected, None,
        )
        rows.append(row)
        oof_rows.extend(predictions)

    return pd.DataFrame(rows), pd.DataFrame(oof_rows), []


def save_candidate_run(
    batch_dir: Path, entry: dict, folds: pd.DataFrame, oof: pd.DataFrame,
    warnings_log: list[dict], started: float, reused_from: str | None,
) -> Path:
    """Save one complete run and mark completion only after checksums exist."""

    identifier = entry["experiment_id"]
    candidate_id = entry["candidate_id"]
    candidate_dir = batch_dir / identifier
    candidate_dir.mkdir(parents=True, exist_ok=True)
    config_path = candidate_dir / "scientific_config.json"
    config_bytes = canonical_bytes(entry["config"])
    if config_path.exists():
        if config_path.read_bytes() != config_bytes:
            raise ValueError("Experiment ID collision or changed scientific configuration")
    else:
        write_once(config_path, config_bytes)

    run_dir = candidate_dir / new_run_id()
    run_dir.mkdir(exist_ok=False)
    folds_path = run_dir / "folds.csv"
    oof_path = run_dir / "oof.csv"
    folds.to_csv(folds_path, index=False, float_format="%.17g")
    oof.to_csv(oof_path, index=False, float_format="%.17g")
    summary = {"candidate_id": candidate_id, "experiment_id": identifier,
               "status": "exploratory", "fold_count": len(folds),
               "metrics": {column: {"mean": float(folds[column].mean()),
                                    "sample_sd": float(folds[column].std(ddof=1))}
                           for column in ("average_precision", "roc_auc", "balanced_accuracy",
                                          "precision", "recall", "mcc", "precision_at_top_05",
                                          "recall_at_top_05", "precision_at_top_10",
                                          "recall_at_top_10", "precision_at_top_20",
                                          "recall_at_top_20")},
               "confusion": {name: int(folds[name].sum()) for name in ("tn", "fp", "fn", "tp")},
               "elapsed_seconds": time.monotonic() - started,
               "reused_from": reused_from}
    summary_path = run_dir / "summary.json"
    write_once(summary_path, (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode())
    git_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=batch_dir.parents[2],
                                capture_output=True, text=True, check=False).stdout.strip()
    metadata = {"run_id": run_dir.name, "candidate_id": candidate_id,
                "experiment_id": identifier, "started_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": time.monotonic() - started, "reused_from": reused_from,
                "test_evaluated": False, "git_commit": git_commit,
                "git_dirty": bool(subprocess.run(["git", "status", "--porcelain"],
                                                 cwd=batch_dir.parents[2], capture_output=True,
                                                 text=True, check=False).stdout.strip()),
                "thread_limits": {key: os.environ.get(key) for key in
                                  ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
                "warnings": warnings_log,
                "checksums": {name: sha256_file(run_dir / name) for name in
                              ("folds.csv", "oof.csv", "summary.json")},
                "config_sha256": hashlib.sha256(config_bytes).hexdigest()}
    write_once(run_dir / "run.json", (json.dumps(metadata, indent=2) + "\n").encode())
    write_once(run_dir / "complete", b"")
    return run_dir


def main() -> None:
    """Freeze the manifest, then execute candidates without using held-out data."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--block", choices=("extra_trees", "random_forest",
                                             "hist_gradient_boosting", "gradient_boosting",
                                             "imbalance", "feature_selection", "native_nan",
                                             "optional", "all"), default="all")
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--budget-seconds", type=float, default=4500)
    parser.add_argument("--reserve-seconds", type=float, default=900)
    args = parser.parse_args()
    started = time.monotonic()
    root = Path(__file__).resolve().parents[1]
    batch_dir = root / "results" / "experiments" / "batch_002"
    raw_dir = root / "data" / "raw"
    manifest_path = root / "data" / "manifest.json"
    split_path = root / "data" / "splits" / "indices.json"
    protocol_path = root / "docs" / "BATCH_002_PROTOCOL.md"
    features, target, _timestamps, manifest = load_verified_data(raw_dir, manifest_path)
    development, holdout = split_indices(target, split_path, manifest["split_sha256"])
    X_development = features.iloc[development].copy()
    y_development = target.iloc[development].copy()
    del features, target

    if set(X_development.index) & set(holdout):
        raise ValueError("Holdout IDs entered development features")
    folds, fold_records = fold_plan(y_development, development)
    entries = create_manifest(batch_dir, protocol_path, manifest_path,
                              split_path, development, fold_records)
    if args.manifest_only:
        print(f"Frozen {len(entries)} candidates in {batch_dir / 'candidate_manifest.json'}")
        return

    status = event_status(batch_dir)
    for entry in entries:
        candidate = entry["config"]["candidate"]
        candidate_id = entry["candidate_id"]
        if args.block != "all" and ("optional" if candidate["optional"] else candidate["family"]) != args.block:
            continue
        if candidate_id in status:
            continue
        if time.monotonic() - started > args.budget_seconds - args.reserve_seconds:
            record_event(batch_dir, candidate_id, "skipped", "budget_reserve")
            print(f"{candidate_id}: skipped budget", flush=True)
            continue
        dependency = candidate["dependency"]
        if dependency and package_versions()[dependency] is None:
            record_event(batch_dir, candidate_id, "skipped", f"missing_dependency:{dependency}")
            print(f"{candidate_id}: skipped missing {dependency}", flush=True)
            continue

        validate_fingerprints(raw_dir, manifest)
        if sha256_file(split_path) != manifest["split_sha256"]:
            raise ValueError("Saved split fingerprint changed during Batch 002")
        candidate_started = time.monotonic()

        try:
            if candidate["source"]:
                fold_frame, oof_frame, warning_log = reused_candidate(
                    root, candidate, y_development, development, folds,
                )
            else:
                fold_frame, oof_frame, warning_log = run_development_candidate(
                    candidate, X_development, y_development, development, folds,
                )
            run_dir = save_candidate_run(
                batch_dir, entry, fold_frame, oof_frame, warning_log,
                candidate_started, candidate["source"],
            )
            record_event(batch_dir, candidate_id, "completed", run_dir=run_dir)
            print(f"{candidate_id}: completed in {time.monotonic() - candidate_started:.1f}s", flush=True)
        except Exception as error:
            record_event(batch_dir, candidate_id, "failed", f"{type(error).__name__}: {error}")
            print(f"{candidate_id}: failed: {error}", flush=True)


if __name__ == "__main__":
    main()
