"""Development-only, configuration-driven SECOM experiment runner."""

import hashlib
import json
import os
import platform
import subprocess
import time
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from .data import sha256_file


def canonical_bytes(value: dict | list) -> bytes:
    """Encode a scientific config with stable ordering and finite numbers."""

    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def experiment_id(config: dict) -> str:
    """Identify scientific settings independently of run time and host."""

    return "secom-v1-" + hashlib.sha256(canonical_bytes(config)).hexdigest()[:16]


def fold_plan(y_development: pd.Series, row_ids: np.ndarray) -> list[dict]:
    """Freeze the original seed-42 development fold memberships."""

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    plan = []

    for number, (train, validation) in enumerate(
        splitter.split(np.zeros(len(y_development)), y_development), start=1
    ):
        rows = {
            "train": row_ids[train].tolist(),
            "validation": row_ids[validation].tolist(),
        }
        plan.append({"fold": number, "row_sha256": hashlib.sha256(canonical_bytes(rows)).hexdigest()})

    return plan


def candidate_specs() -> list[dict]:
    """Return the prespecified Batch 001 candidates in execution priority order."""

    specs = []

    for penalty, values in (("l2", (1, 0.01, 0.1, 10)), ("l1", (0.1, 1))):
        for c_value in values:
            specs.append({
                "name": f"logistic_{penalty}_c{c_value:g}",
                "family": "classifier",
                "estimator": "logistic_regression",
                "parameters": {
                    "C": c_value, "penalty": penalty,
                    "solver": "lbfgs" if penalty == "l2" else "liblinear",
                    "class_weight": "balanced", "max_iter": 2000, "random_state": 42,
                    **({"l1_ratio": 1.0} if penalty == "l1" else {}),
                },
                "reduction": None,
            })

    for c_value in (0.1, 1):
        specs.append({
            "name": f"linear_svm_c{c_value:g}", "family": "classifier",
            "estimator": "calibrated_linear_svm",
            "parameters": {"C": c_value, "class_weight": "balanced", "random_state": 42,
                           "max_iter": 10000,
                           "calibration_cv": 3, "calibration_method": "sigmoid"},
            "reduction": None,
        })

    specs.extend([
        {"name": "rbf_svm_c1", "family": "classifier", "estimator": "rbf_svm",
         "parameters": {"C": 1, "gamma": "scale", "class_weight": "balanced",
                        "probability": True, "random_state": 42}, "reduction": None},
        {"name": "extra_trees_200_leaf2", "family": "classifier", "estimator": "extra_trees",
         "parameters": {"n_estimators": 200, "min_samples_leaf": 2,
                        "class_weight": "balanced", "n_jobs": 1, "random_state": 42},
         "reduction": None},
        {"name": "lda_shrinkage_auto", "family": "classifier", "estimator": "lda",
         "parameters": {"solver": "lsqr", "shrinkage": "auto"}, "reduction": None},
        {"name": "gaussian_nb", "family": "classifier", "estimator": "gaussian_nb",
         "parameters": {"var_smoothing": 1e-9}, "reduction": None},
    ])

    for count in (10, 25, 50, 100):
        specs.append({"name": f"logistic_l2_c1_pca_{count}", "family": "dimensionality",
                      "estimator": "logistic_regression", "parameters": specs[0]["parameters"].copy(),
                      "reduction": {"method": "pca", "k": count}})

    for count in (10, 50, 100):
        specs.append({"name": f"logistic_l2_c1_anova_{count}", "family": "feature_selection",
                      "estimator": "logistic_regression", "parameters": specs[0]["parameters"].copy(),
                      "reduction": {"method": "anova", "k": count}})

    return specs


def build_pipeline(spec: dict) -> Pipeline:
    """Build only reviewed sklearn steps from a validated candidate spec."""

    name = spec["estimator"]
    parameters = spec["parameters"].copy()

    if name == "logistic_regression":
        estimator = LogisticRegression(**parameters)
    elif name == "calibrated_linear_svm":
        cv = parameters.pop("calibration_cv")
        method = parameters.pop("calibration_method")
        estimator = CalibratedClassifierCV(LinearSVC(**parameters), cv=cv, method=method)
    elif name == "rbf_svm":
        estimator = SVC(kernel="rbf", **parameters)
    elif name == "extra_trees":
        estimator = ExtraTreesClassifier(**parameters)
    elif name == "lda":
        estimator = LinearDiscriminantAnalysis(**parameters)
    elif name == "gaussian_nb":
        estimator = GaussianNB(**parameters)
    else:
        raise ValueError(f"Unsupported estimator: {name}")

    steps = [
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("filter", VarianceThreshold()),
        ("scale", StandardScaler()),
    ]
    reduction = spec["reduction"]

    if reduction is not None:
        if reduction["method"] == "pca":
            steps.append(("reduce", PCA(n_components=reduction["k"], svd_solver="full")))
        elif reduction["method"] == "anova":
            steps.append(("reduce", SelectKBest(score_func=f_classif, k=reduction["k"])))
        else:
            raise ValueError("Unsupported reduction")

    steps.append(("classifier", estimator))
    pipeline = Pipeline(steps)

    if not hasattr(pipeline, "predict_proba"):
        raise ValueError("Candidate cannot produce failure probabilities")

    return pipeline


def resolved_pipeline(spec: dict) -> list[dict]:
    """Record sklearn defaults as well as explicitly chosen parameters."""

    steps = []

    for name, estimator in build_pipeline(spec).steps:
        parameters = {}

        for key, value in estimator.get_params(deep=False).items():
            if isinstance(value, float) and np.isnan(value):
                parameters[key] = "NaN"
            elif callable(value):
                parameters[key] = f"{value.__module__}.{value.__name__}"
            elif hasattr(value, "get_params"):
                parameters[key] = {
                    "class": f"{type(value).__module__}.{type(value).__name__}",
                    "parameters": value.get_params(deep=False),
                }
            else:
                parameters[key] = value

        steps.append({"name": name,
                      "class": f"{type(estimator).__module__}.{type(estimator).__name__}",
                      "parameters": parameters})

    return steps


def scientific_config(
    spec: dict, manifest_path: Path, split_path: Path,
    development: np.ndarray, folds: list[dict],
) -> dict:
    """Record all Batch 001 settings that can affect predictions."""

    pipeline = resolved_pipeline(spec)
    return {
        "schema_version": 2, "protocol_version": "iteration-02", "stage": "batch_001_exploratory",
        "candidate": spec, "comparison_anchor_id": "legacy:logistic_regression",
        "resolved_pipeline": pipeline,
        "data_manifest_sha256": sha256_file(manifest_path),
        "split_sha256": sha256_file(split_path),
        "development_index_sha256": hashlib.sha256(
            canonical_bytes(development.tolist())
        ).hexdigest(),
        "fold_plan": {"kind": "StratifiedKFold", "n_splits": 5, "shuffle": True,
                      "random_state": 42, "folds": folds, "inner_plan":
                      {"kind": "CalibratedClassifierCV", "n_splits": 3}
                      if spec["estimator"] == "calibrated_linear_svm" else None},
        "preprocessing": [
            {"step": "SimpleImputer", "strategy": "median", "keep_empty_features": True},
            {"step": "VarianceThreshold", "threshold": 0.0},
            {"step": "StandardScaler", "with_mean": True, "with_std": True},
            spec["reduction"],
        ],
        "imbalance": {"method": "class_weight", "value": "balanced"}
                     if spec["parameters"].get("class_weight") == "balanced"
                     else {"method": "none", "value": None},
        "threshold": {"value": 0.5, "rule": "estimator.predict" if spec["name"] == "logistic_l2_c1"
                      else "probability_greater_or_equal"},
        "metrics": ["average_precision_score", "roc_auc_score", "balanced_accuracy_score",
                    "precision_score_zero_division_0", "recall_score_zero_division_0", "confusion_matrix"],
        "seeds": {"split": 42, "outer_cv": 42, "estimator": spec["parameters"].get("random_state"),
                  "inner_cv": None, "sampler": None, "pca": None},
        "selection_rule": None,
        "environment": {"numpy": np.__version__, "pandas": pd.__version__,
                        "sklearn": sklearn.__version__},
    }


def run_candidate(
    X_development: pd.DataFrame, y_development: pd.Series, row_ids: np.ndarray,
    test_ids: np.ndarray, spec: dict, config: dict, batch_dir: Path,
) -> Path:
    """Fit five development folds and save one candidate without clobbering."""

    if (len(X_development) != len(y_development) or len(row_ids) != len(y_development)
            or len(set(row_ids)) != len(row_ids) or set(row_ids) & set(test_ids)):
        raise ValueError("Development rows are misaligned, repeated, or overlap the test partition")

    if (not np.array_equal(X_development.index.to_numpy(), row_ids)
            or not np.array_equal(y_development.index.to_numpy(), row_ids)):
        raise ValueError("Development dataframe indices do not match saved row IDs")

    if config["candidate"] != spec:
        raise ValueError("Candidate differs from its scientific configuration")

    if config["development_index_sha256"] != hashlib.sha256(
        canonical_bytes(row_ids.tolist())
    ).hexdigest():
        raise ValueError("Development row-ID fingerprint differs from configuration")

    if config["fold_plan"]["folds"] != fold_plan(y_development, row_ids):
        raise ValueError("Fold assignments differ from scientific configuration")

    identifier = experiment_id(config)
    candidate_dir = batch_dir / identifier
    candidate_dir.mkdir(parents=True, exist_ok=True)
    config_path = candidate_dir / "scientific_config.json"
    encoded = canonical_bytes(config)

    if config_path.exists() and config_path.read_bytes() != encoded:
        raise ValueError("Experiment ID collision with different scientific configuration")
    if not config_path.exists():
        with config_path.open("xb") as destination:
            destination.write(encoded)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run_dir = candidate_dir / run_id
    run_dir.mkdir(exist_ok=False)
    started_utc = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()
    fold_records = []
    oof_records = []
    warning_records = []
    status = "failed"

    try:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        for fold, (train, validation) in enumerate(
            splitter.split(X_development, y_development), start=1
        ):
            row_pairs = {"train": row_ids[train].tolist(),
                         "validation": row_ids[validation].tolist()}
            expected_hash = config["fold_plan"]["folds"][fold - 1]["row_sha256"]
            if hashlib.sha256(canonical_bytes(row_pairs)).hexdigest() != expected_hash:
                raise ValueError(f"Fold {fold} row IDs differ from configuration")

            fold_started = time.monotonic()
            fitted = clone(build_pipeline(spec))

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fitted.fit(X_development.iloc[train], y_development.iloc[train])

            warning_records.extend({"fold": fold, "message": str(item.message)} for item in caught)
            fit_seconds = time.monotonic() - fold_started
            score_started = time.monotonic()
            probabilities = fitted.predict_proba(X_development.iloc[validation])[:, 1]
            predictions = (probabilities >= 0.5).astype(int)

            if spec["name"] == "logistic_l2_c1":
                predictions = fitted.predict(X_development.iloc[validation])

            predict_seconds = time.monotonic() - score_started
            truth = y_development.iloc[validation].to_numpy()
            tn, fp, fn, tp = confusion_matrix(truth, predictions, labels=[0, 1]).ravel()
            selected = None

            if spec["reduction"] and spec["reduction"]["method"] == "anova":
                retained = np.flatnonzero(fitted.named_steps["filter"].get_support())
                selected = retained[fitted.named_steps["reduce"].get_support()].tolist()

            explained = None
            if spec["reduction"] and spec["reduction"]["method"] == "pca":
                explained = float(fitted.named_steps["reduce"].explained_variance_ratio_.sum())

            fold_records.append({
                "experiment_id": identifier, "candidate": spec["name"], "fold": fold,
                "train_rows": len(train), "validation_rows": len(validation),
                "train_positives": int(y_development.iloc[train].sum()),
                "validation_positives": int(truth.sum()),
                "average_precision": average_precision_score(truth, probabilities),
                "roc_auc": roc_auc_score(truth, probabilities),
                "balanced_accuracy": balanced_accuracy_score(truth, predictions),
                "precision": precision_score(truth, predictions, zero_division=0),
                "recall": recall_score(truth, predictions, zero_division=0),
                "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
                "predicted_positive_rate": float(np.mean(predictions)),
                "threshold": 0.5, "fit_seconds": fit_seconds,
                "predict_seconds": predict_seconds, "selected_feature_ids": json.dumps(selected),
                "pca_components": spec["reduction"]["k"] if explained is not None else None,
                "pca_explained_variance": explained, "status": "ok",
            })

            for row_id, label, probability, prediction in zip(
                row_ids[validation], truth, probabilities, predictions
            ):
                oof_records.append({"experiment_id": identifier, "candidate": spec["name"],
                                    "fold": fold, "row_index": int(row_id), "y_true": int(label),
                                    "probability_fail": float(probability), "threshold": 0.5,
                                    "prediction": int(prediction)})

        if len(oof_records) != len(row_ids) or {row["row_index"] for row in oof_records} != set(row_ids):
            raise ValueError("OOF coverage does not match development rows exactly")

        folds_frame = pd.DataFrame(fold_records)
        oof_frame = pd.DataFrame(oof_records)
        folds_frame.to_csv(run_dir / "folds.csv", index=False, float_format="%.17g")
        oof_frame.to_csv(run_dir / "oof.csv", index=False, float_format="%.17g")
        metrics = ("average_precision", "roc_auc", "balanced_accuracy", "precision", "recall")
        summary = {"experiment_id": identifier, "candidate": spec["name"],
                   "interpretation": "exploratory", "folds": 5,
                   "metrics": {metric: {"mean": float(folds_frame[metric].mean()),
                                        "sample_sd": float(folds_frame[metric].std(ddof=1))}
                               for metric in metrics},
                   "confusion": {key: int(folds_frame[key].sum()) for key in ("tp", "fp", "tn", "fn")},
                   "elapsed_seconds": time.monotonic() - started}
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        status = "complete"
    except Exception as error:
        (run_dir / "error.txt").write_text(f"{type(error).__name__}: {error}\n")
        raise
    finally:
        repository = Path(__file__).resolve().parents[2]
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repository, capture_output=True, text=True,
            check=False,
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain"], cwd=repository, capture_output=True, text=True,
            check=False,
        ).stdout.strip())
        metadata = {"run_id": run_id, "experiment_id": identifier, "candidate": spec["name"],
                    "status": status, "elapsed_seconds": time.monotonic() - started,
                    "started_utc": started_utc, "ended_utc": datetime.now(timezone.utc).isoformat(),
                    "git_commit": commit, "git_dirty": dirty,
                    "test_evaluated": False, "python": platform.python_version(),
                    "platform": platform.platform(), "cpu_count": os.cpu_count(),
                    "thread_limits": {name: os.environ.get(name) for name in
                                      ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
                    "warnings": warning_records,
                    "checksums": {name: sha256_file(run_dir / name) for name in
                                  ("folds.csv", "oof.csv", "summary.json") if (run_dir / name).exists()}}
        (run_dir / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")

        with (run_dir / status).open("x"):
            pass

    return run_dir
