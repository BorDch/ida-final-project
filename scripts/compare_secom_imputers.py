"""Evaluate three donor-first preparations with a fixed SVM on five development folds."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from secom_baselines.data import load_verified_data
from secom_baselines.experiment import split_indices
from secom_imputers import DonorFirstImputer, copy_available, training_donors
from sparse_sensor_outages import (
    outage_diagnostics,
    outage_scenarios,
    pool_outage_diagnostics,
    summarize_outage_groups,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/imputation_study"
HOT_DECK_SEEDS = (42, 43, 44, 45, 46)
MEASURES = (
    "average_precision", "roc_auc", "balanced_accuracy", "tp", "fp", "tn", "fn",
    "predicted_positive_rate", "support_vectors",
)


def fit_svm(values: np.ndarray, labels: pd.Series) -> Pipeline:
    """Learn scaling and an RBF SVM on completed training rows."""

    estimator = make_pipeline(
        VarianceThreshold(),
        StandardScaler(),
        SVC(C=1.0, kernel="rbf", gamma="scale", class_weight="balanced"),
    )
    return estimator.fit(values, labels)


def score_scenario(
    estimator: Pipeline,
    completed: np.ndarray,
    labels: pd.Series,
    settings: dict,
) -> tuple[dict, pd.DataFrame]:
    """Score failure margins and apply the estimator's default zero boundary."""

    if not np.array_equal(estimator.classes_, [0, 1]):
        raise ValueError("Positive SVM margins must indicate the failure class")

    margins = estimator.decision_function(completed)
    prediction = estimator.predict(completed)
    tn, fp, fn, tp = confusion_matrix(labels, prediction, labels=[0, 1]).ravel()
    record = {
        **settings,
        "average_precision": average_precision_score(labels, margins),
        "roc_auc": roc_auc_score(labels, margins),
        "balanced_accuracy": balanced_accuracy_score(labels, prediction),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "predicted_positive_rate": prediction.mean(),
        "support_vectors": sum(estimator.named_steps["svc"].n_support_),
        "validation_rows": len(labels),
        "validation_failures": labels.sum(),
    }
    predictions = pd.DataFrame({
        **settings,
        "row_index": labels.index,
        "y_true": labels.to_numpy(),
        "decision_margin": margins,
        "prediction": prediction,
    })
    return record, predictions


def scenario_coverage(
    fold: int,
    name: str,
    original: pd.DataFrame,
    inputs: pd.DataFrame,
    targets: list[str],
    copied: np.ndarray,
) -> dict:
    """Count all validation gaps and separate artificially hidden target readings."""

    positions = original.columns.get_indexer(targets)
    missing = inputs.isna().to_numpy()
    hidden = missing & original.notna().to_numpy()
    recovered = missing & np.isfinite(copied)
    return {
        "fold": fold,
        "scenario": name,
        "target_sensors": ",".join(targets),
        "target_count": len(targets),
        "total_cells": inputs.size,
        "missing_before_copy": missing.sum(),
        "missing_after_copy": np.isnan(copied).sum(),
        "target_missing_before_copy": missing[:, positions].sum(),
        "target_missing_after_copy": np.isnan(copied[:, positions]).sum(),
        "newly_hidden_observed": hidden.sum(),
        "newly_hidden_exactly_recovered": (hidden & recovered).sum(),
    }


def evaluate_fold(
    fold: int,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    y_train: pd.Series,
    y_validation: pd.Series,
    pairs: pd.DataFrame,
) -> tuple[list, list, list, list]:
    """Fit on naturally incomplete training rows and stress only the validation inputs."""

    donors = training_donors(train, pairs)
    records, predictions, coverage, diagnostics = [], [], [], []
    copied_train = copy_available(train.to_numpy(), donors)
    scenarios = []
    for name, inputs, targets in outage_scenarios(train, validation):
        copied = copy_available(inputs.to_numpy(), donors)
        covered = inputs.isna().to_numpy() & np.isfinite(copied)
        scenarios.append((name, inputs, targets, covered))
        counts = scenario_coverage(fold, name, validation, inputs, targets, copied)
        counts["train_missing_before_copy"] = int(train.isna().sum().sum())
        counts["train_missing_after_copy"] = int(np.isnan(copied_train).sum())
        coverage.append(counts)
        if name == "all_sparse":
            coverage.append({**counts, "scenario": "all_sparse_controlled"})

    sparse = train.isna().mean().gt(0.5).to_numpy()
    methods = [("median", None), ("knn", None)] + [("hot_deck", s) for s in HOT_DECK_SEEDS]
    for method, seed in methods:
        imputer = DonorFirstImputer(method=method, donors=donors, seed=42 if seed is None else seed)
        imputer.fit(train.to_numpy())
        prepared = imputer.transform(train.to_numpy(), row_ids=train.index.to_numpy())
        estimator = fit_svm(prepared, y_train)

        # The matched control keeps every nonsparse training and validation value
        # on the donor-first median preparation, then varies only the sparse sensors.
        if method == "median":
            median_train = prepared
        controlled_train = prepared.copy()
        controlled_train[:, ~sparse] = median_train[:, ~sparse]
        controlled_svm = estimator if method == "median" else fit_svm(controlled_train, y_train)
        for name, inputs, targets, covered in scenarios:
            result = imputer.transform(inputs.to_numpy(), row_ids=validation.index.to_numpy())
            settings = {"fold": fold, "method": method, "seed": seed, "scenario": name}
            record, oof = score_scenario(estimator, result, y_validation, settings)
            records.append(record)
            predictions.append(oof)
            diagnostics.extend(outage_diagnostics(
                fold, name, method, validation, inputs, result, targets, covered, seed=seed,
            ))
            if name == "all_sparse":
                if method == "median":
                    median_outage = result
                controlled = result.copy()
                controlled[:, ~sparse] = median_outage[:, ~sparse]
                record, oof = score_scenario(
                    controlled_svm, controlled, y_validation,
                    {**settings, "scenario": "all_sparse_controlled"},
                )
                records.append(record)
                predictions.append(oof)
    return records, predictions, coverage, diagnostics


def save_scores(records: list[dict], predictions: list[pd.DataFrame]) -> None:
    """Average randomized runs within fold before taking five-fold means and sample SDs."""

    scores = pd.DataFrame(records)
    scores["seed"] = scores.seed.astype("Int64")
    oof = pd.concat(predictions, ignore_index=True)
    oof["seed"] = oof.seed.astype("Int64")
    groups = ["scenario", "method", "seed"]
    for _, subset in oof.groupby(groups, dropna=False):
        if subset.row_index.duplicated().any():
            raise ValueError("Repeated development row within a preparation, seed and scenario")

    keys = ["fold", "scenario", "method"]
    grouped = scores.groupby(keys)
    folds = grouped[list(MEASURES)].mean()
    folds["seed_count"] = grouped.size()
    folds["seed_sd_ap"] = grouped.average_precision.std()
    folds["validation_rows"] = grouped.validation_rows.first()
    folds["validation_failures"] = grouped.validation_failures.first()
    folds = folds.reset_index()
    reference = folds.loc[folds.method.eq("median"), ["fold", "scenario", "average_precision"]]
    folds = folds.merge(
        reference.rename(columns={"average_precision": "median_ap"}),
        on=["fold", "scenario"],
        validate="many_to_one",
    )
    folds["paired_delta_ap"] = folds.average_precision - folds.median_ap

    summary_columns = [*MEASURES, "paired_delta_ap"]
    summary = folds.groupby(["scenario", "method"])[summary_columns].agg(["mean", "std"])
    summary.columns = ["_".join(fields) for fields in summary.columns]
    summary["n_folds"] = folds.groupby(["scenario", "method"]).size()
    scores.to_csv(OUT / "svm_seed_folds.csv", index=False)
    folds.to_csv(OUT / "svm_folds.csv", index=False)
    summary.to_csv(OUT / "svm_summary.csv")
    oof.to_csv(OUT / "svm_oof.csv.gz", index=False)


def run() -> None:
    """Apply the original SECOM split and avoid using validation fields to identify donors."""

    features, labels, _, manifest = load_verified_data(
        ROOT / "data/raw", ROOT / "data/manifest.json"
    )
    development, _ = split_indices(labels, ROOT / manifest["split_file"], manifest["split_sha256"])
    features, labels = features.iloc[development], labels.iloc[development]
    columns = ["fold", "sensor", "partner", "train_joint_observations", "train_exact_matches"]
    pairs = pd.read_csv(OUT / "donor_pairs.csv", usecols=columns)
    all_records, all_predictions, all_coverage, all_diagnostics = [], [], [], []
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (train, validation) in enumerate(splitter.split(features, labels), start=1):
        records, predictions, coverage, diagnostics = evaluate_fold(
            fold, features.iloc[train], features.iloc[validation],
            labels.iloc[train], labels.iloc[validation], pairs.loc[pairs.fold.eq(fold)],
        )
        all_records.extend(records)
        all_predictions.extend(predictions)
        all_coverage.extend(coverage)
        all_diagnostics.extend(diagnostics)
        print(f"Finished SVM fold {fold}", flush=True)

    save_scores(all_records, all_predictions)
    pd.DataFrame(all_coverage).to_csv(OUT / "svm_coverage.csv", index=False)
    pooled = pool_outage_diagnostics(all_diagnostics)
    pooled.to_csv(OUT / "svm_sensor_diagnostics.csv", index=False)
    summarize_outage_groups(pooled).to_csv(OUT / "svm_group_diagnostics.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
