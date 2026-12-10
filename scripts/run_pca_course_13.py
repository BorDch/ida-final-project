"""Evaluate the five course PCA rules on the saved SECOM development folds."""

import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from secom_baselines.data import load_verified_data
from secom_baselines.dimensionality import course_dimension_criteria
from secom_baselines.experiment import split_indices


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/experiments/pca_course_13"
RULES = ("kaiser", "broken_stick", "elbow", "condition_eigen_10", "cumulative_gt_95")
MODEL = {"C": 1.0, "penalty": "l2", "solver": "lbfgs",
         "class_weight": "balanced", "max_iter": 2000, "random_state": 42}


def digest(path: Path) -> str:
    """Hash a completed artifact without modifying it."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    """Write a no-clobber course-aligned experiment after freezing its config."""

    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    features, target, _, manifest = load_verified_data(
        ROOT / "data/raw", ROOT / "data/manifest.json"
    )
    development, _ = split_indices(
        target, ROOT / "data/splits/indices.json", manifest["split_sha256"]
    )
    configuration = {
        "status": "prespecified_before_fits",
        "source_commit": "d13a741",
        "source": "Lecture 4-3 slide 36 and PS05 cells 11-13",
        "input_features": 590,
        "positive_class": 1,
        "data_sha256": manifest["files"],
        "split_sha256": manifest["split_sha256"],
        "development_rows": development.tolist(),
        "folds": {"type": "StratifiedKFold", "n_splits": 5,
                  "shuffle": True, "random_state": 42},
        "preprocessing": "training-fold median keep_empty; VarianceThreshold; StandardScaler; SVD projection",
        "spectrum": "singular values squared / (n-1), then normalized to unit sum; divisor cancels",
        "rules": RULES,
        "full_control": "same preprocessing without projection",
        "model": MODEL,
        "metric": "average_precision_score for class 1; ROC-AUC secondary",
    }
    OUTPUT.mkdir(parents=True)
    (OUTPUT / "configuration.json").write_text(json.dumps(configuration, indent=2) + "\n")

    X = features.iloc[development]
    y = target.iloc[development]
    dimensions, fold_results, predictions = [], [], []
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for fold, (train, validation) in enumerate(folds.split(X, y), start=1):
        started = time.monotonic()
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        variance_filter = VarianceThreshold()
        scaler = StandardScaler()
        train_matrix = scaler.fit_transform(
            variance_filter.fit_transform(imputer.fit_transform(X.iloc[train]))
        )
        validation_matrix = scaler.transform(
            variance_filter.transform(imputer.transform(X.iloc[validation]))
        )
        _, singular, right = np.linalg.svd(train_matrix, full_matrices=False)
        eigenvalues = singular ** 2 / (len(train) - 1)
        choices = course_dimension_criteria(eigenvalues)
        preprocessing_seconds = time.monotonic() - started
        dimensions.append({
            "fold": fold, "training_rows": len(train),
            "validation_rows": len(validation),
            "active_features": train_matrix.shape[1],
            "numerical_rank_1e_10": int(np.sum(eigenvalues > 1e-10)),
            "preprocessing_seconds": preprocessing_seconds,
            **choices,
        })

        for rule, dimension in (("full", train_matrix.shape[1]),
                                *((name, choices[name]) for name in RULES)):
            if not 1 <= dimension <= right.shape[0]:
                raise ValueError(f"Invalid {rule} dimension {dimension} in fold {fold}")

            if rule == "full":
                fitted_train = train_matrix
                fitted_validation = validation_matrix
            else:
                fitted_train = train_matrix @ right[:dimension].T
                fitted_validation = validation_matrix @ right[:dimension].T

            model = LogisticRegression(**MODEL)
            model_started = time.monotonic()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.fit(fitted_train, y.iloc[train])
                scores = model.predict_proba(fitted_validation)[:, 1]

            truth = y.iloc[validation].to_numpy()
            fold_results.append({
                "fold": fold, "rule": rule, "dimension": dimension,
                "ap": average_precision_score(truth, scores),
                "roc_auc": roc_auc_score(truth, scores),
                "fit_score_seconds": time.monotonic() - model_started,
                "warnings": " | ".join(sorted({str(item.message) for item in caught})),
            })
            predictions.extend({
                "fold": fold, "rule": rule, "row_id": int(row_id),
                "y_true": int(label), "score_hex": float(score).hex(),
            } for row_id, label, score in zip(
                development[validation], truth, scores
            ))

    pd.DataFrame(dimensions).to_csv(OUTPUT / "dimension_counts.csv", index=False)
    pd.DataFrame(fold_results).to_csv(OUTPUT / "fold_results.csv", index=False)
    pd.DataFrame(predictions).to_csv(OUTPUT / "oof.csv", index=False)
    fingerprints = {name: digest(OUTPUT / name) for name in (
        "configuration.json", "dimension_counts.csv", "fold_results.csv", "oof.csv"
    )}
    (OUTPUT / "fingerprints.json").write_text(json.dumps(fingerprints, indent=2) + "\n")


if __name__ == "__main__":
    main()
