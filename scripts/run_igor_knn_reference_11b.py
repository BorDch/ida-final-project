"""Run one prespecified, fold-isolated sklearn KNN reference on SECOM development."""

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from secom_baselines.data import load_verified_data
from secom_baselines.experiment import split_indices


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/experiments/igor_independent_knn_11b"


def main() -> None:

    if OUTPUT.exists():
        raise FileExistsError(f"No-clobber output already exists: {OUTPUT}")

    features, target, _, manifest = load_verified_data(
        ROOT / "data/raw", ROOT / "data/manifest.json"
    )
    development, _ = split_indices(
        target, ROOT / "data/splits/indices.json", manifest["split_sha256"]
    )
    classifiers = {
        "F12_logistic_l2_c1": {
            "C": 1, "penalty": "l2", "solver": "lbfgs",
            "class_weight": "balanced", "max_iter": 2000, "random_state": 42,
        },
        "E02_extra_trees_200_leaf2": {
            "n_estimators": 200, "min_samples_leaf": 2,
            "class_weight": "balanced", "n_jobs": 1, "random_state": 42,
        },
    }
    configuration = {
        "status": "prespecified before fits",
        "method": "independent_sklearn_knn_reference_not_igor_sparse_knn",
        "source_commit": "d13a741",
        "data_sha256": manifest["files"],
        "split_sha256": manifest["split_sha256"],
        "development_rows": development.tolist(),
        "folds": {"type": "StratifiedKFold", "n_splits": 5, "shuffle": True, "random_state": 42},
        "input_schema": [f"sensor_{index:03d}" for index in range(features.shape[1])],
        "pre_distance_scaler": "StandardScaler fitted on training fold; NaNs ignored in fit and preserved in transform",
        "imputer": {"class": "KNNImputer", "n_neighbors": 5,
                    "weights": "uniform", "metric": "nan_euclidean",
                    "keep_empty_features": True},
        "postprocessing": "VarianceThreshold then StandardScaler, both training-fold fitted",
        "classifiers": classifiers,
        "metric_positive_class": 1,
        "threshold": 0.5,
        "reference_median_directory": "results/experiments/igor_safe_median_11a_exact",
    }
    OUTPUT.mkdir(parents=True)
    (OUTPUT / "configuration.json").write_text(json.dumps(configuration, indent=2) + "\n")

    X = features.iloc[development]
    y = target.iloc[development]
    fold_rows, prediction_rows = [], []
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for fold, (train, validation) in enumerate(splitter.split(X, y), start=1):
        for name, parameters in classifiers.items():
            estimator = (
                LogisticRegression(**parameters) if name.startswith("F12")
                else ExtraTreesClassifier(**parameters)
            )
            pipeline = Pipeline([
                ("pre_distance_scale", StandardScaler()),
                ("impute", KNNImputer(
                    n_neighbors=5, weights="uniform", metric="nan_euclidean",
                    keep_empty_features=True,
                )),
                ("filter", VarianceThreshold()),
                ("scale", StandardScaler()),
                ("classifier", estimator),
            ])
            started = time.monotonic()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                pipeline.fit(X.iloc[train], y.iloc[train])
                transformed = pipeline[:-1].transform(X.iloc[validation])
                fitted_classifier = pipeline.named_steps["classifier"]
                scores = fitted_classifier.predict_proba(transformed)[:, 1]
                predictions = fitted_classifier.predict(transformed)

            if not np.isfinite(transformed).all():
                raise ValueError(f"Nonfinite KNN features in fold {fold}, {name}")

            truth = y.iloc[validation].to_numpy()
            tn, fp, fn, tp = confusion_matrix(truth, predictions, labels=[0, 1]).ravel()
            fold_rows.append({
                "variant": "sklearn_knn5_scaled", "classifier": name, "fold": fold,
                "input_features": X.shape[1],
                "imputed_features": pipeline.named_steps["impute"].n_features_in_,
                "model_features": transformed.shape[1],
                "ap": average_precision_score(truth, scores),
                "roc_auc": roc_auc_score(truth, scores),
                "balanced_accuracy": balanced_accuracy_score(truth, predictions),
                "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
                "runtime_seconds": time.monotonic() - started,
                "warnings": " | ".join(sorted(set(str(item.message) for item in caught))),
            })
            prediction_rows.extend({
                "variant": "sklearn_knn5_scaled", "classifier": name,
                "fold": fold, "row_id": int(row_id), "y_true": int(label),
                "score_hex": float(score).hex(), "prediction": int(prediction),
            } for row_id, label, score, prediction in zip(
                development[validation], truth, scores, predictions
            ))

    pd.DataFrame(fold_rows).to_csv(OUTPUT / "fold_metrics.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(OUTPUT / "predictions.csv", index=False)


if __name__ == "__main__":
    main()
