"""Prespecified fold-isolated median comparisons while Igor's KNN provenance is pending."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from secom_baselines.data import load_verified_data


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/experiments/igor_safe_median_11a_exact"


def main() -> None:

    if OUTPUT.exists():
        raise FileExistsError(f"No-clobber output already exists: {OUTPUT}")

    features, target, _, manifest = load_verified_data(
        ROOT / "data/raw", ROOT / "data/manifest.json"
    )
    split_path = ROOT / "data/splits/indices.json"
    from secom_baselines.experiment import split_indices

    development, _ = split_indices(target, split_path, manifest["split_sha256"])
    variants = ("median", "median_indicators")
    classifiers = ("F12_logistic_l2_c1", "E02_extra_trees_200_leaf2")
    configuration = {
        "status": "prespecified before fits",
        "source_commit": "d13a741",
        "development_rows": development.tolist(),
        "folds": {"type": "StratifiedKFold", "n_splits": 5, "shuffle": True, "random_state": 42},
        "variants": variants,
        "classifiers": {
            classifiers[0]: {"C": 1, "penalty": "l2", "solver": "lbfgs", "class_weight": "balanced", "max_iter": 2000, "random_state": 42},
            classifiers[1]: {"n_estimators": 200, "min_samples_leaf": 2, "class_weight": "balanced", "n_jobs": 1, "random_state": 42},
        },
        "preprocessing": "SimpleImputer(median, keep_empty_features=True, add_indicator=variant); VarianceThreshold; StandardScaler",
        "metric_positive_class": 1,
        "threshold": 0.5,
        "data_sha256": manifest["files"],
        "split_sha256": manifest["split_sha256"],
    }
    OUTPUT.mkdir(parents=True)
    (OUTPUT / "configuration.json").write_text(json.dumps(configuration, indent=2) + "\n")

    X = features.iloc[development]
    y = target.iloc[development]
    fold_rows, prediction_rows = [], []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for fold, (train, validation) in enumerate(cv.split(X, y), start=1):
        for variant in variants:
            for name in classifiers:
                params = configuration["classifiers"][name]
                estimator = (
                    LogisticRegression(**params) if name.startswith("F12")
                    else ExtraTreesClassifier(**params)
                )
                pipeline = Pipeline([
                    ("impute", SimpleImputer(
                        strategy="median", keep_empty_features=True,
                        add_indicator=(variant == "median_indicators")
                    )),
                    ("filter", VarianceThreshold()),
                    ("scale", StandardScaler()),
                    ("classifier", estimator),
                ])
                started = time.monotonic()
                pipeline.fit(X.iloc[train], y.iloc[train])
                scores = pipeline.predict_proba(X.iloc[validation])[:, 1]
                predictions = pipeline.predict(X.iloc[validation])
                elapsed = time.monotonic() - started
                truth = y.iloc[validation].to_numpy()
                tn, fp, fn, tp = confusion_matrix(truth, predictions, labels=[0, 1]).ravel()
                fold_rows.append({
                    "variant": variant, "classifier": name, "fold": fold,
                    "input_features": X.shape[1],
                    "imputed_features": pipeline.named_steps["impute"].transform(X.iloc[validation]).shape[1],
                    "model_features": int(pipeline.named_steps["filter"].get_support().sum()),
                    "ap": average_precision_score(truth, scores),
                    "roc_auc": roc_auc_score(truth, scores),
                    "balanced_accuracy": balanced_accuracy_score(truth, predictions),
                    "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
                    "runtime_seconds": elapsed,
                })
                prediction_rows.extend({
                    "variant": variant, "classifier": name, "fold": fold,
                    "row_id": int(row_id), "y_true": int(label),
                    "score_hex": float(score).hex(), "prediction": int(prediction),
                } for row_id, label, score, prediction in zip(
                    development[validation], truth, scores, predictions
                ))

    pd.DataFrame(fold_rows).to_csv(OUTPUT / "fold_metrics.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(OUTPUT / "predictions.csv", index=False)


if __name__ == "__main__":
    main()
