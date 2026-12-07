"""Repeat only the changed fold of the exact-correlation Kaiser study."""

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from secom_baselines.data import load_verified_data, sha256_file
from secom_baselines.dimensionality import correlation_eigenvalues, dimension_criteria
from secom_baselines.experiment import split_indices


OUTPUT = Path("results/experiments/pca_correction_001")
PREVIOUS = Path("results/experiments/deep_validation_001")


def main() -> None:
    """Write a new, development-only fold result without touching prior artifacts."""

    started = time.monotonic()
    features, target, _, manifest = load_verified_data(
        Path("data/raw"), Path("data/manifest.json")
    )
    development, _ = split_indices(
        target, Path("data/splits/indices.json"), manifest["split_sha256"]
    )
    X, y = features.iloc[development], target.iloc[development]
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y))
    train, validation = folds[0]

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    selector = VarianceThreshold()
    scaler = StandardScaler()
    train_values = scaler.fit_transform(selector.fit_transform(
        imputer.fit_transform(X.iloc[train])
    ))
    validation_values = scaler.transform(
        selector.transform(imputer.transform(X.iloc[validation]))
    )
    _, singular, right = np.linalg.svd(train_values, full_matrices=False)
    exact_eigenvalues = correlation_eigenvalues(singular, len(train))
    previous_eigenvalues = singular ** 2 / (len(train) - 1)
    old_dimension = dimension_criteria(previous_eigenvalues)["kaiser_gt_1"]
    dimension = dimension_criteria(exact_eigenvalues)["kaiser_gt_1"]
    if (old_dimension, dimension) != (116, 115):
        raise ValueError("Fold-1 dimension does not match the independent audit")

    model = LogisticRegression(
        C=1.0, penalty="l2", solver="lbfgs", class_weight="balanced",
        max_iter=2000, random_state=42,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(train_values @ right[:dimension].T, y.iloc[train])
        scores = model.predict_proba(
            validation_values @ right[:dimension].T
        )[:, 1]
    truth = y.iloc[validation].to_numpy()
    decisions = model.predict(validation_values @ right[:dimension].T)
    tn, fp, fn, tp = confusion_matrix(truth, decisions, labels=[0, 1]).ravel()
    old = pd.read_csv(PREVIOUS / "pca_downstream.csv")
    old_row = old.loc[(old.fold == 1) & (old.rule == "kaiser")].iloc[0]

    OUTPUT.mkdir(parents=True, exist_ok=False)
    predictions = pd.DataFrame({
        "row_index": development[validation], "y_true": truth,
        "score": scores, "default_prediction": decisions,
    })
    predictions.to_csv(OUTPUT / "fold_1_predictions.csv", index=False, float_format="%.17g")
    result = {
        "experiment_id": "pca_correction_001_fold_1",
        "protocol": "seed-42 five-fold development CV; only changed fold 1 repeated",
        "training_row_indices": development[train].tolist(),
        "validation_row_indices": development[validation].tolist(),
        "training_positive": int(y.iloc[train].sum()),
        "validation_positive": int(y.iloc[validation].sum()),
        "old_sample_covariance_dimension": old_dimension,
        "exact_correlation_dimension": dimension,
        "old_sample_covariance_ap": float(old_row.ap),
        "corrected_metrics": {
            "ap": float(average_precision_score(truth, scores)),
            "roc_auc": float(roc_auc_score(truth, scores)),
            "balanced_accuracy": float(balanced_accuracy_score(truth, decisions)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        },
        "feature_count_after_filter": int(train_values.shape[1]),
        "normalization": "StandardScaler ddof=0; correlation eigenvalues = singular**2 / n",
        "model": "LogisticRegression(C=1, penalty='l2', solver='lbfgs', class_weight='balanced', max_iter=2000, random_state=42)",
        "seed": 42,
        "data_hashes": manifest["files"],
        "split_sha256": manifest["split_sha256"],
        "python_packages": {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__},
        "warnings": [str(item.message) for item in caught],
        "runtime_seconds": time.monotonic() - started,
        "holdout_evaluated": False,
    }
    (OUTPUT / "fold_1_result.json").write_text(json.dumps(result, indent=2) + "\n")
    fingerprints = {
        name: sha256_file(OUTPUT / name)
        for name in ("fold_1_predictions.csv", "fold_1_result.json")
    }
    (OUTPUT / "fingerprints.json").write_text(json.dumps(fingerprints, indent=2) + "\n")
    print(json.dumps({"old_ap": result["old_sample_covariance_ap"],
                      "corrected_ap": result["corrected_metrics"]["ap"],
                      "dimension": dimension, "runtime_seconds": result["runtime_seconds"]}))


if __name__ == "__main__":
    main()
