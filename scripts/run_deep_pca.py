"""Development-only descriptive PCA and fold-local dimension comparisons."""

import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from secom_baselines.dimensionality import dimension_criteria
from run_deep_validation import ROOT, load_development, update_manifest


def fitted_spectrum(X_train: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Fit preprocessing and ordered right singular vectors on training only."""

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    variance_filter = VarianceThreshold()
    scaler = StandardScaler()
    imputed = imputer.fit_transform(X_train)
    filtered = variance_filter.fit_transform(imputed)
    standardized = scaler.fit_transform(filtered)
    left, singular, right = np.linalg.svd(standardized, full_matrices=False)
    del left
    eigenvalues = singular ** 2 / (len(X_train) - 1)
    metadata = {"original_features": X_train.shape[1],
                "nonconstant_features": filtered.shape[1],
                "numerical_rank": int(np.linalg.matrix_rank(standardized)),
                "near_zero_eigenvalues": int(np.sum(eigenvalues < 1e-10)),
                "criteria": dimension_criteria(eigenvalues)}
    return eigenvalues, right, standardized, metadata


def main() -> None:
    """Save descriptive spectrum and isolated downstream AP comparison."""

    X, y, _, development, _ = load_development()
    started = time.monotonic()
    eigenvalues, _, _, descriptive = fitted_spectrum(X)
    ratios = eigenvalues / eigenvalues.sum()
    pd.DataFrame({"component": np.arange(1, len(eigenvalues) + 1),
                  "eigenvalue": eigenvalues,
                  "explained_ratio": ratios,
                  "cumulative_ratio": np.cumsum(ratios)}).to_csv(
        ROOT / "pca_spectrum.csv", index=False
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(np.arange(1, len(eigenvalues) + 1), eigenvalues)
    axes[0].axhline(1, color="darkred", linestyle="--")
    axes[0].set(xlabel="Component", ylabel="Covariance eigenvalue", title="SECOM development scree")
    axes[1].plot(np.arange(1, len(eigenvalues) + 1), np.cumsum(ratios))
    axes[1].set(xlabel="Components retained", ylabel="Cumulative variance share",
                ylim=(0, 1.02), title="Explained variance")
    fig.tight_layout()
    fig.savefig(ROOT / "pca_spectrum.png", dpi=160)
    plt.close(fig)
    results = []
    fold_dimensions = []
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (train, valid) in enumerate(folds.split(X, y), start=1):
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        selector = VarianceThreshold()
        scaler = StandardScaler()
        train_values = scaler.fit_transform(selector.fit_transform(
            imputer.fit_transform(X.iloc[train])
        ))
        valid_values = scaler.transform(selector.transform(imputer.transform(X.iloc[valid])))
        _, singular, right = np.linalg.svd(train_values, full_matrices=False)
        values = singular ** 2 / (len(train) - 1)
        criteria = dimension_criteria(values)
        fold_dimensions.append({"fold": fold, "train_positive": int(y.iloc[train].sum()),
                                "validation_positive": int(y.iloc[valid].sum()),
                                "nonconstant_features": train_values.shape[1], **criteria})
        choices = {"full": None, "fixed_10": 10, "fixed_25": 25,
                   "fixed_50": 50, "fixed_100": 100,
                   "kaiser": criteria["kaiser_gt_1"],
                   "broken_stick_prefix": criteria["broken_stick_prefix"],
                   "condition_sigma_10": criteria["condition_sigma_10"],
                   "condition_lambda_10": criteria["condition_lambda_10"]}
        for name, dimension in choices.items():
            if dimension == 0:
                results.append({"fold": fold, "rule": name, "dimension": 0,
                                "status": "skipped_zero_components", "ap": None})
                continue
            if dimension is None:
                train_projected, valid_projected = train_values, valid_values
                retained = train_values.shape[1]
            else:
                retained = min(dimension, right.shape[0])
                train_projected = train_values @ right[:retained].T
                valid_projected = valid_values @ right[:retained].T
            model = LogisticRegression(C=1.0, penalty="l2", solver="lbfgs",
                                       class_weight="balanced", max_iter=2000,
                                       random_state=42)
            model.fit(train_projected, y.iloc[train])
            scores = model.predict_proba(valid_projected)[:, 1]
            results.append({"fold": fold, "rule": name, "dimension": retained,
                            "status": "completed",
                            "ap": float(average_precision_score(y.iloc[valid], scores))})
        print(f"PCA fold {fold} complete", flush=True)
    pd.DataFrame(fold_dimensions).to_csv(ROOT / "pca_fold_dimensions.csv", index=False)
    pd.DataFrame(results).to_csv(ROOT / "pca_downstream.csv", index=False)
    descriptive["elapsed_seconds"] = time.monotonic() - started
    (ROOT / "pca_descriptive.json").write_text(json.dumps(descriptive, indent=2) + "\n")
    update_manifest(3, completed=True)


if __name__ == "__main__":
    main()
