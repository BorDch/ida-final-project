"""Check the saved Kaiser rule against an exact correlation-matrix convention."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from secom_baselines.data import load_verified_data
from secom_baselines.experiment import split_indices


ROOT = Path(__file__).resolve().parents[1]


def verify() -> dict:
    """Recompute unsupervised training-fold spectra without fitting classifiers."""

    manifest_path = ROOT / "data/manifest.json"
    X, y, _, manifest = load_verified_data(ROOT / "data/raw", manifest_path)
    development, _ = split_indices(
        y, ROOT / "data/splits/indices.json", manifest["split_sha256"]
    )
    X, y = X.iloc[development], y.iloc[development]
    saved = pd.read_csv(ROOT / "results/experiments/deep_validation_001/pca_fold_dimensions.csv")
    records = []
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (train, _) in enumerate(splitter.split(X, y), start=1):
        imputed = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(
            X.iloc[train]
        )
        filtered = VarianceThreshold().fit_transform(imputed)
        standardized = StandardScaler().fit_transform(filtered)
        singular = np.linalg.svd(standardized, compute_uv=False)
        sample_eigenvalues = singular ** 2 / (len(train) - 1)
        correlation_eigenvalues = singular ** 2 / len(train)
        sample_count = int((sample_eigenvalues > 1).sum())
        correlation_count = int((correlation_eigenvalues > 1).sum())
        assert sample_count == int(saved.loc[saved.fold == fold, "kaiser_gt_1"].iloc[0])
        records.append({"fold": fold, "training_rows": len(train),
                        "saved_sample_covariance_count": sample_count,
                        "exact_correlation_count": correlation_count})
    spectrum = pd.read_csv(
        ROOT / "results/experiments/deep_validation_001/pca_spectrum.csv"
    )
    full_sample = int((spectrum.eigenvalue > 1).sum())
    full_correlation = int((spectrum.eigenvalue * (len(X) - 1) / len(X) > 1).sum())
    correction = ROOT / "results/experiments/pca_correction_001/fold_1_result.json"
    corrected_status = "not run"
    if correction.exists():
        result = json.loads(correction.read_text())
        if result["exact_correlation_dimension"] != records[0]["exact_correlation_count"]:
            raise ValueError("Corrected fold dimension does not match audit")
        corrected_status = "fold 1 only; folds 2–5 unchanged"
    return {"status": "verified", "issue": "sample-covariance versus correlation denominator",
            "full_development_sample_count": full_sample,
            "full_development_exact_correlation_count": full_correlation,
            "folds": records,
            "classification_at_exact_correlation_dimensions": corrected_status}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    encoded = json.dumps(verify(), indent=2) + "\n"
    if arguments.output:
        with arguments.output.open("x") as destination:
            destination.write(encoded)
    else:
        print(encoded, end="")
