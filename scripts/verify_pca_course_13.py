"""Independently verify course PCA dimensions and saved development OOF metrics."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from secom_baselines.data import load_verified_data
from secom_baselines.experiment import split_indices


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "evidence_13/pca_course"


def independent_dimensions(matrix: np.ndarray) -> dict[str, int]:
    """Calculate lecture rules directly from a training-fold singular spectrum."""

    singular = np.linalg.svd(matrix, compute_uv=False)
    values = singular ** 2
    shares = values / values.sum()
    dimension = len(shares)
    expected = np.array([
        np.sum(1 / np.arange(index, dimension + 1)) / dimension
        for index in range(1, dimension + 1)
    ])
    below = np.flatnonzero(shares < expected)
    curvature = shares[2:] - 2 * shares[1:-1] + shares[:-2]
    turning = np.flatnonzero(curvature > 0)
    cumulative = np.flatnonzero(np.cumsum(shares) > 0.95)
    return {
        "kaiser": int(np.count_nonzero(shares > 1 / dimension)),
        "broken_stick": int(below[0]) if len(below) else dimension,
        "elbow": int(turning[0] + 1) if len(turning) else dimension,
        "condition_eigen_10": int(np.count_nonzero(shares >= shares[0] / 10)),
        "cumulative_gt_95": int(cumulative[0] + 1) if len(cumulative) else dimension,
    }


def verify() -> dict:
    """Check result hashes, fold identities, course dimensions, and all AP/AUC."""

    provenance = json.loads((ROOT / "evidence_13/provenance.json").read_text())
    for item in provenance["files"]:
        content = (ROOT / item["copy"]).read_bytes()
        assert hashlib.sha256(content).hexdigest() == item["sha256"]
        assert len(content) == item["bytes"]
        original = ROOT / item["source"]
        if original.exists():
            assert original.read_bytes() == content

    final_fingerprints = json.loads((RESULT / "fingerprints_final.json").read_text())
    for name, expected in final_fingerprints.items():
        assert hashlib.sha256((RESULT / name).read_bytes()).hexdigest() == expected

    fingerprints = json.loads((RESULT / "fingerprints.json").read_text())
    for name, expected in fingerprints.items():
        assert hashlib.sha256((RESULT / name).read_bytes()).hexdigest() == expected

    features, target, _, manifest = load_verified_data(
        ROOT / "data/raw", ROOT / "data/manifest.json"
    )
    development, holdout = split_indices(
        target, ROOT / "data/splits/indices.json", manifest["split_sha256"]
    )
    configuration = json.loads((RESULT / "configuration.json").read_text())
    assert configuration["development_rows"] == development.tolist()
    assert configuration["data_sha256"] == manifest["files"]
    assert configuration["split_sha256"] == manifest["split_sha256"]

    dimensions = pd.read_csv(RESULT / "dimension_counts.csv")
    folds = pd.read_csv(RESULT / "fold_results.csv")
    oof = pd.read_csv(RESULT / "oof.csv")
    plan = list(StratifiedKFold(
        n_splits=5, shuffle=True, random_state=42
    ).split(features.iloc[development], target.iloc[development]))
    rules = ("full", "kaiser", "broken_stick", "elbow",
             "condition_eigen_10", "cumulative_gt_95")

    for number, (train, validation) in enumerate(plan, start=1):
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        filtered = VarianceThreshold()
        scaled = StandardScaler().fit_transform(filtered.fit_transform(
            imputer.fit_transform(features.iloc[development[train]])
        ))
        derived = independent_dimensions(scaled)
        saved = dimensions.loc[dimensions.fold == number].iloc[0]
        assert saved.active_features == scaled.shape[1]
        for rule, count in derived.items():
            assert saved[rule] == count, (number, rule)

        for rule in rules:
            records = oof[(oof.fold == number) & (oof.rule == rule)]
            result = folds[(folds.fold == number) & (folds.rule == rule)].iloc[0]
            assert records.row_id.tolist() == development[validation].tolist()
            truth = target.iloc[development[validation]].to_numpy()
            assert np.array_equal(records.y_true.to_numpy(), truth)
            scores = records.score_hex.map(float.fromhex).to_numpy()
            assert np.isfinite(scores).all()
            assert np.isclose(average_precision_score(truth, scores), result.ap, atol=1e-14)
            assert np.isclose(roc_auc_score(truth, scores), result.roc_auc, atol=1e-14)
            assert result.dimension == (scaled.shape[1] if rule == "full" else derived[rule])

    for rule in rules:
        rows = oof[oof.rule == rule]
        assert len(rows) == 1253 and rows.row_id.is_unique
        assert set(rows.row_id) == set(development)
        assert not set(rows.row_id) & set(holdout)

    historical = pd.read_csv(
        ROOT / "portable_evidence/results/experiments/deep_validation_001/pca_downstream.csv"
    )
    for new, old in (("full", "full"), ("broken_stick", "broken_stick_prefix"),
                     ("condition_eigen_10", "condition_lambda_10")):
        current = folds[folds.rule == new].sort_values("fold")
        prior = historical[historical.rule == old].sort_values("fold")
        assert np.allclose(current.ap, prior.ap, atol=1e-12)
        assert np.array_equal(current.dimension.to_numpy(), prior.dimension.to_numpy())

    current_kaiser = folds[folds.rule == "kaiser"].sort_values("fold")
    prior_kaiser = historical[historical.rule == "kaiser"].sort_values("fold")
    assert np.allclose(current_kaiser.ap.iloc[1:], prior_kaiser.ap.iloc[1:], atol=1e-12)
    corrected = json.loads((ROOT / "portable_evidence/results/experiments/pca_correction_001/fold_1_result.json").read_text())
    assert np.isclose(current_kaiser.ap.iloc[0], corrected["corrected_metrics"]["ap"], atol=1e-12)

    return {"status": "passed", "fingerprints": len(fingerprints),
            "review_copy_files": len(provenance["files"]),
            "independent_dimension_folds": 5,
            "fold_metric_records": len(folds),
            "oof_rows": len(oof),
            "historical_parity_rules": ["full", "broken_stick", "condition_eigen_10"],
            "holdout_prediction_rows": 0}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
