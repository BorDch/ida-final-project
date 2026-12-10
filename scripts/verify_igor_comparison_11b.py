"""Read-only independent verification of the three development imputation variants."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from secom_baselines.batch_engine import candidate_specs
from secom_baselines.data import load_verified_data
from secom_baselines.experiment import split_indices


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence_12/imputation"
MEDIAN = EVIDENCE / "median_variants"
KNN = EVIDENCE / "independent_knn5"


def verify_evidence_manifest() -> int:
    """Check portable imputation copies and available local source correspondence."""

    manifest = json.loads((EVIDENCE / "manifest.json").read_text())
    assert manifest["schema_version"] == 1
    for record in manifest["files"]:
        copy = ROOT / record["copy"]
        content = copy.read_bytes()
        assert hashlib.sha256(content).hexdigest() == record["copy_sha256"]
        assert len(content) == record["bytes"]
        source = ROOT / record["source"]
        if source.exists():
            assert hashlib.sha256(source.read_bytes()).hexdigest() == record["source_sha256"]
            assert content == source.read_bytes()
    return len(manifest["files"])


def verify() -> dict:
    """Recompute all fold metrics and enforce exact saved sample identities."""

    copied_files_verified = verify_evidence_manifest()
    features, target, _, manifest = load_verified_data(
        ROOT / "data/raw", ROOT / "data/manifest.json"
    )
    development, holdout = split_indices(
        target, ROOT / "data/splits/indices.json", manifest["split_sha256"]
    )
    plans = list(StratifiedKFold(
        n_splits=5, shuffle=True, random_state=42
    ).split(features.iloc[development], target.iloc[development]))
    historical = {item["name"]: item["parameters"] for item in candidate_specs()}
    expected = {
        "F12_logistic_l2_c1": historical["logistic_l2_c1"],
        "E02_extra_trees_200_leaf2": historical["extra_trees_200_leaf2"],
    }
    summaries = []
    fold_data = []

    for directory, variants in (
        (MEDIAN, ("median", "median_indicators")),
        (KNN, ("sklearn_knn5_scaled",)),
    ):
        configuration = json.loads((directory / "configuration.json").read_text())
        assert configuration["classifiers"] == expected
        assert configuration["development_rows"] == development.tolist()
        assert configuration["split_sha256"] == manifest["split_sha256"]
        assert configuration["data_sha256"] == manifest["files"]
        metrics = pd.read_csv(directory / "fold_metrics.csv")
        predictions = pd.read_csv(directory / "predictions.csv")
        assert set(metrics.variant) == set(variants)
        assert set(predictions.variant) == set(variants)

        for (variant, classifier), records in predictions.groupby(["variant", "classifier"]):
            assert len(records) == 1253
            assert records.row_id.is_unique
            assert set(records.row_id) == set(development)
            assert not set(records.row_id) & set(holdout)
            assert set(records.y_true) == {0, 1}
            scores = records.score_hex.map(float.fromhex).to_numpy()
            assert np.isfinite(scores).all()

            for fold, (_, validation) in enumerate(plans, start=1):
                part = records[records.fold == fold]
                assert part.row_id.tolist() == development[validation].tolist()
                truth = target.iloc[development[validation]].to_numpy()
                assert np.array_equal(part.y_true.to_numpy(), truth)
                score = part.score_hex.map(float.fromhex).to_numpy()
                predicted = part.prediction.to_numpy()
                saved = metrics[(metrics.variant == variant)
                                & (metrics.classifier == classifier)
                                & (metrics.fold == fold)].iloc[0]
                tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
                assert np.isclose(average_precision_score(truth, score), saved.ap, atol=1e-14)
                assert np.isclose(roc_auc_score(truth, score), saved.roc_auc, atol=1e-14)
                assert np.isclose(balanced_accuracy_score(truth, predicted),
                                  saved.balanced_accuracy, atol=1e-14)
                assert (tn, fp, fn, tp) == (saved.tn, saved.fp, saved.fn, saved.tp)
                assert saved.input_features == 590
                assert saved.imputed_features >= 590
                assert saved.model_features <= saved.imputed_features
                fold_data.append({"variant": variant, "classifier": classifier,
                                  "fold": fold, "ap": float(saved.ap)})

            selected = metrics[(metrics.variant == variant)
                               & (metrics.classifier == classifier)]
            summaries.append({
                "variant": variant, "classifier": classifier,
                "mean_fold_ap": float(selected.ap.mean()),
                "sample_sd_ap": float(selected.ap.std(ddof=1)),
                "pooled_oof_ap": float(average_precision_score(records.y_true, scores)),
                "mean_fold_roc_auc": float(selected.roc_auc.mean()),
                "mean_fold_balanced_accuracy": float(selected.balanced_accuracy.mean()),
                "runtime_seconds": float(selected.runtime_seconds.sum()),
                "model_features_by_fold": selected.sort_values("fold").model_features.tolist(),
            })

    table = pd.DataFrame(fold_data)
    paired = {}
    for classifier in expected:
        pivot = table[table.classifier == classifier].pivot(
            index="fold", columns="variant", values="ap"
        )
        paired[classifier] = {}
        for variant in ("median_indicators", "sklearn_knn5_scaled"):
            differences = (pivot[variant] - pivot["median"]).tolist()
            paired[classifier][variant] = {
                "per_fold": differences, "mean": float(np.mean(differences))
            }

    return {"status": "passed", "fold_records_verified": 30,
            "oof_rows_verified": 1253 * 6,
            "portable_imputation_files_verified": copied_files_verified,
            "summaries": summaries, "paired_ap": paired,
            "holdout_prediction_rows": 0}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
