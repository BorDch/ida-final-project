"""Independently verify saved Igor comparison scores and reference parity."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from secom_baselines.data import load_verified_data
from secom_baselines.experiment import split_indices


ROOT = Path(__file__).resolve().parents[1]
IGOR = ROOT / "evidence_16/igor"
MEDIAN = ROOT / "evidence_12/imputation/median_variants"


def verify() -> dict:
    """Recompute each fold from exact scores and verify original row assignments."""

    features, target, _, manifest = load_verified_data(
        ROOT / "data/raw", ROOT / "data/manifest.json"
    )
    development, holdout = split_indices(
        target, ROOT / "data/splits/indices.json", manifest["split_sha256"]
    )
    plans = list(StratifiedKFold(
        n_splits=5, shuffle=True, random_state=42
    ).split(features.iloc[development], target.iloc[development]))
    configuration = json.loads((IGOR / "configuration.json").read_text())
    provenance = json.loads((IGOR.parent / "provenance.json").read_text())
    for entry in provenance["files"]:
        content = (ROOT / entry["copy"]).read_bytes()
        assert len(content) == entry["bytes"]
        assert hashlib.sha256(content).hexdigest() == entry["sha256"]
        if entry["copy"] == "evidence_16/igor/notebook.ipynb":
            assert configuration["notebook_sha256"] == entry["original_sha256"]
    assert configuration["archive_sha256"] == provenance["archive_sha256"]
    assert configuration["raw_sha256"] == manifest["files"]
    assert configuration["split_sha256"] == manifest["split_sha256"]

    fold_rows = []
    summaries = []
    for directory, variant in (
        (IGOR, "igor_donor_sparse_knn_median"),
        (MEDIAN, "median"),
    ):
        metrics = pd.read_csv(directory / "fold_metrics.csv")
        predictions = pd.read_csv(directory / "predictions.csv")
        metrics = metrics[metrics.variant == variant]
        predictions = predictions[predictions.variant == variant]
        assert len(metrics) == 10
        assert len(predictions) == 2506

        for classifier, records in predictions.groupby("classifier"):
            assert records.row_id.is_unique
            assert set(records.row_id) == set(development)
            assert not set(records.row_id) & set(holdout)
            group = []

            for fold, (_, validation) in enumerate(plans, start=1):
                part = records[records.fold == fold]
                np.testing.assert_array_equal(
                    part.row_id, development[validation]
                )
                truth = target.iloc[development[validation]].to_numpy()
                np.testing.assert_array_equal(part.y_true, truth)
                scores = part.score_hex.map(float.fromhex).to_numpy()
                assert np.isfinite(scores).all()
                predicted = (scores >= 0.5).astype(int)
                np.testing.assert_array_equal(part.prediction, predicted)
                tn, fp, fn, tp = confusion_matrix(
                    truth, predicted, labels=[0, 1]
                ).ravel()
                ap = average_precision_score(truth, scores)
                roc = roc_auc_score(truth, scores)
                saved = metrics[
                    (metrics.classifier == classifier) & (metrics.fold == fold)
                ]
                assert len(saved) == 1
                saved = saved.iloc[0]
                assert np.isclose(ap, saved.ap, atol=1e-14)
                assert np.isclose(roc, saved.roc_auc, atol=1e-14)
                assert (tn, fp, fn, tp) == (
                    saved.tn, saved.fp, saved.fn, saved.tp
                )
                row = {
                    "variant": variant, "classifier": classifier,
                    "fold": fold, "ap": ap, "roc_auc": roc,
                    "tn": int(tn), "fp": int(fp),
                    "fn": int(fn), "tp": int(tp),
                    "runtime_seconds": float(saved.runtime_seconds),
                }
                group.append(row)
                fold_rows.append(row)

            summaries.append({
                "variant": variant, "classifier": classifier,
                "mean_fold_ap": float(np.mean([row["ap"] for row in group])),
                "sample_sd_ap": float(np.std(
                    [row["ap"] for row in group], ddof=1
                )),
                "mean_fold_roc_auc": float(np.mean(
                    [row["roc_auc"] for row in group]
                )),
                "runtime_seconds": float(sum(
                    row["runtime_seconds"] for row in group
                )),
                "confusion_total": {
                    key: sum(row[key] for row in group)
                    for key in ("tn", "fp", "fn", "tp")
                },
            })

    table = pd.DataFrame(fold_rows)
    paired = {}
    for classifier in table.classifier.unique():
        wide = table[table.classifier == classifier].pivot(
            index="fold", columns="variant", values="ap"
        )
        difference = (
            wide["igor_donor_sparse_knn_median"] - wide["median"]
        )
        paired[classifier] = {
            "fold_ap_difference": difference.tolist(),
            "mean_ap_difference": float(difference.mean()),
        }

    return {
        "status": "passed", "verified_fold_records": 20,
        "verified_prediction_rows": 5012,
        "summaries": summaries, "paired_ap": paired,
        "fold_records": fold_rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    arguments = parser.parse_args()
    result = verify()
    if arguments.write:
        output = IGOR / "independent_verification.json"
        if output.exists():
            raise FileExistsError(output)
        output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items()
                      if key != "fold_records"}, indent=2))
