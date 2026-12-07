"""Focused checks for Batch 001 identity, leakage boundary, and artifacts."""

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)

from secom_baselines.batch_engine import (
    build_pipeline,
    candidate_specs,
    canonical_bytes,
    experiment_id,
    run_candidate,
)
from secom_baselines.data import sha256_file


def test_candidate_registry_is_complete_and_deterministic() -> None:
    """Freeze the requested 19 unique candidates and valid probabilities."""

    specs = candidate_specs()
    names = [spec["name"] for spec in specs]

    assert len(specs) == 19
    assert len(set(names)) == len(names)
    assert names.count("logistic_l2_c1") == 1
    assert sum("_pca_" in name for name in names) == 4
    assert sum("_anova_" in name for name in names) == 3

    for spec in specs:
        assert hasattr(build_pipeline(spec), "predict_proba")

    config = {"candidate": specs[0], "seed": 42}
    assert experiment_id(config) == experiment_id(dict(reversed(list(config.items()))))


def test_runner_rejects_test_overlap_before_writing(tmp_path: Path) -> None:
    """Reject an accidental holdout ID in development before any fit or artifact."""

    features = pd.DataFrame({"sensor": np.arange(10, dtype=float)})
    target = pd.Series([0, 1] * 5)
    row_ids = np.arange(10)

    with pytest.raises(ValueError, match="overlap"):
        run_candidate(features, target, row_ids, np.array([9]), candidate_specs()[0],
                      {"seed": 42}, tmp_path)

    assert not list(tmp_path.iterdir())


def test_completed_batch_metrics_recompute_and_exclude_holdout() -> None:
    """Check each saved fold against OOF predictions and original row IDs."""

    root = Path(__file__).resolve().parents[1]
    portable = root / "portable_evidence" / "results" / "experiments" / "batch_001"
    batch_dir = portable if portable.is_dir() else root / "results" / "experiments" / "batch_001"
    split = json.loads((root / "data" / "splits" / "indices.json").read_text())
    development = set(split["development"])
    holdout = set(split["test"])
    completed = []
    report_dir = max((batch_dir / "reports").iterdir())
    attempts = pd.read_csv(report_dir / "attempts.csv")

    for attempt in attempts.itertuples():
        assert attempt.status in ("complete", "reused")
        historical_path = Path(attempt.run_dir)
        run_dir = batch_dir / historical_path.parts[-2] / historical_path.parts[-1]
        assert run_dir.resolve().is_relative_to(batch_dir.resolve())
        config_path = run_dir.parent / "scientific_config.json"
        config = json.loads(config_path.read_text())
        assert config["schema_version"] == 2

        assert experiment_id(config) == config_path.parent.name
        assert config["split_sha256"] == sha256_file(root / "data" / "splits" / "indices.json")
        assert config["development_index_sha256"] == hashlib.sha256(
            canonical_bytes(split["development"])
        ).hexdigest()
        runs = sorted(path for path in config_path.parent.iterdir() if (path / "complete").exists())
        assert runs
        run_dir = runs[-1]
        metadata = json.loads((run_dir / "run.json").read_text())
        assert metadata["test_evaluated"] is False
        assert metadata["git_commit"]
        assert metadata["started_utc"] and metadata["ended_utc"]
        assert all(sha256_file(run_dir / name) == digest
                   for name, digest in metadata["checksums"].items())
        folds = pd.read_csv(run_dir / "folds.csv")
        # Exact float parsing preserves ExtraTrees probability ties for AP.
        oof = pd.read_csv(run_dir / "oof.csv", float_precision="round_trip")
        assert len(folds) == 5
        assert len(oof) == len(development)
        assert oof.row_index.is_unique
        assert set(oof.row_index) == development
        assert not set(oof.row_index) & holdout

        if len(runs) > 1:
            earlier = pd.read_csv(runs[-2] / "oof.csv", float_precision="round_trip")
            assert_frame_equal(earlier, oof)

        for fold_record in config["fold_plan"]["folds"]:
            validation = set(oof.loc[oof.fold == fold_record["fold"], "row_index"])
            pairs = {"train": [row for row in split["development"] if row not in validation],
                     "validation": [row for row in split["development"] if row in validation]}
            assert hashlib.sha256(canonical_bytes(pairs)).hexdigest() == fold_record["row_sha256"]

        for fold, group in oof.groupby("fold"):
            saved = folds.loc[folds.fold == fold].iloc[0]
            truth = group.y_true.to_numpy()
            probability = group.probability_fail.to_numpy()
            prediction = group.prediction.to_numpy()
            tn, fp, fn, tp = confusion_matrix(truth, prediction, labels=[0, 1]).ravel()

            assert saved.average_precision == pytest.approx(average_precision_score(truth, probability))
            assert saved.roc_auc == pytest.approx(roc_auc_score(truth, probability))
            assert saved.balanced_accuracy == pytest.approx(balanced_accuracy_score(truth, prediction))
            assert saved.precision == pytest.approx(precision_score(truth, prediction, zero_division=0))
            assert saved.recall == pytest.approx(recall_score(truth, prediction, zero_division=0))
            assert (saved.tn, saved.fp, saved.fn, saved.tp) == (tn, fp, fn, tp)

        completed.append(config["candidate"]["name"])

    assert set(completed) == {spec["name"] for spec in candidate_specs()}
