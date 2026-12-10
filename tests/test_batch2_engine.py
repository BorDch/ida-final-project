"""Focused Batch 002 registry, ranking, and fold-boundary tests."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from secom_baselines.batch2_engine import (
    CorrelationTopSelector,
    candidate_registry,
    run_development_candidate,
    top_k_metrics,
)


class RecordFitRows(TransformerMixin, BaseEstimator):
    """Observe which original row IDs reach a fitted pipeline step."""

    seen: list[tuple[int, ...]] = []

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "RecordFitRows":

        self.seen.append(tuple(X.index))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:

        return X


def test_frozen_registry_matches_protocol_counts() -> None:
    """The intended initial and optional IDs stay unique and complete."""

    candidates = candidate_registry()
    ids = [candidate["candidate_id"] for candidate in candidates]
    assert len(ids) == len(set(ids)) == 59
    assert sum(not candidate["optional"] for candidate in candidates) == 53
    assert sum(candidate["optional"] for candidate in candidates) == 6
    assert sum(candidate["source"] is not None for candidate in candidates[:53]) == 6
    assert {candidate["candidate_id"] for candidate in candidates[:53]} == (
        {f"E{i:02d}" for i in range(1, 11)}
        | {f"R{i:02d}" for i in range(1, 9)}
        | {f"H{i:02d}" for i in range(1, 9)}
        | {"G01", "G02"}
        | {f"I{i:02d}" for i in range(1, 8)}
        | {f"F{i:02d}" for i in range(1, 13)}
        | {f"N{i:02d}" for i in range(1, 7)}
    )

    root = Path(__file__).resolve().parents[1]
    portable = root / "portable_evidence/results/experiments/batch_002/candidate_manifest.json"
    historical = root / "results/experiments/batch_002/candidate_manifest.json"
    manifest = json.loads((portable if portable.is_file() else historical).read_text())
    assert [entry["candidate_id"] for entry in manifest["candidates"]] == ids
    assert all(entry["status"] == "planned" for entry in manifest["candidates"])


def test_top_k_uses_ceil_and_original_id_tie_break() -> None:
    """At a score tie, the lower original row ID takes the last slot."""

    ids = np.array([11, 10, 15, 14, 13, 12, 16, 17, 18, 19])
    scores = np.array([0.9, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    truth = np.array([0, 1, 0, 0, 0, 0, 0, 0, 0, 1])
    result = top_k_metrics(truth, scores, ids)
    assert result["top_05_k"] == 1
    assert result["top_05_tp"] == 1
    assert result["precision_at_top_05"] == 1
    assert result["recall_at_top_05"] == 0.5
    assert result["top_20_k"] == 2
    larger = top_k_metrics(np.r_[truth, np.zeros(11, dtype=int)],
                           np.r_[scores, np.zeros(11)], np.arange(21))
    assert (larger["top_05_k"], larger["top_10_k"], larger["top_20_k"]) == (2, 3, 5)

    with pytest.raises(ValueError, match="finite"):
        top_k_metrics(truth, np.array([np.nan] + scores[1:].tolist()), ids)


def test_correlation_selector_is_training_fitted() -> None:
    """Validation values do not alter selected training sensor indices."""

    train = np.array([[0.0, 0.0, 1.0], [1.0, 1.0, 0.0],
                      [2.0, 2.0, 1.0], [3.0, 3.0, 0.0]])
    target = np.array([0, 0, 1, 1])
    selector = CorrelationTopSelector(max_features=2, redundancy_limit=0.95).fit(train, target)
    assert selector.get_support().tolist() == [True, False, False]
    before = selector.get_support().copy()
    selector.transform(np.array([[999.0, -999.0, 7.0]]))
    assert np.array_equal(before, selector.get_support())


def test_runner_covers_each_development_id_once() -> None:
    """A small CV run keeps fold validation rows out of training."""

    rng = np.random.default_rng(42)
    ids = np.arange(100, 150)
    features = pd.DataFrame({"signal": np.r_[np.zeros(40), np.ones(10)]
                             + rng.normal(0, 0.1, 50),
                             "noise": rng.normal(size=50)}, index=ids)
    target = pd.Series([0] * 40 + [1] * 10, index=ids)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(features, target))
    candidate = next(item for item in candidate_registry() if item["candidate_id"] == "I01")
    fold_rows, oof, _warnings = run_development_candidate(candidate, features, target, ids, folds)
    assert len(fold_rows) == 5
    assert len(oof) == 50
    assert oof.row_index.is_unique
    assert set(oof.row_index) == set(ids)
    assert fold_rows.validation_positives.tolist() == [2] * 5


def test_runner_fits_pipeline_steps_on_training_rows_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Instrument the fold runner to exclude validation IDs from every fit."""

    ids = np.arange(100, 150)
    features = pd.DataFrame({"sensor": np.arange(50, dtype=float)}, index=ids)
    target = pd.Series([0] * 40 + [1] * 10, index=ids)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(features, target))
    candidate = next(item for item in candidate_registry() if item["candidate_id"] == "I01")
    RecordFitRows.seen = []
    monkeypatch.setattr(
        "secom_baselines.batch2_engine.build_pipeline",
        lambda _candidate: Pipeline([("record", RecordFitRows()),
                                     ("classifier", DummyClassifier(strategy="prior"))]),
    )

    run_development_candidate(candidate, features, target, ids, folds)

    assert len(RecordFitRows.seen) == 5
    for seen, (train, validation) in zip(RecordFitRows.seen, folds):
        assert set(seen) == set(ids[train])
        assert set(seen).isdisjoint(ids[validation])
