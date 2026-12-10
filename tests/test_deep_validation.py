"""Focused mathematical and split-boundary checks for deep validation."""

import numpy as np
import pandas as pd
import pytest

from secom_baselines.dimensionality import (
    broken_stick_expectation, correlation_eigenvalues, dimension_criteria,
    kaiser_correlation_dimension,
)
from secom_baselines.recovery import (
    GIB, apply_virtual_memory_limit, load_fold, save_fold, start_run,
)


def test_broken_stick_three_components():
    assert np.allclose(broken_stick_expectation(3), [11 / 18, 5 / 18, 1 / 9])


def test_condition_number_interpretations_on_diagonal_matrix():
    matrix = np.diag([10.0, 2.0, 0.5])
    eigenvalues = np.linalg.svd(matrix, compute_uv=False) ** 2
    result = dimension_criteria(eigenvalues)
    assert result["condition_sigma_10"] == 2
    assert result["condition_lambda_10"] == 1
    assert result["kaiser_gt_1"] == 2
    assert result["broken_stick_prefix"] == 1


def test_invalid_spectrum_rejected():
    with pytest.raises(ValueError):
        dimension_criteria(np.array([1.0, 2.0]))


def test_kaiser_uses_population_correlation_eigenvalues():

    first = np.array([-1.0, -1.0, 1.0, 1.0])
    orthogonal = np.array([-1.0, 1.0, -1.0, 1.0])
    second = 0.2 * first + np.sqrt(0.96) * orthogonal
    matrix = np.column_stack([first, second])
    singular = np.linalg.svd(matrix, compute_uv=False)

    assert np.allclose(correlation_eigenvalues(singular, 4), [1.2, 0.8])
    assert np.allclose(
        correlation_eigenvalues(singular, 4),
        np.linalg.eigvalsh(np.corrcoef(matrix, rowvar=False))[::-1],
    )
    assert kaiser_correlation_dimension(singular, 4) == 1
    assert dimension_criteria(singular ** 2 / 3)["kaiser_gt_1"] == 2


def test_broken_stick_and_condition_rules_are_distinct():

    expected = broken_stick_expectation(3)
    assert np.isclose(expected.sum(), 1)
    result = dimension_criteria(np.array([100.0, 4.0, 0.25]))
    assert result["broken_stick_prefix"] == 1
    assert result["condition_sigma_10"] == 2
    assert result["condition_lambda_10"] == 1


def test_recoverable_fold_rejects_corruption_and_identity_mismatch(tmp_path):

    root = tmp_path / "new_run"
    identity = {"seed": 42, "candidates": ["E02", "E05"]}
    digest = start_run(root, identity, resume=False)
    save_fold(root, 1, digest, {"fold.json": '{"ap": 0.2}\n'})
    assert load_fold(root, 1, digest)["fold.json"] == '{"ap": 0.2}\n'
    assert start_run(root, identity, resume=True) == digest
    with pytest.raises(ValueError, match="identity"):
        start_run(root, {"seed": 43}, resume=True)
    with pytest.raises(ValueError, match="already completed"):
        save_fold(root, 1, digest, {"fold.json": "replacement"})
    (root / "fold_1" / "fold.json").write_text("corrupt")
    with pytest.raises(ValueError, match="integrity"):
        load_fold(root, 1, digest)


def test_virtual_memory_limit_never_raises_existing_soft_limit(monkeypatch):

    import secom_baselines.recovery as recovery

    calls = []
    monkeypatch.setattr(recovery.resource, "getrlimit", lambda _: (2 * GIB, 8 * GIB))
    monkeypatch.setattr(recovery.resource, "setrlimit", lambda _, value: calls.append(value))
    result = apply_virtual_memory_limit(4)
    assert calls == [(2 * GIB, 8 * GIB)]
    assert result["soft_bytes"] == 2 * GIB
    assert result["resident_peak_guaranteed"] is False


def test_final_artifact_publication_can_resume_without_overwrite(tmp_path):

    from run_deep_validation import publish_text

    path = tmp_path / "nested_oof.csv"
    publish_text(path, "fold,score\n1,0.2\n")
    publish_text(path, "fold,score\n1,0.2\n")
    with pytest.raises(ValueError, match="differs"):
        publish_text(path, "fold,score\n1,0.3\n")
    assert path.read_text() == "fold,score\n1,0.2\n"


def test_temporal_boundary_keeps_equal_timestamps_together():
    from run_deep_temporal import chronological_windows

    times = pd.Series([f"{day:02d}/01/2008 00:00:00"
                       for day in range(1, 11) for _ in range(3)])
    order, windows = chronological_windows(times, np.arange(len(times)))
    assert list(order) == list(range(len(times)))
    assert [begin for begin, _ in windows] == [18, 21, 24]
