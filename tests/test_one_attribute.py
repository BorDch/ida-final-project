"""Threshold search for one-attribute classifiers on tiny synthetic examples."""

import numpy as np
import pytest

from secom_baselines.one_attribute import (
    fit_threshold_rule,
    predict_failure,
    score_rule,
    signed_score,
)


def test_higher_values_mean_failure() -> None:

    rule = fit_threshold_rule(np.array([1.0, 2.0, 3.0, 4.0]), np.array([0, 0, 1, 1]))

    assert rule.direction == "higher"
    assert rule.threshold == 2.5
    assert rule.training_balanced_accuracy == 1.0


def test_lower_values_mean_failure() -> None:

    rule = fit_threshold_rule(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1, 1, 0, 0]))

    assert rule.direction == "lower"
    assert rule.threshold == 2.5
    assert rule.training_balanced_accuracy == 1.0
    assert predict_failure(rule, np.array([2.5, 2.6])).tolist() == [1, 0]
    assert signed_score(rule, np.array([3.0])).tolist() == [-3.0]


def test_tied_balanced_accuracy_prefers_smaller_threshold() -> None:

    # Cuts 1.5 and 3.5 both reach balanced accuracy 0.75; cut 2.5 reaches 0.5.
    rule = fit_threshold_rule(np.array([1.0, 2.0, 3.0, 4.0]), np.array([0, 1, 0, 1]))

    assert rule.threshold == 1.5
    assert rule.direction == "higher"
    assert rule.training_balanced_accuracy == 0.75


def test_tie_between_directions_prefers_higher() -> None:

    rule = fit_threshold_rule(np.array([1.0, 1.0, 2.0, 2.0]), np.array([0, 1, 0, 1]))

    assert rule.direction == "higher"
    assert rule.training_balanced_accuracy == 0.5


def test_constant_column_is_skipped() -> None:

    assert fit_threshold_rule(np.full(6, 3.2), np.array([0, 1, 0, 1, 0, 0])) is None


def test_missing_values_and_single_class_are_rejected() -> None:

    with pytest.raises(ValueError):
        fit_threshold_rule(np.array([1.0, np.nan, 3.0]), np.array([0, 1, 0]))

    with pytest.raises(ValueError):
        fit_threshold_rule(np.array([1.0, 2.0, 3.0]), np.array([0, 0, 0]))


def test_training_balanced_accuracy_matches_predictions() -> None:

    generator = np.random.default_rng(0)
    values = generator.normal(size=200).round(1)
    labels = (values + generator.normal(scale=1.5, size=200) > 1.0).astype(int)

    rule = fit_threshold_rule(values, labels)
    metrics = score_rule(rule, values, labels)

    assert metrics["balanced_accuracy"] == pytest.approx(rule.training_balanced_accuracy)
    assert metrics["sensitivity"] + metrics["specificity"] == pytest.approx(2 * metrics["balanced_accuracy"])
