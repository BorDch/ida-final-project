"""Training-fitted one-attribute threshold classifiers."""

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass(frozen=True)
class ThresholdRule:
    """A fitted rule: predict failure when the value is above or below a cut."""

    direction: str
    threshold: float
    training_balanced_accuracy: float


def fit_threshold_rule(values: np.ndarray, labels: np.ndarray) -> ThresholdRule | None:
    """Choose direction and threshold maximizing training balanced accuracy.

    Candidate thresholds are midpoints between consecutive distinct training
    values, so every candidate separates the training rows differently.
    Direction "higher" predicts failure for values above the threshold and
    "lower" predicts failure for values at or below it; the two rules are exact
    complements. Ties are broken by the smaller threshold, then by "higher".
    Returns None when the training values are constant.
    """

    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels, dtype=int)

    if np.isnan(values).any():
        raise ValueError("Threshold search expects imputed values without NaN")

    positives = int(labels.sum())
    negatives = int(len(labels) - positives)

    if positives == 0 or negatives == 0:
        raise ValueError("Threshold search needs both classes in the training rows")

    unique_values, inverse = np.unique(values, return_inverse=True)

    if len(unique_values) < 2:
        return None

    positives_per_value = np.bincount(inverse, weights=labels, minlength=len(unique_values))
    rows_per_value = np.bincount(inverse, minlength=len(unique_values))
    negatives_per_value = rows_per_value - positives_per_value

    # Cut j lies between unique_values[j] and unique_values[j + 1].
    positives_at_or_below = np.cumsum(positives_per_value)[:-1].astype(np.int64)
    negatives_at_or_below = np.cumsum(negatives_per_value)[:-1].astype(np.int64)

    true_positives_higher = positives - positives_at_or_below
    true_negatives_higher = negatives_at_or_below

    # Balanced accuracy times 2PN keeps every comparison in exact integers.
    score_higher = true_positives_higher * negatives + true_negatives_higher * positives
    score_lower = 2 * positives * negatives - score_higher

    best_score = int(max(score_higher.max(), score_lower.max()))
    best_cut = int(np.flatnonzero(np.maximum(score_higher, score_lower) == best_score)[0])
    direction = "higher" if score_higher[best_cut] == best_score else "lower"

    lower_value = unique_values[best_cut]
    upper_value = unique_values[best_cut + 1]
    threshold = float(lower_value + (upper_value - lower_value) / 2)

    if not lower_value <= threshold < upper_value:
        raise ValueError("Midpoint threshold does not separate adjacent training values")

    return ThresholdRule(
        direction=direction,
        threshold=threshold,
        training_balanced_accuracy=best_score / (2 * positives * negatives),
    )


def predict_failure(rule: ThresholdRule, values: np.ndarray) -> np.ndarray:

    values = np.asarray(values, dtype=float)

    if rule.direction == "higher":
        return (values > rule.threshold).astype(int)

    return (values <= rule.threshold).astype(int)


def signed_score(rule: ThresholdRule, values: np.ndarray) -> np.ndarray:
    """Orient the raw value so that larger scores mean more failure-like."""

    values = np.asarray(values, dtype=float)

    return values if rule.direction == "higher" else -values


def score_rule(rule: ThresholdRule, values: np.ndarray, labels: np.ndarray) -> dict:
    """Thresholded and threshold-free validation metrics for one fitted rule."""

    labels = np.asarray(labels, dtype=int)
    prediction = predict_failure(rule, values)

    sensitivity = float(np.mean(prediction[labels == 1] == 1))
    specificity = float(np.mean(prediction[labels == 0] == 0))
    score = signed_score(rule, values)

    return {
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "roc_auc": float(roc_auc_score(labels, score)),
        "average_precision": float(average_precision_score(labels, score)),
        "predicted_positive_rate": float(np.mean(prediction)),
    }
