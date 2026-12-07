"""Explicit PCA retention rules for the SECOM development study."""

import numpy as np


def broken_stick_expectation(dimension: int) -> np.ndarray:
    """Return expected ordered shares of a uniformly broken unit stick."""

    if dimension < 1:
        raise ValueError("Dimension must be positive")
    return np.cumsum(1.0 / np.arange(dimension, 0, -1))[::-1] / dimension


def correlation_eigenvalues(singular_values: np.ndarray, training_rows: int) -> np.ndarray:
    """Return correlation eigenvalues after population-variance scaling.

    StandardScaler uses variance denominator n. PCA's explained_variance_
    instead divides squared singular values by n - 1. The former is the
    exact eigenvalue convention for the standardized correlation matrix.
    """

    singular = np.asarray(singular_values, dtype=float)
    if training_rows < 2 or singular.ndim != 1 or not len(singular):
        raise ValueError("A nonempty singular-value vector and at least two rows are required")
    if not np.isfinite(singular).all() or np.any(singular < 0):
        raise ValueError("Singular values must be finite and nonnegative")
    if np.any(np.diff(singular) > 1e-9):
        raise ValueError("Singular values must be descending")

    return singular ** 2 / training_rows


def kaiser_correlation_dimension(singular_values: np.ndarray, training_rows: int) -> int:
    """Retain exact correlation eigenvalues strictly greater than one."""

    return int(np.sum(correlation_eigenvalues(singular_values, training_rows) > 1))


def dimension_criteria(eigenvalues: np.ndarray) -> dict[str, int]:
    """Apply provisional rules; Kaiser uses the supplied eigenvalue convention.

    Previous deep-validation artifacts supplied sample-covariance eigenvalues
    (squared singular values divided by n - 1), and remain reproducible.
    Use kaiser_correlation_dimension for exact correlation-matrix Kaiser.
    """

    values = np.asarray(eigenvalues, dtype=float)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Eigenvalues must be a finite vector")
    if np.any(values < -1e-9) or np.any(np.diff(values) > 1e-9):
        raise ValueError("Eigenvalues must be nonnegative and descending")
    values = np.maximum(values, 0)
    if values[0] <= 0:
        raise ValueError("Spectrum has zero total variance")
    proportions = values / values.sum()
    expected = broken_stick_expectation(len(values))
    above = proportions > expected
    prefix = int(np.argmax(~above)) if not above.all() else len(values)
    sigma_ratio = np.sqrt(values[0] / np.maximum(values, np.finfo(float).tiny))
    lambda_ratio = values[0] / np.maximum(values, np.finfo(float).tiny)

    return {
        "kaiser_gt_1": int(np.sum(values > 1)),
        "broken_stick_above_count": int(np.sum(above)),
        "broken_stick_prefix": prefix,
        "condition_sigma_10": int(np.sum(sigma_ratio <= 10)),
        "condition_lambda_10": int(np.sum(lambda_ratio <= 10)),
    }
