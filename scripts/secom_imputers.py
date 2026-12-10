"""Training-fold exact copies followed by one of three residual imputers."""

from typing import Self

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted, validate_data


class ScaledKNNImputer(TransformerMixin, BaseEstimator):
    """Impute with five uniform neighbors using standardized, nonconstant sensors.

    A gap in a training-constant column receives that constant. A training-empty
    column receives zero for gaps. For an active column with no comparable donor,
    sklearn's KNN fallback takes the training-column mean.
    """

    def fit(self, X: pd.DataFrame | np.ndarray, y=None) -> Self:

        values = validate_data(self, X, ensure_all_finite="allow-nan", dtype=float)
        self.median_ = SimpleImputer(strategy="median", keep_empty_features=True).fit(values)
        observed = np.isfinite(values)
        maxima = np.max(values, axis=0, where=observed, initial=-np.inf)
        minima = np.min(values, axis=0, where=observed, initial=np.inf)
        self.active_ = maxima > minima

        if self.active_.any():
            self.scale_ = StandardScaler().fit(values[:, self.active_])
            scaled = self.scale_.transform(values[:, self.active_])
            self.neighbors_ = KNNImputer(n_neighbors=5, weights="uniform").fit(scaled)

        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:

        check_is_fitted(self, "active_")
        values = validate_data(self, X, reset=False, ensure_all_finite="allow-nan", dtype=float)
        result = self.median_.transform(values)

        if self.active_.any():
            subset = values[:, self.active_]
            scaled = self.scale_.transform(subset)
            guesses = self.scale_.inverse_transform(self.neighbors_.transform(scaled))
            result[:, self.active_] = np.where(np.isnan(subset), guesses, subset)

        return result


def training_donors(
    train: pd.DataFrame,
    fold_pairs: pd.DataFrame,
) -> dict[int, list[int]]:
    """Recheck audit candidates using only jointly observed training readings.

    The caller supplies one fold's candidate pairs, previously enumerated from
    training correlations. Larger verified overlap takes precedence, with ties
    broken by original donor index.
    """

    candidates = fold_pairs
    if {"train_joint_observations", "train_exact_matches"} <= set(candidates.columns):
        candidates = candidates[
            (candidates.train_joint_observations >= 100)
            & (candidates.train_joint_observations == candidates.train_exact_matches)
        ]

    accepted = []
    for row in candidates[["sensor", "partner"]].drop_duplicates().itertuples(index=False):
        if row.sensor == row.partner:
            continue
        left = train[row.sensor].to_numpy(dtype=float)
        right = train[row.partner].to_numpy(dtype=float)
        joint = np.isfinite(left) & np.isfinite(right)
        overlap = int(joint.sum())

        if (
            overlap >= 100
            and np.ptp(left[joint]) > 0
            and np.array_equal(left[joint], right[joint])
        ):
            accepted.append((
                train.columns.get_loc(row.sensor), -overlap, train.columns.get_loc(row.partner),
            ))

    partners = {}
    for sensor, _, donor in sorted(accepted):
        partners.setdefault(sensor, []).append(donor)

    return partners


def copy_available(
    X: pd.DataFrame | np.ndarray,
    donors: dict[int, list[int]],
) -> np.ndarray:
    """Fill from original readings, leaving gaps with no available donor untouched."""

    original = np.asarray(X, dtype=float)
    result = original.copy()
    for target, sources in donors.items():
        for donor in sources:
            fill = np.isnan(result[:, target]) & np.isfinite(original[:, donor])
            result[fill, target] = original[fill, donor]

    return result


class _EmpiricalHotDeck:
    """Draw uniformly from each sensor's finite donor-completed training readings."""

    def __init__(self, train: np.ndarray, seed: int) -> None:

        self.seed = seed
        self.pools = [column[np.isfinite(column)] for column in train.T]

    def transform(self, values: np.ndarray, row_ids: np.ndarray | None) -> np.ndarray:
        """Assign each row and sensor position a draw independent of batching or masks."""

        ids = np.asarray(row_ids)
        if (
            ids.shape != (len(values),)
            or not np.issubdtype(ids.dtype, np.integer)
            or (ids < 0).any()
            or np.unique(ids).size != ids.size
        ):
            raise ValueError("Hot-deck requires one distinct nonnegative integer row ID per input row")

        result = values.copy()
        for row, original_id in enumerate(ids):
            missing_indices = np.flatnonzero(np.isnan(values[row]))
            if missing_indices.size == 0:
                continue

            # Generate every feature's draw before looking up missing cells so
            # extra artificial masking cannot shift draws for already missing cells.
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(original_id)]))
            draws = rng.random(values.shape[1])
            for j in missing_indices:
                pool = self.pools[j]
                if pool.size:
                    result[row, j] = pool[int(draws[j] * pool.size)]
                else:
                    result[row, j] = 0.0

        return result


class DonorFirstImputer(TransformerMixin, BaseEstimator):
    """Apply one-pass exact copies, then fit and transform residual missing readings.

    The caller determines donor pairs using the training fold. Hot-deck requires
    original row IDs at transform time. Training-empty features use zero for
    remaining gaps, and all methods retain observed entries in original units.
    """

    def __init__(self, method: str, donors: dict[int, list[int]], seed: int = 42) -> None:

        self.method = method
        self.donors = donors
        self.seed = seed

    def fit(self, X: pd.DataFrame | np.ndarray, y=None) -> Self:

        values = validate_data(self, X, ensure_all_finite="allow-nan", dtype=float)
        for target, sources in self.donors.items():
            if any(not 0 <= j < values.shape[1] for j in (target, *sources)):
                raise ValueError("Donor mapping refers to a column outside the input matrix")

        self.donors_ = {target: list(sources) for target, sources in self.donors.items()}
        prepared = copy_available(values, self.donors_)
        if self.method == "median":
            self.residual_ = SimpleImputer(strategy="median", keep_empty_features=True).fit(prepared)
        elif self.method == "knn":
            self.residual_ = ScaledKNNImputer().fit(prepared)
        elif self.method == "hot_deck":
            self.residual_ = _EmpiricalHotDeck(prepared, self.seed)
        else:
            raise ValueError(f"Unknown residual imputation method {self.method!r}")

        return self

    def transform(self, X: pd.DataFrame | np.ndarray, row_ids: np.ndarray | None = None) -> np.ndarray:

        check_is_fitted(self, "residual_")
        values = validate_data(self, X, reset=False, ensure_all_finite="allow-nan", dtype=float)
        prepared = copy_available(values, self.donors_)
        if self.method == "hot_deck":
            return self.residual_.transform(prepared, row_ids)

        filled = self.residual_.transform(prepared)
        return np.where(np.isnan(prepared), filled, prepared)

    def fit_transform(
        self,
        X: pd.DataFrame | np.ndarray,
        y=None,
        row_ids: np.ndarray | None = None,
    ) -> np.ndarray:

        return self.fit(X, y).transform(X, row_ids=row_ids)
