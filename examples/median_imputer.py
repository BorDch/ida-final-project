"""Cloneable median-imputer example for synthetic-data contract tests."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.utils.validation import check_is_fitted


class ExampleMedianImputer(TransformerMixin, BaseEstimator):
    """Retain source columns; optionally append fold-fitted missingness indicators."""

    def __init__(self, add_indicator: bool = False) -> None:

        self.add_indicator = add_indicator

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "ExampleMedianImputer":

        values = self._validate_input(X)
        self.imputer_ = SimpleImputer(
            strategy="median",
            add_indicator=self.add_indicator,
            keep_empty_features=True,
        ).fit(values)
        self.n_features_in_ = values.shape[1]

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:

        check_is_fitted(self, "imputer_")
        values = self._validate_input(X)

        if values.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {values.shape[1]}"
            )

        return self.imputer_.transform(values)

    @staticmethod
    def _validate_input(X: np.ndarray) -> np.ndarray:
        """Require numeric 2D data with NaN as the only missing-value marker."""

        try:
            values = np.asarray(X, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError("Expected numeric 2D features") from error

        if values.ndim != 2 or values.shape[1] == 0:
            raise ValueError("Expected numeric 2D features with at least one column")

        if np.isinf(values).any():
            raise ValueError("Infinite feature values are not supported")

        return values
