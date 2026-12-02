"""Saved split validation and baseline cross-validation orchestration."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, train_test_split

from .data import sha256_file
from .evaluation import METRICS, SEED, evaluate_fold, models, selected_original_feature, summarize_folds
from .reporting import write_results


def split_indices(
    y: pd.Series,
    path: Path,
    expected_sha256: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Persist and reuse a stratified 80/20 split using original row positions."""

    if expected_sha256 is not None:
        if not path.is_file():
            raise ValueError(f"Verified baseline split is missing: {path}")

        if sha256_file(path) != expected_sha256:
            raise ValueError("Saved split fingerprint does not match data manifest")

    if path.exists():
        saved = json.loads(path.read_text())

        for name in ("development", "test"):
            values = saved.get(name)

            if not isinstance(values, list) or any(type(value) is not int for value in values):
                raise ValueError(f"Saved {name} indices must be a list of integers")

        development = np.asarray(saved["development"], dtype=int)
        test = np.asarray(saved["test"], dtype=int)
    else:
        development, test = train_test_split(
            np.arange(len(y)),
            test_size=0.2,
            stratify=y,
            random_state=SEED,
        )
        development, test = np.sort(development), np.sort(test)

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {"development": development.tolist(), "test": test.tolist()},
                indent=2,
            ) + "\n"
        )

    all_indices = np.concatenate([development, test])

    if (
        len(development) != 1253
        or len(test) != 314
        or not np.array_equal(np.sort(all_indices), np.arange(len(y)))
    ):
        raise ValueError("Saved split does not partition the 1567 original rows")

    expected_development, expected_test = train_test_split(
        np.arange(len(y)),
        test_size=0.2,
        stratify=y,
        random_state=SEED,
    )

    if (
        not np.array_equal(development, np.sort(expected_development))
        or not np.array_equal(test, np.sort(expected_test))
    ):
        raise ValueError("Saved split differs from the seed-42 stratified baseline partition")

    return development, test


def run_cv(
    X: pd.DataFrame,
    y: pd.Series,
    development: np.ndarray,
    holdout: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit the fixed baselines on development folds only."""

    development = np.asarray(development)
    holdout = np.asarray(holdout)

    if len(X) != len(y) or len(development) == 0 or len(holdout) == 0:
        raise ValueError("CV requires aligned data and nonempty development and holdout partitions")

    combined = np.concatenate([development, holdout])

    if (
        not np.issubdtype(combined.dtype, np.integer)
        or not np.array_equal(np.sort(combined), np.arange(len(y)))
    ):
        raise ValueError("Development and holdout indices must form a disjoint partition of all rows")

    if len(y) == 1567:
        expected_development, expected_holdout = train_test_split(
            np.arange(len(y)),
            test_size=0.2,
            stratify=y,
            random_state=SEED,
        )

        if (
            not np.array_equal(development, np.sort(expected_development))
            or not np.array_equal(holdout, np.sort(expected_holdout))
        ):
            raise ValueError("CV partition differs from the verified SECOM baseline split")

    X_dev, y_dev = X.iloc[development], y.iloc[development]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    oof_rows = []

    for fold, (train, validation) in enumerate(cv.split(X_dev, y_dev), start=1):
        X_train, X_val = X_dev.iloc[train], X_dev.iloc[validation]
        y_train, y_val = y_dev.iloc[train], y_dev.iloc[validation]

        for name, pipeline in models().items():
            fitted = clone(pipeline).fit(X_train, y_train)
            fold_record, fold_oof_records = evaluate_fold(
                fitted,
                name,
                fold,
                X_val,
                y_val,
                development[validation],
            )
            rows.append(fold_record)
            oof_rows.extend(fold_oof_records)

    folds = pd.DataFrame(rows)
    folds["selected_feature_index"] = folds["selected_feature_index"].astype("Int64")

    summary = summarize_folds(folds)
    oof = pd.DataFrame(oof_rows)

    return folds, summary, oof
