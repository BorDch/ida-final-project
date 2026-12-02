"""Baseline models, fold predictions, and classification metrics."""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
METRICS = ("average_precision", "roc_auc", "balanced_accuracy")


def models() -> dict[str, Pipeline]:
    """Build the original fold-fitted baseline pipelines."""

    estimators = {
        "dummy": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=SEED
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100, class_weight="balanced", n_jobs=1, random_state=SEED
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=100, class_weight="balanced", random_state=SEED
        ),
        "single_attribute_logistic": LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=SEED
        ),
    }

    pipelines = {}

    for name, estimator in estimators.items():
        steps = [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("filter", VarianceThreshold()),
            ("scale", StandardScaler()),
        ]
        if name == "single_attribute_logistic":
            steps.append(("select", SelectKBest(score_func=f_classif, k=1)))

        steps.append(("classifier", estimator))
        pipelines[name] = Pipeline(steps)

    return pipelines


def selected_original_feature(fitted: Pipeline) -> int:
    """Map the fold-selected column past variance filtering to its source index."""

    retained = np.flatnonzero(fitted.named_steps["filter"].get_support())
    chosen = np.flatnonzero(fitted.named_steps["select"].get_support())

    if len(chosen) != 1:
        raise ValueError("Single-attribute selector did not choose exactly one feature")

    return int(retained[chosen[0]])


def evaluate_fold(
    fitted: Pipeline,
    model_name: str,
    fold: int,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    row_indices: np.ndarray,
) -> tuple[dict, list[dict]]:
    """Score one fitted model on one validation fold and retain row predictions."""

    score = fitted.predict_proba(X_validation)[:, 1]
    prediction = fitted.predict(X_validation)
    tn, fp, fn, tp = confusion_matrix(y_validation, prediction, labels=[0, 1]).ravel()

    selected_index = None

    if model_name == "single_attribute_logistic":
        selected_index = selected_original_feature(fitted)

    fold_record = {
        "model": model_name,
        "fold": fold,
        "average_precision": average_precision_score(y_validation, score),
        "roc_auc": roc_auc_score(y_validation, score),
        "balanced_accuracy": balanced_accuracy_score(y_validation, prediction),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "predicted_positive_rate": float(np.mean(prediction == 1)),
        "selected_feature_index": selected_index,
    }

    oof_records = []

    for row_index, truth, probability, predicted in zip(
        row_indices, y_validation, score, prediction
    ):
        oof_records.append({
            "model": model_name,
            "fold": fold,
            "row_index": int(row_index),
            "y_true": int(truth),
            "probability_fail": float(probability),
            "prediction_0_5": int(predicted),
        })

    return fold_record, oof_records


def summarize_folds(folds: pd.DataFrame) -> pd.DataFrame:
    """Return the original mean and sample-SD fold summary schema."""

    summary = folds.groupby("model", as_index=False)[list(METRICS)].agg(["mean", "std"])
    summary.columns = [
        "model" if col[0] == "model" else f"{col[0]}_{col[1]}"
        for col in summary.columns
    ]

    return summary
