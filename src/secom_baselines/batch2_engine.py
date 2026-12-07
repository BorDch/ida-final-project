"""Frozen Batch 002 registry, fold evaluation, and artifact helpers."""

import hashlib
import json
import math
import time
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def canonical_bytes(value: dict | list) -> bytes:
    """Encode a finite, sorted scientific configuration."""

    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha256_file(path: Path) -> str:
    """Hash file bytes without interpreting the file."""

    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def experiment_id(config: dict) -> str:
    """Assign a stable ID to one full scientific configuration."""

    return "secom-b002-" + hashlib.sha256(canonical_bytes(config)).hexdigest()[:16]


def spec(
    candidate_id: str, family: str, model: str, parameters: dict,
    selector: dict | None = None, input_mode: str = "common",
    source: str | None = None, dependency: str | None = None,
    optional: bool = False, anchor: str | None = None,
) -> dict:
    """Keep registry records explicit and serializable."""

    return {"candidate_id": candidate_id, "family": family, "model": model,
            "parameters": parameters, "selector": selector, "input_mode": input_mode,
            "source": source, "dependency": dependency, "optional": optional,
            "anchor": anchor}


def candidate_registry() -> list[dict]:
    """Expand the 53 initial and six optional preregistered candidate IDs."""

    candidates = []
    et = {"n_estimators": 200, "min_samples_leaf": 2, "max_features": "sqrt",
          "class_weight": "balanced", "n_jobs": 1, "random_state": 42}
    rf = et.copy()
    hgb = {"max_iter": 100, "learning_rate": 0.1, "max_leaf_nodes": 31,
           "min_samples_leaf": 20, "l2_regularization": 0.0,
           "class_weight": "balanced", "early_stopping": "auto", "random_state": 42}
    lr = {"C": 1.0, "penalty": "l2", "solver": "lbfgs",
          "class_weight": "balanced", "max_iter": 2000, "random_state": 42}
    gb = {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 2,
          "min_samples_leaf": 1, "random_state": 42}

    et_changes = [
        ("E01", {"min_samples_leaf": 1}, None),
        ("E02", {}, "batch001:extra_trees_200_leaf2"),
        ("E03", {"min_samples_leaf": 5}, None),
        ("E04", {"min_samples_leaf": 10}, None),
        ("E05", {"n_estimators": 500}, None),
        ("E06", {"max_features": 0.5}, None),
        ("E07", {"max_features": 1.0}, None),
        ("E08", {"class_weight": None}, None),
        ("E09", {"n_estimators": 500, "min_samples_leaf": 5}, None),
        ("E10", {"n_estimators": 500, "max_features": 0.5}, None),
    ]
    for candidate_id, changes, source in et_changes:
        candidates.append(spec(candidate_id, "extra_trees", "extra_trees",
                               et | changes, source=source, anchor="E02"))

    rf_changes = [
        ("R01", {"n_estimators": 100, "min_samples_leaf": 1}, "legacy:random_forest"),
        ("R02", {}, None),
        ("R03", {"n_estimators": 500}, None),
        ("R04", {"min_samples_leaf": 5}, None),
        ("R05", {"min_samples_leaf": 10}, None),
        ("R06", {"max_features": 0.5}, None),
        ("R07", {"max_features": 1.0}, None),
        ("R08", {"class_weight": None}, None),
    ]
    for candidate_id, changes, source in rf_changes:
        candidates.append(spec(candidate_id, "random_forest", "random_forest",
                               rf | changes, source=source, anchor="R02"))

    hgb_changes = [
        ("H01", {}, "legacy:hist_gradient_boosting"),
        ("H02", {"max_iter": 200}, None),
        ("H03", {"learning_rate": 0.05}, None),
        ("H04", {"max_iter": 200, "learning_rate": 0.05}, None),
        ("H05", {"max_leaf_nodes": 15}, None),
        ("H06", {"min_samples_leaf": 10}, None),
        ("H07", {"l2_regularization": 1.0}, None),
        ("H08", {"class_weight": None}, None),
    ]
    for candidate_id, changes, source in hgb_changes:
        candidates.append(spec(candidate_id, "hist_gradient_boosting", "hist_gradient_boosting",
                               hgb | changes, source=source, anchor="H01"))

    candidates.extend([
        spec("G01", "gradient_boosting", "gradient_boosting", gb, anchor="H01"),
        spec("G02", "gradient_boosting", "gradient_boosting",
             gb | {"n_estimators": 200}, anchor="G01"),
    ])

    candidates.append(spec("I01", "imbalance", "logistic_regression",
                           lr | {"class_weight": None}, anchor="F12"))
    for candidate_id, model, sampler, ratio in (
        ("I02", "logistic_regression", "random_oversampler", 0.25),
        ("I03", "extra_trees", "random_oversampler", 0.25),
        ("I04", "logistic_regression", "smote", 0.25),
        ("I05", "extra_trees", "smote", 0.25),
    ):
        parameters = (lr if model == "logistic_regression" else et) | {"class_weight": None}
        candidates.append(spec(candidate_id, "imbalance", model,
                               parameters | {"sampler": sampler, "sampling_strategy": ratio,
                                             "sampler_random_state": 42,
                                             "k_neighbors": 5 if sampler == "smote" else None},
                               dependency="imbalanced-learn",
                               anchor="I01" if model == "logistic_regression" else "E08"))

    candidates.extend([
        spec("I06", "imbalance", "balanced_random_forest",
             {"n_estimators": 200, "min_samples_leaf": 2, "max_features": "sqrt",
              "sampling_strategy": "all", "replacement": True, "bootstrap": False,
              "n_jobs": 1, "random_state": 42}, dependency="imbalanced-learn", anchor="R02"),
        spec("I07", "imbalance", "easy_ensemble",
             {"n_estimators": 10, "sampling_strategy": "auto", "replacement": False,
              "random_state": 42, "n_jobs": 1}, dependency="imbalanced-learn", anchor="R02"),
    ])

    feature_specs = [
        ("F01", "logistic_regression", {"method": "anova", "k": 30}, None),
        ("F02", "extra_trees", {"method": "anova", "k": 30}, None),
        ("F03", "logistic_regression", {"method": "mutual_info", "k": 30}, None),
        ("F04", "extra_trees", {"method": "mutual_info", "k": 30}, None),
        ("F05", "logistic_regression", {"method": "l1", "max_features": 30,
                                         "C": 0.1, "threshold": 1e-12}, None),
        ("F06", "extra_trees", {"method": "l1", "max_features": 30,
                               "C": 0.1, "threshold": 1e-12}, None),
        ("F07", "logistic_regression", {"method": "correlation", "max_features": 30,
                                         "redundancy_limit": 0.95}, None),
        ("F08", "extra_trees", {"method": "correlation", "max_features": 30,
                               "redundancy_limit": 0.95}, None),
        ("F09", "logistic_regression", {"method": "anova", "k": 10},
         "batch001:logistic_l2_c1_anova_10"),
        ("F10", "logistic_regression", {"method": "anova", "k": 50},
         "batch001:logistic_l2_c1_anova_50"),
        ("F11", "extra_trees", {"method": "anova", "k": 100}, None),
        ("F12", "logistic_regression", None, "batch001:logistic_l2_c1"),
    ]
    for candidate_id, model, selector, source in feature_specs:
        candidates.append(spec(candidate_id, "feature_selection", model,
                               lr.copy() if model == "logistic_regression" else et.copy(),
                               selector=selector, source=source,
                               anchor="F12" if model == "logistic_regression" else "E02"))

    native_specs = [
        ("N01", "hist_gradient_boosting", "median", hgb),
        ("N02", "hist_gradient_boosting", "native_nan", hgb),
        ("N03", "random_forest", "median", rf),
        ("N04", "random_forest", "native_nan", rf),
        ("N05", "extra_trees", "median", et),
        ("N06", "extra_trees", "native_nan", et),
    ]
    for candidate_id, model, input_mode, parameters in native_specs:
        anchor = {"N02": "N01", "N04": "N03", "N06": "N05"}.get(candidate_id)
        candidates.append(spec(candidate_id, "native_nan", model, parameters.copy(),
                               input_mode=input_mode, anchor=anchor))

    candidates.extend([
        spec("O01", "external_boosting", "xgboost",
             {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.05,
              "subsample": 1, "colsample_bytree": 1, "reg_lambda": 1,
              "objective": "binary:logistic", "eval_metric": "logloss",
              "random_state": 42, "n_jobs": 1}, dependency="xgboost", optional=True, anchor="H01"),
        spec("O02", "external_boosting", "lightgbm",
             {"n_estimators": 200, "num_leaves": 15, "learning_rate": 0.05,
              "class_weight": "balanced", "random_state": 42, "n_jobs": 1,
              "verbosity": -1}, dependency="lightgbm", optional=True, anchor="H01"),
        spec("O03", "external_boosting", "catboost",
             {"iterations": 200, "depth": 4, "learning_rate": 0.05,
              "loss_function": "Logloss", "verbose": False,
              "random_seed": 42, "thread_count": 1}, dependency="catboost", optional=True,
             anchor="H01"),
        spec("O04", "extra_trees", "extra_trees",
             et | {"n_estimators": 500, "min_samples_leaf": 10},
             optional=True, anchor="E02"),
        spec("O05", "hist_gradient_boosting", "hist_gradient_boosting",
             hgb | {"max_iter": 200, "max_leaf_nodes": 15},
             optional=True, anchor="H01"),
        spec("O06", "feature_selection", "logistic_regression", lr.copy(),
             selector={"method": "mutual_info", "k": 100},
             optional=True, anchor="F12"),
    ])

    ids = [candidate["candidate_id"] for candidate in candidates]
    if len(candidates) != 59 or len(set(ids)) != 59:
        raise ValueError("Batch 002 registry must contain 53 initial and six optional unique IDs")

    return candidates


class L1TopSelector(TransformerMixin, BaseEstimator):
    """Select nonzero L1-logistic coefficients, with deterministic rank ties."""

    def __init__(self, max_features: int = 30, C: float = 0.1, threshold: float = 1e-12):

        self.max_features = max_features
        self.C = C
        self.threshold = threshold

    def fit(self, X: np.ndarray, y: np.ndarray) -> "L1TopSelector":

        model = LogisticRegression(
            C=self.C, penalty="l1", l1_ratio=1.0, solver="liblinear",
            class_weight="balanced", max_iter=2000, random_state=42,
        )
        model.fit(X, y)
        magnitudes = np.abs(model.coef_[0])
        ranked = sorted(range(len(magnitudes)), key=lambda index: (-magnitudes[index], index))
        chosen = [index for index in ranked if magnitudes[index] > self.threshold][:self.max_features]
        if not chosen:
            raise ValueError("L1 selector found no nonzero coefficient")
        self.support_ = np.zeros(len(magnitudes), dtype=bool)
        self.support_[chosen] = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:

        return np.asarray(X)[:, self.support_]

    def get_support(self) -> np.ndarray:

        return self.support_.copy()


class CorrelationTopSelector(TransformerMixin, BaseEstimator):
    """Rank target correlation and reject strongly redundant sensors."""

    def __init__(self, max_features: int = 30, redundancy_limit: float = 0.95):

        self.max_features = max_features
        self.redundancy_limit = redundancy_limit

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CorrelationTopSelector":

        values = np.asarray(X, dtype=float)
        target = np.asarray(y, dtype=float)
        centered = values - values.mean(axis=0)
        centered_target = target - target.mean()
        denominator = np.sqrt(np.sum(centered * centered, axis=0)
                              * np.sum(centered_target * centered_target))
        scores = np.divide(np.abs(centered.T @ centered_target), denominator,
                           out=np.zeros(values.shape[1]), where=denominator > 0)
        ranked = sorted(range(values.shape[1]), key=lambda index: (-scores[index], index))
        chosen = []

        for index in ranked:
            if scores[index] <= 0:
                continue
            if any(abs(np.corrcoef(values[:, index], values[:, kept])[0, 1])
                   > self.redundancy_limit for kept in chosen):
                continue
            chosen.append(index)
            if len(chosen) == self.max_features:
                break

        if not chosen:
            raise ValueError("Correlation selector found no finite target association")
        self.support_ = np.zeros(values.shape[1], dtype=bool)
        self.support_[chosen] = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:

        return np.asarray(X)[:, self.support_]

    def get_support(self) -> np.ndarray:

        return self.support_.copy()


def build_pipeline(candidate: dict) -> Pipeline:
    """Build a candidate from the frozen local sklearn registry."""

    model = candidate["model"]
    parameters = candidate["parameters"].copy()
    if model == "extra_trees":
        estimator = ExtraTreesClassifier(**parameters)
    elif model == "random_forest":
        estimator = RandomForestClassifier(**parameters)
    elif model == "hist_gradient_boosting":
        estimator = HistGradientBoostingClassifier(**parameters)
    elif model == "gradient_boosting":
        estimator = GradientBoostingClassifier(**parameters)
    elif model == "logistic_regression":
        estimator = LogisticRegression(**parameters)
    else:
        raise ValueError(f"Unavailable or unsupported estimator: {model}")

    mode = candidate["input_mode"]
    if mode == "common":
        steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                 ("filter", VarianceThreshold()), ("scale", StandardScaler())]
    elif mode == "median":
        steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    elif mode == "native_nan":
        steps = []
    else:
        raise ValueError(f"Unsupported input mode: {mode}")

    selector = candidate["selector"]
    if selector is not None:
        method = selector["method"]
        if method == "anova":
            selected = SelectKBest(score_func=f_classif, k=selector["k"])
        elif method == "mutual_info":
            score_func = partial(mutual_info_classif, n_neighbors=3,
                                 discrete_features=False, random_state=42)
            selected = SelectKBest(score_func=score_func, k=selector["k"])
        elif method == "l1":
            selected = L1TopSelector(selector["max_features"], selector["C"],
                                     selector["threshold"])
        elif method == "correlation":
            selected = CorrelationTopSelector(selector["max_features"],
                                              selector["redundancy_limit"])
        else:
            raise ValueError(f"Unsupported selector: {method}")
        steps.append(("select", selected))

    steps.append(("classifier", estimator))
    return Pipeline(steps)


def top_k_metrics(
    truth: np.ndarray, scores: np.ndarray, row_ids: np.ndarray,
) -> dict:
    """Evaluate fixed fold-local review budgets with stable original-ID ties."""

    if not np.isfinite(scores).all():
        raise ValueError("Top-k ranking requires finite failure scores")
    order = np.lexsort((row_ids, -scores))
    positives = int(np.sum(truth == 1))
    output = {}

    for fraction, label in ((0.05, "05"), (0.10, "10"), (0.20, "20")):
        count = math.ceil(fraction * len(truth))
        found = int(np.sum(truth[order[:count]] == 1))
        output[f"top_{label}_k"] = count
        output[f"top_{label}_tp"] = found
        output[f"precision_at_top_{label}"] = found / count
        output[f"recall_at_top_{label}"] = found / positives if positives else 0.0

    return output


def score_fold(
    candidate: dict, fold: int, row_ids: np.ndarray, truth: np.ndarray,
    scores: np.ndarray, predictions: np.ndarray, train_count: int,
    train_positives: int, fit_seconds: float, predict_seconds: float,
    selected_features: list[int] | None, fitted_iterations: int | None,
) -> tuple[dict, list[dict]]:
    """Compute all prespecified metrics and original-row OOF records."""

    if len(row_ids) != len(truth) or len(truth) != len(scores) or len(scores) != len(predictions):
        raise ValueError("Fold predictions are misaligned")
    if not np.isfinite(scores).all() or not set(np.unique(predictions)).issubset({0, 1}):
        raise ValueError("Fold scores or predictions are invalid")
    tn, fp, fn, tp = confusion_matrix(truth, predictions, labels=[0, 1]).ravel()
    top = top_k_metrics(truth, scores, row_ids)
    row = {
        "candidate_id": candidate["candidate_id"], "fold": fold,
        "train_rows": train_count, "train_positives": train_positives,
        "validation_rows": len(truth), "validation_positives": int(sum(truth)),
        "prevalence": float(np.mean(truth)),
        "average_precision": average_precision_score(truth, scores),
        "roc_auc": roc_auc_score(truth, scores),
        "balanced_accuracy": balanced_accuracy_score(truth, predictions),
        "precision": precision_score(truth, predictions, zero_division=0),
        "recall": recall_score(truth, predictions, zero_division=0),
        "mcc": matthews_corrcoef(truth, predictions),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "predicted_positive_rate": float(np.mean(predictions)),
        "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
        "selected_feature_ids": json.dumps(selected_features),
        "fitted_iterations": fitted_iterations,
        **top,
    }
    oof = [
        {"candidate_id": candidate["candidate_id"], "fold": fold,
         "row_index": int(index), "y_true": int(label),
         "probability_fail": float(score), "prediction": int(prediction)}
        for index, label, score, prediction in zip(row_ids, truth, scores, predictions)
    ]
    return row, oof


def run_development_candidate(
    candidate: dict, X: pd.DataFrame, y: pd.Series,
    development: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Fit a fresh pipeline in each outer training fold only."""

    if not np.array_equal(X.index.to_numpy(), development) or not np.array_equal(y.index.to_numpy(), development):
        raise ValueError("Development data and original IDs are misaligned")
    fold_rows = []
    oof_rows = []
    warnings_log = []

    for number, (train, validation) in enumerate(folds, start=1):
        if set(train) & set(validation) or len(train) + len(validation) != len(development):
            raise ValueError("Invalid fold partition")
        if set(development[train]) & set(development[validation]):
            raise ValueError("Original row IDs overlap across fold sides")

        pipeline = clone(build_pipeline(candidate))
        fit_started = time.monotonic()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pipeline.fit(X.iloc[train], y.iloc[train])
        fit_seconds = time.monotonic() - fit_started
        warnings_log.extend({"fold": number, "message": str(item.message)} for item in caught)

        predict_started = time.monotonic()
        probabilities = pipeline.predict_proba(X.iloc[validation])
        positive_column = list(pipeline.classes_).index(1)
        scores = probabilities[:, positive_column]
        decisions = pipeline.predict(X.iloc[validation])
        predict_seconds = time.monotonic() - predict_started

        selected = None
        if candidate["selector"] is not None:
            filtered = np.flatnonzero(pipeline.named_steps["filter"].get_support())
            selected = filtered[pipeline.named_steps["select"].get_support()].astype(int).tolist()

        classifier = pipeline.named_steps["classifier"]
        fitted_iterations = getattr(classifier, "n_iter_", None)
        if fitted_iterations is not None:
            fitted_iterations = int(np.max(fitted_iterations))

        fold_row, fold_oof = score_fold(
            candidate, number, development[validation], y.iloc[validation].to_numpy(),
            scores, decisions, len(train), int(y.iloc[train].sum()),
            fit_seconds, predict_seconds, selected, fitted_iterations,
        )
        fold_rows.append(fold_row)
        oof_rows.extend(fold_oof)

    if (len(oof_rows) != len(development)
            or {row["row_index"] for row in oof_rows} != set(development)):
        raise ValueError("OOF rows do not cover development exactly once")

    return pd.DataFrame(fold_rows), pd.DataFrame(oof_rows), warnings_log
