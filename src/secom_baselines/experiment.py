"""Development-only, fold-isolated baseline experiment."""

from pathlib import Path
import json
from .data import sha256_file

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
METRICS = ("average_precision", "roc_auc", "balanced_accuracy")


def split_indices(y: pd.Series, path: Path, expected_sha256: str | None = None) -> tuple[np.ndarray, np.ndarray]:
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
            np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED
        )
        development, test = np.sort(development), np.sort(test)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"development": development.tolist(), "test": test.tolist()}, indent=2) + "\n")
    all_indices = np.concatenate([development, test])
    if len(development) != 1253 or len(test) != 314 or not np.array_equal(np.sort(all_indices), np.arange(len(y))):
        raise ValueError("Saved split does not partition the 1567 original rows")

    expected_development, expected_test = train_test_split(
        np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED
    )

    if not np.array_equal(development, np.sort(expected_development)) or not np.array_equal(test, np.sort(expected_test)):
        raise ValueError("Saved split differs from the seed-42 stratified baseline partition")

    return development, test


def models() -> dict[str, Pipeline]:
    """Every learned preprocessing step is fitted within the current training fold."""
    estimators = {
        "dummy": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED),
        "random_forest": RandomForestClassifier(n_estimators=100, class_weight="balanced", n_jobs=1, random_state=SEED),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=100, class_weight="balanced", random_state=SEED),
        "single_attribute_logistic": LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED),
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


def run_cv(
    X: pd.DataFrame,
    y: pd.Series,
    development: np.ndarray,
    holdout: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    development = np.asarray(development)
    holdout = np.asarray(holdout)

    if len(X) != len(y) or len(development) == 0 or len(holdout) == 0:
        raise ValueError("CV requires aligned data and nonempty development and holdout partitions")

    combined = np.concatenate([development, holdout])

    if not np.issubdtype(combined.dtype, np.integer) or not np.array_equal(np.sort(combined), np.arange(len(y))):
        raise ValueError("Development and holdout indices must form a disjoint partition of all rows")

    if len(y) == 1567:
        expected_development, expected_holdout = train_test_split(
            np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED
        )

        if not np.array_equal(development, np.sort(expected_development)) or not np.array_equal(holdout, np.sort(expected_holdout)):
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
            score = fitted.predict_proba(X_val)[:, 1]
            prediction = fitted.predict(X_val)
            tn, fp, fn, tp = confusion_matrix(y_val, prediction, labels=[0, 1]).ravel()
            selected_index = selected_original_feature(fitted) if name == "single_attribute_logistic" else None
            rows.append({
                "model": name, "fold": fold,
                "average_precision": average_precision_score(y_val, score),
                "roc_auc": roc_auc_score(y_val, score),
                "balanced_accuracy": balanced_accuracy_score(y_val, prediction),
                "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
                "predicted_positive_rate": float(np.mean(prediction == 1)),
                "selected_feature_index": selected_index,
            })
            oof_rows.extend({
                "model": name, "fold": fold, "row_index": int(row_index),
                "y_true": int(truth), "probability_fail": float(probability),
                "prediction_0_5": int(predicted),
            } for row_index, truth, probability, predicted in zip(
                development[validation], y_val, score, prediction
            ))
    folds = pd.DataFrame(rows)
    folds["selected_feature_index"] = folds["selected_feature_index"].astype("Int64")
    summary = folds.groupby("model", as_index=False)[list(METRICS)].agg(["mean", "std"])
    summary.columns = ["model" if col[0] == "model" else f"{col[0]}_{col[1]}" for col in summary.columns]
    oof = pd.DataFrame(oof_rows)
    return folds, summary, oof


def write_results(folds: pd.DataFrame, summary: pd.DataFrame, oof: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    folds.to_csv(output_dir / "cv_folds.csv", index=False, float_format="%.10f")
    summary.to_csv(output_dir / "cv_summary.csv", index=False, float_format="%.10f")
    oof.to_csv(output_dir / "oof_probabilities.csv", index=False, float_format="%.10f")
    (output_dir / "cv_results.json").write_text(json.dumps({
        "design": {"seed": SEED, "development_fraction": 0.8, "folds": 5,
                   "primary_metric": "average_precision", "test_evaluated": False},
        "folds": folds.astype(object).where(pd.notna(folds), None).to_dict(orient="records"),
        "summary": summary.to_dict(orient="records"),
    }, indent=2) + "\n")
    lines = ["# Initial SECOM development CV", "", "Five stratified folds on the development split only. Values are mean ± sample SD. Average precision uses `average_precision_score`.", "", "| Model | AP | ROC-AUC | Balanced accuracy |", "|---|---:|---:|---:|"]
    for row in summary.itertuples(index=False):
        lines.append(f"| {row.model} | {row.average_precision_mean:.4f} ± {row.average_precision_std:.4f} | {row.roc_auc_mean:.4f} ± {row.roc_auc_std:.4f} | {row.balanced_accuracy_mean:.4f} ± {row.balanced_accuracy_std:.4f} |")
    lines += ["", "The 20% test split was not used for fitting, selection, or scoring. This is an initial baseline, not a final model comparison.", ""]
    lines += ["## Threshold 0.5 diagnostics", "", "| Model | Predicted positives (all folds) | Selected source indices by fold |", "|---|---:|---|"]
    for name, group in folds.groupby("model", sort=True):
        count = int(group["tp"].sum() + group["fp"].sum())
        indices = ", ".join(str(int(i)) for i in group["selected_feature_index"].dropna()) or "—"
        lines.append(f"| {name} | {count} / {len(oof[oof['model'] == name])} | {indices} |")
    lines += ["", "Selected feature indices are zero-based positions in the original 590-column sensor matrix. ROC and PR curves pool out-of-fold development predictions for visualization; their pooled areas can differ from the reported mean fold scores. In particular, the dummy model's pooled curve is affected by slightly different failure prevalence and prior probabilities across folds.", ""]
    single = folds.loc[folds["model"] == "single_attribute_logistic", "selected_feature_index"]
    counts = single.value_counts().sort_index()
    lines += ["## Single-attribute selection stability", "", ", ".join(f"sensor_{int(index):03d}: {int(count)} / 5 folds" for index, count in counts.items()), ""]
    (output_dir / "summary.md").write_text("\n".join(lines))

    # Import plotting only when writing artifacts; experiments can still be tested without a display.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for kind in ("roc", "precision_recall"):
        fig, ax = plt.subplots(figsize=(6.5, 5))
        for name, group in oof.groupby("model", sort=True):
            truth, score = group["y_true"], group["probability_fail"]
            if kind == "roc":
                x, z, _ = roc_curve(truth, score)
                label = f"{name} (AUC {roc_auc_score(truth, score):.3f})"
            else:
                z, x, _ = precision_recall_curve(truth, score)
                label = f"{name} (AP {average_precision_score(truth, score):.3f})"
            ax.plot(x, z, label=label, linewidth=1.5)
        if kind == "roc":
            ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="chance")
            ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Development out-of-fold ROC")
        else:
            ax.axhline(oof["y_true"].mean(), color="black", linestyle="--", linewidth=1, label="prevalence")
            ax.set(xlabel="Recall", ylabel="Precision", title="Development out-of-fold precision–recall")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7, loc="best")
        fig.tight_layout()
        fig.savefig(output_dir / f"{kind}_oof.png", dpi=160)
        plt.close(fig)
