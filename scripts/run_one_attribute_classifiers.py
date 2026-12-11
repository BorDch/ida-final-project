"""One-attribute threshold classifiers on the five exploratory development folds.

Every learned quantity (median, direction, threshold, selected sensor) is fitted
on the training rows of a fold. The 314-row holdout is never scored.
"""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_selection import f_classif
from sklearn.model_selection import StratifiedKFold

from secom_baselines.data import sha256_file, load_verified_data
from secom_baselines.evaluation import SEED
from secom_baselines.experiment import split_indices
from secom_baselines.one_attribute import fit_threshold_rule, score_rule


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results/experiments/one_attribute_001"
METRICS = ("balanced_accuracy", "sensitivity", "specificity", "roc_auc", "average_precision")

# Colors and rcParams follow docs/report/article_v1/render_figures.py.
BLUE = "#215579"
ORANGE = "#a24718"
GRAY = "#3e4650"
LIGHT = "#e3e8ed"


def exploratory_folds(y_development: pd.Series) -> list[tuple[np.ndarray, np.ndarray]]:
    """Recreate the baseline's five seed-42 stratified development folds."""

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    placeholder = np.zeros((len(y_development), 1))

    return list(cv.split(placeholder, y_development))


def check_fold_identity(
    folds: list[tuple[np.ndarray, np.ndarray]],
    development: np.ndarray,
) -> None:
    """Confirm the validation rows equal those saved by the verified baseline."""

    oof = pd.read_csv(ROOT / "results/oof_probabilities.csv")
    oof = oof[oof["model"] == "dummy"]

    for fold_number, (_train, validation) in enumerate(folds, start=1):
        saved = np.sort(oof.loc[oof["fold"] == fold_number, "row_index"].to_numpy())

        if not np.array_equal(saved, np.sort(development[validation])):
            raise ValueError(f"Fold {fold_number} differs from results/oof_probabilities.csv")


def evaluate_fold(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    fold_number: int,
) -> tuple[list[dict], list[dict], pd.DataFrame]:
    """Fit and score one threshold rule per sensor; return records and imputed training data."""

    records = []
    skipped = []
    imputed_training = {}

    for sensor in X_train.columns:
        training_values = X_train[sensor].to_numpy()

        if np.isnan(training_values).all():
            skipped.append({"fold": fold_number, "sensor": sensor, "reason": "all_missing_in_training"})
            continue

        median = float(np.nanmedian(training_values))
        training_imputed = np.where(np.isnan(training_values), median, training_values)
        rule = fit_threshold_rule(training_imputed, y_train.to_numpy())

        if rule is None:
            skipped.append({"fold": fold_number, "sensor": sensor, "reason": "constant_in_training"})
            continue

        validation_values = X_validation[sensor].to_numpy()
        validation_imputed = np.where(np.isnan(validation_values), median, validation_values)
        imputed_training[sensor] = training_imputed

        records.append({
            "fold": fold_number,
            "sensor": sensor,
            "training_median": median,
            "direction": rule.direction,
            "threshold": rule.threshold,
            "training_balanced_accuracy": rule.training_balanced_accuracy,
            "validation_missing_fraction": float(np.isnan(validation_values).mean()),
            **{
                f"validation_{name}": value
                for name, value in score_rule(rule, validation_imputed, y_validation.to_numpy()).items()
            },
        })

    return records, skipped, pd.DataFrame(imputed_training, index=X_train.index)


def select_by_training(fold_records: pd.DataFrame, imputed_training: pd.DataFrame, y_train: pd.Series) -> dict:
    """Pick one sensor per fold using training rows only, by two criteria."""

    best_training = fold_records.sort_values(
        ["training_balanced_accuracy", "sensor"],
        ascending=[False, True],
    ).iloc[0]

    # f_classif is invariant to standardization, so on median-imputed training
    # data it reproduces SelectKBest(f_classif, k=1) in single_attribute_logistic.
    f_statistics, _p_values = f_classif(imputed_training, y_train)
    best_anova = imputed_training.columns[int(np.nanargmax(f_statistics))]

    return {
        "training_balanced_accuracy": best_training["sensor"],
        "anova_f_classif": best_anova,
    }


def summarize_sensors(fold_results: pd.DataFrame) -> pd.DataFrame:
    """Per-sensor mean and sample SD over the folds in which it was evaluated."""

    columns = ["training_balanced_accuracy", *[f"validation_{name}" for name in METRICS]]
    grouped = fold_results.groupby("sensor")

    summary = grouped[columns].agg(["mean", "std"])
    summary.columns = [f"{name}_{statistic}" for name, statistic in summary.columns]
    summary.insert(0, "folds_evaluated", grouped.size())
    summary.insert(1, "directions", grouped["direction"].agg(lambda d: "/".join(sorted(set(d)))))

    summary = summary.reset_index().sort_values(
        ["folds_evaluated", "validation_balanced_accuracy_mean", "sensor"],
        ascending=[False, False, True],
    )
    summary.insert(1, "descriptive_rank", range(1, len(summary) + 1))

    return summary


def plot_roc_auc_histogram(sensor_summary: pd.DataFrame, path: Path) -> None:

    complete = sensor_summary[sensor_summary["folds_evaluated"] == 5]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))

    ax.hist(
        complete["validation_roc_auc_mean"],
        bins=np.arange(0.30, 0.80, 0.0125),
        color=BLUE,
        edgecolor="white",
        linewidth=0.5,
    )
    ax.axvline(0.5, color=GRAY, linestyle="--", linewidth=1, label="Chance (0.5)")

    ax.set_xlabel("Mean validation ROC-AUC over five folds")
    ax.set_ylabel("Number of sensors")
    ax.set_title(f"One-attribute threshold rules, {len(complete)} sensors non-constant in all folds")
    ax.grid(axis="y", color=LIGHT, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8)

    save_figure(fig, path)


def plot_top_sensors(sensor_summary: pd.DataFrame, fold_results: pd.DataFrame, path: Path) -> None:
    """Five fold values, mean and sample SD for the top-15 descriptive ranking."""

    top = sensor_summary[sensor_summary["folds_evaluated"] == 5].head(15)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))

    for position, sensor in enumerate(top["sensor"]):
        values = fold_results.loc[fold_results["sensor"] == sensor, "validation_balanced_accuracy"].to_numpy()
        ax.scatter(
            values,
            position + np.linspace(-0.14, 0.14, len(values)),
            s=20,
            facecolors="white",
            edgecolors=BLUE,
            linewidth=0.8,
            zorder=3,
        )
        ax.errorbar(
            values.mean(),
            position,
            xerr=values.std(ddof=1),
            fmt="D",
            color=BLUE,
            markersize=4.5,
            capsize=3,
            zorder=4,
        )

    ax.axvline(0.5, color=GRAY, linestyle="--", linewidth=1)
    ax.set_yticks(range(len(top)), top["sensor"])
    ax.set_ylim(len(top) - 0.55, -0.55)
    ax.set_xlabel("Validation balanced accuracy (folds, mean ± SD)")
    ax.set_title("Top 15 sensors by mean validation balanced accuracy\n(descriptive ranking, optimistic as a selection)")
    ax.grid(axis="x", color=LIGHT, linewidth=0.8)
    ax.set_axisbelow(True)

    save_figure(fig, path)


def save_figure(fig: plt.Figure, path: Path) -> None:

    fig.tight_layout()
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def sha256_text(text: str) -> str:

    return hashlib.sha256(text.encode()).hexdigest()


def main() -> None:

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 10.5,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.facecolor": "white",
    })

    manifest_path = ROOT / "data/manifest.json"
    split_path = ROOT / "data/splits/indices.json"
    features, target, _timestamps, manifest = load_verified_data(args.raw_dir, manifest_path)
    development, _holdout = split_indices(target, split_path, manifest["split_sha256"])

    # Only development rows are kept; holdout rows are dropped before any fitting.
    X_development = features.iloc[development]
    y_development = target.iloc[development]
    del features, target

    folds = exploratory_folds(y_development)
    check_fold_identity(folds, development)

    all_records = []
    all_skipped = []
    selections = []

    for fold_number, (train, validation) in enumerate(folds, start=1):
        X_train, X_validation = X_development.iloc[train], X_development.iloc[validation]
        y_train, y_validation = y_development.iloc[train], y_development.iloc[validation]

        records, skipped, imputed_training = evaluate_fold(
            X_train,
            y_train,
            X_validation,
            y_validation,
            fold_number,
        )
        fold_records = pd.DataFrame(records)
        all_records.extend(records)
        all_skipped.extend(skipped)

        for criterion, sensor in select_by_training(fold_records, imputed_training, y_train).items():
            chosen = fold_records[fold_records["sensor"] == sensor].iloc[0].to_dict()
            selections.append({"criterion": criterion, **chosen})

    fold_results = pd.DataFrame(all_records)
    skipped_sensors = pd.DataFrame(all_skipped, columns=["fold", "sensor", "reason"])
    fold_selected = pd.DataFrame(selections)
    sensor_summary = summarize_sensors(fold_results)

    selected_columns = [f"validation_{name}" for name in METRICS]
    fold_selected_summary = fold_selected.groupby("criterion")[selected_columns].agg(["mean", "std"])
    fold_selected_summary.columns = [f"{name}_{statistic}" for name, statistic in fold_selected_summary.columns]
    fold_selected_summary.insert(
        0,
        "sensors_selected",
        fold_selected.groupby("criterion")["sensor"].agg(lambda s: ", ".join(f"{k} x{v}" for k, v in s.value_counts().items())),
    )
    fold_selected_summary = fold_selected_summary.reset_index()

    # Parity: AP and ROC-AUC are rank-based, so the ANOVA-selected sensor must
    # reproduce single_attribute_logistic whenever direction and sensor agree.
    baseline_folds = pd.read_csv(ROOT / "results/cv_folds.csv")
    baseline_single = baseline_folds[baseline_folds["model"] == "single_attribute_logistic"].set_index("fold")
    anova = fold_selected[fold_selected["criterion"] == "anova_f_classif"].set_index("fold")
    parity = pd.DataFrame({
        "baseline_sensor": baseline_single["selected_feature_index"].map(lambda i: f"sensor_{int(i):03d}"),
        "anova_sensor": anova["sensor"],
        "baseline_average_precision": baseline_single["average_precision"],
        "threshold_rule_average_precision": anova["validation_average_precision"],
        "baseline_roc_auc": baseline_single["roc_auc"],
        "threshold_rule_roc_auc": anova["validation_roc_auc"],
    })
    parity["match"] = (
        (parity["baseline_sensor"] == parity["anova_sensor"])
        & np.isclose(parity["baseline_average_precision"], parity["threshold_rule_average_precision"], atol=1e-9)
        & np.isclose(parity["baseline_roc_auc"], parity["threshold_rule_roc_auc"], atol=1e-9)
    )

    output = args.output
    (output / "figures").mkdir(parents=True, exist_ok=True)

    fold_results.to_csv(output / "fold_sensor_results.csv", index=False, float_format="%.10f")
    skipped_sensors.to_csv(output / "skipped_sensors.csv", index=False)
    sensor_summary.to_csv(output / "sensor_summary.csv", index=False, float_format="%.10f")
    fold_selected.to_csv(output / "fold_selected.csv", index=False, float_format="%.10f")
    fold_selected_summary.to_csv(output / "fold_selected_summary.csv", index=False, float_format="%.10f")
    parity.reset_index().to_csv(output / "parity_single_attribute_logistic.csv", index=False, float_format="%.10f")

    plot_roc_auc_histogram(sensor_summary, output / "figures/roc_auc_histogram")
    plot_top_sensors(sensor_summary, fold_results, output / "figures/top15_balanced_accuracy")

    validation_rows = [np.sort(development[validation]).tolist() for _train, validation in folds]
    fingerprint = {
        "raw_files_sha256": manifest["files"],
        "split_file_sha256": sha256_file(split_path),
        "fold_validation_rows_sha256": sha256_text(json.dumps(validation_rows)),
        "baseline_cv_folds_sha256": sha256_file(ROOT / "results/cv_folds.csv"),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "module_sha256": sha256_file(ROOT / "src/secom_baselines/one_attribute.py"),
        "development_rows": int(len(development)),
        "holdout_rows_scored": 0,
        "fold_seed": SEED,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "parity_with_single_attribute_logistic": bool(parity["match"].all()),
    }
    (output / "fingerprint.json").write_text(json.dumps(fingerprint, indent=2) + "\n")

    print(fold_selected_summary.to_string(index=False))
    print(parity.to_string())
    print(f"Skipped (fold, sensor) pairs: {len(skipped_sensors)}")


if __name__ == "__main__":
    main()
