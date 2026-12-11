"""Exploratory analysis figure for the SECOM article (development rows only).

Every quantity is computed on the 1,253 development rows of the saved split.
Holdout rows are dropped immediately after loading and never inspected. All
statistics are descriptive: they summarize the development sample and are not
fitted inside cross-validation folds, so they must not be used to select models.

Run from the repository root (seaborn is not a project dependency, so an
ephemeral environment with the pinned project versions is used):

    PYTHONPATH=src uv run --no-project \
        --with seaborn==0.13.2 --with scipy==1.18.1 --with numpy==2.4.6 \
        --with pandas==2.3.3 --with matplotlib==3.11.2 --with scikit-learn==1.9.1 \
        python docs/report/eda_v1/render_eda.py --raw-dir <verified data/raw>
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from scipy.cluster.hierarchy import linkage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from scipy.stats import skew
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from secom_baselines.data import load_verified_data
from secom_baselines.experiment import split_indices


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ONE_ATTRIBUTE = ROOT / "results/experiments/one_attribute_001/sensor_summary.csv"

# Colors and rcParams follow docs/report/article_v1/render_figures.py.
BLUE = "#215579"
ORANGE = "#a24718"
GRAY = "#3e4650"
LIGHT = "#e3e8ed"
CLASS_COLORS = {"Pass": BLUE, "Fail": ORANGE}

HIGH_CORRELATION = 0.95
NEAR_CONSTANT_SHARE = 0.95
SKEW_FOR_LOG_AXIS = 2.0
SENSORS_IN_PANEL_B = 5
HEATMAP_SENSORS = 50


def load_development(raw_dir: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Verify the raw files and saved split, then keep development rows only."""

    manifest_path = ROOT / "data/manifest.json"
    split_path = ROOT / "data/splits/indices.json"
    features, target, _timestamps, manifest = load_verified_data(raw_dir, manifest_path)
    development, _holdout = split_indices(target, split_path, manifest["split_sha256"])

    # Holdout rows are discarded here, before any statistic is computed.
    X_development = features.iloc[development].reset_index(drop=True)
    y_development = target.iloc[development].reset_index(drop=True)

    return X_development, y_development


def choose_sensors() -> tuple[list[str], str]:
    """Return sensor_103 plus the next top sensors of the one-attribute ranking."""

    if ONE_ATTRIBUTE.is_file():
        summary = pd.read_csv(ONE_ATTRIBUTE).sort_values("descriptive_rank")
        ranked = [name for name in summary["sensor"] if name != "sensor_103"]
        source = str(ONE_ATTRIBUTE.relative_to(ROOT))
    else:
        raise FileNotFoundError(
            "one_attribute_001 is missing; rerun scripts/run_one_attribute_classifiers.py "
            "or add a descriptive univariate ROC-AUC ranking here"
        )

    return ["sensor_103"] + ranked[: SENSORS_IN_PANEL_B - 1], source


def sensor_categories(X: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Classify sensors as constant, near-constant or variable after median imputation.

    Constant means zero variance after median imputation, which is exactly what
    VarianceThreshold() removes in the modeling pipeline. Near-constant means a
    non-constant sensor whose most frequent imputed value covers at least 95% of
    rows; the pipeline keeps these sensors.
    """

    imputed = X.fillna(X.median())
    variance = imputed.var(ddof=0)
    modal_share = imputed.apply(lambda column: column.value_counts(normalize=True).iloc[0])

    constant = variance == 0
    near_constant = (~constant) & (modal_share >= NEAR_CONSTANT_SHARE)

    counts = {
        "all_missing": int(X.isna().all().sum()),
        "constant_after_median_imputation": int(constant.sum()),
        "constant_with_single_observed_value": int((X.nunique() == 1).sum()),
        "near_constant_modal_share_ge_0.95": int(near_constant.sum()),
        "variable": int((~constant & ~near_constant).sum()),
    }

    return imputed.loc[:, ~constant], counts


def correlation_summary(imputed: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Absolute pairwise Pearson correlations among non-constant imputed sensors."""

    absolute = imputed.corr(method="pearson").abs()
    upper = np.triu_indices(len(absolute), k=1)
    pairs = absolute.to_numpy()[upper]

    above = absolute.to_numpy() > HIGH_CORRELATION
    np.fill_diagonal(above, False)

    # Sensors linked by any chain of |r| > 0.95 form one redundancy group.
    strong = pairs > HIGH_CORRELATION
    graph = coo_matrix(
        (np.ones(strong.sum()), (upper[0][strong], upper[1][strong])),
        shape=absolute.shape,
    )
    _count, group_labels = connected_components(graph, directed=False)
    group_sizes = np.bincount(group_labels)

    # Column-index distance between strongly correlated sensors, reported only
    # as a descriptive regularity of the column layout.
    column_numbers = np.array([int(name.removeprefix("sensor_")) for name in absolute.columns])
    offsets = np.abs(column_numbers[upper[1][strong]] - column_numbers[upper[0][strong]])
    near_135_or_270 = ((offsets >= 134) & (offsets <= 138)) | ((offsets >= 270) & (offsets <= 274))

    standardized = StandardScaler().fit_transform(imputed)
    cumulative = np.cumsum(PCA().fit(standardized).explained_variance_ratio_)

    summary = {
        "sensors": int(len(absolute)),
        "pairs": int(len(pairs)),
        "pairs_abs_r_gt_0.95": int((pairs > HIGH_CORRELATION).sum()),
        "pairs_abs_r_gt_0.80": int((pairs > 0.80).sum()),
        "sensors_with_partner_abs_r_gt_0.95": int(above.any(axis=0).sum()),
        "groups_linked_by_abs_r_gt_0.95": int((group_sizes > 1).sum()),
        "largest_group_size": int(group_sizes.max()),
        "pairs_abs_r_ge_0.9999": int((pairs >= 0.9999).sum()),
        "strong_pairs_column_offset_134_138_or_270_274": int(near_135_or_270.sum()),
        "median_abs_r": float(np.median(pairs)),
        "share_pairs_abs_r_lt_0.10": float((pairs < 0.10).mean()),
        "pca_components_for_90pct_variance": int(np.searchsorted(cumulative, 0.90) + 1),
        "pca_components_for_95pct_variance": int(np.searchsorted(cumulative, 0.95) + 1),
    }

    return absolute, pairs, summary


def missingness_summary(X: pd.DataFrame, y: pd.Series) -> tuple[pd.Series, dict]:

    missing_per_row = X.isna().sum(axis=1)
    summary = {}

    for label, name in ((0, "pass"), (1, "fail")):
        values = missing_per_row[y == label]
        summary[name] = {
            "rows": int(len(values)),
            "median": float(values.median()),
            "q1": float(values.quantile(0.25)),
            "q3": float(values.quantile(0.75)),
            "mean": float(values.mean()),
            "min": int(values.min()),
            "max": int(values.max()),
        }

    # ROC-AUC of the raw count is a descriptive effect size (0.5 = no shift),
    # equivalent to the normalized Mann-Whitney U statistic.
    summary["roc_auc_missing_count_for_fail"] = float(roc_auc_score(y, missing_per_row))

    return missing_per_row, summary


def distribution_summary(imputed: pd.DataFrame) -> dict:
    """Scale spread and skewness of non-constant sensors, motivating scaling."""

    standard_deviation = imputed.std(ddof=0)
    skewness = pd.Series(skew(imputed.to_numpy(), axis=0), index=imputed.columns)

    return {
        "sd_min": float(standard_deviation.min()),
        "sd_max": float(standard_deviation.max()),
        "sd_orders_of_magnitude": float(np.log10(standard_deviation.max() / standard_deviation.min())),
        "sensors_abs_skew_gt_2": int((skewness.abs() > 2).sum()),
        "sensors_abs_skew_gt_10": int((skewness.abs() > 10).sum()),
    }


def draw_missingness(ax, missing_per_row: pd.Series, y: pd.Series, summary: dict) -> None:

    frame = pd.DataFrame({
        "class": y.map({0: "Pass", 1: "Fail"}),
        "missing": missing_per_row,
    })
    order = ["Pass", "Fail"]
    labels = [
        f"Pass\nn = {summary['pass']['rows']:,}",
        f"Fail\nn = {summary['fail']['rows']}\n({summary['fail']['rows'] / len(y):.2%})",
    ]

    sns.boxplot(
        data=frame,
        x="class",
        y="missing",
        hue="class",
        order=order,
        palette=CLASS_COLORS,
        width=0.5,
        fliersize=0,
        boxprops={"alpha": 0.35},
        legend=False,
        ax=ax,
    )
    sns.stripplot(
        data=frame,
        x="class",
        y="missing",
        hue="class",
        order=order,
        palette=CLASS_COLORS,
        size=1.8,
        alpha=0.45,
        jitter=0.18,
        legend=False,
        ax=ax,
    )

    ax.set_yscale("log")
    ax.set_xticks([0, 1], labels)
    ax.set_xlabel("")
    ax.set_ylabel("Missing sensors per unit (log scale)")
    ax.set_title("A  Classes and missing values", loc="left")
    ax.grid(axis="y", color=LIGHT, linewidth=0.8)
    ax.set_axisbelow(True)


def draw_sensor_violins(axes, X: pd.DataFrame, y: pd.Series, sensors: list[str], auc: dict) -> dict:
    """Class-conditional violins of observed (non-imputed) values."""

    axis_choice = {}

    for ax, sensor in zip(axes, sensors):
        observed = X[sensor].notna()
        frame = pd.DataFrame({
            "class": y[observed].map({0: "Pass", 1: "Fail"}),
            "value": X.loc[observed, sensor],
        })

        # A log axis is used only for strictly positive, strongly right-skewed sensors.
        use_log = bool(frame["value"].min() > 0 and skew(frame["value"]) > SKEW_FOR_LOG_AXIS)
        axis_choice[sensor] = "log" if use_log else "linear"

        sns.violinplot(
            data=frame,
            x="class",
            y="value",
            hue="class",
            order=["Pass", "Fail"],
            palette=CLASS_COLORS,
            inner="quart",
            cut=0,
            density_norm="width",
            linewidth=0.8,
            log_scale=use_log,
            legend=False,
            ax=ax,
        )

        if not use_log:
            low, high = frame["value"].quantile([0.005, 0.995])
            margin = 0.05 * (high - low)
            hidden = int(((frame["value"] < low - margin) | (frame["value"] > high + margin)).sum())
            ax.set_ylim(low - margin, high + margin)

            if hidden:
                ax.set_xlabel(f"{hidden} values outside view", fontsize=7.5, color=GRAY)
        else:
            ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _position: f"{value:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())

        scale_note = " (log)" if use_log else ""
        ax.set_title(f"{sensor}{scale_note}\nCV ROC-AUC {auc[sensor]:.2f}", fontsize=9)
        if ax.get_xlabel() == "class":
            ax.set_xlabel("")

        ax.set_ylabel("")
        ax.tick_params(axis="y", which="both", labelsize=7.5)
        ax.grid(axis="y", color=LIGHT, linewidth=0.8)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Observed value")

    return axis_choice


def draw_correlations(ax, pairs: np.ndarray, summary: dict) -> None:

    sns.histplot(pairs, bins=np.linspace(0, 1, 41), color=BLUE, edgecolor="white",
                 linewidth=0.4, ax=ax)
    ax.set_yscale("log")
    ax.axvline(HIGH_CORRELATION, color=ORANGE, linestyle="--", linewidth=1)
    ax.text(
        HIGH_CORRELATION - 0.02,
        0.97,
        f"{summary['pairs_abs_r_gt_0.95']:,} pairs\n|r| > 0.95",
        transform=ax.get_xaxis_transform(),
        ha="right",
        va="top",
        fontsize=8,
        color=ORANGE,
    )
    ax.set_xlabel(f"|Pearson r| ({summary['pairs']:,} pairs, {summary['sensors']} sensors)")
    ax.set_ylabel("Sensor pairs (log scale)")
    ax.set_title("C  Pairwise correlation (imputed)", loc="left")
    ax.grid(axis="y", color=LIGHT, linewidth=0.8)
    ax.set_axisbelow(True)


def draw_categories(ax, counts: dict) -> None:

    names = ["Constant", "Near-constant", "Variable"]
    values = [
        counts["constant_after_median_imputation"],
        counts["near_constant_modal_share_ge_0.95"],
        counts["variable"],
    ]
    notes = ["removed by\nVarianceThreshold", "kept", "kept"]
    colors = [GRAY, "#9ca7b1", BLUE]

    ax.barh(names, values, color=colors, height=0.55)

    for position, (value, note) in enumerate(zip(values, notes)):
        ax.text(value + 8, position, f"{value}  ({note})", va="center", fontsize=8, color=GRAY)

    ax.invert_yaxis()
    ax.set_xlim(0, 590 * 1.35)
    ax.set_xlabel("Sensors (of 590)")
    ax.set_title("D  Constant sensors", loc="left")
    ax.grid(axis="x", color=LIGHT, linewidth=0.8)
    ax.set_axisbelow(True)


def save_figure(fig: plt.Figure, path: Path) -> None:

    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def render_overview(X, y, missing_per_row, missing, sensors, auc, pairs, correlation, counts) -> dict:

    fig = plt.figure(figsize=(11, 7.4))
    grid = GridSpec(2, 15, figure=fig, height_ratios=[1, 1.05], hspace=0.62, wspace=1.6)

    draw_missingness(fig.add_subplot(grid[0, 0:4]), missing_per_row, y, missing)
    draw_correlations(fig.add_subplot(grid[0, 5:10]), pairs, correlation)
    draw_categories(fig.add_subplot(grid[0, 11:15]), counts)

    violin_axes = [fig.add_subplot(grid[1, 3 * i: 3 * i + 3]) for i in range(len(sensors))]
    axis_choice = draw_sensor_violins(violin_axes, X, y, sensors, auc)
    fig.text(
        violin_axes[0].get_position().x0,
        violin_axes[0].get_position().y1 + 0.075,
        "B  Observed values by class for sensor_103 and the next four sensors of the "
        "one-attribute ranking (descriptive)",
        fontsize=10.5,
    )

    save_figure(fig, HERE / "eda_overview")

    return axis_choice


def render_clustermap(imputed: pd.DataFrame) -> list[str]:
    """Supplementary clustered |r| heatmap of the highest-variance sensors."""

    top = imputed.var(ddof=0).sort_values(ascending=False).index[:HEATMAP_SENSORS]
    absolute = imputed[top].corr(method="pearson").abs()

    # Average linkage on 1 - |r| groups sensors that move together regardless of sign.
    distance = squareform(1 - absolute.to_numpy(), checks=False)
    order = linkage(distance, method="average")

    grid = sns.clustermap(
        absolute,
        row_linkage=order,
        col_linkage=order,
        cmap="Blues",
        vmin=0,
        vmax=1,
        figsize=(9, 9),
        xticklabels=True,
        yticklabels=True,
        cbar_kws={"label": "|Pearson r|"},
        dendrogram_ratio=0.12,
        cbar_pos=(1.0, 0.3, 0.02, 0.4),
    )
    grid.ax_heatmap.tick_params(labelsize=5.5)
    grid.figure.suptitle(
        f"Clustered |r| among the {HEATMAP_SENSORS} highest-variance sensors "
        "(development rows, median-imputed)",
        y=1.01,
        fontsize=10.5,
    )
    grid.figure.savefig(HERE / "eda_correlation_clustermap.pdf", bbox_inches="tight")
    grid.figure.savefig(HERE / "eda_correlation_clustermap.png", bbox_inches="tight", dpi=200)
    plt.close(grid.figure)

    return list(top)


def main() -> None:

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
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

    X, y = load_development(args.raw_dir)

    if X.shape != (1253, 590) or int(y.sum()) != 83:
        raise ValueError(f"Unexpected development data: {X.shape}, {int(y.sum())} failures")

    sensors, sensor_source = choose_sensors()
    one_attribute = pd.read_csv(ONE_ATTRIBUTE).set_index("sensor")
    auc = one_attribute["validation_roc_auc_mean"].to_dict()

    missing_per_row, missing = missingness_summary(X, y)
    imputed, counts = sensor_categories(X)
    _absolute, pairs, correlation = correlation_summary(imputed)
    distributions = distribution_summary(imputed)

    axis_choice = render_overview(X, y, missing_per_row, missing, sensors, auc, pairs, correlation, counts)
    heatmap_sensors = render_clustermap(imputed)

    numbers = {
        "rows": int(len(y)),
        "failures": int(y.sum()),
        "failure_rate": float(y.mean()),
        "missing_per_row": missing,
        "sensor_categories": counts,
        "correlation": correlation,
        "distribution": distributions,
        "panel_b_sensors": {
            "source": sensor_source,
            "sensors": sensors,
            "axis": axis_choice,
            "one_attribute_cv_roc_auc_mean": {name: float(auc[name]) for name in sensors},
            "missing_cells": {name: int(X[name].isna().sum()) for name in sensors},
        },
        "clustermap_sensors": heatmap_sensors,
    }
    (HERE / "eda_numbers.json").write_text(json.dumps(numbers, indent=2) + "\n")
    print(json.dumps(numbers, indent=2))


if __name__ == "__main__":
    main()
