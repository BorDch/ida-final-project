"""Render five report figures from verified development data and saved metrics."""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
DEEP = ROOT / "portable_evidence/results/experiments/deep_validation_001"
NAVY = "#245a81"
ORANGE = "#a64b25"
GREEN = "#4c8071"
PALE = "#adc3d2"
MISSINGNESS_BINS = (
    (0, "Complete"),
    (.05, ">0--5%"),
    (.20, ">5--20%"),
    (.50, ">20--50%"),
    (.80, ">50--80%"),
    (1, ">80%"),
)

sys.path.insert(0, str(ROOT / "src"))
from secom_baselines.data import load_verified_data  # noqa: E402
from secom_baselines.experiment import split_indices  # noqa: E402


def save(fig: plt.Figure, name: str) -> None:

    fig.savefig(OUT / name, bbox_inches="tight", metadata={"Creator": "SECOM saved-evidence renderer"})
    plt.close(fig)


def eda(*, missingness_bins: tuple[tuple[float, str], ...] = MISSINGNESS_BINS) -> None:
    """Render right-closed sensor bins and monthly missingness on development rows."""

    x, y, timestamps, manifest = load_verified_data(
        ROOT / "data/raw", ROOT / "data/manifest.json"
    )
    development, _ = split_indices(
        y, ROOT / "data/splits/indices.json", manifest["split_sha256"]
    )
    missing = x.iloc[development].isna()
    fraction = missing.mean()
    months = pd.to_datetime(
        timestamps.iloc[development], format="%d/%m/%Y %H:%M:%S"
    ).dt.to_period("M")
    groups = {}
    for sensor in fraction.index[fraction.gt(0)]:
        pattern = np.packbits(missing[sensor].to_numpy()).tobytes()
        groups.setdefault(pattern, []).append(sensor)
    representatives = {members[0]: members for members in groups.values()}
    ordered = sorted(representatives, key=lambda sensor: (-fraction[sensor], sensor))
    upper_bounds, labels = zip(*missingness_bins)
    counts = pd.cut(
        fraction, [-0.01, *upper_bounds], labels=labels
    ).value_counts(sort=False)
    monthly = missing[ordered[:8]].groupby(months).mean().T
    month_counts = months.value_counts().sort_index()

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(8.5, 3.5), constrained_layout=True,
        gridspec_kw={"width_ratios": [0.8, 1.55]},
    )
    bars = left.barh(np.arange(len(counts)), counts, color=NAVY)
    left.set_yticks(np.arange(len(counts)), labels)
    left.invert_yaxis()
    left.bar_label(bars, padding=2, fontsize=8)
    left.set(xlabel="Number of sensors", xlim=(0, counts.max() * 1.14))
    left.set_title("A  Sensor missingness", loc="left", fontweight="bold")
    right.pcolormesh(monthly.to_numpy(), vmin=0, vmax=1, cmap="Blues", shading="flat")
    right.invert_yaxis()
    right.set_xticks(
        np.arange(len(month_counts)) + .5,
        [f"{date.strftime('%b')}\n(n={n})" for date, n in month_counts.items()],
    )
    right.set_yticks(
        np.arange(len(monthly)) + .5,
        [f"{sensor} ({len(representatives[sensor])})" for sensor in monthly.index],
    )
    right.set_title("B  Group missingness by month", loc="left", fontweight="bold")
    for row in range(len(monthly)):
        for column in range(len(month_counts)):
            value = monthly.iat[row, column]
            right.text(
                column + .5, row + .5, f"{value:.0%}", ha="center", va="center", fontsize=7,
                color="white" if value > .55 else "#162e40",
            )
    save(fig, "eda_missingness.pdf")


def spectrum() -> None:

    data = pd.read_csv(DEEP / "pca_spectrum.csv")
    component = data.component.to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0), constrained_layout=True)
    axes[0].plot(component, data.explained_ratio, color=NAVY, lw=1.5, label="Variance share")
    axes[0].axhline(1 / len(data), color=ORANGE, ls="--", lw=1.2, label="Kaiser 1/474")
    axes[0].set(xlim=(1, len(data)), xlabel="Principal component", ylabel="Variance share")
    axes[0].set_title("A  Normalized spectrum", loc="left", fontweight="bold")
    axes[1].plot(component, data.cumulative_ratio, color=NAVY, lw=1.5, label="Cumulative share")
    axes[1].axhline(.95, color=ORANGE, ls="--", lw=1.2, label="95% reference")
    axes[1].set(xlim=(1, len(data)), ylim=(0, 1.02), xlabel="Components retained", ylabel="Cumulative share")
    axes[1].set_title("B  Cumulative variance", loc="left", fontweight="bold")
    for ax in axes:
        ax.grid(alpha=.18)
    axes[0].legend(frameon=False, loc="upper right", fontsize=8)
    axes[1].legend(frameon=False, loc="lower right", fontsize=8)
    save(fig, "pca_normalized_spectrum.pdf")


def pca_ap() -> None:

    data = pd.read_csv(ROOT / "evidence_13/pca_course/fold_results.csv")
    rules = [
        ("full", "No PCA"), ("cumulative_gt_95", "Cumulative >95%"),
        ("kaiser", "Kaiser"), ("broken_stick", "Broken Stick"),
        ("condition_eigen_10", "Eigenvalue condition 10"), ("elbow", "PS05 elbow"),
    ]
    fig, ax = plt.subplots(figsize=(8.0, 3.3), constrained_layout=True)
    for index, (rule, label) in enumerate(rules):
        values = data.loc[data.rule == rule, "ap"].to_numpy()
        assert len(values) == 5
        ax.scatter(values, np.full(5, index), color=PALE, s=22, zorder=2)
        ax.errorbar(
            values.mean(), index, xerr=values.std(ddof=1), fmt="o",
            color=ORANGE if rule == "full" else NAVY, capsize=3, markersize=6,
            zorder=3,
        )
    ax.set_yticks(range(len(rules)), [name for _, name in rules])
    ax.invert_yaxis()
    ax.set(xlim=(0, .31), xlabel="Failure-class average precision")
    ax.grid(axis="x", alpha=.2)
    save(fig, "pca_course_ap.pdf")


def outer_ap() -> None:

    records = pd.read_csv(DEEP / "outer_reference_oof.csv", float_precision="round_trip")
    archived = pd.read_csv(DEEP / "outer_reference_folds.csv", float_precision="round_trip")
    values = {}
    for fold in range(1, 6):
        for candidate in ("E02", "E05"):
            rows = records.loc[
                (records.outer_fold == fold) & (records.candidate_id == candidate)
            ]
            actual = average_precision_score(rows.y_true, rows.score)
            reference = archived.loc[
                (archived.outer_fold == fold) & (archived.candidate_id == candidate), "ap"
            ].iloc[0]
            assert rows.row_index.is_unique and len(rows) in (250, 251)
            assert abs(actual - reference) < 1e-12, (fold, candidate, actual, reference)
            values[fold, candidate] = actual
    folds = np.arange(1, 6)
    e02 = np.array([values[fold, "E02"] for fold in folds])
    e05 = np.array([values[fold, "E05"] for fold in folds])
    delta = e02 - e05
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.1), constrained_layout=True)
    for fold, a, b in zip(folds, e02, e05):
        axes[0].plot([a, b], [fold, fold], color="#b4bdc5", lw=1.2)
    axes[0].scatter(e02, folds, color=NAVY, label="E02", s=38, zorder=3)
    axes[0].scatter(e05, folds, color=ORANGE, label="E05", s=38, zorder=3)
    axes[0].set(xlabel="Average precision", ylabel="Outer fold", yticks=folds)
    axes[0].set_title("A  Fixed candidates", loc="left", fontweight="bold")
    axes[0].legend(frameon=False, ncol=2, loc="upper right")
    axes[1].barh(folds, delta, color=NAVY, height=.45)
    axes[1].axvline(0, color="#555555", lw=1)
    axes[1].set(xlabel="AP(E02) - AP(E05)", yticks=folds)
    axes[1].set_title("B  Paired differences", loc="left", fontweight="bold")
    for ax in axes:
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.2)
    save(fig, "outer_fixed_e02_e05_ap.pdf")


def chronological() -> None:

    data = pd.read_csv(DEEP / "temporal_windows.csv")
    fig, ax = plt.subplots(figsize=(8.0, 3.2), constrained_layout=True)
    colors = {"E02": NAVY, "E05": ORANGE, "R03": GREEN}
    offsets = {"E02": -.16, "E05": -.05, "R03": .06}
    for candidate in ("E02", "E05", "R03"):
        group = data.loc[data.candidate_id == candidate].sort_values("window")
        ax.scatter(group.window + offsets[candidate], group.ap, color=colors[candidate], label=candidate, s=55)
    reference = data.drop_duplicates("window").sort_values("window")
    prevalence = reference.validation_positive / reference.validation_rows
    ax.scatter(reference.window + .17, prevalence, facecolors="none", edgecolors="black", label="Prevalence", s=55)
    ax.set_xticks(
        reference.window,
        [f"{p}/{n} failures" for p, n in zip(reference.validation_positive, reference.validation_rows)],
    )
    ax.set(xlabel="Later development validation window", ylabel="AP / failure prevalence", ylim=(0, .15))
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False, ncol=4, loc="upper center")
    save(fig, "chronological_ap.pdf")


def evaluation_protocol() -> None:
    """Show how exploratory development results feed the nested shortlist."""

    from matplotlib.patches import FancyArrowPatch, Rectangle

    fig, ax = plt.subplots(figsize=(8.2, 3.65))
    fig.subplots_adjust(left=.01, right=.99, top=.99, bottom=.01)
    ax.set(xlim=(0, 12), ylim=(0, 6))
    ax.axis("off")

    def box(x, y, width, title, detail, color=NAVY):
        ax.add_patch(Rectangle((x, y), width, .84, facecolor="white",
                               edgecolor=color, lw=1))
        ax.text(x + width / 2, y + .55, title, ha="center", va="center",
                color=color, fontweight="bold")
        ax.text(x + width / 2, y + .24, detail, ha="center", va="center",
                fontsize=9)

    def arrow(start, end, color=NAVY, dashed=False):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>",
                                    mutation_scale=11, color=color, lw=1.1,
                                    linestyle="--" if dashed else "-"))

    box(3.75, 5.13, 4.5, "Original SECOM dataset", "1,567 units · saved stratified split")
    box(.2, 4.03, 7.8, "Development partition", "1,253 units · 83 failures")
    box(8.45, 4.03, 3.35, "Reserved holdout", "314 units · unscored", "#505050")
    arrow((4.1, 5.13), (4.1, 4.87))
    arrow((8.25, 5.48), (10.1, 4.87), "#505050")

    box(.2, 2.8, 3.35, "Exploratory CV", "5 stratified folds")
    box(4.25, 2.8, 3.75, "Restricted shortlist", "5 candidate workflows", ORANGE)
    arrow((1.87, 4.03), (1.87, 3.64))
    arrow((3.55, 3.22), (4.25, 3.22), ORANGE, dashed=True)
    ax.text(1.87, 2.52, "Output: fixed workflow scores",
            ha="center", va="center", fontsize=9, color=NAVY)

    box(.2, 1.38, 3.35, "5 outer folds", "Development rows only")
    box(4.25, 1.38, 3.75, "3 inner folds per outer fold", "Select by mean AP on outer training")
    box(8.45, 1.38, 3.35, "Outer validation", "Refit on outer training, then score")
    arrow((6.12, 2.8), (6.12, 2.22), ORANGE)
    arrow((3.55, 1.8), (4.25, 1.8))
    arrow((8.0, 1.8), (8.45, 1.8))
    ax.plot([.42, .04, .04], [4.03, 3.78, 1.80], color=NAVY, lw=1.1)
    arrow((.04, 1.80), (.2, 1.80))
    box(4.25, .08, 7.55, "Nested evaluation outputs",
        "Mean outer AP · pooled OOF AP · review-budget and threshold results")
    arrow((10.12, 1.38), (10.12, .92))
    save(fig, "evaluation_protocol.pdf")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 10.5})
    OUT.mkdir(parents=True, exist_ok=True)
    eda()
    spectrum()
    pca_ap()
    outer_ap()
    chronological()
    evaluation_protocol()
