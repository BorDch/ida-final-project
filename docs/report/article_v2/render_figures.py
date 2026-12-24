"""Build the article figures and supplementary tables from archived evidence."""

import argparse
import json
import math
from pathlib import Path
import runpy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEEP = ROOT / "portable_evidence/results/experiments/deep_validation_001"
BATCH = DEEP.parent / "batch_002"
FIGURES = HERE / "figures"
BLUE = "#215579"
ORANGE = "#a24718"
GRAY = "#3e4650"
LIGHT = "#e3e8ed"
MISSINGNESS_BINS = (
    (0, "Complete"),
    (.001, "(0, 0.1%]"),
    (.005, "(0.1%, 0.5%]"),
    (.01, "(0.5%, 1%]"),
    (.05, "(1%, 5%]"),
    (.20, "(5%, 20%]"),
    (.50, "(20%, 50%]"),
    (1, ">50%"),
)
F12 = "F12_logistic_l2_c1"
E02 = "E02_extra_trees_200_leaf2"
METHODS = {
    "median": "Median",
    "median_indicators": "Median + indicators",
    "sklearn_knn5_scaled": "Independent scaled KNN5",
    "igor_donor_sparse_knn_median": "Donor-assisted sparse KNN",
}
RULES = {
    "full": "No PCA",
    "kaiser": "Kaiser",
    "broken_stick": "Broken Stick",
    "condition_eigen_10": "Eigenvalue condition 10",
    "elbow": "PS05 elbow",
    "cumulative_gt_95": "Cumulative variance >95%",
}


def read(path: Path) -> pd.DataFrame:
    """Preserve score ordering, including close floating-point neighbors."""

    return pd.read_csv(path, float_precision="round_trip")


def save(fig: plt.Figure, filename: str) -> None:

    fig.savefig(FIGURES / filename, bbox_inches="tight",
                metadata={"Creator": "SECOM article evidence renderer"})
    plt.close(fig)


def imputation_records() -> pd.DataFrame:
    """Match every supplement and plot value to saved exact predictions."""

    folders = (
        ROOT / "evidence_12/imputation/median_variants",
        ROOT / "evidence_12/imputation/independent_knn5",
        ROOT / "evidence_16/igor",
    )
    frames = []
    for folder in folders:
        metrics = read(folder / "fold_metrics.csv")
        pred = read(folder / "predictions.csv")
        groups = pred.groupby(["classifier", "variant", "fold"])
        for row in metrics.itertuples():
            fold = groups.get_group((row.classifier, row.variant, row.fold))
            scores = fold.score_hex.map(float.fromhex)
            assert abs(average_precision_score(fold.y_true, scores) - row.ap) < 1e-12
        frames.append(metrics)
    return pd.concat(frames, ignore_index=True)


def draw_fold_summary(ax, records, labels, reference_color=GRAY) -> None:
    """Show all five fold values, the mean, and the sample SD."""

    for index, values in enumerate(records):
        assert len(values) == 5
        color = reference_color if index == 0 else BLUE
        ax.scatter(values, index + np.linspace(-.14, .14, 5), s=23,
                   facecolors="white", edgecolors=color, linewidth=.8, zorder=3)
        ax.errorbar(values.mean(), index, xerr=values.std(ddof=1),
                    fmt="D", color=color, markersize=4.8, capsize=3, zorder=4)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - .55, -.55)
    ax.set_xlim(0, .33)
    ax.set_xlabel("Failure-class AP")
    ax.grid(axis="x", color=LIGHT, lw=.8)
    ax.set_axisbelow(True)


def imputation_figure(data: pd.DataFrame) -> None:

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.75), sharex=True,
                             constrained_layout=True)
    for ax, classifier, title in zip(axes, (F12, E02),
                                     ("A  Logistic regression", "B  ExtraTrees")):
        values = [data.loc[data.classifier.eq(classifier) & data.variant.eq(method)]
                  .sort_values("fold").ap.to_numpy() for method in METHODS]
        draw_fold_summary(ax, values, list(METHODS.values()))
        ax.set_title(title, loc="left", fontweight="bold")
    axes[1].tick_params(axis="y", labelleft=False)
    save(fig, "imputation_ap.pdf")


def pca_figure(data: pd.DataFrame) -> None:

    labels, values = [], []
    for key, label in RULES.items():
        rows = data[data.rule.eq(key)].sort_values("fold")
        low, high = int(rows.dimension.min()), int(rows.dimension.max())
        count = str(low) if low == high else f"{low}–{high}"
        unit = "features" if key == "full" else "PC" if high == 1 else "PCs"
        labels.append(f"{label}  ({count} {unit})")
        values.append(rows.ap.to_numpy())
    fig, ax = plt.subplots(figsize=(7.1, 2.9), constrained_layout=True)
    draw_fold_summary(ax, values, labels)
    save(fig, "pca_course_ap.pdf")


def model_figures() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Plot the same two configurations separately within each validation design."""

    exploratory = read(BATCH / "fold_results.csv").pivot(
        index="fold", columns="candidate_id", values="average_precision"
    )[["E02", "E05"]]
    fixed = read(DEEP / "outer_reference_folds.csv").pivot(
        index="outer_fold", columns="candidate_id", values="ap"
    )[["E02", "E05"]]
    scores = read(DEEP / "outer_reference_oof.csv")
    for fold, row in fixed.iterrows():
        for candidate, reference in row.items():
            part = scores.loc[scores.outer_fold.eq(fold) & scores.candidate_id.eq(candidate)]
            assert part.row_index.is_unique
            assert abs(average_precision_score(part.y_true, part.score) - reference) < 1e-12

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.75), sharex=True,
                             constrained_layout=True)
    for ax, values, title in zip(
        axes, (exploratory, fixed), ("A  Exploratory CV", "B  Fixed outer-fold diagnostic")
    ):
        for fold, row in values.iterrows():
            ax.plot(row.to_numpy(), [fold - .14, fold + .14], color="#9ca7b1", lw=1.2, zorder=2)
        ax.scatter(values.E02, values.index - .14, color=BLUE, marker="o", s=30,
                   label="200 trees (E02)", zorder=3)
        ax.scatter(values.E05, values.index + .14, facecolors="white", edgecolors=ORANGE,
                   marker="s", s=33, label="500 trees (E05)", zorder=4)
        ax.set(xlim=(.13, .31), ylim=(5.55, .45), yticks=list(values.index),
               xlabel="Failure-class AP", ylabel="Validation fold")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(axis="x", color=LIGHT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False)
    save(fig, "model_comparison.pdf")
    return exploratory, fixed


def budget_figure() -> list[tuple[str, int, int, float, float]]:
    """Apply the recorded ceiling and deterministic tie-breaking rule within folds."""

    data = read(DEEP / "nested_oof.csv")
    ranked = data.sort_values(["score", "row_index"], ascending=[False, True])
    assert len(data) == 1253 and data.row_index.is_unique and data.y_true.sum() == 83
    rows = []
    for percent in (5, 10, 20):
        totals = []
        for _, fold in ranked.groupby("outer_fold"):
            reviewed = math.ceil(len(fold) * percent / 100)
            failures = int(fold.head(reviewed).y_true.sum())
            totals.append((reviewed, failures, failures / reviewed,
                           failures / fold.y_true.sum()))
        k, tp, _, _ = np.sum(totals, axis=0)
        precision, recall = np.mean(totals, axis=0)[2:]
        rows.append((str(percent), int(k), int(tp), precision, recall))
    assert [(k, tp) for _, k, tp, _, _ in rows] == [(65, 14), (128, 21), (253, 37)]

    fig, ax = plt.subplots(figsize=(6.65, 2.65), constrained_layout=True)
    for i, (_, k, tp, _, _) in enumerate(rows):
        ax.barh(i, tp, color=BLUE, height=.49, label="Failures found" if i == 0 else None)
        ax.barh(i, k - tp, left=tp, color=LIGHT, edgecolor=GRAY, linewidth=.6,
                height=.49, label="Passing units reviewed" if i == 0 else None)
        ax.text(tp / 2, i, str(tp), color="white", ha="center", va="center")
        ax.text(tp + (k - tp) / 2, i, str(k - tp), color=GRAY, ha="center", va="center")
        ax.text(k + 5, i, f"{k} total", color=GRAY, va="center")
    ax.set(yticks=[0, 1, 2], yticklabels=[f"Top {r[0]}%" for r in rows],
           ylim=(2.55, -.55), xlim=(0, 295), xlabel="Units reviewed")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.02), frameon=False, ncol=2)
    save(fig, "inspection_budget.pdf")
    return rows


def existing_figures(raw_dir: Path) -> None:
    """Reuse the verified descriptive grouping, protocol and spectrum renderer."""

    previous = runpy.run_path(str(HERE.parent / "latex_iteration19/render_figures.py"))
    namespace = previous["eda"].__globals__
    load_verified = namespace["load_verified_data"]

    def load_raw(_path: Path, manifest: Path):
        return load_verified(raw_dir, manifest)

    namespace["load_verified_data"] = load_raw
    namespace["OUT"] = FIGURES
    previous["eda"](missingness_bins=MISSINGNESS_BINS)
    for name in ("evaluation_protocol", "spectrum", "chronological"):
        previous[name]()


def cell_rows(name: str, rows: list[list[str]]) -> None:

    content = "\n".join(" & ".join(row) + r"\\" for row in rows)
    (HERE / "tables" / name).write_text(content + "\n" + r"\bottomrule" + "\n", encoding="utf-8")


def fmt(values) -> list[str]:

    return [f"{value:.4f}" for value in values]


def supplementary_tables(impute, pca, exploratory, fixed, budgets) -> None:
    """Render compact fold tables directly from the inputs used in the figures."""

    imputation_labels = {
        "sklearn_knn5_scaled": "Scaled KNN5",
        "igor_donor_sparse_knn_median": "Donor-assisted KNN5",
    }
    rows = []
    for classifier, label in ((F12, "Logistic"), (E02, "ExtraTrees")):
        baseline = impute.loc[impute.classifier.eq(classifier) & impute.variant.eq("median")]
        baseline = baseline.set_index("fold").ap
        for index, (method, title) in enumerate(METHODS.items()):
            group = impute.loc[impute.classifier.eq(classifier) & impute.variant.eq(method)]
            group = group.set_index("fold").sort_index()
            summary = [group.ap.mean(), group.ap.std(ddof=1), group.roc_auc.mean(),
                       (group.ap - baseline).mean()]
            rows.append([label if index == 0 else "", imputation_labels.get(method, title), *fmt(group.ap), *fmt(summary)])
    cell_rows("imputation.tex", rows)

    rows = []
    for rule, label in RULES.items():
        if rule == "cumulative_gt_95":
            label = "Cumulative >95%"
        group = pca[pca.rule.eq(rule)].sort_values("fold")
        rows.append([label.replace(">", r"$>$").replace("%", r"\%"),
                     "/".join(map(str, group.dimension)), *fmt(group.ap),
                     *fmt([group.ap.mean(), group.ap.std(ddof=1)])])
    cell_rows("pca.tex", rows)

    nested = json.loads((DEEP / "nested_folds.json").read_text())
    rows = []
    for fold, row in enumerate(nested, 1):
        assert row["outer_fold"] == fold
        a, b = exploratory.loc[fold], fixed.loc[fold]
        rows.append([str(fold), *fmt(a), *fmt(b), f"{b.E02 - b.E05:+.6f}",
                     row["selected"], f'{row["metrics"]["ap"]:.4f}'])
    cell_rows("classifier_folds.tex", rows)
    cell_rows("budget.tex", [[f"{q}\\%", str(k), str(tp), str(k-tp), str(83-tp), *fmt([p,r])]
                            for q,k,tp,p,r in budgets])

    time = read(DEEP / "temporal_windows.csv")
    rows = []
    for window, group in time.groupby("window"):
        match = group.set_index("candidate_id")
        sample = group.iloc[0]
        rows.append([str(window), str(sample.train_rows),
                     f"{sample.validation_positive}/{sample.validation_rows}",
                     *fmt([sample.validation_positive / sample.validation_rows,
                           *match.loc[["E02","E05","R03"], "ap"]])])
    cell_rows("chronology.tex", rows)


def main() -> None:

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 10.5, "pdf.fonttype": 42, "axes.spines.top": False,
        "axes.spines.right": False, "savefig.facecolor": "white",
    })
    FIGURES.mkdir(exist_ok=True)
    (HERE / "tables").mkdir(exist_ok=True)
    impute = imputation_records()
    pca = read(ROOT / "evidence_13/pca_course/fold_results.csv")
    imputation_figure(impute)
    pca_figure(pca)
    exploratory, fixed = model_figures()
    budgets = budget_figure()
    existing_figures(args.raw_dir)
    supplementary_tables(impute, pca, exploratory, fixed, budgets)
    print("Generated six main figures, two supplementary figures and five tables.")


if __name__ == "__main__":
    main()
