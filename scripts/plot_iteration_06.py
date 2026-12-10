"""Render report figures from saved metrics without model fitting."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/experiments/consolidation_001"
DEEP = ROOT / "results/experiments/deep_validation_001"


def save_new(figure: plt.Figure, filename: str) -> None:
    """Protect completed figures from accidental replacement."""

    path = OUTPUT / filename
    if path.exists():
        raise FileExistsError(path)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def candidate_comparison() -> None:
    """Keep exploratory and fixed-outer contrasts in separate panels."""

    batch = pd.read_csv(ROOT / "results/experiments/batch_002/summary_results.csv")
    references = pd.read_csv(DEEP / "outer_reference_folds.csv")
    names = ["E02", "E03", "E05", "R03"]
    subset = batch.set_index("candidate_id").loc[names]
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), constrained_layout=True)
    positions = np.arange(len(names))
    axes[0].barh(positions, subset.average_precision_mean,
                 color="#55799a", alpha=0.85)
    axes[0].errorbar(subset.average_precision_mean, positions,
                     xerr=subset.average_precision_sample_sd,
                     fmt="none", ecolor="#202b36", capsize=3)
    axes[0].set_yticks(positions, names)
    axes[0].invert_yaxis()
    axes[0].set(xlabel="Mean fold AP ± sample SD",
                title="Exploratory seed-42 CV")
    axes[0].set_xlim(0, 0.35)
    axes[0].grid(axis="x", alpha=0.18)
    axes[0].set_axisbelow(True)

    paired = references[references.candidate_id.isin(["E02", "E05"])].pivot(
        index="outer_fold", columns="candidate_id", values="ap"
    )
    for number, row in paired.iterrows():
        axes[1].plot([0, 1], [row.E02, row.E05], color="#98a2ad", zorder=1)
    axes[1].scatter(np.zeros(len(paired)), paired.E02, color="#1b627f",
                    label="E02", s=42, zorder=2)
    axes[1].scatter(np.ones(len(paired)), paired.E05, color="#a45b3d",
                    label="E05", s=42, zorder=2)
    axes[1].set_xticks([0, 1], ["E02", "E05"])
    axes[1].set_xlim(-0.2, 1.28)
    axes[1].set_ylim(0.12, 0.33)
    axes[1].set(ylabel="Outer-fold AP", title="Fixed candidate paired diagnostics")
    axes[1].grid(axis="y", alpha=0.18)
    axes[1].set_axisbelow(True)
    axes[1].text(0.02, 0.02, "Five paired outer folds", transform=axes[1].transAxes,
                 fontsize=8, color="#4c5661")
    save_new(figure, "figure_candidate_evidence_v2.png")


def temporal_comparison() -> None:
    """Show chronological AP alongside the prevalence reference and counts."""

    windows = pd.read_csv(DEEP / "temporal_windows.csv")
    figure, axis = plt.subplots(figsize=(7.6, 4.6), constrained_layout=True)
    colors = {"E02": "#1b627f", "E05": "#a45b3d", "R03": "#517d43"}
    for name in ("E02", "E05", "R03"):
        subset = windows[windows.candidate_id == name].sort_values("window")
        axis.plot(subset.window, subset.ap, marker="o", linewidth=2,
                  color=colors[name], label=name)
    base = windows[windows.candidate_id == "E02"].sort_values("window")
    prevalence = base.validation_positive / base.validation_rows
    axis.plot(base.window, prevalence, linestyle="--", color="#555555",
              marker="s", label="Failure prevalence")
    for row in base.itertuples():
        axis.annotate(f"{row.validation_positive} failures / {row.validation_rows}",
                      (row.window, 0.145), ha="center", fontsize=8)
    axis.set_xticks([1, 2, 3], ["Sep 19–25", "Sep 25–Oct 2", "Oct 2–17"])
    axis.set(xlabel="Later validation period in 2008", ylabel="Average precision",
             ylim=(0, 0.158), title="Chronological development-only sensitivity")
    axis.grid(axis="y", alpha=0.2)
    axis.legend(loc="lower right", fontsize=8, ncol=2)
    save_new(figure, "figure_temporal_sensitivity_v2.png")


def main() -> None:
    """Create two separate, clearly labeled scientific figures."""

    candidate_comparison()
    temporal_comparison()


if __name__ == "__main__":
    main()
