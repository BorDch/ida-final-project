"""Development-only ROC and precision-recall plots."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def plot_oof_curves(oof: pd.DataFrame, output_dir: Path) -> None:
    """Write the existing pooled out-of-fold ROC and PR figures."""

    # Keep plotting optional for callers that only fit or test the models.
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
            ax.set(
                xlabel="False positive rate",
                ylabel="True positive rate",
                title="Development out-of-fold ROC",
            )
        else:
            ax.axhline(oof["y_true"].mean(), color="black", linestyle="--", linewidth=1, label="prevalence")
            ax.set(
                xlabel="Recall",
                ylabel="Precision",
                title="Development out-of-fold precision–recall",
            )

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7, loc="best")

        fig.tight_layout()
        fig.savefig(output_dir / f"{kind}_oof.png", dpi=160)
        plt.close(fig)
