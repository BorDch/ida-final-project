"""Serialize baseline tables and the development-only summary."""

import json
from pathlib import Path

import pandas as pd

from .evaluation import SEED
from .visualization import plot_oof_curves


def write_results(
    folds: pd.DataFrame,
    summary: pd.DataFrame,
    oof: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Write the original CSV, JSON, Markdown, and PNG artifact set."""

    output_dir.mkdir(parents=True, exist_ok=True)

    folds.to_csv(output_dir / "cv_folds.csv", index=False, float_format="%.10f")
    summary.to_csv(output_dir / "cv_summary.csv", index=False, float_format="%.10f")
    oof.to_csv(output_dir / "oof_probabilities.csv", index=False, float_format="%.10f")

    results = {
        "design": {
            "seed": SEED,
            "development_fraction": 0.8,
            "folds": 5,
            "primary_metric": "average_precision",
            "test_evaluated": False,
        },
        "folds": folds.astype(object).where(pd.notna(folds), None).to_dict(orient="records"),
        "summary": summary.to_dict(orient="records"),
    }
    (output_dir / "cv_results.json").write_text(json.dumps(results, indent=2) + "\n")

    lines = [
        "# Initial SECOM development CV",
        "",
        "Five stratified folds on the development split only. Values are mean ± sample SD. "
        "Average precision uses `average_precision_score`.",
        "",
        "| Model | AP | ROC-AUC | Balanced accuracy |",
        "|---|---:|---:|---:|",
    ]

    for row in summary.itertuples(index=False):
        lines.append(
            f"| {row.model} | "
            f"{row.average_precision_mean:.4f} ± {row.average_precision_std:.4f} | "
            f"{row.roc_auc_mean:.4f} ± {row.roc_auc_std:.4f} | "
            f"{row.balanced_accuracy_mean:.4f} ± {row.balanced_accuracy_std:.4f} |"
        )

    lines += [
        "",
        "The 20% test split was not used for fitting, selection, or scoring. "
        "This is an initial baseline, not a final model comparison.",
        "",
        "## Threshold 0.5 diagnostics",
        "",
        "| Model | Predicted positives (all folds) | Selected source indices by fold |",
        "|---|---:|---|",
    ]

    for name, group in folds.groupby("model", sort=True):
        count = int(group["tp"].sum() + group["fp"].sum())
        indices = ", ".join(str(int(i)) for i in group["selected_feature_index"].dropna()) or "—"
        lines.append(f"| {name} | {count} / {len(oof[oof['model'] == name])} | {indices} |")

    lines += [
        "",
        "Selected feature indices are zero-based positions in the original 590-column "
        "sensor matrix. ROC and PR curves pool out-of-fold development predictions for "
        "visualization; their pooled areas can differ from the reported mean fold scores. "
        "In particular, the dummy model's pooled curve is affected by slightly different "
        "failure prevalence and prior probabilities across folds.",
        "",
    ]

    single = folds.loc[folds["model"] == "single_attribute_logistic", "selected_feature_index"]
    counts = single.value_counts().sort_index()

    lines += [
        "## Single-attribute selection stability",
        "",
        ", ".join(
            f"sensor_{int(index):03d}: {int(count)} / 5 folds"
            for index, count in counts.items()
        ),
        "",
    ]
    (output_dir / "summary.md").write_text("\n".join(lines))

    plot_oof_curves(oof, output_dir)
