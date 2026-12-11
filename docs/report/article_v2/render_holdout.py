"""Render final holdout tables and curves from saved evaluation outputs."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RECORDS = ROOT / "docs/final_evaluation"

frozen = json.loads((RECORDS / "frozen_e02.json").read_text())
result = json.loads((RECORDS / "holdout_aggregate.json").read_text())
curves_path = ROOT / "results/experiments/final_e02_holdout_once/curves.json"
curves = json.loads(curves_path.read_text())
development = frozen["development_fixed_outer"]

rows = [
    ("Exploratory stratified CV", "Mean of five folds", .2223, .7350),
    ("Fixed outer development CV", "Mean of five folds", development["mean_fold_ap"],
     development["mean_fold_roc_auc"]),
    ("Fixed outer development CV", "Pooled OOF", development["pooled_oof_ap"],
     development["pooled_oof_roc_auc"]),
    ("Reserved holdout", "Single fitted model", result["ap"], result["roc_auc"]),
]
tex = [r'\newcommand{\FinalAP}{' + f'{result["ap"]:.4f}' + '}',
       r'\newcommand{\FinalAUC}{' + f'{result["roc_auc"]:.4f}' + '}',
       r'\newcommand{\FinalPrevalence}{' + f'{result["prevalence"]:.4f}' + '}',
       r'\newcommand{\FinalLift}{' + f'{result["ap_over_prevalence"]:.2f}' + '}']
(HERE / "tables/holdout_values.tex").write_text("\n".join(tex) + "\n")
(HERE / "tables/holdout_comparison.tex").write_text("".join(
    rf"{protocol} & {aggregation} & {ap:.4f} & {auc:.4f}\\" + "\n"
    for protocol, aggregation, ap, auc in rows) + "\\bottomrule\n")
(HERE / "tables/holdout_budgets.tex").write_text("".join(
    rf"{b['percent']}\% & {b['reviewed']} & {b['found']} & {b['passes_reviewed']} & {b['missed']}"
    rf" & {b['precision']:.4f} & {b['recall']:.4f} & {b['expected_random']:.2f}\\" + "\n"
    for b in result["budgets"]) + "\\bottomrule\n")
policies = [(label, result["thresholds"][key]) for label, key in
            [("Default", "default"), ("Development OOF", "development_oof")]]
(HERE / "tables/holdout_confusion.tex").write_text("".join(
    rf"{label} & {m['tn']} & {m['fp']} & {m['fn']} & {m['tp']}\\" + "\n"
    for label, m in policies) + "\\bottomrule\n")
(HERE / "tables/holdout_thresholds.tex").write_text("".join(
    rf"{label} & {m['precision']:.4f} & {m['recall']:.4f} & {m['specificity']:.4f}"
    rf" & {m['f1']:.4f} & {m['balanced_accuracy']:.4f}\\" + "\n"
    for label, m in policies) + "\\bottomrule\n")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(5.9, 2.95), layout="constrained")
ax.step(curves["recall"], curves["precision"], where="post", color="#215579",
        label=f"Frozen E02 (AP {result['ap']:.3f})")
ax.axhline(result["prevalence"], color="#a24718", ls="--",
           label=f"Holdout prevalence ({result['prevalence']:.3f})")
ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall of failures", ylabel="Precision")
ax.grid(alpha=.2)
ax.legend(loc="upper right", frameon=False)
fig.savefig(HERE / "figures/holdout_pr.pdf")
plt.close(fig)

fig, ax = plt.subplots(figsize=(5.9, 2.95), layout="constrained")
ax.plot(curves["false_positive_rate"], curves["true_positive_rate"], color="#215579",
        label=f"Frozen E02 (ROC-AUC {result['roc_auc']:.3f})")
ax.plot([0, 1], [0, 1], ls="--", color="#a24718", label="Chance reference")
ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False-positive rate", ylabel="True-positive rate")
ax.grid(alpha=.2)
ax.legend(loc="lower right", frameon=False)
fig.savefig(HERE / "figures/holdout_roc.pdf")
plt.close(fig)
