"""Build no-clobber scientific tables, figures, and Batch 002 reports."""

import argparse
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit_batch_002 import audit, current_events
from secom_baselines.batch2_engine import sha256_file


def save_text(path: Path, content: str) -> None:
    """Write a new report artifact without replacing an earlier file."""

    with path.open("x") as destination:
        destination.write(content)


def collect(batch_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read all statuses and complete run records from the frozen manifest."""

    manifest = json.loads((batch_dir / "candidate_manifest.json").read_text())
    events = current_events(batch_dir / "events")
    attempts = []
    summaries = []
    folds = []
    oof = []

    for entry in manifest["candidates"]:
        candidate_id = entry["candidate_id"]
        event = events.get(candidate_id)
        status = event["status"] if event else "planned"
        candidate = entry["config"]["candidate"]
        attempts.append({"candidate_id": candidate_id, "experiment_id": entry["experiment_id"],
                         "family": candidate["family"], "status": status,
                         "reason": event["reason"] if event else None,
                         "run_dir": event["run_dir"] if event else None,
                         "source": candidate["source"], "optional": candidate["optional"]})
        if status != "completed":
            continue

        run_dir = Path(event["run_dir"])
        summary = json.loads((run_dir / "summary.json").read_text())
        run = json.loads((run_dir / "run.json").read_text())
        row = {"candidate_id": candidate_id, "experiment_id": entry["experiment_id"],
               "family": candidate["family"], "model": candidate["model"],
               "source": candidate["source"], "optional": candidate["optional"],
               "anchor": candidate["anchor"],
               "config": json.dumps(candidate, sort_keys=True),
               "elapsed_seconds": run["elapsed_seconds"],
               "warning_count": len(run["warnings"])}
        for name, statistics in summary["metrics"].items():
            row[f"{name}_mean"] = statistics["mean"]
            row[f"{name}_sample_sd"] = statistics["sample_sd"]
        row.update(summary["confusion"])
        row["positive_calls"] = row["tp"] + row["fp"]
        summaries.append(row)
        folds.append(pd.read_csv(run_dir / "folds.csv", float_precision="round_trip"))
        oof.append(pd.read_csv(run_dir / "oof.csv", float_precision="round_trip"))

    return (pd.DataFrame(attempts), pd.DataFrame(summaries),
            pd.concat(folds, ignore_index=True) if folds else pd.DataFrame(),
            pd.concat(oof, ignore_index=True) if oof else pd.DataFrame())


def paired_differences(summary: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    """Pair fold AP only with a candidate's preregistered anchor."""

    available = set(summary.candidate_id)
    rows = []
    for candidate in summary.itertuples():
        if candidate.anchor not in available or candidate.anchor == candidate.candidate_id:
            continue
        left = folds.loc[folds.candidate_id == candidate.candidate_id].set_index("fold")
        right = folds.loc[folds.candidate_id == candidate.anchor].set_index("fold")
        if set(left.index) != set(right.index):
            raise ValueError(f"Cannot pair {candidate.candidate_id} with {candidate.anchor}")
        for fold in sorted(left.index):
            rows.append({"candidate_id": candidate.candidate_id,
                         "anchor_id": candidate.anchor, "fold": fold,
                         "candidate_ap": left.loc[fold, "average_precision"],
                         "anchor_ap": right.loc[fold, "average_precision"],
                         "paired_difference": left.loc[fold, "average_precision"]
                         - right.loc[fold, "average_precision"]})
    return pd.DataFrame(rows)


def matched_tree_pairs(folds: pd.DataFrame) -> pd.DataFrame:
    """Compare preregistered ET/RF pairs with all listed settings matched."""

    pair_ids = (("E02", "R02"), ("E03", "R04"), ("E04", "R05"),
                ("E05", "R03"), ("E06", "R06"), ("E07", "R07"),
                ("E08", "R08"))
    rows = []
    for et_id, rf_id in pair_ids:
        et = folds.loc[folds.candidate_id == et_id].set_index("fold")
        rf = folds.loc[folds.candidate_id == rf_id].set_index("fold")
        if len(et) != 5 or len(rf) != 5 or set(et.index) != set(rf.index):
            raise ValueError(f"Matched tree pair incomplete: {et_id}/{rf_id}")
        for fold in sorted(et.index):
            rows.append({"extra_trees_id": et_id, "random_forest_id": rf_id,
                         "fold": fold, "extra_trees_ap": et.loc[fold, "average_precision"],
                         "random_forest_ap": rf.loc[fold, "average_precision"],
                         "paired_difference": et.loc[fold, "average_precision"]
                         - rf.loc[fold, "average_precision"]})
    return pd.DataFrame(rows)


def feature_stability(folds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Count original sensor selections and summarize overlap by candidate."""

    rows = []
    overlaps = []
    feature_folds = folds.loc[folds.candidate_id.str.startswith("F")]
    for candidate_id, group in feature_folds.groupby("candidate_id"):
        selections = []
        for record in group.itertuples():
            if not isinstance(record.selected_feature_ids, str):
                continue
            ids = json.loads(record.selected_feature_ids)
            if ids is None:
                continue
            selected = set(ids)
            selections.append(selected)
            rows.extend({"candidate_id": candidate_id, "fold": record.fold,
                         "sensor_index": index} for index in sorted(selected))
        if selections:
            overlaps.append({"candidate_id": candidate_id,
                             "selected_min": min(map(len, selections)),
                             "selected_max": max(map(len, selections)),
                             "intersection": len(set.intersection(*selections)),
                             "union": len(set.union(*selections)),
                             "sensor_103_folds": sum(103 in selected for selected in selections)})
    return pd.DataFrame(rows), pd.DataFrame(overlaps)


def figures(output_dir: Path, summary: pd.DataFrame,
            selection: pd.DataFrame) -> None:
    """Render AP, selection stability, and fold-aggregated top-k comparisons."""

    figures_dir = output_dir / "figures"
    figures_dir.mkdir(exist_ok=False)
    ordered = summary.sort_values("average_precision_mean")
    fig, ax = plt.subplots(figsize=(10, max(9, len(ordered) * 0.28)))
    ax.barh(ordered.candidate_id, ordered.average_precision_mean,
            xerr=ordered.average_precision_sample_sd, color="#386c98")
    ax.set(xlabel="Mean fold AP ± sample SD", title="Batch 002 exploratory development CV")
    fig.tight_layout()
    fig.savefig(figures_dir / "ap_comparison.png", dpi=160)
    plt.close(fig)

    selected = summary.sort_values("average_precision_mean", ascending=False).head(8)
    fractions = np.array([5, 10, 20])
    for metric in ("recall", "precision"):
        fig, ax = plt.subplots(figsize=(8, 5))
        for row in selected.itertuples():
            means = [getattr(row, f"{metric}_at_top_{fraction:02d}_mean")
                     for fraction in fractions]
            deviations = [getattr(row, f"{metric}_at_top_{fraction:02d}_sample_sd")
                          for fraction in fractions]
            ax.errorbar(fractions, means, yerr=deviations, marker="o", label=row.candidate_id)
        ax.set(xlabel="Inspected fraction of each validation fold (%)",
               ylabel=f"{metric.title()}@Top fraction",
               title=f"Fold-level top-k {metric}; post-hoc display of top AP candidates",
               xticks=fractions, ylim=(0, 1))
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(figures_dir / f"top_k_{metric}.png", dpi=160)
        plt.close(fig)

    if not selection.empty:
        counts = selection.groupby(["candidate_id", "sensor_index"]).size().unstack(fill_value=0)
        popular = counts.sum(axis=0).sort_values(ascending=False).head(20).index
        matrix = counts.loc[sorted(counts.index), popular]
        fig, ax = plt.subplots(figsize=(11, max(4, len(matrix) * 0.42)))
        image = ax.imshow(matrix.to_numpy(), aspect="auto", vmin=0, vmax=5, cmap="Blues")
        ax.set(xticks=range(len(popular)), xticklabels=[str(index) for index in popular],
               yticks=range(len(matrix)), yticklabels=matrix.index,
               xlabel="Original sensor index", title="Selection frequency across five folds")
        ax.tick_params(axis="x", labelrotation=60)
        fig.colorbar(image, ax=ax, label="Folds selected")
        fig.tight_layout()
        fig.savefig(figures_dir / "feature_stability.png", dpi=160)
        plt.close(fig)


def report_text(
    attempts: pd.DataFrame, summary: pd.DataFrame, folds: pd.DataFrame,
    pairs: pd.DataFrame, tree_pairs: pd.DataFrame,
    overlaps: pd.DataFrame, audit_result: dict,
    protocol_link: str,
) -> str:
    """State all results and limits without turning screening into confirmation."""

    status_counts = attempts.status.value_counts().to_dict()
    lines = ["# SECOM Experimental Batch 002 — exploratory report", "",
             f"This report uses the frozen [Batch 002 protocol]({protocol_link})",
             "and the saved five development folds. The held-out set was not scored.", "",
             f"Status: {status_counts.get('completed', 0)} completed, "
             f"{status_counts.get('failed', 0)} failed, {status_counts.get('skipped', 0)} skipped, "
             f"{status_counts.get('planned', 0)} still planned, out of {len(attempts)} registered IDs.",
             f"Independent artifact audit problems: {len(audit_result['problems'])}.",
             "AP is `average_precision_score`; table values are mean ± sample SD of five folds,",
             "not pooled OOF metrics or confidence intervals. Scores are exploratory.", "",
             "## Complete ranked comparison", "",
             "| ID | Family | AP mean ± SD | ROC-AUC | BA | MCC | Calls | TP/FP | Recall@5/10/20% | Time s |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summary.sort_values("average_precision_mean", ascending=False).itertuples():
        lines.append(
            f"| {row.candidate_id} | {row.family} | {row.average_precision_mean:.4f} ± "
            f"{row.average_precision_sample_sd:.4f} | {row.roc_auc_mean:.4f} | "
            f"{row.balanced_accuracy_mean:.4f} | {row.mcc_mean:.4f} | "
            f"{row.positive_calls} | {row.tp}/{row.fp} | "
            f"{row.recall_at_top_05_mean:.3f}/{row.recall_at_top_10_mean:.3f}/"
            f"{row.recall_at_top_20_mean:.3f} | {row.elapsed_seconds:.1f} |"
        )

    by_id = summary.set_index("candidate_id")
    top = summary.sort_values("average_precision_mean", ascending=False).iloc[0]
    top_anchor = by_id.loc["E02"]
    et_pair = pairs.loc[pairs.candidate_id == "E05"].paired_difference
    rf_pair = pairs.loc[pairs.candidate_id == "R03"].paired_difference
    lines.extend([
        "", "## Main exploratory observations", "",
        f"- {top.candidate_id} has the largest mean fold AP ({top.average_precision_mean:.4f} ± "
        f"{top.average_precision_sample_sd:.4f}); its E02 reference is "
        f"{top_anchor.average_precision_mean:.4f} ± {top_anchor.average_precision_sample_sd:.4f}. "
        f"The E05–E02 paired mean is {et_pair.mean():+.4f} AP with sample SD "
        f"{et_pair.std(ddof=1):.4f}; E05 is higher in {int((et_pair > 0).sum())}/5 folds. "
        f"E05 made {int(top.positive_calls)} default-threshold positive calls, while "
        f"its mean Recall@Top 10% is {top.recall_at_top_10_mean:.3f}. Ranking quality "
        "and default-threshold detection are distinct.",
        f"- R03 (500 trees) versus R02 (200 trees) has paired mean ΔAP "
        f"{rf_pair.mean():+.4f} with sample SD {rf_pair.std(ddof=1):.4f}. "
        "The paired fold table below shows mixed signs, so this is a screening lead.",
        "- Native NaN effects are mixed and small on these matched arms: "
        + ", ".join(
            f"{candidate_id}–{anchor_id} {pairs.loc[pairs.candidate_id == candidate_id, 'paired_difference'].mean():+.4f} AP"
            for candidate_id, anchor_id in (("N02", "N01"), ("N04", "N03"), ("N06", "N05"))
        ) + ".",
        "- No tested supervised selector improved mean AP over its unchanged LR or ET "
        "reference. Selected sensor sets vary across folds; sensor 103 frequency is "
        "reported below without a causal interpretation.",
        "- I01 (unweighted logistic) differs from weighted F12 by a small paired mean "
        "AP increase, but its default-threshold positive-call pattern also changes. "
        "The six resampling and balanced-ensemble interventions were unavailable, so "
        "this batch does not compare them empirically.",
    ])

    lines.extend(["", "Full precision, recall, all top-k means and sample SDs, confusion counts,",
                  "and complete configurations are in `summary_results.csv` and",
                  "`candidate_manifest.json`. Default decisions use estimator `.predict`.",
                  "Top-k uses `ceil(q*n_fold)` and score-descending, row-ID-ascending ties.",
                  "See `figures/` for AP, top-k recall/precision, and feature stability.", "",
                  "## Prespecified paired fold comparisons", "",
                  "| Candidate | Anchor | Paired mean ΔAP | Sample SD | Fold differences |",
                  "|---|---|---:|---:|---|"])
    priorities = ("E03", "E05", "E08", "R02", "R03", "H02", "H08",
                  "N02", "N04", "N06", "F01", "F02", "F03", "F04", "I01")
    for candidate_id in priorities:
        group = pairs.loc[pairs.candidate_id == candidate_id].sort_values("fold")
        if group.empty:
            continue
        differences = group.paired_difference.to_numpy()
        values = ", ".join(f"{value:+.3f}" for value in differences)
        lines.append(f"| {candidate_id} | {group.anchor_id.iloc[0]} | "
                     f"{differences.mean():+.4f} | {differences.std(ddof=1):.4f} | {values} |")

    lines.extend(["", "The ET/RF comparisons below match tree count, leaf size, feature fraction,",
                  "weighting, preprocessing, and folds; they isolate ensemble family more closely.",
                  "All five fold differences are in `matched_tree_paired_ap.csv`.", "",
                  "| ExtraTrees | Random Forest | Mean paired ΔAP | Sample SD |",
                  "|---|---|---:|---:|"])
    for (et_id, rf_id), group in tree_pairs.groupby(["extra_trees_id", "random_forest_id"], sort=False):
        differences = group.paired_difference
        lines.append(f"| {et_id} | {rf_id} | {differences.mean():+.4f} | "
                     f"{differences.std(ddof=1):.4f} |")

    positives = folds.loc[folds.candidate_id == summary.candidate_id.iloc[0]]
    lines.extend(["", "Validation failures by fold: "
                  + ", ".join(str(int(value)) for value in positives.sort_values("fold").validation_positives)
                  + ". The five folds share training observations, so their differences are",
                  "descriptive rather than independent replications.", "",
                  "## Feature selection and operational ranking", ""])
    for row in overlaps.sort_values("candidate_id").itertuples():
        lines.append(f"- {row.candidate_id}: {row.selected_min}–{row.selected_max} features per fold; "
                     f"intersection {row.intersection}, union {row.union}; "
                     f"sensor 103 selected in {row.sensor_103_folds}/5 folds.")
    lines.extend(["", "Recall@Top q answers: among the highest-risk fraction inspected in a",
                  "validation fold, what fraction of its actual defects was found? Precision@Top q",
                  "answers what fraction of inspected items was defective. These fixed budgets",
                  "are distinct from default 0.5 classifier decisions; no threshold was tuned.", "",
                  "## Failed, skipped, and pending candidates", ""])
    incomplete = attempts.loc[attempts.status != "completed"]
    if incomplete.empty:
        lines.append("None.")
    else:
        for row in incomplete.itertuples():
            lines.append(f"- {row.candidate_id}: {row.status}; {row.reason or 'no attempt yet'}")

    lines.extend(["", "## Interpretation limits", "",
                  "This broad screen can identify promising settings for a new focused study,",
                  "but the highest observed mean AP is selection-biased. Five folds contain only",
                  "83 distinct development failures in total and do not establish statistical",
                  "significance. Matched ET/RF and median/native pairs are more interpretable than",
                  "cross-family rankings; only the former hold most settings fixed. Class weighting",
                  "and resampling differ in mechanism, and optional imbalanced-learn experiments",
                  "were skipped because the package was absent. The random split does not assess",
                  "future temporal transport. A frozen selection procedure and an independent",
                  "assessment are needed before final-model claims or any held-out use.", "",
                  "## Next focused study", "",
                  "A versioned, training-only selection study could compare E05, its simpler E02",
                  "reference, R03, and the compact-feature F08 or native-NaN N04 sensitivity",
                  "as a small externally frozen shortlist. These names are proposals prompted by",
                  "exploration, not selected final models. Define the operational inspection budget",
                  "and any formal nested selection procedure before new assessment; leave the",
                  "held-out test set unopened.", "",
                  "## Research context and methodological sources", "",
                  "- [UCI SECOM dataset](https://archive.ics.uci.edu/dataset/179/secom): "
                  "McCann and Johnston (2008), DOI 10.24432/C54305, is the raw-data source.",
                  "- [Park et al., *Sensors* 24(17), 5461 (2024)](https://www.mdpi.com/1424-8220/24/17/5461): "
                  "examines SECOM preprocessing/model combinations; its design and metrics differ from this batch.",
                  "- [J. K. Park and Baek, *Machines* 14(7), 716 (2026)](https://www.mdpi.com/2075-1702/14/7/716): "
                  "studies missingness-aware defect prediction mainly on Bosch, with a supplementary SECOM analysis.",
                  "- [Cawley and Talbot, *JMLR* 11, 2079–2107 (2010)](https://www.jmlr.org/papers/v11/cawley10a.html): "
                  "explains model-selection overfitting and optimistic comparison bias.",
                  "- [scikit-learn leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html) "
                  "and [threshold guidance](https://scikit-learn.org/stable/modules/classification_threshold.html): "
                  "fit preprocessing on training data and keep threshold selection separate.",
                  "- [imbalanced-learn leakage guidance](https://imbalanced-learn.org/stable/common_pitfalls.html): "
                  "resampling before a split contaminates evaluation; sampler candidates were not run here.", ""])
    return "\n".join(lines)


def main() -> None:
    """Generate an initial checkpoint or the one-time final deliverables."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--test-result", default="not supplied")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    batch_dir = root / "results" / "experiments" / "batch_002"
    audit_result = audit()
    if audit_result["problems"]:
        raise ValueError("Batch 002 audit failed; refusing scientific report")

    if args.final:
        output_dir = batch_dir
        if (output_dir / "BATCH_002_REPORT.md").exists():
            raise FileExistsError("Final Batch 002 report already exists")
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output_dir = batch_dir / "reports" / f"initial_{stamp}_{uuid.uuid4().hex[:6]}"
        output_dir.mkdir(parents=True, exist_ok=False)

    attempts, summary, folds, oof = collect(batch_dir)
    pairs = paired_differences(summary, folds)
    tree_pairs = matched_tree_pairs(folds)
    selection, overlaps = feature_stability(folds)
    attempts.to_csv(output_dir / "attempt_log.csv", index=False)
    summary.to_csv(output_dir / "summary_results.csv", index=False, float_format="%.17g")
    folds.to_csv(output_dir / "fold_results.csv", index=False, float_format="%.17g")
    oof.to_csv(output_dir / "oof_predictions.csv", index=False, float_format="%.17g")
    pairs.to_csv(output_dir / "paired_ap.csv", index=False, float_format="%.17g")
    tree_pairs.to_csv(output_dir / "matched_tree_paired_ap.csv", index=False,
                      float_format="%.17g")
    selection.to_csv(output_dir / "feature_selections.csv", index=False)
    overlaps.to_csv(output_dir / "feature_stability.csv", index=False)
    figures(output_dir, summary, selection)
    protocol_link = os.path.relpath(root / "docs" / "BATCH_002_PROTOCOL.md", output_dir)
    save_text(output_dir / "BATCH_002_REPORT.md",
              report_text(attempts, summary, folds, pairs, tree_pairs, overlaps,
                          audit_result, protocol_link))
    audit_text = ["# Batch 002 artifact audit", "",
                  "Independent verification recomputed all fold AP, ROC-AUC, default-decision",
                  "metrics, top-k counts and rates from exact-round-trip OOF scores. It checked",
                  "data/split/protocol hashes, canonical experiment IDs, checksums, fold row IDs,",
                  "positive counts, OOF completeness, and absence of held-out IDs.", "",
                  f"Statuses: {audit_result['statuses']}.",
                  f"Problems: {audit_result['problems'] or 'none'}.",
                  "The held-out set was not fitted or scored. Earlier result directories were not overwritten.",
                  f"Regression tests: {args.test_result}.",
                  "Run metadata retains warnings, software versions, thread settings, elapsed time,",
                  "and `test_evaluated=false`. This audit verifies saved artifacts and source paths;",
                  "it cannot prove behavior outside this repository.", ""]
    save_text(output_dir / "BATCH_002_AUDIT.md", "\n".join(audit_text))
    save_text(output_dir / "runtime_environment.json", json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "environment_lock": json.loads((batch_dir / "environment_lock.json").read_text()),
        "total_candidate_elapsed_seconds": float(summary.elapsed_seconds.sum()),
        "completed_candidates": len(summary),
    }, indent=2) + "\n")

    if args.final:
        checksums = {}
        for path in batch_dir.rglob("*"):
            if not path.is_file() or path.name == "artifact_fingerprints.json":
                continue
            checksums[str(path.relative_to(batch_dir))] = sha256_file(path)
        save_text(batch_dir / "artifact_fingerprints.json",
                  json.dumps({"schema_version": 1, "sha256": checksums}, indent=2) + "\n")
    print(f"Report saved: {output_dir}; completed={len(summary)}, problems=0")


if __name__ == "__main__":
    main()
