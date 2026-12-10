"""Verify saved predictions read-only; optionally render reports elsewhere."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from secom_baselines.batch2_engine import top_k_metrics
from secom_baselines.data import sha256_file
from run_deep_validation import ROOT, load_development


def table(frame: pd.DataFrame, columns: list[str]) -> str:
    """Create a compact Markdown table from selected columns."""

    values = frame[columns].copy().fillna("—")
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    rows = ["| " + " | ".join(str(item) for item in row) + " |"
            for row in values.itertuples(index=False, name=None)]
    return "\n".join([header, separator, *rows])


def verify() -> dict:
    """Recalculate every saved evaluation metric from exact OOF scores."""

    X, y, _, development, holdout = load_development()
    development_set = set(development)
    holdout_set = set(holdout)
    folds = json.loads((ROOT / "nested_folds.json").read_text())
    oof = pd.read_csv(ROOT / "nested_oof.csv", float_precision="round_trip")
    assert len(oof) == len(development)
    assert set(oof.row_index) == development_set
    assert not set(oof.row_index) & holdout_set
    assert not oof.row_index.duplicated().any()
    assert all(y.loc[row.row_index] == row.y_true for row in oof.itertuples())
    candidate_manifest = json.loads((ROOT / "candidate_configurations.json").read_text())
    assert set(candidate_manifest) == {"F12", "E02", "E03", "R03", "E05"}
    inner = pd.read_csv(ROOT / "nested_inner.csv")
    assert len(inner) == 75
    max_error = 0.0
    for fold in folds:
        number = fold["outer_fold"]
        plan = json.loads((ROOT / f"nested_fold_{number}_plan.json").read_text())
        train = set(plan["outer_train_ids"])
        valid = set(plan["outer_validation_ids"])
        assert train.isdisjoint(valid)
        assert train | valid == development_set
        assert not valid & holdout_set
        for split in plan["inner"]:
            a, b = set(split["train_ids"]), set(split["validation_ids"])
            assert a.isdisjoint(b) and a | b == train
            assert not (a | b) & valid
        portion = oof[oof.outer_fold == number]
        assert set(portion.row_index) == valid
        truth = portion.y_true.to_numpy()
        scores = portion.score.to_numpy()
        metric = fold["metrics"]
        checks = {"ap": average_precision_score(truth, scores),
                  "roc_auc": roc_auc_score(truth, scores),
                  "brier": brier_score_loss(truth, scores),
                  "log_loss": log_loss(truth, scores, labels=[0, 1])}
        checks.update(top_k_metrics(truth, scores, portion.row_index.to_numpy()))
        for name, value in checks.items():
            error = abs(float(value) - float(metric[name]))
            max_error = max(max_error, error)
            assert error < 1e-12, (number, name, error)
        for key, decision in (("metrics", "default_prediction"),
                              ("threshold_metrics", "threshold_prediction")):
            predicted = portion[decision].to_numpy()
            saved = fold[key]
            assert int(((truth == 1) & (predicted == 1)).sum()) == saved["tp"]
            assert int(((truth == 0) & (predicted == 1)).sum()) == saved["fp"]
            assert int(((truth == 1) & (predicted == 0)).sum()) == saved["fn"]
            assert int(((truth == 0) & (predicted == 0)).sum()) == saved["tn"]
        assert fold["selected"] in candidate_manifest
        candidate_rows = inner[inner.outer_fold == number]
        means = candidate_rows.groupby("candidate_id").ap.mean().to_dict()
        assert set(means) == set(candidate_manifest)
        assert all(abs(means[key] - fold["inner_mean_ap"][key]) < 1e-12
                   for key in means)

    calibration = pd.read_csv(ROOT / "calibration_oof.csv", float_precision="round_trip")
    calibration_folds = pd.read_csv(ROOT / "calibration_folds.csv")
    for row in calibration_folds.itertuples():
        part = calibration[(calibration.outer_fold == row.outer_fold) &
                           (calibration.method == row.method)]
        assert len(part) == len(oof[oof.outer_fold == row.outer_fold])
        assert abs(brier_score_loss(part.y_true, part.score) - row.brier) < 1e-12
        assert abs(log_loss(part.y_true, part.score, labels=[0, 1]) - row.log_loss) < 1e-12
        assert abs(average_precision_score(part.y_true, part.score) - row.ap) < 1e-12
    temporal = pd.read_csv(ROOT / "temporal_predictions.csv", float_precision="round_trip")
    windows = pd.read_csv(ROOT / "temporal_windows.csv")
    assert not set(temporal.row_index) & holdout_set
    for row in windows.itertuples():
        part = temporal[(temporal.window == row.window) &
                        (temporal.candidate_id == row.candidate_id)]
        assert abs(average_precision_score(part.y_true, part.score) - row.ap) < 1e-12
        assert abs(roc_auc_score(part.y_true, part.score) - row.roc_auc) < 1e-12
    stability = pd.read_csv(ROOT / "stability_oof.csv", float_precision="round_trip")
    assert not set(stability.row_index) & holdout_set
    assert stability.groupby(["seed", "candidate_id"]).row_index.nunique().eq(len(development)).all()
    prior = json.loads(Path("results/experiments/batch_002/artifact_fingerprints_final.json").read_text())["sha256"]
    base = Path("results/experiments/batch_002")
    assert all(sha256_file(base / path) == digest for path, digest in prior.items())
    return {"metric_checks": "passed", "maximum_absolute_metric_error": max_error,
            "outer_oof_rows": len(oof), "inner_candidate_fits": len(inner),
            "calibration_rows": len(calibration), "temporal_rows": len(temporal),
            "stability_rows": len(stability), "prior_artifacts_verified": len(prior),
            "holdout_predictions": 0}


def write_reports(audit: dict, output_dir: Path) -> None:
    """Report completed gates with fold variability and explicit limitations."""

    folds = json.loads((ROOT / "nested_folds.json").read_text())
    oof = pd.read_csv(ROOT / "nested_oof.csv", float_precision="round_trip")
    metrics = pd.DataFrame([{"fold": row["outer_fold"], "selected": row["selected"],
                             "AP": row["metrics"]["ap"], "ROC-AUC": row["metrics"]["roc_auc"],
                             "TP": row["metrics"]["tp"], "FP": row["metrics"]["fp"],
                             "threshold": row["threshold"],
                             "tuned_TP": row["threshold_metrics"]["tp"],
                             "tuned_FP": row["threshold_metrics"]["fp"]}
                            for row in folds])
    nested_mean = metrics[["AP", "ROC-AUC"]].mean()
    nested_sd = metrics[["AP", "ROC-AUC"]].std(ddof=1)
    selection = Counter(metrics.selected)
    pooled_ap = average_precision_score(oof.y_true, oof.score)
    pooled_auc = roc_auc_score(oof.y_true, oof.score)
    nested_report = f"""# Gate 2 — restricted nested development CV

The five workflow families were chosen after earlier exploration on these same
development observations. This nested analysis diagnoses selection stability;
it cannot erase family-discovery bias and is not untouched confirmation.

{table(metrics.round(4), list(metrics.columns))}

Mean outer-fold AP **{nested_mean['AP']:.4f} ± {nested_sd['AP']:.4f}**;
ROC-AUC **{nested_mean['ROC-AUC']:.4f} ± {nested_sd['ROC-AUC']:.4f}**
(sample SD). Pooled OOF AP **{pooled_ap:.4f}**, ROC-AUC **{pooled_auc:.4f}**;
pooled scores combine five fitted models and are descriptive. Selection counts:
{dict(selection)}. ExtraTrees selected {selection['E02'] + selection['E03'] + selection['E05']}/5;
Random Forest {selection['R03']}/5. No single workflow won every fold.

Earlier exploratory seed-42 mean AP: E05 .2344, E03 .2340, E02 .2223,
R03 .2223. The nested procedure's mean AP is lower, though fold assignments
and fitted training procedures differ. Five overlapping outer folds do not
support significance claims. Inner scores, selected configurations, fold IDs,
full OOF probabilities, default decisions, thresholds, and timings are saved.
All outer validation IDs were absent from every corresponding inner split.
"""
    (output_dir / "02_NESTED_REPORT.md").write_text(nested_report)
    spectrum = pd.read_csv(ROOT / "pca_spectrum.csv")
    descriptive = json.loads((ROOT / "pca_descriptive.json").read_text())
    dimensions = pd.read_csv(ROOT / "pca_fold_dimensions.csv")
    downstream = pd.read_csv(ROOT / "pca_downstream.csv")
    comparison = downstream.groupby("rule").agg(
        dimension_mean=("dimension", "mean"), AP_mean=("ap", "mean"),
        AP_sd=("ap", "std")
    ).reset_index().round(4)
    pca_report = f"""# Gate 3 — PCA and linear dimensionality

Development-only descriptive median imputation, constant filtering and
standardization leave **{descriptive['nonconstant_features']}** of 590 sensors.
Numerical rank: **{descriptive['numerical_rank']}**; near-zero covariance
eigenvalues (<1e-10): **{descriptive['near_zero_eigenvalues']}**. Descriptive
criteria: {descriptive['criteria']}. The spectrum and cumulative variance are
in `pca_spectrum.csv` and `pca_spectrum.png`.

Kaiser retains eigenvalues >1 on standardized features. Broken Stick compares
ordered variance shares to H-tail/p and stops at the first below-expectation
component; count-above is reported too. Condition Number 10 reports the
largest admissible dimension separately for sigma_1/sigma_k and
lambda_1/lambda_k; the latter is the square of the former.

{table(comparison, list(comparison.columns))}

All downstream imputation, scaling and dimension selection were fitted within
each training fold. Fold-specific dimensions are saved. Fixed 10/25/50/100 AP
reproduces the earlier Batch 001 values within rounding. No PCA rule in this
comparison exceeded the full-feature logistic control mean AP. Course notes
defining Broken Stick and Condition Number 10 were not present in the
repository, so these conventions are provisional until lecturer confirmation.
These are exploratory development folds previously used for screening.
"""
    (output_dir / "03_DIMENSIONALITY_REPORT.md").write_text(pca_report)
    ranking_rows = []
    for label in ("05", "10", "20"):
        ranking_rows.append({"budget": label + "%",
                             "precision_mean": np.mean([row["metrics"][f"precision_at_top_{label}"] for row in folds]),
                             "precision_sd": np.std([row["metrics"][f"precision_at_top_{label}"] for row in folds], ddof=1),
                             "recall_mean": np.mean([row["metrics"][f"recall_at_top_{label}"] for row in folds]),
                             "recall_sd": np.std([row["metrics"][f"recall_at_top_{label}"] for row in folds], ddof=1),
                             "defects_found": sum(row["metrics"][f"top_{label}_tp"] for row in folds)})
    ranking = pd.DataFrame(ranking_rows).round(4)
    calibration = pd.read_csv(ROOT / "calibration_folds.csv")
    calibration_summary = calibration.groupby("method")[["brier", "log_loss", "ap"]].agg(["mean", "std"])
    calibration_summary.columns = ["_".join(column) for column in calibration_summary.columns]
    calibration_summary = calibration_summary.reset_index().round(4)
    calibration_oof = pd.read_csv(ROOT / "calibration_oof.csv", float_precision="round_trip")
    bins = np.linspace(0, 1, 6)
    reliability = []
    for method, frame in calibration_oof.groupby("method"):
        for index in range(5):
            left, right = bins[index], bins[index + 1]
            part = frame[(frame.score >= left) & (frame.score < right if index < 4 else frame.score <= right)]
            reliability.append({"method": method, "bin": index + 1, "count": len(part),
                                "positives": int(part.y_true.sum()),
                                "mean_score": float(part.score.mean()) if len(part) else np.nan,
                                "observed_rate": float(part.y_true.mean()) if len(part) else np.nan})
    pd.DataFrame(reliability).to_csv(output_dir / "calibration_reliability.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(ranking.budget, ranking.precision_mean, label="Precision")
    axes[0].plot(ranking.budget, ranking.recall_mean, color="darkred", marker="o", label="Recall")
    axes[0].set(xlabel="Review budget", ylabel="Mean fold rate", title="Nested-selected ranking")
    axes[0].legend()
    rel = pd.DataFrame(reliability)
    for method, part in rel.groupby("method"):
        part = part[part["count"] > 0]
        axes[1].plot(part.mean_score, part.observed_rate, marker="o", label=method)
    axes[1].plot([0, 1], [0, 1], color="gray", linestyle="--")
    axes[1].set(xlabel="Mean predicted probability", ylabel="Observed failure rate",
                title="E05 reliability, pooled outer predictions")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "operational_figures.png", dpi=160)
    plt.close(fig)
    operational = f"""# Gate 4 — operational ranking, thresholds and calibration

Fixed fold-local budgets use ceil(q*n) and descending score, ascending original
ID ties. They are illustrative inspection scenarios, not chosen factory needs.

{table(ranking, list(ranking.columns))}

Default `.predict` called no failures in all nested folds. Balanced-accuracy
thresholds came from each outer training partition's selected-workflow inner
OOF scores only. Transferred thresholds and TP/FP are in the nested table:

{table(metrics[['fold', 'threshold', 'TP', 'FP', 'tuned_TP', 'tuned_FP']].round(4), ['fold', 'threshold', 'TP', 'FP', 'tuned_TP', 'tuned_FP'])}

The same inner labels selected the workflow and optimized the threshold; outer
validation labels were untouched until scoring. The lower thresholds increase
recall with many false alarms. No deployment threshold is recommended.

E05 calibration used full preprocessing inside three training-only sigmoid
calibration folds. Five-bin reliability data and raw predictions are saved.

{table(calibration_summary, list(calibration_summary.columns))}

Only 83 distinct development failures contribute across outer folds; many
reliability bins are sparse or empty. Brier and log loss should be read with
that limitation. The selected workflow nested scores and E05 calibration
scores answer different questions; neither is an independent confirmation.
"""
    (output_dir / "04_OPERATIONAL_EVALUATION.md").write_text(operational)
    temporal = pd.read_csv(ROOT / "temporal_windows.csv")
    temporal_display = temporal[["window", "candidate_id", "train_rows", "validation_rows",
                                 "validation_positive", "ap", "roc_auc",
                                 "train_missing_fraction", "validation_missing_fraction"]].round(4)
    temporal_report = f"""# Gate 5 — temporal robustness

Only original development observations were sorted. Three fixed chronological
windows begin at whole-timestamp 60%, 70%, and 80% boundaries. The data contain
{json.loads((ROOT / 'temporal_meta.json').read_text())['repeated_timestamp_count']}
repeated timestamps; no identical timestamp group crosses a training boundary.

{table(temporal_display, list(temporal_display.columns))}

The three validation windows contain only 3, 7 and 16 failures. AP is strongly
prevalence-sensitive, so direct comparison with random-fold AP is limited.
Some ROC-AUC values are also near 0.5. Random-CV mean AP was E02 .2223, E05
.2344, R03 .2223; chronological-window AP is substantially lower. This is
evidence of sensitivity to temporal evaluation, not proof of a specific drift
mechanism. Missingness fractions are shown; a full covariate-shift diagnosis
would need more observations and domain context. Fixed models were never tuned
on chronological validation labels. Exact date ranges and predictions are saved.
"""
    (output_dir / "05_TEMPORAL_ROBUSTNESS.md").write_text(temporal_report)
    stability = pd.read_csv(ROOT / "stability_folds.csv")
    seed_means = stability.groupby(["seed", "candidate_id"]).ap.mean().unstack()
    stability_report = "# Gate 6 — optional repeated CV\n\nThree prespecified seeds, 11, 23, 37, five folds each. Scores share observations and are dependent.\n\n" + table(seed_means.round(4).reset_index(), list(seed_means.reset_index().columns)) + "\n\nThis assesses rank variation only. No candidate set was expanded. Feature-importance, redundancy, and score-uncertainty experiments were skipped because repeated CV sufficed as the optional stability study.\n"
    (output_dir / "06_STABILITY_REPORT.md").write_text(stability_report)
    elapsed = time.monotonic() - 12825.282635559
    final = f"""# SECOM deep validation — final scientific report

## Executive summary

The restricted nested procedure attained mean outer-fold AP **{nested_mean['AP']:.4f} ± {nested_sd['AP']:.4f}** and ROC-AUC **{nested_mean['ROC-AUC']:.4f} ± {nested_sd['ROC-AUC']:.4f}**. E03 was selected three times, E05 once and R03 once. No final winner is declared. Chronological validation was markedly weaker and had few failures per window.

## Scope and runtime

Completed Gates 0–7 on 1,253 development observations only. The 314-row holdout was neither fitted nor scored. Total measured session runtime at report generation: **{elapsed:.1f} seconds**. Exact candidate manifests, seeds, fold IDs, predictions, metrics, package versions and hashes are saved in this directory. The protocol was frozen before new fits.

## Nested procedure

{table(metrics.round(4), list(metrics.columns))}

Mean and sample SD above are per outer fold. Pooled OOF AP {pooled_ap:.4f} and ROC-AUC {pooled_auc:.4f} are descriptive. Selection frequency: {dict(selection)}. Earlier exploratory mean APs are E05 .2344, E03 .2340, E02 .2223 and R03 .2223; they used the same development observations for screening. Nested CV cannot undo that prior selection bias. See `02_NESTED_REPORT.md` for inner scores and interpretation.

## Dimensionality and operations

Development PCA retained {descriptive['nonconstant_features']} nonconstant features and had numerical rank {descriptive['numerical_rank']}. Provisional Kaiser/Broken Stick/condition rules chose markedly different dimensions; none improved mean fold AP over full-feature logistic in the executed comparison. See `03_DIMENSIONALITY_REPORT.md`. Fixed review budgets found {ranking.loc[ranking.budget == '10%', 'defects_found'].iloc[0]} of 83 defects at top 10% across nested folds, while default decisions called none. Training-derived thresholds found defects but caused many false alarms. E05 sigmoid calibration diagnostics are in `04_OPERATIONAL_EVALUATION.md`.

## Temporal and optional stability

Chronological windows had 3, 7 and 16 failures and lower AP than exploratory random CV. Prevalence, missingness and date ranges are recorded in `05_TEMPORAL_ROBUSTNESS.md`. Repeated-seed results are in `06_STABILITY_REPORT.md`. Related folds are not independent samples.

## Integrity and limitations

Independent recomputation checked {audit['outer_oof_rows']} nested OOF rows, all outer fold AP/ROC-AUC/top-k/confusion results, {audit['calibration_rows']} calibration rows, temporal metrics, and all {audit['prior_artifacts_verified']} Batch 002 fingerprints. Maximum checked metric difference: {audit['maximum_absolute_metric_error']:.3g}. No holdout prediction was produced. PCA conventions remain provisional without course notes. Five related outer folds and small positive counts limit uncertainty claims. Calibration and thresholds are exploratory. No statistical significance or causal sensor claim follows.

## Recommendations for final study

Review the protocol, Igor's separate integration results, and the operational inspection objective before freezing a final workflow. Confirm the course-specific Broken Stick and Condition Number 10 definitions. Investigate temporal transport with more production-period data if available. Do not evaluate the final holdout yet. Suggested IDA figures: nested fold AP and selection table; PCA scree and cumulative variance; review-budget tradeoff; E05 reliability diagram; chronological window AP with failure counts.

## Human decisions remaining

Final workflow and operating objective; lecturer's dimensionality conventions; relevance of prospective chronological prediction; whether and when a once-only holdout protocol is approved.
"""
    (output_dir / "FINAL_SCIENTIFIC_REPORT.md").write_text(final)


def validated_output_dir(path: Path) -> Path:
    """Reject destinations inside the historical or portable evidence trees."""

    output_dir = path.resolve()
    project = Path(__file__).resolve().parents[1]
    if (
        output_dir.is_relative_to(project / "results/experiments")
        or output_dir.is_relative_to(project / "portable_evidence")
    ):
        raise ValueError("Report output must be outside historical and portable evidence")
    return output_dir


def main(argv: list[str] | None = None) -> None:
    """Verify by default; render only into a new directory outside evidence."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--report-output-dir", type=Path)
    arguments = parser.parse_args(argv)
    output_dir = (validated_output_dir(arguments.report_output_dir)
                  if arguments.report_output_dir is not None else None)
    result = verify()
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=False)
        (output_dir / "independent_verification.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        write_reports(result, output_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
