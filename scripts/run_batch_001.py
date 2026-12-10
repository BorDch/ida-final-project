"""Run and report the prespecified development-only Experimental Batch 001."""

import argparse
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pandas.testing import assert_frame_equal

from secom_baselines.batch_engine import (
    candidate_specs,
    experiment_id,
    fold_plan,
    run_candidate,
    scientific_config,
)
from secom_baselines.data import load_verified_data, sha256_file
from secom_baselines.experiment import split_indices


def completed_run(candidate_dir: Path) -> Path | None:
    """Find one completed, checksummed run for an unchanged scientific config."""

    if not candidate_dir.exists():
        return None

    for run_dir in sorted(candidate_dir.iterdir()):
        if not run_dir.is_dir() or not (run_dir / "complete").exists():
            continue

        metadata = json.loads((run_dir / "run.json").read_text())
        if all(sha256_file(run_dir / name) == digest
               for name, digest in metadata["checksums"].items()):
            return run_dir

    return None


def verify_baseline(run_dir: Path, root: Path) -> dict:
    """Check exact OOF identities and numerical parity with legacy logistic CV."""

    new_folds = pd.read_csv(run_dir / "folds.csv")
    old_folds = pd.read_csv(root / "results" / "cv_folds.csv")
    old_folds = old_folds.loc[old_folds.model == "logistic_regression"].sort_values("fold")
    old_oof = pd.read_csv(root / "results" / "oof_probabilities.csv")
    old_oof = old_oof.loc[old_oof.model == "logistic_regression"].sort_values("row_index")
    new_oof = pd.read_csv(run_dir / "oof.csv").sort_values("row_index")

    if not new_oof.row_index.reset_index(drop=True).equals(old_oof.row_index.reset_index(drop=True)):
        raise AssertionError("Baseline OOF row identity differs")

    if not new_oof.fold.reset_index(drop=True).equals(old_oof.fold.reset_index(drop=True)):
        raise AssertionError("Baseline OOF fold assignment differs")

    if not new_oof.y_true.reset_index(drop=True).equals(old_oof.y_true.reset_index(drop=True)):
        raise AssertionError("Baseline OOF labels differ")

    probability_difference = float((new_oof.probability_fail.to_numpy()
                                    - old_oof.probability_fail.to_numpy()).__abs__().max())
    if probability_difference > 1e-9:
        raise AssertionError(f"Baseline probability parity failed: {probability_difference}")

    if not new_oof.prediction.reset_index(drop=True).equals(
        old_oof.prediction_0_5.reset_index(drop=True)
    ):
        raise AssertionError("Baseline 0.5 predictions differ")

    fields = ["fold", "average_precision", "roc_auc", "balanced_accuracy",
              "tp", "fp", "tn", "fn", "predicted_positive_rate"]
    assert_frame_equal(
        new_folds[fields].reset_index(drop=True), old_folds[fields].reset_index(drop=True),
        check_exact=False, atol=1e-9, rtol=0,
    )
    return {"passed": True, "max_probability_difference": probability_difference,
            "tolerance": 1e-9, "oof_rows": len(new_oof), "folds": len(new_folds)}


def report(batch_dir: Path, attempts: list[dict], parity: dict, started: float) -> Path:
    """Save consolidated tables, figures, and an exploratory scientific report."""

    report_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    report_dir = batch_dir / "reports" / report_id
    report_dir.mkdir(parents=True, exist_ok=False)
    folds = []
    summaries = []

    for attempt in attempts:
        if attempt["status"] not in ("complete", "reused"):
            continue

        run_dir = Path(attempt["run_dir"])
        folds.append(pd.read_csv(run_dir / "folds.csv"))
        summary = json.loads((run_dir / "summary.json").read_text())
        row = {"candidate": summary["candidate"], "experiment_id": summary["experiment_id"],
               "elapsed_seconds": summary["elapsed_seconds"]}

        for metric, values in summary["metrics"].items():
            row[f"{metric}_mean"] = values["mean"]
            row[f"{metric}_sample_sd"] = values["sample_sd"]

        row.update(summary["confusion"])
        summaries.append(row)

    summary_frame = pd.DataFrame(summaries)
    summary_frame.to_csv(report_dir / "summary.csv", index=False, float_format="%.17g")
    if folds:
        fold_frame = pd.concat(folds, ignore_index=True)
        fold_frame.to_csv(
            report_dir / "folds.csv", index=False, float_format="%.17g"
        )
        anchor = fold_frame.loc[fold_frame.candidate == "logistic_l2_c1", ["fold", "average_precision"]]
        anchor = anchor.set_index("fold")["average_precision"]
        comparisons = fold_frame[["candidate", "fold", "average_precision"]].copy()
        comparisons["anchor_ap"] = comparisons.fold.map(anchor)
        comparisons["paired_ap_difference"] = comparisons.average_precision - comparisons.anchor_ap
        comparisons.to_csv(report_dir / "paired_ap.csv", index=False, float_format="%.17g")
        paired_summary = comparisons.groupby("candidate")["paired_ap_difference"].agg(
            ["mean", "std"]
        )

    pd.DataFrame(attempts).to_csv(report_dir / "attempts.csv", index=False)
    (report_dir / "baseline_parity.json").write_text(json.dumps(parity, indent=2) + "\n")

    if not summary_frame.empty:
        ordered = summary_frame.sort_values("average_precision_mean", ascending=True)
        fig, ax = plt.subplots(figsize=(9, max(5, len(ordered) * 0.36)))
        ax.barh(ordered.candidate, ordered.average_precision_mean,
                xerr=ordered.average_precision_sample_sd, color="#356c9b")
        ax.set(xlabel="Five-fold mean average precision ± sample SD",
               title="Batch 001 exploratory development CV")
        fig.tight_layout()
        fig.savefig(report_dir / "average_precision.png", dpi=160)
        plt.close(fig)

        selected = summary_frame.loc[summary_frame.candidate.str.contains("_pca_|_anova_")].copy()
        if not selected.empty:
            selected["method"] = selected.candidate.str.extract("_(pca|anova)_")
            selected["k"] = selected.candidate.str.extract(r"_(\d+)$").astype(int)
            control = summary_frame.loc[summary_frame.candidate == "logistic_l2_c1"]

            for method, group in selected.groupby("method"):
                group = group.sort_values("k")
                fig, ax = plt.subplots(figsize=(7, 4.5))
                ax.errorbar(group.k, group.average_precision_mean,
                            yerr=group.average_precision_sample_sd, marker="o", label=method)
                if not control.empty:
                    ax.axhline(float(control.average_precision_mean.iloc[0]), color="black",
                               linestyle="--", label="no reduction")
                ax.set(xlabel="Components" if method == "pca" else "Selected features (k)",
                       ylabel="Mean fold AP", title=f"{method.upper()} screening; exploratory")
                ax.legend()
                fig.tight_layout()
                fig.savefig(report_dir / f"{method}_ap.png", dpi=160)
                plt.close(fig)

            fig, ax = plt.subplots(figsize=(7, 4.5))
            for method, group in selected.groupby("method"):
                group = group.sort_values("k")
                ax.errorbar(group.k, group.average_precision_mean,
                            yerr=group.average_precision_sample_sd, marker="o", label=method)
            if not control.empty:
                ax.axhline(float(control.average_precision_mean.iloc[0]), color="black",
                           linestyle="--", label="no reduction")
            ax.set(xlabel="Components or selected features (k)", ylabel="Mean fold AP",
                   title="PCA and ANOVA selection; exploratory")
            ax.legend()
            fig.tight_layout()
            fig.savefig(report_dir / "dimensionality.png", dpi=160)
            plt.close(fig)

    fit_wall_seconds = float(summary_frame.elapsed_seconds.sum()) if not summary_frame.empty else 0.0
    convergence_warnings = []
    for attempt in attempts:
        if attempt["status"] not in ("complete", "reused"):
            continue
        metadata = json.loads((Path(attempt["run_dir"]) / "run.json").read_text())
        if any("converge" in warning["message"].lower() for warning in metadata["warnings"]):
            convergence_warnings.append(attempt["candidate"])

    lines = ["# Experimental Batch 001", "", "Development-only exploratory five-fold CV.",
             "Average precision (AP) is the primary metric. Error bars are fold sample SD,",
             "not confidence intervals. No held-out test rows were scored.", "",
             f"Successful configuration wall time, summed: {fit_wall_seconds:.1f} seconds.",
             f"Report invocation wall time: {time.monotonic() - started:.1f} seconds.",
             f"Completed or reused configurations: {len(summaries)} / {len(attempts)}.",
             f"Baseline logistic parity: {'passed' if parity.get('passed') else 'failed'}.", "",
             "## Results", "",
             "| Candidate | AP mean ± SD | Paired ΔAP vs logistic C=1 | ROC-AUC | Balanced accuracy | Precision | Recall | TP | FP | TN | FN |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]

    if not summary_frame.empty:
        for row in summary_frame.sort_values("average_precision_mean", ascending=False).itertuples():
            lines.append(
                f"| {row.candidate} | {row.average_precision_mean:.4f} ± "
                f"{row.average_precision_sample_sd:.4f} | "
                f"{paired_summary.loc[row.candidate, 'mean']:+.4f} | {row.roc_auc_mean:.4f} | "
                f"{row.balanced_accuracy_mean:.4f} | {row.precision_mean:.4f} | "
                f"{row.recall_mean:.4f} | {row.tp} | {row.fp} | {row.tn} | {row.fn} |"
            )

    lines.extend(["", "## Interpretation", "",
                  "These are matched-fold screening estimates. Choosing a winner from these same",
                  "folds would be optimistic; no statistical confirmation or final model selection",
                  "is claimed. Precision and recall use a fixed probability threshold of 0.5",
                  "(legacy estimator.predict for the parity control). Linear SVM uses sigmoid",
                  "calibration fitted only inside each outer training fold. LDA and Gaussian NB",
                  "have no class-weight parameter; other classifiers use balanced weights.",
                  "All candidates use training-fold median imputation, variance filtering, and",
                  "standard scaling. PCA and ANOVA selection are fitted within each training fold.",
                  "The saved random split supports a retrospective exchangeability assumption,",
                  "not a prospective production claim. Only 83 development failures constrain",
                  "the precision of AP comparisons. Recompute AP from OOF CSVs with",
                  "`pandas.read_csv(..., float_precision='round_trip')`: default float parsing",
                  "can collapse near-tied ExtraTrees probabilities and change AP slightly.",
                  f"Convergence warnings: {', '.join(convergence_warnings) if convergence_warnings else 'none'}.",
                  "", "## Failed or skipped", ""])
    failures = [entry for entry in attempts if entry["status"] not in ("complete", "reused")]
    lines.extend([f"- {entry['candidate']}: {entry['status']} — {entry.get('error', '')}"
                  for entry in failures] or ["None."])
    (report_dir / "report.md").write_text("\n".join(lines) + "\n")
    return report_dir


def main() -> None:
    """Validate source data, establish parity, and run within a wall-time budget."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--budget-seconds", type=float, default=3300)
    parser.add_argument("--reserve-seconds", type=float, default=300)
    arguments = parser.parse_args()
    started = time.monotonic()
    root = Path(__file__).resolve().parents[1]
    batch_dir = root / "results" / "experiments" / "batch_001"
    manifest_path = root / "data" / "manifest.json"
    split_path = root / "data" / "splits" / "indices.json"
    features, target, _timestamps, manifest = load_verified_data(root / "data" / "raw", manifest_path)
    development, test = split_indices(target, split_path, manifest["split_sha256"])
    X_development = features.iloc[development].copy()
    y_development = target.iloc[development].copy()
    del features, target
    plan = fold_plan(y_development, development)
    batch_dir.mkdir(parents=True, exist_ok=True)
    attempts = []
    parity = {"passed": False}

    for position, spec in enumerate(candidate_specs()):
        if arguments.baseline_only and position > 0:
            break

        if position > 0 and time.monotonic() - started > arguments.budget_seconds - arguments.reserve_seconds:
            attempts.append({"candidate": spec["name"], "status": "skipped_budget", "run_dir": ""})
            continue

        config = scientific_config(spec, manifest_path, split_path, development, plan)
        identifier = experiment_id(config)
        run_dir = None if arguments.force_rerun else completed_run(batch_dir / identifier)
        status = "reused" if run_dir else "complete"

        try:
            if run_dir is None:
                run_dir = run_candidate(X_development, y_development, development, test,
                                        spec, config, batch_dir)
            if position == 0:
                parity = verify_baseline(run_dir, root)
            attempts.append({"candidate": spec["name"], "status": status,
                             "run_dir": str(run_dir), "error": ""})
            print(f"{spec['name']}: {status} ({time.monotonic() - started:.1f}s)", flush=True)
        except Exception as error:
            attempts.append({"candidate": spec["name"], "status": "failed",
                             "run_dir": str(run_dir) if run_dir else "", "error": str(error)})
            print(f"{spec['name']}: failed: {error}", flush=True)
            if position == 0:
                break

    report_dir = report(batch_dir, attempts, parity, started)
    print(f"Report: {report_dir}", flush=True)


if __name__ == "__main__":
    main()
