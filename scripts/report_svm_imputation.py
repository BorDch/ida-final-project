"""Write the classification report from the saved out-of-fold SVM results."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score

from secom_baselines.data import load_verified_data
from secom_baselines.experiment import split_indices


def natural_subgroups(
    sensors: pd.DataFrame,
    predictions: pd.DataFrame,
    coverage: pd.DataFrame,
) -> pd.DataFrame:
    """Score only units naturally missing a whole group, using its fold's membership."""

    records = []
    for row in coverage.itertuples(index=False):
        if row.scenario == "natural":
            continue

        score_scenario = "all_sparse_controlled" if row.scenario == "all_sparse_controlled" else "natural"
        candidates = predictions.loc[
            (predictions.fold == row.fold) & (predictions.scenario == score_scenario)
        ]
        unit_ids = candidates.row_index.unique()
        unavailable = sensors.loc[unit_ids, row.target_sensors.split(",")].isna().all(axis=1)
        subset = candidates.loc[candidates.row_index.isin(unavailable.index[unavailable])]
        for (method, seed), sample in subset.groupby(["method", "seed"], dropna=False):
            ap = float("nan")
            if sample.y_true.nunique() == 2:
                ap = average_precision_score(sample.y_true, sample.decision_margin)
            records.append({
                "scenario": row.scenario, "fold": row.fold, "method": method, "seed": seed,
                "units": len(sample), "failures": sample.y_true.sum(), "average_precision": ap,
            })

    return pd.DataFrame(records)


def main() -> None:
    """Compare matched fold scores, sparse-only effects and distribution checks."""

    root = Path(__file__).resolve().parents[1]
    output = root / "results/imputation_study"
    scores = pd.read_csv(output / "svm_summary.csv")
    folds = pd.read_csv(output / "svm_folds.csv")
    coverage = pd.read_csv(output / "svm_coverage.csv")
    spread = pd.read_csv(output / "svm_sensor_diagnostics.csv")
    features, target, _, manifest = load_verified_data(root / "data/raw", root / "data/manifest.json")
    development, _ = split_indices(target, root / manifest["split_file"], manifest["split_sha256"])
    predictions = pd.read_csv(output / "svm_oof.csv.gz")
    subgroup = natural_subgroups(features.iloc[development], predictions, coverage)
    subgroup.to_csv(output / "svm_natural_subgroups.csv", index=False)

    groups = coverage.loc[coverage.scenario.str.startswith("group_"), ["scenario", "target_sensors"]]
    groups = groups.drop_duplicates().set_index("scenario").target_sensors.to_dict()
    names = {"natural": "Natural availability"}
    for scenario, members in groups.items():
        numbers = members.replace("sensor_", "").split(",")
        names[scenario] = f"Group {numbers[0]} ({len(numbers)} sensors)"
    names.update({"all_sparse": "All 24 missing", "all_sparse_controlled": "All 24 missing, other 566 fixed"})
    methods = ["median", "knn", "hot_deck"]
    lines = [
        "# Donor-first imputation for SECOM failure classification", "",
        "Every arm uses the same class-balanced RBF SVM (C = 1, gamma = scale). Results use "
        "1,253 development units, including 83 failures, and the five saved stratified folds. "
        "The 314 held-out units contributed no scores or development diagnostics.", "",
        "## Classification under sparse sensor outages", "",
        "The primary metric is average precision (AP) on the SVM decision margin. "
        "Values are mean ± sample SD across folds. Hot-deck scores were averaged over five "
        "draw seeds within each fold before computing the fold average and SD.", "",
        "| Validation condition | Median | Scaled KNN | Empirical hot-deck |",
        "|---|---:|---:|---:|",
    ]
    for scenario, label in names.items():
        rows = scores.loc[scores.scenario == scenario].set_index("method")
        cells = [
            f"{rows.at[m, 'average_precision_mean']:.4f} ± {rows.at[m, 'average_precision_std']:.4f}"
            for m in methods
        ]
        lines.append("| " + " | ".join([label, *cells]) + " |")

    lines += ["", "The primary outage comparison fits each arm on naturally incomplete training "
              "units and hides its target sensors across all validation units, preserving other "
              "original readings. The matched 566-column control uses donor-first median on "
              "those other columns in both training and validation. Only the sparse columns' "
              "residual fills differ in that comparison.", "",
              "| Simultaneous outage | Paired AP difference from median, folds 1 to 5 |",
              "|---|---|"]
    for scenario in ["all_sparse", "all_sparse_controlled"]:
        for method in ["knn", "hot_deck"]:
            rows = folds[(folds.scenario == scenario) & (folds.method == method)].sort_values("fold")
            deltas = ", ".join(f"{v:+.4f}" for v in rows.paired_delta_ap)
            lines.append(f"| {names[scenario]}, {method} | {deltas} |")

    lines += ["", "## Naturally occurring group absences", "",
              "Here we select only naturally incomplete validation units missing the specified "
              "group and use their out-of-fold SVM scores. For units already missing all 24, the controlled outage gives the same raw validation inputs as natural availability. Prevalence differs by subgroup. "
              "Group memberships overlap. AP is averaged within seed replicates and across "
              "folds containing both classes.", "",
              "| Naturally absent | Units | Failures | Scored folds | Median AP | KNN AP | Hot-deck AP |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    seed_means = subgroup.groupby(["scenario", "fold", "method"]).agg(
        ap=("average_precision", "mean"), units=("units", "first"), failures=("failures", "first")
    ).reset_index()
    for scenario in [*groups, "all_sparse", "all_sparse_controlled"]:
        group = seed_means[seed_means.scenario == scenario]
        counts = group[group.method == "median"]
        values = group.groupby("method").ap.mean()
        cells = [f"{values.get(method, float('nan')):.4f}" for method in methods]
        lines.append("| " + " | ".join([
            names[scenario], str(counts.units.sum()), str(counts.failures.sum()),
            str(counts.ap.count()), *cells,
        ]) + " |")

    lines += ["", "## Sparse-sensor spread", "",
              "These are secondary checks on originally observed values hidden in the simultaneous "
              "outage. For each sensor, compare its imputed and true spread across its pooled "
              "out-of-fold readings. Ratios near one indicate similar spread. In the table, "
              "ratios are medians across eligible sensors and then means over draw seeds. Exact "
              "copies are excluded from the residual rows. A zero denominator has no ratio.", "",
              "| Cells | Residual method | Sensors with SD ratio | SD ratio | IQR ratio |",
              "|---|---|---:|---:|---:|"]
    for stratum in ["all", "residual_after_exact"]:
        selected = spread[(spread.scenario == "all_sparse") & (spread.stratum == stratum)]
        for method in methods:
            run = selected[selected.method == method]
            grouped = run.groupby("seed", dropna=False)
            sd_ratio = grouped.sd_ratio.median().mean()
            iqr_ratio = grouped.iqr_ratio.median().mean()
            count = run.loc[run.sd_ratio.notna(), "sensor"].nunique()
            lines.append(f"| {stratum} | {method} | {count} | {sd_ratio:.3f} | {iqr_ratio:.3f} |")

    lines += ["", "## Reproduction and interpretation", "",
              "From the project root, install the pinned project dependencies and download the "
              "manifest-verified UCI files. Run `python scripts/run_baselines.py` to recreate the "
              "donor audit, SVM scores, distribution diagnostics and this report. Failure is the "
              "positive class. Secondary metrics use the default SVM decision boundary of zero.", "",
              "Each fold identifies sparse sensors with more than 50% missing raw training readings "
              "and groups them by identical training missingness masks. An exact donor must have "
              "at least 100 varied, jointly observed training readings with exact agreement. "
              "Only originally observed donors may be copied, in a single pass. All residual "
              "methods fit on the donor-completed training matrix. Median uses a column median. "
              "KNN uses five uniform neighbors after scaling the available training readings. "
              "Hot-deck samples actual donor-completed training readings independently per sensor, "
              "with seeds 42–46 keyed by original row and sensor. It preserves each training "
              "marginal in expectation and can break cross-sensor associations. Every arm applies "
              "training-fold variance filtering and standardization before fitting the SVM.", "",
              "The 83 failures are shared across repeated outage scenarios. The five fold "
              "differences describe variability, and the hot-deck seeds measure random-draw "
              "sensitivity. Neither adds independent production units. Exact donor agreement "
              "outside the periods in which both sensors were observed remains uncertain.", "",
              "[Fold scores](svm_folds.csv) · [Per-seed scores](svm_seed_folds.csv) · "
              "[OOF decision margins](svm_oof.csv.gz) · [Donor coverage](svm_coverage.csv) · "
              "[Sensor statistics](svm_sensor_diagnostics.csv)"]
    # Lead with the two outage populations so their different AP rankings are explicit.
    observed_group = seed_means[seed_means.scenario == "all_sparse_controlled"]
    controlled_ap = observed_group.groupby("method").ap.mean()
    full_ap = scores[scores.scenario == "all_sparse_controlled"].set_index("method")
    support = observed_group[observed_group.method == "median"]
    by_fold = observed_group.pivot(index="fold", columns="method", values="ap")
    knn_gains = by_fold["knn"] - by_fold["median"]
    covered = coverage[coverage.scenario == "all_sparse"]
    lines[2:2] = [
        f"On {support.units.sum()} units naturally missing all 24 sparse sensors "
        f"({support.failures.sum()} failures), scaled KNN had the highest observed AP "
        f"({controlled_ap['knn']:.4f}) with the other 566 sensors held fixed. "
        f"When the same outage was imposed on every unit, empirical hot-deck had the highest "
        f"AP with the other sensors fixed ({full_ap.at['hot_deck', 'average_precision_mean']:.4f}). "
        f"On the natural-outage subset KNN beat median in {(knn_gains > 0).sum()} of five folds, "
        f"with the largest fold gain {knn_gains.max():.4f} AP. These estimates describe different "
        "unit populations.",
        "",
        f"The all-sparse outage hid {covered.newly_hidden_observed.sum():,} measured readings. "
        f"Exact partners recovered {covered.newly_hidden_exactly_recovered.sum():,} of them. "
        "The remaining readings permit a direct comparison of the three residual fills.",
        "",
    ]
    (output / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
