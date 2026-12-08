"""Audit correlated sensor availability in the five saved development folds."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from secom_baselines.data import load_verified_data
from secom_baselines.evaluation import SEED
from secom_baselines.experiment import split_indices


def audit_fold(
    fold: int,
    train: pd.DataFrame,
    validation: pd.DataFrame,
) -> tuple[list[dict], list[dict]]:
    """Learn partners from observed training pairs and count gaps with a usable partner."""

    eligible = train.columns[train.nunique() > 1]
    observed_rate = train[eligible].notna().mean()
    correlations = train[eligible].corr(method="spearman", min_periods=100)
    train_observed = train.notna()
    validation_observed = validation.notna()
    sensor_rows = []
    pair_rows = []

    # Estimate each association from jointly observed training readings only.
    for sensor in eligible:
        signed = correlations[sensor].drop(sensor)
        partners = signed[signed.abs() >= 0.8].index
        row = {
            "fold": fold,
            "sensor": sensor,
            "train_observed": int(train_observed[sensor].sum()),
            "n_estimable_correlations": signed.notna().sum(),
            "at_least_half_observed": bool(observed_rate[sensor] >= 0.5),
            "n_partners": len(partners),
        }
        common_partners = partners[observed_rate[partners] >= 0.5]
        row["n_partners_at_least_half_observed"] = len(common_partners)

        splits = (("train", train_observed), ("validation", validation_observed))
        for split, observed in splits:
            gap = ~observed[sensor]
            any_partner = observed[partners].any(axis=1)
            row[f"{split}_gaps"] = int(gap.sum())
            row[f"{split}_covered"] = int((gap & any_partner).sum())
            common_available = observed[common_partners].any(axis=1)
            row[f"{split}_covered_by_half_observed"] = int((gap & common_available).sum())

        sensor_rows.append(row)

        for partner in partners:
            train_available = train_observed[partner]
            validation_available = validation_observed[partner]
            # Compare recorded values without rounding or fitting the validation overlap.
            train_joint = train_observed[sensor] & train_available
            validation_joint = validation_observed[sensor] & validation_available
            train_equal = train[sensor].eq(train[partner]) & train_joint
            validation_equal = validation[sensor].eq(validation[partner]) & validation_joint
            pair_rows.append({
                "fold": fold,
                "sensor": sensor,
                "partner": partner,
                "train_spearman": signed[partner],
                "train_joint_observations": int(train_joint.sum()),
                "train_exact_matches": int(train_equal.sum()),
                "validation_joint_observations": int(validation_joint.sum()),
                "validation_exact_matches": int(validation_equal.sum()),
                "train_gaps": row["train_gaps"],
                "train_covered": int((~train_observed[sensor] & train_available).sum()),
                "validation_gaps": row["validation_gaps"],
                "validation_covered": int((~validation_observed[sensor] & validation_available).sum()),
            })

    return sensor_rows, pair_rows


def main() -> None:
    """Write fold, sensor, and directed-pair availability counts."""

    root = Path(__file__).resolve().parents[1]
    features, target, _, manifest = load_verified_data(
        root / "data/raw",
        root / "data/manifest.json",
    )
    development, _ = split_indices(target, root / manifest["split_file"], manifest["split_sha256"])
    features = features.iloc[development]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    sensors = []
    pairs = []
    summaries = []

    partitions = folds.split(features, target.iloc[development])
    for fold, (train_ids, validation_ids) in enumerate(partitions, start=1):
        train = features.iloc[train_ids]
        validation = features.iloc[validation_ids]
        sensor_rows, pair_rows = audit_fold(fold, train, validation)
        sensors.extend(sensor_rows)
        pairs.extend(pair_rows)

        sensor_frame = pd.DataFrame(sensor_rows)
        common = sensor_frame[sensor_frame["at_least_half_observed"]]
        for scope, selected, partner_col, coverage_suffix in (
            ("all_nonconstant", sensor_frame, "n_partners", "covered"),
            ("half_observed", common, "n_partners_at_least_half_observed", "covered_by_half_observed"),
        ):
            summary = {"fold": fold, "scope": scope, "eligible_sensors": len(selected)}
            for split, frame in (("train", train), ("validation", validation)):
                gaps = selected[f"{split}_gaps"]
                covered = selected[f"{split}_{coverage_suffix}"]
                linked = selected[partner_col] > 0
                summary[f"{split}_all_gaps"] = int(frame.isna().sum().sum())
                summary[f"{split}_eligible_gaps"] = gaps.sum()
                summary[f"{split}_gaps_with_linked_sensor"] = gaps[linked].sum()
                summary[f"{split}_gaps_with_available_partner"] = covered.sum()
                summary[f"{split}_incomplete_eligible_sensors"] = int((gaps > 0).sum())
                summary[f"{split}_incomplete_sensors_with_partner"] = int(((gaps > 0) & linked).sum())

            summaries.append(summary)

    output = root / "results/imputation_study"
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pairs).to_csv(output / "donor_pairs.csv", index=False, float_format="%.8f")
    pd.DataFrame(sensors).to_csv(output / "donor_sensors.csv", index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(output / "donor_folds.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
