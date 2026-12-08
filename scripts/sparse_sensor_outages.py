"""Simulate fold-defined sparse sensor outages and measure reconstruction spread."""

from collections.abc import Iterator, Sequence

import numpy as np
import pandas as pd


def sparse_groups(train: pd.DataFrame) -> dict[str, list[str]]:
    """Group >50%-missing training sensors by their exact training missingness masks."""

    missing = train.isna()
    same_mask: dict[bytes, list[str]] = {}
    for sensor in train.columns[missing.mean() > 0.5]:
        mask = np.packbits(missing[sensor].to_numpy()).tobytes()
        same_mask.setdefault(mask, []).append(sensor)

    groups = {}
    for sensors in same_mask.values():
        members = sorted(sensors)
        name = "group_" + "_".join(sensor.removeprefix("sensor_") for sensor in members)
        groups[name] = members

    return groups


def outage_scenarios(
    train: pd.DataFrame,
    validation: pd.DataFrame,
) -> Iterator[tuple[str, pd.DataFrame, list[str]]]:
    """Yield unchanged validation, each individual outage, then the joint sparse outage."""

    if not train.columns.equals(validation.columns):
        raise ValueError("Training and validation sensor columns must match in order")

    groups = sparse_groups(train)
    membership = {sensor: name for name, members in groups.items() for sensor in members}
    all_sparse = [sensor for sensor in train.columns if sensor in membership]

    natural = validation.copy(deep=False)
    natural.attrs["sparse_group"] = membership
    yield "natural", natural, all_sparse

    for name, targets in [*groups.items(), ("all_sparse", all_sparse)]:
        masked = validation.copy()
        masked.loc[:, targets] = np.nan
        masked.attrs["sparse_group"] = membership
        yield name, masked, targets


def _aligned_array(values: pd.DataFrame | np.ndarray, reference: pd.DataFrame) -> np.ndarray:
    """Check alignment before interpreting output columns as original sensor values."""

    if isinstance(values, pd.DataFrame):
        if not values.index.equals(reference.index) or not values.columns.equals(reference.columns):
            raise ValueError("Diagnostic frames must preserve row index and sensor columns")
        return values.to_numpy()

    array = np.asarray(values)
    if array.shape != reference.shape:
        raise ValueError("Diagnostic arrays must match the validation shape")

    return array


def outage_diagnostics(
    fold: int,
    scenario: str,
    method: str,
    validation: pd.DataFrame,
    inputs: pd.DataFrame,
    completed: pd.DataFrame | np.ndarray,
    targets: Sequence[str],
    exact_recovered: pd.DataFrame | np.ndarray | None = None,
    *,
    seed: int | None = None,
) -> list[dict]:
    """Collect raw per-sensor vectors for exact pooled SDs and quantiles across folds."""

    reference = validation.to_numpy()
    masked = _aligned_array(inputs, validation)
    filled = _aligned_array(completed, validation)
    exact = None
    if exact_recovered is not None:
        exact = _aligned_array(exact_recovered, validation)
        if exact.dtype != bool:
            raise ValueError("Exact recovery mask must be boolean")

    records = []
    for sensor in targets:
        column = validation.columns.get_loc(sensor)
        observed = np.isfinite(reference[:, column])
        gaps = np.isnan(masked[:, column])

        # Naturally unavailable readings have no paired truth. Compare marginals only.
        natural = scenario == "natural"
        artificial = observed & gaps
        selected = gaps if natural else artificial
        strata = {"all": selected}
        if exact is not None:
            strata["residual_after_exact"] = selected & ~exact[:, column]
            strata["exact_available"] = selected & exact[:, column]

        for stratum, chosen in strata.items():
            reference_rows = observed if natural else chosen
            estimates = np.asarray(filled[chosen, column], dtype=float)
            if not np.isfinite(estimates).all():
                raise ValueError(f"Nonfinite imputed values for {scenario}, {method}, {sensor}")

            records.append({
                "fold": fold,
                "scenario": scenario,
                "group": inputs.attrs.get("sparse_group", {}).get(sensor, scenario),
                "method": method,
                "seed": seed,
                "sensor": sensor,
                "stratum": stratum,
                "comparison": "unpaired_natural" if natural else "paired_hidden",
                "reference": np.asarray(reference[reference_rows, column], dtype=float),
                "estimates": estimates,
            })

    return records


def _spread(values: np.ndarray) -> tuple[float, float, float]:
    """Return mean, sample SD and interquartile range."""

    if values.size == 0:
        return np.nan, np.nan, np.nan

    sd = float(np.std(values, ddof=1)) if values.size >= 2 else np.nan
    quartiles = np.quantile(values, [0.25, 0.75])

    return float(np.mean(values)), sd, float(quartiles[1] - quartiles[0])


def pool_outage_diagnostics(records: list[dict] | pd.DataFrame) -> pd.DataFrame:
    """Pool validation vectors within sensor, scenario and seed before calculating ratios."""

    frame = pd.DataFrame(records)
    keys = ["scenario", "group", "method", "seed", "sensor", "stratum", "comparison"]
    rows = []
    if frame.empty:
        return pd.DataFrame()

    for identifiers, subset in frame.groupby(keys, dropna=False, sort=False):
        if subset["fold"].duplicated().any():
            raise ValueError("Duplicate sensor diagnostic for a fold, method and scenario")

        reference = np.concatenate(subset["reference"].to_list())
        estimates = np.concatenate(subset["estimates"].to_list())
        observed_mean, observed_sd, observed_iqr = _spread(reference)
        filled_mean, filled_sd, filled_iqr = _spread(estimates)
        paired = subset["comparison"].iloc[0] == "paired_hidden"
        error = estimates - reference if paired else np.array([])

        row = dict(zip(keys, identifiers))
        row.update({
            "folds": len(subset),
            "n_reference": len(reference),
            "n_estimates": len(estimates),
            "reference_mean": observed_mean,
            "imputed_mean": filled_mean,
            "reference_sd": observed_sd,
            "imputed_sd": filled_sd,
            "sd_ratio": filled_sd / observed_sd if observed_sd > 0 else np.nan,
            "reference_iqr": observed_iqr,
            "imputed_iqr": filled_iqr,
            "iqr_ratio": filled_iqr / observed_iqr if observed_iqr > 0 else np.nan,
            "mae": np.abs(error).mean() if error.size else np.nan,
            "rmse": np.sqrt(np.mean(np.square(error))) if error.size else np.nan,
        })
        rows.append(row)

    return pd.DataFrame(rows)


def summarize_outage_groups(pooled: pd.DataFrame) -> pd.DataFrame:
    """Summarize sensor-wise scale ratios without mixing measurements in different units."""

    keys = ["scenario", "group", "method", "seed", "stratum", "comparison"]
    return pooled.groupby(keys, dropna=False, as_index=False).agg(
        sensors=("sensor", "size"),
        sensors_with_sd_ratio=("sd_ratio", "count"),
        sensors_with_iqr_ratio=("iqr_ratio", "count"),
        n_estimates=("n_estimates", "sum"),
        median_sensor_sd_ratio=("sd_ratio", "median"),
        median_sensor_iqr_ratio=("iqr_ratio", "median"),
    )
