"""Render the notebook's development-only missingness figure for report review."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from secom_baselines.data import load_verified_data
from secom_baselines.experiment import split_indices


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/experiments/igor_notebook_15/eda_missingness.png"


def main() -> None:
    """Recreate notebook cell 22 from verified development rows alone."""

    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    features, target, timestamps, manifest = load_verified_data(
        ROOT / "data/raw", ROOT / "data/manifest.json"
    )
    development, _ = split_indices(
        target, ROOT / "data/splits/indices.json", manifest["split_sha256"]
    )
    sensors = features.iloc[development]
    missing = sensors.isna()
    rate = missing.mean()
    month = pd.to_datetime(
        timestamps.iloc[development], format="%d/%m/%Y %H:%M:%S"
    ).dt.to_period("M")
    groups = {}
    for sensor in rate.index[rate.gt(0)]:
        pattern = np.packbits(missing[sensor].to_numpy()).tobytes()
        groups.setdefault(pattern, []).append(sensor)

    representatives = {members[0]: members for members in groups.values()}
    ordered = sorted(representatives, key=lambda sensor: (-rate[sensor], sensor))
    bins = [-.01, 0, .05, .20, .50, .80, 1]
    labels = ["Complete", ">0–5%", ">5–20%", ">20–50%", ">50–80%", ">80%"]
    counts = pd.cut(rate, bins, labels=labels).value_counts(sort=False)
    monthly = missing[ordered[:8]].groupby(month).mean().T
    months = month.value_counts().sort_index()
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(12, 4.7), layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.6]},
    )
    bars = left.barh(counts.index, counts, color="#357390")
    left.invert_yaxis()
    left.bar_label(bars, padding=4)
    left.set(
        xlabel="Number of sensors", title="Missing fraction per sensor",
        xlim=(0, counts.max() * 1.16),
    )
    right.imshow(monthly, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    right.set_xticks(
        range(len(months)),
        [f"{date.strftime('%b')}\n(n={n})" for date, n in months.items()],
    )
    right.set_yticks(
        range(len(monthly)),
        [f"{sensor} ({len(representatives[sensor])} sensors)"
         for sensor in monthly.index],
    )
    right.set_title("Units missing each sensor group")
    for row in range(len(monthly)):
        for column in range(len(months)):
            value = monthly.iat[row, column]
            right.text(
                column, row, f"{value:.0%}", ha="center", va="center",
                color="white" if value > .55 else "#162e40",
            )

    figure.savefig(OUTPUT, dpi=180)
    plt.close(figure)
    print(OUTPUT)


if __name__ == "__main__":
    main()
