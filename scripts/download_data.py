from pathlib import Path

from secom_baselines.data import download_raw, load_verified_data

project_root = Path(__file__).resolve().parents[1]
raw_dir = project_root / "data" / "raw"

download_raw(raw_dir)

features, target, timestamps, _manifest = load_verified_data(
    raw_dir,
    project_root / "data" / "manifest.json",
)

print(
    f"Validated {features.shape[0]} rows, {features.shape[1]} predictors, "
    f"{target.sum()} failures, {features.isna().sum().sum()} missing cells, "
    f"{len(timestamps)} timestamps"
)
