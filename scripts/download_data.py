from pathlib import Path

from secom_baselines.data import download_raw, load_verified_data

root = Path(__file__).resolve().parents[1]
raw = root / "data" / "raw"
download_raw(raw)
X, y, timestamps, _manifest = load_verified_data(raw, root / "data" / "manifest.json")
print(f"Validated {X.shape[0]} rows, {X.shape[1]} predictors, {y.sum()} failures, {X.isna().sum().sum()} missing cells, {len(timestamps)} timestamps")
