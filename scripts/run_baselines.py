from pathlib import Path

from secom_baselines.data import load_verified_data
from secom_baselines.experiment import run_cv, split_indices, write_results

root = Path(__file__).resolve().parents[1]
X, y, _timestamps, manifest = load_verified_data(root / "data" / "raw", root / "data" / "manifest.json")
development, holdout = split_indices(
    y, root / "data" / "splits" / "indices.json", manifest["split_sha256"]
)
folds, summary, oof = run_cv(X, y, development, holdout)
write_results(folds, summary, oof, root / "results")
print(summary.to_string(index=False))
