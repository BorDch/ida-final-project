from pathlib import Path

from secom_baselines.data import load_verified_data
from secom_baselines.experiment import run_cv, split_indices, write_results

project_root = Path(__file__).resolve().parents[1]

features, target, _timestamps, manifest = load_verified_data(
    project_root / "data" / "raw",
    project_root / "data" / "manifest.json",
)

development, holdout = split_indices(
    target,
    project_root / "data" / "splits" / "indices.json",
    manifest["split_sha256"],
)

folds, summary, oof = run_cv(features, target, development, holdout)
write_results(folds, summary, oof, project_root / "results")

print(summary.to_string(index=False))
