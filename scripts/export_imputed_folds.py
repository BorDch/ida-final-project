"""Export donor-first SECOM development folds for the sparse-KNN classification study."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from secom_baselines.data import load_verified_data
from secom_baselines.experiment import split_indices
from secom_imputers import DonorFirstImputer, training_donors



def export_development_csv(output: Path, features: pd.DataFrame, target: pd.Series) -> Path:
    """Join the five validation matrices in original row order and verify alignment."""

    pieces = []
    split = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold_id, (_, positions) in enumerate(split.split(features, target), start=1):
        with np.load(output / f"fold_{fold_id}.npz", allow_pickle=False) as fold:
            row_ids = fold["row_id_validation"]
            values = fold["X_validation"]
            original = features.iloc[positions].to_numpy()
            observed = np.isfinite(original)

            np.testing.assert_array_equal(row_ids, features.index[positions])
            np.testing.assert_array_equal(fold["feature_names"], features.columns)
            np.testing.assert_array_equal(fold["y_validation"], target.iloc[positions])
            np.testing.assert_array_equal(values[observed], original[observed])
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite imputed readings in fold {fold_id}")

            part = pd.DataFrame(values, columns=features.columns, index=row_ids)
            part.insert(0, "fold_id", fold_id)
            part["label"] = target.loc[row_ids].map({0: "pass", 1: "fail"})
            pieces.append(part)

    combined = pd.concat(pieces, verify_integrity=True).sort_index()
    np.testing.assert_array_equal(combined.index, features.index)
    destination = output / "secom_development_imputed.csv"
    temporary = destination.with_suffix(".csv.tmp")
    combined.to_csv(temporary, index_label="row_id")
    temporary.replace(destination)
    return destination


def main() -> None:
    """Save each train/validation pair using imputation learned on that fold's training rows."""

    root = Path(__file__).resolve().parents[1]
    features, target, _, manifest = load_verified_data(root / "data/raw", root / "data/manifest.json")
    development, _ = split_indices(target, root / manifest["split_file"], manifest["split_sha256"])
    features = features.iloc[development]
    target = target.iloc[development]

    pair_columns = ["fold", "sensor", "partner", "train_joint_observations", "train_exact_matches"]
    pairs = pd.read_csv(root / "results/imputation_study/donor_pairs.csv", usecols=pair_columns)
    output = root / "data/imputed/sparse_knn"
    output.mkdir(parents=True, exist_ok=True)
    split = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for fold, (train, validation) in enumerate(split.split(features, target), start=1):
        training = features.iloc[train]
        donors = training_donors(training, pairs.loc[pairs.fold == fold])
        sparse = training.isna().mean().gt(0.5).to_numpy()
        median = DonorFirstImputer("median", donors).fit(training.to_numpy())
        knn = DonorFirstImputer("knn", donors).fit(training.to_numpy())
        arrays = {"feature_names": features.columns.to_numpy(dtype=str), "sparse_mask": sparse}

        for role, positions in [("train", train), ("validation", validation)]:
            original = features.iloc[positions].to_numpy()
            filled = median.transform(original)
            filled[:, sparse] = knn.transform(original)[:, sparse]
            observed = np.isfinite(original)
            np.testing.assert_array_equal(filled[observed], original[observed])
            assert np.isfinite(filled).all()
            arrays[f"X_{role}"] = filled
            arrays[f"y_{role}"] = target.iloc[positions].to_numpy()
            arrays[f"row_id_{role}"] = features.index[positions].to_numpy()

        np.savez_compressed(output / f"fold_{fold}.npz", **arrays)

    export_development_csv(output, features, target)


if __name__ == "__main__":
    main()
