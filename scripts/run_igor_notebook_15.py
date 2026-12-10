"""Audit Igor's notebook exports and compare fixed development-fold classifiers."""

import argparse
import ast
import hashlib
import io
import json
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from secom_baselines.batch_engine import candidate_specs
from secom_baselines.data import load_verified_data
from secom_baselines.experiment import split_indices


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "evidence_16/igor/notebook.ipynb"
ARCHIVE = ROOT / "incoming/igor/imputed.zip"
REFERENCE = ROOT / "evidence_12/imputation/median_variants"


def sha256(content: bytes) -> str:

    return hashlib.sha256(content).hexdigest()


def notebook_functions() -> dict:
    """Compile only the three preprocessing definitions from the supplied notebook."""

    notebook = json.loads(NOTEBOOK.read_text())
    definitions = []
    wanted = {"find_exact_donors", "copy_observed_donors", "fill_residual_gaps"}

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue

        tree = ast.parse("".join(cell["source"]))
        definitions.extend(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in wanted
        )

    assert {node.name for node in definitions} == wanted
    namespace = {
        "np": np, "pd": pd, "SimpleImputer": SimpleImputer,
        "StandardScaler": StandardScaler, "KNNImputer": KNNImputer,
    }
    module = ast.fix_missing_locations(ast.Module(body=definitions, type_ignores=[]))
    exec(compile(module, str(NOTEBOOK), "exec"), namespace)
    return namespace


def main(output: Path, *, verify_matrices_only: bool = False) -> None:
    """Write new audit evidence only after validating all supplied fold matrices."""

    if not verify_matrices_only and output.exists():
        raise FileExistsError(f"No-clobber output exists: {output}")

    functions = notebook_functions()
    features, target, _, manifest = load_verified_data(
        ROOT / "data/raw", ROOT / "data/manifest.json"
    )
    development, holdout = split_indices(
        target, ROOT / "data/splits/indices.json", manifest["split_sha256"]
    )
    sensors = features.iloc[development]
    labels = target.iloc[development]
    plans = list(StratifiedKFold(
        n_splits=5, shuffle=True, random_state=42
    ).split(sensors, labels))
    specs = {item["name"]: item["parameters"] for item in candidate_specs()}
    classifiers = {
        "F12_logistic_l2_c1": (LogisticRegression, specs["logistic_l2_c1"]),
        "E02_extra_trees_200_leaf2": (
            ExtraTreesClassifier, specs["extra_trees_200_leaf2"]
        ),
    }
    reference_configuration = json.loads((REFERENCE / "configuration.json").read_text())
    assert reference_configuration["classifiers"] == {
        name: parameters for name, (_, parameters) in classifiers.items()
    }
    assert reference_configuration["development_rows"] == development.tolist()
    fold_records = []
    prediction_records = []
    audit_records = []

    provenance = json.loads((NOTEBOOK.parent.parent / "provenance.json").read_text())
    assert sha256(ARCHIVE.read_bytes()) == provenance["archive_sha256"]

    with ZipFile(ARCHIVE) as archive:
        names = set(archive.namelist())
        expected = {
            f"imputed/sparse_knn/fold_{fold}.npz" for fold in range(1, 6)
        }
        assert expected <= names
        csv_content = archive.read(
            "imputed/sparse_knn/secom_development_imputed.csv"
        )
        assert sha256(csv_content) == (
            "692ed8590f5e099abf666978a90ffa20a66ec7fb952320c7f7e749703152993d"
        )
        combined = pd.read_csv(io.BytesIO(csv_content), float_precision="round_trip")
        assert combined.row_id.tolist() == development.tolist()
        assert list(combined.columns) == [
            "row_id", "fold_id", *sensors.columns, "label"
        ]
        assert combined.label.tolist() == labels.map({0: "pass", 1: "fail"}).tolist()
        original = sensors.to_numpy()
        observed = np.isfinite(original)
        complete = combined[sensors.columns].to_numpy()
        assert np.isfinite(complete).all()
        np.testing.assert_array_equal(complete[observed], original[observed])

        for fold, (train, validation) in enumerate(plans, start=1):
            with np.load(io.BytesIO(archive.read(
                f"imputed/sparse_knn/fold_{fold}.npz"
            ))) as saved:
                expected_keys = {
                    "feature_names", "sparse_mask", "X_train", "X_validation",
                    "y_train", "y_validation", "row_id_train", "row_id_validation",
                }
                assert set(saved.files) == expected_keys
                np.testing.assert_array_equal(saved["feature_names"], sensors.columns)
                np.testing.assert_array_equal(saved["row_id_train"], development[train])
                np.testing.assert_array_equal(
                    saved["row_id_validation"], development[validation]
                )
                assert not set(saved["row_id_train"]) & set(holdout)
                assert not set(saved["row_id_validation"]) & set(holdout)
                np.testing.assert_array_equal(saved["y_train"], labels.iloc[train])
                np.testing.assert_array_equal(saved["y_validation"], labels.iloc[validation])

                training = sensors.iloc[train]
                preprocessing_started = time.monotonic()
                sparse = (training.isna().mean() > 0.5).to_numpy()
                np.testing.assert_array_equal(saved["sparse_mask"], sparse)
                donors = functions["find_exact_donors"](training)
                copied_train = functions["copy_observed_donors"](
                    training.to_numpy(), donors
                )
                median = SimpleImputer(
                    strategy="median", keep_empty_features=True
                ).fit(copied_train)
                present = np.isfinite(copied_train)
                maximum = np.max(
                    copied_train, axis=0, where=present, initial=-np.inf
                )
                minimum = np.min(
                    copied_train, axis=0, where=present, initial=np.inf
                )
                active = maximum > minimum
                scale = StandardScaler()
                neighbors = KNNImputer(n_neighbors=5, weights="uniform")
                if active.any():
                    scale.fit(copied_train[:, active])
                    neighbors.fit(scale.transform(copied_train[:, active]))

                reproduction_errors = {}
                for role, positions in (("train", train), ("validation", validation)):
                    raw = sensors.iloc[positions].to_numpy()
                    copied = functions["copy_observed_donors"](raw, donors)
                    reproduced = functions["fill_residual_gaps"](
                        copied, sparse, active, median, scale, neighbors
                    )
                    supplied = saved[f"X_{role}"]
                    assert np.isfinite(supplied).all()
                    np.testing.assert_array_equal(
                        supplied[np.isfinite(raw)], raw[np.isfinite(raw)]
                    )
                    np.testing.assert_allclose(
                        supplied, reproduced, rtol=1e-11, atol=1e-11
                    )
                    reproduction_errors[role] = float(np.max(
                        np.abs(supplied - reproduced)
                    ))
                    if role == "validation":
                        np.testing.assert_allclose(
                            combined.loc[combined.fold_id == fold, sensors.columns],
                            supplied[np.argsort(development[validation])],
                            rtol=1e-11, atol=1e-11,
                        )

                preprocessing_seconds = time.monotonic() - preprocessing_started

                audit_records.append({
                    "fold": fold, "sparse_sensors": int(sparse.sum()),
                    "donor_targets": len(donors),
                    "active_sensors": int(active.sum()),
                    "train_rows": len(train), "validation_rows": len(validation),
                    "max_reproduction_error": max(reproduction_errors.values()),
                    "preprocessing_seconds": preprocessing_seconds,
                })

                if verify_matrices_only:
                    continue

                for name, (estimator_class, parameters) in classifiers.items():
                    started = time.monotonic()
                    pipeline = Pipeline([
                        ("filter", VarianceThreshold()),
                        ("scale", StandardScaler()),
                        ("classifier", estimator_class(**parameters)),
                    ])
                    pipeline.fit(saved["X_train"], saved["y_train"])
                    scores = pipeline.predict_proba(saved["X_validation"])[:, 1]
                    elapsed = time.monotonic() - started
                    truth = saved["y_validation"]
                    predicted = (scores >= 0.5).astype(int)
                    tn, fp, fn, tp = confusion_matrix(
                        truth, predicted, labels=[0, 1]
                    ).ravel()
                    fold_records.append({
                        "variant": "igor_donor_sparse_knn_median",
                        "classifier": name, "fold": fold,
                        "ap": average_precision_score(truth, scores),
                        "roc_auc": roc_auc_score(truth, scores),
                        "tn": int(tn), "fp": int(fp),
                        "fn": int(fn), "tp": int(tp),
                        "runtime_seconds": elapsed,
                    })
                    prediction_records.extend({
                        "variant": "igor_donor_sparse_knn_median",
                        "classifier": name, "fold": fold,
                        "row_id": int(row_id), "y_true": int(label),
                        "score_hex": float(score).hex(),
                        "prediction": int(prediction),
                    } for row_id, label, score, prediction in zip(
                        saved["row_id_validation"], truth, scores, predicted
                    ))

    if verify_matrices_only:
        print(json.dumps(audit_records, indent=2))
        return

    output.mkdir(parents=True)
    pd.DataFrame(audit_records).to_csv(output / "preprocessing_audit.csv", index=False)
    pd.DataFrame(fold_records).to_csv(output / "fold_metrics.csv", index=False)
    pd.DataFrame(prediction_records).to_csv(output / "predictions.csv", index=False)
    configuration = {
        "notebook_sha256": next(
            item["original_sha256"] for item in provenance["files"]
            if item["copy"] == "evidence_16/igor/notebook.ipynb"
        ),
        "published_notebook_sha256": sha256(NOTEBOOK.read_bytes()),
        "archive_sha256": sha256(ARCHIVE.read_bytes()),
        "raw_sha256": manifest["files"],
        "split_sha256": manifest["split_sha256"],
        "classifiers": {name: parameters for name, (_, parameters) in classifiers.items()},
        "folds": "StratifiedKFold(5, shuffle=True, random_state=42)",
        "threshold": 0.5,
        "source": "Executed preprocessing definitions from notebook cells 6 and 8",
        "baseline": str(REFERENCE.relative_to(ROOT)),
    }
    (output / "configuration.json").write_text(json.dumps(configuration, indent=2) + "\n")
    print(f"Verified {len(audit_records)} folds; wrote {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "results/experiments/igor_notebook_15",
    )
    parser.add_argument("--verify-matrices-only", action="store_true")
    arguments = parser.parse_args()
    main(arguments.output, verify_matrices_only=arguments.verify_matrices_only)
