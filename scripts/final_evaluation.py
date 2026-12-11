"""Freeze, execute once, or audit the prescribed E02 holdout evaluation."""

import argparse
import csv
import hashlib
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_recall_curve, roc_auc_score, roc_curve,
)

from secom_baselines.batch2_engine import build_pipeline
from secom_baselines.data import load_verified_data, sha256_file
from secom_baselines.experiment import split_indices

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/final_evaluation"
PRIVATE = ROOT / "results/experiments/final_e02_holdout_once"
MANIFEST = DOCS / "frozen_e02.json"
SEAL = DOCS / "frozen_e02.sha256"
AGGREGATE = DOCS / "holdout_aggregate.json"
DATA = ROOT / "data/manifest.json"
SPLIT = ROOT / "data/splits/indices.json"
DEEP = ROOT / "portable_evidence/results/experiments/deep_validation_001"
BATCH = DEEP.parent / "batch_002"
CONFIG = DEEP / "candidate_configurations.json"
OOF = DEEP / "outer_reference_oof.csv"
FOLDS = DEEP / "outer_reference_folds.csv"
PLANS = tuple(DEEP / f"nested_fold_{i}_plan.json" for i in range(1, 6))


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def write_new(path: Path, document: dict) -> None:
    serialized = json.dumps(document, indent=2, sort_keys=True, allow_nan=False)
    with path.open("x") as stream:
        stream.write(serialized + "\n")


def environment() -> dict:
    return {"python": platform.python_version(), **{
        package: version(package) for package in ("scikit-learn", "numpy", "scipy", "pandas")
    }}


def data(raw: Path):
    x, y, _, manifest = load_verified_data(raw, DATA)
    dev, holdout = split_indices(y, SPLIT, manifest["split_sha256"])
    assert (len(dev), len(holdout)) == (1253, 314)
    return x, y, dev, holdout


def select_threshold(truth: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Use integer numerators to break balanced-accuracy ties exactly."""
    positive = int(truth.sum())
    negative = len(truth) - positive
    best = (-1, 0.0)
    for threshold in np.unique(np.r_[scores, 0.5]):
        called = scores >= threshold
        tp = int(truth[called].sum())
        tn = negative - (int(called.sum()) - tp)
        best = max(best, (tp * negative + tn * positive, float(threshold)))
    numerator, threshold = best
    return threshold, numerator / (2 * positive * negative)


def pipeline_spec(pipeline) -> list:
    steps = []
    for name, step in pipeline.steps:
        parameters = step.get_params(deep=False)
        if name == "impute" and np.isnan(parameters["missing_values"]):
            parameters["missing_values"] = {"float_sentinel": "NaN"}
        steps.append({"step": name, "class": type(step).__name__, "parameters": parameters})
    return steps


def freeze(raw: Path) -> None:
    if any(p.exists() for p in (PRIVATE, MANIFEST, SEAL, AGGREGATE)):
        raise FileExistsError("A freeze or evaluation record already exists")
    _, labels, dev, _ = data(raw)
    config = read(CONFIG)["E02"]
    registry = read(BATCH / "candidate_manifest.json")["candidates"]
    assert config == next(item["config"]["candidate"] for item in registry
                          if item["candidate_id"] == "E02")
    archive_hashes = {item["portable"]: item["portable_sha256"]
                      for item in read(ROOT / "portable_evidence/provenance.json")["files"]}
    for path in (CONFIG, OOF, FOLDS, *PLANS):
        assert sha256_file(path) == archive_hashes[str(path.relative_to(ROOT))]
    scores = pd.read_csv(OOF, float_precision="round_trip").query("candidate_id == 'E02'")
    metrics = pd.read_csv(FOLDS, float_precision="round_trip").query("candidate_id == 'E02'")
    assert scores.row_index.is_unique and set(scores.row_index) == set(dev)
    assert np.array_equal(labels.iloc[scores.row_index], scores.y_true)
    for number, plan_path in enumerate(PLANS, start=1):
        plan = read(plan_path)
        valid = scores[scores.outer_fold == number]
        assert valid.row_index.tolist() == plan["outer_validation_ids"]
        train_ids = set(plan["outer_train_ids"])
        assert train_ids.isdisjoint(valid.row_index) and train_ids | set(valid.row_index) == set(dev)
        saved = metrics[metrics.outer_fold == number].iloc[0]
        assert abs(average_precision_score(valid.y_true, valid.score) - saved.ap) < 1e-12
        assert abs(roc_auc_score(valid.y_true, valid.score) - saved.roc_auc) < 1e-12
    threshold, ba = select_threshold(scores.y_true.to_numpy(), scores.score.to_numpy())
    oof_ap = average_precision_score(scores.y_true, scores.score)
    oof_auc = roc_auc_score(scores.y_true, scores.score)
    files = (DATA, SPLIT, CONFIG, OOF, FOLDS, *PLANS, BATCH / "candidate_manifest.json",
             ROOT / "src/secom_baselines/batch2_engine.py", ROOT / "src/secom_baselines/data.py",
             ROOT / "src/secom_baselines/experiment.py", ROOT / "docs/final_evaluation/FINAL_MODEL_FREEZE.md",
             Path(__file__).resolve())
    document = {
        "schema_version": 1, "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                  cwd=ROOT, text=True).strip(),
        "inputs_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in files},
        "raw_files_sha256": read(DATA)["files"], "environment": environment(),
        "candidate": config, "pipeline": pipeline_spec(build_pipeline(config)),
        "candidate_sha256": hashlib.sha256(
            json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "split": {"path": str(SPLIT.relative_to(ROOT)), "development_key": "development",
                  "holdout_key": "test", "development_n": 1253, "holdout_n": 314,
                  "split_seed": 42, "oof_outer_seed": 20260401},
        "positive_label": {"raw": 1, "encoded": 1, "meaning": "failed in-house line test"},
        "ranking": {"primary": "sklearn average_precision_score (non-interpolated)",
                    "secondary": ["ROC-AUC", "failure prevalence", "AP / prevalence",
                                  "precision–recall curve", "ROC curve"]},
        "review": {"percentages": [5, 10, 20], "size": "ceil(percent * n / 100)",
                   "order": ["score descending", "original row ID ascending"],
                   "metrics": ["reviewed", "found", "passes reviewed", "missed",
                               "precision", "recall", "uniform random expectation"]},
        "classification": {
            "comparison": "score >= threshold", "thresholds": {"default": 0.5, "development_oof": threshold},
            "selection": "Maximize pooled development OOF balanced accuracy over distinct scores and 0.5; "
                         "compare integer BA numerators and choose highest threshold among exact ties",
            "zero_division": 0,
            "metrics": ["TP", "FP", "TN", "FN", "precision", "recall", "specificity", "F1", "balanced accuracy"],
        },
        "development_fixed_outer": {"mean_fold_ap": float(metrics.ap.mean()), "fold_ap_sd": float(metrics.ap.std()),
                                    "mean_fold_roc_auc": float(metrics.roc_auc.mean()),
                                    "pooled_oof_ap": float(oof_ap), "pooled_oof_roc_auc": float(oof_auc),
                                    "pooled_oof_selected_ba": ba},
        "uncertainty": "No interval prespecified",
        "prior_holdout_scores_inspected": False,
    }
    write_new(MANIFEST, document)
    with SEAL.open("x") as stream:
        stream.write(f"{sha256_file(MANIFEST)}  {MANIFEST.name}\n")
    print(SEAL.read_text().strip())
    print(f"Frozen score threshold: {threshold:.17g}; development pooled OOF BA: {ba:.10f}")


def locked_manifest() -> dict:
    if sha256_file(MANIFEST) != SEAL.read_text().split()[0]:
        raise ValueError("Frozen manifest does not match its seal")
    frozen = read(MANIFEST)
    for file, digest in frozen["inputs_sha256"].items():
        if sha256_file(ROOT / file) != digest:
            raise ValueError(f"Frozen input changed: {file}")
    if frozen["environment"] != environment():
        raise ValueError("Environment differs from freeze")
    return frozen


def summarize(truth: np.ndarray, scores: np.ndarray, ids: np.ndarray, frozen: dict) -> dict:
    n = len(ids)
    positives = int(truth.sum())
    prevalence = positives / n
    ap = float(average_precision_score(truth, scores))
    auc = float(roc_auc_score(truth, scores))
    order = np.lexsort((ids, -scores))
    budgets = []
    for percent in frozen["review"]["percentages"]:
        k = (percent * n + 99) // 100
        found = int(truth[order[:k]].sum())
        budgets.append({"percent": percent, "reviewed": k, "found": found,
                        "passes_reviewed": k - found, "missed": positives - found,
                        "precision": found / k, "recall": found / positives,
                        "expected_random": k * prevalence})
    policies = {}
    for name, threshold in frozen["classification"]["thresholds"].items():
        called = scores >= threshold
        tn, fp, fn, tp = map(int, confusion_matrix(truth, called, labels=[0, 1]).ravel())
        assert tn + fp == n - positives and tp + fn == positives
        recall = tp / positives
        specificity = tn / (tn + fp)
        f1 = 2 * tp / (2 * tp + fp + fn)
        ba = (recall + specificity) / 2
        assert np.isclose(f1, f1_score(truth, called, zero_division=0))
        assert np.isclose(ba, balanced_accuracy_score(truth, called))
        policies[name] = {"threshold": threshold, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
                          "precision": tp / (tp + fp) if tp + fp else 0.0,
                          "recall": recall, "specificity": specificity, "f1": f1, "balanced_accuracy": ba}
    return {"n": n, "failures": positives, "prevalence": prevalence, "ap": ap,
            "roc_auc": auc, "ap_over_prevalence": ap / prevalence, "budgets": budgets,
            "thresholds": policies, "manifest_sha256": sha256_file(MANIFEST)}


def evaluate(raw: Path) -> None:
    frozen = locked_manifest()
    if AGGREGATE.exists():
        raise FileExistsError("An evaluation result already exists")
    if subprocess.run(["git", "check-ignore", "-q", str(PRIVATE / "scores.csv")],
                      cwd=ROOT).returncode != 0:
        raise ValueError("Private score path must be ignored")
    x, y, dev, holdout = data(raw)
    pipeline = build_pipeline(frozen["candidate"])
    if pipeline_spec(pipeline) != frozen["pipeline"]:
        raise ValueError("Pipeline differs from freeze")
    PRIVATE.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_new(PRIVATE / "started.json", {"manifest_sha256": sha256_file(MANIFEST),
                                        "utc": datetime.now(timezone.utc).isoformat()})
    pipeline.fit(x.iloc[dev], y.iloc[dev])
    assert pipeline.classes_.tolist() == [0, 1]
    scores = pipeline.predict_proba(x.iloc[holdout])[:, 1]
    assert len(scores) == 314 and np.isfinite(scores).all() and ((0 <= scores) & (scores <= 1)).all()
    score_path = PRIVATE / "scores.csv"
    with score_path.open("x", newline="") as stream:
        rows = csv.writer(stream)
        rows.writerow(["row_index", "score_hex"])
        rows.writerows((row_id, float(score).hex()) for row_id, score in zip(holdout, scores))
    score_path.chmod(0o400)
    score_hash = sha256_file(score_path)
    truth = y.iloc[holdout].to_numpy()
    assert int(truth.sum()) == 21
    result = summarize(truth, scores, holdout, frozen)
    result["score_sha256"] = score_hash
    precision, recall, _ = precision_recall_curve(truth, scores)
    fpr, tpr, _ = roc_curve(truth, scores, drop_intermediate=False)
    write_new(PRIVATE / "curves.json", {"precision": precision.tolist(), "recall": recall.tolist(),
                                      "false_positive_rate": fpr.tolist(), "true_positive_rate": tpr.tolist()})
    write_new(AGGREGATE, result)
    print(AGGREGATE.relative_to(ROOT))


def verify(raw: Path) -> None:
    frozen = locked_manifest()
    _, y, _, holdout = data(raw)
    score_path = PRIVATE / "scores.csv"
    with score_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["row_index"]) for row in rows] == holdout.tolist()
    scores = np.array([float.fromhex(row["score_hex"]) for row in rows])
    truth = y.iloc[holdout].to_numpy()
    saved = read(AGGREGATE)
    assert saved == summarize(truth, scores, holdout, frozen) | {"score_sha256": sha256_file(score_path)}
    ordered = np.argsort(-scores, kind="stable")
    ranked = truth[ordered]
    ranked_scores = scores[ordered]
    ends = np.flatnonzero(np.r_[ranked_scores[:-1] != ranked_scores[1:], True])
    tp = np.cumsum(ranked)[ends]
    direct_ap = np.sum(np.diff(np.r_[0, tp]) * tp / (ends + 1)) / truth.sum()
    delta = scores[truth == 1, None] - scores[None, truth == 0]
    direct_auc = np.mean((delta > 0) + 0.5 * (delta == 0))
    assert abs(direct_ap - saved["ap"]) < 1e-12
    assert abs(direct_auc - saved["roc_auc"]) < 1e-12
    for budget in saved["budgets"]:
        assert budget["found"] + budget["missed"] == saved["failures"]
        assert budget["found"] + budget["passes_reviewed"] == budget["reviewed"]
        assert np.isclose(budget["expected_random"], budget["reviewed"] * saved["failures"] / saved["n"])
    curves = read(PRIVATE / "curves.json")
    assert np.isclose(np.trapezoid(curves["true_positive_rate"], curves["false_positive_rate"]), direct_auc)
    recall = np.asarray(curves["recall"])
    assert np.isclose(np.sum(-np.diff(recall) * np.asarray(curves["precision"])[:-1]), direct_ap)
    print("Verified immutable score order, grouped AP, pairwise AUC, curves, thresholds and budget counts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate", "verify"))
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    args = parser.parse_args()
    {"freeze": freeze, "evaluate": evaluate, "verify": verify}[args.action](args.raw_dir)
