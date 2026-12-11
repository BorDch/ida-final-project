"""Check the published freeze and aggregate without importing model code."""

import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EVALUATION = ROOT / "docs/final_evaluation"


def read_json(path: Path) -> dict:

    return json.loads(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:

    if not condition:
        raise ValueError(message)


def digest(relative_path: str) -> str:

    path = (ROOT / relative_path).resolve()
    require(path.is_relative_to(ROOT), f"Path outside checkout: {relative_path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_close(actual: float, expected: float, name: str) -> None:

    require(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12),
            f"Inconsistent aggregate value: {name}")


def verify() -> None:
    """Check file identity, split membership, and aggregate metric identities."""

    freeze_path = EVALUATION / "frozen_e02.json"
    freeze = read_json(freeze_path)
    result = read_json(EVALUATION / "holdout_aggregate.json")
    sealed_hash, sealed_name = (EVALUATION / "frozen_e02.sha256").read_text().split()
    require(sealed_name == freeze_path.name, "Unexpected manifest seal target")
    require(sealed_hash == result["manifest_sha256"]
            == digest(str(freeze_path.relative_to(ROOT))), "Manifest seal mismatch")
    for row in (EVALUATION / "DELIVERY_SHA256.txt").read_text().splitlines():
        expected, relative = row.split(maxsplit=1)
        require(digest(relative) == expected, f"Delivery checksum mismatch: {relative}")
    for relative, expected in freeze["inputs_sha256"].items():
        require(digest(relative) == expected, f"Frozen input checksum mismatch: {relative}")

    source = read_json(ROOT / "data/manifest.json")
    split_spec = freeze["split"]
    split_path = split_spec["path"]
    require(source["split_file"] == split_path
            and source["split_sha256"] == digest(split_path)
            and source["files"] == freeze["raw_files_sha256"], "Data identity mismatch")
    split = read_json(ROOT / split_path)
    development = split[split_spec["development_key"]]
    holdout = split[split_spec["holdout_key"]]
    n, failures = result["n"], result["failures"]
    require(len(development) == split_spec["development_n"]
            and len(holdout) == split_spec["holdout_n"] == n
            and len(development) + n == source["observations"]
            and set(development + holdout) == set(range(source["observations"])),
            "Split membership or size mismatch")

    candidate = freeze["candidate"]
    archive = read_json(ROOT / "portable_evidence/results/experiments/deep_validation_001"
                        / "candidate_configurations.json")
    encoded = json.dumps(candidate, sort_keys=True, separators=(",", ":")).encode()
    require(candidate == archive["E02"]
            and hashlib.sha256(encoded).hexdigest() == freeze["candidate_sha256"],
            "E02 configuration mismatch")

    require(0 < failures < n and 0 <= result["ap"] <= 1 and 0 <= result["roc_auc"] <= 1,
            "Invalid holdout counts or ranking metric bounds")
    check_close(result["prevalence"], failures / n, "prevalence")
    check_close(result["ap_over_prevalence"], result["ap"] / (failures / n),
                "AP / prevalence")
    percentages = freeze["review"]["percentages"]
    require([b["percent"] for b in result["budgets"]] == percentages,
            "Unexpected review budgets")
    for budget in result["budgets"]:
        count = (budget["percent"] * n + 99) // 100
        found = budget["found"]
        require(budget["reviewed"] == count and 0 <= found <= min(count, failures)
                and budget["passes_reviewed"] == count - found <= n - failures
                and budget["missed"] == failures - found, "Invalid review counts")
        check_close(budget["precision"], found / count, "budget precision")
        check_close(budget["recall"], found / failures, "budget recall")
        check_close(budget["expected_random"], count * failures / n, "random review expectation")

    thresholds = freeze["classification"]["thresholds"]
    require(result["thresholds"].keys() == thresholds.keys(), "Unexpected cutoffs")
    for policy, metrics in result["thresholds"].items():
        require(metrics["threshold"] == thresholds[policy], f"Cutoff changed: {policy}")
        tp, fp, tn, fn = (metrics[name] for name in ("tp", "fp", "tn", "fn"))
        require(min(tp, fp, tn, fn) >= 0 and tp + fn == failures
                and tn + fp == n - failures, f"Invalid confusion counts: {policy}")
        recall, specificity = tp / failures, tn / (n - failures)
        check_close(metrics["precision"], tp / (tp + fp) if tp + fp else 0.0, "precision")
        check_close(metrics["recall"], recall, "recall")
        check_close(metrics["specificity"], specificity, "specificity")
        check_close(metrics["f1"], 2 * tp / (2 * tp + fp + fn), "F1")
        check_close(metrics["balanced_accuracy"], (recall + specificity) / 2, "balanced accuracy")

    print(f"Published E02 checks passed: {n} units, {failures} failures, "
          f"AP {result['ap']:.4f}, ROC-AUC {result['roc_auc']:.4f}")
    print("Checked sealed files and aggregate identities. AP and AUC were read from the saved result.")


if __name__ == "__main__":
    try:
        verify()
    except (ValueError, KeyError, TypeError, OSError) as error:
        raise SystemExit(f"Release verification failed: {error}") from error
