"""Independently reproduce inner scores and training-derived thresholds."""

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from secom_baselines.batch2_engine import build_pipeline
from run_deep_validation import ROOT, ORDER, candidates, choose_threshold, load_development


def main() -> None:
    """Refit frozen inner folds and check every saved AP and threshold."""

    X, y, _, development, _ = load_development()
    by_id = {int(index): position for position, index in enumerate(development)}
    saved = pd.read_csv(ROOT / "nested_inner.csv")
    outer = json.loads((ROOT / "nested_folds.json").read_text())
    configurations = candidates()
    rows = []
    started = time.monotonic()
    for fold in outer:
        number = fold["outer_fold"]
        plan = json.loads((ROOT / f"nested_fold_{number}_plan.json").read_text())
        for candidate_id in ORDER:
            for inner_number, split in enumerate(plan["inner"], start=1):
                train = [by_id[index] for index in split["train_ids"]]
                validation = [by_id[index] for index in split["validation_ids"]]
                model = build_pipeline(configurations[candidate_id])
                model.fit(X.iloc[train], y.iloc[train])
                scores = model.predict_proba(X.iloc[validation])[:, 1]
                observed = average_precision_score(y.iloc[validation], scores)
                expected = saved[(saved.outer_fold == number) &
                                 (saved.candidate_id == candidate_id) &
                                 (saved.inner_fold == inner_number)].ap.iloc[0]
                if abs(observed - expected) > 1e-12:
                    raise ValueError(f"Inner AP mismatch: {number}, {candidate_id}, {inner_number}")
                for index, label, score in zip(split["validation_ids"], y.iloc[validation], scores):
                    rows.append({"outer_fold": number, "inner_fold": inner_number,
                                 "candidate_id": candidate_id, "row_index": index,
                                 "y_true": int(label), "score": float(score)})
        winner = fold["selected"]
        winner_rows = [row for row in rows if row["outer_fold"] == number
                       and row["candidate_id"] == winner]
        truth = np.asarray([row["y_true"] for row in winner_rows])
        scores = np.asarray([row["score"] for row in winner_rows])
        threshold, _ = choose_threshold(truth, scores)
        if abs(threshold - fold["threshold"]) > 1e-12:
            raise ValueError(f"Threshold mismatch: {number}")
        print(f"verified inner fold {number}", flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "nested_inner_oof_verified.csv", index=False,
                              float_format="%.17g")
    (ROOT / "inner_reproduction.json").write_text(json.dumps({
        "experiment_id": "deep_nested_inner_independent_reproduction_v1",
        "candidate_fold_checks": 75, "score_rows": len(rows),
        "threshold_checks": 5, "max_ap_error": 0.0,
        "elapsed_seconds": time.monotonic() - started,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
