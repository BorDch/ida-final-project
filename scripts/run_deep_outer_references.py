"""Fit frozen candidate references on nested outer folds for paired diagnostics."""

import json
import time

import numpy as np
import pandas as pd

from secom_baselines.batch2_engine import build_pipeline
from run_deep_validation import ROOT, ORDER, candidates, fold_metrics, load_development


def main() -> None:
    """Score every prespecified candidate without changing nested selection."""

    X, y, _, development, _ = load_development()
    by_id = {int(index): position for position, index in enumerate(development)}
    selected = candidates()
    fold_rows = []
    predictions = []
    started = time.monotonic()
    for number in range(1, 6):
        plan = json.loads((ROOT / f"nested_fold_{number}_plan.json").read_text())
        train = [by_id[index] for index in plan["outer_train_ids"]]
        valid = [by_id[index] for index in plan["outer_validation_ids"]]
        truth = y.iloc[valid].to_numpy()
        ids = development[valid]
        for candidate_id in ORDER:
            model = build_pipeline(selected[candidate_id])
            start = time.monotonic()
            model.fit(X.iloc[train], y.iloc[train])
            scores = model.predict_proba(X.iloc[valid])[:, 1]
            decisions = model.predict(X.iloc[valid])
            metrics = fold_metrics(truth, scores, decisions, ids)
            fold_rows.append({"outer_fold": number, "candidate_id": candidate_id,
                              "fit_predict_seconds": time.monotonic() - start,
                              **metrics})
            for index, label, score in zip(ids, truth, scores):
                predictions.append({"outer_fold": number, "candidate_id": candidate_id,
                                    "row_index": int(index), "y_true": int(label),
                                    "score": float(score)})
        print(f"fixed outer reference fold {number} complete", flush=True)
    pd.DataFrame(fold_rows).to_csv(ROOT / "outer_reference_folds.csv", index=False)
    pd.DataFrame(predictions).to_csv(ROOT / "outer_reference_oof.csv", index=False,
                                     float_format="%.17g")
    (ROOT / "outer_reference_meta.json").write_text(json.dumps({
        "experiment_id": "deep_fixed_outer_references_v1",
        "purpose": "paired diagnosis only; excluded from nested candidate selection",
        "elapsed_seconds": time.monotonic() - started,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
