"""Chronological sensitivity checks on saved SECOM development rows only."""

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from secom_baselines.batch2_engine import build_pipeline
from run_deep_validation import ROOT, candidates, load_development, update_manifest


def chronological_windows(timestamps: pd.Series, row_ids: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Choose fixed quantile boundaries at whole timestamp groups."""

    parsed = pd.to_datetime(timestamps, format="%d/%m/%Y %H:%M:%S")
    order = np.lexsort((row_ids, parsed.to_numpy()))
    sorted_times = parsed.to_numpy()[order]
    boundaries = [int(np.searchsorted(sorted_times, sorted_times[int(q * len(order))],
                                      side="left")) for q in (0.6, 0.7, 0.8)]
    if len(set(boundaries)) != 3:
        raise ValueError("Temporal boundaries coincide")
    return order, list(zip(boundaries, boundaries[1:] + [len(order)]))


def main() -> None:
    """Fit E02, E05, and R03 on past observations for three later windows."""

    X, y, timestamps, development, _ = load_development()
    selected = candidates()
    order, windows = chronological_windows(timestamps, development)
    parsed = pd.to_datetime(timestamps, format="%d/%m/%Y %H:%M:%S")
    sorted_times = parsed.to_numpy()[order]
    records = []
    predictions = []
    started = time.monotonic()
    for window, (begin, end) in enumerate(windows, start=1):
        train = order[:begin]
        valid = order[begin:end]
        if sorted_times[begin - 1] >= sorted_times[begin]:
            raise ValueError("Repeated timestamp crosses training boundary")
        if len(valid) == 0 or y.iloc[valid].nunique() < 2:
            records.append({"window": window, "status": "skipped_class_degenerate",
                            "train_rows": len(train), "validation_rows": len(valid),
                            "validation_positive": int(y.iloc[valid].sum())})
            continue
        common = {"window": window, "status": "completed",
                  "train_rows": len(train), "validation_rows": len(valid),
                  "train_positive": int(y.iloc[train].sum()),
                  "validation_positive": int(y.iloc[valid].sum()),
                  "train_first": str(sorted_times[0]),
                  "train_last": str(sorted_times[begin - 1]),
                  "validation_first": str(sorted_times[begin]),
                  "validation_last": str(sorted_times[end - 1]),
                  "train_missing_fraction": float(X.iloc[train].isna().to_numpy().mean()),
                  "validation_missing_fraction": float(X.iloc[valid].isna().to_numpy().mean())}
        for candidate_id in ("E02", "E05", "R03"):
            model = build_pipeline(selected[candidate_id])
            fit_start = time.monotonic()
            model.fit(X.iloc[train], y.iloc[train])
            scores = model.predict_proba(X.iloc[valid])[:, 1]
            record = {**common, "candidate_id": candidate_id,
                      "ap": float(average_precision_score(y.iloc[valid], scores)),
                      "roc_auc": float(roc_auc_score(y.iloc[valid], scores)),
                      "fit_predict_seconds": time.monotonic() - fit_start}
            records.append(record)
            for index, label, score in zip(development[valid], y.iloc[valid], scores):
                predictions.append({"window": window, "candidate_id": candidate_id,
                                    "row_index": int(index), "y_true": int(label),
                                    "score": float(score)})
        print(f"temporal window {window} complete", flush=True)
    pd.DataFrame(records).to_csv(ROOT / "temporal_windows.csv", index=False)
    pd.DataFrame(predictions).to_csv(ROOT / "temporal_predictions.csv", index=False,
                                     float_format="%.17g")
    (ROOT / "temporal_meta.json").write_text(json.dumps({
        "experiment_id": "deep_temporal_v1", "elapsed_seconds": time.monotonic() - started,
        "boundaries": [int(begin) for begin, _ in windows],
        "repeated_timestamp_count": int(len(sorted_times) - len(np.unique(sorted_times)))
    }, indent=2) + "\n")
    update_manifest(5, completed=True)


if __name__ == "__main__":
    main()
