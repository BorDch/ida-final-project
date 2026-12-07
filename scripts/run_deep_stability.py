"""Three prespecified repeated development CV seeds for ensemble stability."""

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from secom_baselines.batch2_engine import build_pipeline
from run_deep_validation import ROOT, candidates, load_development, update_manifest


def main() -> None:
    """Assess ranking variation without expanding the candidate search."""

    X, y, _, development, _ = load_development()
    selected = candidates()
    started = time.monotonic()
    records = []
    predictions = []
    for seed in (11, 23, 37):
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (train, valid) in enumerate(folds.split(X, y), start=1):
            for candidate_id in ("E02", "E05", "R03"):
                model = build_pipeline(selected[candidate_id])
                fit_start = time.monotonic()
                model.fit(X.iloc[train], y.iloc[train])
                scores = model.predict_proba(X.iloc[valid])[:, 1]
                records.append({"seed": seed, "fold": fold,
                                "candidate_id": candidate_id,
                                "ap": float(average_precision_score(y.iloc[valid], scores)),
                                "fit_predict_seconds": time.monotonic() - fit_start,
                                "validation_positive": int(y.iloc[valid].sum())})
                for index, label, score in zip(development[valid], y.iloc[valid], scores):
                    predictions.append({"seed": seed, "fold": fold,
                                        "candidate_id": candidate_id,
                                        "row_index": int(index), "y_true": int(label),
                                        "score": float(score)})
        print(f"stability seed {seed} complete", flush=True)
    pd.DataFrame(records).to_csv(ROOT / "stability_folds.csv", index=False)
    pd.DataFrame(predictions).to_csv(ROOT / "stability_oof.csv", index=False,
                                     float_format="%.17g")
    (ROOT / "stability_meta.json").write_text(json.dumps({
        "experiment_id": "deep_stability_v1", "seeds": [11, 23, 37],
        "elapsed_seconds": time.monotonic() - started,
        "dependent_assessments": True,
    }, indent=2) + "\n")
    update_manifest(6, completed=True)


if __name__ == "__main__":
    main()
