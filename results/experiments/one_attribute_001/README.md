# One-attribute threshold classifiers (development data only)

Produced by `scripts/run_one_attribute_classifiers.py` using the rule fitter in
`src/secom_baselines/one_attribute.py`. Command:

    PYTHONPATH=src python scripts/run_one_attribute_classifiers.py --raw-dir <verified data/raw>

## Protocol

- Data: verified UCI SECOM files (SHA-256 in `fingerprint.json`). Only the 1253
  development rows of `data/splits/indices.json` are used. The 314 holdout rows
  are dropped before any fitting and are never scored.
- Folds: the five exploratory `StratifiedKFold(shuffle=True, random_state=42)` folds.
  The script checks that each fold's validation rows match `results/oof_probabilities.csv`.
- For each of the 590 sensors and each fold, using training rows only:
  1. Compute the median of the observed values and use it to fill missing values in
     both training and validation rows. A sensor that is entirely missing or constant
     after imputation is skipped and listed in `skipped_sensors.csv`.
  2. Try every midpoint between consecutive distinct training values in both
     directions: "higher" predicts failure when the value is above the threshold, and
     "lower" when it is at or below it. Keep the rule with the highest training
     balanced accuracy. Ties go to the smaller threshold, then to "higher". The
     comparison uses exact integer arithmetic.
- Validation metrics: balanced accuracy, sensitivity and specificity of the thresholded
  rule, plus ROC-AUC and average precision (AP) of the signed imputed value, which is
  threshold-free.

## Honest estimate vs descriptive ranking

- `fold_selected.csv` and `fold_selected_summary.csv` hold the honest estimate. In each
  fold one sensor is chosen from the training rows alone, by two criteria:
  - `training_balanced_accuracy`: the best training balanced accuracy of the fitted rule.
  - `anova_f_classif`: the largest ANOVA F, the same choice as `SelectKBest(f_classif, k=1)`
    in the baseline `single_attribute_logistic`.

  Both criteria choose `sensor_103` in all five folds.
- `parity_single_attribute_logistic.csv` checks the AP and ROC-AUC of the ANOVA-selected
  rule against `results/cv_folds.csv`. These metrics depend only on ranking, so the two
  must match exactly. They do in all five folds.
- `sensor_summary.csv` ranks all sensors by mean validation balanced accuracy. This
  ranking is **descriptive only**. Choosing the best of 590 sensors by validation
  scores would be optimistically biased. The ranking and figures include only the 468
  sensors that are non-constant in all five folds. Six more sensors are constant in
  fold 2's training rows. 116 are constant in every fold.

## Reading `figures/roc_auc_histogram`

The distribution has two peaks with a dip at 0.5. Of the sensors whose mean validation
ROC-AUC is below 0.5, all but one chose different directions in different folds. These
behave like sensors with no signal. Training and validation rows partition one sample,
so a chance association in the training rows tends to appear reversed in the held-out
rows, and the training-chosen direction then scores below 0.5. Sensors with a
consistent direction stay above 0.5. This is a known negative bias of cross-validation
for uninformative features, not evidence of inverted signal.

## Files

| File | Content |
| --- | --- |
| `fold_sensor_results.csv` | One row per (fold, non-skipped sensor): median, direction, threshold, training balanced accuracy and validation metrics |
| `skipped_sensors.csv` | Skipped (fold, sensor) pairs and the reason |
| `sensor_summary.csv` | Per-sensor fold mean and sample SD, with descriptive rank |
| `fold_selected.csv`, `fold_selected_summary.csv` | Honest fold-selected estimate |
| `parity_single_attribute_logistic.csv` | Parity check against the verified baseline |
| `fingerprint.json` | Input, code and package fingerprints |
| `figures/roc_auc_histogram.{pdf,png}` | Mean validation ROC-AUC over the 468 sensors |
| `figures/top15_balanced_accuracy.{pdf,png}` | Top 15 by mean validation balanced accuracy, with fold values and SD |
