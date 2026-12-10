# SECOM deep validation — final scientific report

## Executive summary

The restricted nested procedure attained mean outer-fold AP **0.1926 ± 0.0309** and ROC-AUC **0.7141 ± 0.0492**. E03 was selected three times, E05 once and R03 once. No final winner is declared. Chronological validation was markedly weaker and had few failures per window.

## Scope and runtime

Completed Gates 0–7 on 1,253 development observations only. The 314-row holdout was neither fitted nor scored. Total measured session runtime at report generation: **494.4 seconds**. Exact candidate manifests, seeds, fold IDs, predictions, metrics, package versions and hashes are saved in this directory. The protocol was frozen before new fits.

## Nested procedure

| fold | selected | AP | ROC-AUC | TP | FP | threshold | tuned_TP | tuned_FP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | E05 | 0.1805 | 0.6408 | 0 | 0 | 0.0905 | 10 | 81 |
| 2 | R03 | 0.1699 | 0.6853 | 0 | 0 | 0.1773 | 9 | 68 |
| 3 | E03 | 0.1749 | 0.7494 | 0 | 0 | 0.1704 | 11 | 78 |
| 4 | E03 | 0.1921 | 0.746 | 0 | 0 | 0.2023 | 9 | 65 |
| 5 | E03 | 0.2458 | 0.7489 | 0 | 0 | 0.1766 | 12 | 80 |

Mean and sample SD above are per outer fold. Pooled OOF AP 0.1481 and ROC-AUC 0.6748 are descriptive. Selection frequency: {'E05': 1, 'R03': 1, 'E03': 3}. Earlier exploratory mean APs are E05 .2344, E03 .2340, E02 .2223 and R03 .2223; they used the same development observations for screening. Nested CV cannot undo that prior selection bias. See `02_NESTED_REPORT.md` for inner scores and interpretation.

## Dimensionality and operations

Development PCA retained 474 nonconstant features and had numerical rank 469. Provisional Kaiser/Broken Stick/condition rules chose markedly different dimensions; none improved mean fold AP over full-feature logistic in the executed comparison. See `03_DIMENSIONALITY_REPORT.md`. Fixed review budgets found 21 of 83 defects at top 10% across nested folds, while default decisions called none. Training-derived thresholds found defects but caused many false alarms. E05 sigmoid calibration diagnostics are in `04_OPERATIONAL_EVALUATION.md`.

## Temporal and optional stability

Chronological windows had 3, 7 and 16 failures and lower AP than exploratory random CV. Prevalence, missingness and date ranges are recorded in `05_TEMPORAL_ROBUSTNESS.md`. Repeated-seed results are in `06_STABILITY_REPORT.md`. Related folds are not independent samples.

## Integrity and limitations

Independent recomputation checked 1253 nested OOF rows, all outer fold AP/ROC-AUC/top-k/confusion results, 2506 calibration rows, temporal metrics, and all 415 Batch 002 fingerprints. Maximum checked metric difference: 0. No holdout prediction was produced. PCA conventions remain provisional without course notes. Five related outer folds and small positive counts limit uncertainty claims. Calibration and thresholds are exploratory. No statistical significance or causal sensor claim follows.

## Recommendations for final study

Review the protocol, Igor's separate integration results, and the operational inspection objective before freezing a final workflow. Confirm the course-specific Broken Stick and Condition Number 10 definitions. Investigate temporal transport with more production-period data if available. Do not evaluate the final holdout yet. Suggested IDA figures: nested fold AP and selection table; PCA scree and cumulative variance; review-budget tradeoff; E05 reliability diagram; chronological window AP with failure counts.

## Human decisions remaining

Final workflow and operating objective; lecturer's dimensionality conventions; relevance of prospective chronological prediction; whether and when a once-only holdout protocol is approved.

## Final verification addendum

The 75 inner candidate-fold fits were independently reproduced from saved IDs and configurations. All inner AP values and all five training-derived thresholds matched. Fixed candidate outer diagnostics show E02 had higher AP than E05 on all five new outer folds, while E05 had higher AP than R03 on all five; these contrasts reverse or vary relative to the earlier seed-42 exploratory folds. This reinforces that no final winner should be declared. `paired_outer_ap.csv` contains the full differences. Chronological feature-shift summaries are saved in `temporal_shift.csv`. Original and new tests: 26 passed; syntax compilation and `git diff --check` passed. No staging, commit, push, merge, or holdout scoring occurred. The initially planned 4-GiB resident-memory guard was not implemented; the nested run completed within the time cap and this is a protocol deviation. scikit-learn emitted the existing logistic `penalty` deprecation warning; exact serialized parameters were preserved for parity.

Final measured session elapsed time after all verification: **707.4 seconds**. A separate final pass checked 130 outer metric values and confusion counts directly from saved predictions. See `final_metric_verification.json` and `warnings_and_deviations.md`.
