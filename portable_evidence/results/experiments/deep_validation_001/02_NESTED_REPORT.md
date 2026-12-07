# Gate 2 — restricted nested development CV

The five workflow families were chosen after earlier exploration on these same
development observations. This nested analysis diagnoses selection stability;
it cannot erase family-discovery bias and is not untouched confirmation.

| fold | selected | AP | ROC-AUC | TP | FP | threshold | tuned_TP | tuned_FP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | E05 | 0.1805 | 0.6408 | 0 | 0 | 0.0905 | 10 | 81 |
| 2 | R03 | 0.1699 | 0.6853 | 0 | 0 | 0.1773 | 9 | 68 |
| 3 | E03 | 0.1749 | 0.7494 | 0 | 0 | 0.1704 | 11 | 78 |
| 4 | E03 | 0.1921 | 0.746 | 0 | 0 | 0.2023 | 9 | 65 |
| 5 | E03 | 0.2458 | 0.7489 | 0 | 0 | 0.1766 | 12 | 80 |

Mean outer-fold AP **0.1926 ± 0.0309**;
ROC-AUC **0.7141 ± 0.0492**
(sample SD). Pooled OOF AP **0.1481**, ROC-AUC **0.6748**;
pooled scores combine five fitted models and are descriptive. Selection counts:
{'E05': 1, 'R03': 1, 'E03': 3}. ExtraTrees selected 4/5;
Random Forest 1/5. No single workflow won every fold.

Earlier exploratory seed-42 mean AP: E05 .2344, E03 .2340, E02 .2223,
R03 .2223. The nested procedure's mean AP is lower, though fold assignments
and fitted training procedures differ. Five overlapping outer folds do not
support significance claims. Inner scores, selected configurations, fold IDs,
full OOF probabilities, default decisions, thresholds, and timings are saved.
All outer validation IDs were absent from every corresponding inner split.

## Paired fixed-workflow outer diagnostics

All five frozen candidates were separately refitted on each saved outer training partition after the nested selection run. These scores are diagnostics and did not affect candidate choice. The selected candidate’s reference predictions exactly match the nested OOF predictions. E05 − E02 AP differences were -0.0179, -0.0091, -0.0004, -0.0321, -0.0158; mean -0.0151 and E02 was higher in all five folds. E05 − R03 was positive in all five, mean +0.0240. E03 was selected in three folds, yet E02 had higher outer AP in each of those folds. These related-fold diagnostics show selection sensitivity, not an unbiased candidate ranking or significance. Full paired values are in `paired_outer_ap.csv`.
