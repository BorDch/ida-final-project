# Gate 5 — temporal robustness

Only original development observations were sorted. Three fixed chronological
windows begin at whole-timestamp 60%, 70%, and 80% boundaries. The data contain
22
repeated timestamps; no identical timestamp group crosses a training boundary.

| window | candidate_id | train_rows | validation_rows | validation_positive | ap | roc_auc | train_missing_fraction | validation_missing_fraction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | E02 | 751 | 126 | 3 | 0.0368 | 0.5528 | 0.0516 | 0.0375 |
| 1 | E05 | 751 | 126 | 3 | 0.0676 | 0.6531 | 0.0516 | 0.0375 |
| 1 | R03 | 751 | 126 | 3 | 0.0998 | 0.7995 | 0.0516 | 0.0375 |
| 2 | E02 | 877 | 125 | 7 | 0.055 | 0.4262 | 0.0495 | 0.034 |
| 2 | E05 | 877 | 125 | 7 | 0.0578 | 0.4504 | 0.0495 | 0.034 |
| 2 | R03 | 877 | 125 | 7 | 0.0696 | 0.5218 | 0.0495 | 0.034 |
| 3 | E02 | 1002 | 251 | 16 | 0.0693 | 0.49 | 0.0476 | 0.0387 |
| 3 | E05 | 1002 | 251 | 16 | 0.0678 | 0.5093 | 0.0476 | 0.0387 |
| 3 | R03 | 1002 | 251 | 16 | 0.1254 | 0.5912 | 0.0476 | 0.0387 |

The three validation windows contain only 3, 7 and 16 failures. AP is strongly
prevalence-sensitive, so direct comparison with random-fold AP is limited.
Some ROC-AUC values are also near 0.5. Random-CV mean AP was E02 .2223, E05
.2344, R03 .2223; chronological-window AP is substantially lower. This is
evidence of sensitivity to temporal evaluation, not proof of a specific drift
mechanism. Missingness fractions are shown; a full covariate-shift diagnosis
would need more observations and domain context. Fixed models were never tuned
on chronological validation labels. Exact date ranges and predictions are saved.

## Descriptive distribution shifts

The training prevalence was 7.59%, 6.84%, and 6.69%; validation prevalence was 2.38%, 5.60%, and 6.37%. Across sensors with nonzero training IQR, the median absolute change in feature median was 0.149, 0.167, and 0.182 training-IQR units. The fractions shifting by more than half an IQR were 7.2%, 10.0%, and 11.2%. These summaries are in `temporal_shift.csv`; they do not identify a drift cause.
