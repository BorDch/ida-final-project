# Gate 4 — operational ranking, thresholds and calibration

Fixed fold-local budgets use ceil(q*n) and descending score, ascending original
ID ties. They are illustrative inspection scenarios, not chosen factory needs.

| budget | precision_mean | precision_sd | recall_mean | recall_sd | defects_found |
| --- | --- | --- | --- | --- | --- |
| 05% | 0.2154 | 0.1264 | 0.1713 | 0.1055 | 14 |
| 10% | 0.1646 | 0.0457 | 0.2544 | 0.0731 | 21 |
| 20% | 0.1462 | 0.0381 | 0.4456 | 0.1139 | 37 |

Default `.predict` called no failures in all nested folds. Balanced-accuracy
thresholds came from each outer training partition's selected-workflow inner
OOF scores only. Transferred thresholds and TP/FP are in the nested table:

| fold | threshold | TP | FP | tuned_TP | tuned_FP |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.0905 | 0 | 0 | 10 | 81 |
| 2 | 0.1773 | 0 | 0 | 9 | 68 |
| 3 | 0.1704 | 0 | 0 | 11 | 78 |
| 4 | 0.2023 | 0 | 0 | 9 | 65 |
| 5 | 0.1766 | 0 | 0 | 12 | 80 |

The same inner labels selected the workflow and optimized the threshold; outer
validation labels were untouched until scoring. The lower thresholds increase
recall with many false alarms. No deployment threshold is recommended.

E05 calibration used full preprocessing inside three training-only sigmoid
calibration folds. Five-bin reliability data and raw predictions are saved.

| method | brier_mean | brier_std | log_loss_mean | log_loss_std | ap_mean | ap_std |
| --- | --- | --- | --- | --- | --- | --- |
| raw | 0.0595 | 0.0023 | 0.2293 | 0.0081 | 0.2077 | 0.0455 |
| sigmoid | 0.0595 | 0.0028 | 0.2262 | 0.0106 | 0.2077 | 0.0455 |

Only 83 distinct development failures contribute across outer folds; many
reliability bins are sparse or empty. Brier and log loss should be read with
that limitation. The selected workflow nested scores and E05 calibration
scores answer different questions; neither is an independent confirmation.

## Decision summaries

Default nested decisions: TP 0, FP 0, TN 1,170, FN 83; mean balanced accuracy 0.500. Training-derived thresholds: TP 51, FP 372, TN 798, FN 32; mean balanced accuracy 0.649, precision 0.120, recall 0.615, MCC 0.156, positive-call rate 0.338. E05 sigmoid calibration changed mean Brier only from 0.059536 to 0.059530 and mean log loss from 0.229306 to 0.226192. These are small exploratory changes, not evidence of reliable probability calibration.
