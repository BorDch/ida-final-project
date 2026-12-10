# Donor-first imputation for SECOM failure classification

On 461 units naturally missing all 24 sparse sensors (28 failures), scaled KNN had the highest observed AP (0.2338) with the other 566 sensors held fixed. When the same outage was imposed on every unit, empirical hot-deck had the highest AP with the other sensors fixed (0.1712). On the natural-outage subset KNN beat median in 3 of five folds, with the largest fold gain 0.0974 AP. These estimates describe different unit populations.

The all-sparse outage hid 8,192 measured readings. Exact partners recovered 2,660 of them. The remaining readings permit a direct comparison of the three residual fills.

Every arm uses the same class-balanced RBF SVM (C = 1, gamma = scale). Results use 1,253 development units, including 83 failures, and the five saved stratified folds. The 314 held-out units contributed no scores or development diagnostics.

## Classification under sparse sensor outages

The primary metric is average precision (AP) on the SVM decision margin. Values are mean ± sample SD across folds. Hot-deck scores were averaged over five draw seeds within each fold before computing the fold average and SD.

| Validation condition | Median | Scaled KNN | Empirical hot-deck |
|---|---:|---:|---:|
| Natural availability | 0.1693 ± 0.0494 | 0.1688 ± 0.0445 | 0.1608 ± 0.0368 |
| Group 085 (4 sensors) | 0.1693 ± 0.0494 | 0.1688 ± 0.0445 | 0.1608 ± 0.0368 |
| Group 109 (12 sensors) | 0.1696 ± 0.0500 | 0.1685 ± 0.0447 | 0.1621 ± 0.0406 |
| Group 157 (4 sensors) | 0.1666 ± 0.0471 | 0.1694 ± 0.0456 | 0.1632 ± 0.0365 |
| Group 578 (4 sensors) | 0.1693 ± 0.0494 | 0.1688 ± 0.0445 | 0.1608 ± 0.0368 |
| All 24 missing | 0.1679 ± 0.0486 | 0.1696 ± 0.0456 | 0.1642 ± 0.0403 |
| All 24 missing, other 566 fixed | 0.1679 ± 0.0486 | 0.1690 ± 0.0479 | 0.1712 ± 0.0465 |

The primary outage comparison fits each arm on naturally incomplete training units and hides its target sensors across all validation units, preserving other original readings. The matched 566-column control uses donor-first median on those other columns in both training and validation. Only the sparse columns' residual fills differ in that comparison.

| Simultaneous outage | Paired AP difference from median, folds 1 to 5 |
|---|---|
| All 24 missing, knn | +0.0002, +0.0002, +0.0131, -0.0002, -0.0046 |
| All 24 missing, hot_deck | +0.0004, -0.0174, +0.0008, +0.0097, -0.0118 |
| All 24 missing, other 566 fixed, knn | -0.0007, -0.0007, +0.0091, -0.0025, +0.0003 |
| All 24 missing, other 566 fixed, hot_deck | +0.0032, -0.0051, +0.0047, +0.0096, +0.0043 |

## Naturally occurring group absences

Here we select only naturally incomplete validation units missing the specified group and use their out-of-fold SVM scores. For units already missing all 24, the controlled outage gives the same raw validation inputs as natural availability. Prevalence differs by subgroup. Group memberships overlap. AP is averaged within seed replicates and across folds containing both classes.

| Naturally absent | Units | Failures | Scored folds | Median AP | KNN AP | Hot-deck AP |
|---|---:|---:|---:|---:|---:|---:|
| Group 085 (4 sensors) | 1073 | 73 | 5 | 0.1664 | 0.1649 | 0.1587 |
| Group 109 (12 sensors) | 831 | 57 | 5 | 0.1772 | 0.1785 | 0.1655 |
| Group 157 (4 sensors) | 1136 | 75 | 5 | 0.1582 | 0.1610 | 0.1601 |
| Group 578 (4 sensors) | 768 | 50 | 5 | 0.2305 | 0.2392 | 0.2174 |
| All 24 missing | 461 | 28 | 5 | 0.2099 | 0.2323 | 0.2117 |
| All 24 missing, other 566 fixed | 461 | 28 | 5 | 0.2099 | 0.2338 | 0.2147 |

## Sparse-sensor spread

These are secondary checks on originally observed values hidden in the simultaneous outage. For each sensor, compare its imputed and true spread across its pooled out-of-fold readings. Ratios near one indicate similar spread. In the table, ratios are medians across eligible sensors and then means over draw seeds. Exact copies are excluded from the residual rows. A zero denominator has no ratio.

| Cells | Residual method | Sensors with SD ratio | SD ratio | IQR ratio |
|---|---|---:|---:|---:|
| all | median | 24 | 0.013 | 0.025 |
| all | knn | 24 | 0.409 | 0.895 |
| all | hot_deck | 24 | 1.000 | 1.000 |
| residual_after_exact | median | 16 | 0.004 | 0.010 |
| residual_after_exact | knn | 16 | 0.400 | 0.638 |
| residual_after_exact | hot_deck | 16 | 0.972 | 0.980 |

## Reproduction and interpretation

From the project root, install the pinned project dependencies and download the manifest-verified UCI files. Run `python scripts/run_baselines.py` to recreate the donor audit, SVM scores, distribution diagnostics and this report. Failure is the positive class. Secondary metrics use the default SVM decision boundary of zero.

Each fold identifies sparse sensors with more than 50% missing raw training readings and groups them by identical training missingness masks. An exact donor must have at least 100 varied, jointly observed training readings with exact agreement. Only originally observed donors may be copied, in a single pass. All residual methods fit on the donor-completed training matrix. Median uses a column median. KNN uses five uniform neighbors after scaling the available training readings. Hot-deck samples actual donor-completed training readings independently per sensor, with seeds 42–46 keyed by original row and sensor. It preserves each training marginal in expectation and can break cross-sensor associations. Every arm applies training-fold variance filtering and standardization before fitting the SVM.

The 83 failures are shared across repeated outage scenarios. The five fold differences describe variability, and the hot-deck seeds measure random-draw sensitivity. Neither adds independent production units. Exact donor agreement outside the periods in which both sensors were observed remains uncertain.

[Fold scores](svm_folds.csv) · [Per-seed scores](svm_seed_folds.csv) · [OOF decision margins](svm_oof.csv.gz) · [Donor coverage](svm_coverage.csv) · [Sensor statistics](svm_sensor_diagnostics.csv)
