# SECOM scientific tables — Iteration 07 corrected draft

All classification tables use failure as the positive class. AP is scikit-learn
`average_precision_score`, and “±” is the sample standard deviation of five
fold metrics. Counts aggregate distinct development out-of-fold observations
unless a table states otherwise. **Exploratory screening, restricted nested
selection, and chronological validation have different estimands and must not
be ranked together.** Values below were recomputed from saved row predictions
in `independent_audit.json` and checked against the named artifacts. The
corrected Kaiser row combines the separately rerun fold 1 with four
unchanged historical fold results; see `pca_correction_001`.

## Table 1. Dataset and saved evaluation partition

| Quantity | Full source data | Development partition | Reserved holdout |
|---|---:|---:|---:|
| Observations | 1,567 | 1,253 | 314 |
| Failures | 104 (6.64%) | 83 (6.62%) | 21 (6.69%) |
| Numeric predictors | 590 | 590 | 590 |
| Missing sensor cells | 41,951 / 924,530 (4.54%) | 33,868 / 739,270 (4.58%) | Not analyzed separately |
| Sensors with ≥1 missing development value | — | 506 | — |
| Development rows with ≥1 missing value | — | 1,253 | — |
| Constant predictors after development median imputation | — | 116 | — |

**Source and protocol:** `data/manifest.json`, `data/splits/indices.json`,
original UCI files verified by SHA-256, and development-only descriptive counts
from `scripts/verify_iteration_06.py`. The full-source missing total is a data
characteristic, not a model evaluation. The held-out outcome count is the
previously fixed split metadata; no held-out prediction or diagnostic was made.
The UCI page calls the dataset 591 features because it includes the separate
timestamp; the model matrix has 590 numeric sensor columns.

## Table 2. Original baseline comparison

| Pipeline | Mean fold AP ± SD | Mean ROC-AUC ± SD | Mean balanced accuracy | TP | FP | TN | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prior-only dummy | 0.0662 ± 0.0020 | 0.5000 ± 0.0000 | 0.5000 | 0 | 0 | 1,170 | 83 |
| Balanced logistic regression | 0.1628 ± 0.0547 | 0.6337 ± 0.0923 | 0.5963 | 25 | 124 | 1,046 | 58 |
| Balanced random forest | 0.1965 ± 0.0366 | 0.7082 ± 0.0498 | 0.5000 | 0 | 0 | 1,170 | 83 |
| Balanced histogram gradient boosting | 0.1871 ± 0.0429 | 0.6949 ± 0.0584 | 0.5046 | 1 | 3 | 1,167 | 82 |
| One-sensor balanced logistic regression | 0.1823 ± 0.0637 | 0.6821 ± 0.0596 | 0.6740 | 55 | 367 | 803 | 28 |

**Source and protocol:** `results/oof_probabilities.csv`, `results/cv_folds.csv`,
and `results/cv_summary.csv`; saved 80/20 split, seed-42 shuffled stratified
five-fold CV on development only, fold-fitted median imputation, zero-variance
filter and scaling, default estimator decisions. The one-sensor F-test runs
inside each training fold. Counts are aggregate OOF counts, while displayed
balanced accuracy is a **mean of fold values**.

## Table 3. Exploratory Batch 002 candidates

| Candidate and exact family | Mean fold AP ± SD | Mean ROC-AUC | Mean P@10% | Mean R@10% | Default TP / FP |
|---|---:|---:|---:|---:|---:|
| E02 ExtraTrees, 200 trees, leaf 2 | 0.2223 ± 0.0321 | 0.7350 | 0.1957 | 0.3022 | 0 / 0 |
| E03 ExtraTrees, 200 trees, leaf 5 | 0.2340 ± 0.0739 | 0.7107 | 0.2105 | 0.3243 | 0 / 1 |
| E05 ExtraTrees, 500 trees, leaf 2 | 0.2344 ± 0.0299 | 0.7481 | 0.2194 | 0.3390 | 0 / 0 |
| R03 random forest, 500 trees, leaf 2 | 0.2223 ± 0.0461 | 0.7287 | 0.2111 | 0.3257 | 0 / 0 |
| F08 correlation-selected 30 features + ExtraTrees | 0.1989 ± 0.0410 | 0.7313 | 0.1726 | 0.2669 | 2 / 3 |
| N04 native-NaN random forest | 0.2115 ± 0.0283 | 0.7181 | 0.2028 | 0.3125 | 1 / 0 |

**Source and protocol:** `results/experiments/batch_002/candidate_manifest.json`,
`fold_results.csv`, `oof_predictions.csv`, and `summary_results.csv`. All use
the previously screened seed-42 five development folds. E02 is a reused
Batch 001 reference. Candidate parameters must be read from the manifest;
the short labels here are descriptive. Fifty of 59 registered configurations
completed; nine optional dependency-dependent configurations were skipped.
This table is an exploratory shortlist, **not** a winner ranking.

## Table 4. Restricted nested procedure and fixed outer references

| Outer fold | Inner-selected workflow | Selected AP | Selected ROC-AUC | E02 fixed AP | E03 fixed AP | E05 fixed AP | R03 fixed AP |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | E05 | 0.1805 | 0.6408 | 0.1984 | 0.1636 | 0.1805 | 0.1499 |
| 2 | R03 | 0.1699 | 0.6853 | 0.2126 | 0.1471 | 0.2035 | 0.1699 |
| 3 | E03 | 0.1749 | 0.7494 | 0.2050 | 0.1749 | 0.2046 | 0.1675 |
| 4 | E03 | 0.1921 | 0.7460 | 0.1982 | 0.1921 | 0.1660 | 0.1529 |
| 5 | E03 | 0.2458 | 0.7489 | 0.2996 | 0.2458 | 0.2838 | 0.2783 |
| **Mean ± sample SD** | **E03 3/5; E05 1/5; R03 1/5** | **0.1926 ± 0.0309** | **0.7141 ± 0.0492** | **0.2228 ± 0.0434** | **0.1847 ± 0.0379** | **0.2077 ± 0.0455** | **0.1837 ± 0.0536** |

**Source and protocol:** `docs/DEEP_VALIDATION_PROTOCOL_v1.md`,
`results/experiments/deep_validation_001/nested_inner.csv`,
`nested_inner_oof_verified.csv`, `nested_fold_*_plan.json`, `nested_oof.csv`,
`nested_folds.json`, `outer_reference_folds.csv`, and `outer_reference_oof.csv`.
Five outer folds use seed 20260401; each outer training set has three inner
folds. Inner mean AP selected among F12, E02, E03, R03, E05. Fixed outer
references were fitted **afterward for paired diagnosis** and did not enter
selection. The selected-procedure mean is an outer-CV estimate; fixed columns
are descriptive candidate contrasts on those outer folds. Pooled selected
OOF AP is 0.1481 and is intentionally separate from the mean fold AP.
Earlier broad exploration of the same development observations still biases
the chosen family set.

## Table 5. PCA dimension criteria

| Provisional rule | Full-development descriptive dimension | Training-fold dimension range |
|---|---:|---:|
| Earlier Kaiser, sample-covariance eigenvalue >1 after population standardization | 113 | 112–116 |
| Corrected exact correlation-matrix Kaiser, eigenvalue >1 | 113 | 112–115 |
| Broken Stick, consecutive prefix above expectation | 79 | 76–79 |
| Condition 10, singular-value ratio σ₁/σₖ | 202 | 197–201 |
| Condition 10, covariance eigenvalue ratio λ₁/λₖ | 54 | 51–55 |

**Source and protocol:** `results/experiments/deep_validation_001/pca_spectrum.csv`,
`pca_descriptive.json`, `pca_fold_dimensions.csv`,
`src/secom_baselines/dimensionality.py`, its synthetic-matrix tests,
`results/experiments/consolidation_001/pca_convention_audit.json`, and
`results/experiments/pca_correction_001/fold_1_result.json`.
Descriptive PCA uses development-only median imputation, removal of 116
constant columns, and standardization; numerical rank is 469 of 474 retained
features, with five eigenvalues <1e-10. Within-fold dimensions use training
data only. Broken Stick uses expected ordered proportion
`(1/p) Σ[j=k..p] 1/j`, stopping at the first component below expectation;
all 79 full-data components above expectation form the prefix here.
The two condition ratios differ by a square. The earlier Kaiser rule
uses `StandardScaler` (population variance) followed by covariance
eigenvalues divided by `n−1`; exact correlation-matrix eigenvalues divide by
`n`. This changes fold 1 from 116 to 115. The corrected fold-1 classifier
AP is 0.1561, versus 0.1803 under the preserved earlier convention.
The lecturer-specific definitions
are unavailable and these implementations remain provisional.

## Table 6. Full-feature and reduced-feature classification

| Logistic input on seed-42 development folds | Dimension used by training fold | Mean fold AP ± SD |
|---|---:|---:|
| Full filtered feature set | 468–474 | 0.1628 ± 0.0547 |
| Fixed PCA 10 | 10 | 0.1325 ± 0.0639 |
| Fixed PCA 25 | 25 | 0.1329 ± 0.0121 |
| Fixed PCA 50 | 50 | 0.1200 ± 0.0247 |
| Fixed PCA 100 | 100 | 0.1301 ± 0.0176 |
| Earlier sample-covariance Kaiser PCA | 112–116 | 0.1317 ± 0.0310 |
| Corrected exact-correlation Kaiser PCA | 112–115 | 0.1268 ± 0.0221 |
| Training-fold Broken Stick PCA | 76–79 | 0.1262 ± 0.0341 |
| Training-fold condition σ ratio PCA | 197–201 | 0.1420 ± 0.0256 |
| Training-fold condition λ ratio PCA | 51–55 | 0.1219 ± 0.0241 |
| ANOVA-selected 100 features, Batch 001 | 100 | 0.1587 ± 0.0366 |

**Source and protocol:** `results/experiments/deep_validation_001/pca_downstream.csv`
and `pca_fold_dimensions.csv`, plus corrected fold-1 predictions and result in
`results/experiments/pca_correction_001/`; Batch 001 final `summary.csv` and `folds.csv`
for the ANOVA row. All use the **same seed-42 development folds**, balanced
logistic L2 C=1, fold-fitted median imputation and scaling. Full-feature AP
matches the original logistic baseline fold by fold. PCA dimensions were
chosen from each training partition, not from full-development descriptive
PCA. The ANOVA row is a supervised-selector sensitivity result and was part
of earlier exploratory screening. The corrected Kaiser five-fold summary
reuses unchanged saved folds 2–5 and substitutes only the separately
recomputed fold 1. The two Kaiser conventions are distinct exploratory rows.

## Table 7. Nested-selected default and transferred thresholds

| Decision rule | Threshold derivation | TP | FP | TN | FN | Mean fold precision | Mean fold recall | Mean fold balanced accuracy | Mean fold MCC | Mean positive-call rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Default `.predict` | Estimator default | 0 | 0 | 1,170 | 83 | 0.000 | 0.000 | 0.500 | 0.000 | 0.000 |
| Training-derived BA optimum | Winner's inner OOF only; transferred once | 51 | 372 | 798 | 32 | 0.120 | 0.615 | 0.649 | 0.156 | 0.338 |

**Source and protocol:** `results/experiments/deep_validation_001/nested_oof.csv`,
`nested_folds.json`, `nested_inner_oof_verified.csv`, and
`docs/DEEP_VALIDATION_PROTOCOL_v1.md`. The five transferred thresholds were
0.0905, 0.1773, 0.1704, 0.2023, and 0.1766. All threshold selection used
outer-training labels; outer validation labels were used only for evaluation.
Means are per fold; aggregate confusion counts are distinct quantities. The
same inner labels selected the model and tuned the threshold, so the rule
is exploratory even though outer validation remained isolated.

## Table 8. Fixed review budgets for nested-selected scores

| Fold-local review budget | Total units reviewed | Defects found / 83 | Mean fold precision ± SD | Mean fold recall ± SD |
|---|---:|---:|---:|---:|
| Top 5% | 65 | 14 | 0.2154 ± 0.1264 | 0.1713 ± 0.1055 |
| Top 10% | 128 | 21 | 0.1646 ± 0.0457 | 0.2544 ± 0.0731 |
| Top 20% | 253 | 37 | 0.1462 ± 0.0381 | 0.4456 ± 0.1139 |

**Source and protocol:** `results/experiments/deep_validation_001/nested_oof.csv`
and `nested_folds.json`. Each outer validation fold independently uses
`ceil(fraction × fold_size)`, descending failure score and ascending original
row ID for exact ties. The budgets are illustrative, not a factory-specified
cost constraint. Total defects found divided by 83 is not identical to the
displayed unweighted mean of fold recalls.

## Table 9. Chronological development-only validation

| Window, validation dates in 2008 | Training / validation rows | Validation failures and prevalence | E02 AP / ROC-AUC | E05 AP / ROC-AUC | R03 AP / ROC-AUC |
|---|---:|---:|---:|---:|---:|
| 1, Sep 19–Sep 25 | 751 / 126 | 3; 2.38% | 0.0368 / 0.5528 | 0.0676 / 0.6531 | 0.0998 / 0.7995 |
| 2, Sep 25–Oct 2 | 877 / 125 | 7; 5.60% | 0.0550 / 0.4262 | 0.0578 / 0.4504 | 0.0696 / 0.5218 |
| 3, Oct 2–Oct 17 | 1,002 / 251 | 16; 6.37% | 0.0693 / 0.4900 | 0.0678 / 0.5093 | 0.1254 / 0.5912 |

**Source and protocol:** `results/experiments/deep_validation_001/temporal_windows.csv`,
`temporal_predictions.csv`, `temporal_meta.json`, and `temporal_shift.csv`.
Within the original development partition only, models train on earlier
timestamps and score later windows; identical timestamp groups remain whole.
Validation missing-cell fractions were 3.75%, 3.40%, and 3.87%, versus
earlier-training fractions 5.16%, 4.95%, and 4.76%. The first two windows
have too few failures for stable AP or ROC-AUC interpretation. Lower temporal
AP cannot be attributed to drift alone because prevalence and training size
also change. These windows are **not** a replacement for the sealed holdout.

## Table 10. E05 probability-calibration sensitivity

| E05 scoring method | Mean fold Brier ± SD | Mean fold log loss ± SD | Mean fold AP ± SD |
|---|---:|---:|---:|
| Uncalibrated | 0.059536 ± 0.002263 | 0.229306 ± 0.008121 | 0.207684 ± 0.045548 |
| Full-pipeline three-fold sigmoid calibration | 0.059530 ± 0.002797 | 0.226192 ± 0.010583 | 0.207684 ± 0.045548 |

**Source and protocol:** `results/experiments/deep_validation_001/calibration_oof.csv`,
`calibration_folds.csv`, `calibration_reliability.csv`, and
`scripts/run_deep_validation.py`. The calibrator's complete pipeline is fit
within training-only calibration folds, with the same five outer validation
folds used for evaluation. This is **E05 fixed-workflow sensitivity**, not the
nested-selected procedure. The observed changes in proper scores are small;
only 83 distinct failures contribute, and reliability bins are sparse.

## Figures ready for report or presentation

| Figure | Artifact | Appropriate caption |
|---|---|---|
| Focused exploratory and paired AP evidence | `results/experiments/consolidation_001/figure_candidate_evidence_v2.png` | Separate seed-42 screening and fixed outer-fold diagnostics; not one combined ranking |
| Exploratory review budgets | `results/experiments/batch_002/figures/top_k_precision.png`, `top_k_recall.png` | Fixed fold-local budgets on screened candidates |
| Feature-selection stability | `results/experiments/batch_002/figures/feature_stability.png` | Overlap of selected anonymous sensor indices |
| PCA spectrum | `results/experiments/deep_validation_001/pca_spectrum.png` | Descriptive development-only standardized PCA |
| Nested review and E05 calibration | `results/experiments/deep_validation_001/operational_figures.png` | Nested-selected top-k; separate fixed-E05 calibration panel |
| Chronological AP and prevalence | `results/experiments/consolidation_001/figure_temporal_sensitivity_v2.png` | Three development-only later windows; 3, 7 and 16 failures |

The full 50-candidate Batch 002 `figures/ap_comparison.png` is best used in
supplementary material because it is too tall for a main report page. The
first consolidation figure draft was superseded by the labeled `v2` file;
only `v2` is recommended for the report. The baseline `results/roc_oof.png`
and `results/precision_recall_oof.png` are
currently untracked; their plotted areas must be labeled as pooled OOF curves,
not mean fold metrics.
