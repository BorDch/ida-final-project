# SECOM Experimental Batch 002 — exploratory report

This report uses the frozen [Batch 002 protocol](../../../../../docs/BATCH_002_PROTOCOL.md)
and the saved five development folds. The held-out set was not scored.

Status: 50 completed, 0 failed, 9 skipped, 0 still planned, out of 59 registered IDs.
Independent artifact audit problems: 0.
AP is `average_precision_score`; table values are mean ± sample SD of five folds,
not pooled OOF metrics or confidence intervals. Scores are exploratory.

## Complete ranked comparison

| ID | Family | AP mean ± SD | ROC-AUC | BA | MCC | Calls | TP/FP | Recall@5/10/20% | Time s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E05 | extra_trees | 0.2344 ± 0.0299 | 0.7481 | 0.5000 | 0.0000 | 0 | 0/0 | 0.204/0.339/0.506 | 3.9 |
| E03 | extra_trees | 0.2340 ± 0.0739 | 0.7107 | 0.4996 | -0.0034 | 1 | 0/1 | 0.193/0.324/0.482 | 1.5 |
| R03 | random_forest | 0.2223 ± 0.0461 | 0.7287 | 0.5000 | 0.0000 | 0 | 0/0 | 0.180/0.326/0.459 | 8.7 |
| E02 | extra_trees | 0.2223 ± 0.0321 | 0.7350 | 0.5000 | 0.0000 | 0 | 0/0 | 0.216/0.302/0.470 | 0.1 |
| E09 | extra_trees | 0.2136 ± 0.0534 | 0.7203 | 0.4991 | -0.0068 | 2 | 0/2 | 0.182/0.314/0.470 | 3.4 |
| E06 | extra_trees | 0.2128 ± 0.0305 | 0.7224 | 0.5000 | 0.0000 | 0 | 0/0 | 0.143/0.289/0.507 | 6.7 |
| N04 | native_nan | 0.2115 ± 0.0283 | 0.7181 | 0.5059 | 0.0469 | 1 | 1/0 | 0.193/0.312/0.433 | 3.5 |
| N03 | native_nan | 0.2102 ± 0.0321 | 0.7148 | 0.5059 | 0.0469 | 1 | 1/0 | 0.193/0.301/0.433 | 3.1 |
| R02 | random_forest | 0.2101 ± 0.0385 | 0.7154 | 0.5000 | 0.0000 | 0 | 0/0 | 0.180/0.300/0.446 | 3.7 |
| R04 | random_forest | 0.2096 ± 0.0395 | 0.7289 | 0.5100 | 0.0852 | 7 | 2/5 | 0.205/0.338/0.446 | 3.6 |
| G01 | gradient_boosting | 0.2076 ± 0.1112 | 0.7137 | 0.5321 | 0.1019 | 17 | 6/11 | 0.193/0.279/0.449 | 17.4 |
| E08 | extra_trees | 0.2063 ± 0.0404 | 0.6979 | 0.5000 | 0.0000 | 0 | 0/0 | 0.193/0.339/0.493 | 1.7 |
| E10 | extra_trees | 0.2043 ± 0.0300 | 0.7302 | 0.5000 | 0.0000 | 0 | 0/0 | 0.179/0.300/0.507 | 16.9 |
| O04 | extra_trees | 0.2033 ± 0.0282 | 0.7241 | 0.5096 | 0.0621 | 8 | 2/6 | 0.193/0.290/0.448 | 5.1 |
| E01 | extra_trees | 0.2024 ± 0.0379 | 0.7182 | 0.5000 | 0.0000 | 0 | 0/0 | 0.230/0.290/0.435 | 1.8 |
| N05 | native_nan | 0.1992 ± 0.0394 | 0.7305 | 0.5000 | 0.0000 | 0 | 0/0 | 0.193/0.314/0.434 | 1.8 |
| F08 | feature_selection | 0.1989 ± 0.0410 | 0.7313 | 0.5109 | 0.0725 | 5 | 2/3 | 0.182/0.267/0.507 | 1.3 |
| R01 | random_forest | 0.1965 ± 0.0366 | 0.7082 | 0.5000 | 0.0000 | 0 | 0/0 | 0.168/0.302/0.435 | 0.0 |
| R05 | random_forest | 0.1959 ± 0.0357 | 0.7108 | 0.5216 | 0.0777 | 25 | 5/20 | 0.182/0.314/0.446 | 3.3 |
| H02 | hist_gradient_boosting | 0.1940 ± 0.0371 | 0.6955 | 0.5055 | 0.0435 | 2 | 1/1 | 0.169/0.290/0.433 | 53.6 |
| H08 | hist_gradient_boosting | 0.1936 ± 0.0478 | 0.6956 | 0.5059 | 0.0469 | 1 | 1/0 | 0.193/0.288/0.386 | 11.0 |
| H05 | hist_gradient_boosting | 0.1933 ± 0.0419 | 0.7011 | 0.5096 | 0.0837 | 7 | 2/5 | 0.168/0.287/0.447 | 50.3 |
| F11 | feature_selection | 0.1924 ± 0.0245 | 0.7218 | 0.4996 | -0.0034 | 1 | 0/1 | 0.180/0.290/0.421 | 1.3 |
| N06 | native_nan | 0.1916 ± 0.0378 | 0.7249 | 0.5000 | 0.0000 | 0 | 0/0 | 0.193/0.277/0.458 | 1.8 |
| E04 | extra_trees | 0.1915 ± 0.0260 | 0.7109 | 0.5104 | 0.0711 | 6 | 2/4 | 0.193/0.277/0.434 | 1.5 |
| F06 | feature_selection | 0.1906 ± 0.0410 | 0.7026 | 0.4987 | -0.0082 | 3 | 0/3 | 0.158/0.242/0.435 | 1.6 |
| O05 | hist_gradient_boosting | 0.1902 ± 0.0422 | 0.7013 | 0.5046 | 0.0388 | 4 | 1/3 | 0.180/0.265/0.434 | 55.1 |
| R06 | random_forest | 0.1896 ± 0.0502 | 0.6948 | 0.5380 | 0.1640 | 17 | 7/10 | 0.181/0.290/0.397 | 23.1 |
| G02 | gradient_boosting | 0.1887 ± 0.0891 | 0.7055 | 0.5299 | 0.0915 | 22 | 6/16 | 0.194/0.267/0.424 | 35.8 |
| R08 | random_forest | 0.1885 ± 0.0574 | 0.6957 | 0.5000 | 0.0000 | 0 | 0/0 | 0.193/0.290/0.485 | 8.5 |
| N01 | native_nan | 0.1871 ± 0.0429 | 0.6949 | 0.5046 | 0.0410 | 4 | 1/3 | 0.156/0.277/0.422 | 53.8 |
| H01 | hist_gradient_boosting | 0.1871 ± 0.0429 | 0.6949 | 0.5046 | 0.0410 | 4 | 1/3 | 0.156/0.277/0.422 | 0.2 |
| E07 | extra_trees | 0.1854 ± 0.0346 | 0.7258 | 0.5000 | 0.0000 | 0 | 0/0 | 0.155/0.312/0.506 | 11.8 |
| H07 | hist_gradient_boosting | 0.1849 ± 0.0201 | 0.7015 | 0.5037 | 0.0215 | 6 | 1/5 | 0.204/0.276/0.422 | 49.1 |
| H06 | hist_gradient_boosting | 0.1816 ± 0.0530 | 0.6737 | 0.5092 | 0.0652 | 8 | 2/6 | 0.168/0.263/0.422 | 51.7 |
| N02 | native_nan | 0.1778 ± 0.0447 | 0.6898 | 0.5105 | 0.0654 | 5 | 2/3 | 0.180/0.276/0.421 | 57.8 |
| F04 | feature_selection | 0.1776 ± 0.0353 | 0.6993 | 0.4983 | -0.0095 | 4 | 0/4 | 0.193/0.278/0.472 | 5.5 |
| I01 | imbalance | 0.1679 ± 0.0609 | 0.6367 | 0.5664 | 0.1248 | 100 | 17/83 | 0.132/0.251/0.432 | 0.3 |
| H04 | hist_gradient_boosting | 0.1657 ± 0.0220 | 0.6925 | 0.5033 | 0.0182 | 7 | 1/6 | 0.157/0.265/0.410 | 57.8 |
| H03 | hist_gradient_boosting | 0.1642 ± 0.0259 | 0.6861 | 0.5142 | 0.0721 | 11 | 3/8 | 0.168/0.253/0.374 | 49.2 |
| F12 | feature_selection | 0.1628 ± 0.0547 | 0.6337 | 0.5963 | 0.1467 | 149 | 25/124 | 0.132/0.251/0.419 | 0.0 |
| F02 | feature_selection | 0.1584 ± 0.0292 | 0.6908 | 0.5100 | 0.0527 | 7 | 2/5 | 0.146/0.267/0.410 | 1.2 |
| R07 | random_forest | 0.1559 ± 0.0480 | 0.6739 | 0.5321 | 0.0950 | 30 | 7/23 | 0.156/0.265/0.360 | 44.8 |
| F01 | feature_selection | 0.1515 ± 0.0304 | 0.6602 | 0.6190 | 0.1352 | 325 | 40/285 | 0.121/0.290/0.386 | 0.3 |
| F07 | feature_selection | 0.1461 ± 0.0224 | 0.6592 | 0.6100 | 0.1224 | 346 | 40/306 | 0.121/0.216/0.385 | 0.4 |
| F05 | feature_selection | 0.1443 ± 0.0281 | 0.6412 | 0.5688 | 0.0816 | 274 | 29/245 | 0.121/0.157/0.300 | 0.5 |
| F09 | feature_selection | 0.1439 ± 0.0209 | 0.6542 | 0.6266 | 0.1429 | 349 | 43/306 | 0.098/0.240/0.444 | 0.1 |
| O06 | feature_selection | 0.1396 ± 0.0333 | 0.6612 | 0.5897 | 0.1024 | 305 | 34/271 | 0.146/0.182/0.339 | 5.0 |
| F10 | feature_selection | 0.1391 ± 0.0375 | 0.6416 | 0.6065 | 0.1214 | 324 | 38/286 | 0.085/0.193/0.373 | 0.1 |
| F03 | feature_selection | 0.1370 ± 0.0170 | 0.6575 | 0.6011 | 0.1045 | 459 | 46/413 | 0.121/0.217/0.324 | 5.0 |

## Main exploratory observations

- E05 has the largest mean fold AP (0.2344 ± 0.0299); its E02 reference is 0.2223 ± 0.0321. The E05–E02 paired mean is +0.0121 AP with sample SD 0.0291; E05 is higher in 3/5 folds. E05 made 0 default-threshold positive calls, while its mean Recall@Top 10% is 0.339. Ranking quality and default-threshold detection are distinct.
- R03 (500 trees) versus R02 (200 trees) has paired mean ΔAP +0.0123 with sample SD 0.0228. The paired fold table below shows mixed signs, so this is a screening lead.
- Native NaN effects are mixed and small on these matched arms: N02–N01 -0.0094 AP, N04–N03 +0.0013 AP, N06–N05 -0.0076 AP.
- No tested supervised selector improved mean AP over its unchanged LR or ET reference. Selected sensor sets vary across folds; sensor 103 frequency is reported below without a causal interpretation.
- I01 (unweighted logistic) differs from weighted F12 by a small paired mean AP increase, but its default-threshold positive-call pattern also changes. The six resampling and balanced-ensemble interventions were unavailable, so this batch does not compare them empirically.

Full precision, recall, all top-k means and sample SDs, confusion counts,
and complete configurations are in `summary_results.csv` and
`candidate_manifest.json`. Default decisions use estimator `.predict`.
Top-k uses `ceil(q*n_fold)` and score-descending, row-ID-ascending ties.
See `figures/` for AP, top-k recall/precision, and feature stability.

## Prespecified paired fold comparisons

| Candidate | Anchor | Paired mean ΔAP | Sample SD | Fold differences |
|---|---|---:|---:|---|
| E03 | E02 | +0.0117 | 0.0748 | +0.031, +0.011, -0.042, -0.067, +0.125 |
| E05 | E02 | +0.0121 | 0.0291 | -0.023, +0.053, +0.013, -0.006, +0.022 |
| E08 | E02 | -0.0160 | 0.0515 | -0.035, -0.027, -0.013, -0.072, +0.067 |
| R03 | R02 | +0.0123 | 0.0228 | -0.014, +0.046, -0.000, +0.022, +0.008 |
| H02 | H01 | +0.0069 | 0.0287 | -0.013, +0.029, -0.002, -0.024, +0.044 |
| H08 | H01 | +0.0065 | 0.0528 | -0.038, +0.059, +0.001, -0.051, +0.062 |
| N02 | N01 | -0.0094 | 0.0274 | +0.011, -0.007, +0.016, -0.053, -0.013 |
| N04 | N03 | +0.0013 | 0.0389 | -0.015, -0.040, -0.004, +0.065, +0.002 |
| N06 | N05 | -0.0076 | 0.0094 | +0.002, -0.020, -0.009, -0.012, +0.001 |
| F01 | F12 | -0.0113 | 0.0696 | -0.039, -0.026, -0.106, +0.061, +0.054 |
| F02 | E02 | -0.0639 | 0.0339 | -0.096, -0.094, -0.038, -0.072, -0.020 |
| F03 | F12 | -0.0259 | 0.0591 | -0.052, +0.021, -0.118, +0.014, +0.006 |
| F04 | E02 | -0.0447 | 0.0338 | -0.052, -0.016, -0.064, -0.087, -0.005 |
| I01 | F12 | +0.0050 | 0.0070 | +0.002, +0.001, +0.017, +0.001, +0.004 |

The ET/RF comparisons below match tree count, leaf size, feature fraction,
weighting, preprocessing, and folds; they isolate ensemble family more closely.
All five fold differences are in `matched_tree_paired_ap.csv`.

| ExtraTrees | Random Forest | Mean paired ΔAP | Sample SD |
|---|---|---:|---:|
| E02 | R02 | +0.0122 | 0.0460 |
| E03 | R04 | +0.0244 | 0.0595 |
| E04 | R05 | -0.0044 | 0.0134 |
| E05 | R03 | +0.0120 | 0.0327 |
| E06 | R06 | +0.0233 | 0.0546 |
| E07 | R07 | +0.0295 | 0.0546 |
| E08 | R08 | +0.0178 | 0.0202 |

Validation failures by fold: 17, 17, 17, 16, 16. The five folds share training observations, so their differences are
descriptive rather than independent replications.

## Feature selection and operational ranking

- F01: 30–30 features per fold; intersection 5, union 73; sensor 103 selected in 5/5 folds.
- F02: 30–30 features per fold; intersection 5, union 73; sensor 103 selected in 5/5 folds.
- F03: 30–30 features per fold; intersection 2, union 80; sensor 103 selected in 3/5 folds.
- F04: 30–30 features per fold; intersection 2, union 80; sensor 103 selected in 3/5 folds.
- F05: 30–30 features per fold; intersection 5, union 80; sensor 103 selected in 2/5 folds.
- F06: 30–30 features per fold; intersection 5, union 80; sensor 103 selected in 2/5 folds.
- F07: 30–30 features per fold; intersection 7, union 67; sensor 103 selected in 5/5 folds.
- F08: 30–30 features per fold; intersection 7, union 67; sensor 103 selected in 5/5 folds.
- F09: 10–10 features per fold; intersection 3, union 25; sensor 103 selected in 5/5 folds.
- F10: 50–50 features per fold; intersection 9, union 106; sensor 103 selected in 5/5 folds.
- F11: 100–100 features per fold; intersection 27, union 177; sensor 103 selected in 5/5 folds.

Recall@Top q answers: among the highest-risk fraction inspected in a
validation fold, what fraction of its actual defects was found? Precision@Top q
answers what fraction of inspected items was defective. These fixed budgets
are distinct from default 0.5 classifier decisions; no threshold was tuned.

## Failed, skipped, and pending candidates

- I02: skipped; missing_dependency:imbalanced-learn
- I03: skipped; missing_dependency:imbalanced-learn
- I04: skipped; missing_dependency:imbalanced-learn
- I05: skipped; missing_dependency:imbalanced-learn
- I06: skipped; missing_dependency:imbalanced-learn
- I07: skipped; missing_dependency:imbalanced-learn
- O01: skipped; missing_dependency:xgboost
- O02: skipped; missing_dependency:lightgbm
- O03: skipped; missing_dependency:catboost

## Interpretation limits

This broad screen can identify promising settings for a new focused study,
but the highest observed mean AP is selection-biased. Five folds contain only
83 distinct development failures in total and do not establish statistical
significance. Matched ET/RF and median/native pairs are more interpretable than
cross-family rankings; only the former hold most settings fixed. Class weighting
and resampling differ in mechanism, and optional imbalanced-learn experiments
were skipped because the package was absent. The random split does not assess
future temporal transport. A frozen selection procedure and an independent
assessment are needed before final-model claims or any held-out use.

## Next focused study

A versioned, training-only selection study could compare E05, its simpler E02
reference, R03, and the compact-feature F08 or native-NaN N04 sensitivity
as a small externally frozen shortlist. These names are proposals prompted by
exploration, not selected final models. Define the operational inspection budget
and any formal nested selection procedure before new assessment; leave the
held-out test set unopened.

## Research context and methodological sources

- [UCI SECOM dataset](https://archive.ics.uci.edu/dataset/179/secom): McCann and Johnston (2008), DOI 10.24432/C54305, is the raw-data source.
- [Park et al., *Sensors* 24(17), 5461 (2024)](https://www.mdpi.com/1424-8220/24/17/5461): examines SECOM preprocessing/model combinations; its design and metrics differ from this batch.
- [J. K. Park and Baek, *Machines* 14(7), 716 (2026)](https://www.mdpi.com/2075-1702/14/7/716): studies missingness-aware defect prediction mainly on Bosch, with a supplementary SECOM analysis.
- [Cawley and Talbot, *JMLR* 11, 2079–2107 (2010)](https://www.jmlr.org/papers/v11/cawley10a.html): explains model-selection overfitting and optimistic comparison bias.
- [scikit-learn leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html) and [threshold guidance](https://scikit-learn.org/stable/modules/classification_threshold.html): fit preprocessing on training data and keep threshold selection separate.
- [imbalanced-learn leakage guidance](https://imbalanced-learn.org/stable/common_pitfalls.html): resampling before a split contaminates evaluation; sampler candidates were not run here.
