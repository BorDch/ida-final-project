# Igor notebook integration — December 9 review draft

## Source and audit decision

The supplied [notebook](../../incoming/igor/secom_imputation_study.ipynb) is the source of Igor's preprocessing implementation. Its 29 cells include the raw-file checks, fold export, executed EDA, plots and a final SVM paragraph. The archived [fold matrices](../../incoming/igor/imputed.zip) reproduce the notebook's three preprocessing functions on all five saved development folds. The maximum absolute matrix difference in the independent rerun was `2.27e-13`; the reproduced CSV matches the notebook's printed SHA-256 `692ed8590f5e099abf666978a90ffa20a66ec7fb952320c7f7e749703152993d`. No preprocessing defect was found in this scope, so no correction was applied.

The notebook's SVM section links to `results/imputation_study/summary.md`. That file is absent. No separate SVM script, predictions, or configuration was found in `incoming/` or `results/`. Therefore the SVM performance claim is not integrated as a verified result.

## Method, ready for Methods

The 1,253 saved development observations retain their original zero-based UCI row IDs and 590 numeric sensor columns; raw `+1` is failure (`1`). For each of the five shuffled stratified development folds (seed 42), Igor screened training-fold, nonconstant sensor pairs with absolute Spearman correlation at least 0.8 on at least 100 shared observations. A candidate donor was accepted only if every shared observed value matched exactly and the target varied. Donors were ordered by descending overlap, then sensor index. Missing values were copied from the first originally observed donor in the same row, without cascading copied values. A sensor was marked sparse when more than half of its **original training-fold** readings were absent. Remaining sparse gaps used `KNNImputer(n_neighbors=5, weights="uniform")` on nonconstant columns scaled by a training-fitted `StandardScaler`; sklearn's default distance is `nan_euclidean`. Estimates were returned to original units. Remaining other gaps used medians fitted after donor copying on the training fold; an entirely empty training column would receive zero through `keep_empty_features=True`. Originally observed readings were preserved.

## Leakage and provenance audit

- The three raw UCI file hashes and saved split hash match `data/manifest.json`; the split equals the seed-42 stratified 80/20 partition. The archive uses exactly the 1,253 development row IDs, correct labels, feature names and five seed-42 fold assignments. No reserved holdout row ID occurs in an NPZ or OOF prediction.
- The notebook computes donors and the `>0.5` sparse mask from `training` within each fold. It fits median, active-column selection, scaler, KNN reference and downstream classifier only on that fold's training rows. Validation features enter only the fitted `transform`; validation labels enter scoring after model fit.
- The five saved sparse masks each contain 24 sensors; each donor map has 16 targets. All archived train and validation matrices are finite, preserve every originally observed reading exactly, and reproduce every transformed entry within `1e-11` absolute and relative tolerance. The CSV's fold-specific validation matrices also agree with the NPZ files.
- The combined CSV is an EDA/export table. It must not replace the fold-matched NPZ training matrices for model comparison, because its rows were prepared under different fold fits.

Audit artifacts: [reproduction script](../../scripts/run_igor_notebook_15.py), [fold audit](../../results/experiments/igor_notebook_15/preprocessing_audit.csv), [configuration](../../results/experiments/igor_notebook_15/configuration.json), [exact scores](../../results/experiments/igor_notebook_15/predictions.csv), and [independent metric verification](../../results/experiments/igor_notebook_15/independent_verification.json). The audit compiled only the three function definitions from notebook cells 6 and 8; it did not execute Run All or write into Igor's paths.

## Matched exploratory comparison

All rows below use the same five saved development folds and fixed historical F12 and E02 configurations, with `VarianceThreshold`, then `StandardScaler`, then the classifier after imputation. The reference is the previously verified, training-fold-fitted median workflow. Scores are failure-class probabilities; AP and ROC-AUC are means of five fold metrics. SD is the sample SD of fold AP. Confusion totals use the default 0.5 probability threshold. These are exploratory development results, not a new nested or holdout estimate.

| Classifier | Preprocessing | Mean fold AP ± SD | Mean ROC-AUC | Δ mean fold AP vs median | TN / FP / FN / TP |
|---|---|---:|---:|---:|---:|
| F12 logistic | Median reference | 0.1628 ± 0.0547 | 0.6337 | reference | 1046 / 124 / 58 / 25 |
| F12 logistic | **Igor donor + sparse KNN + median** | 0.1550 ± 0.0413 | 0.6359 | −0.0078 | 1046 / 124 / 58 / 25 |
| E02 ExtraTrees | Median reference | 0.2223 ± 0.0321 | 0.7350 | reference | 1170 / 0 / 83 / 0 |
| E02 ExtraTrees | **Igor donor + sparse KNN + median** | 0.1978 ± 0.0637 | 0.6824 | −0.0245 | 1170 / 0 / 83 / 0 |

Fold-wise Igor-minus-median AP differences, folds 1–5: F12 `+0.0226, +0.0059, −0.0551, +0.0002, −0.0127`; E02 `−0.0556, −0.0555, −0.0479, −0.0580, +0.0947`. Igor's method is lower on mean AP for both classifiers; E02's fifth fold improves. These five correlated exploratory differences are not a significance test.

The Igor classifier fit and score time summed across folds was 1.40 s for F12 and 1.73 s for E02. The separate repeat of the notebook preprocessing **plus audit checks** took 39.80 s across the five folds; the two classifiers shared those fitted matrices. The historical median reference recorded 0.21 s for F12 and 1.51 s for E02 for imputation, fitting and scoring together. These timings have different scopes and come from different runs, so they are not a controlled speed comparison. Sources: [Igor folds](../../results/experiments/igor_notebook_15/fold_metrics.csv), [repeat preprocessing timing](../../results/experiments/igor_notebook_15/preprocessing_timing_repeat.csv), [reference folds](../../evidence_12/imputation/median_variants/fold_metrics.csv). All 20 fold metrics and 5,012 OOF rows were recomputed from saved hexadecimal probabilities and original labels by the [read-only verifier](../../scripts/verify_igor_notebook_15.py). The independent scaled sklearn KNN5 arm in Iteration 11B is a separate method and is not attributed to Igor.

## Figure selection and Results text

**Recommended EDA figure:** [missing fraction and monthly group availability](../../results/experiments/igor_notebook_15/eda_missingness.png), recreated from notebook cell 22 by [this renderer](../../scripts/plot_igor_eda_15.py) using only saved development rows. Caption: *Left, number of sensors by original missing fraction among 1,253 development observations. Right, monthly fraction of units missing each of the eight most incomplete exact missingness-pattern groups; labels give the representative sensor and group size. The groups describe shared absence, not a process cause. July contains only 47 units, so month-to-month comparisons are descriptive.* The notebook also shows an ECDF for sensors 085 and 157 (cell 18), useful as supplementary context, but the missingness figure makes the sparse-group and time-availability limitations clearer.

**Proposed Results paragraph:** Across five matched development folds, Igor's donor-first sparse KNN workflow yielded mean failure AP 0.1550 (sample SD 0.0413) with fixed F12 logistic regression, versus 0.1628 (0.0547) for median imputation. With fixed E02 ExtraTrees, the corresponding values were 0.1978 (0.0637) and 0.2223 (0.0321). Mean ROC-AUC was 0.6359 versus 0.6337 for F12 and 0.6824 versus 0.7350 for E02. At the unmodified 0.5 threshold, F12 made 25 true-positive and 124 false-positive calls under both imputers; E02 made no positive calls under either. Fold-wise differences varied, notably E02 fold 5, so the development evidence does not establish a general advantage for either imputation method. The originally observed sensor readings remained unchanged throughout.

## SVM claim ledger

| Claim | Status |
|---|---|
| Notebook states three arms: donor + fold median, donor + scaled five-neighbor fill, donor + empirical hot deck. | Verified as a statement in cell 28 only; no code for these SVM arms was supplied. |
| Notebook states a class-balanced RBF SVM and failure AP under an unavailable sparse-sensor group. | Verified as a statement in cell 28 only; model settings, split, stress construction, scores and results are unverified. |
| `results/imputation_study/summary.md` contains SVM results. | Unverified: file absent. |
| Any numerical SVM benefit or comparison with the F12/E02 experiment. | Unverified; exclude from report tables and defense claims. |

## Remaining review steps before December 14

1. Ask Igor for `results/imputation_study/summary.md`, the SVM script/notebook cells, exact settings, stress-test construction, row-level scores and fold IDs. Keep SVM findings labeled unverified until checked against the saved split.
2. Resolve the five local historical-source hash mismatches before asserting that *local* historical files are byte-identical to the frozen portable copies. The 683 portable copies themselves pass their recorded hashes. Do not rewrite the frozen evidence to make the check pass.
3. Have the team review the table, Figure caption and Results wording. Decide whether the exploratory imputation comparison belongs in the main report or supplement. Keep the held-out test sealed until the separate preregistered final evaluation step.

The read-only portable verification passed 683 hashes. The existing Iteration 07 verifier also passed in portable mode with 459 historical and correction fingerprint checks, and the course PCA verifier passed its 7,518 OOF identity checks. The optional portable `--with-originals` check and default local Iteration 07 verifier fail on historical source hashes: `results/experiments/deep_validation_001/{02_NESTED_REPORT.md,04_OPERATIONAL_EVALUATION.md,05_TEMPORAL_ROBUSTNESS.md,FINAL_SCIENTIFIC_REPORT.md,inner_reproduction.json}` differ from their frozen recorded bytes. These are pre-existing local evidence files; none was changed by this integration. The full test suite passed (45 tests, three existing sklearn warnings).
