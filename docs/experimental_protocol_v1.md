# SECOM experimental protocol v1 — December 3 team discussion

## Question and hypotheses

**Question.** How do missing-value imputation and dimensionality reduction affect detection of failed semiconductor production units in the high-dimensional, imbalanced UCI SECOM dataset?

- H1: adding missingness indicators can improve average precision over median imputation alone if missingness carries predictive information.
- H2: KNN imputation may change ranking quality relative to median imputation; the direction is unknown and must be measured.
- H3: PCA can reduce dimensionality and improve stability or runtime, but may discard low-variance signal relevant to rare failures. The number of retained components must be selected within training folds.
- H4: a one-sensor model may offer a useful interpretable benchmark, but its chosen sensor may vary across folds.

These are hypotheses, not conclusions from the initial baseline.

## Data, split, and evaluation

Use original UCI SECOM files: 1,567 rows, 590 numeric predictors, labels -1 = pass and +1 = fail, with a separate timestamp excluded from predictors. Convert fail to 1. Keep original row positions. The saved stratified split uses seed 42: 1,253 development rows (83 failures) and 314 held-out test rows (21 failures). The test rows remain unavailable for model selection, diagnostics, plotting, and threshold choice.

The versioned data manifest fixes the raw-file and split SHA-256 fingerprints. The current random split assumes retrospectively exchangeable observations. The timestamps are chronological, with 31 duplicated time values and one triplicated time value; matching times do not imply duplicate observations. Whether a future-production evaluation is needed remains a scientific question for a later iteration. Do not change the saved split in this baseline.

Use `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on development rows. Apply the **same fold assignments** to every candidate. Within each fold, fit all imputation, missingness indicators, variance filtering, scaling, PCA, and feature selection on training rows only; transform validation rows with the fitted steps. Save fold metrics, confusion counts at the fixed 0.5 threshold, predicted-positive rates, selected sensor indices, and out-of-fold probabilities with original row IDs. Each development row has one prediction per model. Never derive a selector or PCA basis from all development rows before CV.

## Metrics and comparisons

Primary metric: **average precision** from `average_precision_score` on failure probabilities, reported as mean and sample SD across the five folds. Do not label trapezoidal PR area as average precision. Secondary metrics: ROC-AUC and balanced accuracy. Also report TP, FP, TN, FN, predicted-positive rate at 0.5, prevalence, and development out-of-fold ROC and PR curves. Pooled out-of-fold curve areas are descriptive and are distinct from means of fold scores. Imbalance and only 83 development failures limit precision of comparisons; a 0.5 threshold may produce no positive calls despite useful probability rankings.

The core classifier comparison is balanced logistic regression, balanced random forest, and balanced histogram gradient boosting. Include the prior-only dummy as a reference and the one-attribute balanced logistic model as an interpretable baseline. Its univariate F-test selector must run inside each CV training fold; report which original sensor was selected in each fold and how often each appears. Use modest fixed model settings initially, with no broad search. Compare pipelines on identical folds, data, and metric definitions.

## Planned imputation and PCA study

Igor owns the detailed missing-value analysis. The agreed comparison should include: (1) median imputation, (2) median imputation plus missingness indicators, and (3) KNN imputation. Decide KNN neighbor count and distance scaling using development training data only; record settings and computational cost. Do not resample before splitting or introduce synthetic observations for this protocol.

For each planned PCA analysis, fit scaling and PCA inside the training fold and retain the number of components determined from that fold alone:

1. **Kaiser:** retain components whose eigenvalues exceed 1 when PCA is based on standardized features or the correlation matrix. State how zero-variance columns are removed and whether the rule is defined after imputation.
2. **Broken Stick:** compare observed explained-variance proportions to the broken-stick expectation for each ordered component; state the exact stopping convention before running results.
3. **Condition number 10:** **definition unresolved.** The course may mean a ratio of singular values of the retained data matrix, a ratio of covariance eigenvalues, or another criterion. These are not equivalent: the covariance eigenvalue ratio is the square of the singular-value ratio. Check course materials and agree on the matrix, norm, and component-selection rule before implementation.

Include a no-PCA reference for each imputation approach. Final comparison scope and feasibility should be fixed before viewing candidate outcomes; avoid selecting only favorable combinations after inspecting results.

## Fairness, uncertainty, and thresholds

Use matched folds and report paired fold differences from the reference, alongside each model's mean and SD. Five folds provide a descriptive uncertainty summary, not independent replicates or a formal significance claim. If uncertainty intervals are needed for the final report, agree in advance on a development-only repeated-CV or paired bootstrap procedure and state its dependence assumptions. Any tuning must use an inner split within the training portion of each outer fold. The held-out test may be used once only after the model and decision rule have been frozen.

Threshold selection is a **separate planned experiment**. Choose a target rule in advance (for example, minimum recall at an acceptable false-positive burden). Estimate the threshold using inner cross-validation or a training-only calibration subset inside each outer fold, then apply that fixed threshold to its untouched outer validation fold. Never choose a threshold on the same validation labels used to evaluate it. Compare the chosen rule with the fixed 0.5 threshold, including confusion counts and operational tradeoffs.

## Planned final-report outputs

| Output | Content |
|---|---|
| Data/split table | Counts, prevalence, missingness summary credited to Igor, saved split IDs |
| Model table | Per-fold and mean ± SD AP, ROC-AUC, balanced accuracy for matched comparisons |
| Diagnostic table | TP/FP/TN/FN and predicted-positive rate at 0.5 and at a properly chosen threshold |
| Selection table | PCA components by fold and criterion; single-sensor selection frequency |
| Figures | Development out-of-fold ROC and PR curves, paired AP differences, PCA variance/criterion plots, threshold tradeoff plots |
| Final assessment | One prespecified held-out test evaluation after all choices are frozen |
