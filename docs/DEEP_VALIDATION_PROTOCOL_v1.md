# SECOM deep validation protocol v1

Frozen before new fits, 6 December 2026. Only original development rows in the
saved seed-42 split may be evaluated. The held-out 314 rows stay sealed. Raw and
split SHA-256 hashes must match `data/manifest.json` before execution.

## Questions and hypotheses

1. Does a restricted inner-CV AP selection rule repeatedly choose one model,
   and what outer-fold performance does that procedure attain?
2. Do correlation-spectrum dimension rules retain substantially different
   numbers of components, and does PCA help the linear control?
3. Can ranking recover defects at fixed inspection budgets despite few default
   positive calls? Can training-derived thresholds improve balanced accuracy?
4. Are random-fold results sensitive to chronological validation?

The workflow families were selected after Batches 001 and 002 used these same
development observations. Nested CV here diagnoses the restricted selection
procedure. It does **not** remove prior family-discovery bias or provide an
independent confirmation. Only the untouched final holdout remains reserved
for external assessment, pending later human review.

## Frozen candidates and nested selection

Use the actual serialized candidate records in Batch 002's
`candidate_manifest.json`: E02, E03, E05, R03 and F12 (the original balanced
logistic L2 C=1 control). All use median imputation with empty features kept,
zero-variance filtering, standard scaling and the exact serialized estimator
parameters; no selectors or samplers. This follows the independent Iteration
04A audit's five-workflow proposal. No SVM calibration result enters.

Outer CV: five shuffled stratified folds on development only, seed 20260401.
Inner CV: three shuffled stratified folds within each outer-training set, seed
20260401 + one-based outer-fold number. Select largest mean inner-fold AP;
differences within 1e-12 tie in order F12, E02, E03, R03, E05. Require at least
16 outer-validation, 20 inner-validation, and 40 inner-training failures.
Save original row IDs and fold hashes. Refit the winner on full outer training
and score its validation set once. Primary metric is mean outer-fold AP; report
sample SD, ROC-AUC, default `.predict` confusion, MCC, pooled OOF metrics
separately, candidate selection frequency, inner margins and paired exploratory
fold comparisons. Five overlapping folds do not warrant a significance test.

## Dimensionality

On development data alone, median-impute, remove constant columns, standardize,
then compute a descriptive correlation PCA spectrum. Kaiser retains eigenvalues
strictly greater than 1. Broken Stick compares each descending variance share
to `sum(1/j for j in range(k,p+1))/p`; report both count-above-expectation and
the initial consecutive-prefix stopping convention. Condition Number 10 is
provisional because no course lecture definition was found: report the largest
rank k with sigma_1/sigma_k <= 10 and separately with lambda_1/lambda_k <= 10.
Near-zero eigenvalues are excluded. These definitions need lecturer review.
For downstream analysis, dimensions are estimated separately within each
training fold, including all imputation and scaling. Compare no PCA, fixed
10/25/50/100 and training-fold Kaiser/Broken Stick/condition rules for balanced
logistic regression on the established seed-42 five folds if runtime permits.

## Operations and calibration

Fold-local top 5%, 10%, and 20% review uses ceil(fraction * fold size), sorted
by descending probability and ascending original row ID at exact ties. Report
precision, recall, TP, FP and fold positives. Budgets illustrate possible
inspection workloads and are not selected using validation outcomes.

For the nested-selected pipeline, choose a threshold in each outer training
partition only from cross-fitted inner OOF predictions of that selected
workflow. Prespecified objective: maximize balanced accuracy over the sorted
unique inner scores plus 0.5; ties choose the larger threshold. Transfer it
unchanged to outer validation. Also report the default estimator prediction.
Threshold scores are exploratory because the model was chosen on the same
inner labels, but outer validation remains isolated.

Calibration sensitivity: E05 only, uncalibrated versus `CalibratedClassifierCV`
with the **full** preprocessing pipeline inside the calibrator, sigmoid method,
three training-only stratified folds. Evaluate on each outer validation fold;
report Brier, log loss and coarse five-bin reliability counts. No isotonic arm.
The small number of failures limits calibration precision.

## Temporal and stability design

Sort development observations by original timestamp, then row ID. Use fixed
chronological boundaries at the first distinct timestamp at or after 60%, 70%,
and 80% of sorted development rows. Each window trains on all earlier rows and
validates until the next boundary (last window through the end). Identical
timestamps cannot cross a boundary. Evaluate E02, E05, R03 with fixed parameters
and no tuning. Record date ranges, class counts, prevalence, missingness and
feature distribution summaries. AP and ROC-AUC require both classes.

Optional repeated CV uses seeds 11, 23, 37 for E02/E05/R03 if mandatory gates
and final verification have time remaining. Repeated folds are dependent.

## Runtime, failure and uncertainty rules

Run with BLAS/OpenMP and estimators restricted to one thread. Target total
session at most 160 minutes, reserve 20 minutes for final audit. Nested gate
has a 45-minute and 4-GiB resident-memory cap; save each completed fold before
the next. Stop a gate on critical leakage, identity or metric error. Skip an
optional study on unavailable packages or insufficient time, recording why.
Never fabricate a score for a failed or class-degenerate window. Save versions,
warnings, elapsed times, hashes and a machine-readable session manifest.
Do not infer a final winner from these analyses.
