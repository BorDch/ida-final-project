# Failure ranking in high-dimensional semiconductor process data: a SECOM development study

**Skoltech Intelligent Data Analysis — scientific report draft v2, 6 December 2026**
**Status:** Development-only results. Igor's missing-value and synthetic-data
investigations are pending integration. The reserved test partition has not
been evaluated. Tables, figures and source paths are indexed in the
[corrected table compendium](IDA_TABLES_FOR_REPORT_v2.md).

## Abstract

The UCI SECOM dataset contains 1,567 production observations, 590 numeric
sensor measurements, 104 failures and 41,951 missing sensor values. We study
failure ranking under severe class imbalance while preserving an original
stratified 80/20 development–holdout split. On the 1,253 development cases,
the original balanced random forest achieved 0.1965 mean five-fold average
precision (AP), while a later broad exploratory screen found an ExtraTrees
configuration (E05) at 0.2344. That screening estimate is selection-prone:
E05 exceeded its simpler E02 reference in only three of five matched folds.
A restricted five-workflow nested development procedure selected three
different workflows across five outer folds and achieved 0.1926 ± 0.0309
mean outer AP. On those new outer folds, fixed E02 had higher AP than E05 in
all five paired comparisons. The nested procedure remains conditional on
families chosen after prior development-data exploration and is not an
independent confirmation of a single model. PCA criteria retained very
different dimensions; none of the tested PCA reductions improved mean AP over
the full-feature logistic control on matched development folds. Nested model
scores detected 21 of 83 defects when the top 10% of validation cases were
reviewed, despite zero positive default-threshold calls. A training-derived
threshold found 51 defects but caused 372 false alarms. Chronological
development-only validation had much lower AP and few failures per window.
The study therefore supports a ranking-oriented, cautious interpretation,
with no final winner or deployment threshold yet established.

## 1. Introduction and research question

Semiconductor manufacturing produces many sensor measurements for each unit,
but only a small fraction of units fail. The [UCI SECOM data record](https://archive.ics.uci.edu/dataset/179/secom)
describes process measurements, pass/fail outcomes and a timestamp for each
production entity. Such data invite a practical question: can sensor readings
rank potentially defective units for inspection, and would a binary decision
rule produce a manageable number of false alarms? Anonymous features and
limited process metadata constrain interpretation. The aim here is predictive
assessment, not identification of causal process variables.

Three connected questions organize the analysis. First, how do modest baseline
models and subsequent ExtraTrees, random forest and selected-feature variants
compare in development CV? Second, can a predefined selection procedure
choose reliably among a small shortlist? Third, do dimensionality reduction,
probability calibration, decision thresholds and chronological validation
change the practical interpretation? Because the 104 failures are rare, we
use failure-class AP as the primary ranking metric, alongside ROC-AUC,
balanced accuracy, confusion counts and fixed inspection budgets. AP is the
non-interpolated quantity implemented by
[`average_precision_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html),
not trapezoidal area under a precision–recall curve.

## 2. Dataset, identity and exploratory characteristics

The source files are the original `secom.data`, `secom_labels.data` and
`secom.names`. Their SHA-256 fingerprints and the saved split fingerprint
match `data/manifest.json`. The original −1 label means pass and +1 means
fail; the software maps failure to 1. The UCI page describes 591 features
because it counts the timestamp, whereas the predictive matrix contains 590
numeric sensor columns. Timestamps are excluded from predictors and used only
for chronological sensitivity analysis. The saved seed-42 stratified split
contains 1,253 development cases with 83 failures and a sealed 314-case
holdout with 21 failures. No new result in this draft uses held-out
predictions, labels for model choice, or a changed partition.

| Characteristic | Observed value |
|---|---:|
| Full data: rows / numeric sensors / failures | 1,567 / 590 / 104 (6.64%) |
| Full data: missing sensor cells | 41,951 / 924,530 (4.54%) |
| Development: rows / failures | 1,253 / 83 (6.62%) |
| Development: missing sensor cells | 33,868 / 739,270 (4.58%) |
| Development: sensors with missing values | 506 / 590 |
| Development: rows with at least one missing value | 1,253 / 1,253 |
| Development: median / maximum missing sensors per row | 24 / 152 |

**Table 1.** Data identity and development-only missingness summary. Source:
verified UCI files, `data/manifest.json`, `data/splits/indices.json` and the
read-only Iteration 06 audit. The full-source missing total is descriptive
metadata, not a holdout model assessment. Detailed per-sensor missingness,
potentially informative missing patterns and the scientific interpretation of
missing mechanisms remain **pending Igor's analysis**.

![Development-only standardized PCA scree and cumulative variance](../results/experiments/deep_validation_001/pca_spectrum.png)

**Figure 1.** Development-only median-imputed, constant-filtered and
standardized PCA spectrum. It describes the training population; it is not a
validation-set-derived dimension choice.

## 3. Experimental design and safeguards

All models in the main comparisons use the saved development set. The original
baseline and exploratory batches use the same shuffled five-fold stratified
development CV, seed 42. Each training fold fits a median imputer
(`keep_empty_features=True`), zero-variance filter and standard scaler before
the classifier. Supervised selection and PCA, when present, are fitted within
the training fold. Fold records retain original row IDs, probabilities and
decisions. The fixed default decision is estimator `.predict`, usually the
0.5 probability rule. We report the arithmetic mean and sample SD of fold
metrics. A pooled out-of-fold AP is a separate descriptive measure because
its scores come from different fitted models.

The original baseline used a prior-only dummy, balanced logistic regression,
balanced random forest, balanced histogram gradient boosting, and an F-test
selected one-sensor balanced logistic model. Batch 001 evaluated 19
prespecified configurations. Batch 002 registered 59, completed 50 and
skipped nine because optional dependencies were unavailable. Both batches
are exploratory screening. Choosing the highest observed AP from many
development comparisons creates model-selection optimism, as described by
[Cawley and Talbot (2010)](https://www.jmlr.org/papers/v11/cawley10a.html).
Five folds also share training cases and are not independent replications.

The independent Iteration 04A audit proposed a restricted five-workflow
procedure: the serialized Batch 002 configurations F12 (balanced logistic
L2 C=1), E02 (ExtraTrees 200 trees, leaf size 2), E03 (ExtraTrees 200 trees,
leaf size 5), R03 (random forest 500 trees, leaf size 2), and E05 (ExtraTrees
500 trees, leaf size 2). Ensemble settings include `max_features="sqrt"`,
balanced class weights, seed 42 and one estimator worker. All share the
median-imputation pipeline. The five shuffled stratified outer development
folds use seed 20260401; within each outer-training partition, three inner
folds use seed 20260401 plus the one-based outer fold. Highest mean inner AP
selects the workflow, with predeclared near-tie order F12, E02, E03, R03,
E05. The selected pipeline is refitted on the full outer-training partition
and scored once on its outer validation set. Fixed candidate fits on those
outer folds were added later only for paired diagnosis; their scores did not
alter the selection rule.

This is a **restricted procedure assessment**, not independent confirmation.
The family shortlist was chosen after Batches 001 and 002 had already used
the same development observations. Nested CV cannot undo that prior family
discovery. The final untouched holdout is the only reserved external
assessment, and its use awaits a separately reviewed protocol.

## 4. Missing values and dimensionality methods

### 4.1 Missing-value treatment

Median imputation is the common comparison pipeline. The imputer learns
medians on the current training fold, including within the new calibration
procedure, and transforms validation cases once. This gives a consistent
reference while retaining empty columns until the subsequent variance filter.
Batch 002 compared some matched median versus native-NaN tree inputs, but
their AP differences were mixed and small: N02–N01 −0.0094, N04–N03 +0.0013,
and N06–N05 −0.0076 mean paired AP. These are screening observations, not a
general claim about missing-value mechanisms. The planned median-plus-
indicator and KNN comparisons, as well as any synthetic-data methods, are
**pending Igor's independent results**. Their training-only fit boundaries
and fold alignment must be verified before integration.

### 4.2 PCA spectrum and retention rules

Descriptive PCA uses development data only: median imputation, removal of
constant columns and standardization. This leaves 474 of 590 columns,
numerical rank 469 and five covariance eigenvalues below 10⁻¹⁰. For each
classification fold, the same transformations and the PCA basis are instead
fit on that fold's training observations. The following mathematical
conventions were implemented with small synthetic-matrix tests:

- **Exact correlation Kaiser (Iteration 07 correction):** after
  `StandardScaler` population-variance standardization, divide squared
  singular values by the fold-training row count `n`, and retain values
  strictly above 1. The earlier saved implementation divided by `n−1`;
  that sample-covariance convention is preserved as a separate comparison.
- **Broken Stick:** compare each descending explained-variance share with
  `(1/p) Σ[j=k..p] 1/j`; retain the consecutive prefix above expectation.
  The total count above expectation is also recorded.
- **Condition Number 10:** report the largest retained dimension satisfying
  `σ₁/σₖ ≤ 10` and, separately, `λ₁/λₖ ≤ 10`. Since λ is σ squared up to a
  common scaling factor, these produce different dimensions.

| Rule | Full-development descriptive dimension | Training-fold range |
|---|---:|---:|
| Earlier sample-covariance Kaiser (preserved) | 113 | 112–116 |
| Exact correlation-matrix Kaiser (corrected) | 113 | 112–115 |
| Broken Stick prefix | 79 | 76–79 |
| Singular-value condition 10 | 202 | 197–201 |
| Covariance-eigenvalue condition 10 | 54 | 51–55 |

**Table 2.** Source: `pca_spectrum.csv`, `pca_descriptive.json` and
`pca_fold_dimensions.csv` in the deep-validation directory and
`pca_convention_audit.json` in the consolidation directory, plus
`pca_correction_001/fold_1_result.json`. The full-data
column is descriptive; only fold-training dimensions enter classification.
The denominator distinction changes fold 1 from 116 to 115 components.
Only that changed fold was refitted under the exact correlation rule.
Its AP is 0.1561 versus 0.1803 for the preserved 116-component result;
the corrected five-fold mean is 0.1268 ± 0.0221 (sample SD), versus
0.1317 ± 0.0310 under the old convention. The other four fold results
are identical by construction. These are exploratory development folds.
No lecturer slide or assignment defining Broken Stick and Condition Number 10
was available in the repository. These conventions are **provisional** until
the actual course definitions are confirmed.

## 5. Classification results

### 5.1 Baseline and exploratory screening

| Development CV pipeline | Mean fold AP ± SD | Mean ROC-AUC | Default TP / FP |
|---|---:|---:|---:|
| Prior dummy | 0.0662 ± 0.0020 | 0.5000 | 0 / 0 |
| Balanced logistic | 0.1628 ± 0.0547 | 0.6337 | 25 / 124 |
| Balanced random forest | 0.1965 ± 0.0366 | 0.7082 | 0 / 0 |
| Balanced histogram gradient boosting | 0.1871 ± 0.0429 | 0.6949 | 1 / 3 |
| One-sensor logistic | 0.1823 ± 0.0637 | 0.6821 | 55 / 367 |

**Table 3.** Original baseline seed-42 development folds, from
`results/cv_folds.csv`, `cv_summary.csv` and `oof_probabilities.csv`.
The one-sensor model's higher default recall came with many false alarms.

Batch 001's ExtraTrees 200-tree, leaf-2 configuration achieved mean AP
0.2223 ± 0.0321 on the same folds. Batch 002's E05 reached 0.2344 ±
0.0299, E03 0.2340 ± 0.0739, and R03 0.2223 ± 0.0461. The E05–E02 paired
AP difference was only +0.0121 ± 0.0291, positive in three of five folds;
E05 exceeded R03 in two of five. Default E05 predictions called no failures.
The larger E03 fold SD and changing paired signs caution against declaring
an exploratory winner. The complete [Table 3 of the compendium](IDA_TABLES_FOR_REPORT_v2.md)
includes exact candidate sources and fixed-budget results.

![Exploratory mean AP and separate fixed outer paired diagnostics](../results/experiments/consolidation_001/figure_candidate_evidence_v2.png)

**Figure 2.** Left: mean AP and descriptive fold variability from the broad
development screen. Right: fixed E02–E05 comparisons on the nested outer
folds, produced later for paired diagnosis. The panels use different folds
and must not be interpreted as one ranking.

### 5.2 Reduced-feature classifiers

On the established seed-42 folds, full-feature balanced logistic AP was
0.1628 ± 0.0547. Fixed PCA dimensions 10, 25, 50 and 100 yielded 0.1325,
0.1329, 0.1200 and 0.1301 mean AP. Training-fold exact-correlation Kaiser,
Broken Stick, singular-condition and eigen-condition
choices yielded 0.1268, 0.1262,
0.1420 and 0.1219 respectively. These PCA variants did not improve the
measured mean AP over the full-feature linear control. ANOVA-selected 100
features reached 0.1587 ± 0.0366 in Batch 001, closer to that control but
still below it. Full-feature logistic predictions reproduced the original
baseline fold AP exactly. This establishes a negative result for the
**tested linear PCA pipelines**, not for every conceivable representation.

Batch 002 supervised selectors also failed to improve mean AP over their
unchanged logistic or ExtraTrees references. F08, a 30-feature correlation
selector with ExtraTrees, reached 0.1989 ± 0.0410 versus E02's 0.2223 ±
0.0321 on matched folds. Its five selected sets shared seven sensor indices
and had 67 in their union. Sensor index 103 appeared in all five F08 sets,
but neither its physical meaning nor causal role is known. Feature-selection
frequency alone is insufficient for a process recommendation.

### 5.3 Restricted nested selection

| Outer fold | Inner-selected workflow | Outer AP | Outer ROC-AUC |
|---:|---|---:|---:|
| 1 | E05 | 0.1805 | 0.6408 |
| 2 | R03 | 0.1699 | 0.6853 |
| 3 | E03 | 0.1749 | 0.7494 |
| 4 | E03 | 0.1921 | 0.7460 |
| 5 | E03 | 0.2458 | 0.7489 |
| **Mean ± sample SD** | **E03 3/5; E05 1/5; R03 1/5** | **0.1926 ± 0.0309** | **0.7141 ± 0.0492** |

**Table 4.** Restricted selection-procedure outer CV. Sources: `nested_inner.csv`,
`nested_fold_*_plan.json`, `nested_folds.json` and `nested_oof.csv` in
deep validation. Pooled selected OOF AP is 0.1481, a different descriptive
quantity from the mean of fold APs.

The selected workflow varied by outer fold. Fixed candidate fits made only
for paired diagnosis on these same outer folds gave mean AP 0.2228 for E02,
0.2077 for E05, 0.1847 for E03 and 0.1837 for R03. E02 exceeded E05 in
all five paired outer folds, reversing E05's small exploratory mean edge.
E03 was selected in three folds even though fixed E02 scored higher on each
of those validation folds. This illustrates how a small inner sample can make
the selection rule unstable. It does not establish E02 as a final winner:
the fixed references were examined after previous broad development
exploration, and outer folds are related. No significance claim follows.

## 6. Ranking, decisions and calibration

AP evaluates how a score orders failures across thresholds; a default binary
decision evaluates one operating point. The tree workflows can assign
relatively higher scores to defective units while keeping all scores below
the default positive-decision threshold. This explains why the nested
procedure's mean AP was 0.1926 yet its default predictions had TP 0, FP 0,
TN 1,170 and FN 83. Its mean balanced accuracy at that rule was 0.5.

| Prespecified fold-local review budget | Reviewed units | Defects found | Mean precision | Mean recall |
|---|---:|---:|---:|---:|
| Top 5% | 65 | 14 / 83 | 0.2154 | 0.1713 |
| Top 10% | 128 | 21 / 83 | 0.1646 | 0.2544 |
| Top 20% | 253 | 37 / 83 | 0.1462 | 0.4456 |

**Table 5.** Nested-selected outer predictions; `ceil(q × fold size)` units
per fold, ties resolved by original row ID. Means are unweighted fold means.
These are illustrative inspection capacities, not factory requirements.

For threshold sensitivity, each outer fold chose a score threshold maximizing
balanced accuracy using only cross-fitted inner predictions of its selected
workflow. Transferring that threshold to the untouched outer validation fold
produced TP 51, FP 372, TN 798, FN 32. Mean fold precision was 0.120,
recall 0.615, balanced accuracy 0.649 and positive-call rate 0.338. Thus the
apparent recall gain could require flagging about one-third of all units and
produces more than seven false alarms per true defect found. The same inner
labels selected the candidate and optimized its threshold, so this remains
exploratory despite isolated outer assessment. Without an agreed cost of
false alarms, inspection capacity or minimum recall, it cannot define a
deployment rule.

For fixed E05, uncalibrated and three-fold training-only sigmoid-calibrated
probabilities had mean Brier scores 0.059536 and 0.059530 and mean log losses
0.229306 and 0.226192. Mean AP was 0.207684 in both. The full preprocessing
pipeline was inside the calibrator, avoiding Batch 001's known SVM
inner-calibration issue. The small changes and sparse failures do not support
a strong calibration improvement claim. The five-bin reliability plot is
descriptive; empty or low-count bins are common. Scikit-learn's
[calibration guidance](https://scikit-learn.org/stable/modules/calibration.html)
motivates keeping calibration data separate from the score evaluation data.

![Nested review budgets and separate E05 reliability diagram](../results/experiments/deep_validation_001/operational_figures.png)

**Figure 3.** Left: nested-selected fold-local review-budget rates. Right:
fixed E05 uncalibrated and sigmoid reliability diagnostics. The panels
evaluate different workflows and should be interpreted separately.

## 7. Chronological sensitivity

The random split and shuffled folds implicitly treat cases as retrospectively
exchangeable. To test sensitivity to that assumption without changing the
sealed holdout, development observations were ordered by original timestamp.
Training used earlier cases and validation used three later windows at
prespecified 60%, 70% and 80% development-order boundaries. Identical
timestamps did not cross training/validation boundaries. E02, E05 and R03
were fitted with fixed serialized parameters and no chronological-label
tuning.

| Later validation window | Failures / rows | Prevalence | E02 AP | E05 AP | R03 AP |
|---|---:|---:|---:|---:|---:|
| Sep 19–25, 2008 | 3 / 126 | 2.38% | 0.0368 | 0.0676 | 0.0998 |
| Sep 25–Oct 2, 2008 | 7 / 125 | 5.60% | 0.0550 | 0.0578 | 0.0696 |
| Oct 2–17, 2008 | 16 / 251 | 6.37% | 0.0693 | 0.0678 | 0.1254 |

**Table 6.** Development-only chronological validation. Exact timestamp
ranges, ROC-AUC, train/validation missingness and row-level scores are in
`temporal_windows.csv`, `temporal_shift.csv` and `temporal_predictions.csv`.

![Chronological development-only average precision and failure prevalence](../results/experiments/consolidation_001/figure_temporal_sensitivity_v2.png)

**Figure 4.** Later-window AP for three fixed workflows, with failure
prevalence shown as a descriptive reference. The windows contain only 3, 7
and 16 failures; do not read the connecting lines as a precise time trend.

All three candidates scored markedly lower AP in these chronological windows
than in random development CV. This is an important sensitivity signal, but
the windows have different prevalence and training sizes, and the first
contains only three failures. ROC-AUC also varied, with several estimates
near 0.5. Development missingness fell from 5.16%, 4.95% and 4.76% in the
successive training histories to 3.75%, 3.40% and 3.87% in their corresponding
validation windows. These differences are consistent with changing data
conditions, but do not prove a particular drift mechanism or support a
reliable prospective performance estimate. The holdout was not repurposed
as a later temporal block.

## 8. Limitations and reproducibility

Only 83 distinct development failures are available. Fold AP and selected
model ranks vary; overlapping fold training sets do not justify treating
five values as independent experiments or claiming statistical significance.
The earlier sample-covariance Kaiser rule is one component larger in
training fold 1 than the exact correlation-matrix rule; the corrected
fold-1 AP was 0.1561 and the corrected five-fold mean was 0.1268.
The nested procedure was designed after
broad family exploration on the
same development observations. Its outer folds diagnose the restricted
selection rule but cannot remove that earlier bias. The E05–E02 contrast
changes sign across evaluation designs. Anonymous sensors limit substantive
interpretation, and no intervention establishes causality. Factory inspection
capacity and false-alarm costs were not supplied. Chronological windows are
small, with changing failure prevalence. Detailed missingness experiments
are pending Igor's contribution.

An independent Iteration 06 script recomputed 25 baseline, 95 Batch 001,
250 Batch 002 and five nested outer fold records from saved row predictions,
plus 75 inner AP values, ten calibration fold records, nine chronological
candidate-window results, PCA rules and 457 prior artifact hashes. It found
no metric or fingerprint discrepancies and no held-out prediction rows.
The original deep-validation run recorded a 50.985-second nested experiment
duration. It had no 4-GiB memory guard and saved scores only at completion.
Iteration 07 added an opt-in future-run checkpoint mode that atomically
publishes each completed outer fold and checks configuration and artifact
hashes on resume. It also applies a 4-GiB **virtual address-space** limit
before fitting. This is not a resident-memory guarantee; peak resident
memory remains unmeasured. The completed historical metrics were not rerun.
The original hardcoded session-duration field remains nonportable; the new
checkpoint mode starts a fresh monotonic timer and requires a new output
directory.

## 9. Conclusions and integration plan

The strongest supported conclusion is about **evaluation behavior**, not a
winning classifier. On development data, several ensemble scores rank
failures above chance prevalence, but default decisions can miss every
failure. A training-derived threshold recovers many failures at a large
false-alarm burden. The restricted nested selector did not repeatedly
choose one workflow, and paired outer diagnostics did not support the
earlier small E05 lead over E02. Tested PCA reductions did not help the
balanced logistic control, while the exact course-specific retention
conventions remain to be confirmed. Chronological windows make it unsafe
to equate random-CV results with future-production performance.

Before final model or holdout decisions, integrate Igor's EDA and imputation
experiments under the saved data identity and fold rules; obtain the actual
IDA assignment and PCA lecture definitions; agree on an operational review
budget or false-alarm objective; and review a frozen final workflow and
once-only holdout protocol. No final winner or deployment threshold is
recommended from the current evidence.

## References and evidence provenance

1. McCann, M., and Johnston, A. (2008). [SECOM dataset](https://archive.ics.uci.edu/dataset/179/secom), UCI Machine Learning Repository, DOI [10.24432/C54305](https://doi.org/10.24432/C54305). Dataset description and attribution verified against the UCI record.
2. Cawley, G. C., and Talbot, N. L. C. (2010). [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://www.jmlr.org/papers/v11/cawley10a.html), *Journal of Machine Learning Research* 11:2079–2107. Publication details and methodological claim verified on the journal page.
3. Scikit-learn developers. [`average_precision_score` documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html), version 1.9.1. Defines non-interpolated AP used here.
4. Scikit-learn developers. [Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html) and [probability-calibration guidance](https://scikit-learn.org/stable/modules/calibration.html), version 1.9.1. Document training-only preprocessing and calibration separation.
5. Local verified evidence: `results/oof_probabilities.csv`, final Batch 001 report and run OOF files, Batch 002 candidate manifest and aggregate OOF, deep-validation configs/fold plans/OOF, and `results/experiments/consolidation_001/independent_audit.json`. These are **this study's measurements**, not literature comparisons. Exact artifact-to-table mappings appear in the table compendium.

**Pending integration note:** Replace the missing-data subsection and update
Tables 1 and 6 after receiving Igor's verified artifacts. Keep separate
protocols explicit if his folds or preprocessing differ. Obtain the actual
course brief before claiming full assignment compliance.
