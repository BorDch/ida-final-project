# SECOM Experimental Batch 002 protocol — frozen before model runs

Status: preregistered exploratory screening, 5 December 2026. This protocol extends [EXPERIMENTAL_PROTOCOL_v1.md](EXPERIMENTAL_PROTOCOL_v1.md) and follows the [Batch 001 audit](../results/experiments/BATCH_001_AUDIT.md). No Batch 002 scores were inspected while choosing this registry. Any later amendment must have a new version and an explicit exploratory label; do not append candidates because an observed score looks favorable.

## Questions and hypotheses

1. **Tree complexity:** Do leaf size, tree count, and feature fraction change failure ranking for ExtraTrees and Random Forest on matched folds? More trees may reduce Monte Carlo variation; larger leaves may regularize rare-failure predictions. Neither is assumed to improve AP.
2. **Boosting families:** Do controlled HistGradientBoosting changes, conventional GradientBoosting, or already-installed external libraries change AP and fold stability? Family comparisons are exploratory because implementations and weighting capabilities differ.
3. **Imbalance:** Does removing class weights or applying training-fold-only resampling alter AP and default-threshold behavior? Recall gains may increase false positives and need not improve ranking.
4. **Supervised selection:** Do ANOVA, mutual information, sparse L1, and target-aware correlation filtering produce competitive smaller models? Selected sensors, including index 103, may be unstable across folds; association is not causation.
5. **Native NaNs:** On estimators that support NaNs in pinned sklearn 1.9.1, does direct NaN handling change AP relative to median imputation when all other steps match? This ablation does not combine scaling or variance filtering.
6. **Top-k operations:** At fixed inspection budgets, how many failures appear among the highest-risk 5%, 10%, and 20% of each validation fold? This is an evaluation of fixed ranking budgets, not threshold optimization.

The primary estimand remains mean five-fold average precision (AP) for retrospective exchangeable development observations. Screening and any winner named from these same folds are exploratory, not confirmatory.

## Immutable data and metric rules

Validate original raw SHA-256 fingerprints against `data/manifest.json` and reuse `data/splits/indices.json` exactly. Use only the 1,253 saved development rows (83 failures) for fitting, scoring, diagnostics, and selection. The 314 held-out rows stay sealed; their IDs may be used only to assert disjointness. Positive class is original `+1` mapped to `1`; timestamps are excluded. Use the established `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on development rows and save ordered row-ID pairs and their hashes. All learned preprocessing, selectors, balancing, and model fitting belong inside the current outer training fold. No decision threshold is optimized in Batch 002.

For each candidate, save one OOF failure score/probability and default `.predict` decision per development row, with fold and original row ID. AP is `average_precision_score` on the score/probability, ROC-AUC is `roc_auc_score`, and fold means use sample SD (`ddof=1`). Report balanced accuracy, precision and recall (`zero_division=0`), MCC, and TN/FP/FN/TP from default `.predict`; record predicted-positive rate and fold prevalence. Probability calibration is not introduced. For any estimator lacking comparable positive-class scores, log failure and do not substitute another estimator.

**Top-k rule:** within each validation fold of size `n`, let `k = ceil(q*n)` for `q ∈ {0.05, 0.10, 0.20}`. Sort by failure score descending and break exact ties by original integer row ID ascending; select exactly `k` rows. `Precision@Top q = selected failures/k`; `Recall@Top q = selected failures/all failures in that fold`. Record `k`, selected-failure count, numerator and denominator, fold prevalence, and mean ± sample SD across folds. The stable ID tie break is an administrative rule, not evidence of risk difference. Do not compute top-k on pooled OOF scores for the primary comparison because scores from different fitted folds need not be on the same scale. Any pooled view is descriptive and labeled separately.

## Common configurations and anchors

All settings not overridden below are the defaults of the pinned package versions in `pyproject.toml`, serialized through `get_params` before fitting. Tree/boosting/selection candidates use `SimpleImputer(strategy="median", keep_empty_features=True) → VarianceThreshold(threshold=0) → StandardScaler() → optional selector → estimator`, preserving the Batch 001 comparison pipeline. Scaling is retained for matched pipeline comparisons despite not being required by trees. Seeds: outer CV 42; stochastic estimators and selectors 42; `n_jobs=1` or equivalent; numerical BLAS/OpenMP/MKL threads 1. The five folds, metric definitions, preprocessing order, default decision rule, and anchors are immutable. A reused anchor is scored for new metrics from its existing OOF file without refitting or changing its artifacts.

- **ET base:** `ExtraTreesClassifier(n_estimators=200, min_samples_leaf=2, max_features="sqrt", class_weight="balanced", n_jobs=1, random_state=42)`; Batch 001 completed reference `E02`.
- **RF base:** `RandomForestClassifier(n_estimators=200, min_samples_leaf=2, max_features="sqrt", class_weight="balanced", n_jobs=1, random_state=42)`; its older 100-tree baseline is `R01`.
- **HGB base:** `HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=0, class_weight="balanced", early_stopping="auto", random_state=42)`; original baseline `H01`. Keep `early_stopping="auto"` for every HGB variant; record whether it activates in each training fold.
- **LR base:** `LogisticRegression(C=1, penalty="l2", solver="lbfgs", class_weight="balanced", max_iter=2000, random_state=42)`; Batch 001 completed reference `F12`.
- **GB base:** `GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=2, min_samples_leaf=1, random_state=42)`; no class weighting because this estimator lacks a class-weight parameter.

## Frozen initial registry: 53 configurations

Rows below are the complete intended initial grid, not a Cartesian product. Each row is one candidate ID. “Reuse” means no new fit; “conditional” means the exact candidate is planned but must be marked skipped if imbalanced-learn is absent. An unchanged base setting is inherited exactly, including preprocessing and seed. There are **53 initial IDs**: 41 expected new sklearn fits, 6 reused references, and 6 conditional imbalanced-learn candidates. The manifest starts every row as `planned`; execution updates each to `completed`, `failed`, or `skipped` with a reason. Do not treat a skipped candidate as an unsuccessful metric result.

### A. ExtraTrees — 10 IDs

| ID | Trees | Minimum leaf | Max features | Class weight | Plan |
|---|---:|---:|---|---|---|
| E01 | 200 | 1 | sqrt | balanced | fit |
| E02 | 200 | 2 | sqrt | balanced | reuse Batch 001 |
| E03 | 200 | 5 | sqrt | balanced | fit |
| E04 | 200 | 10 | sqrt | balanced | fit |
| E05 | 500 | 2 | sqrt | balanced | fit |
| E06 | 200 | 2 | 0.5 | balanced | fit |
| E07 | 200 | 2 | 1.0 | balanced | fit |
| E08 | 200 | 2 | sqrt | None | fit |
| E09 | 500 | 5 | sqrt | balanced | fit |
| E10 | 500 | 2 | 0.5 | balanced | fit |

### B. Random Forest — 8 IDs

| ID | Trees | Minimum leaf | Max features | Class weight | Plan |
|---|---:|---:|---|---|---|
| R01 | 100 | 1 | sqrt | balanced | reuse original baseline |
| R02 | 200 | 2 | sqrt | balanced | fit |
| R03 | 500 | 2 | sqrt | balanced | fit |
| R04 | 200 | 5 | sqrt | balanced | fit |
| R05 | 200 | 10 | sqrt | balanced | fit |
| R06 | 200 | 2 | 0.5 | balanced | fit |
| R07 | 200 | 2 | 1.0 | balanced | fit |
| R08 | 200 | 2 | sqrt | None | fit |

ET/RF paired contrasts with all parameters matched are E02/R02, E03/R04, E04/R05, E05/R03, E06/R06, E07/R07, and E08/R08. R01 is a historical reference with a different tree count, not a direct matched comparison.

### C. Gradient boosting — 10 IDs

| ID | Estimator | Change from family base | Plan |
|---|---|---|---|
| H01 | HGB | none | reuse original baseline |
| H02 | HGB | max_iter=200 | fit |
| H03 | HGB | learning_rate=0.05 | fit |
| H04 | HGB | max_iter=200, learning_rate=0.05; prespecified interaction | fit |
| H05 | HGB | max_leaf_nodes=15 | fit |
| H06 | HGB | min_samples_leaf=10 | fit |
| H07 | HGB | l2_regularization=1 | fit |
| H08 | HGB | class_weight=None | fit |
| G01 | conventional GradientBoosting | GB base | fit |
| G02 | conventional GradientBoosting | GB base with n_estimators=200 | fit |

G01/G02 are unweighted and differ from HGB in implementation and feature handling; any cross-family difference is descriptive. External libraries are listed under optional candidates below and skipped if absent.

### D. Imbalance — 7 IDs

| ID | Estimator | Intervention | Exact sampler / weighting | Plan |
|---|---|---|---|---|
| I01 | LR base | no balancing | class_weight=None | fit |
| I02 | LR base | random oversampling | RandomOverSampler(sampling_strategy=0.25, random_state=42), class_weight=None | conditional |
| I03 | ET base | random oversampling | same sampler, class_weight=None | conditional |
| I04 | LR base | SMOTE | SMOTE(sampling_strategy=0.25, k_neighbors=5, random_state=42), class_weight=None | conditional |
| I05 | ET base | SMOTE | same sampler, class_weight=None | conditional |
| I06 | RF family | Balanced Random Forest | BalancedRandomForestClassifier(n_estimators=200, min_samples_leaf=2, max_features="sqrt", sampling_strategy="all", replacement=True, bootstrap=False, n_jobs=1, random_state=42) | conditional |
| I07 | ensemble | EasyEnsemble | EasyEnsembleClassifier(n_estimators=10, sampling_strategy="auto", replacement=False, random_state=42, n_jobs=1) | conditional |

For I02–I05 use `imblearn.pipeline.Pipeline` with sampling **after training-fitted imputation/filter/scaling** and before the classifier; sampling never touches validation rows. The float sampling ratio 0.25 means minority/majority after resampling, with actual counts logged per fold. I06/I07 use the installed imbalanced-learn implementation only if API and version checks support these exact arguments; otherwise mark skipped, not silently altered. The pinned environment currently has no imbalanced-learn, so I02–I07 are expected to be skipped. E08/R08/H08 and I01 provide no-weight comparisons; E02/R02/H01/F12 provide weighted anchors. No speculative synthetic-data generator is included.

### E. Supervised feature selection — 12 IDs

Use LR base or ET base after the common median/filter/scale steps. All selectors fit on the outer training fold; log original sensor indices selected in each fold and intersection/union/stability. “No selection” means the unchanged base pipeline. Sensor 103 occurrence is descriptive only.

| ID | Classifier | Selector | Output rule | Plan |
|---|---|---|---|---|
| F01 | LR | ANOVA `f_classif` | k=30 | fit |
| F02 | ET | ANOVA `f_classif` | k=30 | fit |
| F03 | LR | mutual information | k=30 | fit |
| F04 | ET | mutual information | k=30 | fit |
| F05 | LR | L1 logistic `SelectFromModel` | C=0.1, max_features=30, absolute-coefficient threshold=1e-12 | fit |
| F06 | ET | same L1 selector | C=0.1, max_features=30, threshold=1e-12 | fit |
| F07 | LR | target-aware correlation filter | at most 30 | fit |
| F08 | ET | same correlation filter | at most 30 | fit |
| F09 | LR | ANOVA `f_classif` | k=10 | reuse Batch 001 |
| F10 | LR | ANOVA `f_classif` | k=50 | reuse Batch 001 |
| F11 | ET | ANOVA `f_classif` | k=100 | fit |
| F12 | LR | none | all retained features | reuse Batch 001 |

Mutual information uses `mutual_info_classif` with `n_neighbors=3`, `discrete_features=False`, and `random_state=42`; use a deterministic wrapper/partial so the seed is inside the selector. L1 selector is `LogisticRegression(C=0.1, penalty="l1", l1_ratio=1, solver="liblinear", class_weight="balanced", max_iter=2000, random_state=42)` inside `SelectFromModel`; select nonzero coefficients above 1e-12, at most 30, sorted by absolute magnitude with original index as tie break. If it selects zero features, fail that candidate rather than changing the rule. The target-aware correlation filter ranks features by absolute Pearson correlation with binary failure on the current training fold, breaks ties by original index, then greedily keeps at most 30 while rejecting a candidate if its absolute Pearson correlation with any previously kept feature exceeds 0.95. Nonfinite/zero-variance correlations are rejected. No selector sees validation labels.

### F. Native-NaN ablations — 6 IDs

These six candidates use the **raw 590 sensor columns without variance filtering or scaling**. The median arm has only `SimpleImputer(strategy="median", keep_empty_features=True)` before the estimator; the native arm has no learned preprocessing. Within each pair, estimator settings are identical. In pinned sklearn 1.9.1, local estimator tags report `allow_nan=True` for HGB, Random Forest, and ExtraTrees; a fit failure is logged rather than worked around after seeing scores.

| ID | Estimator settings | Input | Plan |
|---|---|---|---|
| N01 | HGB base | median-imputed | fit |
| N02 | HGB base | native NaNs | fit |
| N03 | RF base | median-imputed | fit |
| N04 | RF base | native NaNs | fit |
| N05 | ET base | median-imputed | fit |
| N06 | ET base | native NaNs | fit |

N01–N06 are paired only within their own arm. They are not direct one-factor comparisons with the main tree/boosting pipeline because those include filtering and scaling.

## Optional registry, fixed now and never score-triggered

Run these only after every feasible initial ID has completed or been explicitly skipped, all audits pass, and at least 15 minutes remain for verification/reporting. Launch in the fixed order below. Missing packages cause an immediate `skipped_missing_dependency` record and no installation. Each optional ID has its own scientific config and status; optional results remain exploratory.

| ID | Exact optional setting | Gate |
|---|---|---|
| O01 | XGBoost `XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=1, colsample_bytree=1, reg_lambda=1, objective="binary:logistic", eval_metric="logloss", random_state=42, n_jobs=1)` after common median/filter/scale; unweighted | installed API verified |
| O02 | LightGBM `LGBMClassifier(n_estimators=200, num_leaves=15, learning_rate=0.05, class_weight="balanced", random_state=42, n_jobs=1, verbosity=-1)` after common preprocessing | installed API verified |
| O03 | CatBoost `CatBoostClassifier(iterations=200, depth=4, learning_rate=0.05, loss_function="Logloss", verbose=False, random_seed=42, thread_count=1)` after common preprocessing; unweighted | installed API verified |
| O04 | ET base with n_estimators=500, min_samples_leaf=10 | runtime available |
| O05 | HGB base with max_iter=200, max_leaf_nodes=15 | runtime available |
| O06 | LR base with seeded mutual-information `SelectKBest`, k=100 | runtime available |

The external libraries are currently absent; O01–O03 will be skipped unless already present in the execution environment at launch. Do not silently substitute versions or change parameters to make an optional candidate run. O04–O06 are launched in listed order based on time only, not observed AP.

## Execution, audit, and reporting contract

Target total wall budget is 60–75 minutes including implementation, tests, and reporting. Run candidates in registry order by block, with bounded parallelism (one estimator worker and one candidate at a time initially). Stop launching new candidates when less than 15 minutes remain; preserve successful runs. After each block, recompute saved metrics from OOF predictions with exact float round trips, compare fold row IDs and positive counts, inspect warnings, checksums, and raw/split fingerprints, and run focused tests. Stop the batch on critical outer-fold or held-out leakage; log isolated estimator failures and continue independent IDs.

Before the first fit, save a machine-readable manifest of all 53 initial and six optional IDs with exact configs, `planned` status, protocol hash, data/split/fold hashes, package versions, reuse source or dependency gate, and comparison anchor. On each attempt, append an immutable event or create a distinct no-clobber attempt file; status must end as `completed`, `failed`, or `skipped`, with reason and timestamps. Completed candidate artifacts go only under `results/experiments/batch_002/<experiment_id>/<run_id>/`; do not overwrite Batch 001 or legacy files. Record config, OOF rows, fold metrics, per-fold fit/predict time, selected features, sampler counts, warnings/errors, environment and runtime, checksums, and `test_evaluated=false`. Keep failures and skipped IDs in the consolidated comparison table with missing metric values, not silently omitted.

Report all successful candidates ranked by mean fold AP, sample SD, paired fold AP differences from the declared family anchor, fold positives, ROC-AUC, default-threshold diagnostics, top-k metrics and variation, runtime and complexity, and selection stability. Include plots for model comparison, feature stability, and fold-level top-k performance. Explain that five folds are correlated, screening is selection-biased, and neither a high AP nor a top-k count establishes a deployed operating rule. Do not select a final model or open the held-out set in this batch.
