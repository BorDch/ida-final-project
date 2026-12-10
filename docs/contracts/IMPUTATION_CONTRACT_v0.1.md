# SECOM preprocessing integration contract

> Historical draft. See the [current reproducibility guide](../REPRODUCIBILITY.md) for the integrated workflow.

**DRAFT — NOT YET AGREED · v0.1**

For review by Igor and Boris before any integration or merge. This document proposes an interface for Igor's imputation work; it does not select an imputation method or report new results.

## Fixed project invariants

- Use the original UCI SECOM files validated against `data/manifest.json`: 1,567 aligned observations, 590 numeric sensor columns, and a separate timestamp excluded from predictors. The target is `0 = pass`, `1 = failure`. The original labels are `-1` and `+1` respectively.
- Reuse `data/splits/indices.json`. Boris owns the saved 1,253-row development / 314-row held-out partition and the five-fold development CV orchestration. Imputation components must not create independent splits or access the held-out rows.
- All learned preprocessing state, including medians, neighbor structures, scaling parameters, indicator selection, and feature filtering, must be fitted within each training fold. Validation rows may be transformed only with that fitted state.
- Preserve the existing baseline's metrics, positive class, model settings, and result artifacts. New imputation comparisons require a separately reviewed experiment plan.
- Record settings and random seeds. Given the same training data and parameters, a deterministic component must produce the same output; any stochastic component must expose a `random_state` parameter and document its use.

## Proposed transformer interface — open for Igor's revision

The intended integration point is an sklearn-compatible transformer used as a step inside `sklearn.pipeline.Pipeline`. Igor may propose a different concrete class name or module location. The following behavior is the proposed review target, not a demand to rewrite existing work before agreement.

| Operation | Proposed behavior |
|---|---|
| `__init__(...)` | Store configuration parameters without inspecting data, fitting, or performing file I/O. Expose them through `get_params` / `set_params` so `sklearn.base.clone` works. |
| `fit(X, y=None)` | Accept numeric 2D features with possible `NaN`. Learn only from supplied training rows; return `self`. `y` is optional for an unsupervised imputer and must not silently influence the fitted state. |
| `transform(X)` | Require prior fitting, validate the same input feature count and order, and apply stored state to new rows without learning from them. Return a numeric 2D matrix with a documented, stable column order and no remaining `NaN` or infinity where the downstream estimator requires finite input. |
| `fit_transform(X, y=None)` | Follow sklearn semantics: fit on `X`, then transform those rows. State or test any method-specific difference from a literal `fit(...).transform(...)`. |

**Inputs and errors.** Accept NumPy arrays and, if supported, pandas DataFrames with numeric columns; document any dtype conversion. Reject 1D inputs, a changed feature count or column order, nonnumeric data, and positive or negative infinity with a clear `ValueError`. Preserve row order and row count. A component should not silently drop observations or features. Decide explicitly how all-missing training columns are handled: a stable-width fill policy (including its fill value) or a clear fit-time error are both reviewable proposals. The policy must also cover columns that become all-missing only in a validation fold. The reference example retains all original columns and fills training-fold all-missing columns with zero; this is **example behavior, not a rule for Igor's methods**.

**Output columns.** Without indicators, proposed output is the original feature order. With optional missingness indicators, propose appending indicators after the original features in ascending original feature-index order. The set of indicator columns must be determined during `fit`, with stable output width and order on every later `transform`; no validation-fold missingness pattern may change the schema. Igor should confirm whether indicators are needed for features missing during fit, features missing only at transform time, or both. Document any alternative schema and provide a way to recover source-feature mapping.

**Composition.** The imputer must work inside a training-fold Pipeline with downstream scaling, optional PCA or feature selection, and a classifier. There is deliberately no universal scaling/imputation order: KNN and other distance-sensitive methods may need a fold-fitted scale or metric inside their own preprocessing step, while other methods may be scaled afterward. Any internal preprocessing must obey the same training-fold isolation rule. Boris will own the final composition and comparison protocol after the contract is agreed.

## Integration checks and ownership

Minimum tests before integration: clone and parameter round-trip; `fit` returns self; `transform` before fit fails; train-fold statistics remain unchanged after transforming extreme validation values; repeated transforms are deterministic; row count, output width, feature order, indicator order, all-missing-column behavior, infinity errors, and changed-feature-count errors are documented and tested. Add a small synthetic Pipeline/CV smoke test. No test should select a method or threshold using held-out data.

**Igor owns** EDA, missingness analysis, imputation algorithms, and imputation-specific diagnostics and experiments. **Boris owns** CV orchestration, classifiers, PCA and feature selection, unified evaluation/reporting, and integration into the experimental framework. Both contributors use the same validated dataset, saved split, metric definitions, and reproducibility conventions. Neither contributor should change the other's scientific outputs without review.

## Questions for Igor and Boris

1. Which of Igor's existing implementations already satisfy sklearn `fit`/`transform`/`clone`, and what adapter, if any, would be least disruptive?
2. Should the agreed interface accept DataFrames with named columns, arrays only, or both? How will column-order mismatches be detected?
3. What should happen to all-missing training columns for each method, especially KNN? Is a stable-width fill scientifically acceptable, or should a method fail explicitly?
4. Which missingness-indicator rule and output naming/order will support interpretation without validation leakage?
5. How should distance-sensitive imputers scale features within the training fold, and which settings belong to Igor's diagnostics versus the shared classifier comparison?
6. Are any methods stochastic, and which parameters and seeds must be exposed?
7. What small synthetic examples and expected outputs can Igor supply to verify an adapter before any SECOM run?

Please suggest edits to this draft before either contributor treats its proposed API choices as agreed.
