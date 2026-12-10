# Iteration 07 scientific correction and review checkpoint

**Status:** Development-only correction. Historical result directories are
unchanged. No holdout predictions, new classifier search, staging, or commit.

## Confirmed mathematical issue

`StandardScaler` standardizes each nonconstant column using population
variance (denominator `n`). The earlier PCA script then computed eigenvalues
as squared singular values divided by `n−1`, the sample-covariance convention
used by PCA's `explained_variance_`. Kaiser `eigenvalue > 1` on the exact
correlation matrix instead requires squared singular values divided by `n`.
These normalization details match the official scikit-learn references for
[`StandardScaler`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
and [`PCA`](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html).
The difference is the factor `n/(n−1)`, and affects only seed-42 training
fold 1: the retained dimension changes from 116 to 115. The full development
descriptive count remains 113; folds 2–5 remain 114, 112, 113 and 113.

The previous convention and its outputs remain labeled and preserved in
`deep_validation_001`. `correlation_eigenvalues()` and
`kaiser_correlation_dimension()` now implement the exact correlation rule.
Hand-verifiable tests use a two-variable, four-row correlation matrix with
eigenvalues 1.2 and 0.8: exact Kaiser retains one component; the earlier
sample-covariance convention retains two. Broken Stick and both Condition 10
interpretations have separate synthetic checks. Course-specific lecture
definitions remain unavailable, so these are explicit provisional rules.

## Changed experiment only

`scripts/run_pca_correction_001.py` refitted only the affected first
development fold. It used the same saved split and seed-42 stratified fold,
training-only median imputation, constant-column removal, standardization,
PCA right singular vectors, and balanced L2 logistic configuration as the
earlier experiment. The corrected result is in
`results/experiments/pca_correction_001/`, with row predictions, true labels,
metrics, indices, configuration, package versions, runtime, warnings and
SHA-256 fingerprints. Independent metric recomputation found:

| Fold 1 Kaiser convention | Components | AP | ROC-AUC |
|---|---:|---:|---:|
| Earlier sample covariance, preserved | 116 | 0.180296 | Not stored as a fold-level PCA result |
| Exact correlation, corrected | 115 | 0.156086 | 0.756662 |

Replacing only fold 1 in the five-fold Kaiser summary gives mean AP
**0.126811**, sample SD **0.022107**, versus historical **0.1317 ± 0.0310**.
This is a paired change of one fold, not a fresh five-fold experiment.
It does not change the study's main inference: tested PCA logistic variants
did not improve on the full-feature logistic control, and no classifier can
be declared a winner from these exploratory observations.

## Resource and recovery status

The historical `deep_validation_001` run did not have a memory guard and
saved model predictions at the end. The runner now has an **opt-in**
`--checkpoint-output` mode for a future run in a new directory. It records
candidate configurations, seeds, selection and threshold rules, data,
split, protocol and runner hashes; atomically publishes each completed
outer fold; checks each saved fold's identity, outer indices and artifact
SHA-256 on resume; and reconstructs final tables from verified folds.
Incomplete temporary directories remain untouched and are not treated as
complete. Final output creation is exclusive. No nested models were refit
in this iteration, so the new end-to-end execution path remains untested
with real training. Focused checkpoint unit tests passed.

The opt-in mode calls `RLIMIT_AS` with a 4-GiB upper bound before model
fitting, retaining any lower existing soft limit. This limits virtual
address-space allocation on supported systems. It **does not** guarantee
resident memory below 4 GiB, and peak resident memory was not measured.
Libraries may fail allocation below that limit. The historical run has
neither the guard nor per-fold recovery, and no claim is made otherwise.
The pre-existing 45-minute cap still checks between outer folds; the opt-in
resume path includes completed-fold runtime in that check.

To run the opt-in path in the future, after review, use a unique directory:

```sh
PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python scripts/run_deep_validation.py nested \
  --checkpoint-output results/experiments/deep_validation_recovery_001
```

If interrupted, use the same command with `--resume`; it rejects changes
to the candidate manifest, protocol, runner, data or split hashes. This
command is documented for reproducibility and was **not executed** here.

## Verification and remaining decisions

`scripts/verify_iteration_07.py` recomputed AP, ROC-AUC, balanced accuracy
and confusion counts from corrected row predictions; checked the exact
seed-42 fold indices and excluded holdout indices; checked both new artifact
hashes; and reran the prior audit of raw data, split, 457 artifact hashes
and previous prediction metrics. The prior audit found zero holdout
prediction rows. Full tests and static checks are listed in the final review
message. The corrected report draft, table compendium and course matrix
are new v2 files, leaving Iteration 06's fingerprinted materials unchanged.

The final report remains a draft. Igor's missing-value and synthetic-data
results require separate validation and integration. The lecturer's exact
Kaiser, Broken Stick and Condition Number 10 conventions require course
materials. Final workflow selection and any later holdout assessment require
human scientific review.
