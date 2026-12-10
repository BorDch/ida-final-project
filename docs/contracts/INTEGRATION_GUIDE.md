# Igor integration guide

> Historical draft. See the [current reproducibility guide](../REPRODUCIBILITY.md) for the integrated workflow.

This guide accompanies [IMPUTATION_CONTRACT_v0.1.md](IMPUTATION_CONTRACT_v0.1.md), which is **DRAFT — NOT YET AGREED**. It describes how to review compatibility without changing the verified baseline or requiring Igor to rewrite existing work first.

## Run the existing project

Use Python 3.11 or newer from a Git checkout or the supplied ZIP source snapshot:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python scripts/download_data.py
python -m pytest -q -p no:cacheprovider
```

`scripts/download_data.py` retrieves the original UCI files into ignored `data/raw/`, checks their SHA-256 fingerprints against `data/manifest.json`, and validates shape and labels. A changed UCI archive is rejected rather than silently substituted. The script does not regenerate `data/splits/indices.json`; `split_indices` verifies its hash and seed-42 partition. The timestamp is not a predictor. The labels exposed by `load_verified_data` are `0 = pass` and `1 = failure`.

The existing baseline can be run with `python scripts/run_baselines.py`, but that command writes to `results/`. Use a disposable checkout when checking baseline execution, or call `run_cv` in memory and compare to the committed CSVs. Do not use the held-out rows for imputer selection or diagnostics.

## Develop and check an imputer

Igor can keep his current code while the draft is reviewed. A later agreed adapter or transformer could live under `src/secom_baselines/` (for example, `imputation.py`), with focused tests in `tests/`. The small [reference example](../../examples/median_imputer.py) shows one sklearn-compatible shape; its all-missing-column policy is illustrative and does not prescribe Igor's algorithm.

The existing pipeline construction is in `src/secom_baselines/evaluation.py`; CV and split safeguards are in `src/secom_baselines/experiment.py`. Boris will integrate an agreed imputer as a fold-fitted Pipeline step, with method-appropriate scaling before or after it as needed, then optional PCA/feature selection and a classifier. Igor's component should expose constructor parameters, support `sklearn.base.clone`, and keep learned state in attributes created by `fit`. It should transform new rows without recalculating statistics.

Run `python -m pytest -q -p no:cacheprovider` for the existing and example tests. A focused compatibility check should clone the component, fit it on synthetic training rows, transform different validation rows, and verify unchanged fitted state, output shape/order, invalid-input errors, and deterministic behavior. No SECOM imputation experiment is part of this proposal branch.

## Review and return changes

Please comment on the draft's open questions, especially input type, all-missing columns, indicators, and distance-sensitive scaling. Propose contract edits before implementation decisions are treated as agreed. Boris owns edits to shared CV, classifier, PCA, and reporting code; Igor owns his imputation implementation and diagnostics. Both review the final integration behavior.

With shared Git access, create a feature branch from the agreed base, commit only the imputer and relevant tests/docs, and open a Pull Request. Do not merge the proposal branch into `main` until both contributors approve the contract.

If collaborating through ZIP files, remember that `git archive` contains source files but **no Git history**. Igor can send back: (1) edited files in a ZIP plus a short change list and test output, or (2) a patch produced from his own Git checkout using `git diff --binary` or `git format-patch`. Include the base commit hash supplied with the archive, and avoid bundling `data/raw/`, `.venv/`, caches, credentials, or generated result replacements. Boris can then review and apply the changes on a separate integration branch.
