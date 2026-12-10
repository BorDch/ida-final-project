# Integration inventory

## History and scope

The integration branch started at `origin/main` (`8727c99`) and fast-forwarded through Boris Cherkassov's research commits `1d88f3c` and `d13a741`. A two-parent merge incorporates Igor Meleshin's `a2295ea` and its predecessor `d53a628`. It restores the baseline launcher at `scripts/run_baselines.py` because the remote branch used that filename to run the SVM study. Igor's experiment code remains available in its named donor, comparison and reporting scripts. The earlier contract and example remain available as historical material.

| Included | Role |
|---|---|
| Experiment engines, baseline and saved protocols | Preserve existing configurations, preprocessing boundaries and experiment identifiers. |
| Updated audit and corrected PCA code, `evidence_12/`, `evidence_13/`, `evidence_16/` | Retain the matched imputation and corrected course PCA evidence. The Igor validation notebook retains cell sources with outputs removed. |
| Igor's original remote commit | Retain donor and sparse outage scripts, remote notebook, tests and archived SVM scores/diagnostics. Its stored outputs are aggregates and figures. |
| Current report and defense materials | One compiled report, LaTeX sources, six vector figures and speaking notes. The v3 Markdown and evidence map record report provenance. |

Excluded from the integration are the dirty checkout's local environment, caches, raw UCI files, imputed matrix archive, downloaded course materials, local experiment runs, starter demonstrator, export ZIPs, old duplicate PDFs and proposal or planning drafts that the current docs supersede. The original validation notebook displays a few row-level sensor readings in a stored output. Its exact bytes remain local, and the integration manifest distinguishes their hash from the published output-free copy.

## Igor's two notebook versions and SVM evidence

The remote notebook (`78d59bb7cea360abe7e3f6cbe0f2b4fbee6e909bb937c40e7a2127396f5ff37b`) has 19 cells and loads the local imputation export for analysis. The supplied validation notebook (`f2d10241f3b4b745d44daf7065e26ba385eedd2121016dba23f6d13c871a5440`) has 29 cells and includes the fold export and preprocessing definitions. Their analysis cells overlap, but they are distinct versions. Both notebook files loaded as JSON and their code cells parsed as Python. The matrix verifier used the validation notebook's original preprocessing definitions. It matched all five archived fold matrices, with maximum absolute error `2.2737367544323206e-13`.

The remote commit supplies the SVM implementation, setup, summary, diagnostics and compressed row-level margins. The code operates on seed-42 development folds and fits donor/preprocessing and class-balanced RBF SVM workflows on training rows. The read-only verifier checked fold IDs and labels, AP, ROC-AUC, balanced accuracy and confusion counts for 245 seed/fold records from 61,397 saved margins. Fold and summary AP aggregation also matched. This checks archived score-to-metric parity. An end-to-end refit and independent validation of every subgroup/reconstruction diagnostic remain outside the scope of this integration. The SVM/outage conclusions remain separate from the primary matched classifier findings.

## Validation

- Full suite: 57 passed. Three expected scikit-learn variance-update warnings arise in a fixture with an all-missing training feature.
- Portable archive: 683 hashes verified. The baseline, corrected PCA and historical metric verifiers passed, including raw fingerprints, the saved split, nested outputs, chronological checks and zero holdout prediction rows.
- All ten fixed E02/E05 AP values match with round-trip parsing. See the [parser audit](../report/latex_iteration19/VERIFICATION_RECORD.md).
- Igor: saved-score comparison, SVM margin audit and archived preprocessing matrix parity passed.
- Report: pdfLaTeX and BibTeX produced nine A4 pages with all citations resolved. The confirmed author names and the availability of separate SVM artifacts were updated without changing reported estimates.

The 314-unit holdout remains unscored.
