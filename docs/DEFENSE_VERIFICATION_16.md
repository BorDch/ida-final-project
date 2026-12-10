# Iteration 16 read-only verification record

**Scope:** final report and nine-slide specification for the December 14 defense. No holdout scoring, classifier search, staging, commit, push, merge or publication occurred.

| Check | Result |
|---|---|
| Raw UCI and saved split | Manifest SHA-256 and saved seed-42 partition checked by the existing data, Igor, PCA and nested verifiers. |
| Igor versus median | Independent recomputation exactly equals the saved [20-fold-record, 5,012-row verification JSON](../evidence_16/igor/independent_verification.json). Five NPZ folds and transformed entries were audited in Iteration 15; the [new copy manifest](../evidence_16/provenance.json) verifies eight copied artifacts and source correspondence. |
| Portable historical evidence | `portable_checkpoint.py verify`: 683/683 hashes passed. Portable Iteration 07 verifier: 457 prior plus two corrected-PCA fingerprint checks passed, zero holdout prediction rows. |
| Historical local originals | Comparing all 683 provenance entries found exactly the five previously documented regenerated deep-validation report/timing files. The other 678 local source files match. No prediction or metric artifact acquired a new mismatch. See [integrity investigation](integration/ITERATION_11B_ARTIFACT_INTEGRITY.md). |
| Course PCA | `verify_pca_course_13.py`: five independently derived dimension folds, 30 fold records, 7,518 OOF rows and seven review-copy hashes passed. |
| Imputation reference | `verify_igor_comparison_11b.py`: 30 fold records, 7,518 OOF rows and eight review-copy hashes passed. The independent sklearn KNN5 arm remains separately attributed. |
| Batch 002 | Read-only `audit()` found 50 completed, nine skipped, zero problems. |
| Deep validation | Read-only audit: 1,253 outer OOF rows, 2,506 calibration rows, 1,506 temporal rows, 415 prior artifacts, maximum metric error zero. Independent inner reproduction checked 75 frozen candidate-fold fits, 25,060 score rows and five thresholds with maximum AP error zero. These were parity checks of saved plans, not a new search. |
| Tests | `PYTHONPATH=src:scripts .venv/bin/python -m pytest -q -p no:cacheprovider`: 45 passed; three pre-existing sklearn warnings in a synthetic KNN test. |
| Documentation | All local links in the report v2, evidence map, editorial audit, slide source and meeting packet resolve. Figure captions 1–4, tables 1–5 and slides 1–9 are consecutive. Four figure images were visually reviewed. `git diff --check`, Python compilation and empty Git index check passed. |

**Scientific boundaries:** The restricted nested estimate remains conditional on a development-informed shortlist. Chronological windows are small and have changing prevalence. Igor's SVM and hot-deck numerical results remain unverified because the linked summary and executable files are absent. The proposed E02 median workflow remains a review candidate; the once-only holdout protocol awaits human approval.
