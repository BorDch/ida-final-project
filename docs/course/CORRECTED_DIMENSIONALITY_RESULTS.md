# Course-aligned SECOM PCA results — development only

**Experiment:** `results/experiments/pca_course_13/`, copied byte-for-byte for review to `evidence_13/pca_course/` with seven-file `evidence_13/provenance.json`. This is a separate, uncommitted, no-clobber experiment; the committed `portable_evidence/` snapshot and all historical PCA outputs are unchanged. `configuration.json` was saved before fitting. Inputs are the 1,253 saved development rows, positive class `1=failure`, seed-42 stratified five folds, fold-fitted median/variance filter/scaler/PCA, and the fixed historical F12 logistic L2 `C=1` configuration. AP is failure-class `average_precision_score`.

Full-development descriptive dimensions under the five rules are Kaiser **113**, Broken Stick **79**, elbow **1**, eigenvalue condition **54**, and cumulative `>95%` **166**; these descriptive counts were not used to choose fold classification dimensions.

| Fold | Nonconstant features | Numerical rank at eigenvalue 1e−10 | Kaiser | Broken Stick | Elbow | Eigenvalue condition 10 | Cumulative >95% |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 474 | 469 | 115 | 78 | 1 | 53 | 166 |
| 2 | 468 | 468 | 114 | 78 | 1 | 55 | 165 |
| 3 | 474 | 468 | 112 | 76 | 1 | 51 | 162 |
| 4 | 474 | 469 | 113 | 79 | 1 | 52 | 163 |
| 5 | 474 | 469 | 113 | 79 | 1 | 54 | 163 |

**Table A.** Training-fold dimensions. The rule denominator `m` is the nonconstant feature count, including numerical zero eigenvalues. Source: `dimension_counts.csv` and independently repeated SVD in `scripts/verify_pca_course_13.py`.

| Fold | Full logistic AP | Kaiser AP | Broken Stick AP | Elbow AP | Eigenvalue condition AP | Cumulative >95% AP |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.172638 | 0.156086 | 0.184607 | 0.088987 | 0.151781 | 0.132225 |
| 2 | 0.140535 | 0.112319 | 0.111610 | 0.049955 | 0.090613 | 0.096799 |
| 3 | 0.253454 | 0.142006 | 0.103882 | 0.114729 | 0.135589 | 0.208622 |
| 4 | 0.131880 | 0.101632 | 0.127642 | 0.082366 | 0.125204 | 0.185138 |
| 5 | 0.115666 | 0.122012 | 0.103377 | 0.052357 | 0.106255 | 0.119784 |
| **Mean ± sample SD** | **0.162835 ± 0.054745** | **0.126811 ± 0.022107** | **0.126224 ± 0.034078** | **0.077679 ± 0.027076** | **0.121888 ± 0.024056** | **0.148514 ± 0.046689** |

**Table B.** AP on identical development validation folds, not a held-out score. Mean ROC-AUC respectively: full **0.633745**, Kaiser **0.648221**, Broken Stick **0.647122**, elbow **0.467421**, eigenvalue condition **0.616522**, cumulative >95% **0.649023**. AP and ROC-AUC rank models differently here, so the primary AP conclusion should stay explicit. The five folds are related and the criteria were examined after earlier development work; these differences are descriptive, not independent significance tests.

The new run reproduces the historical full-feature, Broken Stick and eigenvalue-condition fold AP and dimensions. It also reproduces the separately corrected Kaiser fold 1 and the unchanged Kaiser folds 2–5. Elbow and cumulative-95% are new comparisons. The elbow rule's one-PC result is a consequence of the PS05 first-positive-second-difference convention, which also gives one PC in its WDBC example; it is not evidence that SECOM has one meaningful latent factor.

`oof.csv` stores exact hexadecimal scores for all 7,518 validation predictions. `scripts/verify_pca_course_13.py` independently checked five training-fold spectra, 30 AP/ROC-AUC fold records, full OOF row identity/coverage, historical parity and zero holdout rows. `fingerprints_final.json` and `evidence_13/provenance.json` index the result bytes. The review copy is uncommitted; a later authorized checkpoint would be needed for clean-checkout portability.
