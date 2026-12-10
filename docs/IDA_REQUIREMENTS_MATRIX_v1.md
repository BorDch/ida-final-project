# IDA final-project requirements matrix — evidence available 6 December 2026

**Scope limitation:** No lecturer assignment, rubric, or lecture slides are
present in this repository. This matrix maps requirements explicitly stated
in the team protocol and Iterations 05–06 to saved evidence. It cannot certify
compliance with a formal course brief that has not been supplied.

| Stated or planned requirement | Current evidence | Proposed report location | Status and remaining action |
|---|---|---|---|
| Problem motivation and dataset attribution | `README.md`; UCI SECOM dataset page and DOI | §1–2 | Ready; cite McCann and Johnston (2008). |
| Dataset size, class imbalance, missingness and EDA | `data/manifest.json`; `results/experiments/consolidation_001/TABLES_FOR_REPORT.md` Table 1; development-only audit counts | §2 | Core counts ready; Igor's detailed missingness and distribution analysis pending. |
| Immutable data identity and saved partition | `data/manifest.json`, `data/splits/indices.json`, `scripts/verify_iteration_06.py` | §3, reproducibility appendix | Verified; holdout remains sealed. |
| Baseline classifiers and one-attribute comparison | `src/secom_baselines/evaluation.py`; `results/cv_folds.csv`, `cv_summary.csv`, `oof_probabilities.csv` | §4–5 | Ready; Table 2. |
| Missing-value treatment comparison | Median pipelines in baseline and batches; Batch 002 native-NaN comparisons N01–N06 | §3 and §5 | Partial. Igor's median-plus-indicators, KNN and any synthetic-data results must be integrated with leakage checks and matched protocol. |
| Kaiser criterion | `src/secom_baselines/dimensionality.py`; `pca_spectrum.csv`, `pca_fold_dimensions.csv`; synthetic test; `pca_convention_audit.json` | §4.2 | Partial. Implemented sample-covariance denominator after population standardization differs from exact correlation matrix in fold 1 (116 versus 115). Exact-correlation downstream AP was not run; confirm lecturer's version. |
| Broken Stick criterion | Same code and artifacts | §4.2 | Provisional ordered expected-share prefix rule implemented; confirm stopping convention from course notes. |
| Condition Number 10 | Same code and artifacts | §4.2 | Both σ₁/σₖ and λ₁/λₖ shown; lecturer's matrix, norm, and retention rule unresolved. |
| Dimensionality reduction effect on classification | Batch 001 `summary.csv`; deep `pca_downstream.csv`; Table 6 | §5.2 | Ready as exploratory matched-fold comparison; no PCA rule improved mean AP over full logistic. |
| Multiple classification methods | Baseline, Batch 001, Batch 002 configurations and reports; Tables 2–4 | §4–5 | Ready as exploratory comparison; nine optional Batch 002 configurations skipped for missing packages. |
| Valid model selection and uncertainty | `docs/DEEP_VALIDATION_PROTOCOL_v1.md`; `nested_inner.csv`, `nested_oof.csv`, fold plans; Table 4 | §3 and §5.3 | Restricted nested procedure evaluated; prior family-discovery bias remains. Do not claim formal significance. |
| Metrics suited to imbalance | AP, ROC-AUC, balanced accuracy, counts, top-k in saved predictions; Tables 2–4 and 7–8 | §3 and §6 | Ready; define mean fold versus pooled OOF explicitly. |
| Operational threshold and calibration | `nested_folds.json`, `nested_inner_oof_verified.csv`, `calibration_oof.csv`; Tables 7, 8, 10 | §6 | Exploratory. Factory false-alarm costs and review capacity remain unspecified. |
| Temporal sensitivity | `temporal_windows.csv`, `temporal_shift.csv`, Table 9 | §7 | Ready with low-positive-count caveat; not a prospective external validation. |
| Figures and presentation | `pca_spectrum.png`, `operational_figures.png`, focused candidate and temporal `v2` figures; figure inventory in table compendium | §2, §5–7 and slides | Main figures ready for review; check final PDF layout and captions. |
| Scientific limitations, references and reproducibility | Iteration 06 independent audit, manifest hashes, runner/source inspection, external primary references | §8–10 | Draft ready; formal course requirements and Igor integration still pending. |
| Final holdout assessment | Original saved split, no holdout predictions in audited outputs | Later final protocol | Intentionally pending. Review scientific protocol and Igor integration before any once-only use. |

## Missing inputs and decisions

1. Obtain the actual IDA assignment/rubric and PCA lecture definitions; update
   this matrix rather than assuming the team's protocol exhausts requirements.
2. Integrate Igor's independent EDA, imputation comparisons, and synthetic-data
   work only after checking source hashes, fold alignment, fit boundaries and
   metric definitions.
3. Agree on the practical inspection budget or false-alarm cost. The current
   review fractions and balanced-accuracy threshold are illustrative.
4. Review candidate and threshold protocol before any final holdout use. No
   final winner has been established.
