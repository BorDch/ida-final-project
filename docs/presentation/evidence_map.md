# Slide evidence map

Repository paths below are relative to the report worktree root. The scientific source is [the verified holdout report](../report/article_v2/SECOM_HOLDOUT_COMPLETE.pdf). The final freeze and aggregate result passed the recorded delivery checksums. The deck draws from saved values and existing vector plots.

| Slide | Claim and exact source |
|---|---|
| 1 | Title, authors and defense date in `docs/report/article_v2/main.tex`. |
| 2 | Ranking and cutoff distinction, AP interpretation and budget definitions in report §§1, 3 and 7, with Supplement E. |
| 3 | 1,567 units, 590 numeric predictors and 104 failures in `data/manifest.json`. Report Table 1 and Supplement A give development counts and 4.58% missing cells. `docs/report/article_v2/figures/eda_missingness.pdf` gives the sensor and monthly distribution. |
| 4 | Split in `data/splits/indices.json` by manifest fingerprint. Exploratory and nested protocols in report §3 and Supplement D. Final freeze in `docs/final_evaluation/frozen_e02.json`. |
| 5 | All four methods and both classifiers in report §4 and Supplement B. Exact score evidence under `evidence_12/imputation/` and `evidence_16/igor/`. Graphic copied from `docs/report/article_v2/figures/imputation_ap.pdf`. |
| 6 | Report §5 and Supplement C. `evidence_13/pca_course/fold_results.csv` and `dimension_counts.csv`. Graphic is `docs/report/article_v2/figures/pca_course_ap.pdf`. Five PCA rules scored below the matched logistic reference on mean fold AP. |
| 7 | Report §6 Table 2 and Supplement G. Baseline AP from `results/cv_summary.csv`. ExtraTrees rows from `portable_evidence/results/experiments/batch_002/summary_results.csv`. Training selection and sensor 103 parity from `results/experiments/one_attribute_001/parity_single_attribute_logistic.csv` and `fold_selected_summary.csv`. |
| 8 | Exploratory mean AP from `portable_evidence/results/experiments/batch_002/summary_results.csv`. Fixed means from `portable_evidence/results/experiments/deep_validation_001/outer_reference_folds.csv`. Report §6 and Supplement D. Graphic is `docs/report/article_v2/figures/model_comparison.pdf`. |
| 9 | Report §7.1 and Supplement G. `docs/final_evaluation/frozen_e02.json` has the exact pipeline and development comparator. `holdout_aggregate.json` has AP, ROC-AUC, prevalence and counts. Graphic is `docs/report/article_v2/figures/holdout_pr.pdf`. |
| 10 | Report §7.1 and Supplement G. `docs/final_evaluation/holdout_aggregate.json`, keys `budgets` and `thresholds`. Random expectation is \(kP/n\). The cost assumptions are illustrative. |
| 11 | Report §§8–9. The holdout was reserved by stratified sampling from the same source, with 21 failures. Prospective results, availability, capacity and costs remain open. |
| 12 | Summary of the same comparisons on slides 5, 6, 8 and 10. |
| A | AP equation in report §3. ROC-AUC and aggregation distinctions in report §3 and Supplement D. Saito and Rehmsmeier (2015) in the report bibliography. |
| B | Exact conditions and fold dimension ranges in Supplement C. Mapping to course material in `docs/course/COURSE_REFERENCES.md`. |
| C | Detailed donor method in Supplement B. Separate SVM metrics and scope in `results/imputation_study/` and `scripts/verify_igor_svm.py`. |
| D | Restricted selection vs fixed candidates in report §6 and Supplement D. Final workflow parameters in the frozen E02 manifest. |
| E | Both confusion matrices, exact cutoffs and balanced accuracy in `docs/final_evaluation/holdout_aggregate.json`. ROC copied from `docs/report/article_v2/figures/holdout_roc.pdf`. |
| F | Full citations in `docs/report/article_v2/references.bib`. Prior report verification and 64 passed tests in `docs/final_evaluation/VERIFICATION.md`. |

**Freeze SHA-256** `6dcbf9802ee5b3b8557a777d3a26e23ae94a1a897891d0a45c4e725c8481e586`.

**Rubric coverage.** EDA on slide 3, missing-value preprocessing on slide 5, the three required PCA rules on slide 6 and backup B, training-selected one-attribute classification and four classifier families on slide 7, appropriate CV and tuning on slides 4 and 8 and backup D, evaluation metrics and one-time test on slides 9–10, practical impact and limits on slides 10–12, and references on backup F. See the [report rubric crosswalk](../final_evaluation/RUBRIC_COMPLIANCE.md) for the scope of the available course brief.

## Delivery checks

The final 16:9 PDF contains 12 main frames and six lettered backups. The main targets add to 14:10, including pointing and the handoff. This is a planned timing to verify in rehearsal. All slides were rendered and visually checked. The six approved plots are byte-for-byte copies of the report vectors and contain no raster image objects. PDF text checks cover the primary slide values, budgets, cutoffs and confusion totals. The Overleaf ZIP builds the same deck after clean extraction and contains no row-level holdout output.
