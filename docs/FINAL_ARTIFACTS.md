# Final SECOM artifacts

Team 29 · Skoltech MA060845 · December 2026

## Report

The final statistical edition is by Boris Cherkassov, Igor Meleshin and Vladimir Grigoriants. The complete report contains 14 figures and 38 tables.

- [Complete report with Supplements A–H (28 pages)](report/final_statistical/SECOM_FINAL_COMPLETE.pdf)
- [Standalone main article (10 pages)](report/final_statistical/SECOM_FINAL_MAIN.pdf)
- [LaTeX project](report/final_statistical/), [bibliography](report/final_statistical/references.bib), [approved Overleaf bundle](report/final_statistical/Team29_SECOM_Final_Statistical_Overleaf.zip), and [Supplement H data and scripts](report/final_statistical/statistical_analysis/)

The [earlier holdout edition](report/article_v2/) is preserved with the frozen evaluation delivery as a historical record.

## December 14 defense

- [Final defense slides (21 pages)](presentation/Team29_SECOM_Defense_FINAL.pdf)

The supplied December 14 PDF is preserved byte-for-byte. Its slide citations use the numbering of the [holdout edition available at the defense](report/article_v2/SECOM_HOLDOUT_COMPLETE.pdf). The statistical edition expanded and renumbered parts of that material.

| Defense citations in the earlier edition | Corresponding material in the statistical edition |
|---|---|
| Figure 1 and Table 1 | Figure 1, Section 2 and Supplement A for dataset and missingness counts |
| Figure 2 and Supplement D | Section 3 and Table 1 for study design, Supplement E for model selection and Supplement G for reproducibility |
| Figure 3 and Table S1 | Figure 3 and Tables 2 and S2 for imputation |
| Figure 4 and Table S2 | Figure 4 and Tables 3 and S7 for logistic PCA |
| Table 2, Figure 5 and Table S3 | Tables 4 and 5, Figure 6 and Supplement E for classifiers and paired validation |
| Figure 7 and Tables S6–S8 | Figure 7, Tables 6 and 7 and Supplement F for the holdout |
| Tables S4–S5 and Figure S2 | Table 8, Tables S20 and S23, and Figure S4, for chronological checks and development queues |

The [rehearsal deck and its Beamer sources](presentation/) remain available as historical materials.

## Frozen evaluation

Frozen E02 achieved AP **0.2360** and ROC-AUC **0.7372** on 314 holdout units with 21 failures. The top-10% policy would have reviewed 32 units and found 8 failures. Uniform random selection would find 2.14 failures in expectation at that budget. The held-out sample supports retrospective prioritization on SECOM. Prospective factory performance remains untested.

- [Final evaluation summary](RESULTS_SUMMARY.md#one-time-holdout)
- [Frozen protocol](final_evaluation/FINAL_MODEL_FREEZE.md), [exact manifest](final_evaluation/frozen_e02.json), and [aggregate results](final_evaluation/holdout_aggregate.json)
- [Verification](final_evaluation/VERIFICATION.md), [checksums](final_evaluation/DELIVERY_SHA256.txt), [reproducibility guide](REPRODUCIBILITY.md), and [rubric coverage](final_evaluation/RUBRIC_COMPLIANCE.md)
