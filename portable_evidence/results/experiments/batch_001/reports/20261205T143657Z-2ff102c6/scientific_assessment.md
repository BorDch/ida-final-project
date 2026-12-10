# Batch 001 scientific assessment

The [full result table](report.md), [paired fold AP differences](paired_ap.csv), [per-fold metrics](folds.csv), and [verification record](verification.md) are the final Batch 001 artifacts. The 19 current candidate configurations and run metadata are in their `secom-v1-*` directories. [Attempts](attempts.csv) records every candidate in the final run.

## Main observations

- ExtraTrees (200 trees, minimum leaf size 2, balanced weights) had the largest development mean fold AP: **0.2223 ± 0.0321**, a paired mean AP difference of **+0.0595** from logistic L2 C=1. Its fixed 0.5 decisions detected **0 of 83** failures and made no positive calls. Its ranking and its current operating rule therefore have different practical implications.
- The logistic L2 control reproduced the verified baseline at **0.1628 ± 0.0547 AP**. Changing C within the requested grid moved mean AP only from 0.1572 to 0.1665. These small differences are exploratory and noisy across five folds.
- None of the tested fixed PCA dimensions improved mean AP over the no-PCA logistic control: PCA means were **0.1200–0.1329**. ANOVA selection reached **0.1587** at k=100 and was lower at k=10 or 50. The [PCA](pca_ap.png) and [feature-selection](anova_ap.png) plots show fold SD as descriptive error bars.
- Linear and RBF SVM probabilities were calibrated within each training fold, but their 0.5 decisions made at most one positive call across the development OOF rows. Gaussian NB had mean AP **0.0627** with 67 true positives and 993 false positives at 0.5. The unweighted LDA mean AP was **0.1662**. These threshold outcomes do not establish a preferred operating point.

## Limits and next decision boundary

The five matched folds were used to screen all requested settings. Ranking candidates by these same folds creates selection optimism. No formal significance test, confirmatory nested selection, training-derived threshold, temporal validation, or held-out test evaluation was performed. The random split estimates retrospective exchangeable-observation performance; only 83 development failures limit precision. A later stage must freeze a short candidate or selection procedure and its operational objective before making confirmatory claims or opening the test set.
