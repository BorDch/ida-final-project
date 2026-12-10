# Experimental Batch 001

Development-only exploratory five-fold CV.
Average precision (AP) is the primary metric. Error bars are fold sample SD,
not confidence intervals. No held-out test rows were scored.

Successful configuration wall time, summed: 31.9 seconds.
Report invocation wall time: 32.4 seconds.
Completed or reused configurations: 19 / 19.
Baseline logistic parity: passed.

## Results

| Candidate | AP mean ± SD | Paired ΔAP vs logistic C=1 | ROC-AUC | Balanced accuracy | Precision | Recall | TP | FP | TN | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| extra_trees_200_leaf2 | 0.2223 ± 0.0321 | +0.0595 | 0.7350 | 0.5000 | 0.0000 | 0.0000 | 0 | 0 | 1170 | 83 |
| rbf_svm_c1 | 0.1672 ± 0.0526 | +0.0043 | 0.6837 | 0.4996 | 0.0000 | 0.0000 | 0 | 1 | 1169 | 83 |
| logistic_l2_c0.01 | 0.1665 ± 0.0281 | +0.0037 | 0.6750 | 0.6108 | 0.1404 | 0.3831 | 32 | 189 | 981 | 51 |
| lda_shrinkage_auto | 0.1662 ± 0.0174 | +0.0034 | 0.6860 | 0.5600 | 0.2316 | 0.1559 | 13 | 42 | 1128 | 70 |
| logistic_l2_c0.1 | 0.1651 ± 0.0441 | +0.0023 | 0.6506 | 0.5978 | 0.1484 | 0.3221 | 27 | 148 | 1022 | 56 |
| logistic_l2_c1 | 0.1628 ± 0.0547 | +0.0000 | 0.6337 | 0.5963 | 0.1646 | 0.2985 | 25 | 124 | 1046 | 58 |
| logistic_l1_c0.1 | 0.1627 ± 0.0298 | -0.0002 | 0.6839 | 0.6184 | 0.1393 | 0.4051 | 34 | 197 | 973 | 49 |
| logistic_l1_c1 | 0.1590 ± 0.0491 | -0.0038 | 0.6274 | 0.5995 | 0.1511 | 0.3221 | 27 | 144 | 1026 | 56 |
| logistic_l2_c1_anova_100 | 0.1587 ± 0.0366 | -0.0041 | 0.6471 | 0.5827 | 0.1088 | 0.3713 | 31 | 241 | 929 | 52 |
| logistic_l2_c10 | 0.1572 ± 0.0467 | -0.0056 | 0.6258 | 0.5930 | 0.1656 | 0.2868 | 24 | 118 | 1052 | 59 |
| logistic_l2_c1_anova_10 | 0.1439 ± 0.0209 | -0.0189 | 0.6542 | 0.6266 | 0.1252 | 0.5147 | 43 | 306 | 864 | 40 |
| linear_svm_c0.1 | 0.1411 ± 0.0442 | -0.0217 | 0.6171 | 0.4996 | 0.0000 | 0.0000 | 0 | 1 | 1169 | 83 |
| logistic_l2_c1_anova_50 | 0.1391 ± 0.0375 | -0.0237 | 0.6416 | 0.6065 | 0.1178 | 0.4574 | 38 | 286 | 884 | 45 |
| linear_svm_c1 | 0.1377 ± 0.0429 | -0.0251 | 0.6146 | 0.4996 | 0.0000 | 0.0000 | 0 | 1 | 1169 | 83 |
| logistic_l2_c1_pca_25 | 0.1329 ± 0.0121 | -0.0299 | 0.6279 | 0.5836 | 0.0921 | 0.5074 | 42 | 398 | 772 | 41 |
| logistic_l2_c1_pca_10 | 0.1325 ± 0.0639 | -0.0303 | 0.6248 | 0.6136 | 0.1065 | 0.5801 | 48 | 413 | 757 | 35 |
| logistic_l2_c1_pca_100 | 0.1301 ± 0.0176 | -0.0328 | 0.6268 | 0.5469 | 0.0917 | 0.3118 | 26 | 255 | 915 | 57 |
| logistic_l2_c1_pca_50 | 0.1200 ± 0.0247 | -0.0428 | 0.6301 | 0.5970 | 0.1023 | 0.5059 | 42 | 365 | 805 | 41 |
| gaussian_nb | 0.0627 ± 0.0060 | -0.1001 | 0.4684 | 0.4789 | 0.0632 | 0.8066 | 67 | 993 | 177 | 16 |

## Interpretation

These are matched-fold screening estimates. Choosing a winner from these same
folds would be optimistic; no statistical confirmation or final model selection
is claimed. Precision and recall use a fixed probability threshold of 0.5
(legacy estimator.predict for the parity control). Linear SVM uses sigmoid
calibration fitted only inside each outer training fold. LDA and Gaussian NB
have no class-weight parameter; other classifiers use balanced weights.
All candidates use training-fold median imputation, variance filtering, and
standard scaling. PCA and ANOVA selection are fitted within each training fold.
The saved random split supports a retrospective exchangeability assumption,
not a prospective production claim. Only 83 development failures constrain
the precision of AP comparisons. Recompute AP from OOF CSVs with
`pandas.read_csv(..., float_precision='round_trip')`: default float parsing
can collapse near-tied ExtraTrees probabilities and change AP slightly.
Convergence warnings: none.

## Failed or skipped

None.
