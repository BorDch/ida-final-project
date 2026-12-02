# Initial SECOM development CV

Five stratified folds on the development split only. Values are mean ± sample SD. Average precision uses `average_precision_score`.

| Model | AP | ROC-AUC | Balanced accuracy |
|---|---:|---:|---:|
| dummy | 0.0662 ± 0.0020 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 |
| hist_gradient_boosting | 0.1871 ± 0.0429 | 0.6949 ± 0.0584 | 0.5046 ± 0.0141 |
| logistic_regression | 0.1628 ± 0.0547 | 0.6337 ± 0.0923 | 0.5963 ± 0.0530 |
| random_forest | 0.1965 ± 0.0366 | 0.7082 ± 0.0498 | 0.5000 ± 0.0000 |
| single_attribute_logistic | 0.1823 ± 0.0637 | 0.6821 ± 0.0596 | 0.6740 ± 0.0408 |

The 20% test split was not used for fitting, selection, or scoring. This is an initial baseline, not a final model comparison.

## Threshold 0.5 diagnostics

| Model | Predicted positives (all folds) | Selected source indices by fold |
|---|---:|---|
| dummy | 0 / 1253 | — |
| hist_gradient_boosting | 4 / 1253 | — |
| logistic_regression | 149 / 1253 | — |
| random_forest | 0 / 1253 | — |
| single_attribute_logistic | 422 / 1253 | 103, 103, 103, 103, 103 |

Selected feature indices are zero-based positions in the original 590-column sensor matrix. ROC and PR curves pool out-of-fold development predictions for visualization; their pooled areas can differ from the reported mean fold scores. In particular, the dummy model's pooled curve is affected by slightly different failure prevalence and prior probabilities across folds.

## Single-attribute selection stability

sensor_103: 5 / 5 folds
