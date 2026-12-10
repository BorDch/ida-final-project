# Results supported by the saved development evidence

| Question | Result | Scope |
|---|---|---|
| Missing-data treatment | Donor-assisted sparse KNN gave mean fold AP 0.1550 versus 0.1628 for median with logistic regression and 0.1978 versus 0.2223 with ExtraTrees. | Fixed classifiers and matched folds. The independent whole-matrix sklearn KNN comparison is a separate arm. |
| PCA | All five course-defined rules gave lower mean fold AP than the full-feature logistic control (0.1628). | Fixed logistic pipeline. Unsupervised variance and class discrimination can differ. |
| Model selection | An exploratory ExtraTrees lead reversed on five later fixed outer-fold comparisons. Restricted nested evaluation gave mean fold AP 0.1926 and pooled OOF AP 0.1481. | The fixed comparison is post-selection. The nested shortlist was informed by earlier work on development rows. |
| Review budget | Inspecting the highest-scored 10% per outer fold would have found 21 of 83 failures among 128 reviewed units. | Retrospective allocation. Inspection costs and capacity were unspecified. |
| Chronology | Later validation windows contained 3, 7 and 16 failures. | Small, changing populations limit inference about future performance. |

The 314-unit holdout remains unscored. These studies leave production drift, statistical significance and deployment readiness unresolved. Igor's separate SVM/outage study has code and archived scores. Its archived fold metrics reproduce from those scores, and it remains outside the report's primary findings. [Current report](report/latex_iteration19/SECOM_FINAL_REPORT.pdf) · [Scientific claims and sources](audit/CURRENT_EVIDENCE.md)
