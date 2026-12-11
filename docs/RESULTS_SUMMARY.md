# SECOM results

## Development comparisons

| Question | Result | Scope |
|---|---|---|
| Missing-data treatment | Donor-assisted sparse KNN gave mean fold AP 0.1550 versus 0.1628 for median with logistic regression and 0.1978 versus 0.2223 with ExtraTrees. | Fixed classifiers and matched folds. The independent whole-matrix sklearn KNN comparison is a separate arm. |
| PCA | All five course-defined rules gave lower mean fold AP than the full-feature logistic control (0.1628). | Fixed logistic pipeline. Unsupervised variance and class discrimination can differ. |
| Model selection | An exploratory ExtraTrees lead reversed on five later fixed outer-fold comparisons. Restricted nested evaluation gave mean fold AP 0.1926 and pooled OOF AP 0.1481. | The fixed comparison is post-selection. The nested shortlist was informed by earlier work on development rows. |
| Review budget | Inspecting the highest-scored 10% per outer fold would have found 21 of 83 failures among 128 reviewed units. | Retrospective allocation. Inspection costs and capacity were unspecified. |
| Chronology | Later validation windows contained 3, 7 and 16 failures. | Small, changing populations limit inference about future performance. |

## One-time holdout

The frozen ExtraTrees E02 pipeline achieved AP 0.2360 and ROC-AUC 0.7372 on 314 reserved units with 21 failures. At 5%, 10% and 20% review budgets it found 5, 8 and 10 failures in 16, 32 and 63 reviews. Uniform random review at the same budgets would yield 1.07, 2.14 and 4.21 expected failures. The 0.5 cutoff flagged no units. The development-derived threshold flagged 17 failures and 136 passing units.

The result supports retrospective prioritization on SECOM. A single stratified holdout from the same source gives limited evidence about future factory performance. Prospective validation, sensor availability, inspection capacity and error costs remain open. Igor's separate SVM/outage study reproduces archived fold metrics and remains outside the report's primary comparisons. [Canonical artifacts](FINAL_ARTIFACTS.md) · [Aggregate holdout results](final_evaluation/holdout_aggregate.json)
