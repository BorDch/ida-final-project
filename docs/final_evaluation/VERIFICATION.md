# Final evaluation verification

The protocol, input hashes, source commit, exact estimator defaults, ordered split reference, frozen thresholds and environment versions are recorded in [the sealed manifest](frozen_e02.json). The first serialization attempt stopped before a seal or model fit because the imputer's NaN missing-value sentinel is outside standard JSON. The final freeze encodes it explicitly and verifies the same runtime pipeline. No holdout scores existed at that point.

The evaluator fitted one E02 pipeline and called its scoring method once on the reserved 314 rows. The exact score file is Git-ignored and restricted to the local experiment directory. The [aggregate result](holdout_aggregate.json) records the score hash. Independent verification read those scores without refitting and reproduced group-weighted AP, pairwise ROC-AUC, PR and ROC curve summaries, count identities, budget expectations and both threshold policies. The protocol specified point estimates. Differences from development scores are descriptive.

The project suite passed all 64 tests. Three warnings came from the existing all-missing-feature test fixture. The portable verifier checked 683 hashes. The archived experiment, course PCA, independent imputation, Igor notebook metrics and SVM margin verifiers all passed. The one-attribute results in the report matched the saved fold-selected summary.

The paper and Supplements A–G compile from the extracted ZIP with 17 resolved references, matching article text and no box warnings. The original six main figures, two supplement figures and source for Supplements A–F match their pre-integration hashes. The new holdout figures are vector PDFs. The final PDF tables match the aggregate result. The ZIP contains LaTeX sources, table fragments and figures. The Git index and archive contain no row-level holdout data.

[Main article](../report/article_v2/SECOM_HOLDOUT_MAIN.pdf) · [Complete article](../report/article_v2/SECOM_HOLDOUT_COMPLETE.pdf) · [Overleaf ZIP](../report/article_v2/SECOM_HOLDOUT_OVERLEAF.zip) · [Delivery checksums](DELIVERY_SHA256.txt) · [Rubric matrix](RUBRIC_COMPLIANCE.md)
