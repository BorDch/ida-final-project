# MA060845 final-project coverage

This matrix uses the official criteria transcribed in the project brief and the course assessment instructions in Lecture 1, slide 5. The supplied course archives contain teaching definitions and the English-report requirement. A standalone final-project marking sheet or scoring weights for these individual criteria were not located, so requirements beyond the supplied list remain unverified.

| Requirement | Evidence |
|---|---|
| EDA and motivated preprocessing | Main §2 and Supplement A characterize class imbalance, missingness, constant features and sensor correlations. |
| Missing-value preprocessing | Main §4 and Supplement B compare four treatments with matched folds and training-only preprocessing. |
| PCA dimension estimates | Main §5 and Supplement C report Kaiser, Broken Stick and eigenvalue condition number 10, plus two additional criteria. Full-development counts for the three requested rules are 113, 79 and 54. Fold fits and dimensions are documented separately. |
| One-attribute classifiers | Main §6, Supplement G and the saved one-attribute fold summaries. ANOVA and training balanced accuracy both selected sensor 103 in each fold. The single-sensor threshold rule achieved mean validation AP 0.1823, ROC-AUC 0.6821 and balanced accuracy 0.6595. |
| At least three classification methods | Main §6 includes logistic regression, histogram gradient boosting, random forest and ExtraTrees. |
| CV, hyperparameters and quality measures | Main §§3 and 6 and Supplements D and G distinguish the exploratory screen, matched fixed outer comparison, restricted nested selection and one frozen holdout fit. AP is primary with ROC-AUC, threshold measures and inspection metrics as secondary measures. |
| Final recommendation | Main §9 recommends E02 as a retrospective inspection-prioritization reference. The holdout cutoff and budget results are both disclosed. |
| Practical application and limits | Main §§7–9 and Supplements E and G give reviews, missed failures and false alarms, plus an analytic random-review expectation. Unknown cost and capacity, 21 holdout failures and the need for prospective validation limit operational claims. |
| Clear English, figures and references | Article and supplement use labeled vector figures, tables, equations and numbered references. |

[Course references](../course/COURSE_REFERENCES.md) · [Saved single-sensor evidence](../../results/experiments/one_attribute_001/README.md) · [Final freeze](FINAL_MODEL_FREEZE.md) · [Aggregate holdout results](holdout_aggregate.json)
