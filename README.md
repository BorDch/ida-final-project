# Failure ranking from incomplete semiconductor sensor data

Boris Cherkassov and Igor Meleshin · Skoltech MA060845 Intelligent Data Analysis

This study asks whether semiconductor sensor readings can rank units by failure risk when inspection capacity is limited. SECOM has rare failures, hundreds of anonymous sensor columns and missing readings in every development row. Ranking lets an inspector choose how many units to review and then work from the highest-scored units.

## Dataset

McCann, M. and Johnston, A. (2008), **SECOM**, UCI Machine Learning Repository, DOI [10.24432/C54305](https://doi.org/10.24432/C54305), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [UCI catalog](https://archive.ics.uci.edu/dataset/179/secom) lists 591 features. The fingerprinted file used here has **590 numerical sensor columns**, with outcome and timestamp in a separate file. There are 1,567 units and 104 failures. Raw labels +1 and −1 are encoded as 1 (failure) and 0 (pass). The data license applies to the UCI dataset.

## Methods and result

We used a saved stratified split of 1,253 development and 314 holdout units. On development folds we compared four missing-value treatments, course-defined PCA rules, supervised feature selection and a one-sensor control. The classifier screen included logistic regression, random forest, histogram gradient boosting and ExtraTrees. Transformations were fitted on training rows within each split. The restricted nested search used a shortlist informed by earlier development analysis.

We chose the archived **ExtraTrees E02** workflow before holdout scoring. Its 200-tree configuration was competitive in the exploratory screen and had higher AP than the 500-tree E05 in all five paired fixed outer folds. It uses training-fitted median imputation, constant-feature filtering and standardization.

On the one-time holdout of 314 units with 21 failures, E02 achieved **AP 0.2360** and **ROC-AUC 0.7372**. At a 10% review budget, the ranking would have found **8 failures among 32 units reviewed**, including 24 passing units. Uniform random review would find 2.14 failures in expectation at that budget. This supports retrospective inspection prioritization on SECOM. A factory policy would require prospective validation, sensor availability at decision time, and cost and capacity estimates. [Results summary](docs/RESULTS_SUMMARY.md) · [Frozen workflow and results](docs/final_evaluation/)

## Verify the release

Use Python 3.11. The following short check uses the standard library and needs neither UCI files nor private holdout scores.

```sh
python3.11 scripts/verify_public_release.py
```

For dependency installation, fingerprinted data download, tests and saved development metric checks, follow the [tested verification guide](docs/REPRODUCIBILITY.md). The [code release audit](docs/audit/FINAL_CODE_RELEASE_GATE.md) maps the pipeline, archived experiments and remaining limitations. The GitHub repository currently requires access.

## Report, slides and contributions

Start with the [canonical artifact index](docs/FINAL_ARTIFACTS.md) for both report editions, the editable Beamer defense materials and Overleaf bundles. See [the rubric matrix](docs/final_evaluation/RUBRIC_COMPLIANCE.md) and [delivery verification](docs/final_evaluation/VERIFICATION.md) for the exact evidence references.

Boris developed the baseline, experiment engine and validation protocols, and led the classifier comparisons, course PCA reconciliation, evidence audits and report production. Igor developed donor-assisted sparse KNN and supporting missingness analyses, supplied the verified fold matrices, and contributed the separate SVM and outage study. [Contribution record](docs/CONTRIBUTIONS.md)
