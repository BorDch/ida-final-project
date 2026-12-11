# Failure ranking in semiconductor process data

Boris Cherkassov and Igor Meleshin · Skoltech Intelligent Data Analysis final project · Defense on 14 December 2026

We study whether incomplete sensor measurements can rank semiconductor manufacturing failures for inspection. The [UCI SECOM dataset](https://archive.ics.uci.edu/dataset/179/secom) contains 1,567 units, 590 numeric sensor columns and 104 failures. We use a saved stratified split of 1,253 development units and 314 reserved holdout units. Frozen E02 was evaluated once on the reserved holdout. It achieved AP 0.2360 and ROC-AUC 0.7372.

We investigate three questions.

1. How does missing-data treatment influence failure ranking?
2. Does course-defined PCA preserve predictive performance?
3. How sensitive are model selection and inspection decisions to the validation protocol?

In matched development folds, Igor's donor-assisted sparse KNN had lower mean average precision than median imputation for both fixed classifiers. The five PCA rules gave lower mean average precision than the full-feature logistic control. The exploratory ExtraTrees ordering reversed in a later fixed-candidate comparison. Restricted nested evaluation used a shortlist informed by earlier exploration. Chronological windows contained few failures and support only a sensitivity analysis. [Results and limitations](docs/RESULTS_SUMMARY.md)

## Start here

- Install the project and verify the saved scores, split and evidence fingerprints. [Reproducibility guide](docs/REPRODUCIBILITY.md)
- Find the [canonical report, Beamer deck and editable sources](docs/FINAL_ARTIFACTS.md).
- Use the [defense rehearsal handoff](docs/presentation/IGOR_HANDOFF.md) and [contribution record](docs/CONTRIBUTIONS.md).

| Location | Contents |
|---|---|
| `src/secom_baselines/`, `scripts/`, `tests/` | Baseline, experiment engines, research workflows and verification |
| `data/` | Source fingerprints and saved split |
| `portable_evidence/`, `evidence_12/`, `evidence_13/`, `evidence_16/` | Saved development predictions, metrics and provenance |
| `notebooks/`, `results/imputation_study/` | Igor's separate SVM and sensor outage study |
| `docs/report/`, `docs/defense/` | Report source, vector figures, PDF and defense notes |
| `docs/audit/`, `docs/course/`, `docs/integration/` | Scientific and historical audit records |
