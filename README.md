# Failure Ranking from Incomplete Semiconductor Sensor Data: A SECOM Study

**Team 29** · Boris Cherkassov, Igor Meleshin and Vladimir Grigoriants · Skoltech MA060845 Intelligent Data Analysis · December 2026

We studied whether incomplete sensor readings can rank semiconductor units by failure risk when inspection capacity is limited. Failures are rare, and every development row has at least one missing reading.

## Final report and defense

- [Complete report with Supplements A–H (28 pages)](docs/report/final_statistical/SECOM_FINAL_COMPLETE.pdf) and [standalone article (10 pages)](docs/report/final_statistical/SECOM_FINAL_MAIN.pdf)
- [Editable LaTeX and figures for Overleaf](docs/report/final_statistical/Team29_SECOM_Final_Statistical_Overleaf.zip) and [December 14 defense slides (21 pages)](docs/presentation/Team29_SECOM_Defense_FINAL.pdf)
- [Final artifact index](docs/FINAL_ARTIFACTS.md) and [reproducibility guide](docs/REPRODUCIBILITY.md)

## Dataset

[SECOM (McCann and Johnston, 2008)](https://doi.org/10.24432/C54305) contains **1,567 units and 104 failures**. The fingerprinted measurement file has **590 numeric sensor columns**, with outcomes and timestamps in a separate file. The UCI catalog lists 591 features. The dataset is available from UCI under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [UCI dataset record](https://archive.ics.uci.edu/dataset/179/secom)

## Methods and result

We used a saved stratified split of **1,253 development units (83 failures)** and **314 holdout units (21 failures)**. On development folds we compared imputation, PCA, supervised sensor selection, a single-sensor control, and linear and nonlinear classifiers. Preprocessing was fitted on training rows within each split. The restricted nested comparison used a shortlist informed by earlier development analysis.

The frozen ExtraTrees model used 200 trees and a minimum leaf size of two. It achieved **average precision 0.2360** and **ROC-AUC 0.7372** on the one-time holdout. At a 10% review budget, it ranked **8 failures and 24 passes** among the first 32 units, leaving 13 failures outside the queue. Uniform random review would find 2.14 failures in expectation, with a probability of 0.000386 of finding at least eight (Holm-adjusted 0.001158 across three capacities). [Frozen aggregate results](docs/final_evaluation/holdout_aggregate.json)

The preferred tree count changed across development partitions, and both corrected paired AP intervals include zero. The holdout is from the same dataset and has only 21 failures. Applying the ranking to production would require prospective validation, sensor availability at inspection time, and cost and capacity estimates.

## Verify the release

From the repository root, use Python 3.11 to check the frozen manifest and released aggregate:

```sh
python3.11 scripts/verify_public_release.py
```

For the development checks and existing tests, run these commands from the repository root after extracting the archive. The download script fetches the public UCI files and checks them against `data/manifest.json`.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
python -m pip check
python scripts/download_data.py
export PYTHONPATH=src:scripts:.
export SECOM_PORTABLE_EVIDENCE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q
```

Recompute the Supplement H statistics from the paired AP summaries and published holdout counts:

```sh
python docs/report/final_statistical/statistical_analysis/calculate.py
```

The [reproducibility guide](docs/REPRODUCIBILITY.md) covers the archived verifiers, regeneration of Figures S5–S6, and both PDF builds. Exact independent recomputation of holdout AP and ROC-AUC requires the authors' saved score archive. The public aggregate check uses the frozen point estimates.

## References

- ExtraTrees methodology. [Geurts, Ernst and Wehenkel (2006)](https://doi.org/10.1007/s10994-006-6226-1)
- Corrected inference for repeated cross-validation. [Nadeau and Bengio (2003)](https://doi.org/10.1023/A:1024068626366)
- Full bibliography and team contributions. [Final article](docs/report/final_statistical/SECOM_FINAL_MAIN.pdf)
