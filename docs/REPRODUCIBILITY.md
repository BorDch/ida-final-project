# Reproduce and verify the saved results

## Check the released aggregate

From the repository root with Python 3.11:

```sh
python3.11 scripts/verify_public_release.py
```

This checks the manifest seal, frozen input and delivery hashes, split membership, archived E02 configuration, and the arithmetic of prevalence, inspection budgets and cutoff metrics. AP and ROC-AUC are read from the released aggregate. Reconstructing those two ranking measures independently requires the exact holdout scores. The aggregate check requires no downloaded data or model dependencies.

## Check the archived development results

These commands were tested in a clean Git worktree using Python 3.11.15. The package pins direct numerical and test dependencies in `pyproject.toml`. The installation resolves transitive dependencies, so the project does not provide a full cross-platform lockfile.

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
python scripts/portable_checkpoint.py verify
python scripts/verify_iteration_07.py
python scripts/verify_pca_course_13.py
python scripts/verify_igor_comparison_11b.py
python scripts/verify_igor_notebook_15.py
python scripts/verify_igor_svm.py
```

The download puts the original [CC BY 4.0 SECOM files](https://archive.ics.uci.edu/dataset/179/secom) under ignored `data/raw/` and checks their fingerprints. The verifiers reuse the saved split and development predictions. The PCA verifier checks training-fold preprocessing and spectra. Its educational test fixture records a derived spectrum from the [UCI Breast Cancer Wisconsin (Diagnostic) dataset](https://doi.org/10.24432/C5DW2B), also CC BY 4.0. The test suite includes small estimator and preprocessing fixtures. These commands do not rerun experiment training or score holdout predictions. Run the historical verifiers with Python's assertion checks enabled.

Check the historical delivery hashes from the repository root with `sha256sum -c docs/final_evaluation/DELIVERY_SHA256.txt`. The iteration 07 verifier includes the iteration 06 checks. The separate `verify_deep_inner.py` script refits development models and is outside the saved-results verification workflow.

## Evidence that requires local archives

- The [one-time E02 run](final_evaluation/FINAL_MODEL_FREEZE.md) is complete. The independent score-level audit is `python scripts/final_evaluation.py verify --raw-dir data/raw` in the frozen environment with the original Git-ignored score and curve files. The freeze records Python, NumPy, pandas, SciPy and scikit-learn versions. The publishable aggregate check above is the supported route from a clean checkout. Use only the verifier for this completed evaluation.
- The development matrix-export verification also needs Igor's original `incoming/igor/imputed.zip`. An authorized author can use the matrix-only mode in `scripts/run_igor_notebook_15.py`. The public-facing development audit above checks the saved score evidence without that archive. [Archived notebook and provenance](../evidence_16/)
- Historical training entry points may expect run directories under ignored `results/experiments/`, optional packages or private inputs. The portable evidence and verification commands are the supported release pathway.

## Reproduce the statistical assessment

From the repository root, activate the Python environment above and run:

```sh
cd docs/report/final_statistical
python statistical_analysis/calculate.py
python statistical_analysis/plot.py
```

The scripts use the [25 paired fold AP summaries](report/final_statistical/statistical_analysis/paired_ap.csv) and the counts in the [frozen holdout aggregate](final_evaluation/holdout_aggregate.json). The pairs come from the [Batch 002 exploratory folds](../portable_evidence/results/experiments/batch_002/fold_results.csv), [fixed outer folds](../portable_evidence/results/experiments/deep_validation_001/outer_reference_folds.csv), and [stability folds for seeds 11, 23 and 37](../portable_evidence/results/experiments/deep_validation_001/stability_folds.csv). These commands use summaries only and require no UCI download or restricted files.

The calculation prints the corrected paired AP intervals and exact random-review tails with Holm adjustment for Supplement H, Tables S29–S30. The three stability partitions give a mean AP difference of −0.0170 (approximate 95% CI [−0.0479, 0.0138]). At the 10% review budget, the upper-tail probability is 0.000386 and the Holm-adjusted value is 0.001158. The plot command overwrites `figures/stat_intervals.pdf` and `figures/stat_random_yield.pdf` (Figures S5–S6). Run it in a fresh extraction of the Overleaf bundle to keep the checkout clean.

Release verification used Python 3.11.15, NumPy 2.4.6, SciPy 1.17.1 and Matplotlib 3.11.2. The approved vectors were made with Matplotlib 3.10.8. Regeneration with 3.11.2 reproduced the plotted results with small layout differences. The report builds used the approved vector files.

## Build the documents

For Overleaf, upload the [approved ZIP](report/final_statistical/Team29_SECOM_Final_Statistical_Overleaf.zip), select XeLaTeX and choose `main.tex` (complete) or `main-only.tex` (article). Locally, start at the repository root with TeX Live, XeLaTeX, latexmk, BibTeX8 and TeX Gyre Termes:

```sh
bundle="$PWD/docs/report/final_statistical/Team29_SECOM_Final_Statistical_Overleaf.zip"
build=$(mktemp -d)
unzip -q "$bundle" -d "$build"
(
    cd "$build"
    latexmk -norc -xelatex -bibtex -e '$bibtex = "bibtex8 %O %B";' \
        -interaction=nonstopmode -halt-on-error main.tex main-only.tex
    pdfinfo main.pdf | grep '^Pages:'
    pdfinfo main-only.pdf | grep '^Pages:'
)
```

The clean extraction produces `main.pdf` (28 pages, including Supplements A–H) and `main-only.pdf` (10 pages, including references). The bundle contains all 14 vector figures. It includes regeneration scripts for the two Supplement H figures. The document builds require only the bundled sources and the TeX installation. [Canonical artifact index](FINAL_ARTIFACTS.md)

The [December 14 defense PDF](presentation/Team29_SECOM_Defense_FINAL.pdf) is the supplied 21-slide export. The [historical Beamer rehearsal bundle](presentation/SECOM_DEFENSE_OVERLEAF.zip) builds with `latexmk -pdf secom_defense.tex` after extraction. The [earlier holdout edition](report/article_v2/) has its own pdfLaTeX bundle and figure renderers. Its development renderer uses archived evidence and UCI files, and its holdout renderer uses the saved private curve archive.
