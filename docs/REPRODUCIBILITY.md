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

The download puts the original UCI files under ignored `data/raw/` and checks their fingerprints. The verifiers reuse the saved split and development predictions. The PCA verifier also checks training-fold preprocessing and spectra. The test suite includes small estimator and preprocessing fixtures. These commands do not rerun experiment training or score holdout predictions. Run the historical verifiers with Python's assertion checks enabled.

## Evidence that requires local archives

- The [one-time E02 run](final_evaluation/FINAL_MODEL_FREEZE.md) is complete. The independent score-level audit is `python scripts/final_evaluation.py verify --raw-dir data/raw` in the frozen environment with the original Git-ignored score and curve files. The freeze records Python, NumPy, pandas, SciPy and scikit-learn versions. The publishable aggregate check above is the supported route from a clean checkout. Use only the verifier for this completed evaluation.
- The development matrix-export verification also needs Igor's original `incoming/igor/imputed.zip`. An authorized author can use the matrix-only mode in `scripts/run_igor_notebook_15.py`. The public-facing development audit above checks the saved score evidence without that archive. [Archived notebook and provenance](../evidence_16/)
- Historical training entry points may expect run directories under ignored `results/experiments/`, optional packages or private inputs. The portable evidence and verification commands are the supported release pathway.

## Build the documents

Extract the [report ZIP](report/article_v2/SECOM_HOLDOUT_OVERLEAF.zip) and run `latexmk -pdf main.tex main-paper.tex` with pdfLaTeX. Extract the [defense ZIP](presentation/SECOM_DEFENSE_OVERLEAF.zip) and run `latexmk -pdf secom_defense.tex`. Both were checked from clean ZIP extractions using the supplied vector figures.

The development figure renderer, `docs/report/article_v2/render_figures.py`, reads archived evidence and original UCI files. The holdout figure renderer uses the already-saved private curve archive. The approved vector PDFs are sufficient to build the documents. [Canonical artifact index](FINAL_ARTIFACTS.md)
