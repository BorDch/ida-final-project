# Reproduce and verify the saved results

Use Python 3.11 or later and run these commands from the checkout root. Dependencies are pinned in `pyproject.toml`.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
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

The download command obtains the original UCI files under ignored `data/raw/`. Verification reads the saved split and uses saved development predictions. The test suite uses small estimator and preprocessing fixtures. The verification commands reproduce metrics without refitting classifiers. The test holdout remains unscored.

To reproduce Igor's five preprocessing matrices, obtain the original `imputed.zip` from Igor and place it at `incoming/igor/imputed.zip`. The next command checks its fingerprint, fold row identities, unchanged observed inputs and the reconstructed training and validation matrices. The archive contains sensor values and stays local.

```sh
python scripts/run_igor_notebook_15.py --verify-matrices-only
```

The two notebook versions serve different purposes. Igor's [remote notebook](../notebooks/secom_imputation_study.ipynb) summarizes the separate SVM/outage study and expects the development imputation export. The [validation notebook](../evidence_16/igor/notebook.ipynb) retains the same source cells as the supplied matrix-export notebook, with stored outputs removed. Original and published hashes are in [its provenance manifest](../evidence_16/provenance.json). The notebook was syntax checked, and the three preprocessing definitions were exercised by tests and matrix verification.

Build the current report in `docs/report/latex_iteration19/` with `latexmk -pdf main.tex`. For Overleaf, upload `main.tex`, `secom_style.sty`, `references.bib` and the `figures/` directory, then select pdfLaTeX. `render_figures.py` regenerates the figures from saved evidence and verified source data. [Figure verification and sources](report/latex_iteration19/VERIFICATION_RECORD.md)
