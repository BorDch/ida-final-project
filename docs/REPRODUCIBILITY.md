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

The download command obtains the original UCI files under ignored `data/raw/`. Verification reads the saved split and uses saved development predictions. The test suite uses small estimator and preprocessing fixtures. The verification commands reproduce metrics without refitting classifiers. These development audit commands do not access the final holdout scores.

To reproduce Igor's five preprocessing matrices, obtain the original `imputed.zip` from Igor and place it at `incoming/igor/imputed.zip`. The next command checks its fingerprint, fold row identities, unchanged observed inputs and the reconstructed training and validation matrices. The archive contains sensor values and stays local.

```sh
python scripts/run_igor_notebook_15.py --verify-matrices-only
```

The two notebook versions serve different purposes. Igor's [remote notebook](../notebooks/secom_imputation_study.ipynb) summarizes the separate SVM/outage study and expects the development imputation export. The [validation notebook](../evidence_16/igor/notebook.ipynb) retains the same source cells as the supplied matrix-export notebook, with stored outputs removed. Original and published hashes are in [its provenance manifest](../evidence_16/provenance.json). The notebook was syntax checked, and the three preprocessing definitions were exercised by tests and matrix verification.

## Frozen evaluation and document builds

The published [manifest](final_evaluation/frozen_e02.json) seals the model, code, split, metrics and operating policies. The recorded one-time fit and holdout scoring are complete. Check the published files with `sha256sum -c docs/final_evaluation/DELIVERY_SHA256.txt`. The independent score-level audit uses the original local exact-score archive and `python scripts/final_evaluation.py verify --raw-dir data/raw` in its frozen environment. The public repository contains aggregate metrics and approved vector figures.

Build both report editions from `docs/report/article_v2/` using `latexmk -pdf main.tex main-paper.tex`. The report Overleaf ZIP includes both entry points. The archived development figures can be regenerated with `render_figures.py` in that directory using the pinned project dependencies and original UCI files. The holdout figure renderer uses the already-saved private curve archive. Public builds use the approved PDFs without regenerating curves or scoring the holdout.

Build the Beamer deck from `docs/presentation/` with `latexmk -pdf secom_defense.tex`. [Canonical PDFs and sources](FINAL_ARTIFACTS.md) · [Verification record](final_evaluation/VERIFICATION.md).
