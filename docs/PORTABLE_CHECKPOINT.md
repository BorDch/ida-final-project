# Portable SECOM checkpoint

The source commit contains the engine, protocols, tests, and reproduction tools.
The later evidence commit contains `portable_evidence/`. Historical outputs in
`results/experiments/` are local records and must not be regenerated. Five ignored
local deep-validation files were inadvertently regenerated in Iteration 11A;
see [the integrity investigation](integration/ITERATION_11B_ARTIFACT_INTEGRITY.md).
The committed portable tree is the finalized snapshot. The provenance
manifest gives both the historical SHA-256 and the SHA-256 of every portable copy.
Changed files are explicitly marked; their hashes are not historical fingerprints.

## Artifact classification

- Final Batch 001 report, its referenced runs and configurations: needed by the
  Batch 001 regression test and fold-level reproduction. Earlier reports and
  superseded runs remain local only.
- Batch 002 final fingerprint set: needed for candidate selection, OOF metrics,
  and the complete 415-file historical audit. Event files, attempt logs and audit
  checkpoints contain machine-specific `run_dir` values. Those values identify
  experiment/run directories, so portable copies retain the project-relative
  suffix. They are provenance metadata, not prediction values.
- Deep validation fingerprint set (42 files) and PCA correction (two fingerprinted
  files plus its manifest): needed for the nested, temporal and corrected PCA
  conclusions. These files require no transformation.
- Figures and intermediate reports outside those selected sets can be regenerated
  from committed source and evidence, or remain local historical context.
- Raw UCI SECOM files remain untracked in `data/raw/`. Their expected SHA-256
  values and the saved split SHA-256 are in `data/manifest.json`.

The exact selected file inventory, transformation, reason and both SHA-256 values
are in `portable_evidence/provenance.json`. The historical Batch 002 and deep
fingerprint manifests retain their original hashes, which the portable verifier
checks against the provenance manifest. They do not claim the transformed files
are byte-identical.

## Commands

From the repository root, after installing the dependencies in `pyproject.toml`.
The complete pytest suite and scientific audit require the three raw UCI files
in `data/raw/`; the portable hash check does not.

```sh
PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -q
.venv/bin/python scripts/portable_checkpoint.py verify
SECOM_PORTABLE_EVIDENCE=1 PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/verify_iteration_07.py
```

For a local-original byte audit, retain the historical `results/experiments/`
directory and separately download the three UCI files into `data/raw/` before:

```sh
.venv/bin/python scripts/portable_checkpoint.py verify --with-originals
PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/verify_iteration_07.py
```

The local-original audit currently fails on the five divergent regenerated files;
do not change their expected hashes to hide this. Use the portable commands above
for the finalized evidence. The portable hash check needs no raw data. The portable scientific audit needs
the separately downloaded raw data; the historical audit additionally needs
the retained original artifacts. Neither command fits models or scores the
held-out test set.
