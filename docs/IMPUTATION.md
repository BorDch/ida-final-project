# Donor imputation and sensor outages

To verify Tables S2–S6 in the [technical report (Supplement B, pp. 12–14)](../SECOM_Technical_Report.pdf#page=12), complete the setup below and [check the saved scores](#check-saved-scores-without-refitting).

## Setup

Run these commands from the repository root with Python 3.11.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
export PYTHONPATH=src:scripts:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/download_data.py
```

The downloader checks `data/raw/` (`secom.data`, `secom_labels.data`, `secom.names`) against [data/manifest.json](../data/manifest.json). Both studies use only the 1,253 development rows (83 failures) in [data/splits/indices.json](../data/splits/indices.json). Fit preprocessing only on training rows in each fold of `StratifiedKFold(5, shuffle=True, random_state=42)`.

## Check saved scores without refitting

```sh
python scripts/verify_igor_comparison_11b.py
python scripts/verify_igor_notebook_15.py
python scripts/verify_igor_svm.py
```

| Supplement B | What to compare |
|---|---|
| **S2–S4** | [Donor](../evidence_16/igor/fold_metrics.csv) and [reference](../evidence_12/imputation/) results by classifier. Check fold AP and ROC-AUC (S2), AP differences computed before rounding against the median baseline (S3) and summed confusion counts at 0.5 (S4). |
| **S5** | Simulated outages in [svm_summary.csv](../results/imputation_study/svm_summary.csv). Mean AP ± sample SD across folds for `all_sparse_controlled` with hot-deck is 0.1712 ± 0.0465. |
| **S6** | [Mean AP for units already missing each group](../results/imputation_study/summary.md#naturally-occurring-group-absences). |

## Donor + sparse KNN

The [notebook](../evidence_16/igor/notebook.ipynb) requires absolute Spearman correlation ≥ 0.8 and at least 100 shared readings that vary and match exactly. It copies only original values, preferring greater overlap then lower sensor index. Scaled KNN (five uniform neighbors) fills residual gaps only in sensors missing **over 50%** of raw training readings. Other gaps use the training median or zero for empty columns.

To refit balanced L2 logistic regression (`C=1`) and ExtraTrees (200 trees, minimum leaf size 2), run `python scripts/run_igor_notebook_15.py`. This requires the original **`incoming/igor/imputed.zip`**, excluded from Git and checked against [provenance.json](../evidence_16/provenance.json). Add `--verify-matrices-only` to check just the matrices.

## Rerun the outage comparison

The audit generates [donor_pairs.csv](../results/imputation_study/donor_pairs.csv) for the comparison. These commands overwrite [results/imputation_study/](../results/imputation_study/). The saved summary's `run_baselines.py` runs a different study.

```sh
python scripts/audit_secom_donors.py
python scripts/compare_secom_imputers.py
python scripts/report_svm_imputation.py
```

[Outage scenarios](../scripts/sparse_sensor_outages.py) compare observed inputs with groups 085, 109, 157 and 578 masked separately or all 24 sensors masked together **in validation only**. Sensors within a group share a training missingness mask. In `all_sparse_controlled`, the other 566 sensors use donor-first median in training and validation.

[DonorFirstImputer](../scripts/secom_imputers.py) copies donors before median, scaled KNN or empirical hot-deck filling. Compute AP on balanced RBF SVM decision margins (`C=1`, `gamma="scale"`), averaging hot-deck AP over seeds 42–46 within each fold.

For the optional [EDA notebook](../notebooks/secom_imputation_study.ipynb), run `python scripts/export_imputed_folds.py` after the audit to create `data/imputed/sparse_knn/secom_development_imputed.csv`.
