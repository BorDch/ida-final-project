# Failure Ranking Under a Fixed Inspection Budget: A SECOM Case Study

Boris Cherkassov, Igor Meleshin, and Vladimir Grigoriants

Skolkovo Institute of Science and Technology, December 2026

This technical report evaluates failure ranking on SECOM under a fixed inspection budget. It pairs a stratified holdout with three time-ordered development windows and measures how many recorded failures enter each review queue.

## Manuscript and source

- [Technical report with supplements (30 pages)](SECOM_Technical_Report.pdf)
- [Main article (10 pages)](SECOM_Main_Article.pdf)
- [Overleaf source and analysis scripts](SECOM_Overleaf_Source.zip)
- [Supplement B guide (Tables S2–S6)](docs/IMPUTATION.md) covers donor imputation and simulated sensor outages.

The reproducibility baseline is [commit `6b44196`](https://github.com/BorDch/ida-final-project/tree/6b441967b53b0cd181e5d7748a6805ff1b194046), tagged [`v1.0.0`](https://github.com/BorDch/ida-final-project/tree/v1.0.0). The revised manuscript reuses the saved predictions and frozen holdout results from that baseline. See [CITATION.cff](CITATION.cff) for citation metadata.

## Licensing

The project-authored software is available under [MIT](LICENSE). The original report text and figures are available under CC BY 4.0. See [licensing and attribution](LICENSES.md) for scope and dataset credit.

## Dataset

[SECOM (McCann and Johnston, 2008)](https://doi.org/10.24432/C54305) contains **1,567 units and 104 failures**. The fingerprinted measurement file has **590 numeric sensor columns**, with outcomes and timestamps in a separate file. The UCI catalog lists 591 features. The dataset is available from UCI under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [UCI dataset record](https://archive.ics.uci.edu/dataset/179/secom)

## Methods and result

We used a saved stratified split of **1,253 development units (83 failures)** and **314 holdout units (21 failures)**. On development folds we compared imputation, PCA, supervised sensor selection, a single-sensor control, and linear and nonlinear classifiers. Preprocessing was fitted on training rows within each split. The restricted nested comparison used a shortlist informed by earlier development analysis.

The frozen ExtraTrees model used 200 trees and a minimum leaf size of two. It achieved **average precision (AP) of 0.2360** and **ROC-AUC of 0.7372** on the stratified holdout. At a nominal 10% review budget, the queue included **8 of 21 recorded failures** among 32 selected units. Uniform random review would find 2.14 failures in expectation, with a probability of 0.000386 of finding at least eight (Holm-adjusted 0.001158 across three capacities). [Frozen aggregate results](docs/final_evaluation/holdout_aggregate.json)

In three time-ordered development windows, the random forest had higher AP than ExtraTrees. At the same nominal 10% budget, it selected one additional recorded failure in two windows and tied in the third. The queues shared 3 of 13, 3 of 13, and 8 of 26 units. The AP ordering persisted when any one failed validation unit was omitted, but the one-failure yield advantage disappeared under one omission in each of the two windows where it occurred.

The preferred tree count changed across development partitions, and both corrected paired AP intervals include zero. The held-out units come from the same dataset and contain only 21 failures. The chronological replay is a retrospective development analysis, and the omission ranges describe sensitivity on the recorded windows. Applying the ranking to production would require prospective validation, sensor availability at inspection time, and cost and capacity estimates.

## Replay Tables 8, 9 and S31

Run these commands from the repository root with Python 3.10 or newer. They extract the source bundle and only the three required evidence files from the pinned Git commit.

```sh
replay_dir=$(mktemp -d)
baseline=6b441967b53b0cd181e5d7748a6805ff1b194046
evidence=portable_evidence/results/experiments/deep_validation_001
mkdir "$replay_dir/report" "$replay_dir/baseline"
unzip -q SECOM_Overleaf_Source.zip -d "$replay_dir/report"
git archive "$baseline" data/splits/indices.json \
    "$evidence/temporal_predictions.csv" "$evidence/temporal_windows.csv" \
    | tar -x -C "$replay_dir/baseline"

replay="$replay_dir/report/temporal_analysis/calculate.py"
python3 "$replay" "$replay_dir/baseline" > "$replay_dir/temporal_aggregate.csv"
python3 "$replay" "$replay_dir/baseline" --latex > "$replay_dir/temporal_queue.tex"
python3 "$replay" "$replay_dir/baseline" --sensitivity latex > "$replay_dir/failure_sensitivity.tex"
diff -u "$replay_dir/report/temporal_analysis/aggregate.csv" "$replay_dir/temporal_aggregate.csv"
diff -u "$replay_dir/report/tables/temporal_queue.tex" "$replay_dir/temporal_queue.tex"
diff -u "$replay_dir/report/tables/failure_sensitivity.tex" "$replay_dir/failure_sensitivity.tex"
```

The script checks the saved development membership, window counts and all nine Table 8 AP values before emitting the aggregates. Its LaTeX outputs reproduce the rows for Table 9 and Table S31. To print Table 8's numeric rows, combine the replayed AP values and failure prevalences with the saved training counts:

```sh
python3 - "$replay_dir/temporal_aggregate.csv" "$replay_dir/baseline/$evidence/temporal_windows.csv" <<'PY'
import csv
import sys

with open(sys.argv[2], newline="") as metadata:
    training_sizes = {row["window"]: row["train_rows"] for row in csv.DictReader(metadata)
                      if row["candidate_id"] == "E02"}
with open(sys.argv[1], newline="") as aggregate:
    for row in csv.DictReader(aggregate):
        window, failures, units = row["window"], int(row["failures"]), int(row["units"])
        ap = [f"{float(row[model]):.4f}" for model in ("e02_ap", "e05_ap", "r03_ap")]
        print(window, training_sizes[window], f"{failures}/{units}", f"{failures / units:.4f}", *ap)
PY
```

The replay uses public development predictions and requires neither raw sensor files nor individual holdout scores.

## Verify the release

From the repository root, use Python 3.11 to check the frozen manifest and released aggregate:

```sh
python3.11 scripts/verify_public_release.py
```

For the development checks and existing tests, run these commands from the repository root. The download script fetches the public UCI files and checks them against `data/manifest.json`.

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

The [reproducibility guide](docs/REPRODUCIBILITY.md) covers the archived verifiers, regeneration of Figures S5–S6, and the original PDF builds. To build the revised PDFs, import the linked Overleaf ZIP and select XeLaTeX with `main.tex` for the full report or `main-only.tex` for the standalone article. Exact independent recomputation of holdout AP and ROC-AUC requires the authors' saved score archive. The public aggregate check uses the frozen point estimates.

## References

- ExtraTrees methodology. [Geurts, Ernst and Wehenkel (2006)](https://doi.org/10.1007/s10994-006-6226-1)
- Corrected inference for repeated cross-validation. [Nadeau and Bengio (2003)](https://doi.org/10.1023/A:1024068626366)
- Full bibliography and team contributions. [Main article](SECOM_Main_Article.pdf)

## Project history

The [original project release](https://github.com/BorDch/ida-final-project/releases/tag/v1.0.0) includes the [defense slides](docs/presentation/Team29_SECOM_Defense_FINAL.pdf) and [artifact index](docs/FINAL_ARTIFACTS.md).
