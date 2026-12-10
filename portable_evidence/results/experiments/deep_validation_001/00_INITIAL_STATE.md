# Initial state

Branch: `feat/experiment-engine`. Original working tree contains prior untracked protocols, engines, plots, and experiment artifacts; no tracked changes or staging at start. The Iteration 04A checkpoint staging proposal was inspected; no files were staged or committed.

Data: all three original UCI raw-file SHA-256 hashes and saved split hash match `data/manifest.json`. Development: 1,253 rows/83 failures; sealed holdout: 314/21. All 415 Batch 002 artifact fingerprints match. Existing suite: 22 passed.

Baseline mean five-fold AP: dummy .0662, logistic .1628, random forest .1965, HGB .1871, single-sensor logistic .1823. Batch 001 calibrated SVM has inner-calibration preprocessing leakage and is excluded. Batch 002 audit found no critical issue. Prior exploration biases any new nested study on the same development data.

Packages: {"matplotlib": "3.11.2", "numpy": "2.4.6", "pandas": "2.3.3", "pytest": "9.2.0", "scikit-learn": "1.9.1", "scipy": "1.17.1"}

Plan: frozen five-workflow nested development CV; PCA criteria; fixed-budget ranking, training-only threshold and E05 sigmoid calibration; chronological development-only checks; optional repeated CV; independent saved-prediction audit.
