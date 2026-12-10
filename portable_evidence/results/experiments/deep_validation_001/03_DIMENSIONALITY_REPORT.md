# Gate 3 — PCA and linear dimensionality

Development-only descriptive median imputation, constant filtering and
standardization leave **474** of 590 sensors.
Numerical rank: **469**; near-zero covariance
eigenvalues (<1e-10): **5**. Descriptive
criteria: {'kaiser_gt_1': 113, 'broken_stick_above_count': 79, 'broken_stick_prefix': 79, 'condition_sigma_10': 202, 'condition_lambda_10': 54}. The spectrum and cumulative variance are
in `pca_spectrum.csv` and `pca_spectrum.png`.

Kaiser retains eigenvalues >1 on standardized features. Broken Stick compares
ordered variance shares to H-tail/p and stops at the first below-expectation
component; count-above is reported too. Condition Number 10 reports the
largest admissible dimension separately for sigma_1/sigma_k and
lambda_1/lambda_k; the latter is the square of the former.

| rule | dimension_mean | AP_mean | AP_sd |
| --- | --- | --- | --- |
| broken_stick_prefix | 78.0 | 0.1262 | 0.0341 |
| condition_lambda_10 | 53.0 | 0.1219 | 0.0241 |
| condition_sigma_10 | 199.0 | 0.142 | 0.0256 |
| fixed_10 | 10.0 | 0.1325 | 0.0639 |
| fixed_100 | 100.0 | 0.1301 | 0.0176 |
| fixed_25 | 25.0 | 0.1329 | 0.0121 |
| fixed_50 | 50.0 | 0.12 | 0.0247 |
| full | 472.8 | 0.1628 | 0.0547 |
| kaiser | 113.6 | 0.1317 | 0.031 |

All downstream imputation, scaling and dimension selection were fitted within
each training fold. Fold-specific dimensions are saved. Fixed 10/25/50/100 AP
reproduces the earlier Batch 001 values within rounding. No PCA rule in this
comparison exceeded the full-feature logistic control mean AP. Course notes
defining Broken Stick and Condition Number 10 were not present in the
repository, so these conventions are provisional until lecturer confirmation.
These are exploratory development folds previously used for screening.
