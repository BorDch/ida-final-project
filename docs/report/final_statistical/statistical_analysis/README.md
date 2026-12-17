# Statistical assessment

Run `python calculate.py` with SciPy installed. The 25 matched AP pairs are extracted at full archived precision from the development evidence (Batch 002 fold results, fixed outer reference folds, and stability folds for seeds 11, 23, 37). The original stored validation predictions were independently checked: row identifiers and labels agree between the two configurations, and all 50 AP values reproduce exactly. Holdout counts are the frozen aggregate values. This retrospective analysis does not train, predict, tune, or rescore any model. See Supplement H for assumptions and interpretation.

## Figures

From the report root, run `python statistical_analysis/plot.py` with Matplotlib, NumPy and SciPy installed. The script reads the same paired AP summaries as `calculate.py` and uses the fixed holdout counts from Table 6. It generates `figures/stat_intervals.pdf` and `figures/stat_random_yield.pdf`. The second panel of the random-review figure displays exact survival probabilities on a log scale, not point probabilities or simulated outcomes.
