# Batch 002 artifact audit

Independent verification recomputed all fold AP, ROC-AUC, default-decision
metrics, top-k counts and rates from exact-round-trip OOF scores. It checked
data/split/protocol hashes, canonical experiment IDs, checksums, fold row IDs,
positive counts, OOF completeness, and absence of held-out IDs.

Statuses: {'planned': 6, 'completed': 47, 'failed': 0, 'skipped': 6}.
Problems: none.
The held-out set was not fitted or scored. Earlier result directories were not overwritten.
Run metadata retains warnings, software versions, thread settings, elapsed time,
and `test_evaluated=false`. This audit verifies saved artifacts and source paths;
it cannot prove behavior outside this repository.
