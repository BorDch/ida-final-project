# Warnings and deviations

- No fit failed or scientific integrity check failed.
- scikit-learn 1.9.1 emits a FutureWarning for the serialized logistic `penalty` argument. It was preserved to maintain exact candidate identity.
- The protocol specified a 4-GiB resident-memory guard, but the runner did not implement it. The nested study completed within 45 minutes; memory remained unmeasured.
- The original nested run saved inner AP and fold IDs but not inner OOF scores. A separate deterministic refit saved all inner scores and independently reproduced all 75 AP values and all five thresholds.
- Course-specific Broken Stick and Condition Number 10 lecture definitions were unavailable; explicit conventions are provisional.
