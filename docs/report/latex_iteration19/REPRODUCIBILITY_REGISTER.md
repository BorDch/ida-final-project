# Supplementary reproducibility register

## Historical PCA conventions

The historical sample-eigenvalue Kaiser threshold sample eigenvalue > 1 overselected fold 1 by one PC (116 instead of 115); corrected AP was 0.1561 rather than 0.1803, and corrected mean AP 0.1268 rather than 0.1317. A historical singular-value condition retained about 197–201 PCs because `s_i ≥ s_1/10` corresponds to `r_i ≥ r_1/100`; it is distinct from the lecture eigenvalue condition. The historical plot and results remain archived under their original conventions.

## Archived evidence

Source and split fingerprints, fold identities, row-level scores and the portable historical evidence are indexed in [the v3 evidence map](../FIGURE_TABLE_EVIDENCE_MAP_v3.md). The imputation, corrected PCA and Igor review copies are stored separately. Five ignored local historical report or timing files were regenerated after the portable snapshot. Portable hashes and the saved predictions and metrics remain valid. The historical deep run lacked the planned resident-memory guard and per-fold checkpoint publication. The later virtual-address-space guard applies to future runs. The original Batch 001 calibrated linear-SVM candidate is excluded from central claims because its inner calibration crosses a preprocessing boundary. See the [historical integrity audit](../../integration/ITERATION_11B_ARTIFACT_INTEGRITY.md) and [defect register](../../audit/DEFECT_REGISTER.md).
