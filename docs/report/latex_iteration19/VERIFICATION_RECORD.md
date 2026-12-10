# Read-only scientific verification

Verification used archived development artifacts and saved split metadata. The Iteration 18 sources, archived predictions and holdout were left intact. No model training or holdout scoring was performed.

| Check | Result |
|---|---|
| Corrected course PCA | The course verifier checked 30 fold records, 7,518 saved predictions and five fold dimension calculations. F12 control AP 0.1628 ± 0.0547. Kaiser 0.1268 ± 0.0221, Broken Stick 0.1262 ± 0.0341, eigenvalue condition 10 0.1219 ± 0.0241, PS05 elbow 0.0777 ± 0.0271 and cumulative variance 0.1485 ± 0.0467. All displayed training dimension ranges matched. |
| Imputation | Recomputed AP and ROC-AUC for all 40 classifier/workflow/fold records from exact hexadecimal predictions. Igor versus median mean AP was 0.1550 vs 0.1628 for F12 and 0.1978 vs 0.2223 for E02. The Igor verifier also checked row identity and paired differences. |
| Nested selection | Saved inner/outer partitions, 75 inner metrics and five selected outer folds passed the portable verifier. The selected counts are E03 three, E05 one and R03 one. Recomputed mean outer AP is 0.192648787434 with sample SD 0.030858293855. Pooled OOF AP is 0.148103533861. |
| Fixed outer diagnostic | The separate fixed E02/E05 fits are diagnostic. All ten reported AP values reproduced exactly with round-trip parsing. Fold-5 E02–E05 is +0.015821 and the paired mean is +0.015077 at displayed precision. |
| Review budgets | Ranking by score descending and row ID ascending, with a ceiling applied per fold, gave 65/128/253 reviewed and 14/21/37 failures. Mean fold precision was 0.2154/0.1646/0.1462 and mean fold recall 0.1713/0.2544/0.4456. |
| Chronological results | The portable verifier recomputed all nine window/classifier metrics. The three windows contain 3/126, 7/125 and 16/251 failures/rows. |
| Evidence and tests | Portable verifier checked 457 prior fingerprints and recorded zero holdout prediction rows. The course PCA and Igor verifiers passed. Eight focused tests passed. |

## Figure 4 parser correction

The experiment is `deep_fixed_outer_references_v1`, candidate E02, outer fold 5. The [saved scores](../../../portable_evidence/results/experiments/deep_validation_001/outer_reference_oof.csv) were written with 17 significant digits. The [archived AP](../../../portable_evidence/results/experiments/deep_validation_001/outer_reference_folds.csv) is 0.29964506472094043. Scikit-learn 1.9.1 reproduces that AP from the saved scores with Python float conversion or pandas round-trip parsing.

| Row | Label | Saved score | Default pandas 2.3.3 parse |
|---|---:|---:|---:|
| 1438 | 1 | 0.099650573586148955 | 0.0996505735861489 |
| 403 | 0 | 0.099650573586148927 | 0.0996505735861489 |

Both candidates use the same 250 unique rows in saved fold order, with 16 failures and labels aligned to the source. The default parser merges the two distinct scores into a tied threshold group. Precision at that recall step becomes 13/84 instead of 13/83. Default-parser AP is 0.29952852714205347, lower by 0.00011653757888696. Restoring the two scores alone recovers the archived AP. The renderer checks each recomputed AP against the archived value with an absolute error strictly below 1e-12. No reported estimate or qualitative conclusion changes.

Prediction CSVs used to rank decimal scores in the revision and portable audit use round-trip parsing. Hexadecimal score artifacts are decoded with `float.fromhex`.

## Build checks

The review PDF and the clean ZIP build both compile with pdfLaTeX and BibTeX. The bibliography resolves all 18 entries. The final log contains no overfull or underfull boxes, missing references or warnings. See the separate [full-page visual audit](VISUAL_AUDIT.md).
