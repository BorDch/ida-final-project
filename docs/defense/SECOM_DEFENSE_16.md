# SECOM IDA defense: nine-slide production specification

**Defense:** 14 December 2026, 13:30. **Target speaking time:** 10 minutes 40 seconds, leaving time for questions. **Status:** review source, development evidence only. The reserved holdout has no reported result.

## Visual system

Use 16:9 slides, white background, dark navy headings, and one muted teal accent. Use a plain sans-serif font at about 34 pt for titles and at least 20 pt for main text. Keep source and protocol labels at 14–16 pt. Use no decorative photo, repeated cards, animation or tiny appendix table. Preserve the axes and labels of cited figures. Make tables editable when building the deck. Put one short protocol label beside every result, not only in speaker notes. The slide order below is the complete nine-slide deck; there is no separate cover.

## Slide 1 — Failure ranking in semiconductor process data (0:50)

**On slide:** “Can 590 sensor measurements help prioritize likely failures for inspection?” Source facts: 1,567 observations, 104 failures (6.64%). Three questions beneath: *ranking*, *operating decision*, *later data*. Label: **UCI source description; no model estimate**.

**Layout:** Large question at left; three short lines at right. No chart.

**Speaker notes:** “SECOM records pass or fail outcomes alongside anonymous process measurements. Only about one observation in fifteen failed. In this setting, ordinary accuracy can look good even when a model misses every failure. We ask whether a score moves failures toward the top of an inspection queue. We also ask what happens when that score becomes a yes-or-no decision, and whether results from shuffled validation resemble later observations. The sensor names do not give us enough information to explain a physical cause or prescribe a process change. Our objective is a transparent development study with explicit evaluation boundaries.”

**Source:** [UCI SECOM record](https://archive.ics.uci.edu/dataset/179/secom); [report §1](../report/latex_iteration19/SECOM_FINAL_REPORT.pdf).

**Likely question:** Why AP? **Answer:** Failure prevalence is low, and AP measures precision as failures are recovered across score cutoffs. ROC-AUC and operating counts are reported separately.

## Slide 2 — Dataset and missingness (1:05)

**On slide:** Development: **1,253 rows, 83 failures, 590 numeric sensors**. **33,868 missing cells (4.58%)**, 506 incomplete sensors, every development row missing at least one value. Use the [Igor EDA figure](../../evidence_16/igor/eda_missingness.png), cropped only around whitespace. Label: **saved development split; descriptive EDA**.

**Layout:** Four large counts above the two-panel figure. Keep month sample counts visible.

**Speaker notes:** “We kept original row IDs and the seed-42 stratified split. The 314 reserved rows were not used for modeling or these EDA figures. Although fewer than five percent of development sensor cells are missing overall, every development observation has at least one gap. Igor found 34 distinct missingness patterns among the 506 incomplete sensors. The figure shows that several sensor groups are absent together, and that their availability varies across months. July has only 47 development rows, so those monthly percentages are descriptive. The sensors are anonymous; co-missingness does not identify a machine fault or prove a missingness mechanism.”

**Source:** [data manifest](../../data/manifest.json); [Igor notebook](../../evidence_16/igor/notebook.ipynb), cells 20–22; [Figure 1](../report/latex_iteration19/SECOM_FINAL_REPORT.pdf).

**Likely question:** Is missingness informative? **Answer:** It may be, but these patterns alone do not distinguish MCAR, MAR or MNAR or identify a process cause.

## Slide 3 — Four evaluation roles (1:20)

**On slide:** Editable four-row table:

| Role | Partition and purpose |
|---|---|
| Exploratory CV | Five shuffled stratified development folds, seed 42; compare fixed models and preprocessing |
| Restricted nested CV | Five outer folds, seed 20260401; inner three-fold choice among five shortlisted workflows |
| Chronological validation | Earlier development rows train, later development windows validate |
| Reserved holdout | 314 rows; no score or metric in this defense |

Footer: **All learned preprocessing fits within each training fold. Fold SD is descriptive, not a confidence interval.**

**Speaker notes:** “These four rows answer different questions. The seed-42 folds supported the early screening and matched imputation and PCA experiments. We then assessed a restricted selection procedure: each outer training set ran an inner three-fold comparison and refit the chosen workflow before scoring its outer validation rows. Because the shortlist came from earlier exploration of the same development set, this outer estimate remains conditional on that earlier work. The chronological windows change training size and class prevalence along with time, so they are a sensitivity check. We have reserved the holdout for a single separately approved assessment. At each validation boundary, the imputer, filter, scaler and model learn only from training rows.”

**Source:** [saved split](../../data/splits/indices.json); [nested folds](../../portable_evidence/results/experiments/deep_validation_001/nested_folds.json); [protocol](../report/latex_iteration19/SECOM_FINAL_REPORT.pdf).

**Likely question:** Does nested CV remove all selection bias? **Answer:** No. It evaluates the restricted selector conditional on a shortlist formed after earlier development exploration.

## Slide 4 — Igor's missing-data method and matched AP (1:20)

**On slide:** One-line method: **exact training-fold donors → KNN5 for remaining sparse-sensor gaps → training-fold median for other gaps**. Show an editable compact table:

| Classifier | Median AP ± SD | Igor AP ± SD | Igor − median |
|---|---:|---:|---:|
| F12 logistic | 0.1628 ± 0.0547 | 0.1550 ± 0.0413 | −0.0078 |
| E02 ExtraTrees | 0.2223 ± 0.0321 | 0.1978 ± 0.0637 | −0.0245 |

Label: **matched seed-42 development CV; mean of five fold APs**. Footnote: “Igor's notebook and all five matrices verified. The separate SVM study is outside the primary comparison.”

**Speaker notes:** “Igor's original notebook is now available, so we can attribute this method to him. Within each training fold, a donor must match the target exactly on at least 100 shared readings. The method copies originally observed donor values in the same row. It marks a sensor sparse when more than half of its original training readings are missing, then uses scaled five-neighbor imputation for remaining sparse gaps. All other gaps use a fitted training median. We reproduced every supplied fold matrix and checked that observed readings stayed unchanged. Under fixed F12 and E02 models on identical folds, mean AP was lower than with median alone. E02's fifth fold improved, so we describe the observed comparison rather than a universal ranking. Igor’s remote SVM study has separate code and scores. Its results are outside the primary comparison.”

**Source:** [Igor audit](../integration/IGOR_NOTEBOOK_INTEGRATION_15.md); [exact comparison](../../evidence_16/igor/independent_verification.json).

**Likely question:** Could KNN reconstruct missing readings more accurately? **Answer:** Possibly. We did not measure true values for natural gaps. Reconstruction and failure ranking optimize different outcomes.

## Slide 5 — PCA criteria give different dimensions (1:10)

**On slide:** Editable small table with fixed F12 logistic, seed-42 development CV:

| Rule | PCs by training fold | Mean AP |
|---|---:|---:|
| No PCA | 468–474 features | 0.1628 |
| Kaiser | 112–115 | 0.1268 |
| Broken Stick | 76–79 | 0.1262 |
| Eigenvalue condition 10 | 51–55 | 0.1219 |
| PS05 elbow | 1 | 0.0777 |
| Cumulative >95% | 162–166 | 0.1485 |

Small annotation: **Descriptive full-development active features: 474; numerical rank: 469.** Label: **PCA fitted on training rows in each development fold**.

**Speaker notes:** “We implemented all five rules from the inspected lecture and PS05, using normalized eigenvalue shares and the course-specific elbow definition. The criteria select very different dimensions. The one-component elbow is a mechanical result of that rule on this spectrum, not evidence that the physical process has one factor. We fitted scaling and PCA afresh inside every training fold before applying the frozen F12 classifier. None of the five rules improved mean failure AP over the full-feature F12 control. The full-development spectrum is only descriptive; its dimension counts did not choose validation-fold models. We corrected an earlier Kaiser divisor mismatch before these reported numbers.”

**Source:** [course PCA fold results](../../evidence_13/pca_course/fold_results.csv); [dimension counts](../../evidence_13/pca_course/dimension_counts.csv); [report Table 3](../report/latex_iteration19/SECOM_FINAL_REPORT.pdf).

**Likely question:** Why does elbow select one PC? **Answer:** The written PS05 first-positive-second-difference rule crosses immediately on these spectra; this does not measure physical intrinsic dimension.

## Slide 6 — Exploratory classification screen (1:10)

**On slide:** Editable table, all **seed-42 exploratory development CV, mean fold AP ± sample SD**:

| Workflow | AP ± SD |
|---|---:|
| Prior dummy | 0.0662 ± 0.0020 |
| F12 logistic | 0.1628 ± 0.0547 |
| Random forest baseline | 0.1965 ± 0.0366 |
| E02 ExtraTrees | 0.2223 ± 0.0321 |
| E05 ExtraTrees | 0.2344 ± 0.0299 |

Footer: **50 of 59 Batch 002 configurations completed; screen maximum is an exploratory observation.**

**Speaker notes:** “The prior dummy anchors AP near the development failure prevalence. Several fixed classifiers ranked failures above that baseline on shuffled folds. E05 had the largest observed mean in Batch 002, but this came from a broad screen of 59 registered configurations, 50 of which completed. Selecting a maximum after examining the same 83 failures can make its apparent lead fragile. In the same seed-42 folds, E05 exceeded E02 by only 0.0121 mean AP, and the difference was positive in three of five folds. We therefore call E05 a screen leader, not the best workflow. The following slide shows what happened in a separate outer-fold diagnostic and a restricted selector.”

**Source:** [Batch 002 summary](../../portable_evidence/results/experiments/batch_002/summary_results.csv); [baseline summary](../../results/cv_summary.csv); [report Table 4](../report/latex_iteration19/SECOM_FINAL_REPORT.pdf).

**Likely question:** Was 0.0121 significant? **Answer:** We do not make a significance claim from five related folds after broad development screening.

## Slide 7 — Restricted nested selection was unstable (1:20)

**On slide:** Large line: **Outer choices: E05, R03, E03, E03, E03**. Beneath: **nested selector mean outer AP 0.1926 ± 0.0309; mean ROC-AUC 0.7141**. Separate smaller line: **fixed outer diagnostic, E02 AP 0.2228 vs E05 AP 0.2077; E02 higher in 5/5 folds**. Label top result: **restricted nested CV, seed-20260401 outer folds**. Label bottom result: **post-selection fixed-candidate diagnostic on the same outer folds**.

**Layout:** Two text bands separated by space, no merged bar chart. Keep protocol labels visibly adjacent to each number.

**Speaker notes:** “In each outer fold, three inner folds selected one of five shortlisted workflows. The selected family changed: E05 once, R03 once and E03 three times. The mean outer AP of that selection procedure was 0.1926; pooling its OOF scores gives a different AP, 0.1481, because scores come from separately fitted models. Later fixed candidate fits on the outer folds showed E02 above E05 in all five paired comparisons. That diagnostic reverses the small exploratory E05 lead, but it is not the nested-selected estimate and does not prove E02 is universally better. The shortlist was informed by the earlier screen, so the nested number is conditional.”

**Source:** [nested folds](../../portable_evidence/results/experiments/deep_validation_001/nested_folds.json); [outer fixed diagnostics](../../portable_evidence/results/experiments/deep_validation_001/outer_reference_folds.csv); [nested OOF](../../portable_evidence/results/experiments/deep_validation_001/nested_oof.csv).

**Likely question:** Why are pooled and mean fold AP different? **Answer:** AP is nonlinear, and pooling scores from different fitted models changes the global ranking and class mix.

## Slide 8 — Inspection decisions and later windows (1:20)

**On slide:** Three short lines across the top, labeled **nested outer OOF**: default threshold TP 0 / FP 0; fold-local top 10% reviews 128 of 1,253 and finds 21 of 83 failures; training-derived threshold finds 51 but gives 372 false alarms. Below, use the [chronological AP figure](../report/latex_iteration19/figures/chronological_ap.pdf) almost full width, with its axes and legend readable. Label it **earlier-to-later development windows, 3 / 7 / 16 failures**.

**Speaker notes:** “A ranked list and a binary decision answer different questions. The nested-selected scores yielded no positive calls at the default threshold, even though the scores had some ranking value. At an illustrative ten-percent review budget applied separately to each outer fold, the list found 21 of the 83 failures. A threshold selected from inner training predictions found 51, but produced 372 false alarms, and no factory cost or capacity has been agreed. The right chart changes the validation design: fixed models train on earlier development observations and score later windows. AP is lower in several windows, but there are only 3, 7 and 16 failures, with changing prevalence and training sizes. This is sensitivity to chronology, not proof of production drift.”

**Source:** [nested OOF](../../portable_evidence/results/experiments/deep_validation_001/nested_oof.csv); [chronological windows](../../portable_evidence/results/experiments/deep_validation_001/temporal_windows.csv); [report Table 5 and Figure 5](../report/latex_iteration19/SECOM_FINAL_REPORT.pdf).

**Likely question:** Who chose 10%? **Answer:** It is a prespecified illustrative budget in the research protocol, not a supplied plant capacity.

## Slide 9 — Conclusions and limits (1:05)

**On slide:** Three short findings: **Ranking contains signal on development folds.** **Model and imputation choices remain sensitive to validation design.** **No deployed workflow or threshold is confirmed.** Below: “Holdout reserved for one approved, frozen evaluation.” Label: **development study conclusion**.

**Speaker notes:** “Our evidence supports a limited conclusion: some saved development-fold scores ranked failures above the prevalence baseline, but the apparent leader changed with the evaluation design. Igor's verified preprocessing did not improve mean AP for the two fixed classifiers we tested. All five course PCA reductions lowered mean AP in the fixed logistic pipeline. A default threshold can miss every failure, while a more aggressive one creates many false alarms. The chronological windows are too small and confounded to establish production drift or future performance. We propose a simple E02 median ranking workflow for review, because it is fully documented, but the team must freeze an operating objective and approve a single holdout protocol before testing it.”

**Source:** [report conclusion](../report/latex_iteration19/SECOM_FINAL_REPORT.pdf); [proposed holdout protocol](../FINAL_WORKFLOW_AND_HOLDOUT_PROTOCOL_12.md).

**Likely question:** Why E02 if nested selection did not choose it? **Answer:** It is a simple, traceable proposal supported by fixed development diagnostics, not a proven winner. Approval and once-only holdout evaluation remain pending.

## Examiner question bank

1. **Did any validation features influence donor discovery?** No. The notebook computes correlations, exact matches, sparse masks and fitted imputers from each training fold. Validation rows are transformed using that state. All five archived matrices reproduced the code.
2. **Can the combined imputed CSV be used to train fold models?** No. Its rows came from different fold imputers. The matched experiment uses the NPZ training and validation matrices.
3. **Why is Igor's independent KNN result lower?** There is no “Igor independent KNN” result. The separate whole-matrix sklearn KNN5 reference belongs to our controlled comparison. Igor's complete donor and sparse KNN method has its own verified row in Table 2.
4. **Did the SVM stress experiment show a benefit?** Code and scores are now archived for the separate SVM study. The defense conclusions use the matched logistic and ExtraTrees comparison.
5. **Does a low AP in later windows show drift?** No. Failure prevalence, training history and small positive counts all change. We call it chronological sensitivity.
6. **Are five folds five independent experiments?** No. Their training sets overlap. We report sample SD descriptively and avoid a significance claim.
7. **Why is ROC-AUC sometimes higher while AP falls?** The metrics weight ranking errors differently under imbalance. We state both and use failure AP as the primary ranking endpoint.
8. **What exactly remains before using the holdout?** The team must approve the fixed workflow, metric list, inspection budget, tie rule and once-only protocol. The holdout has not been used for development decisions or scored.
