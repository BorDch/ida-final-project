# Final SECOM artifacts

Team 29 · Skoltech MA060845 · December 2026

## Report

The final statistical edition is by Boris Cherkassov, Igor Meleshin and Vladimir Grigoriants. The complete report contains 14 figures and 38 tables.

- [Complete report with Supplements A–H (28 pages)](report/final_statistical/SECOM_FINAL_COMPLETE.pdf)
- [Standalone main article (10 pages)](report/final_statistical/SECOM_FINAL_MAIN.pdf)
- [LaTeX project](report/final_statistical/), [bibliography](report/final_statistical/references.bib), [approved Overleaf bundle](report/final_statistical/Team29_SECOM_Final_Statistical_Overleaf.zip), and [Supplement H data and scripts](report/final_statistical/statistical_analysis/)

The [earlier holdout edition](report/article_v2/) is preserved with the frozen evaluation delivery as a historical record.

## Defense rehearsal

The deck is the rehearsal version. Slide styling and speaking assignments are open to author review.

- [Defense PDF](presentation/SECOM_DEFENSE.pdf), [editable Beamer source](presentation/secom_defense.tex), [vector figures](presentation/figures/), and [Overleaf bundle](presentation/SECOM_DEFENSE_OVERLEAF.zip)
- [Speaker notes and Russian summary](presentation/speaker_notes.md), [Igor solo script](presentation/solo_igor.md), [Q&A](presentation/qa.md), [evidence map](presentation/evidence_map.md), and [Igor handoff](presentation/IGOR_HANDOFF.md)

## Frozen evaluation

Frozen E02 achieved AP **0.2360** and ROC-AUC **0.7372** on 314 holdout units with 21 failures. The top-10% policy would have reviewed 32 units and found 8 failures. Uniform random selection would find 2.14 failures in expectation at that budget. The held-out sample supports retrospective prioritization on SECOM. Prospective factory performance remains untested.

- [Final evaluation summary](RESULTS_SUMMARY.md#one-time-holdout)
- [Frozen protocol](final_evaluation/FINAL_MODEL_FREEZE.md), [exact manifest](final_evaluation/frozen_e02.json), and [aggregate results](final_evaluation/holdout_aggregate.json)
- [Verification](final_evaluation/VERIFICATION.md), [checksums](final_evaluation/DELIVERY_SHA256.txt), [reproducibility guide](REPRODUCIBILITY.md), and [rubric coverage](final_evaluation/RUBRIC_COMPLIANCE.md)
