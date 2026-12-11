# Igor handoff

## Review and rehearse

Use [the final deck](SECOM_DEFENSE.pdf) for rehearsal and [the Beamer source](secom_defense.tex) for edits. The supplied [starter source](starter/SECOM_Beamer_Starter.tex) shows the design foundation. The final deck has 12 main slides and six lettered backups. Start questions after slide 12.

- **Dec 12.** Review the science and confirm the owner of each slide. Run the full talk once with a visible stopwatch and practice the cue after slide 5.
- **Dec 13.** Check projection readability, run the five-minute Q&A and rehearse the solo option or approved live setup.
- **Dec 14.** Use the locally saved PDF. The final report deadline remains December 20.

The provisional split gives Igor slides 1–5 (5:15) and Boris slides 6–12 (8:55). If we want a closer split, Igor can also present PCA on slide 6 (6:30 and 7:40). [Shared timing and notes](speaker_notes.md) · [Igor solo script](solo_igor.md) · [Comprehensive Q&A](qa.md)

## Decisions for the meeting

1. Is Boris's live remote attendance approved? If the decision is still pending, rehearse the solo delivery.
2. Which slide ownership feels natural in a timed run?
3. Does the donor-assisted wording match Igor's intended attribution, including the scope of the separate SVM checks?
4. Is the mint accent clear on the room projector, and do we want to adjust it jointly after rehearsal?

There is no embedded audio or video. The PDF and solo script work offline.

## Edit and build

Palette definitions are at the top of `secom_defense.tex`. The mint accent applies to the slide chrome and diagrams. Archived plots retain their verified series colors. The Beamer source holds the frame text, templates and footer. The nearby `defense_values.tex` holds aggregate numbers read from the evidence. The archived vector PDFs are in `figures/`. Update the notes and [evidence map](evidence_map.md) alongside any scientific wording edit.

For a local build, run `latexmk -pdf -interaction=nonstopmode -halt-on-error secom_defense.tex` in this directory. On Overleaf, upload `SECOM_DEFENSE_OVERLEAF.zip`, use pdfLaTeX and select `secom_defense.tex`.

## Review branch and PR

### Canonical main-branch paths

| Artifact | Path from repository root |
|---|---|
| Defense PDF | [docs/presentation/SECOM_DEFENSE.pdf](SECOM_DEFENSE.pdf) |
| Beamer source and values | [docs/presentation/secom_defense.tex](secom_defense.tex), [docs/presentation/defense_values.tex](defense_values.tex) |
| Defense figures | [docs/presentation/figures/](figures/) |
| Complete and main-only report PDFs | [docs/report/article_v2/SECOM_HOLDOUT_COMPLETE.pdf](../report/article_v2/SECOM_HOLDOUT_COMPLETE.pdf), [docs/report/article_v2/SECOM_HOLDOUT_MAIN.pdf](../report/article_v2/SECOM_HOLDOUT_MAIN.pdf) |
| Report LaTeX | [docs/report/article_v2/main.tex](../report/article_v2/main.tex), [docs/report/article_v2/main-paper.tex](../report/article_v2/main-paper.tex) |

The slide figures are approved vector copies from `docs/report/article_v2/figures/`. The development renderer is `docs/report/article_v2/render_figures.py`. It reads archived experiment data and the original fingerprinted UCI data with the dependencies pinned in `pyproject.toml`. The holdout renderer is `docs/report/article_v2/render_holdout.py`. It uses the frozen aggregate and the existing local private curve archive. The shipped vector figures suffice to build both the deck and report.

After fetching the current main branch, create a separate review branch from `origin/main` in a clean checkout or a new worktree. Leave the dirty research checkout available as it is. Stage changed presentation files by exact path, rebuild the PDF and ZIP together, check the staged file list and diff, then open a PR to `main` for the other author. Raw holdout scores, curve data, caches and local build outputs stay outside the staged selection. The palette, speaking split and wording await Igor's review.
