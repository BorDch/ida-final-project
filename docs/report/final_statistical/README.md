# Failure Ranking from Incomplete Semiconductor Sensor Data: A SECOM Study

Team 29 • Boris Cherkassov, Igor Meleshin and Vladimir Grigoriants • Skoltech Intelligent Data Analysis

## Build the report

Upload the ZIP as an Overleaf project. Select **XeLaTeX** and choose the root document.

- `main.tex` builds the complete report with Supplements A–H.
- `main-only.tex` builds the standalone article including references.

Overleaf manages BibTeX. For a local installation with TeX Live, run `latexmk -xelatex main.tex` or `latexmk -xelatex main-only.tex`. The editions were built with XeLaTeX and BibTeX8. Page numbers are centered. Bold table values identify discussed comparisons, not statistical significance. The style uses TeX Gyre Termes where available, with TeX Gyre Termes X as a fallback. No shell escape, network data source, Python program, training run or restricted file is needed for the article. A local TeX installation must have the packages and TeX Gyre Termes fonts available.

## Editing

- `paper.tex` holds the shared article. The standalone switch controls the supplement and the links to it.
- `supplement.tex` includes `capacity.tex` for the fixed exploratory queue results.
- `secom.sty` defines typography, page furniture, captions and nonfloating table and figure helpers.
- `references.bib` contains the 19 cited entries, including two restricted course records.
- `tables/` holds 36 editable LaTeX row fragments. Two small protocol tables are inline. Values shown at reduced precision are display values. Preserve the source precision for differences and decisions.
- `figures/` holds fourteen ready-to-use vector PDFs. The separate figure-source archive regenerates the original twelve; `python statistical_analysis/plot.py` regenerates Figures S5 and S6 from the paired AP summaries and frozen counts. Keep the filenames stable when replacing outputs.

Each major comparison is kept on a common page with its interpretation. Recheck page breaks after changing prose or the TeX installation. The public research repository is [BorDch/ida-final-project](https://github.com/BorDch/ida-final-project).

SECOM observations are from [Michael McCann and Adrian Johnston, UCI, 2008](https://doi.org/10.24432/C54305), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The tables and plots contain project analyses and transformed summaries. The archive contains no private course notebooks, individual prediction records or experimental matrices. The retrospective statistical analysis is reproducible with `python statistical_analysis/calculate.py` using the saved paired AP summaries and frozen counts.
