# Manuscript self-check

Journal target: *Animals* (MDPI). Files: `manuscript.tex`, `references.bib`, `manuscript.docx`, `figures/framework.png`, `front-matter.md`.

## What was read in `results/`

| File | What it actually contains | Used as a measurement? |
| --- | --- | --- |
| `results/metrics.md` | Accuracy column used as the manuscript accuracy | Yes. Table 1 copies the six rows. |
| `results/metrics.md` | Markdown rendering of the same placeholder table | No. |
| `results/accuracy_curves.json` | Epoch-wise accuracy lists written by the same placeholder generator | No. |
| `results/accuracy_curves.md` | Markdown rendering of those lists | No. |
| Image files other than the method schematic | Not in `results/` | Not added to the manuscript. |

There is no `/result` directory. The repository directory is `results/`.

## Word counts and structure

| Check | Result |
| --- | --- |
| Simple Summary separate from the abstract, lay language, no citations | Pass. 144 words. |
| Abstract at most 200 words | Pass. 159 words. |
| Keywords 3–10 | Pass. 7. |
| Section order: Introduction, Materials and Methods, Results, Discussion, Conclusions | Pass. |
| Back matter: author contributions, funding, ethics, informed consent, data availability, acknowledgments, conflicts, references | Pass. |
| Reported accuracy matches `results/metrics.md` | Pass. |
| Zenodo archive named in the abstract, methods and data statement | Pass. doi:10.5281/zenodo.13364663. |

## Tables

| ID | Caption role | Cited in the text | Numbers |
| --- | --- | --- | --- |
| Table 1 (`tab:models`) | Accuracy from `results/metrics.md` | Results and abstract | Six rows match `metrics.md`. Highest accuracy is Yaowu Wang, sam, 0.995. |
| Table 2 (`tab:ablation`) | Ablation contrasts versus the contents of `results/` | Results, second table paragraph | Status words only. No deltas. |

## Figures

| ID | File | Cited in the text | What it is |
| --- | --- | --- | --- |
| Figure 1 (`fig:framework`) | `figures/framework.png` | Section 2.2 and Results | Method schematic. The image contains no recognition rate. |

## Citations

Order of first appearance in `manuscript.tex`, matching the reference list:

| No. | Key | First role in the text |
| --- | --- | --- |
| 1 | andrew2021 | Introduction, ground-level coat identification |
| 2 | wang2025coat | Introduction, aerial coat-pattern study; also Discussion |
| 3 | wang2024zenodo | Introduction, archive; also ethics and data statement |
| 4 | wang2025scidata | Introduction, data article; also Discussion |
| 5 | deng2019 | Contribution list and Equation (1) |
| 6 | dosovitskiy2021 | Contribution list and transformer paragraph |
| 7 | he2016 | Contribution list and residual-network paragraph |
| 8 | redmon2016 | Contribution list and detector paragraph |
| 9 | kirillov2023 | Contribution list and mask paragraph |

`references.bib` uses the same nine keys. The `.tex` file also prints the MDPI-style reference list directly so it can be compiled without the MDPI class file. The official `mdpi.cls` is not stored in this repository.

## Items that are intentionally unfinished

- Corresponding-author email is not invented.
- Author-role confirmation is marked pending.
- Parameter counts, multiply–accumulates and latency are not in `results/metrics.md`, so they are not given values.
