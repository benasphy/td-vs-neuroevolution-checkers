# arXiv submission checklist

Build: `zsh paper/arxiv/build.sh` writes `main.pdf` and `arxiv_upload.tar.gz`
(main.tex, main.bbl, refs.bib, 4 figure PDFs). The script checks that the
tarball compiles on its own with pdflatex, the way arXiv compiles it.

## Before uploading (must do)

1. **Make the code public.** The paper links to
   https://github.com/benasphy/Checkers_Using_NEAT (tag `release-v1`). Push the
   `best` branch and the tags `prereg-main-v1` and `release-v1`, and make the
   repository public. Otherwise the link and the preregistration claim cannot
   be checked.
2. **Zenodo (optional for v1, recommended).** Upload `runs/release/release-v1/`,
   then put the DOI in `main.tex` (`\def\zenododoi{10.5281/zenodo.NNNN}`) and
   rebuild. With the macro empty, the sentence about the archive is left out.
3. **Read the PDF once yourself**, including the Acknowledgements (AI-use
   statement). Edit anything you do not agree with.

## Submission form

- **Title:** Temporal-Difference Learning versus Neuroevolution for Checkers
  Evaluation Functions: A Preregistered Comparison at Equal Game Budget
- **Authors:** Biniam Daniel Nure
- **Abstract:** paste `abstract.txt` (1,636 characters; the limit is 1,920).
- **Primary category:** cs.NE (Neural and Evolutionary Computing).
  Cross-list: cs.LG, cs.AI.
- **Comments:** `12 pages, 4 figures. Code and data: https://github.com/benasphy/Checkers_Using_NEAT`
- **License:** CC BY 4.0 (recommended: lets others reuse the paper with
  credit), or the arXiv non-exclusive license if you plan a journal that
  requires it.
- **MSC/ACM class:** optional; ACM class I.2.6 (Learning).

## Endorsement

First-time submitters to cs.NE usually need an endorsement. arXiv shows an
endorsement code when you start the submission; send it to someone who has
published several cs.NE / cs.AI / cs.LG papers on arXiv and ask them to
endorse you at https://arxiv.org/auth/endorse.

## Later versions

v2: add the human study table (Section 5) from
`python3 experiments/human_summary.py`, the Zenodo DOI, and update
"Limitations" (human games).
