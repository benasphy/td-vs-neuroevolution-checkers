# arXiv submission checklist

Build: `zsh paper/arxiv/build.sh` writes `main.pdf` and `arxiv_upload.tar.gz`
(main.tex, main.bbl, refs.bib, 4 figure PDFs). The script checks that the
tarball compiles on its own with pdflatex, the way arXiv compiles it.

Already done: public repository (tags `prereg-main-v1`, `release-v2`), Zenodo
archive (DOI 10.5281/zenodo.24677404, in the paper), human study section.

## 1. Account

1. Register at https://arxiv.org/user/register. Use your Addis Ababa University
   e-mail if you have one. An institutional address makes endorsement easier
   (sometimes automatic) and is not shown on the paper.
2. Verify the e-mail.

## 2. Start the submission

https://arxiv.org/submit, then "Start a new submission".

- **License:** CC BY 4.0 (others may reuse with credit). Pick the arXiv
  non-exclusive license instead if a journal you plan to send it to requires
  that.
- **Archive and category:** Computer Science, primary **cs.NE** (Neural and
  Evolutionary Computing).
- **Endorsement:** if arXiv asks for one, it shows a code. Send it to someone
  who has several papers in cs.NE / cs.AI / cs.LG (for example a lecturer in
  your department) and ask them to endorse at https://arxiv.org/auth/endorse.
  The submission waits until they do.

## 3. Upload files

Upload `paper/arxiv/arxiv_upload.tar.gz` as one file. arXiv unpacks it and
compiles `main.tex`. Check the processed PDF it shows; it should be 20 pages
and match `main.pdf`.

## 4. Metadata

- **Title:** Temporal-Difference Learning versus Neuroevolution for Checkers
  Evaluation Functions: A Pre-specified Comparison at Equal Game Budget
- **Authors:** Biniam Daniel Nure
- **Abstract:** paste the text of `abstract.txt` (1,912 characters; the limit
  is 1,920).
- **Comments:** `20 pages, 5 figures, 12 tables. Code and data:
  https://github.com/benasphy/td-vs-neuroevolution-checkers,
  doi:10.5281/zenodo.24677404`
- **Cross-lists:** cs.LG, cs.AI
- **ACM class (optional):** I.2.6
- Leave Journal-ref and DOI empty (they are for a journal version later).

## 5. Preview and submit

Read the preview once, then submit. Submissions made before 14:00 US Eastern
(22:00 Addis Ababa time) on a weekday are announced that evening (around
04:00 the next morning, Addis time). You get an ID like `2612.xxxxx`.

## After it appears

- Add the arXiv link to the GitHub README and the Zenodo record (Edit, then
  "Related works": "is supplemented by" / "is documented by").
- For a later version (v2 on arXiv): change the paper, rebuild, then use
  "Replace" on your arXiv user page. Don't start a new submission.
