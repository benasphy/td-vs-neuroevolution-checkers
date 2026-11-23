#!/bin/zsh
# Build the arXiv PDF and the upload tarball.
#   zsh paper/arxiv/build.sh   ->  paper/arxiv/main.pdf, paper/arxiv/arxiv_upload.tar.gz
# arXiv does not run BibTeX reliably, so the tarball ships main.bbl.
set -e
cd "${0:A:h}"
mkdir -p figures
for f in fig_primary fig_learning fig_elo fig_depth; do cp ../figures/$f.pdf figures/; done
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex >/dev/null
grep -E "Warning|undefined" main.log | grep -v "Font shape" || true
rm -f arxiv_upload.tar.gz
COPYFILE_DISABLE=1 tar -czf arxiv_upload.tar.gz main.tex main.bbl refs.bib figures/*.pdf
# Check that the tarball compiles on its own, as arXiv will.
T=$(mktemp -d); tar -xzf arxiv_upload.tar.gz -C $T
(cd $T && pdflatex -interaction=nonstopmode main.tex >/dev/null && pdflatex -interaction=nonstopmode main.tex >/dev/null && echo "tarball compiles: $(grep -c '' main.log) log lines, $(pdfinfo main.pdf 2>/dev/null | grep Pages || echo ok)")
rm -rf $T
ls -lh main.pdf arxiv_upload.tar.gz
