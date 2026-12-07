#!/bin/bash
# Build the paper. The eLife version (elife/main_best.tex) is the source of the eLife and
# historical bioRxiv builds. For the preprint, Report/biorxiv_updated/main.tex is edited directly
# (since 25 November 2026) and is the source; port_from_elife.py --working keeps it and
# regenerates only the supplement from elife/supplementary.tex.
#
#   ./compile_report.sh          # eLife (default)
#   ./compile_report.sh biorxiv  # historical bioRxiv port
#   ./compile_report.sh preprint # bioRxiv-template paper of 30 November 2026 (biorxiv_updated/)
#   ./compile_report.sh full     # current full preprint, supplement and combined PDF (biorxiv_full/)
#
# biorxiv_full/main.tex is a separate edition of elife/main_best.tex with its own preamble. No script
# generates it. Apply each text change to the two files.
#
# eLife needs XeLaTeX; the bioRxiv template needs pdfLaTeX.
set -e

# Join main.pdf and supplementary.pdf of the current folder into main_with_supplement.pdf.
combine_with_supplement() {
    python3 - <<'PYTHON'
from pypdf import PdfReader, PdfWriter
from pypdf.constants import PageLabelStyle

paper = PdfReader("main.pdf")
supplement = PdfReader("supplementary.pdf")
shared = paper.named_destinations.keys() & supplement.named_destinations.keys()
if shared:
    raise ValueError(f"Duplicate PDF destinations: {sorted(shared)}")

writer = PdfWriter()
writer.append(paper, outline_item="Manuscript")
writer.append(supplement, outline_item="Supplementary Information")
writer.set_page_label(0, len(paper.pages) - 1, style=PageLabelStyle.DECIMAL, start=1)
writer.set_page_label(len(paper.pages), len(writer.pages) - 1, style=PageLabelStyle.DECIMAL, prefix="S", start=1)
writer.add_metadata(paper.metadata)
writer.write(".combined.pdf")
PYTHON
    mv .combined.pdf main_with_supplement.pdf
}

case "${1:-elife}" in
  elife)
    cd project5_symmetry/Report/elife/
    xelatex -interaction=nonstopmode main_best.tex
    bibtex main_best
    xelatex -interaction=nonstopmode main_best.tex
    xelatex -interaction=nonstopmode main_best.tex
    ;;
  biorxiv)
    cd project5_symmetry/Report/biorxiv/
    pdflatex -interaction=nonstopmode main.tex
    bibtex main
    pdflatex -interaction=nonstopmode main.tex
    pdflatex -interaction=nonstopmode main.tex
    ;;
  preprint)
    python3 project5_symmetry/Report/biorxiv/port_from_elife.py --working
    cd project5_symmetry/Report/biorxiv_updated/
    latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex supplementary.tex
    combine_with_supplement
    ;;
  full)
    # main.tex and supplementary.tex read the .aux file of each other, so build two times.
    cd project5_symmetry/Report/biorxiv_full/
    latexmk -pdf -interaction=nonstopmode -halt-on-error supplementary.tex main.tex
    latexmk -g -pdf -interaction=nonstopmode -halt-on-error supplementary.tex main.tex
    # The two documents share link names (the citations), so combine_with_supplement stops on them.
    # Join the pages instead. The links of the main text stay. The links inside the supplement pages
    # of the combined PDF do not work; use supplementary.pdf for those.
    python3 - <<'PYTHON'
from pypdf import PdfReader, PdfWriter

writer = PdfWriter()
writer.append(PdfReader("main.pdf"))
for page in PdfReader("supplementary.pdf").pages:
    writer.add_page(page)
writer.write(".combined.pdf")
PYTHON
    mv .combined.pdf main_with_supplement.pdf
    ;;
  *)
    echo "usage: $0 [elife|biorxiv|preprint|full]" >&2
    exit 1
    ;;
esac
