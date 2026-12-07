#!/bin/bash
# Build the paper. The eLife version (elife/main_best.tex) is the source of the eLife and
# historical bioRxiv builds. For the preprint, Report/biorxiv_updated/main.tex is edited directly
# (since 25 November 2026) and is the source; port_from_elife.py --working keeps it and
# regenerates only the supplement from elife/supplementary.tex.
#
#   ./compile_report.sh          # eLife (default)
#   ./compile_report.sh biorxiv  # historical bioRxiv port
#   ./compile_report.sh preprint # current bioRxiv paper, supplement and combined PDF
#
# eLife needs XeLaTeX; the bioRxiv template needs pdfLaTeX.
set -e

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
    ;;
  *)
    echo "usage: $0 [elife|biorxiv|preprint]" >&2
    exit 1
    ;;
esac
