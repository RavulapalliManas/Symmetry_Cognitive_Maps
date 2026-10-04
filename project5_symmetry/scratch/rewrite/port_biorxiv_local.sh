#!/bin/bash
# Regenerate Report/biorxiv/main.tex from Report/elife/main_best.tex in THIS repo (the committed port script
# hard-codes the Crucial drive). Reproduces the two tweaks the committed port carries beyond the script's output:
# [t] placement on figure*/table* and \noindent at the abstract (checked 2026-10-04: these were the only diffs).
set -e
cd "$(dirname "$0")/../.."
R=$(pwd)
sed -e "s#/Volumes/Crucial X6/Thesis_work/project5_symmetry/Report/elife/main_best.tex#$R/Report/elife/main_best.tex#" \
    -e "s#/Volumes/Crucial X6/Thesis_work/project5_symmetry/Report/biorxiv/main.tex#$R/Report/biorxiv/main.tex#" \
    Report/biorxiv/port_from_elife.py > /tmp/port_local.py
python3 /tmp/port_local.py
python3 - "$R/Report/biorxiv/main.tex" <<'PY'
import sys, re
p = sys.argv[1]; s = open(p).read()
s = s.replace(r"\begin{figure*}" + "\n", r"\begin{figure*}[t]" + "\n").replace(r"\begin{table*}" + "\n", r"\begin{table*}[t]" + "\n")
s = s.replace("\\begin{abstract}\n", "\\begin{abstract}\n\\noindent\n", 1)
s = s.replace("\\begin{fullwidth}\n", "").replace("\\end{fullwidth}\n", "")      # eLife-only margin environment
s = s.replace("width=180mm]{figures/fig1_overview.pdf}", "width=\\textwidth]{figures/fig1_overview.pdf}")
open(p, "w").write(s)
PY
# copy every figure the ported main text includes (v5: all figures were regenerated with the new labels)
for f in $(grep -o "figures/[A-Za-z0-9_]*\.pdf" Report/biorxiv/main.tex | sort -u); do cp "Report/elife/$f" "Report/biorxiv/$f"; done
cp Report/elife/supplementary.pdf Report/biorxiv/supplementary.pdf   # same supplement for both versions
echo "ported; now: cd Report/biorxiv && latexmk -pdf main.tex (check the committed build engine first)"
