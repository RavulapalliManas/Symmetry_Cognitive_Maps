# Layout fix 2026-10-04

Table tab:bio overflowed its page by 435pt (rows cut off, placed on the last page). A longtable version
hung XeLaTeX (lineno/elife class), so it was reverted. Fix: split after the fifth row into tab:bio and
tab:bio2 (caption 'continued from Table tab:bio'); the citing sentence now names both tables. No cell
text changed. Pre-edit copy: /tmp/main_best_pre_lt.tex.
Both halves use [tp] placement so they can sit on float pages near the citation.
