#!/usr/bin/env python3
"""Batch 11 (2026-10-04 overnight): front matter v4c (abstract + Introduction) from draft_v4_front.tex,
cold-read by two readers (coldread_draft_v4_{neuro,ml}.md) and revised. Title unchanged (user's decision).
Pre-edit snapshot: scratch/rewrite/main_best_pre_front_v4.tex. Also fixes the Results decoder description
(theorem section) left stale by batch 3. Run from project5_symmetry/."""
import re, sys, shutil
from pathlib import Path
MS = Path("Report/elife/main_best.tex")
t = MS.read_text()
shutil.copy(MS, "scratch/rewrite/main_best_pre_front_v4.tex")
draft = Path("scratch/rewrite/draft_v4_front.tex").read_text()
new = "\n".join(l for l in draft.splitlines() if not l.startswith("%")).strip() + "\n\n"
a, b = t.index("\\begin{abstract}"), t.index("\\section{Results}")
assert t.count("\\begin{abstract}") == 1 and t.count("\\section{Results}") == 1
old = t[a:b]
t = t[:a] + new + t[b:]
o2 = r"""holding out whole orbits
across cross-validation folds so the decoder must generalise a phase direction to positions it has
never seen."""
n2 = r"""holding out whole trajectories
and whole orbits from training (Methods), so the decoder must generalise a phase direction to positions
and paths it has never seen."""
pat = re.compile(r"\s+".join(re.escape(x) for x in o2.split()))
if len(pat.findall(t)) != 1: sys.exit("STOP: decoder line not matched once")
t = pat.sub(lambda m: n2, t, count=1)
MS.write_text(t)
Path("scratch/rewrite/EDIT_LOG_batch11.md").write_text(
    "# Edit log, batch 11 (2026-10-04 overnight)\n\n## B11-01 [CLAIM] abstract + Introduction replaced by draft v4c\nOLD (full text in scratch/rewrite/main_best_pre_front_v4.tex):\n```\n"
    + old + "```\nNEW:\n```\n" + new + "```\n\n## B11-02 [NUMBER] theorem-section decoder description\nOLD:\n```\n" + o2 + "\n```\nNEW:\n```\n" + n2 + "\n```\n")
print("applied")
