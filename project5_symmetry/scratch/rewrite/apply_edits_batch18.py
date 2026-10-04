#!/usr/bin/env python3
"""Batch 18 (2026-10-04 overnight): pass-through test. j6 networks trained with zero tint (d0p00, d0p43; n=12),
evaluated at test tint 2/255 (l6_diagnostics.py --eval-base weakbreak/d0p00 --eval-tint 2/255): block_logit 0.537,
path_logit 0.720; networks trained at 2/255 and tested at 2/255 (L6b j6 control, n=6): 0.538, 0.732 (MW p=0.44,
0.067); trained 0 tested 0: 0.504, 0.503. Source: Report/data/cue_passthrough.csv, context_arms.csv. CLAIM: the
cue-graded room signal is input-driven, not learned. Run from project5_symmetry/."""
import re, sys
from pathlib import Path
MS = "Report/elife/main_best.tex"
E = [
("D1", r"""Part of this signal follows the cue present at test time, so we cannot say how much of it the
networks learned and how much the cue writes directly into the hidden state. The model shows Spiers'
combination of repetition with a slight rate-based discrimination only in this weak form,""",
 r"""Almost all of this signal is the cue reaching the hidden state, not something the networks learned:
networks trained with no cue and tested with the cue at $2/255$ decode the room as well as networks
trained on it ($0.537$ against $0.538$, $n = 12$ and $6$; Mann--Whitney $p = 0.44$), and at $0.504$
without it. The model shows Spiers' combination of repetition with a slight rate-based discrimination
only in this weak, input-driven form,"""),
("D2", r"""a weak cue
adds a room signal of the rate-based kind.""", r"""a weak cue
adds a room signal of the rate-based kind, carried by the cue itself rather than learned."""),
("T1", r"""& partly, in a weak form \\[4pt]""", r"""& partly, input-driven \\[4pt]"""),
("I1", r"""only weakly, and only when a cue
distinguishes the rooms.""", r"""only weakly, only when a cue
distinguishes the rooms, and as a direct effect of the cue rather than a learned code."""),
("M1", r"""(\texttt{analysis/score\_j6.py}; \texttt{cue\_sweep\_replicate.csv}).""",
 r"""(\texttt{analysis/score\_j6.py}; \texttt{cue\_sweep\_replicate.csv}). To separate learned from
input-driven room information, networks trained with no cue were evaluated with the cue at $2/255$
(\texttt{analysis/l6\_diagnostics.py}; \texttt{cue\_passthrough.csv})."""),
]
def pat(o): return re.compile(r"\s+".join(re.escape(x) for x in o.split()))
t = Path(MS).read_text(); log = ["# Edit log, batch 18 (2026-10-04 overnight): pass-through test. See docstring.\n"]
for eid, o, n in E:
    p = pat(o); k = len(p.findall(t))
    if k != 1: sys.exit(f"STOP: {eid} matched {k}")
    t = p.sub(lambda m: n, t, count=1); log += [f"## {eid}", "OLD:", "```", o, "```", "NEW:", "```", n, "```", ""]
Path(MS).write_text(t); Path("scratch/rewrite/EDIT_LOG_batch18.md").write_text("\n".join(log)); print("applied")
