#!/usr/bin/env python3
"""Batch 17 (2026-10-04 overnight): four-room replicate (C4R) replaces the four-room hedge.
Numbers re-read by me from ~/symm/results/checks/c4r/ (c4r_networks.csv, c4r_posthoc_vs_null.csv,
null_calib195/null_summary.csv), copied to Report/data/four_room_*.csv. Declared test INCONCLUSIVE (null below
0.25); comparison with matched no-room codes is post hoc and labelled so. Run from project5_symmetry/."""
import re, sys
from pathlib import Path
MS = "Report/elife/main_best.tex"
E = [
("R1", r"""Both exceed chance ($p = 0.008$ for both,
Wilcoxon, $n = 8$), and both decoders let one path supply training and test states. In the two-room maze
that excess disappears when whole paths are held out; we did not repeat that test in the four-room
maze.""", r"""Both exceed chance ($p = 0.008$ for both,
Wilcoxon, $n = 8$), but neither excess is room information. A replicate set of four-room networks
($n = 8$) reproduces both values ($0.260$ and $0.264$), and a code with no memory and no room
information, analysed on the same states, reads $0.247$ and $0.261$, so the nearest-neighbour value is a
property of that decoder. With whole paths held out, the room decodes at $0.238$, between that code
($0.228$) and a code that carries only the identity of each path ($0.244$); holding out paths moves this
analysis below chance even without room information (Methods). As in the two-room maze, the rooms share
one map apart from the first steps after entry, where the room decodes above the code with no memory in
every network ($0.273$ against $0.236$)."""),
("M1", r"""decoders of the main text, which let one path supply training and test states.""",
 r"""decoders of the main text, which let one path supply training and test states. A replicate of the
four-room maze ($8$ networks trained as in the main text on a new draw of trajectories;
\texttt{analysis/room\_decoding\_block4.py}, \texttt{four\_room\_replicate.csv}) was decoded the same way.
The declared test, held-out-path decoding within $0.25 \pm 0.01$, was inconclusive ($0.238$, every network
below $0.25$): over $32$ samples of paths, a code with no room information reads $0.235 \pm 0.015$ under
this analysis (\texttt{four\_room\_null\_calibration.csv}). We therefore compare the networks, post hoc,
with codes that carry no room information, analysed on the same states and folds
(\texttt{four\_room\_vs\_null.csv})."""),
]
def pat(o): return re.compile(r"\s+".join(re.escape(x) for x in o.split()))
t = Path(MS).read_text(); log = ["# Edit log, batch 17 (2026-10-04 overnight): four-room replicate. See docstring.\n"]
for eid, o, n in E:
    p = pat(o); k = len(p.findall(t))
    if k != 1: sys.exit(f"STOP: {eid} matched {k}")
    t = p.sub(lambda m: n, t, count=1); log += [f"## {eid}", "OLD:", "```", o, "```", "NEW:", "```", n, "```", ""]
Path(MS).write_text(t); Path("scratch/rewrite/EDIT_LOG_batch17.md").write_text("\n".join(log)); print("applied")
