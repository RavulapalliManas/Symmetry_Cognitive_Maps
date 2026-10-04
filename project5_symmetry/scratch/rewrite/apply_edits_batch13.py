#!/usr/bin/env python3
"""Batch 13 (2026-10-04 overnight): fixes from the independent audit of batches 3-7
(scratch/rewrite/AUDIT_batches3-7.md), each re-verified by me (session log, 2026-10-04):
 M1 cell-shuffle floor 0.26 -> 0.25 (sequenceness.csv, s2 full mean 0.253, n=10)
 T1 untraceable "synthetic code reads 0.498" removed
 T2 sequenceness has one horizon (no k column): the "step up between k=0 and k=1" claim is restricted to coverage
 F1 C4-arena decoded values 0.505 / 0.506 reported with their tests; decoder spread on exactly invariant codes
    0.477-0.507 (e1_mirror_c4.csv, e1 s2, e1_mirror_untrained.csv, delayed reconstruction)
 F2 delayed reconstruction "at chance" -> "within 0.006 of chance"
 F3 entry memory: "fades within three steps / at chance from the fourth step" overstated; network exceeds the
    memoryless floor by +0.044 (steps 3-9) and +0.016 (step 10 on), 8/8 each (room_entry_control.csv)
 F4 fixed point does not show the measured AUC interference (fp within AUC 0.996 vs measured 0.976)
 F5 R^2 from the original n=4 networks vs 0.248 from the replicate sweep: named
 F6 autoencoder 0.37x is raw; within one copy 0.38x
 F7 one-hot heading variant: encoding means vs single networks (0.023, 0.015)
 F9 phase persistence wording
 F10 orbit-held-out values outside Table 1 named (Methods ODI; Discussion tuning paragraph)
Same matching rules as before. Run from project5_symmetry/."""
import re, sys
from pathlib import Path
MS, SI = "Report/elife/main_best.tex", "Report/elife/supplementary.tex"
E = [
("M1T2", MS, r"""Replay appears with prediction.
Both the coverage of the arena (relative to a waking path of equal length) and the sequenceness of the
rollout (the rank correlation between principal-axis position and time, against time-shift and
cell-shuffle nulls) step up between $k=0$ and $k=1$, the same range as orbit-phase accuracy, and both
fall as the compass is weakened (Fig.~\ref{fig:function}b). Under \textit{full}, sequenceness reaches
$0.53$ (waking $0.56$; its own cell-shuffle floor $0.26$).""",
 r"""Replay appears with prediction.
The coverage of the arena by an offline trajectory, relative to a waking path of equal length, steps up
between $k=0$ and $k=1$, the same range as orbit-phase accuracy, and falls as the compass is weakened
(Fig.~\ref{fig:function}b). In the main networks the sequenceness of the rollout (the rank correlation
between principal-axis position and time, against time-shift and cell-shuffle nulls) reaches $0.53$
under \textit{full} (waking $0.56$; its own cell-shuffle floor $0.25$)."""),
("M1b", MS, r"""(\textit{full} $0.53$ against a floor of $0.26$)""", r"""(\textit{full} $0.53$ against a floor of $0.25$)"""),
("T1F9", MS, r"""(the phase is unchanged after $25$ steps with
probability $0.797$)""", r"""(the phase $25$ steps later equals the current phase
with probability $0.797$)"""),
("T1", MS, r"""The standardiser is fit on the training fold only, and a synthetic code built by hand to be
invariant to phase reads $0.498$. The excess above chance comes from trajectory identity.""",
 r"""The standardiser is fit on the training fold only. The excess above chance comes from trajectory
identity."""),
("F1", MS, r"""The half-turn fold is exact in both arenas.""",
 r"""The half-turn fold is exact in both arenas. Decoded values scatter slightly around chance even so: in
the $C_4$ arena the half-turn phase reads $0.505$ under \textit{axis} and $0.506$ under \textit{const}
(Table~\ref{tab:phase}), above $0.5$ by a one-sample test ($p = 0.047$ and $0.035$, $n = 8$) that does
not include the shared sample of trajectories, and on codes whose mirrored states are identical the
decoder reads between $0.477$ and $0.507$, depending on that sample (Methods)."""),
("F1m", MS, r"""A reading near
$0.5$ is therefore not, by itself, evidence that a fold is exact.""",
 r"""A reading near
$0.5$ is therefore not, by itself, evidence that a fold is exact. Nor is a small departure from $0.5$
evidence against it: on codes whose mirrored states are identical, the scheme reads between $0.477$ and
$0.507$ across trajectory samples (untrained networks, and trained \textit{axis} and \textit{const}
networks in both symmetric arenas; \texttt{e1\_mirror\_untrained.csv}, \texttt{e1\_mirror\_c4.csv})."""),
("F2", MS, r"""and all four encodings read at chance on orbit phase
($0.500$--$0.506$; Methods)""", r"""and all four encodings read within $0.006$ of chance on orbit
phase ($0.500$--$0.506$; Methods)"""),
("F3a", MS, r"""In the first three steps after the
agent enters a room, the room decodes at $0.645$ on held-out paths, with local position balanced
between the rooms, and from the fourth step on it decodes at chance. Away from the entry, the two
rooms share one map.""", r"""In the first three steps after the
agent enters a room, the room decodes at $0.645$ on held-out paths, with local position balanced
between the rooms. Over the next seven steps it decodes at $0.506$, against $0.462$ for a code with no
memory analysed the same way (Methods). Over all the time spent in the rooms it decodes at chance
($0.497$): the two rooms share one map, apart from a trace of the last entry."""),
("F3b", MS, r"""What survives the
perfectly identical limit is the memory of the last entry, which fades within three steps, and no rate
code grows from it as the cue strengthens.""", r"""What survives the
perfectly identical limit is a memory of the last entry, strongest in the first three steps, and no
rate code grows from it as the cue strengthens."""),
("F3c", MS, r"""A memoryless code
(local position only) run through the same pipeline gives $0.473$, $0.462$ and $0.461$, the floor of the
pipeline (\texttt{analysis/room\_dwell\_control.py}).""", r"""A memoryless code
(local position only) run through the same pipeline gives $0.473$, $0.462$ and $0.461$
(\texttt{analysis/room\_dwell\_control.py}). The pipeline therefore reads below $0.5$ on a code without
room information, and the network exceeds the memoryless code in every network after the entry bin too
($+0.044$ in steps $3$--$9$ and $+0.016$ from step $10$; Wilcoxon $p = 0.0078$ each): a small trace of the
last entry persists, measured against a floor that is itself biased."""),
("F3d", MS, r"""apart from a memory of the last room entry that
fades within three steps, they keep no trace of which translated room they are in""",
 r"""apart from a memory of the last room entry,
strongest in the first three steps, they keep no trace of which translated room they are in"""),
("F3e", MS, r"""whereas our networks keep one for about three steps.""",
 r"""whereas our networks keep one mainly in the first three steps after entry."""),
("F3f", MS, r"""the room is decoded for three steps after entry ($0.645$)""",
 r"""the room is decoded mainly in the first three steps after entry ($0.645$)"""),
("F4", MS, r"""It also shows the interference: at the fixed point, the goal's value in room A
under translation is $2.21$ when room B is learned and $4.23$ when it is masked.""",
 r"""At the fixed point, learning in room B under translation halves the goal's value in room A ($2.21$
against $4.23$ when room B is masked) but leaves within-room discrimination nearly intact (AUC $0.996$
against $0.997$); the fall measured after $1{,}000$ episodes (to $0.976$) is therefore not a property of
the fixed point."""),
("F5", MS, r"""(minimum $+0.535$ across the four
\textit{const} networks), and its four-way phase accuracy sits on the $C_4$ chance floor
($0.248$, Table~\ref{tab:c4}).""", r"""(minimum $+0.535$ across the four
\textit{const} networks of the original sweep), and its four-way phase accuracy sits on the $C_4$ chance
floor ($0.248$ in the replicate sweep, Table~\ref{tab:c4})."""),
("F6", MS, r"""takes offline coverage from $0.37\times$ waking under
the autoencoder to full engagement under one step of prediction, and reconstruction, the only
objective tested here that removes the mechanism, removes both readouts at once.""",
 r"""takes offline coverage from at most $0.37\times$ waking under
the autoencoder ($0.38\times$ within one copy) to full engagement under one step of prediction, and
reconstructing the current view removes both readouts at once."""),
("F6b", MS, r"""and the autoencoder never leaves
$0.37\times$.""", r"""and the autoencoder never leaves
$0.37\times$ (raw coordinates)."""),
("F7", MS, r"""Passing
the heading as a one-hot code instead changes within-copy coverage by at most $0.010$ and copy
confidence by at most $0.007$.""", r"""Passing
the heading as a one-hot code instead changes the mean within-copy coverage of an encoding by at most
$0.010$ and its mean copy confidence by at most $0.007$ (single networks: $0.023$ and $0.015$)."""),
("F10a", MS, r"""phase decoding is $0.981$, $0.978$ and $0.984$ for $C_1$, $C_2$, $C_4$""",
 r"""phase decoding (orbit-held-out decoder, original networks) is $0.981$, $0.978$ and $0.984$ for
$C_1$, $C_2$, $C_4$"""),
("F10b", MS, r"""not fold (phase $0.971$); put the same compass in the $C_2$ arena and the tuning barely moves ($0.997$)
while the map collapses ($0.552$)""", r"""not fold (phase $0.971$, orbit-held-out decoder); put the same compass in the $C_2$ arena and the
tuning barely moves ($0.997$) while the map collapses ($0.552$)"""),
("F3g", SI, r"""keep a memory of the last room entry for about
three steps, and then the two rooms share one map (main text).""", r"""keep a memory of the last room entry,
strongest in the first three steps, and otherwise the two rooms share one map (main text)."""),
]
def pat(o): return re.compile(r"\s+".join(re.escape(x) for x in o.split()))
texts = {MS: Path(MS).read_text(), SI: Path(SI).read_text()}
log = ["# Edit log, batch 13 (2026-10-04 overnight): audit fixes. See docstring of apply_edits_batch13.py.\n"]
for eid, f, o, n in E:
    p = pat(o); k = len(p.findall(texts[f]))
    if k != 1: sys.exit(f"STOP: {eid} matched {k} in {f}; nothing written")
    texts[f] = p.sub(lambda m: n, texts[f], count=1)
    log += [f"## {eid} {Path(f).name}", "OLD:", "```", o, "```", "NEW:", "```", n, "```", ""]
for f, t in texts.items(): Path(f).write_text(t)
Path("scratch/rewrite/EDIT_LOG_batch13.md").write_text("\n".join(log)); print(f"applied {len(E)} edits")
