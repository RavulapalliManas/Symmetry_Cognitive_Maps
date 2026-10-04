#!/usr/bin/env python3
"""Batch 5 (2026-10-04, branch close-paper): register section 3, item 7 / item 11 (replay section).

The paper's replay coverage and sequenceness decode RAW arena position with a ridge readout. A folded
code defeats that readout (for an R^2-invariant code the best linear estimate of x is (x + R^2 x)/2, the
arena centre), so raw replay measures understate folded networks. Decoded in the fundamental domain
(the paper's own replay_k*.csv, dom_cov) and with a within-copy classifier on the replicate networks
(L2), replay extent orders by heading bits, and the matched pair does not separate consistently.
Copy content of replay follows the fold.

Number sources: analysis/replay_coverage_stats.py -> scratch/rewrite/batch5_replay_numbers.txt;
L2 heading-variant comparison (hd vs raw) printed in this session from checks/L2L3/networks/l2_s2_*.csv
(coverage differs by <= 0.010, copy confidence by <= 0.007).
CLAIM CHANGES (approved 2026-10-04, register item 7 "if the claim compares encodings, it needs
correcting"): "folded maps replay less", "the order in which the code folds", "map and replay change
together under every manipulation", and the abstract's "one variable" sentence. Tagged CLAIM.
Same matching rules as batches 1-4. Run from project5_symmetry/.
"""
import re
import sys
from pathlib import Path

MS = "Report/elife/main_best.tex"

EDITS = [
("B5-01", "CLAIM",
 r"""and that
the same mechanism sets both the map and the network's capacity to replay.""",
 r"""and that
prediction, the objective that builds the map, also gives the network its capacity to replay."""),
("B5-02", "CLAIM",
 r"""Weakening the compass then degrades the map and the replay together, in the same order. The two are
therefore one variable, self-motion integration forced by prediction, read out in two ways, and this
is what makes the account unifying rather than a fact about one measurement.""",
 r"""Across head-direction encodings the two then come apart: the fold follows how the heading signal
transforms, and the extent of replay follows how much heading information it carries."""),

("B5-03", "CLAIM",
 r"""\subsection{Folded maps replay less: map and replay change together}

A predictive network can be run offline, driven by its own predicted observation, to generate
trajectories without moving through the arena \citep{levenstein2024}. Its offline behaviour tracks the
fold. Both the coverage of the arena (relative to a waking path of equal length) and the sequenceness
of the rollout (the rank correlation between principal-axis position and time, against time-shift and
cell-shuffle nulls) step up between $k=0$ and $k=1$, the same range as orbit-phase accuracy, and
both fall as the compass is weakened (Fig.~\ref{fig:function}b). Coverage at $k=1$ runs $1.30$, $0.80$,
$0.45$ and $0.31$ times waking under \textit{full}, \textit{parity}, \textit{axis} and \textit{const},
the order in which the code folds, and sequenceness falls from $0.53$ under \textit{full} (waking
$0.56$; its own cell-shuffle floor $0.26$) to $0.21$ under \textit{axis} (floor $0.17$), approaching
that floor without reaching it.""",
 r"""\subsection{Replay extent follows the amount of heading information, not the fold}

A predictive network can be run offline, driven by its own predicted observation, to generate
trajectories without moving through the arena \citep{levenstein2024}. Replay appears with prediction.
Both the coverage of the arena (relative to a waking path of equal length) and the sequenceness of the
rollout (the rank correlation between principal-axis position and time, against time-shift and
cell-shuffle nulls) step up between $k=0$ and $k=1$, the same range as orbit-phase accuracy, and both
fall as the compass is weakened (Fig.~\ref{fig:function}b). Under \textit{full}, sequenceness reaches
$0.53$ (waking $0.56$; its own cell-shuffle floor $0.26$)."""),

("B5-04", "CLAIM",
 r"""This is more than a shared horizon: the map and the replay change together under every manipulation applied here. The $k$-sweep that takes
the map from the observation-only bound to a resolved map (Table~\ref{tab:horizon}) is the identical
manipulation that takes offline coverage from $0.37\times$ waking under the autoencoder to full
engagement under one step of prediction, and the \textit{full}/\textit{parity}/\textit{axis}/%
\textit{const} order in which encodings fold the map is the order in which they lose the replay. We read this as one process, self-motion integration recruited by prediction, read out twice. The reading is untested: no manipulation here changes the map without also changing the replay. Reconstruction, the only objective tested here that removes the mechanism, removes both readouts at once.""",
 r"""Comparing encodings needs one correction to the measurement. Coverage and sequenceness are scored on
position decoded by a linear readout of the raw arena coordinate, and a folded code defeats that
readout: when $x$ and $R^2x$ share a state, the best linear estimate of position is their midpoint, the
arena centre, so the decoded replay of a folded network shrinks toward the centre whatever the network
does. In raw coordinates, coverage at $k=1$ runs $1.30$, $0.80$, $0.45$ and $0.31$ times waking under
\textit{full}, \textit{parity}, \textit{axis} and \textit{const}. Decoded in the fundamental domain,
which a folded code supports, and divided by the same waking reference, it runs $0.69$, $0.45$, $0.49$
and $0.37$. The encodings then order by the bits of heading they carry, and the matched pair, which
differs only in the fold, does not separate consistently: \textit{parity} against \textit{axis} gives
$p = 0.31$ at $k=1$ and $p = 0.59$ at $k=3$, and at $k=5$ \textit{parity} is higher ($0.47$ against
$0.42$, $p = 0.041$; $n = 6$ per cell). The replicate networks give the same ordering with a classifier
over within-copy cells, scored on held-out paths (Methods): offline coverage within one copy is $0.836$
of waking under \textit{full}, $0.248$ under \textit{parity}, $0.300$ under \textit{axis} and $0.189$
under \textit{const} ($n = 10$ each), and here the folded \textit{axis} code covers more of the copy
than the unfolded \textit{parity} code ($p = 7.6\times10^{-5}$). Sequenceness shares the
raw-coordinate readout, so we do not compare it across encodings.

What the fold sets is the content of replay. Offline, an unfolded network commits to one copy of the
arena (copy confidence $0.491$ under \textit{full} and $0.472$ under \textit{parity}, on a scale whose
maximum is $0.5$), and a folded network does not ($0.131$ under \textit{axis} and $0.095$ under
\textit{const}; \textit{parity} against \textit{axis}, $p = 1.1\times10^{-5}$). A folded network
replays on the quotient: it rehearses where it is within a copy as far as its heading signal allows,
and not which copy it is in.

Prediction therefore recruits the map and the replay at the same horizon, and the compass then shapes
them differently. The $k$-sweep that takes the map from the observation-only bound to a resolved map
(Table~\ref{tab:horizon}) is the manipulation that takes offline coverage from $0.37\times$ waking under
the autoencoder to full engagement under one step of prediction, and reconstruction, the only
objective tested here that removes the mechanism, removes both readouts at once. Across encodings at a
fixed horizon the two separate: the fold follows how the heading signal transforms, and the extent of
replay follows how much heading information it carries. Orbit-phase decoding and mixed selectivity
split along the same line (Section~\ref{sec:fingerprints})."""),

("B5-05", "NUMBER",
 r"""\subsection{Two causes leave two fingerprints, and no cell type carries the fold}""",
 r"""\subsection{Two causes leave two fingerprints, and no cell type carries the fold}
\label{sec:fingerprints}"""),

("B5-06", "CLAIM",
 r"""offline trajectory as a fraction of a wake path of equal length (dashed line, wake). Both step
up at $k = 1$ and are ordered by how much of the compass the encoding keeps; points are mean
$\pm$ s.e.m., $n = 6$.""",
 r"""offline trajectory as a fraction of a wake path of equal length (dashed line, wake). Both step
up at $k = 1$ and are ordered by how much of the compass the encoding keeps. Position is decoded in
raw arena coordinates, which a folded code does not support, so the panel understates replay under
\textit{axis} and \textit{const} (text); points are mean $\pm$ s.e.m., $n = 6$."""),

("B5-07", "CLAIM",
 r"""coverage falls monotonically as the compass
is ablated ($1.30 \to 0.80 \to 0.45 \to 0.31 \times$ wake)""",
 r"""coverage within one copy of the arena falls with the
heading information the encoding keeps ($0.69$, $0.45$--$0.49$ and $0.37\times$ wake at $k=1$ for two,
one and zero bits)"""),

("B5-08", "FIX",
 r"""\paragraph{Compartment mazes.}""",
 r"""\paragraph{Offline replay.} Offline rollouts follow \citet{levenstein2024}: the network is driven by
its own predicted observation and a random-walk action sequence (\texttt{run\_replay.py}). Coverage and
sequenceness decode position with a ridge readout fit on waking states, in raw arena coordinates and,
separately, in the fundamental domain; coverage is the number of distinct cells a rollout visits over
the number a waking path of equal length visits. These rollouts pass the heading to every network as a
one-hot code, including networks trained on an encoded heading. The replicate analysis
(\texttt{analysis/l2l3\_replay\_theta.py}) passes the heading through each network's own encoding,
decodes the within-copy cell with a multinomial classifier and the copy with a binary classifier, both
fit on waking states of training paths, and divides the within-copy coverage of offline rollouts by
that of held-out waking paths; copy confidence is the mean $|p - 0.5|$ of the copy classifier. Passing
the heading as a one-hot code instead changes within-copy coverage by at most $0.010$ and copy
confidence by at most $0.007$.

\paragraph{Compartment mazes.}"""),
]


def pattern(old):
    return re.compile(r"\s+".join(re.escape(tok) for tok in old.split()))


def main():
    t = Path(MS).read_text()
    log = ["# Edit log, batch 5 (2026-10-04, branch close-paper)\n",
           "Register section 3, items 7 and 11: the replay section. Numbers: see apply_edits_batch5.py docstring.",
           "Tags: NUMBER = value or label, same claim; CLAIM = claim changes (approved 2026-10-04);",
           "FIX = undisclosed method detail.\n"]
    for eid, tag, old, new in EDITS:
        pat = pattern(old)
        n = len(pat.findall(t))
        if n != 1:
            sys.exit(f"STOP: edit {eid} matched {n} times; nothing written")
        t = pat.sub(lambda m: new, t, count=1)
        log += [f"## {eid} [{tag}]", "OLD:", "```", old, "```", "NEW:", "```", new, "```", ""]
    Path(MS).write_text(t)
    Path("scratch/rewrite/EDIT_LOG_batch5.md").write_text("\n".join(log))
    print(f"applied {len(EDITS)} edits; log: scratch/rewrite/EDIT_LOG_batch5.md")


if __name__ == "__main__":
    main()
