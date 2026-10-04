#!/usr/bin/env python3
"""Batch 8 (2026-10-04 overnight): two new SI sections.
  "Other architectures" (L1): numbers from ~/symm/results/checks/L1/l1_networks.csv and l1_layers.csv,
      re-computed by me 2026-10-04 (ledger); predictions PREDICTIONS_20261003T175327Z.txt.
  "Slow units and the persistence of the room code" (L5): numbers from
      ~/symm/results/checks/L5/L5_room_networks.csv, re-computed by me 2026-10-04 (paired Wilcoxon, exact);
      predictions PREDICTIONS_20261003T180524Z.txt; Keinath et al. 2020 quotes verified verbatim
      (LIT_CHECK_novelty.md; Report/CITATION_PROVENANCE.md).
NEW CLAIMS (SI placement by default, reversible). Same matching rules as batches 1-7.
Run from project5_symmetry/.
"""
import re
import sys
from pathlib import Path

SI = "Report/elife/supplementary.tex"

L1 = r"""\clearpage
\section{Other architectures: the fold is general, separating partners is not}
\label{si:arch}

The fold under the axis bit or with no heading follows from the inputs: a trajectory and its half-turn
image present identical inputs, so any deterministic network driven from the same starting state passes
through identical states. Whether a network separates partners when its inputs allow it is a different
question. We trained three other predictors in the $C_2$ arena with the four head-direction signals of
the main text: a GRU and an LSTM with $500$ units, and a causal transformer ($4$ layers, $4$ heads,
width $256$) that sees a strict window of the last $64$ steps. All three predict the next view from the
current view and the movement signals, which is next-step prediction rather than the five-step rollout
of the main networks, and start from a zero state. Five networks were trained per architecture and
signal for $30{,}000$ steps, keeping the weights of lowest validation loss; two untrained networks per
cell give the starting point. The predictions were written before training: under the axis bit and
with no heading every network folds; under the full heading and the flipped bit every network separates
partners (phase accuracy above $0.9$ and goal value carried into the half-turn copy below $0.1$). Phase
accuracy uses the decoder of the main text, with trajectories and orbits held out
(Table~\ref{tabS:arch}; \texttt{checks/L1/l1\_networks.csv}).

\begin{table}[h!]
\centering
\small
\caption{Orbit-phase accuracy and goal value carried into the half-turn copy for three other predictors
in the $C_2$ arena (chance $0.5$; carried value $1$ in full, $0$ kept). Trained: mean [min, max], $n = 5$
networks; untrained: mean, $n = 2$. Main networks (pRNN, $n = 10$) for comparison.}
\label{tabS:arch}
\begin{tabular}{llccc}
\toprule
predictor & signal & phase, trained & carried, trained & phase, untrained \\
\midrule
GRU         & full   & 0.957 [0.952, 0.964] & 0.030 & 0.672 \\
GRU         & flipped bit & 0.869 [0.847, 0.925] & 0.115 & 0.630 \\
GRU         & axis bit    & 0.503 [0.496, 0.519] & 1.034 & 0.495 \\
GRU         & none   & 0.498 [0.481, 0.508] & 1.034 & 0.494 \\
LSTM        & full   & 0.966 [0.960, 0.972] & 0.013 & 0.698 \\
LSTM        & flipped bit & 0.905 [0.871, 0.945] & 0.084 & 0.646 \\
LSTM        & axis bit    & 0.499 [0.495, 0.504] & 1.006 & 0.498 \\
LSTM        & none   & 0.500 [0.499, 0.501] & 1.030 & 0.495 \\
transformer & full   & 0.492 [0.490, 0.493] & 1.004 & 0.774 \\
transformer & flipped bit & 0.514 [0.507, 0.522] & 0.954 & 0.679 \\
transformer & axis bit    & 0.489 [0.484, 0.492] & 1.013 & 0.484 \\
transformer & none   & 0.487 [0.477, 0.496] & 1.020 & 0.490 \\
pRNN        & full / flipped / axis / none & 0.967 / 0.952 / 0.501 / 0.502 & 0.001 / $-0.002$ / 1.015 / 1.018 & --- \\
\bottomrule
\end{tabular}
\end{table}

The fold held everywhere. Mirrored trajectories gave identical states in all $42$ networks under the
axis bit and with no heading, trained and untrained, and every trained network sat at chance. Separating
partners did not hold everywhere: the prediction failed in $17$ of $30$ networks. The GRU and the LSTM
separate partners under the full heading ($0.957$ and $0.966$) and, less strongly than the main networks
($0.952$), under the flipped bit ($0.869$ and $0.905$); $4$ of $5$ GRU and $3$ of $5$ LSTM networks fell
below the declared bar under the flipped bit. The matched pair still separates completely in both
(every flipped-bit network above every axis-bit network; Mann--Whitney $p = 0.0079$, $n = 5$ each). The
transformer separates nothing, even under the full heading ($0.492$), and carries a goal into the
half-turn copy under every signal ($0.954$--$1.020$). Untrained, it reads $0.774$ under the full
heading, so training removes the partner information. Next-step prediction can be solved from features
the half-turn leaves unchanged, such as the turn the agent makes, together with views retrieved from the
context window; we infer that the transformer takes this route, but we did not test it. In an
exploratory analysis made after the data, its residual stream read $0.492$--$0.516$ after every block
under the full heading ($n = 5$).

Two limits apply. The objective differs from that of the main networks, so these runs do not show
whether the five-step rollout explains the main networks' stronger result under the flipped bit; a GRU
trained with that rollout tests this. And the GRU and LSTM under the full heading had not converged:
their validation loss still fell by $26\%$ and $25\%$ over the last quarter of training.
"""

L5 = r"""\clearpage
\section{Slow units and the persistence of the room code}
\label{si:slow}

In the translation two-room maze the trained networks keep a memory of the last room entry for about
three steps, and then the two rooms share one map (main text). Mice keep a code for the most recent
entryway of a compartment for longer: in CA1 and CA3, ``reliable remapping was observed when including
only data recorded at least 5\,s since entering the compartment'' (Keinath et al., 2020). We asked
whether a minimal change, a fraction of units with a long time constant, lets a predictive network keep
an entry code without escaping the fold. In $20\%$ of units the state is a leaky average,
$h_t = (1-\alpha)h_{t-1} + \alpha f_t$ with $\alpha = 1/50$, where $f_t$ is the standard update; all other
units keep $\alpha = 1$, which reproduces the standard cell exactly. Slow and control networks were
paired (identical initial weights, $8$ seeds per maze) and trained for $80{,}000$ steps
(\texttt{experiments/run\_l5\_slow\_context.py}). The predictions were written before training. The
time constant is an operating point, not a fit: steps are not calibrated to seconds in this model. Room
decoding holds out whole paths, by steps since entry (\texttt{checks/L5/L5\_room\_networks.csv};
Table~\ref{tabS:slow}).

\begin{table}[h!]
\centering
\small
\caption{Room decoding with whole paths held out, by steps since entering the room (chance $0.5$), for
paired control and slow-unit networks ($n = 8$ each). Difference: slow minus control, with the number of
seeds in which it is positive and an exact Wilcoxon test.}
\label{tabS:slow}
\begin{tabular}{llccc}
\toprule
maze & readout & control & slow units & difference \\
\midrule
translation & steps $0$--$2$  & 0.643 & 0.638 & $-0.004$ ($5/8$, $p = 1$) \\
translation & steps $3$--$9$  & 0.526 & 0.636 & $+0.110$ ($8/8$, $p = 0.0078$) \\
translation & step $10$ on    & 0.488 & 0.567 & $+0.078$ ($8/8$, $p = 0.0078$) \\
translation & paths and cells held out & 0.501 & 0.560 & $+0.059$ ($8/8$, $p = 0.0078$) \\
rotation    & steps $0$--$2$  & 0.849 & 0.785 & $-0.065$ ($0/8$, $p = 0.0078$) \\
rotation    & step $10$ on    & 1.000 & 1.000 & $+0.000$ ($3/8$, $p = 0.84$) \\
\bottomrule
\end{tabular}
\end{table}

Slow units make the room code persist. In the translation maze, room decoding from step $10$ on rises
from $0.488$ to $0.567$, higher in every seed, and the gain is learned: untrained networks show none
($0.497$ and $0.506$). The fold does not break. The declared bar for escaping it, decoding of at least
$0.60$ from step $10$ on, is missed, and field repetition is unchanged ($0.998$ and $0.997$). The added
memory has a cost. In the rotation maze, the room decodes less well in the first three steps after
entry ($0.785$ against $0.849$, lower in every seed); we infer that the slow units carry the previous
room into the next one, but we did not test it. Two declared predictions failed: that the cost at entry
would stay within $0.02$, and that untrained slow networks would already hold the room. The time-in-room
bins are not balanced by local cell; in the standard networks, balancing them changes the entry bin
from $0.632$ to $0.645$.
"""

EDITS = [("B8-01", "NEW", r"""\end{document}""", L1 + "\n" + L5 + "\n\\end{document}")]


def pattern(old):
    return re.compile(r"\s+".join(re.escape(tok) for tok in old.split()))


def main():
    t = Path(SI).read_text()
    log = ["# Edit log, batch 8 (2026-10-04 overnight)\n", "SI sections 'Other architectures' (L1) and 'Slow units' (L5).\n"]
    for eid, tag, old, new in EDITS:
        pat = pattern(old)
        n = len(pat.findall(t))
        if n != 1:
            sys.exit(f"STOP: edit {eid} matched {n} times; nothing written")
        t = pat.sub(lambda m: new, t, count=1)
        log += [f"## {eid} [{tag}] supplementary.tex", "NEW:", "```", new, "```", ""]
    Path(SI).write_text(t)
    Path("scratch/rewrite/EDIT_LOG_batch8.md").write_text("\n".join(log))
    print("applied; log: scratch/rewrite/EDIT_LOG_batch8.md")


if __name__ == "__main__":
    main()
