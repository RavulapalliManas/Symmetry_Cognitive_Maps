#!/usr/bin/env python3
"""Batch 9 (2026-10-04 overnight): SI section on training dynamics in the two-room mazes, and a pointer
from the Results.

Numbers: ~/symm/results/checks/dynamics/all_checkpoints.csv (training_dynamics.py), true checkpoints only
(is_proxy = 0), n = 8 per arrangement and step, re-computed by me 2026-10-04 (session log). Predictions
PREDICTIONS_20261003T135711Z.txt were written before scoring. The order-of-emergence result (summary_order.csv)
is left out: it depends on the separation metric (s4 axis: phase says separation first 7/8, variance says
map first 8/8). Precision rule: training is not development.
Same matching rules as batches 1-8. Run from project5_symmetry/.
"""
import re
import sys
from pathlib import Path

MS = "Report/elife/main_best.tex"
SI = "Report/elife/supplementary.tex"

SEC = r"""\clearpage
\section{Training: rotated rooms are pulled together before they separate}
\label{si:dynamics}

We followed the two-room networks through training, at ten checkpoints from step $0$ to step $80{,}000$
($n = 8$ networks per arrangement; \texttt{analysis/training\_dynamics.py},
\texttt{checks/dynamics/all\_checkpoints.csv}). Three readouts were taken at each checkpoint: the
fraction of population variance that differs between a cell in one room and its partner in the other,
estimated from two independent halves of the paths so that noise does not inflate it; the repetition
score of the main text; and room decoding with whole paths held out. These are trajectories of model
training, not of an animal's development (Table~\ref{tabS:dyn}).

\begin{table}[h!]
\centering
\small
\caption{Two-room networks during training (mean of $n = 8$). Variance differing between rooms: fraction
of population variance that differs between partner cells. Room decoding: whole paths held out, chance
$0.5$. Loss: mean training loss over the preceding $1{,}000$ steps.}
\label{tabS:dyn}
\begin{tabular}{rcccccc}
\toprule
 & \multicolumn{3}{c}{rotation} & \multicolumn{3}{c}{translation} \\
step & variance differing & repetition & room decoding & variance differing & repetition & room decoding \\
\midrule
0      & 0.106 & 0.746 & 0.643 & 0.003 & 0.929 & 0.498 \\
250    & 0.011 & 0.975 & 0.717 & 0.001 & 0.991 & 0.497 \\
1000   & 0.015 & 0.971 & 0.779 & 0.000 & 0.994 & 0.499 \\
2000   & 0.141 & 0.810 & 0.903 & 0.000 & 0.996 & 0.496 \\
4000   & 0.336 & 0.414 & 0.977 & 0.000 & 0.997 & 0.498 \\
8000   & 0.398 & 0.139 & 0.993 & 0.000 & 0.997 & 0.495 \\
80000  & 0.435 & $-0.102$ & 0.996 & 0.000 & 0.998 & 0.500 \\
\bottomrule
\end{tabular}
\end{table}

Translated rooms share one code throughout. The variance that differs between them is at most $0.003$ at
every checkpoint and $0.000$ from step $500$ on, repetition rises from $0.929$ to $0.998$, and room
decoding stays at chance ($0.495$--$0.500$). Rotated rooms take two stages. In the first $250$ steps the
variance that differs between them falls from $0.106$ to $0.011$ and repetition rises from $0.746$ to
$0.975$, while the training loss falls from $0.149$ to $0.060$: the code first moves toward the fold.
From step $1{,}000$ on the rooms separate, and by step $8{,}000$ the differing variance is $0.398$ and
repetition $0.139$. Room decoding rises at every checkpoint ($0.643$, $0.717$, $0.779$ and $0.993$ at
steps $0$, $250$, $1{,}000$ and $8{,}000$), so the early pull toward a shared code moves most of the
variance, not the information that separates the rooms. We read the first stage as the network learning
what the two rooms share, the views and their layout, before it learns how they differ; this reading is
not tested here.
"""

EDITS = [
("B9-01", SI, "NEW", r"""\clearpage
\section{Slow units and the persistence of the room code}""", SEC + "\n" + r"""\clearpage
\section{Slow units and the persistence of the room code}"""),
("B9-02", MS, "NEW",
 r"""apart under rotation (Supplementary Information, Fig.~S12).""",
 r"""apart under rotation (Supplementary Information, Fig.~S12). During training, rotated rooms are first
pulled toward a shared code and only later separated (Supplementary Information)."""),
]


def pattern(old):
    return re.compile(r"\s+".join(re.escape(tok) for tok in old.split()))


def main():
    texts = {MS: Path(MS).read_text(), SI: Path(SI).read_text()}
    log = ["# Edit log, batch 9 (2026-10-04 overnight)\n", "SI section on two-room training dynamics; one Results pointer.\n"]
    for eid, f, tag, old, new in EDITS:
        pat = pattern(old)
        n = len(pat.findall(texts[f]))
        if n != 1:
            sys.exit(f"STOP: edit {eid} matched {n} times in {f}; nothing written")
        texts[f] = pat.sub(lambda m: new, texts[f], count=1)
        log += [f"## {eid} [{tag}] {Path(f).name}", "OLD:", "```", old, "```", "NEW:", "```", new, "```", ""]
    for f, t in texts.items():
        Path(f).write_text(t)
    Path("scratch/rewrite/EDIT_LOG_batch9.md").write_text("\n".join(log))
    print("applied; log: scratch/rewrite/EDIT_LOG_batch9.md")


if __name__ == "__main__":
    main()
