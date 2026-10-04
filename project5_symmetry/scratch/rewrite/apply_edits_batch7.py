#!/usr/bin/env python3
"""Batch 7 (2026-10-04, branch close-paper): new Results section "What the fold makes learnable"
(CONTRACT_v2 claim 2), the Smith et al. 2019 comparison (register section 3, item 6), Methods for the
readouts and the kernel theory, and three bibliography entries.

Every number: analysis/learnability_stats.py -> scratch/rewrite/learnability_numbers.txt (recomputed
2026-10-04 from checks/group_transfer, c2v2, c2_maskB, c2_lesion, spectral on cpu-angad).
Smith et al. 2019 numbers and wording: accepted manuscript (hdl.handle.net/1893/30037), lines 583-591
and 820-826 of the stored text; provenance in Report/CITATION_PROVENANCE.md.
Bibliography: Crossref (smith2019, canatar2021) and arXiv (bhandari2018) checked 2026-10-04.
NEW CLAIMS (new results; approved for integration 2026-10-04). Placement in main text vs SI is the
user's decision and is reversible. Same matching rules as batches 1-6. Run from project5_symmetry/.
"""
import re
import sys
from pathlib import Path

MS = "Report/elife/main_best.tex"
BIB = "Report/references.bib"

SECTION = r"""\subsection{What the fold makes learnable}
\label{sec:learnable}

A map is used by what is learned on top of it, and a folded map fixes what that can be. If the code is a
function on $X/G$, a value learned at one place is learned at every place in its orbit, and two places in
one orbit can never be given different values. We tested both consequences with linear readouts trained
on frozen networks, with whole trajectories held out of each readout's training (Methods).

A goal value taught in one copy of the arena spreads to exactly the copies the heading signal cannot tell
apart (Table~\ref{tab:leak}). We measure the spread as the value the readout assigns to the goal's image
in another copy, relative to the goal itself, so $1$ means the value is carried in full and $0$ that it
stays in its copy. In the $C_4$ arena, a goal taught in one copy reaches all three other copies under
\textit{const} ($0.976$--$1.011$), only the half-turn copy under \textit{axis} ($1.007$, against $-0.000$
and $-0.004$ for the quarter-turn copies), and no other copy under \textit{full} ($0.018$ or less; $n = 8$
per encoding). In the $C_2$ arena the half-turn copy receives the goal in full under \textit{axis},
\textit{const} and the learned compass ($1.015$--$1.018$, $n = 10$ each) and not under \textit{full} or
\textit{parity} ($0.001$ and $-0.002$). The set of places a value spreads to is the orbit of the heading
signal's invariance group, as declared before the measurement. One cell has no group-theoretic account:
under \textit{parity} in the $C_4$ arena, $0.209$ of the goal reaches one quarter-turn copy and $0.083$
the other.

\begin{table}[t]
\centering
\caption{Goal value carried from one copy of the arena into each other copy by a ridge readout on frozen
codes ($1$: carried in full; $0$: kept in its copy). Trajectories and orbits are held out of the readout's
training (Methods). $n = 10$ networks per encoding in $C_2$, $n = 8$ in $C_4$.}
\label{tab:leak}
\begin{tabular}{llcccc}
\toprule
arena & encoding & invariant under & quarter turn & half turn & three-quarter turn \\
\midrule
$C_2$ & \textit{full}    & ---          & ---    & 0.001  & ---    \\
$C_2$ & \textit{parity}  & ---          & ---    & $-0.002$ & ---  \\
$C_2$ & \textit{axis}    & $C_2$        & ---    & \textbf{1.015} & --- \\
$C_2$ & \textit{const}   & every rotation & ---  & \textbf{1.018} & --- \\
$C_2$ & learned          & every rotation & ---  & \textbf{1.015} & --- \\
$C_4$ & \textit{full}    & ---          & $-0.006$ & 0.018 & $-0.002$ \\
$C_4$ & \textit{parity}  & ---          & 0.209  & $-0.049$ & 0.083 \\
$C_4$ & \textit{axis}    & $C_2$        & $-0.000$ & \textbf{1.007} & $-0.004$ \\
$C_4$ & \textit{const}   & $C_4$        & \textbf{0.976} & \textbf{1.011} & \textbf{1.001} \\
\bottomrule
\end{tabular}
\end{table}

The same rule decides what cannot be learned. In the two-room maze, a linear temporal-difference (TD)
readout learned a value function on the frozen codes, rewarded in a goal zone of room A, and we asked
whether its value tells that zone from the matching zone of room B (Methods). Under rotation it does: the
area under the ROC curve (AUC) reaches $1.000$, and every network passes a criterion of $0.8$ within $1$
to $8$ episodes (mean $3.5$, $n = 8$). Under translation it never does: the AUC is $0.499$ after
$1{,}000$ episodes, no network reaches criterion ($0/8$), and the goal's value is carried into room B in
full ($1.001$, against $-0.092$ under rotation). A positive control that needs only position within a
room succeeds under both arrangements ($0.976$ and $0.997$).

A fold also costs more than what it cannot learn. Under translation, value learned from room-B experience
is written onto the code that room A shares, and it erodes room A's own map of value: the within-room AUC
peaks and then falls by $0.023$ on average (range $0.002$--$0.078$), against $0.002$ under rotation
(Mann--Whitney $p = 0.0047$, $n = 8$ each). If room-B experience is the cause, blocking the TD updates
made in room B should remove the fall. It does: the fall shrinks to $0.003$, smaller in every
translation network (Wilcoxon $p = 0.0078$, $n = 8$), while room discrimination stays at chance
($0.499$). Under rotation, masking room B does not shrink the fall ($0.004$ against $0.002$).

These results follow from the spectrum of the frozen code, with nothing fitted. Kernel regression
theory \citep{canatar2021} predicts a ridge readout's learning curve from the eigenvalues of the code's
kernel and the target's power in each eigenmode. Across the $592$ fits on trained networks (four arenas;
a goal that is the same in every copy and one confined to one copy), the predicted curve is closer to
the measured one than the curve predicted from each of $20$ shuffles of the eigenvalues in $591$ (mean
absolute $\log_{10}$ error $0.143$ against $1.597$ for the best shuffle with the copy-invariant goal,
$0.059$ against $0.427$ with the copy-specific goal). For the TD readout, the projected fixed point to
which linear TD converges \citep{bhandari2018} predicts how much of the goal's value is carried into
room B: $0.999$ against a measured $1.001$ under translation, and $-0.125$ against $-0.092$ under
rotation ($n = 8$ each). It also shows the interference: at the fixed point, the goal's value in room A
under translation is $2.21$ when room B is learned and $4.23$ when it is masked.

The fold also predicts what a head-direction lesion does to learning. Silencing the heading input of
networks trained with it intact should leave the translated rooms as they were, since their compass never
told the rooms apart, and should fold the rotated rooms. It does. Under rotation, room discrimination
falls from $1.000$ to $0.521$, no network reaches criterion ($0/8$), and the goal's value is carried into
the rotated room ($0.964$); under translation it stays at $0.499$. The lesion effect separates the two
arrangements completely (Mann--Whitney $p = 1.6\times10^{-4}$, $n = 8$ each). Silencing the heading on
half of the steps has a smaller effect (rotation $0.938$; $8/8$ networks reach criterion). The lesion
also lowers the within-room control ($0.997$ to $0.906$ under rotation, $0.976$ to $0.939$ under
translation), so part of its effect is not specific to room identity. The Discussion compares this
prediction with lesioned rats.

\subsection{Prediction builds the fold; reconstruction does not}"""

DISCUSSION = r"""The prediction, its null half included, is what the data show, with no parameter fitted.

The behavioural half of that experiment has been run in the radial arrangement. \citet{smith2019} trained
rats with the same lesion of the lateral mammillary nuclei on an odour--location discrimination in
compartments set at $60^\circ$ to one another. Only $7$ of $12$ lesioned rats reached criterion with
three compartments and $6$ of $12$ with four, against $9$ of $9$ shams, and the authors noted that the
lesioned rats performed much like intact rats learning the task in compartments that all face the same
direction \citep{grieves2016}. The model makes the same prediction for a value readout
(Section~\ref{sec:learnable}): silencing the compass leaves learning in translated rooms as it was and
makes rotated rooms as hard as translated ones. Two differences limit the match. The model's lesion is
applied after training with an intact compass, whereas the rats were lesioned before training, and the
model's rooms are related by a half-turn rather than by $60^\circ$. The parallel arm, lesioned animals in
translated compartments, where the model predicts no change in telling the rooms apart, has not been
tested."""

METHODS = r"""\paragraph{Readouts on frozen codes.} Readouts are trained on the hidden states of frozen networks,
standardised on training states only. \emph{Goal transfer} (\texttt{analysis/c1\_group\_transfer.py};
replicate sweep and learned-compass networks): the copies of an arena are the phase classes of the
orbit-phase labels. The target is a Gaussian goal field (width $3$ cells) on the within-copy coordinate,
placed in one copy and zero in the others, and a ridge readout is trained on states from all copies. The
spread into copy $k$ is the mean prediction in copy $k$'s goal region over the mean prediction in the
goal's own region. Training and test states are disjoint in trajectories and in orbits (two halves of
each, four assignments, three random splits). \emph{Value learning} (\texttt{analysis/c2\_td\_discrimination.py};
replicate two-room networks, $n = 8$ per arrangement): a linear TD(0) value function on standardised
states ($\gamma = 0.9$, step size $0.1$ divided by the number of units), rewarded while the agent is in a
$3\times3$ goal zone of room A, trained on $1{,}000$ trajectories presented once each. On $200$ held-out
trajectories, room discrimination is the AUC of value for the goal zone against the matching zone of
room B, the within-room control is the AUC for the goal zone against cells of room A at least three
cells away, and criterion is the first evaluation with AUC $\ge 0.8$. The value carried into room B is
$(\bar V_{B} - \bar V_{\mathrm{far}})/(\bar V_{A} - \bar V_{\mathrm{far}})$ over the two zones and the
far cells. Interference is the peak within-room AUC minus its final value. The masking test skips every
TD update at a room-B state. The lesion silences the heading block of the action input on a fraction
$p$ of steps ($p = 0.5$ or $1$) at test time, in networks trained with an intact compass.

\paragraph{Kernel theory.} The kernel is linear on position-conditioned mean states (the mean hidden
state at each cell visited at least $8$ times), $K(x,x') = h(x)\cdot h(x')/D$, with positions drawn
uniformly from cells whose orbit is complete. Eq.~4 of \citet{canatar2021} gives the generalisation error
of kernel ridge regression from the kernel's eigenvalues and the target's power in each eigenmode. The
ridge is set to $10^{-3}$ times the mean of $K(x,x)$ and the label noise to zero, so nothing is fitted.
Measured curves draw $P = 2$ to $512$ training cells with replacement ($20$ draws per $P$). A fit passes
when the mean absolute $\log_{10}$ difference between the predicted and the measured curve is smaller
than for each of $20$ shuffles of the eigenvalues. At a near-ridgeless $10^{-5}$ the theory passes $495$
of $592$ fits, and $206$ of $296$ for the copy-specific goal. For TD, the projected fixed point is the
least-squares TD solution on the states of the TD readout (\texttt{analysis/spectral\_learning.py}).

\paragraph{Offline replay.}"""

BIBTEX = r"""
@article{smith2019,
  author  = {Smith, Anna E. and Cheek, Olivia A. and Sweet, Emily L. C. and Dudchenko, Paul A. and Wood, Emma R.},
  title   = {Lesions of the head direction cell system impair direction discrimination},
  journal = {Behavioral Neuroscience},
  volume  = {133},
  number  = {6},
  pages   = {602--613},
  year    = {2019},
  doi     = {10.1037/bne0000341}
}

@article{canatar2021,
  author  = {Canatar, Abdulkadir and Bordelon, Blake and Pehlevan, Cengiz},
  title   = {Spectral bias and task-model alignment explain generalization in kernel regression and infinitely wide neural networks},
  journal = {Nature Communications},
  volume  = {12},
  pages   = {2914},
  year    = {2021},
  doi     = {10.1038/s41467-021-23103-1}
}

@article{bhandari2018,
  author  = {Bhandari, Jalaj and Russo, Daniel and Singal, Raghav},
  title   = {A finite time analysis of temporal difference learning with linear function approximation},
  journal = {arXiv preprint arXiv:1806.02450},
  year    = {2018}
}
"""

EDITS = [
("B7-01", "NEW", r"""\subsection{Prediction builds the fold; reconstruction does not}""", SECTION),
("B7-02", "NEW", r"""The prediction, its null half included, is what the data show, with no parameter fitted.""", DISCUSSION),
("B7-03", "NEW", r"""\paragraph{Offline replay.}""", METHODS),
]


def pattern(old):
    return re.compile(r"\s+".join(re.escape(tok) for tok in old.split()))


def main():
    t = Path(MS).read_text()
    b = Path(BIB).read_text()
    for key in ("smith2019", "canatar2021", "bhandari2018"):
        if "{" + key + "," in b:
            sys.exit(f"STOP: {key} already in {BIB}; nothing written")
    log = ["# Edit log, batch 7 (2026-10-04, branch close-paper)\n",
           "New Results section 'What the fold makes learnable' (+ Table tab:leak), Smith et al. 2019 in the",
           "Discussion, Methods 'Readouts on frozen codes' and 'Kernel theory', bib entries smith2019,",
           "canatar2021, bhandari2018. Numbers: scratch/rewrite/learnability_numbers.txt. Tag NEW = new claim.\n"]
    for eid, tag, old, new in EDITS:
        pat = pattern(old)
        n = len(pat.findall(t))
        if n != 1:
            sys.exit(f"STOP: edit {eid} matched {n} times; nothing written")
        t = pat.sub(lambda m: new, t, count=1)
        log += [f"## {eid} [{tag}]", "ANCHOR:", "```", old, "```", "NEW:", "```", new, "```", ""]
    Path(MS).write_text(t)
    Path(BIB).write_text(b.rstrip("\n") + "\n" + BIBTEX)
    Path("scratch/rewrite/EDIT_LOG_batch7.md").write_text("\n".join(log + ["## B7-04 [NEW] references.bib", "```", BIBTEX, "```"]))
    print(f"applied {len(EDITS)} edits + 3 bib entries; log: scratch/rewrite/EDIT_LOG_batch7.md")


if __name__ == "__main__":
    main()
