"""v8 Methods: opening provenance table, stats moved from Results, room mazes split in three + table."""
import re, pathlib
p = pathlib.Path(__file__).resolve().parent / 'v8' / '30_methods.tex'
s = p.read_text()
def rep(a, b):
    global s
    assert a in s, a[:70]
    s = s.replace(a, b)

# 1. opening table
rep(r"""\section{Methods}
""", r"""\section{Methods}

Two sweeps of networks stand behind most results: an original sweep and a replicate of it trained from new
seeds with the same design ($n = 10$ networks per signal in the asymmetric and half-turn arenas, $n = 8$ in
the quarter-turn arena; $112$ networks each). Table~\ref{tab:provenance} lists, for every figure and table,
which networks and which decoder or readout produced it. In these Methods we use the standard terms for the
objects the main text describes in words: the set of rotations that maps the arena onto itself is the group
$G$ ($C_1$, $C_2$, $C_4$ for the asymmetric, half-turn and quarter-turn arenas), a set of twins is an orbit
of $G$, a region containing exactly one member of each orbit is a fundamental domain, and the folded arena
is the quotient $X/G$. We write $\rho$ for the quarter-turn, so that $\rho^2 x$ is the half-turn twin of $x$.

\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\caption{Networks and decoders behind each figure and table. Original and replicate sweeps: same design,
different seeds. Path-held-out decoder: whole trajectories and whole orbits held out of training.
Orbit-held-out decoder: whole orbits held out; it can partly recognise paths and reads $0.55$--$0.58$ on a
fully folded code (Disambiguation accuracy, below).}
\label{tab:provenance}
\begin{tabular}{p{0.24\textwidth}p{0.36\textwidth}p{0.34\textwidth}}
\toprule
figure or table & networks ($n$) & decoder or readout \\
\midrule
Fig.~\ref{fig:rooms}a & original two-room networks ($8$ per maze) & room at unseen cells; position within a room (ridge) \\
Fig.~\ref{fig:rooms}b & original four-room networks ($8$) & as in (a) \\
Room decoding on held-out paths (Results) & replicate two- and four-room networks ($8$ per maze) & path-held-out (Table~\ref{tab:rooms}) \\
Table~\ref{tab:phase}, Fig.~\ref{fig:matched}c, d & replicate sweep & path-held-out \\
Fig.~\ref{fig:matched}b & replicate sweep, one network per condition & none (rate maps) \\
Fig.~\ref{fig:foldmap}a & replicate sweep, quarter-turn arena ($8$ per signal) & path-held-out, four-way \\
Fig.~\ref{fig:foldmap}b--e & original sweep & none (geometry of the code) \\
Fig.~\ref{fig:lesion}a, b, d & original sweep, subsets ($6$, $6$, $4$) & orbit-held-out (a) \\
Fig.~\ref{fig:lesion}c & a further set of two-room networks ($8$ per maze) & repetition; position within a room \\
Full silencing in two rooms (Results) & replicate cue-sweep networks trained without a cue ($6$ per maze) & path-held-out room decoder \\
Fig.~\ref{fig:learning}a & replicate sweep and learned-signal networks & ridge readout \\
Fig.~\ref{fig:learning}b, c & replicate sweep, half-turn arena ($10$ per signal) & ridge readout; kernel theory \\
Fig.~\ref{fig:learning}d--f & replicate two-room networks ($8$ per maze) & TD(0) value readout \\
Navigation (Results) & replicate sweep; $4$ untrained networks & ridge steering readout \\
Other learners (Results) & GRU, LSTM, transformer ($5$ per signal) & path-held-out \\
Fig.~\ref{fig:recordings}a & original sweep, subsets ($6$, $6$, $4$) & none (single units) \\
Fig.~\ref{fig:recordings}b, c & city-block networks ($8$) & none (single fields) \\
\bottomrule
\end{tabular}
\end{table}
""")

# 2. ensemble sizes paragraph -> pointer
s = re.sub(r"Ensemble sizes differ across analyses.*?use smaller matched subsets\.\n",
           "Ensemble sizes differ across analyses, and Table~\\\\ref{tab:provenance} gives each.\n", s, flags=re.S)
assert 'gives each.' in s

# 3. stale references
rep(r"""For \textit{axis} and \textit{const} in the $C_2$
arena the observations are exactly bisimilar (the fraction distinguished in Table~\ref{tab:bound} is
$0.000$), which is why the fold there is exact.""", r"""For \textit{axis} and \textit{const} in the $C_2$
arena the observations are exactly bisimilar (no position--heading pair has a current input that
distinguishes it from its twin; Supplementary Information), which is why the fold there is exact.""")
s = s.replace(r"""Tables~\ref{tab:phase}, \ref{tab:c4}
and~\ref{tab:bound} and Figs.~\ref{fig:dissoc} and~\ref{fig:ceiling} use the path-held-out decoder on a replicate sweep: the $112$ networks of the main sweep retrained from new seeds ($n=10$ per signal in $C_1$
and $C_2$, $n=8$ in $C_4$).""", r"""Table~\ref{tab:phase} and Figs.~\ref{fig:matched} and~\ref{fig:foldmap}a use the path-held-out decoder on the replicate sweep.""")
assert 'tab:bound' not in s and 'fig:dissoc' not in s and 'fig:ceiling' not in s, [m for m in ('tab:bound','fig:dissoc','fig:ceiling') if m in s]

# 4. room mazes, split in three, plus table
start = s.index(r'\paragraph{Compartment mazes.}'); end = s.index(r'\paragraph{Graded-cue sweep.}')
s = s[:start] + r"""\paragraph{Room mazes: construction.} Two (or four) closed $6\times6$ rooms with identical landmarks
open onto one corridor. Rendering every room-interior cell and heading and comparing the images across rooms
gives zero mismatch ($0$ of $144$ pairs with two rooms, $0$ of $432$ with four), so inside the rooms every view
occurs at the matching spot of every room. A network's repetition score is the median, over its $100$ most
variable units, of the Pearson correlation between a unit's mean activity map in one room and in the other,
over matched room-interior cells visited at least five times in both rooms. Room identity is decoded from
room-interior states only. Every translation network differs from every rotation network in repetition,
room decoding and within-room $R^2$ ($0.95$ and $0.79$; Mann--Whitney $p = 1.6\times10^{-4}$, the floor for
$8$ against $8$).

\paragraph{Room mazes: the corridor.} The corridor breaks the symmetry in two ways, so the room mazes test the
principle empirically rather than instantiating the theorem. First, every door opens onto one shared junction,
and a room at either end of the junction's span sees it truncated on one side; once the forward view reaches
the junction, the difference is visible (largest single-channel pixel difference $5/255$). Second, the two-room
corridors differ in length: the translated rooms are joined by a direct link of $27$ cells, and the rotated
rooms by a link of $57$ cells that runs around three edges of the arena. A longer corridor could let memory of
the transit, rather than the head-direction signal, carry the room's identity into the room. Decoding by time
since entry argues against this (Table~\ref{tab:rooms}). Under translation, decoding is highest just after
entry and decays to chance within about ten steps. Under rotation it is lowest just after entry and rises to
its ceiling, the opposite of what a corridor memory predicts and what a network that needs a few steps of
movement to resolve the room would show. The corridor trace makes the translation value a slightly
conservative estimate of the fold and does not touch the rotation result.

\paragraph{Room mazes: decoding the room.} A decoder trained and tested on states from the same paths can win
by recognising the path, because a path stays in one room for long stretches. The main text therefore uses
replicate networks ($n = 8$ per maze) decoded with whole paths held out and local position balanced between
rooms, and compares them with reference codes that carry no room information, analysed on the same states
(Table~\ref{tab:rooms}). After the entry bin, the two-room translation networks still exceed a memoryless code
($+0.044$ in steps $3$--$9$ and $+0.016$ from step $10$; Wilcoxon $p = 0.0078$ each), so a small trace of the
last entry persists. In the four-room maze, a declared test, held-out-path decoding within $0.25 \pm 0.01$, was
inconclusive ($0.238$, every network below $0.25$), because a code with no room information reads
$0.235 \pm 0.015$ over $32$ samples of paths; we therefore compared the networks, post hoc, with reference
codes. In the first steps after entry the four-room networks decode the room above a memoryless code in every
network ($0.273$ against $0.236$).

\begin{table}[t]
\centering
\small
\caption{Room decoding in the room mazes, by code and decoder (two rooms: chance $0.5$; four rooms: chance
$0.25$). Replicate networks, $n = 8$ per maze, unless marked as original.}
\label{tab:rooms}
\begin{tabular}{llll}
\toprule
maze & code & decoder & room decoded \\
\midrule
two rooms, translation & networks & paths held out, all room states & $0.497$ \\
 & networks & paths held out, steps $0$--$2$ / $3$--$9$ / $10+$ after entry & $0.645$ / $0.506$ / $0.477$ \\
 & memoryless code & paths held out, steps $0$--$2$ / $3$--$9$ / $10+$ & $0.473$ / $0.462$ / $0.461$ \\
 & networks & two decoders that share paths & $0.512$, $0.509$ \\
 & original networks & nearest neighbour at seen positions & $0.515$ \\
two rooms, rotation & original networks & steps $0$--$2$ / $2$--$5$ / $5$--$10$ / $10+$ after entry & $0.71$ / $0.92$ / $0.98$ / $0.99$ \\
four rooms, translation & networks & paths held out & $0.238$ \\
 & memoryless code & paths held out & $0.228$ \\
 & path-identity code & paths held out & $0.244$ \\
 & networks / original & generalising decoder & $0.260$ / $0.262$ \\
 & networks / original & nearest neighbour & $0.264$ / $0.268$ \\
 & memoryless code & generalising / nearest neighbour & $0.247$ / $0.261$ \\
\bottomrule
\end{tabular}
\end{table}

""" + s[end:]
p.write_text(s)
print('ok', len(s.split()))
