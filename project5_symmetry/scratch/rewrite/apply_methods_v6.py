"""Methods fixes for v6. Each replacement must match once. Run from project5_symmetry/."""
import re
from pathlib import Path

p = Path('scratch/rewrite/v6/30_methods.tex')
s = p.read_text()


def ws(old):
    return r'\s+'.join(re.escape(t) for t in old.split())


def sub_once(text, old, new, tag):
    n = len(re.findall(ws(old), text))
    if n == 0 and re.search(ws(new), text):
        return text
    assert n == 1, (tag, n)
    return re.sub(ws(old), lambda m: new, text, count=1)


THEOREM = r"""\paragraph{The theorem, formally.} Let a finite group $G$ act freely on the arena's positions $X$, with a
$G$-invariant start distribution, a $G$-equivariant observation likelihood $p(o \mid x)$, and a policy
measurable with respect to the agent's belief. If the head-direction signal $\phi$ is $G$-invariant,
$\phi(h + g) = \phi(h)$ for every $g \in G$, then the posterior over position given any history of
observations and movement signals is $G$-invariant, and any decoder of the member of an orbit has
accuracy at most $1/|G|$.

\noindent\emph{Proof.} The action of $g \in G$ on trajectories, $\gamma \mapsto g\cdot\gamma$, is a
measure-preserving bijection: it fixes the invariant start distribution and the equivariant transition
and policy, and it leaves the sequence of observations and movement signals unchanged, because
$G$-related positions are observationally identical and $\phi$ is $G$-invariant. Histories ending at $x$
and at $g\cdot x$ therefore induce the same input sequence, so the network, a fixed function of that
sequence, assigns them the same state, and the position posterior is constant on each orbit. No function
of the state separates positions in one orbit, so a decoder that must choose among the $|G|$ positions of
an orbit is bounded by $1/|G|$. This is the belief invariance of group-invariant partially observable
processes \citep[][Lemma~1]{nguyen2023equivariant}, specialised to a group under which every input is
unchanged. The arena side is even, so no rotation fixes a cell and every orbit has exactly $|G|$
positions. The random walk used here (below) is the same at every position and heading, so it satisfies
the condition on the policy.

\paragraph{Relation to state abstraction.} The equivalence that defines the fold is set by the
observation model, the head-direction signal included, and not by the symmetry of the underlying decision
process alone. The half-turn is a symmetry of that process under every signal, so a state abstraction
taken from it, such as a symmetry-induced homomorphism \citep{ravindran2004, vanderpol2020}, would predict
a fold under \textit{full} and \textit{half} as well, which the data reject. The relevant objects are the
causal states of the observation process, the coarsest partition of histories that preserves their
predicted futures \citep{shalizi2001computational}. Recurrent networks trained to predict their next
observation approximate them \citep{zhang2019causal}, and histories in one causal state are bisimilar
\citep{ferns2004, zhang2019causal}. The folded code is then the coarsest partition of histories that
preserves the agent's future observations; for fully observed decision processes the corresponding object
is the model-irrelevance abstraction \citep{li2006}. For \textit{axis} and \textit{const} in the $C_2$
arena the observations are exactly bisimilar (the fraction distinguished in Table~\ref{tab:bound} is
$0.000$), which is why the fold there is exact.

\paragraph{Arenas.}"""

EDITS = [
    ('theorem', r"\paragraph{Arenas.}", THEOREM),
    ('odi-test',
     r"disambiguation accuracy (orbit-held-out decoder, original networks) is $0.981$, $0.978$ and $0.984$ for $C_1$, $C_2$, $C_4$ (Pearson $r=-0.37$ against ODI, $p=0.76$, $n=3$ arenas), with the least discriminable arena scoring highest.",
     r"disambiguation accuracy (orbit-held-out decoder, original networks) is $0.981$, $0.978$ and $0.984$ for $C_1$, $C_2$, $C_4$, with the least discriminable arena scoring highest; three arenas are too few for a correlation, so we report the values only."),
    ('policy',
     r"agent occupies, which is what makes it measurable with respect to the agent's belief (Theorem).",
     r"agent occupies, which is what makes it measurable with respect to the agent's belief (Theorem). The prediction horizon $k$ is the number of future views predicted at each step: after each step the network is run $k$ steps forward with a zero view and the true movement signals, and its predictions are scored against the next $k$ views."),
    ('decoder-names-1',
     r"Labels are balanced. In the original scheme, \texttt{GroupKFold} groups",
     r"Labels are balanced. In the \emph{orbit-held-out decoder}, \texttt{GroupKFold} groups"),
    ('decoder-names-2',
     r"We therefore also hold out trajectories. Trajectories and orbits are each split into two halves;",
     r"The \emph{path-held-out decoder} therefore also holds out trajectories. Trajectories and orbits are each split into two halves;"),
    ('decoder-names-3',
     r"Under this scheme the two position-free codes read",
     r"Under the path-held-out decoder the two position-free codes read"),
    ('decoder-names-4',
     r"and~\ref{tab:bound} and Figs.~\ref{fig:dissoc} and~\ref{fig:ceiling} use this scheme on a replicate sweep:",
     r"and~\ref{tab:bound} and Figs.~\ref{fig:dissoc} and~\ref{fig:ceiling} use the path-held-out decoder on a replicate sweep:"),
    ('decoder-names-5',
     r"we compare values only within one decoder.",
     r"we compare values only within one decoder, and the Results name the decoder behind every value."),
    ('decoder-names-6',
     r"The leak-free scheme has low power for weak signals.",
     r"The path-held-out decoder has low power for weak signals."),
    ('decoder-names-7', r"the scheme read $0.505$--$0.514$ ($n = 4$ networks).",
     r"it read $0.505$--$0.514$ ($n = 4$ networks)."),
    ('decoder-names-8', r"on codes whose rotated states are identical, the scheme reads between",
     r"on codes whose rotated states are identical, it reads between"),
    ('rooms-calibration',
     r"Over all room-interior states, the replicate networks decode the room at $0.497$ with whole paths held out, against $0.512$ and $0.509$ for the two decoders of the main text, which let one path supply training and test states.",
     r"Over all room-interior states, the replicate networks decode the room at $0.497$ with whole paths held out, against $0.512$ and $0.509$ for two decoders that let one path supply training and test states. In the original two-room networks, a nearest-neighbour classifier tested on positions it had already seen reads $0.515$ (above $0.5$ by Wilcoxon $p = 0.008$, $n = 8$); because it is trained and tested on states from the same paths, and a path stays in one room for long stretches, this excess reflects the path and not the room. In the original four-room networks, a generalising decoder reads $0.262$ and a nearest-neighbour classifier $0.268$ (chance $0.25$; Wilcoxon $p = 0.008$ for both, $n = 8$); the replicate networks give $0.260$ and $0.264$, and a code with no memory and no room information, analysed on the same states, reads $0.247$ and $0.261$. With whole paths held out, the replicate networks read $0.238$, between the memoryless code ($0.228$) and a code that carries only the identity of each path ($0.244$)."),
    ('stats',
     r"\paragraph{Statistics.} All contrasts are two-sided exact Mann--Whitney $U$ tests on per-network values.",
     r"\paragraph{Statistics.} Contrasts between groups of networks are two-sided exact Mann--Whitney $U$ tests on per-network values, and paired contrasts within networks are exact Wilcoxon signed-rank tests, unless stated otherwise. Other tests are named where they are used: one-sample $t$-tests against a chance floor, an $F$-test across three arenas for the orbit variance under silencing, and Spearman or Pearson correlations."),
    ('place',
     r"\paragraph{Isotypic spectrum.}",
     r"""\paragraph{Single units.} A unit's rate map is its mean activation at each arena cell. A field is a contiguous region above $50\%$ of the unit's peak rate covering at least $3$ cells; a unit is a place cell if its Skaggs spatial information is at least $0.3$ bits per unit of activation and it has at least one field (\texttt{analysis/cell\_properties.py}). Directional tuning is summarised by the strength of one-peaked ($m_1$) and two-peaked ($m_2$) modulation of the tuning curve over the four headings, the amplitudes of its first and second circular harmonics relative to its mean (\texttt{analysis/compass\_symmetry.py}).

\paragraph{Isotypic spectrum.}"""),
]
for tag, old, new in EDITS:
    s = sub_once(s, old, new, tag)
p.write_text(s)
print('methods edits', len(EDITS))
