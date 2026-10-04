# Edit log, batch 16 (2026-10-04 overnight): L6 results; Spiers comparison corrected (CLAIM CHANGE). See docstring.

## SI supplementary.tex
OLD:
```
\clearpage
\section{Slow units and the persistence of the room code}
```
NEW:
```
\clearpage
\section{A slow context state and rate remapping}
\label{si:context}

Spiers et al. (2015) found place fields that repeat across identical compartments together with a slight
rate-based discrimination between them. We asked whether a minimal addition, a slow context state, makes
the network show that combination when a weak cue (a tint of the views) distinguishes the rooms. Eight
context units integrate their drive with a time constant of $20$ steps. The drive comes either from the
hidden state or from a fixed random projection of the view, a pathway like the input from lateral
entorhinal cortex, and the context enters the hidden state either as a multiplicative gain or additively.
Every variant trains the same $8{,}008$ context parameters and is identical to the standard network at
initialisation. Four variants $\times$ three cue levels (tint $0$, $1/255$ and $2/255$; single-view
$d' = 0$, $0.95$ and $1.90$) $\times$ $6$ seeds were trained on views that keep the tint in floating point;
the control is the replicate sweep of networks without a context state, trained on identical inputs
(\texttt{training/context\_arms.py}; \texttt{context\_arms.csv}). The declared criterion, written before
training, was repetition of at least $0.80$, room decoding of at least $0.55$ with paths and local cells
held out, and a rate asymmetry above the variant's own no-cue maximum (Table~\ref{tabS:context}).

\begin{table}[h!]
\centering
\small
\caption{Room decoding with paths and local cells held out (chance $0.5$), by cue level, for the four
context variants and the control without a context state ($n = 6$ networks each). Context: room decoded
from the context units themselves at the strongest cue.}
\label{tabS:context}
\begin{tabular}{lcccc}
\toprule
variant & no cue & $d' = 0.95$ & $d' = 1.90$ & context, $d' = 1.90$ \\
\midrule
hidden-state drive, gain      & 0.510 & 0.522 & 0.548 & 0.653 \\
hidden-state drive, additive  & 0.517 & 0.528 & \textbf{0.573} & 0.689 \\
view drive, gain              & 0.503 & 0.516 & 0.541 & 0.742 \\
view drive, additive          & 0.501 & 0.516 & 0.541 & 0.574 \\
no context state (control)    & 0.504 & 0.519 & 0.538 & --- \\
\bottomrule
\end{tabular}
\end{table}

No variant met the declared criterion: the rate asymmetry stayed between $0.022$ and $0.029$ in every
cell. That readout, however, cannot see a weak rate code. On synthetic codes, a rate remap with a gain
standard deviation of $0.4$ reads $0.186$ against $0.039$ for a pure fold, but a weak one (standard
deviation $0.1$) reads $0.043$, with repetition unchanged ($0.9996$), while room decoding with paths and
local cells held out reads $0.749$ ($n = 3$ codes each; \texttt{synthetic\_room\_readouts.csv}). A pure
global remap also reads $0.696$ on that decoder, so room decoding needs repetition beside it to tell a
rate code from a global remap. By room decoding, one variant, hidden-state drive with additive entry,
exceeds the control at the strongest cue ($0.573$ against $0.538$; Mann--Whitney $p = 0.0022$, $n = 6$
each); the others do not ($p \ge 0.39$). The context units carry room information, most with the view
drive ($0.742$), but little of it reaches the hidden state ($0.541$), and repetition stays at $0.996$ to
$0.997$ in every cell. A context state of this kind adds little to the weak, cue-driven room signal that
the network without it already shows (main text, Discussion). A first version (hidden-state drive, gain,
cue rounded to $1/255$ steps) gave the same result.

\clearpage
\section{Slow units and the persistence of the room code}
```

## D1 main_best.tex
OLD:
```
The row marked \emph{tested, not found} is the one place the model and the animals part on the fold
itself.
```
NEW:
```
The rate-remapping row is the one place the model and the animals part on the fold itself.
```

## D2 main_best.tex
OLD:
```
The prediction is not borne out. Field-shape repetition stays at ceiling across the sweep
($\approx 0.997$; $\rho = 0.16$, $p = 0.19$), and a rate-asymmetry readout is flat throughout
($\rho = 0.00$, $p = 0.98$): no evidence of a rate-based signal, let alone one that leads position. This is a negative result on the rate-leads-position prediction, as pre-registered.
```
NEW:
```
Field-shape repetition stays at ceiling across the sweep ($\approx 0.997$; $\rho = 0.16$, $p = 0.19$),
and a rate-asymmetry readout is flat throughout ($\rho = 0.00$, $p = 0.98$). That readout cannot see a
weak rate code. On a synthetic code whose units change their gain between the rooms with a standard
deviation of $0.1$, it reads $0.043$ against $0.039$ for a code with no room information, and repetition
is unchanged ($0.9996$), whereas a decoder that holds out whole paths and local cells reads $0.749$
($n = 3$ codes each; Supplementary Information). With that decoder, a replicate sweep ($12$ networks per
trained cue level; Methods) shows the signature the prediction asked for, weakly: room decoding rises
with the trained cue from $0.507$ to $0.573$ (Spearman $\rho = 0.89$, $n = 48$) while repetition stays at
$0.997$. Part of this signal follows the cue present at test time, so we cannot say how much of it the
networks learned and how much the cue writes directly into the hidden state. The model shows Spiers'
combination of repetition with a slight rate-based discrimination only in this weak form, and the
pre-registered test, which rested on the insensitive readout, does not decide the rate-leads-position
prediction.
```

## D3 main_best.tex
OLD:
```
What survives the
perfectly identical limit is a memory of the last entry, strongest in the first three steps, and no
rate code grows from it as the cue strengthens.
```
NEW:
```
What survives the
perfectly identical limit is a memory of the last entry, strongest in the first three steps; a weak cue
adds a room signal of the rate-based kind.
```

## T1 main_best.tex
OLD:
```
a graded-cue sweep (Discussion) found no rate-based
discrimination at any cue strength and no departure of repetition from ceiling
& tested, not found \\[4pt]
```
NEW:
```
under a graded cue, repetition stays at ceiling while a
weak room signal that holds across positions grows with the cue (Discussion)
& partly, in a weak form \\[4pt]
```

## I1 main_best.tex
OLD:
```
and they show none of
the rate differences between repeated fields that \citet{spiers2015} report.
```
NEW:
```
and they show the
rate differences between repeated fields that \citet{spiers2015} report only weakly, and only when a cue
distinguishes the rooms.
```

## M1 main_best.tex
OLD:
```
and the paired difference between the two nominal levels of each effective
level isolates the evaluation cue (\texttt{analysis/cue\_sweep\_effective.py}).
```
NEW:
```
and the paired difference between the two nominal levels of each effective
level isolates the evaluation cue (\texttt{analysis/cue\_sweep\_effective.py}). A replicate sweep ($6$ seeds
per nominal level, $12$ networks per effective level) was decoded with whole paths and local cells held
out (\texttt{analysis/score\_j6.py}; \texttt{cue\_sweep\_replicate.csv}).
```

## L1 main_best.tex
OLD:
```
so we trained
no network with it, and this departure remains unexplained.
```
NEW:
```
so we trained
no network with it, and this departure remains unexplained. A slow context state, driven by the views or
by the hidden state, carried room information that the hidden state barely used; one of four variants
raised room decoding above the network without it at the strongest cue ($0.573$ against $0.538$), and
none changed repetition.
```

## SI fix: 'the others do not (p >= 0.39)' -> 0.48 (t2 comparisons: IM 0.485, EM 1, EA 0.818)
