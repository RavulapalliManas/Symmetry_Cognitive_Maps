# Edit log, batch 14 (2026-10-04 overnight): fixes from AUDIT_batches8-11.md. See docstring.

## A1 main_best.tex
OLD:
```
and separate
the rest as far as their inputs allow, and this sets what can be learned from the map: a value taught at
one place spreads to exactly its partners, and rooms that share a code cannot be given different values,
```
NEW:
```
and separate
nearly all of the rest, and this sets what can be learned from the map: a value taught at one place
spreads to the places the network cannot tell apart from it, and rooms that share a code cannot be given
different values,
```

## A2 main_best.tex
OLD:
```
Silencing the head-direction signal makes
rotated rooms as hard to tell apart as translated ones,
```
NEW:
```
Silencing the head-direction signal leaves
rotated rooms almost as hard to tell apart as translated ones,
```

## I1 main_best.tex
OLD:
```
at $60^\circ$ to one another, so that a rotation relates them, and repetition largely disappeared in the
rotated arrangement.
```
NEW:
```
at $60^\circ$ to one another, so that a rotation relates them; in the rotated arrangement
``significantly less place field repetition was apparent.''
```

## I2 main_best.tex
OLD:
```
and only half of lesioned rats learned a discrimination between
compartments set at $60^\circ$, against all sham-operated rats \citep{smith2019}.
```
NEW:
```
and fewer lesioned rats than sham-operated rats learned a discrimination
between compartments set at $60^\circ$ ($7$ and $6$ of $12$ with three and four compartments, against
$9$ of $9$; \citealp{smith2019}).
```

## I3 main_best.tex
OLD:
```
a trajectory from a position and its image from the partner position present identical inputs
```
NEW:
```
a trajectory from a position and its image from the position's \emph{partner}, its image under the
symmetry, present identical inputs
```

## I4 main_best.tex
OLD:
```
and accounts of the compartment results credit the amount of
directional information derived from self-motion
```
NEW:
```
and accounts of the compartment results credit
directional information derived from self-motion
```

## I5 main_best.tex
OLD:
```
with north and reads differently at the two; or nothing.
```
NEW:
```
with north and reads differently at the two; or nothing. Figures and tables call these
\textit{full}, \textit{axis}, \textit{parity} and \textit{const}.
```

## I6 main_best.tex
OLD:
```
Forced: under the axis bit and with
no heading, partners pass through identical states, so in the $C_2$ arena orbit-phase accuracy is
$0.501$; silencing the head-direction signal must fold rotated rooms in the same way.
```
NEW:
```
Forced: under the axis bit and with
no heading, partners in the symmetric arenas pass through identical states, so in the $C_2$ arena
orbit-phase accuracy is $0.501$ and $0.502$. The same argument predicts, as far as a maze's symmetry
holds, that silencing the head-direction signal folds rotated rooms.
```

## I7 main_best.tex
OLD:
```
Second, the
networks reach the limit their inputs set. Accuracy matches the fraction of partners that the inputs
distinguish to within $0.024$ on average across twelve combinations of arena and signal
(Table~\ref{tab:bound}), and in the $C_4$ arena each signal stops at the limit of the group it leaves
unchanged ($0.248$ against $0.250$ with no heading; $0.472$ against $0.5$ with the axis bit;
Table~\ref{tab:c4}).
```
NEW:
```
Second, the
networks come close to the limit their inputs set. Accuracy matches the limit set by the fraction of
partners the inputs distinguish (Eq.~\ref{eq:bound}) to within $0.024$ on average across twelve
combinations of arena and signal, and no combination falls more than $0.083$ below it
(Table~\ref{tab:bound}). In the $C_4$ arena the two invariant signals fall to the limit of their group:
$0.248$ against $0.250$ with no heading, and $0.472$, under $0.5$, with the axis bit
(Table~\ref{tab:c4}).
```

## I8 main_best.tex
OLD:
```
a transformer trained on the same views predicts
them better than the recurrent networks do, yet separates no partners even under the full heading
```
NEW:
```
a transformer trained on the same views predicts
them at least as well as a GRU and an LSTM do, yet separates no partners even under the full heading
```

## I9 main_best.tex
OLD:
```
differs by at most $0.005$ across the four
signals (Table~\ref{tab:horizon}).
```
NEW:
```
differs by at most $0.005$ across the four
signals (Table~\ref{tab:horizon}, decoder holding out orbits only).
```

## I10 main_best.tex
OLD:
```
Fourth, the fold's consequences for learning take the predicted form and size.
Given the fold, a value taught in one copy of an arena must spread to the copies the signal cannot tell
apart, and a value readout cannot separate translated rooms; both hold (Table~\ref{tab:leak}), while
rotated rooms are separated within $1$ to $8$ training episodes. Beyond that, learning in one translated
room erodes the value learned in the other, and blocking learning in that room removes the loss; and the
learning curves of a linear readout are predicted, with nothing fitted, from how the trained code's
variance is spread across its dimensions
```
NEW:
```
Fourth, the fold has measurable consequences for learning.
Given the fold, a value taught in one copy of an arena must spread to the copies the signal cannot tell
apart, and a value readout cannot separate translated rooms; both hold (Table~\ref{tab:leak}; under the
flipped bit in the $C_4$ arena some value also reaches the quarter-turn copies), while rotated rooms are
separated within $1$ to $8$ training episodes. Beyond that, learning in one translated room erodes the
value learned in the other, and blocking learning in that room shrinks the loss from $0.023$ to $0.003$;
and the learning curves of a linear readout are predicted, with nothing fitted, from how the trained
code's variance is spread across its dimensions, at the ridge the readouts use
```

## I11 main_best.tex
OLD:
```
and slower learning to tell rotated rooms apart after the lesion \citep{smith2019}.
```
NEW:
```
and impaired learning to tell rotated rooms apart after the lesion \citep{smith2019}, which
in the model is applied after training.
```

## I12 main_best.tex
OLD:
```
not how a developing
animal builds one, which is a question for controlled rearing \citep{wills2010}.
```
NEW:
```
not how a developing
animal builds one, the question that the controlled-rearing studies called for by \citet{wills2010}
would address.
```

## O1 main_best.tex
OLD:
```
and recurrent predictors separate the rest, whereas
```
NEW:
```
and recurrent predictors separate most of the rest, whereas
```

## R1 main_best.tex
OLD:
```
During training, rotated rooms are first
pulled toward a shared code and only later separated (Supplementary Information).
```
NEW:
```
During training, the variance that differs
between rotated rooms first shrinks and only later grows, while the room becomes more decodable
throughout (Supplementary Information).
```

## L1 main_best.tex
OLD:
```
of a compartment for seconds \citep{keinath2020}
```
NEW:
```
of a compartment for at least $5$\,s \citep{keinath2020}
```

## D1 main_best.tex
OLD:
```
makes rotated rooms as hard as translated ones.
```
NEW:
```
makes rotated rooms almost as hard as translated ones.
```

## S1 supplementary.tex
OLD:
```
All three predict the next view from the
current view and the movement signals, which is next-step prediction
```
NEW:
```
All three predict the next view from the
current view, the current movement signals and the next heading and speed, which is next-step prediction
```

## S2 supplementary.tex
OLD:
```
their validation loss still fell by $26\%$ and $25\%$ over the last quarter of training.
```
NEW:
```
their mean validation loss still fell by $17\%$ and $16\%$ between steps $23{,}000$ and $30{,}000$. The
transformer's lower loss is compared with these unconverged networks.
```

## S3 supplementary.tex
OLD:
```
Loss: mean training loss over the preceding $1{,}000$ steps.}
```
NEW:
```
Seven of the ten checkpoints are shown (all are in \texttt{training\_dynamics\_rooms.csv}). These are
the replicate two-room networks of the value readouts, not the networks of the main-text two-room
figure.}
```
