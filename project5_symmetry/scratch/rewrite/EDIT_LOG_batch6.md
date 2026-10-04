# Edit log, batch 6 (2026-10-04, branch close-paper)

Register section 3, items 5 (objective claims), 4 (SI topology captions), 9 (within-episode phase).
Numbers: see apply_edits_batch6.py docstring. Tags: CLAIM = claim changes (approved 2026-10-04).

## B6-01 [CLAIM] main_best.tex
OLD:
```
What breaks the account is reconstruction, not prediction. A matched autoencoder discards the compass,
```
NEW:
```
What breaks the account is reconstructing the current view instead of predicting the next one. A
matched autoencoder discards the compass,
```

## B6-02 [CLAIM] main_best.tex
OLD:
```
It is built only under a
\emph{predictive} objective, since a matched reconstruction objective folds every encoding alike, and
```
NEW:
```
Of the objectives tested, only
prediction builds it: a matched objective that reconstructs the current view folds every encoding
alike, and
```

## B6-03 [CLAIM] main_best.tex
OLD:
```
where a reconstruction objective leaves it far below
```
NEW:
```
where reconstructing the current view leaves it far below
```

## B6-04 [CLAIM] main_best.tex
OLD:
```
and one step is enough. Everything downstream, the ceiling, the replay, and the lesion effects, is
therefore not a property of a network that happens to also predict. It is what a fixed architecture
does \emph{because} the objective is prediction.
```
NEW:
```
and one step is enough. The control has a limit. Because the target at $k=0$ is also part of the
input, the task needs no memory, so the result shows that an objective solvable without memory leaves
the compass unused; it does not separate prediction from other objectives that need memory. We tried
one, reconstructing the view seen $d = 1$ or $3$ steps earlier, and it formed no map (spatial
representational similarity $0.164$--$0.180$ across encodings, $n = 6$ each, below untrained networks
in the same arena at $0.243$, $n = 5$; Supplementary Information), so it cannot answer the question.
Among the objectives tested, everything downstream, the ceiling, the replay, and the lesion effects,
appears only when the objective is prediction.
```

## B6-05 [CLAIM] main_best.tex
OLD:
```
and it is a property of \emph{prediction} (under reconstruction the compass is
inert, Table~\ref{tab:horizon}).
```
NEW:
```
and, among the objectives tested here, it needs \emph{prediction} (reconstructing the
current view leaves the compass inert, Table~\ref{tab:horizon}).
```

## B6-06 [CLAIM] main_best.tex
OLD:
```
The fold is therefore decodable-but-drifting: the
network keeps a locally coherent orbit-frame for a window after an episode starts, which
attenuates toward the steady-state floor rather than vanishing at the first step (an instantaneous
fold) or never appearing at all (a code with no phase information to lose).
```
NEW:
```
The label $z$ is unchanged when a trajectory is
replaced by its half-turn image, so decoding it does not conflict with an exact fold: it reads whether
the agent is still in the half of the arena where the episode began, a property of the path rather
than of the absolute position. The network keeps this relative frame for a window after an episode
starts, and the frame attenuates toward the steady-state floor rather than vanishing at the first step
or never appearing at all.
```

## B6-07 [CLAIM] supplementary.tex
OLD:
```
This is consistent
with the persistent-homology analysis, which does not recover the arenas' loop topology (main
text, Limitations): the code is metrically organised well before, and without ever cleanly
acquiring, the arena's topology.}
```
NEW:
```
We do not read topology
from these networks: a persistent-homology readout on six principal components recovers the correct
first Betti number in only $15$ of $45$ ideal place codes of known topology
(\texttt{b1\_readout\_groundtruth.csv}).}
```

## B6-08 [CLAIM] supplementary.tex
OLD:
```
the manifolds nonetheless remain
moderately high-dimensional (intrinsic dimension $5$--$7$), consistent with the persistent-homology
result that a single loop is recoverable but higher-genus topology is not.
```
NEW:
```
the manifolds nonetheless remain
moderately high-dimensional (intrinsic dimension $5$--$7$).
```

# Addendum (same day): B6-09, B6-10

## B6-09 [CLAIM] main_best.tex
OLD:
```
in the same arena at $0.243$, $n = 5$; Supplementary Information), so it cannot answer the question.
```
NEW:
```
in the same arena at $0.243$, $n = 5$), and all four encodings read at chance on orbit phase
($0.500$--$0.506$; Methods), so it cannot answer the question.
```

## B6-10 [FIX] main_best.tex
OLD:
```
\paragraph{Within-episode phase.}
```
NEW:
```
\paragraph{Delayed reconstruction.} To test an objective that needs memory without prediction, the
target at step $t$ is the view at step $t-d$ ($d = 1$ or $3$, $k = 0$), so the network must hold a past
view but never infers one it has not seen (\texttt{experiments/run\_delay\_recon.py}). Data, encodings,
seeds and training are those of the $C_2$ sweep ($n = 6$ per encoding and delay); for $t < d$ the target
is the first view. Map quality is the spatial representational similarity, the correlation between
neural and Euclidean distance (Supplementary Information): $0.164$--$0.180$ across encodings and delays,
against $0.243$ for untrained networks in the same arena ($n = 5$; \texttt{srsa\_reference.csv}). Orbit
phase, decoded with trajectories held out, reads $0.500$--$0.506$ for every encoding at both delays.

\paragraph{Within-episode phase.}
```
