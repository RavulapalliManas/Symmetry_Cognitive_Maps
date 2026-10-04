# Edit log, batch 4 (2026-10-04, branch close-paper)

Register section 3, items 2 (two-room residual) and 8 (cue sweep by effective d'); C4 mirror
identity added to batch-3 text. Numbers: see the docstring of apply_edits_batch4.py.
Tags: NUMBER = value update, same claim; CLAIM = claim changes (approved 2026-10-04);
FIX = ambiguity or undisclosed method detail. CORRECTION 2026-10-04: B4-10's old repetition p=0.88 was the
endpoint Mann-Whitney (d' 0 vs 3, p=0.878) beside the Spearman rho, not a transcription error.

## B4-01 [NUMBER]
OLD:
```
The trained networks confirm it: the largest state difference across
mirrored trajectories is $0.000$ ($n = 10$ per encoding; Methods). The $C_2$ fold is exact.
```
NEW:
```
The trained networks confirm it: the largest state difference across
mirrored trajectories is $0.000$ in every network ($n = 10$ per encoding in the $C_2$ arena, $n = 8$ in
the $C_4$ arena; Methods). The half-turn fold is exact in both arenas.
```

## B4-02 [NUMBER]
OLD:
```
(largest difference $0.000$ in every
trained network, $n = 10$ per encoding; \texttt{analysis/e1\_mirror\_test.py}).
```
NEW:
```
(largest difference $0.000$ in every
trained network, $n = 10$ per encoding; \texttt{analysis/e1\_mirror\_test.py}). The same holds for the
half-turn in the $C_4$ arena ($n = 8$ per encoding).
```

## B4-03 [CLAIM]
OLD:
```
The pure predictive code folds almost completely. A graded symmetry-breaking cue sweep, powered to
resolve a genuine information ramp, found no rate-based signature of the partial repetition reported
in rodents \citep{spiers2015}, only a small chance-exceeding residual already present with no added
cue.
```
NEW:
```
The pure predictive code folds completely, apart from a memory of the last room entry that fades
within three steps. A graded symmetry-breaking cue sweep, powered to resolve a genuine information
ramp, found no rate-based signature of the partial repetition reported in rodents \citep{spiers2015}.
```

## B4-04 [CLAIM]
OLD:
```
and the room was very nearly
undecodable even by a nearest-neighbour classifier tested on cells it had already seen: $0.515$
against a chance of $0.5$. That residual is small but real ($p = 0.008$, Wilcoxon, $n = 8$); the Discussion returns to its size and cause. On any reading the two rooms
are very close to a single map.
```
NEW:
```
and the room was very nearly
undecodable even by a nearest-neighbour classifier tested on cells it had already seen: $0.515$
against a chance of $0.5$ ($p = 0.008$, Wilcoxon, $n = 8$). That small excess reflects the path, not
the room. The classifier is trained and tested on states from the same paths, and a path stays in one
room for long stretches; in a replicate set of networks, a decoder tested only on paths it never saw
reads $0.497$ ($n = 8$; Methods). One trace of the room survives. In the first three steps after the
agent enters a room, the room decodes at $0.645$ on held-out paths, with local position balanced
between the rooms, and from the fourth step on it decodes at chance. Away from the entry, the two
rooms share one map.
```

## B4-05 [CLAIM]
OLD:
```
As in the two-room maze, those residuals are small but not
nothing ($p = 0.008$ for both, Wilcoxon, $n = 8$), and we report them as such.
```
NEW:
```
Both exceed chance ($p = 0.008$ for both,
Wilcoxon, $n = 8$), and both decoders let one path supply training and test states. In the two-room maze
that excess disappears when whole paths are held out; we did not repeat that test in the four-room
maze.
```

## B4-06 [CLAIM]
OLD:
```
against a chance of $0.25$ (dashed): a
small residual, but a reliable one ($p = 0.008$).
```
NEW:
```
against a chance of $0.25$ (dashed; $p = 0.008$
for decoders that do not hold out whole paths; Results).
```

## B4-07 [CLAIM]
OLD:
```
($0.515$ against a chance of $0.5$; the residual is small but reliable), under rotation
```
NEW:
```
($0.515$ against a chance of $0.5$; $0.497$ in replicate networks with whole paths held out,
Methods), under rotation
```

## B4-08 [CLAIM]
OLD:
```
& \citet{spiers2015} & the pure predictive model folds almost completely (repetition $+0.997$,
compartment decodable only at $0.515$ against a chance of $0.5$); a graded-cue sweep (Discussion) found no
rate-based discrimination at any cue strength and no departure of repetition from ceiling; a
small, chance-exceeding room-decode residual is present already at zero added cue
```
NEW:
```
& \citet{spiers2015} & the pure predictive model folds completely away from the room entry
(repetition $+0.997$; room decoded on held-out paths at $0.497$ against a chance of $0.5$, and at $0.645$
in the first three steps after entry); a graded-cue sweep (Discussion) found no rate-based
discrimination at any cue strength and no departure of repetition from ceiling
```

## B4-09 [CLAIM]
OLD:
```
Spiers reported repetition \emph{with} a slight rate-based discrimination; our network, given
perfectly identical rooms, keeps none, and folds to within a small residual.
```
NEW:
```
Spiers reported repetition \emph{with} a slight rate-based discrimination; our network, given
perfectly identical rooms, keeps none and, away from the room entry, folds completely.
```

## B4-10 [FIX]
OLD:
```
evenly over $d' \in \{0,\dots,3\}$ (\texttt{weakbreak\_snr.csv}). Both a generalisation and a within-trajectory room decoder
then rise smoothly with $d'$ (Spearman $\rho = 0.92$ and $0.99$, $n = 64$, $p < 10^{-25}$; $d'=0$ vs
$d'=3$, $p = 0.000155$), so the sweep tests the prediction as designed. The prediction is not borne out.
Field-shape repetition stays at ceiling across the sweep ($\approx 0.997$, $p = 0.88$, $\rho = 0.17$),
and a rate-asymmetry readout is flat throughout ($p = 0.88$, $\rho = 0.02$): no evidence of a rate-based
signal, let alone one that leads position.
```
NEW:
```
evenly over $d' \in \{0,\dots,3\}$ (\texttt{weakbreak\_snr.csv}). Training stored the views at 8-bit
precision, which rounded the tint: the networks trained on four cue levels ($d' = 0$, $0.95$, $1.90$ and
$2.85$, two nominal levels each), while evaluation used the unrounded tint (Methods). Both a
generalisation and a within-trajectory room decoder rise with the trained cue (Spearman $\rho = 0.91$
and $0.97$ against the effective $d'$, $n = 64$, $p < 10^{-25}$; nominal $d'=0$ against $d'=3$,
$p = 0.000155$), so the sweep tests the prediction as designed. Part of the rise follows the evaluation
cue rather than the trained one: within every pair of nominal levels that trained on one cue, the
higher level decodes better (within-trajectory decoder, $8/8$ networks in each pair, $p = 0.0078$).
The prediction is not borne out. Field-shape repetition stays at ceiling across the sweep
($\approx 0.997$; $\rho = 0.16$, $p = 0.19$), and a rate-asymmetry readout is flat throughout
($\rho = 0.00$, $p = 0.98$): no evidence of a rate-based signal, let alone one that leads position.
```

## B4-11 [CLAIM]
OLD:
```
Reconciliation with Spiers' partial fold has to come, in this
architecture, from the residual already present at zero added cue (generalisation room decode $0.510$,
above chance, Wilcoxon $p = 0.023$, $n = 8$), not from a graded rate-versus-position dissociation: some
trace of compartment identity survives even the perfectly-identical limit, but it does not grow into a
rate code as the cue strengthens.
```
NEW:
```
In this architecture the reconciliation with Spiers' partial fold
cannot come from a steady-state residual. At zero added cue the generalisation decoder reads $0.510$
(Wilcoxon $p = 0.023$, $n = 8$), but that decoder lets one path supply training and test states, and on
held-out paths the room decodes at chance ($0.497$, two-room networks in Results). What survives the
perfectly identical limit is the memory of the last entry, which fades within three steps, and no rate
code grows from it as the cue strengthens.
```

## B4-12 [NUMBER]
OLD:
```
near-chance floor within about ten steps ($0.51$, matching the steady-state value reported in the
main text); a corridor-memory trace is real but small and transient.
```
NEW:
```
near-chance floor within about ten steps ($0.51$, matching the main-text value for this decoder); a
corridor-memory trace is real but small and transient. A replicate set of translation networks
($n = 8$), decoded with whole paths held out of training and with local position balanced between the
rooms inside each bin, gives $0.645$ in the first three steps after entry (every network above $0.5$,
Wilcoxon $p = 0.0078$), $0.506$ in steps $3$--$9$ and $0.477$ from step $10$ on. A memoryless code
(local position only) run through the same pipeline gives $0.473$, $0.462$ and $0.461$, the floor of the
pipeline (\texttt{analysis/room\_dwell\_control.py}). Over all room-interior states, the replicate
networks decode the room at $0.497$ with whole paths held out, against $0.512$ and $0.509$ for the two
decoders of the main text, which let one path supply training and test states.
```

## B4-13 [FIX]
OLD:
```
\paragraph{CA1 reanalysis.}
```
NEW:
```
\paragraph{Graded-cue sweep.} Room B's views carry a tint $\epsilon$ against fixed per-pixel Gaussian
noise ($\sigma = 0.05$), so a single view separates the rooms with $d' = \epsilon\sqrt{N}/\sigma$ for
$N$ view pixels; eight nominal levels span $d' = 0$ to $3$, with $n = 8$ networks per level.
Training reads views from a store that holds them as 8-bit integers ($\mathrm{round}(255\,o)$), so
the tint a network trained on is $\mathrm{round}(255\epsilon)/255$ and the effective training cue is
$d'\,\mathrm{round}(255\epsilon)/(255\epsilon)$: the nominal levels $0$, $0.43$, $0.86$, $1.29$, $1.71$,
$2.14$, $2.57$ and $3.00$ train at $0$, $0$, $0.95$, $0.95$, $1.90$, $1.90$, $2.85$ and $2.85$.
Evaluation renders views in floating point with the nominal tint. We report the sweep against the
effective training cue, and the paired difference between the two nominal levels of each effective
level isolates the evaluation cue (\texttt{analysis/cue\_sweep\_effective.py}).

\paragraph{CA1 reanalysis.}
```
