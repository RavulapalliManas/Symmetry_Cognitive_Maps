# Edit log, batch 3 (2026-10-04, branch close-paper)

Register section 3, items 1 and 3: the C2/C4 phase residual and the phase tables.
Numbers: analysis/batch3_phase_stats.py -> scratch/rewrite/batch3_stats.txt; leak and power
values from checks/leak_mechanism.txt, labelnoise_*.csv, Report/data/e1_mirror_untrained.csv.
Tags: NUMBER = value update, same claim; CLAIM = claim strength changes (approved 2026-10-04).

## B3-01 [NUMBER] main_best.tex
OLD:
```
image in the $C_1$ arena, at $0.966$.
```
NEW:
```
image in the $C_1$ arena, at $0.960$.
```

## B3-02 [NUMBER] main_best.tex
OLD:
```
\caption{Orbit-phase decoding accuracy (chance $=0.500$). $n=10$ per cell for s1 and s2,
$n=8$ for s4.}
```
NEW:
```
\caption{Orbit-phase decoding accuracy (chance $=0.500$), with whole trajectories and whole orbits
held out of the decoder's training (Methods). $n=10$ networks per cell for s1 and s2, $n=8$ for s4.}
```

## B3-03 [NUMBER] main_best.tex
OLD:
```
s1 ($C_1$, no symmetry) & 0.981 & 0.972 & 0.971 & 0.966 \\
s2 ($C_2$)              & 0.978 & 0.955 & \textbf{0.552} & \textbf{0.552} \\
s4 ($C_4$)              & 0.984 & 0.933 & \textbf{0.544} & \textbf{0.521} \\
```
NEW:
```
s1 ($C_1$, no symmetry) & 0.967 & 0.963 & 0.964 & 0.960 \\
s2 ($C_2$)              & 0.967 & 0.952 & \textbf{0.501} & \textbf{0.502} \\
s4 ($C_4$)              & 0.970 & 0.917 & \textbf{0.505} & \textbf{0.506} \\
```

## B3-04 [NUMBER] main_best.tex
OLD:
```
$\approx0.97$) but separate completely in $C_2$ (\textit{parity} $0.955$, \textit{axis} $0.552$;
```
NEW:
```
$\approx0.96$) but separate completely in $C_2$ (\textit{parity} $0.952$, \textit{axis} $0.501$;
```

## B3-05 [NUMBER] main_best.tex
OLD:
```
by $0.403$ in phase accuracy ($0.552$ against $0.955$).
```
NEW:
```
by $0.451$ in phase accuracy ($0.501$ against $0.952$).
```

## B3-06 [NUMBER] main_best.tex
OLD:
```
($\Delta = 0.000$, $p = 0.97$).
```
NEW:
```
($\Delta = -0.001$, $p = 0.39$).
```

## B3-07 [CLAIM] main_best.tex
OLD:
```
\textit{const}, the only $C_4$-invariant encoding, falls to the $C_4$ floor
($0.275$, just above $0.250$). \textit{axis}, invariant under $C_2$ but not $C_4$, falls only to the
$C_2$ ceiling of $0.5$ ($0.482$). The non-invariant encodings stay high. The folded values sit a few
percent above their predicted floors rather than exactly on them, and that residual is real signal
rather than decoder bias: across networks, $C_2$ phase accuracy under \textit{axis} is $0.552$ against
its floor of $0.500$ (one-sample $t$-test, $t(9) = 34.8$, $p = 6.6\times10^{-11}$, $n = 10$), and
under \textit{const} $0.552$ ($t(9) = 35.2$, $p = 6.0\times10^{-11}$). The fold is very close to, but
not exactly, complete. The decisive quantity for the account is which floor each encoding falls to,
not the residual's exact size (Discussion).
```
NEW:
```
\textit{const}, the only $C_4$-invariant encoding, falls onto the $C_4$ floor ($0.248$ against
$0.250$; one-sample $t(7) = -1.36$, $p = 0.22$, $n = 8$). \textit{axis}, invariant under $C_2$ but not
$C_4$, falls only to its ceiling of $0.5$ ($0.472$): a code folded onto the $C_2$ quotient can still
tell the two $C_2$ cosets apart, and no more. The non-invariant encodings stay high. In the $C_2$ arena
the folded codes sit on their floor as well: $C_2$ phase accuracy is $0.501$ under \textit{axis}
($t(9) = 0.39$, $p = 0.70$, $n = 10$) and $0.502$ under \textit{const} ($t(9) = 1.26$, $p = 0.24$).
A decoder near chance cannot by itself show that a fold is exact, but here the inputs do. Under
\textit{axis} and \textit{const}, a trajectory and its half-turn image present identical views and
identical encoded actions, so from the same initial state the network passes through identical hidden
states, whatever its weights. The trained networks confirm it: the largest state difference across
mirrored trajectories is $0.000$ ($n = 10$ per encoding; Methods). The $C_2$ fold is exact.
```

## B3-08 [NUMBER] main_best.tex
OLD:
```
\caption{$C_4$ four-way phase decoding in the s4 arena (chance $= 0.250$); $n = 4$ networks per encoding.}
```
NEW:
```
\caption{$C_4$ four-way phase decoding in the s4 arena (chance $= 0.250$), with whole trajectories and
whole orbits held out of the decoder's training (Methods); $n = 8$ networks per encoding.}
```

## B3-09 [NUMBER] main_best.tex
OLD:
```
\textit{full}   & none          & 0.918 & --- \\
\textit{parity} & none          & 0.860 & --- \\
\textit{axis}   & $C_2$ only    & \textbf{0.482} & 0.500 \\
\textit{const}  & $C_2$ and $C_4$ & \textbf{0.275} & 0.250 \\
```
NEW:
```
\textit{full}   & none          & 0.945 & --- \\
\textit{parity} & none          & 0.855 & --- \\
\textit{axis}   & $C_2$ only    & \textbf{0.472} & 0.500 \\
\textit{const}  & $C_2$ and $C_4$ & \textbf{0.248} & 0.250 \\
```

## B3-10 [NUMBER] main_best.tex
OLD:
```
Ceilings are the group-theoretic predictions, not fits. $n = 4$ networks per encoding.}
```
NEW:
```
Ceilings are the group-theoretic predictions, not fits. Trajectories and orbits held out of the
decoder's training (Methods); $n = 8$ networks per encoding.}
```

## B3-11 [NUMBER] main_best.tex
OLD:
```
\textit{const} networks), and its four-way phase accuracy of $0.275$ sits at the $C_4$ chance floor.
```
NEW:
```
\textit{const} networks), and its four-way phase accuracy sits on the $C_4$ chance floor
($0.248$, Table~\ref{tab:c4}).
```

## B3-12 [NUMBER] main_best.tex
OLD:
```
with our decoder, which puts the same networks at $0.482$, the $C_2$ ceiling.
```
NEW:
```
with our decoder, which puts \textit{axis} networks in this arena at $0.472$, under the $C_2$
ceiling (Table~\ref{tab:c4}).
```

## B3-13 [NUMBER] main_best.tex
OLD:
```
and yet orbit phase there stays
decodable at $0.971$.
```
NEW:
```
and yet orbit phase there stays
decodable at $0.964$ (Table~\ref{tab:phase}).
```

## B3-14 [NUMBER] main_best.tex
OLD:
```
and it predicts the trained networks to a mean absolute error of $0.031$ across the twelve cells
```
NEW:
```
and it predicts the trained networks to a mean absolute error of $0.024$ across the twelve cells
```

## B3-15 [NUMBER] main_best.tex
OLD:
```
arena \textit{axis} reaches $0.971$ rather than $1.000$ because $6.6\%$ of states there are
\emph{accidentally} observationally identical to their $C_2$ partner, putting the bound at $0.967$.
\textit{axis} and \textit{const} sit exactly on it.
```
NEW:
```
arena \textit{axis} reaches $0.964$ rather than $1.000$ because $6.6\%$ of states there are
\emph{accidentally} observationally identical to their $C_2$ partner, putting the bound at $0.967$.
\textit{axis} and \textit{const} ($0.960$) sit just under it.
```

## B3-16 [NUMBER] main_best.tex
OLD:
```
predicts; the mean absolute error across the twelve cells is $0.031$.
```
NEW:
```
predicts; the mean absolute error across the twelve cells is $0.024$. Measured values are the
leak-free decoding of Table~\ref{tab:phase}.
```

## B3-17 [NUMBER] main_best.tex
OLD:
```
s1 & \textit{full} / \textit{parity} & 1.000 & 1.000 & 0.981 / 0.972 \\
s1 & \textit{axis} / \textit{const}  & 0.934 & 0.967 & 0.971 / 0.966 \\
s2 & \textit{full} / \textit{parity} & 1.000 & 1.000 & 0.978 / 0.955 \\
s2 & \textit{axis} / \textit{const}  & 0.000 & 0.500 & 0.552 / 0.552 \\
s4 & \textit{full} / \textit{parity} & 1.000 & 1.000 & 0.984 / 0.933 \\
s4 & \textit{axis} / \textit{const}  & 0.000 & 0.500 & 0.544 / 0.521 \\
```
NEW:
```
s1 & \textit{full} / \textit{parity} & 1.000 & 1.000 & 0.967 / 0.963 \\
s1 & \textit{axis} / \textit{const}  & 0.934 & 0.967 & 0.964 / 0.960 \\
s2 & \textit{full} / \textit{parity} & 1.000 & 1.000 & 0.967 / 0.952 \\
s2 & \textit{axis} / \textit{const}  & 0.000 & 0.500 & 0.501 / 0.502 \\
s4 & \textit{full} / \textit{parity} & 1.000 & 1.000 & 0.970 / 0.917 \\
s4 & \textit{axis} / \textit{const}  & 0.000 & 0.500 & 0.505 / 0.506 \\
```

## B3-18 [CLAIM] main_best.tex
OLD:
```
\caption{Orbit-phase decoding in the $C_2$ arena as a function of prediction horizon $k$
(chance $= 0.500$, $n = 6$ per cell).}
```
NEW:
```
\caption{Orbit-phase decoding in the $C_2$ arena as a function of prediction horizon $k$
(chance $= 0.500$, $n = 6$ per cell), with the decoder that holds out orbits but not trajectories
(Methods). That decoder reads above chance on codes with no phase information ($0.550$--$0.584$ on
untrained networks whose mirrored states are identical), so values near $0.54$ do not indicate phase
information.}
```

## B3-19 [NUMBER] main_best.tex
OLD:
```
Relative to the clean
networks the separation narrows only slightly
```
NEW:
```
Relative to the clean
networks, read with the same orbit-held-out decoder (Methods), the separation narrows only slightly
```

## B3-20 [NUMBER] main_best.tex
OLD:
```
arena it falls to chance ($0.526$, $n=10$):
```
NEW:
```
arena it falls to chance ($0.526$, $n=10$; $0.504$ in a replicate sweep with trajectories also held
out, $n=10$, Methods):
```

## B3-21 [NUMBER] main_best.tex
OLD:
```
\textit{parity}, the same one bit, phase decoding reads $0.552$ and $0.955$ (a difference of
```
NEW:
```
\textit{parity}, the same one bit, phase decoding with the orbit-held-out decoder (Methods) reads
$0.552$ and $0.955$ (a difference of
```

## B3-22 [CLAIM] main_best.tex
OLD:
```
The few-percent residual above the floor is not explained by the inputs: Table~\ref{tab:bound}'s distinguishable fraction is exactly $0.000$ for \textit{axis} and \textit{const} in $C_2$, so the observations are \emph{exactly} bisimilar. Finite training cannot produce it either, because a network's state is a fixed function of its inputs and its random initial state, and neither distinguishes a trajectory from its mirror image. Its source is not identified here; the residual sits near the quotient ceiling rather than the un-quotiented one (Table~\ref{tab:phase}).
```
NEW:
```
The fold is therefore exact. Table~\ref{tab:bound}'s distinguishable fraction is exactly $0.000$ for \textit{axis} and \textit{const} in $C_2$, so the observations are \emph{exactly} bisimilar, and a network's state is a fixed function of its inputs and its random initial state, neither of which distinguishes a trajectory from its mirror image. With trajectories held out of the decoder's training, the folded codes read $0.501$ and $0.502$ against a floor of $0.500$ (Table~\ref{tab:phase}). The few-percent excess reported by a decoder that holds out only orbits comes from trajectory identity, not from position (Methods).
```

## B3-23 [NUMBER] main_best.tex
OLD:
```
the orbit-phase
and quotient-geometry results use the full sweep ($n=10$ per encoding in $C_1$ and $C_2$, $n=8$ in
$C_4$; $112$ networks in all), whereas the $C_4$ four-way ceiling (Table~\ref{tab:c4}) and the
per-network fold and lesion analyses
```
NEW:
```
the
quotient-geometry results use the full sweep ($n=10$ per encoding in $C_1$ and $C_2$, $n=8$ in $C_4$;
$112$ networks in all); Tables~\ref{tab:phase}, \ref{tab:c4} and~\ref{tab:bound} and
Figs.~\ref{fig:dissoc} and~\ref{fig:ceiling} use a replicate of that sweep trained from new seeds (same
sizes; see Orbit-phase decoding); and the per-network fold and lesion analyses
```

## B3-24 [CLAIM] main_best.tex
OLD:
```
We checked directly whether this pipeline is itself biased, since a 500-dimensional feature decoded
by 5-fold \texttt{GroupKFold} over only 162 orbit groups is a regime where an improperly validated
decoder could read above chance on a truly invariant code. The standardiser is fit on the training
fold only (never on the pooled data before the split), and no other preprocessing step (no PCA, no
whitening, no cross-validated regularisation strength) touches held-out rows before scoring, so
there is no pre-split leakage in the code. We also ran the decoder on a synthetic code matched to
this exact regime, 500 dimensions, 162 $C_2$ orbits, 20{,}000 rows, constructed to be exactly
invariant to phase by hand: it reads $0.498$, indistinguishable from the nominal $0.500$. The
decoder is therefore unbiased in the regime this paper uses it in. The $k{=}0$ full-compass
condition's $0.536$ and every folded network's $0.52$--$0.56$ (Table~\ref{tab:phase}) are not,
consequently, a decoder artefact to be read against as an empirical floor; they are real signal in
the trained networks themselves, a small residual above nominal chance that the one-sample tests in Results show is not noise. Its source is not identified (Discussion).
```
NEW:
```
Holding out orbits is not enough when the code carries the identity of a trajectory. A trajectory
stays in one half of the arena for long stretches (the phase is unchanged after $25$ steps with
probability $0.797$), and a recurrent state carries a fingerprint of its own history, so a decoder can
learn which trajectory a state came from and carry that trajectory's usual phase to held-out orbits.
The standardiser is fit on the training fold only, and a synthetic code built by hand to be
invariant to phase reads $0.498$. The excess above chance comes from trajectory identity. Two codes with no position information at all, a one-hot trajectory label and a
slowly drifting random vector per trajectory, read $0.771$ and $0.871$ under the orbit-held-out
decoder. Untrained networks whose mirrored hidden states are identical read $0.550$--$0.584$
(\texttt{e1\_mirror\_untrained.csv}). We therefore also hold out trajectories. Trajectories and orbits
are each split into two halves; the decoder is trained on one trajectory half restricted to one orbit
half and tested on the other trajectory half restricted to the other orbit half, and accuracy is
averaged over the four assignments. Under this scheme the two position-free codes read $0.500$ and
$0.483$, and the untrained networks $0.488$--$0.500$. Tables~\ref{tab:phase}, \ref{tab:c4}
and~\ref{tab:bound} and Figs.~\ref{fig:dissoc} and~\ref{fig:ceiling} use this scheme on a replicate
sweep: the $112$ networks of the main sweep retrained from new seeds ($n=10$ per encoding in $C_1$
and $C_2$, $n=8$ in $C_4$). The other orbit-phase values in the paper come from the orbit-held-out
decoder on the original networks. On folded codes in the replicate sweep, that decoder reads
$0.02$--$0.04$ above the leak-free value ($0.540$ against $0.501$ under \textit{axis} in $C_2$), so
we compare values only within one decoder.

The leak-free scheme has low power for weak signals. On $C_1$ networks, where phase is decodable, we
flipped each phase label with probability $0.446$ in training and test alike, which leaves an
expected accuracy near $0.55$; the scheme read $0.505$--$0.514$ ($n = 4$ networks). A reading near
$0.5$ is therefore not, by itself, evidence that a fold is exact. The evidence is the input identity.
Under \textit{axis} and \textit{const} in the $C_2$ arena, a trajectory replayed from the half-turn
image of its start, with the same egocentric actions, produces identical views and identical encoded
actions, and from the same initial state identical hidden states (largest difference $0.000$ in every
trained network, $n = 10$ per encoding; \texttt{analysis/e1\_mirror\_test.py}). The trajectory
generator is itself symmetric under the half-turn (start cell and heading uniform, actions independent
of position), so the states at a position and at its image follow the same distribution, and no
decoder can exceed chance in expectation. All networks are decoded on one sample of trajectories, so
the one-sample tests against a floor take the network as the unit and do not include trajectory
sampling.
```

## B3-25 [CLAIM] main_best.tex
OLD:
```
to their $1/|G|$ floor by a one-sample $t$-test where a residual is claimed.
```
NEW:
```
to their $1/|G|$ floor by a one-sample $t$-test.
```

## B3-26 [NUMBER] supplementary.tex
OLD:
```
decoding keeps a null that stays where it should ($0.971$ in $C_1$, $0.552$ in $C_2$ under \textit{axis}).
```
NEW:
```
decoding keeps a null that stays where it should ($0.971$ in $C_1$, $0.552$ in $C_2$ under \textit{axis},
with the orbit-held-out decoder; $0.964$ and $0.501$ with trajectories also held out, main text
Table~1).
```

## B3-27 [NUMBER] main_best.tex (addendum, abstract)
OLD:
```
in a symmetric arena ($p=1.1\times10^{-5}$) and are identical where there is no symmetry ($p=0.97$).
```
NEW:
```
in a symmetric arena ($p=1.1\times10^{-5}$) and are identical where there is no symmetry ($p=0.39$).
```
