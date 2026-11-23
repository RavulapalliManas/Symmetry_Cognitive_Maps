# Part 1: symmetry in its kinds (derivations and oracle checks)

Derivations for Part 1 of `docs/brief_full_paper_20261120.md`. Code: `harmonic.py` (section 1),
`rd_boundary.py` (section 3), `run_checks.py` (driver); worlds in
`project7_retention/pomdp/symmetry_worlds.py`; measures in `project7_retention/analysis/symmetry_part1.py`.
Tests: `tests/project7_retention/test_symmetry_part1.py`. Results:
`cpu-angad:~/symm/results/project7/part1_20261120/` (`theory/harmonic.jsonl`, `theory/rd.jsonl`,
`sheets/sheets.jsonl`). Every number below is read from those files; the file is named with it.

Definitions used throughout. Two states are predictively equivalent when, under the policy, every future
stream of every channel (inputs included) has the same distribution from both. The check is probabilistic
bisimulation (Larsen and Skou 1991) of the policy chain with labels equal to the emission code of every
state channel (`derived.bisimulation`, `derived.emission_code(include_inputs=True)`). A symmetry latent's
twins are the states it pairs (`Latent.base`).

## 1. The head-direction harmonic quotient

Setup. A state is $s = (p, h)$: cell $p$, heading $h \in \mathbb{Z}_H$ ($H = 4$ on the square lattice,
$H = 6$ on the hexagonal one). The rotation by $k$ heading steps acts as $\rho_k(p, h) = (R_k p, h + k)$.
The arena group $G_A$ holds the $k$ for which $\rho_k$ maps the cell set onto itself, commutes with every
transition ($\rho_k T_a = T_a \rho_k$; a rotation keeps left and right) and keeps the view,
$o(\rho_k s) = o(s)$. The head-direction input is

$$
u(h) = (\cos n\theta_h, \sin n\theta_h), \qquad \theta_h = 2\pi h / H .
$$

Claim. $u(h + k) = u(h)$ exactly when $nk \equiv 0 \pmod H$, so the input keeps the rotations

$$
G_{hd} = \{ k \in \mathbb{Z}_H : nk \equiv 0 \ (\mathrm{mod}\ H) \}, \qquad |G_{hd}| = \gcd(n, H).
$$

Let $G_q = G_A \cap G_{hd}$. If the policy satisfies $\pi(a \mid \rho_k s) = \pi(a \mid s)$ (the random
walk does), then for $k \in G_q$ the process started at $\rho_k s$ is the image under $\rho_k$ of the
process started at $s$. Every channel takes equal values on $s$ and $\rho_k s$, so the two observation
streams have one distribution: $s$ and $\rho_k s$ are predictively equivalent. The predictive map is then
at most the quotient of the state space by $G_q$. The converse (no further merging) is not a theorem; it
depends on the views separating everything else, and the check counts it.

Consequences.

- Four headings: $n = 1, 2, 4, 6$ give $|G_{hd}| = 1, 2, 4, 2$. So $n = 6$ is the same input as $n = 2$
  (`test_square_harmonic6_equals_harmonic2`).
- A C6 or C3 arena cannot exist on the square lattice: a lattice rotation has order 1, 2, 4 or 6, and
  only 1, 2 and 4 preserve the square lattice (crystallographic restriction). The nearest construction is
  the hexagonal lattice with 6 headings (`hex_arena`).
- On the square lattice every subgroup of $\mathbb{Z}_4$ lies in one chain, so "intersection" and "the
  smaller group" predict the same quotient. On the hexagonal lattice they do not: $C_2 \cap C_3 = C_1$.
  The worlds hex C2 with $n = 3$ and hex C3 with $n = 2$ are the discriminating cells.
- The ideal observer's late bound on the arena's $C_m$ label is $1 / |G_q \cap C_m| = 1/\gcd(|G_q|, m)$.

Oracle check (`theory/harmonic.jsonl`, 51 worlds: square s1, s2, s4 x full, axis, parity, const,
harmonic 1, 2, 4, absent, harmonic 1 with noise 2; hex C1, C2, C3, C6 x harmonic 1, 2, 3, 4, 6, absent;
random walk). In 51 of 51 worlds the bisimulation blocks equal the $G_q$ orbits: no orbit pair split and no
extra merge. The late bound ($t \ge 150$, 200 paths of 200 steps, n = 10,200 steps per world) equals
$1/\gcd(|G_q|, m)$ in every world with a symmetry latent. In the two discriminating hex cells $G_q$ is
trivial and the bound is 1.0000.

What this check does not test. The views of these arenas are rich: bisimulation converges within 2
rounds. The check confirms the group computation and its implementation; it is not a test of a learner.

## 2. Undetectable against detectable symmetries

A rotation maps every egocentric view to an equal view: its twins are view-identical (invariance is
possible). A reflection maps a view to its left-right mirror image: in the mirror arena the view of every
mirror twin is the exact lateral flip of the view of its partner (648 of 648 pairs, maximum difference 0).
The twins are then distinguishable (`sheets/sheets.jsonl`: 0 of 648 mirror pairs predictively equivalent,
bound 0.9945), but the futures are related by one fixed linear map (the pixel flip $F$). Under a policy
with $\pi(\mathrm{left} \mid s) = \pi(\mathrm{right} \mid g s)$ the defect

$$
\delta_k = \frac{1}{D}\, \mathbb{E}_{(s, gs)} \left\| (P^k O)(g s) - F (P^k O)(s) \right\|^2
$$

is zero (3.7e-34 at $k = 1$, the rounding floor). A code that follows the predictive futures is then
equivariant: codes at mirrored places are related by one linear map, with eigenvalues near $+1$ and $-1$
(the Y2 measure). A turning bias $b$ (left $0.15(1 + b)$, right $0.15(1 - b)$) breaks the relation
because a reflection swaps left and right: $\delta_1$ = 3.8e-4, 1.5e-3, 3.5e-3, 6.1e-3 at $b$ = 0.25,
0.5, 0.75, 1 (Y5). A rotation keeps left and right, so the half-turn twins of arena s2 stay equivalent at
$b = 1$ (648 of 648 pairs, bound 0.5000): the control.

A home base fixed in one corner (Y5b, C4 arena, uninformative heading) breaks the quarter turn through
behaviour alone, because the return trip reads the absolute position. No exact bound exists: the rodent
policy is not Markov in the world state. The world-level check is the twin test of the Part 4 workstream
(`cpu-angad:~/symm/results/project7/part4_20261120/leak_v5/leak.json`, rows hd_const, quarter_turn; job exit 0,
peak 554 MB). With the corner home, 200 of 200 twin path pairs take different actions (6,725 steps compared
up to the divergence); with the home at the start cell, 0 of 200 pairs differ (40,000 steps compared). The
mutual information between action and quarter-turn member, beyond a path-permutation null (300 paths of
200 steps, n = 60,000 steps), is 0.0525 bits (p = 0.005) for the corner home. Two arms show a small excess
that the exact twin test does not: the default rodent policy (0.0006 bits, p = 0.015) and the rodent policy
without wall running (0.0006 bits, p = 0.020). The Part 4 workstream attributes these to the path null not
being exact in this arena; the twin test is the decisive check. The random walk shows no excess
(p = 0.254). The numbers above ran under rodent.py f22d7805. Y5b trains under the frozen rodent.py 327c181b
(7 lines added, no function body changed, per the Part 4 workstream). The twin test rerun under 327c181b
(`part4_20261120/leak_v6_frozen/twin_arena_c4_hd_const.json`, exit 0, seed 0) gives the same counts: 0 of
200 pairs for the default rodent (40,000 steps) and 200 of 200 for the corner home (6,725 steps; the median
pair diverges at step 28). Cite this file for the trained version.

The rectangle has both kinds. Its `mirror` label (left or right of the axis) has bound 0.5000, because the
undetectable half turn also swaps left and right; the label that isolates the reflection is
`reflection_class` (bound 0.9806).

Symmetry in time (Y6). On a one-cell-wide linear track the half turn about the track centre maps outbound
travel at $x$ onto inbound travel at $L + 1 - x$ with equal views, so under an uninformative heading
these twins are equivalent (36 of 36 pairs, bound 0.5000). On the loop track the corresponding relation
is a reflection: clockwise and counter-clockwise travel see mirror-image views (0 of 64 mirror pairs
equivalent, bound 0.9974).

## 3. Approximate symmetry: the rate-distortion boundary

Setting. Twin situations A and B (Y4: `last_room` of the graded_lag world) differ in a cue of strength
$\mu$ (cue $+\mu$ for A, $-\mu$ for B, noise $\sigma_0$; $d' = 2\mu/\sigma_0$) and in a later payoff. At
a prediction step let $b_A, b_B$ be the ideal observer's posteriors and $f_A, f_B$ the predicted next
observations. The reset belief splits each twin class in half (the twins have equal priors and equal
likelihoods there), so the oracle's one-step value is

$$
V_1 = \frac{1}{D} \left\| \tfrac{1}{2}(b_A - b_B)(f_A - f_B) \right\|^2 = x^2,
\qquad x = \tfrac{1}{2}(b_A - b_B)\, \frac{\|f_A - f_B\|}{\sqrt D} .
$$

Rate-distortion. A predictive map trained on squared error that merges A and B predicts the reset
prediction; its excess loss is $V_1$. Take the squared-error rate-distortion problem over the points
$x$ (one per prediction step) at temperature $\tau$, the price of one nat of code per predicted dimension.
Deterministic annealing (Rose 1998) with two codewords $\pm y$ gives the fixed point

$$
y = \mathbb{E}\!\left[ x \tanh\!\left( \frac{2 x y}{\tau} \right) \right].
$$

Linearising at $y = 0$ gives $y = (2\mathbb{E}[x^2]/\tau)\, y$. The merged code ($y = 0$) is stable exactly
when

$$
\tau \ge \tau_c = 2\,\mathbb{E}[x^2] = 2\,\bar V_1, \qquad \text{that is} \qquad \bar V_1 \le V^* = \tau / 2 .
$$

Above the boundary the split amplitude grows as $\sqrt{\kappa - 1}$ near $\kappa = \bar V_1 / V^* = 1$
(for two points, $m = \tanh(\kappa m)$). Merging stops paying when the distinction's value exceeds
$V^*$.

Delay. Rate-distortion has no clock. The delay enters through learning: L5 (`theory/minimal/NOTES.md`,
section 5) found that the split time depends on value $v$ and delay $D$ only through $v / 10^{h(D)}$,
with $h$ rising in $D$. A learner with a fixed training budget therefore has an effective price that
rises with delay, and the boundary becomes

$$
V^*(D) = V^*_0 \, 10^{h(D)} .
$$

For small cue strength $\bar V_1 \propto \mu^2$, so the boundary cue strength scales as
$\mu^*(D) \propto 10^{h(D)/2}$.

Oracle checks (`theory/rd.jsonl`, graded_lag, $\sigma_0 = 0.5$, $L$ = 2 and 16, 2 batches of 200 paths of
1,000 steps, 217 to 223 prediction steps per world):

- $x^2 = V_1$ at every prediction step, maximum difference 6.5e-19.
- $\bar V_1$ is quadratic at small strength: it rises 3.82-fold from $\mu$ = 1/16 to 1/8 at $L = 2$
  (4 for an exact square), and saturates above $d' = 4$.
- $\bar V_1$ at the prediction step does not depend on the delay: 1.117e-5 at $L = 2$ and 1.078e-5 at
  $L = 16$ ($\mu$ = 1/16). So $L$ moves the delay and not the value, as the theory's test needs.
- Annealing on the sample points reproduces the closed form within 0.2% when the closed form uses the
  sample centroid ($2\,\mathrm{Var}(x)$; the merged codeword of a sample is its centroid). On two planted
  points the annealed threshold equals $2a^2$ within 1.3e-4 relative
  (`test_critical_tau_of_two_points_is_twice_the_squared_half_distance`).

Prediction for Y4 (registered in `project7_retention/predictions/Y4.json`): the network's separation of
A and B rises with cue strength from merged to separate, and the boundary is at a larger cue strength at
$L = 16$ than at $L = 2$. The size of the shift needs the map from L5's model delay ($D$ = 0 to 8) to world
lags, which is not decided (ledger section 27); the direction is the prediction.

Limits.

- The rate-distortion step assumes that the network's training acts like an optimal coder at some price
  $\tau$. That is a model of the learner, not a derived property of gradient descent.
- The delay law is borrowed from L5, which holds for the aligned start of a linear model; its random start
  agreed in 34 of 257 cells (ledger section 27).
- The rd job ran with an earlier annealing criterion (a fixed split tolerance, replaced by linear
  stability after the job started). The closed form is exact; the annealed column is the numerical
  cross-check only, and its agreement with the centred closed form is stated above.

## 4. Across the senses: the delay-weighted intersection

Statement. Let $G_c$ be the symmetries that sense $c$ keeps, and for a symmetry $g$ broken by $c$ let
$V_c(g)$ and $D_c(g)$ be the oracle's value and delay of the distinction $c$ carries. By section 3 the map
separates the $g$-twins when some sense carries the break with value above the delay-dependent boundary:

$$
G_{\mathrm{map}} = \bigcap_{c \,:\, V_c > V^*(D_c)} G_c, \qquad V^*(D) = V^*_0\, 10^{h(D)} .
$$

The senses differ in when their evidence arrives (delay), not in kind. A sense whose break has
$V_c = 0$ drops out of the intersection at every delay.

Three boundary cases, from the Y3 oracle table (`project7_retention/reports/data/y3_s2_oracle_pool.csv`,
senses workstream, 28 rows; values recomputed from the file on 20 November 2026):

- A break carried only by an input sense has no value. With the floor or the odour as input only (vision
  symmetric) the bound is above chance (0.7985 floor, 0.4462 odour, against 0.25), but $V_5$ is 1.60e-33
  and 1.58e-33: the twins differ in what the learner sees, not in anything it is trained to predict. The
  value level, not the equivalence level, merges them; no delay is defined.
- A break present in the current input needs no memory. The oracle's value is the gain from remembering
  the latent beyond the current likelihood (the reset keeps $L_t$, section 3 of oracle.py), so $V = 0$
  whenever the current input already separates the twins. The C1 tint has bound 0.9999, $V_1 = 0$ and 0
  payoff onsets: a zero-value case in the input, with no delay defined. The map can separate such twins
  through its input without retention. The delay-0 case that carries value is the floor ($V_5$ = 6.20e-4,
  mean secondary delay 0.0; corrected 20 November 2026, senses workstream).
- Path integration alone is a zero-value break, not a delay-0 one. In the two self-motion worlds (heading
  integrated from self-motion, drift 0.05 and 0.2: `predictions/Y3.json`, entries y3_selfmotion_n1 and
  y3_selfmotion_n2) the latent `quarter_turn_pi` pairs $(s, e)$ with $(g s, e + 1)$, where $e$ is the
  heading error and $g$ the quarter turn. Twins have equal views and equal heading readings
  ($h + e = (h - 1) + (e + 1)$; `layouts.with_pi_twin`), so their predicted futures are identical and
  $V_5$ = 2.19e-33 and 1.82e-33. The bound of 1.0000 comes from the start alone: error 0 breaks the
  pairing, and deterministic moves keep the twin known after that (`test_path_integration_twin`: bound 1
  and $V_5 < 10^{-20}$). An earlier version of this section placed these worlds in the delay-0 case; that
  was wrong (correction from the senses workstream, checked against the code, 20 November 2026).
- Senses whose break is a prediction target have value and a delay. Over the 13 such Y3 worlds, $V_5$
  runs from 3.17e-6 to 6.20e-4, and the mean secondary delay at the payoff onsets runs from 0.0 to 0.49
  steps (floor), 12.6 to 16.8 (odour), 17.3 to 24.6 (wall on contact) and 35.7 (vision patch). The median
  delay is 0 in the floor and odour worlds, so the mean is the ordering statistic.

Confound and its control. Across the Y3 senses the bound and the delay move together: the floor has the
highest bound (0.6782 to 0.7985) and the shortest delay. The 9 S2 cue-lag worlds (vision, touch and odour
at L = 8, 16, 32) hold the cue bound between 0.8952 and 0.9052 while the mean delay runs from 7.0 to 32.1
steps, so they test the delay term with the bound held.

Matched-bound arm (Y3b; `project7_retention/predictions/Y3b.json`, `reports/data/y3b_matched.csv`, 4 rows;
bound on `quarter_turn` over 100,500 steps each, calibrated to 0.44 plus or minus 0.01). The bound is held
across senses: floor 0.4353, wall 0.4394, odour 0.4397, vision patch 0.4480. The mean secondary delay is
0.0 (floor), 13.49 (odour), 16.44 (wall) and 35.68 (vision patch) steps. Three limits on what it can show:

- The odour-wall order depends on the lag definition. The mean secondary lag puts odour first (13.49
  against 16.44); the primary median puts wall first (9.0 against 28.0). Only the two ends, floor
  shortest and vision patch longest, are robust to the definition.
- Value is not matched. $V_5$ varies 8.47-fold across the four worlds (1.13e-5 floor, 2.65e-5 wall,
  3.05e-5 odour, 3.60e-6 vision patch). The vision patch has both the longest delay and the lowest value,
  so its point confounds delay with value; the shift law of section 3 predicts both push the same way.
- The floor has no primary-lag event (no KL above 0.01 nats at an onset), so its primary delay is undefined.
