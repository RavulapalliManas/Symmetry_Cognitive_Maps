# Declared before any analysis: Stage 2 on saved networks (no training). 2026-10-04.
Networks: j3_comp two-room (translation, rotation; full signal; seeds 20-27; checkpoints at 0, 250, 500, 1k, 2k,
4k, 8k, 16k, 32k, 80k steps). j6_weakbreak cue sweep (8 levels, seeds 20-25, final only).
Failures will be reported. Ceiling B comes from the separate exact-filter job (results/ceiling/).

Retention (D5), translation, final checkpoints:
R1. R(tau) is above its floor only for tau <= 3 steps after the last informative step; rho_inf <= 0.05,
    so Omega = 1 - rho_inf >= 0.95 (over-folding), if B >= 0.99 on those steps (ceiling job P2).
R2. tau_m (exponential fit) is between 1 and 5 steps.
R3. Rotation: under the full signal almost no room-interior step is silent (the heading differs), so retention is
    undefined there; we report the fraction of silent steps instead of a curve.
R4. Weak cue (j6, translation): rho_inf stays <= 0.05 at every cue level where the cue is absent on silent
    steps; separation on cue-present steps rises with cue strength.

Development (D10), j3_comp checkpoints:
T1. Translation never unfolds: rho_inf <= 0.05 at every checkpoint (censored, lower bound 80k steps).
T2. Rotation: room separation A rises monotonically with training; map quality Q (within-room R^2) reaches 90%
    of its final value no later than A does (map first, separation later).
T3. Rotation: the differing variance share phi first falls, then rises (shrink-then-grow, as in the paper).

Unfolding subspace (D9), rotation, final checkpoints:
U1. Ablating the standing subspace U (95% of differing variance) drops room decoding to <= 0.55 while
    within-room R^2 stays >= 0.9 x intact; a random subspace of equal dimension and variance drops room
    decoding by < 0.05.
U2. Swapping the U component with the twin's flips the room decoder's output on >= 90% of states; a swap
    between matched positions within one room changes it on <= 5%.
U3. dim(U) at 95% is small (<= 20 of 500).
Claim 6 (tau_U = tau_m), translation, evoked subspace after room entry:
U4. Holding time tau_U of a nudge in the evoked U lies within a factor 2 of tau_m from R2.
