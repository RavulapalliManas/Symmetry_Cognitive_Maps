# Declared before analysis, 2026-10-04. Saved networks only; no training. Failures will be reported.

Group representation (replicate sweep j1_main, final; two-room j3_comp):
I1. Half-turn arena, full and flip: a linear map R fitted on held-out halves with h(rho^2 x) ~ R h(x) (mean states)
    explains >= 0.9 of the variance of h(rho^2 x); R is close to an involution (||R^2 - I||_F / ||I||_F <= 0.2).
I2. The -1 eigenspace of R (antisymmetric isotypic part) carries the share phi of the paper (0.384 full, 0.255 flip
    within 0.05); under axis and const, R = I to within estimation noise and the -1 part is empty.
I3. Asymmetric arena, axis: R fits worse than in the half-turn arena under full (explained variance lower by >= 0.1),
    because the landmarks break the symmetry the signal respects.
I4. Weights: the recurrent matrix approximately commutes with R in the subspace the code occupies
    (relative commutator ||P(W R - R W)P|| / ||P W P|| <= 0.3) under full and flip in the half-turn arena; a random
    orthogonal involution of the same eigenvalue counts gives >= 0.8.

Dynamics (j3_comp final; j1_main s2 full and axis):
Y1. On silent room steps with the input held, the Jacobian's slowest mode has |lambda| <= 0.7 (timescale <= 3 steps)
    in translation networks, and its overlap with the room-difference subspace U is no larger than a random
    direction's: there is no slow mode for the room.
Y2. Rotation networks have no slow mode aligned with U either (the heading re-supplies the room each step).
Y3. Fixed-point search with the input held at a room-interior view finds one fixed point per (view, heading) in
    translation networks and two (one per room) in rotation networks only if the heading differs; with identical
    held inputs, both arrangements converge to one point.

Remapping and universality:
N1. Rotated rooms: between-room population-vector correlation at matched positions <= 0.2 (global remapping, not rate
    remapping); fewer than 20% of units keep a field at the matched position with a rate change only.
N2. Cross-seed CKA of the folded (symmetric) part of the code is >= 0.8 and higher than the CKA of the
    twin-separating (antisymmetric) part, under full in the half-turn arena.
