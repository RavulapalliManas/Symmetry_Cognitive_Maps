# Declared before computation, 2026-10-04 (after the exact-ceiling results; no training)

Predictive worth V (Definition 6), two-room maze, label = room, k = 5, squared error on views, random walk:
W1. Translation: on post-junction room-interior steps, V is zero on most steps (the next 5 views are identical in
    both rooms) and non-zero only within 5 steps of a door; the mean V over post-junction steps is below 1% of the
    empirical converged loss of the trained translation networks (v < 0.01).
W2. Rotation: memory of the room has near-zero worth (v < 0.01) because the current heading re-supplies the room on
    every step; this is a definitional issue for the program's 'separation regime' (worth of memory vs worth of
    the label) and is reported as such.
W3. V grows with the horizon k (k = 1, 5, 20, 50) in translation, as more futures reach the corridor.

Gap below the ceiling (open arenas, replicate sweep j1_main, final checkpoints):
G1. A nonlinear path-held-out decoder (MLP, and kNN) on C1 and C2 networks under full and flip reads at most
    0.01 above the linear decoder, i.e. the ~0.03 gap to B is in the code, not in the linear readout.
G2. The gap is concentrated on steps where the current input is ambiguous (the 6.6% / CIL-ambiguous states):
    accuracy on input-ambiguous steps is near 0.5 while B there is near 1.
