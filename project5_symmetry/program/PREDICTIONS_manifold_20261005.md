# Declared before analysis, 2026-10-05. Saved networks only; no training. Failures will be reported.

Map as a slow manifold (approximate continuous attractor):
S1. In the asymmetric and half-turn arenas (j1_main, full and axis), the Jacobian eigenvalues of the slowest modes at
    states on the trajectory manifold align with the manifold's tangent (position directions): the overlap of the top-5
    slow modes with the local tangent space (estimated by local PCA of neighbouring states) is >= 3x a random subspace
    of equal dimension, and the tangent directions are slower (median |lambda| higher) than the normal directions.
S2. Under the actual input stream (not a held input), finite-time Lyapunov exponents (FTLE, 10 steps) are smaller in
    magnitude along the tangent of the map than along its normal directions.

Memory as transient dynamics, not a second attractor (two-room, j3_comp):
F1. Translation: the 10-step FTLE along the memory subspace W (from analysis/r3_memory_ablation.py) is negative and
    its implied time constant lies within a factor 2 of the behavioural half-lag divided by ln 2 (half-lag 14.6 steps).
F2. Rotation: the teleport lag of each trial (from Report/data/r3tele_trials.csv) correlates better with the FTLE
    contraction rate toward the new room's states over the first 5 steps (Spearman >= 0.4 pooled) than with the
    basin depth used before (Spearman 0.298).
Room manifolds:
G1. Translation: the distance between the two rooms' state manifolds at matched positions shrinks with lag after the
    junction and reaches the within-room noise level by lag 30; rotation: the two manifolds stay separated at every lag
    (separation / within-room spread >= 3).
G2. Intrinsic dimension (TwoNN) of the room-interior states is 2-4 per heading in both arrangements (a 2D place map),
    and the union of the two rooms adds at most 1 dimension in rotation and none in translation after lag 30.
Connectivity:
L1. A low-rank fit of the recurrent weights (top 20 singular vectors) captures >= 50% of the input-to-W and W-to-W
    coupling, and W aligns with fewer than 10 singular directions (participation ratio of W's projection onto the
    singular basis <= 10).
