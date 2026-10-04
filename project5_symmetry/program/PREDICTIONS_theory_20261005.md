# Declared before analysis, 2026-10-05. Saved networks and exact enumeration only; no training.

k-step predictive equivalence (bisimulation), two-room maze, label = room:
K1. Define, for each post-junction room step, d_k = 1 if the distribution of the next k views given the actual future
    movement inputs differs between the room hypotheses (rollout reading), else 0. The fraction of steps with d_5 = 1
    is the same as the fraction with non-zero rollout worth at k = 5 (0.0079 of post-junction steps) within 0.002.
K2. Network room decodability (path-held-out, translation, j3_comp final) on post-junction steps is high (>= 0.8)
    where d_5 = 1 and near the floor (<= 0.6) where d_5 = 0 at all lags beyond 5 steps of the junction; across
    distance-to-door bins, decodability tracks the fraction with d_5 = 1 (Spearman >= 0.8 over bins).
K3. The same comparison with k = 1 explains decodability worse than k = 5 (lower Spearman), so the network's
    horizon, not the immediate next view, sets what it keeps.

Spectral theory of the decoder pipeline (open arenas, half-turn label):
S1. For place codes of widths 0.5, 1, 1.5, 2, 3, 5 cells (times heading one-hot, plus the current input), the
    pipeline accuracy rises from near chance at the narrowest width to a maximum and falls at the widest.
S2. Kernel ridge / Gaussian-process theory using the code's kernel eigenspectrum and the twin label's power along
    its eigenvectors, evaluated on the pipeline's held-out-orbit split, predicts the pipeline accuracy of each place
    code and of each network within 0.02 (mean absolute error), better than predictions from shuffled eigenvalues.
S3. The networks' kernels sit on the same theory curve: their shortfall to the best place code is explained by
    the label's alignment with the leading eigenvectors (target alignment), not by missing label variance.
