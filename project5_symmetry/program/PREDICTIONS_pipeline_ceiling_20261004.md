# Declared before computation, 2026-10-04 (no training; ideal codes through the path-held-out pipeline)

Pipeline: gap_nonlinear.decode_all (block_decode splits: trajectory halves x orbit halves, same balancing,
same 20,000 steps of the same trajectories, linear = StandardScaler + LogisticRegression C=1, MLP as in
gap_nonlinear), open arenas s1, s2, HD signal full and flip, label = half-turn twin member.

Ideal codes:
 (a) the exact Bayes posterior over states (ceiling_exact filter beliefs, 1296-dim);
 (b) one-hot of the true (cell, heading) state;
 (c) one-hot of the true state concatenated with the twin label (sanity check, expected ~1.0);
 (d) Gaussian bumps over cells (sigma 1.5 cells) times heading one-hot, plus the current input
     (view pixels + encoded heading).

P. On ideal codes the linear path-held-out pipeline reads 0.95-0.98 in s1 and s2 under full and flip,
   i.e. the networks' gap to B is mostly the pipeline's generalisation across held-out orbits, not
   missing information; networks are within 0.01 of the pipeline ceiling.
