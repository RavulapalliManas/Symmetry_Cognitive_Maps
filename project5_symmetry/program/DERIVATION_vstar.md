# Can the retention threshold v* be derived? (written 2026-10-05, before any retention data was seen)

This file fixes the derivation and its predictions before the retention results exist. It is not edited after
they arrive; a revision goes in a new dated file.

## Two noises, two roles

- Pixel noise (sigma_o = 0.05 in `environments/overfolding.py`) sets how much evidence a weak cue gives, and so the
  worth of a tint condition: v = q^2 eps^2 / (4 sigma_o^2).
- Hidden-state noise (sigma_h = 0.03 per unit per step, `NOISE_STD`, `training/train.py:42`) sets the cost of
  holding a bit in the recurrent state. This is the noise a normative "price of memory" must use.

## Account A: the noise prices memory (information bottleneck)

A label held along a direction u with separation delta, under per-step noise sigma_h and a per-step gain lambda
along u, keeps a signal-to-noise ratio after n silent steps of

    SNR(n) = delta^2 lambda^(2n) (1 - lambda^2) / (sigma_h^2 (1 - lambda^(2n)))      (lambda < 1)

and SNR(n) = delta^2 / (n sigma_h^2) for lambda = 1.

Measured inputs, all in `Report/data/stage2_subspace_translation_networks.csv` (8 networks): the paired difference
at the junction is delta = 9.18 (state norm), against sigma_h = 0.03. With lambda = 1, SNR(n) > 1 holds for
n < (9.18 / 0.03)^2, about 9.4 x 10^4 steps, far longer than an episode (200 steps).

Prediction A1. If noise were the price, the noise-limited horizon is about 10^5 steps, so the network could keep
the room for the whole episode at negligible cost. Account A therefore predicts no over-folding at any v > 0.
If retention on post-junction steps is near zero while v = 0.061 (rollout, k = 5), Account A is refuted as the
explanation of over-folding.

## Account B: the optimiser cannot find the memory (credit assignment)

Keeping the room requires the gradient to reward it. The expected gradient for holding the bit is a sum over payoff
steps of the worth at that step times the factor by which the gradient survives the gap between the informative
step and the payoff:

    g  proportional to  sum over payoffs of  V_payoff * lambda_J^(gap)

where lambda_J is the network's contraction along u (from the Jacobian, `analysis/dynamics_jacobian.py`, running)
and the gap is the number of steps from the junction view to the payoff (from `worth_exact.py`). Training also
truncates backpropagation at T = 200 steps; payoffs beyond the truncation window give no gradient at all.

Prediction B1. With tau_U = 1.25 steps (lambda about 0.45 per step) and payoff gaps of several steps, the surviving
gradient is near zero, so the bit is not learned: retention near zero on post-junction steps although v = 0.061.
Prediction B2. Across conditions, retention is ordered by the credit-assignment quantity
C = E[V_payoff * lambda0^gap], computed with a fixed lambda0 taken from the untrained network's Jacobian (so the
quantity is fixed before training), better than by v alone (Spearman over conditions). This is the test that
distinguishes "worth decides" (Claim 5) from "worth reachable by gradient decides".
Prediction B3. In the capacity control of the other pipeline (an auxiliary room loss on every step), the gap is 0
and the bit is learned, whatever v is.

## What would settle it

- Retention near zero at v = 0.061 refutes Account A as the cause.
- Retention ordered by C better than by v across the over-folding conditions supports Account B, and turns
  Claim 5 into a statement about learnable worth, which is the program's own "shared risk" made quantitative.
- Retention ordered by v and not by C supports Claim 5 as stated.
