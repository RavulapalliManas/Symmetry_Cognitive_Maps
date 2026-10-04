# Predictive maps under symmetry: research program (user document, 2026-10-04; condensed copy)

The full text is the user's message of 2026-10-04 in the chat transcript. This copy keeps every definition,
formula and claim; prose is shortened. Quantities and their stress tests are binding for all analyses.

Object: one recurrent layer trained only to predict its next k views. Thesis: under exact symmetry the
representable is fixed by the inputs and recurrent predictors reach it; under approximate symmetry what is
represented is fixed by what prediction rewards, which can be much less.

Setting: finite world, states S = cell x heading (x room); actions; transition T; view O (maybe noisy); start
mu; fixed policy pi (part of the world). Inputs x_t = (o_t, m_t), m_t = phi(a_t, heading_t); history H_t = x_{1:t}.
Learner h_t = f(h_{t-1}, x_t), loss = mean over j=1..k of l(o_hat_{t+j}, o_{t+j}). Label Y = function of state.

D1 Effective symmetry G_eff: world symmetries that also leave every input distribution unchanged; twins =
  states related by a non-identity element. Depends on signal, policy, start. Fixed points -> per-orbit ceiling.
  Rooms joined by a corridor: local symmetry, local twins, theorem does not apply. Approximate: pairing nominal.
D2 Identifiable state: histories equivalent if same distribution over all future inputs for every future
  action sequence. Posterior is sufficient, not minimal. Exact only by enumeration in small worlds.
D3 Ceiling B_Y(t) = E[max_y P(Y_t = y | H_t)] by the exact forward filter. = 1/|G_eff| for orbit-member labels
  under free action. Current-input limit <= B. Audit: any decoder above B leaks. Depends on time. Linear decoder
  below B needs a nonlinear check before interpreting a gap.
D4 Fold: three measurements reported together. A = separation accuracy (path-held-out, twin-paired) read
  against B and floor F; phi = differing variance share of mean states (split-half product); Q = map quality on
  the folded world. Similarity (cosine, PV, symmetry index) is never evidence. Report A,Q for every subgroup.
  Exactness test (twin replay, max diff 0) only under exact symmetry.
D5 Retention: silent step = input identical at the paired state with the other Y (checked by rendering).
  Lag tau since last informative step. rho(tau) = (R - F)/(B - F), fit rho_inf + (rho_0 - rho_inf) exp(-tau/tau_m).
  Only on steps with B >= 0.99. Long lags via designed probe trajectories.
D6 Predictive worth V_Y^(k) = E L*_k(Z without Y) - E L*_k(Z) >= 0; v = V / L_ref (empirical reference loss in the
  matched world where Y is worthless). Carries k, loss, policy, typical payoff gap. Only where Y identifiable.
D7 Over-folding Omega_Y = 1 - rho_inf on steps with B >= 0.99; declared when the interval excludes 0, a nonlinear
  decoder agrees, and the power check passed.
Regimes: forced fold (B at chance); over-folding (B high, worth low); separation (B high, worth high).
D8 Usefulness: ridge readout on frozen mean states, P* = min P with relative error <= 0.1; kernel theory with
  nothing fitted; y = y_sym + y_diff, alpha = ||y_diff||^2/||y||^2; K_lambda = K_sym + lambda K_diff; optimal lambda
  for a declared task mix. alpha = task worth.
D9 Unfolding subspace U: standing (95% of differing-part variance) or evoked (trajectory minus paired trajectory
  after an informative input). Write strength, holding time tau_U (nudge-and-follow), read strength.
  Prediction tau_U = tau_m. Interventions: swap U with twin's (room flips), ablate U (A -> floor, Q intact),
  block write. Controls: random subspace of equal dim/variance, within-room swap, thresholds, principal angles
  with the map subspace, participation ratio.
D10 Unfolding time t_u: sigmoid midpoint of rho_inf over training checkpoints; width w = 2 s ln 9. Report
  per network, censored if never; per unit of experience; two learning rates for 1/v scaling.

Claims: 1 bound (proved); 2 tightness (fold paper); 3 a fold is a map (fold paper); 4 design rule (fold paper);
5 retention plateau = function of worth alone with threshold v* (open); 6 tau_U = tau_m and ablating U folds
with map intact (open); 7 map first, separation later, t_u ~ 1/v (open); 8 best degree of folding predicted by
kernel theory; does prediction land near it (open). Shared risk for 5-7: optimiser, not objective.

Stages: 1 fold paper (replace current-input limit with exact B; paired path-held-out decoder for every number;
one closing panel: B vs retention for corridor and weak cue). 2 over-folding and development in the two-room
maze (same network; D9 on saved checkpoints). 3 richer worlds, rearing, continuous symmetry.

Guardrails: one learner; one decoder with memoryless and path-identity nulls; every accuracy against ceiling
and floor; predictions declared before training; network is the unit; claims about the learner.
