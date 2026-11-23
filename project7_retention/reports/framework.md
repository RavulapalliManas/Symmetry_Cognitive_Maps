# Formal framework: a reward-free predictive map under need-driven behaviour

Draft, 2026-10-13. This file defines the objects, states what the map can know under each condition, and
separates statements to cite from statements that may be new. Nothing here was simulated.

How it was produced:
- Three Haiku drafts are kept for provenance in `/tmp/formal/`:
  - `h1_generative_model.md`, the generative model;
  - `h2_interactions.md`, the interactions;
  - `h3_novelty.md`, the novelty ledger.
- I checked every derivation below and corrected three errors in the drafts (listed at the end).
- Each item is tagged **[Def]**, **[Prop]** (with a proof sketch), **[Hyp]** (a hypothesis to test), or **[Cite]**
  (a known result we restate and do not claim).

## 1. Objects

| Symbol | Meaning |
|---|---|
| $s_t = (u_t, \theta_t)$ | world state: cell and heading. Transitions are deterministic, $s_{t+1} = \tau(s_t, a_t)$ |
| $a_t \in \{L, R, F, S\}$ | left, right, forward, stop |
| $o_t = V(s_t)$ | egocentric view (147 values) |
| $m_t = (\mathbf 1[a_t = F], \phi(\theta_t))$ | movement signal: speed bit and heading code. The speed bit is 1 for a forward action even when a wall blocks it (`generate_trajectories._encode_speed_hd`) |
| $z_t$ | body state (integer energy) |
| $e_{t+1}$ | eating event, $\mathrm{Bernoulli}(p(s_t))$; $p = p_A$ or $p_B$ at the food site in room A or B, 0 elsewhere |
| $D(z) = \lvert z^* - z\rvert^n$ | drive; homeostatic reward $r_t = D(z_t) - D(z_{t+1})$ **[Cite: Keramati and Gutkin 2014, Eq. 1–2]** |
| $h_t = F_\theta(h_{t-1}, y_t)$ | the map: recurrent state, weights $\theta$, input $y_t$ |
| $\pi$ | the policy |
| $k$ | rollout horizon (5 in the paper) |

**[Def 1.1] The joint process.** The hidden state is $x_t = (s_t, z_t)$. At each step:
- the action is drawn, $a_t \sim \pi(\cdot \mid \text{its arguments})$;
- the world moves, $s_{t+1} = \tau(s_t, a_t)$;
- an eating event is drawn, $e_{t+1} \sim \mathrm{Bern}(p(s_t))$;
- the body updates, $z_{t+1} = \mathrm{clip}(z_t - c_0 - c_1\mathbf 1[a_t = F] + c_2 e_{t+1})$.

The map never reads $x_t$. This is a POMDP on $x$ **[Cite: Kaelbling, Littman and Cassandra 1998]**.

**[Def 1.2] Policy classes.**
- P0: random walk, $\pi(a)$.
- P1: scripted need-driven policy, $\pi(a \mid s, z)$. It knows the true state.
- P2: learned policy, $\pi_\psi(a \mid h_t, z_t)$. It reads the map, which closes the loop.
- P3: cue-driven policy, $\pi(a \mid q_t)$, where the cue $q_t$ appears in the view.

**[Def 1.3] What the map receives.**
- C0, state hidden: $y_t = (o_t, m_t)$.
- C1, state as input: $y_t = (o_t, m_t, z_t)$.
- C2, state as input and target: as C1, and the rollout loss also scores $z$.

**[Def 1.4] The map's objective.** After each step the map runs $k$ steps forward. It receives zero views and
the true future movement signals, and it is scored on the next $k$ views by squared error. No reward reaches it.
At the optimum of each rollout term, the output is the conditional mean
$\hat o_{t+j} = \mathbb E_\pi[o_{t+j} \mid H_t, m_{t+1:t+j}]$, where $H_t = y_{0:t}$.

**[Def 1.5] Offline mode (replay).** The map runs with no view input:
$h_{\tau+1} = F_\theta(h_\tau, (0, m^{q}_\tau, z^{q})) + \text{noise} - \text{adaptation}$, with a head-direction query
$m^q$ (Levenstein et al. 2024). Under C1 and C2 the body state can be clamped to a value $z^q$, for example hungry
or sated.

**[Def 1.6] Rearing.** The initial weights $\theta_0$ come from training in a lab-like or wild-like world family,
or from a random or structured initialization.

## 2. What the map can know

**[Prop 2.1] Actions are recoverable from the movement signal.**
- The speed bit separates $F$ from the other three actions.
- A change in heading between $m_t$ and $m_{t+1}$ separates $L$ from $R$.
- No change in heading, with the speed bit at 0, means $S$.

So $H_{t+1}$ determines $a_t$. This needs the heading code to be injective. The paper's full code is one-hot,
which satisfies this.

**[Prop 2.2] The belief does not depend on a policy that reads only observed history.** **[Cite: standard
filtering.]** The belief update is
$b_{t+1}(x') \propto \sum_x b_t(x)\,\pi(a_t \mid H_t)\,K(x' \mid x, a_t)\,\mathbf 1[y_{t+1} \sim x']$. If $\pi$
reads only $H_t$, the factor $\pi(a_t \mid H_t)$ is the same for every $x$, so it cancels in the normalisation.
If $\pi$ reads a hidden variable ($s$ under P1, or $z$ under C0), the factor depends on $x$. Past actions are then
evidence about $x$.

**[Prop 2.3] The k-step action-conditioned predictor carries a policy-evidence term.** Let
$A = a_{t:t+k-1}$, $Y = o_{t+1:t+k}$, and $\Pi(s, A)$ the path that $A$ produces from $s$. Define the policy
likelihood of the future actions:

$$L(x; A) = \mathbb E_e\Big[\prod_{j=0}^{k-1}\pi(a_{t+j} \mid \text{its arguments at } t+j \text{ along the path from } x)\Big].$$

Then

$$\Pr_\pi(Y \mid H_t, A) = \frac{\sum_x b_t(x)\,L(x; A)\,\mathbf 1[Y = V(\Pi(s, A))]}{\sum_x b_t(x)\,L(x; A)}.$$

Proof sketch. Given $x$ and $A$, the path and the views are fixed. So
$\Pr(A, Y \mid x, H_t) = L(x; A)\,\mathbf 1[Y = V(\Pi(s,A))]$. Sum over $b_t$ and apply Bayes' rule. I checked this
derivation.

Consequences:
- (a) $L$ is the same for all $x$, so the predictor equals the interventional "do" predictor
  $\sum_x b_t(x)\,\mathbf 1[Y = V(\Pi(s,A))]$, in three cases:
  - under P0;
  - for $k = 1$ with any policy that reads only $H_t$;
  - for any policy that does not read the views produced inside the rollout window.
- (b) For $k \ge 2$, a policy that reads views makes $L$ depend on $x$. Example: a policy that steps forward only
  when no wall is ahead. Conditioning on that forward step rules out a wall at $t+1$. The prediction then depends
  on the policy, even though the policy reads only observables. This corrects my statement of 2026-10-12 that the
  best predictor is policy-free whenever the policy reads only what the map sees. That holds for the belief, not
  for the k-step predictor.
- (c) The body state reaches the view predictor only through $L$, and under C1 and C2 also through the observed
  events. Views do not depend on $z$.

**[Def 2.4] Routes by which the policy reaches the map.**
1. **Sampling.** The policy sets which histories the network trains on. A finite network is more accurate where
   the policy goes. This route is absent from the Bayes formula.
2. **Hidden-variable evidence.** When the policy reads a hidden variable, past actions are evidence about it
   (Prop 2.2).
3. **Rollout evidence.** For $k \ge 2$, when the policy reads views or hidden variables inside the rollout window,
   future actions are evidence about future views (Prop 2.3b).
4. **Direct input.** The body state as an input (C1) or as a target (C2).

**[Hyp 2.5] The horizon controls the policy route.** Networks trained under a view-dependent policy at $k = 5$
predict differently from random-walk networks when they are probed with experimenter-set action sequences, the
do-probe. At $k = 1$ the two differ only through sampling. The test is two horizons crossed with two policies,
probed on identical action sequences. This is the route the paper's random-walk networks could not show.

## 3. Symmetry

**[Prop 3.1] Global symmetry, the paper's theorem extended to the joint process.** **[Cite: belief invariance,
Nguyen et al. 2023, Lemma 1 (verified by the novelty agent); the paper's theorem, `main_best.tex:867-888`.]**

A finite group $G$ acts freely on cells, fixes actions and fixes $z$. Suppose, for every $g$:
- R1: $V(g s) = V(s)$;
- R2: $\phi(R_g\theta) = \phi(\theta)$;
- R3: the food set is $G$-invariant and $p(gs) = p(s)$;
- R4: the policy is equivariant;
- R5: the start law is invariant.

Then the law of trajectories is invariant, the belief is constant on each orbit, and any decoder of the orbit
member is correct with probability at most $1/|G|$.

Proof sketch. The start law and the one-step kernel are invariant, so the path measure is invariant. Histories
agree along related paths, so posteriors agree. I checked this; it is the paper's argument with $z$ carried along.

**[Prop 3.2] Which interactions break it.** Each break removes one condition.

| Break | Removed | Result |
|---|---|---|
| B1: food in one room, P0, C0 | R3 | The fold survives. The $(s, a)$ law stays invariant because neither the policy nor the map reads $z$. The asymmetry in $z$ is invisible to the map |
| B1′: food in one room, policy reads $z$ (P1, P2), or C1 | R3, and through it R4 or the history | No bound. Actions or observed events correlate with the room |
| B2: $z$ given to the map, symmetric food | none | The fold survives |
| B3: policy not equivariant | R4 | No bound |
| B4: P2 reads a folded map | none, if R3 holds | The fold survives. A folded map gives an equivariant P2 |
| B5: heading code not invariant | R2 | No bound. This is the paper's matched pair |
| B6: asymmetric start | R5 | No bound at $t = 0$ |

**Correction to the loop "fold trap" of 2026-10-12.** The trap is exact only when food is symmetric or the policy
ignores $z$ (B4 with R3). With food in room A and a policy that reads $z$, the room becomes statistically visible
through behaviour (B1′). Whether a trained map uses that evidence is the empirical question.

**[Prop 3.3] Partial symmetry: the twin rooms.** In the over-folding maze, the room swap is not a symmetry of the
whole arena: the two corridor arms meet at a junction that looks different from each side.
- Before any junction view, a history is consistent with both rooms, and the belief is uniform over each twin
  pair (79% of room steps; `main_best.tex:406-408`).
- After a junction view, the room is knowable. The ideal observer keeps it at 1.000.
- On knowable histories, the best predictor must carry the room, because the arm's identity predicts the
  junction view. Remembering the room is worth up to 6.1% of the converged loss (`main_best.tex:417`).
- So the trained networks' loss of the room after about 15 steps is a departure from the best predictor. That is
  over-folding.

This corrects draft H2 (item 2.8). H2 concluded that the best map is folded and blind to policy, by treating the
room swap as a global symmetry. Its own item 2.3 notes that the corridor breaks that symmetry.

**[Hyp 3.4] Behaviour can raise the ceiling.** With food in room A and a policy that reads $z$, actions carry room
evidence even on histories with no junction view. The exact filter, extended with the policy and the body, then
gives a ceiling above 0.5 on steps that are unknowable under the random walk. The extended filter is computable,
so this is checkable before any training.

## 4. Contrast with the successor representation

**[Cite: Dayan 1993; Stachenfeld et al. 2017.]**
$M^\pi(s,s') = \mathbb E_\pi[\sum_t \gamma^t \mathbf 1(s_t = s') \mid s_0 = s] = (I - \gamma P^\pi)^{-1}$
depends on $\pi$ by construction.

**[Prop 4.1]** For deterministic $\tau$ and a state-only policy, $M^\pi$ is the $\pi$-weighted average of the
occupancy along the paths that action sequences produce. A map trained on realised actions learns the conditional
predictor of Prop 2.3, not $M^\pi$. It depends on $\pi$ only through $L$ and through sampling. I checked this.

**[Hyp 4.2]** Under P1, distances in the trained map shrink along habitual routes only through sampling and
$L$. The SR predicts shrinkage from its definition. The test: compare the map's geometry with $M^\pi$, computed
exactly from the matrix inverse, under P0 and P1.

## 5. Interactions, their signatures, and the experiments

The links are from H2's typology, corrected.

| Link | Present when | Signature in the map | Step |
|---|---|---|---|
| External to body (eating) | always | — | — |
| Body to behaviour | P1, P2 | Occupancy and action statistics depend on $z$ | 1 |
| Body to map, input | C1, C2 | $z$ decodable from $h$ beyond position, heading, time since food and visit counts | 1 |
| Behaviour to map, sampling | any non-uniform policy | Error and field density follow occupancy. Measure on the shared probe (Phase 0) | 1 |
| Behaviour to map, evidence | policy reads hidden variables, or views for $k \ge 2$ | Do-probe difference (Hyp 2.5). Twins separated (B1′) | 1, 4 |
| Map to behaviour | P2 | Policy outcome depends on map content. Embedding control: an invertible re-coding of $h$ keeps the content | 4 |
| Cue to behaviour | P3 | A room-specific cue breaks R1 | later |
| Body to replay | offline, C1 or C2 | Replay content depends on clamped $z^q$ | 2 |

The time-since-food covariate is not enough on its own. $z$ also covaries with the history of room visits. The
null for "$z$ is encoded" must therefore condition on position, heading, time since food, and room-visit counts
(H2, item 1.5).

**[Def 5.1] The loop as coupled learning.**

$$\theta \leftarrow \theta - \eta_\theta \nabla_\theta \mathcal L_{\text{pred}}(\theta;\, d^{\pi_\psi(\theta)}), \qquad \psi \leftarrow \psi + \eta_\psi \hat\nabla_\psi\, \mathbb E[\textstyle\sum_t r_t],$$

The policy reads $h_\theta$ with the gradient stopped. A fixed point $(\theta^*, \psi^*)$ is self-consistent: the
map trained on its own policy's data reproduces itself.

The open-loop arms isolate what the loop adds:
- **Frozen map.** The policy learns on a map that does not change. This gives the effect of map content alone.
- **Frozen policy.** The map learns on a policy fixed at its initial or its final weights. This gives map change
  without co-adaptation.
- **Cross-yoking.** Learner 1's map trains on learner 2's trajectories. This is the only arm that isolates the
  loop. Replaying a learner's own trajectories with the same seeds reproduces its map exactly, so that controls
  nothing.
- **Coverage-matched random walk.** This is the null data distribution.

**[Hyp 5.2] Rearing selects the fixed point.** Lab-reared and wild-reared starting weights $\theta_0$ reach
different fixed points. The test is the distribution of outcomes across seeds from each start. A rearing-order
test (lab then wild, wild then lab, wild only, at matched total data) needs no policy.

**[Def 5.3] Replay content.** Fit a decoder on online states and apply it to offline states. Content is the
share of offline steps decoded to each region. Room content is undefined for a map that has folded the rooms
(H2, item 3.4). Test room decodability before any room-replay claim.

**[Hyp 5.4] Two accounts of replay away from the need** (Carey et al. 2019, abstract).
- (a) Value: priority comes from gain times need (Mattar and Daw 2018; Sagiv et al. 2025).
- (b) Reward-free: biased sampling during behaviour, plus adaptation in offline dynamics.

They separate in two ways. Under (b), the bias disappears when adaptation is removed. Under (b), it follows the
sampling asymmetry of the preceding session, not the clamped value of $z^q$.

## 6. What to cite and what may be new

**Cite, do not claim:**
- the POMDP and belief (Kaelbling et al. 1998);
- the drive and its reward (Keramati and Gutkin 2014);
- predictive state (Littman, Sutton and Singh, NeurIPS 14, 2001; the author list is still to confirm, because the novelty agent saw two authors on the proceedings page);
- causal states (Shalizi and Crutchfield 2001);
- belief invariance (Nguyen et al. 2023, Lemma 1);
- policy-dependent abstraction (Castro 2020; Suau et al. 2024);
- the SR's policy dependence (Dayan 1993; Stachenfeld et al. 2017);
- the coupled loop with a reward-gated map (Cone and Clopath 2024);
- replay priority (Mattar and Daw 2018).

**Candidate new statements.** Each needs a search before it is claimed.

| Id | Statement | Nearest prior to check |
|---|---|---|
| N1 | In an action-conditioned predictive map of hippocampus, the horizon decides whether the policy enters the learned predictor (Prop 2.3, Hyp 2.5) | Confounded action-conditioned world models in ML (for example Rezende et al. 2020, causally correct partial models; not yet verified). The neuroscience implication may still be new |
| N2 | Which body-state interactions break belief invariance, and which do not (Prop 3.2, B1 against B1′) | Nguyen et al. assume invariant reward and observation |
| N3 | Behaviour driven by need raises the ideal-observer ceiling on otherwise aliased histories (Hyp 3.4) | none found yet |
| N4 | The loop with a reward-free map: escape or entrenchment of aliasing, and the fixed point selected by rearing (Def 5.1, Hyp 5.2) | Cone and Clopath 2024 (reward-gated) |
| N5 | Replay content in a reward-free predictive map conditioned on body state, and the sampling-plus-adaptation account of Carey's result (Hyp 5.4) | Sagiv et al. 2025 (value-based) |

## 7. Corrections made in integration

1. **Speed bit.** H1 assumed it marks a change in position. In the code it marks a forward action, so actions are
   always recoverable (Prop 2.1).
2. **Global symmetry.** H1 and H2 treated the room swap as global. It is partial in the twin-room maze (Prop 3.3).
   H2's conclusion that the best map is folded and blind to policy holds only under a global symmetry, which is the
   paper's forced fold.
3. **Zero loss at the optimum.** H2 assumed it. Random starts and aliasing make the views stochastic, so the
   optimum is the conditional mean, not zero loss.

## 8. Not checked

- Rezende et al. 2020 and any other machine-learning source on confounded partial models (N1).
- Ravindran and Barto 2002; Singh et al. 2010.
- The full text of Carey et al. 2019.
- The extended filter of Hyp 3.4. It is computable, and it has not been computed.
