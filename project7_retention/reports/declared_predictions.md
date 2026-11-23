# Declared predictions, Phases 1 to 3

Written 2026-10-12, before any Phase 1, 2 or 3 training. Phase 0 results that this file uses are cited by
file. A prediction that fails is reported with the same weight as one that passes. If a design turns out to be
flawed, the flaw is reported and a new arm is proposed; the decision rules below do not change.

The question for all three phases: what sets the retention time of room identity?

## Shared definitions

- **Retention curve, rho(lag).** The paper's estimator, `stage2_retention.retention`, unchanged.
  - Decoder: path-held-out logistic regression on the hidden state.
  - Eligible steps: room steps that are silent, with lag >= 0 and exact-filter ceiling B >= 0.99.
  - Normalisation: rho = (R - F)/(B - F), where F is the memoryless floor.
- **Lag clock.** The primary clock is the paper's: steps since the last input that differs between the rooms,
  which in this maze is the junction view. The secondary clock is steps since room entry. Both are reported.
- **Half-life, h.** `half_lag_net_logit`: the first lag where rho falls below 0.5.
  - It is NaN when rho is already below 0.5 in the first scored bin.
  - It is infinite when rho never falls below 0.5.
  - NaN and infinite values are counted and reported, not dropped.
  - At side 6 under the paper's random walk, h = 14.62 steps (n = 8 networks, range 13.94 to 15.68,
    `phase0/42/stays_summary.csv`).
- **Retention at long lags.** R20 = `rho_tail_net_logit` (lags >= 20). R30 = `rho_tail31_net_logit` (lags >= 31).
- **Mean stay.** Room steps per visit. It is reported three ways:
  - complete visits in the training stream;
  - the Kaplan-Meier restricted mean, which counts visits cut by the path end as censored;
  - the same policy on paths without the cut (`analysis/side_table.py`).
- **Ceiling.** Recomputed for every condition from that condition's own paths, never reused.
- **Seeds and tests.** Each arm has 6 seeds. Every comparison reports n, the median and the range over seeds,
  and the effect size. Tests are two-sided unless stated.

## Phase 1: room size

Arms, as proposed in `design_checklists.md`: room sides 6, 9, 12 and 18, with 500 units, view 7, k = 5,
T = 200, and training steps scaled so that visits per state match 80,000 steps at side 6. Under the
paper's walk, the mean visit without the path cut is 415, 704, 1,053 and 1,887 steps at these sides
(`phase0/side_table.csv`).

**H-net: the network sets the time.** The half-life stays near 15 steps at every side.

**H-world: the world sets the time.** The half-life grows with the time spent in a room.

**Decision rule.**
1. Fit log h = a + beta log S over the 24 main-arm networks. S is the side's mean stay without the cut.
2. Compute a 95% interval for beta by resampling seeds within each side (10,000 resamples).
3. Apply the rule:
   - H-net survives if the whole interval lies inside [-0.15, 0.15]. Across the 4.5-fold range of S, a beta
     of 0.15 is a 25% change in h.
   - H-world survives if the lower bound of the interval is above 0.15. If h is proportional to S, beta is 1.
   - Any other interval is inconclusive and is reported as such.

The rule is run on both clocks. A NaN or infinite h counts as a failure to estimate, not as a value. If more
than 2 of the 6 networks at any side have no finite h, the fit is not run, and the curves are reported instead.

**Corollary of H-net with no headroom.** H-net implies that more of each visit falls after the room is lost.
At side 6, 94.0% of knowable room steps already fall beyond the half-life (`phase0/42/stays_summary.csv`).
Room decoding over all room steps is already at chance (0.497, `main_best.tex:1145`). So this corollary is
reported but not tested.

**Collapse test.** The candidate scales are mean stay (all three estimates), room side, room area and training
sequence length.
- For each scale, the lag axis of each side's median curve is divided by that side's value of the scale.
- The spread is the mean over pairs of sides of the squared difference between two curves, averaged over a
  common log-spaced grid on their overlap.
- The collapse ratio is the spread after rescaling divided by the spread on raw lag. The best scale has the
  lowest ratio. Raw and rescaled curves are shown side by side.
- Sequence length is 200 steps in every main arm. Rescaling by it therefore equals raw lag, and it can be
  tested only with the T = 600 control at one side.

Prediction:
- Under H-net, raw lag gives the lowest spread and every rescaling increases it.
- Under H-world, rescaling by mean stay gives the lowest ratio.

**Network size: 250, 500, 1,000 and 2,000 units at sides 6 and 12.** The paper's capacity control at 500 units
(`main_best.tex:427-432`) predicts no size effect.
- Prediction: at each side, h at 2,000 units is within 20% of h at 250 units.
- Against: a Spearman correlation between size and h with p < 0.05, together with h(2,000)/h(250) > 1.5.

**View range at sides 9 and 12: fixed 7 against scaled 11 and 15.**
- Prediction: within-room position decoding Q is lower with the fixed view.
- Test: Mann-Whitney, 6 against 6.
- No direction is declared for h.

**Controls at side 18.**
- Training sequences of T = 600. The paper found that a three-fold longer window did not change h at side 6
  (15.0 against 14.8 steps, paired Wilcoxon p = 0.69, `main_best.tex:432-434`). Prediction: h at T = 600 is
  within 20% of h at T = 200 at side 18. If h rises by more, the training window limits retention in large
  rooms only.
- Horizon k = 15. Prediction: h rises by more than 20% against k = 5. A longer horizon gives the room more
  future views to change, which raises what the memory is worth for prediction. If h does not rise, the
  horizon does not set the time.

**Door distance.** The near-door advantage is defined as in `main_best.tex:449`: lags 11 to 25, matched for
moves, at most 2 cells from the door against 5 or more. Prediction: it is positive at every side (0.210 at
side 6). Against: a median of zero or below at any side.

## Phase 2: what the room is worth

**Setup.**
- Side 6, the paper's random walk, and one fixed set of training paths for every arm.
- A hidden site: room-local cell (3, 2) in both rooms. Nothing at the site is visible.
- At every step at the site, an event occurs with probability pA in room A and pB in room B, with pA + pB = 1.
- The event is one more input and one more prediction target.

**Evidence and the lag clock.** When pA differs from pB, an event at the site, or its absence, differs between
the rooms. So the event resets the lag clock, and the per-condition ceiling includes it. The extended filter
must equal `ceiling_exact.run_filter` exactly when pA = pB (test).

**Knob 1, dependence.** pA - pB takes the values 0, 0.25, 0.5, 0.75 and 1, at loss weight 1.

**Knob 2, loss weight on the event.** The weight takes the values 0, 0.1, 1 and 10, at pA - pB = 0.5. The paths
and events are identical across these arms, so evidence and ceiling are identical too. Weight 0 is the
evidence-only arm.

**P2.0, the channel is learned.** At pA - pB >= 0.5 and weight >= 1, the network's event error at knowable site
steps is below the room-blind Bayes error of 0.25 in at least 5 of 6 seeds. If this fails, the arm shows nothing
about worth, and the report says so.

**P2.1, worth sensitivity: the decision rule set by the user.** The result counts as worth-sensitive if h rises
with loss weight on the fixed stream in at least 5 of 6 seeds. "Rises" for one seed means both of these hold:
- the Spearman correlation of weight against h is positive;
- h at weight 10 is greater than h at weight 0.

**P2.2, dependence.** R20 increases with dependence: Spearman correlation over the 30 networks, p < 0.05. Both
evidence and worth rise along this knob, so a rise does not identify which of them is the cause.

**Control without worth.** Dependence 0 at weight 10 adds gradient on the event but no worth.
- Prediction: h is within 20% of h at dependence 0 and weight 1.
- If h rises by more, a rise on knob 2 cannot be read as worth.

**Baseline.** An untrained network with the same input, the step-0 checkpoint of each seed.

**Prior evidence.** The Cosyne landmark pilot varied predictive worth through a visible landmark, from 0.038 to
0.160 against 0.061 at baseline (n = 12 networks). Under the baseline clock the half-life stayed between 14.8
and 14.9 steps (`project5_symmetry/cosyne2027/data/pilot_v1/README.md`). That manipulation also added visual
evidence; Phase 2 does not add any.

**Reading of a null.** A null on P2.1 agrees with Kennedy and Shapiro 2009. Their result: internal state changed
CA1 coding when it selected the action, and "the same neuronal populations were relatively unaffected by
motivational state during random foraging" (PNAS, doi:10.1073/pnas.0903259106; quote read from the Europe PMC abstract on
2026-10-11). A null is not a kill. It moves the question to the controller arm, and the report says so.

## Phase 3: time in a room, set by the policy

**Policy family.** A random walk inside the room, with exits blocked until T steps, then the shortest path to
the other room. T is 5, 10, 15, 30 or 60. The realised mean stays are 5.5, 10.8, 15.5, 30.4 and 60.4 steps,
each with SD below 1 (`phase0/pathsets_side6.csv`).

**Primary comparison.** Each policy-trained network is compared with the random-walk-trained networks on the
same paths. Comparing networks on identical paths removes the path artefact of 4.1. Comparisons across
different path sets must clear the 4.1 floor for that measure (`reports/phase0.md`).

**A confound the design must control.** Under this family the agent passes the junction before every entry,
so the room is knowable on every room step. Under the random walk it is knowable on 19.4% of room steps
(`phase0/42/stays_summary.csv`). A change in h can therefore come from the share of knowable steps and not from
stay length. The Phase 3 checklist adds an arm that keeps this share fixed while T varies.

**Prediction 7.3 in lag units.** On the junction clock a room is entered at lag 8 or more (7 corridor cells and
the door).
- If the paper's horizon holds (H-net), retention depends on lag alone. The median rho over the room steps of a
  visit is then above 0.5 for T = 5 (lags of about 8 to 14), and R30 is at most 0.1 for T >= 30.
- If Phase 1 moves the half-life, this prediction is restated before Phase 3 training, and the original is kept
  next to it.

**H-net against policy.** h is between 12 and 18 steps for every T. The bounds are the side-6 range widened by
2 steps on each side.

**H-world through policy.** The Spearman correlation of T against h over 30 networks has p < 0.05, and the
ratio h(60)/h(5) is above 1.5.

**7.4, cross-check with Phase 1: not possible as designed.** Under the random walk, visits last 415 to 1,887
steps on average at sides 6 to 18. The Phase 3 dial covers 5 to 60 steps. The two manipulations therefore
share no stay length, so retention cannot be compared at a matched stay. The Phase 3 checklist must add
T >= 200 with training paths longer than 200 steps, or this check is dropped and the report says so.

**7.5, aliasing made by behaviour.** The on-policy fold is the theorem (`main_best.tex:874-888`) and is not
reported as a finding. The test is off-policy:
- Show the trained network the views that tell the two places apart.
- Count the steps until the places separate, against random-walk networks.
- Prediction: the habit-trained network takes longer.
- Against: the same number of steps or fewer, Mann-Whitney p >= 0.05.
