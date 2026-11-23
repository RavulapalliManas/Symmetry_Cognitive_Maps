# Design checklists, Phases 1 and 2

Written 2026-10-12. These use the seven-item form of `project5_symmetry/RESULTS_AND_IDEAS.md` section 9, plus
compute and a pilot. Nothing here trains until the user approves it. The predictions are in
`declared_predictions.md`. The compute numbers come from `configs/compute_estimate.py`.

The compute unit is one network-equivalent (NE): side 6, 500 units, view 7, k = 5, T = 200, 80,000 steps.
Round 3 trained 24 such networks in 85 minutes on one L40S, so 1 NE is about 3.5 GPU-minutes
(`project5_symmetry/program/DESIGN_round5_graded_20261006.md:44`). The estimates scale the floating-point
work of the recurrent, input and output layers. They are not measured, and the pilot checks them.

## Phase 1: room size

1. **Biological question.** Identical compartments produce repeated place fields (Spiers et al. 2015;
   Grieves et al. 2016, as cited in the paper). Does the size of the compartments change how long the map
   keeps which compartment it is in? We found no animal test across compartment sizes in the sources we read,
   so this phase makes a model prediction.
2. **Mechanism.** Nothing new. The world changes; the network does not.
3. **Minimal change.** One factor per arm against side 6: room side, units, view, sequence length or horizon.
   The optimiser, learning rate, noise, dropout, batch and truncation keep the paper's values.
   - Training steps scale with the number of states, so that visits per state match 80,000 steps at side 6.
     This is a second change in every non-6 arm, made on purpose; without it, large rooms are undertrained.
   - The state counts are 400, 772, 1,288 and 2,752 (`phase0/side_table.csv`). The matched step counts are
     80,000, 154,400, 257,600 and 550,400.
4. **Controls.**
   - (a) Side 6, retrained in the same run, must reproduce the paper: h between 13.9 and 15.7 steps.
   - (b) Two conditions where size alone should not matter: the T = 600 control, and the network-size sweep
     under the paper's capacity result.
   - (c) Not true by construction: eligible counts are reported for every lag bin, h may come out NaN or
     infinite, and 4.3 gives the result for untrained-in-this-world networks.
5. **Prediction.** See `declared_predictions.md`, Phase 1, for H-net against H-world, the collapse test,
   size, view, controls and door distance.
6. **Diagnostic on ground truth.** For each new side, run `stage2_retention.selftest` (synthetic codes: decay
   with time constant 5, a plateau, and no room) through the geometry substitution before any trained network.
   Phase 0 checked the substitution itself at side 6: all outputs identical except phi, which is switched off.
7. **Interpretation and scope.**
   - If H-net survives, the half-life belongs to the network. Over-folding in large rooms then follows from
     visit length, and this goes in the fold paper's over-folding section.
   - If H-world survives, the world sets the time. That changes the paper's reading of over-folding, which the
     user decides on.

**Arms (grid C, recommended).** 6 seeds each, 84 networks in total.

| Arm | Sides | Units | View | T | k | GPU-h per arm |
|---|---|---|---|---|---|---|
| main | 6, 9, 12, 18 | 500 | 7 | 200 | 5 | 0.35, 0.68, 1.14, 2.44 |
| size | 6 and 12 | 250, 1,000, 2,000 | 7 | 200 | 5 | 0.12 to 13.13 |
| view | 9, 12 | 500 | 11, 15 | 200 | 5 | 1.05, 2.65 |
| long sequences | 18 | 500 | 7 | 600 | 5 | 7.31 |
| long horizon | 18 | 500 | 7 | 200 | 15 | 6.50 |

**Total.** About 757 NE, 44.7 GPU-hours, about $83 at $1.861 per hour on-demand L40S.
- Grid A (size and view arms extended to side 18): about 74 GPU-hours, $138.
- Grid B (sides 6, 8, 10, 12): about 36 GPU-hours, $67. It covers a 2.5-fold range of visit length, against
  4.5-fold for grid C.

**Pilot.** 2 seeds at side 6 and 2 seeds at side 18, both with 500 units, about 16 NE and about $2. It measures
time per NE at the largest main arm. If measured time exceeds twice the estimate, stop and report.

**Decisions for the user.**
- **D1. Sides.** Grid C, the recommendation, spans 4.5-fold in visit length. Grid B is cheaper and spans
  2.5-fold.
- **D2. Training paths are shorter than visits at every side.** Mean visits last 415 to 1,887 steps; paths
  last 200. The training stream cuts most visits at all sizes, which weakens the H-world test. Two options:
  - Keep T = 200 (the paper's setting) and rely on the T = 600 control. This is the recommendation, because
    it keeps every arm comparable with the paper.
  - Train on longer paths in every arm, at about 3 times the cost.
- **D3. A larger view breaks twin identity.** With view F, the agent sees F - 1 cells ahead. A 7-cell corridor
  arm then shows the junction from inside the room, so the rooms differ. Two options:
  - Straight arms of F cells. A room is then first entered at a lag of F + 1, which is past the half-life
    for F >= 15, so h may not be measurable.
  - A bent arm, the same for both rooms, 7 cells long with a turn after 2 cells. This hides the junction at
    any F. It needs a side-6 bent-arm control (6 networks, 0.35 GPU-h) to separate the geometry from the view.
  - The recommendation is the bent arm.
- **D4. Units.** The size sweep runs at sides 6 and 12, not 18: 2,000 units at side 18 alone costs about
  28 GPU-hours.
- **D5. Paid launch.** This is a paid launch and needs approval. The trainer is a thin wrapper over the
  `experiments/run_multi.py` loop (vmap ensemble, RMSprop, per-model clipping, log-spaced checkpoints). It
  reads stores written by `project7_retention.generate`, and must reproduce `run_multi.py`'s first 100 steps
  bit for bit at side 6 before any pilot.

**Saved per checkpoint**, at the paper's log-spaced steps. The policy and occupancy are fixed in this phase,
so they are recorded once per store. Prediction error by position comes from a post hoc pass over the shared
probe set.

## Phase 2: what the room is worth

1. **Biological question.** The hippocampus carries signals about internal state. Kennedy and Shapiro 2009
   found that motivational state changed CA1 coding when it selected the action, and left it "relatively
   unaffected ... during random foraging" (abstract read 2026-10-11). Pettit, Yuan and Harvey 2022 report
   that internal states can gate spatial maps; a literature subagent read that quote, and I did not. The
   question: does a predictive map keep the room longer when a body signal makes the room worth predicting?
2. **Mechanism.** An interoceptive input that the network also predicts, next to vision. The pRNN already
   predicts its whole input, so no module is added.
   - The site: room-local cell (3, 2) in both rooms, with nothing visible. The random walk spends 0.80% of
     steps there (15,965 of 2,000,000 steps of the shared probe set).
   - At each step at the site, an event occurs with probability pA in room A and pB in room B.
   - Fixed: the site location, and pA + pB = 1. Learned: all weights, as before.
3. **Minimal change.**
   - The input grows from 147 to 148 values, and the loss weights the new value by w.
   - At w = 1, the loss equals `F.mse_loss` over 148 values. A test checks this.
   - Every arm uses one fixed set of paths (the events are drawn once per dependence level), the same seeds,
     and the same initial weights for the shared parameters. A seeded draw initialises the new row.
   - The trainer starts from `experiments/run_round5_train.py`, which imports `run_round3_train.py`.
     `run_round3_train.py` is untracked in git, and should be committed before this phase.
4. **Controls.**
   - (a) Dependence 0 (pA = pB = 0.5): the event carries no room information.
   - (b) Dependence 0 at w = 10 (6 networks): this adds gradient on the event but no worth. If h rises here,
     the effect comes from the gradient, not from worth.
   - (c) An untrained network with the same input (step 0 of each seed).
   - (d) The extended filter equals `ceiling_exact.run_filter` exactly when pA = pB.
5. **Prediction.** See `declared_predictions.md`, Phase 2: P2.0, P2.1 (the user's 5-of-6 rule) and P2.2.
6. **Diagnostic on ground truth.**
   - The extended filter is checked against `ceiling_exact` at pA = pB. It is also checked on a toy case,
     pA = 1 and pB = 0, where any event makes the ceiling 1.
   - The worth of the room, the Bayes drop in weighted loss when the room is known, is computed exactly for
     each arm before training and checked by simulation.
   - The retention estimator runs its selftest.
7. **Interpretation and scope.**
   - Worth-sensitive: over-folding is economical, and the result goes in the fold paper.
   - Null: the time is a property of the network's dynamics. That agrees with Kennedy and Shapiro, and the
     question moves to the controller arm (not in this round).

**Arms.**
- Dependence 0, 0.25, 0.5, 0.75 and 1 at w = 1: 30 networks.
- w = 0, 0.1 and 10 at dependence 0.5: 18 networks.
- Dependence 0 at w = 10: 6 networks.
- Total: 54 networks, about 54 NE, 3.2 GPU-hours, about $6.

**Pilot.** 2 seeds at (dependence 0.5, w = 1) and 2 seeds at (dependence 1, w = 10). It checks P2.0, that the
event is learned, and the time per network.

## Not in this round: the homeostatic controller (design note)

Purpose: measure what a state-driven policy adds to a map that never sees reward. The Phase 2 random-walk arm
is the comparison, so the difference between the two arms is the policy's contribution. Kennedy and Shapiro
2009 give the animal expectation. The state should matter when it selects the action (this arm), and it
should matter little under random foraging (Phase 2).

**Body and world.**
- One energy variable z. It falls by a fixed amount per step and by a further amount per forward step. It rises
  when an eating event occurs.
- Eating uses the Phase 2 site and event rule (room-local cell (3, 2), probability pA in room A and pB in room B).
  The event statistics therefore match a Phase 2 arm.
- There are two food layouts.
  - Invisible food: nothing is drawn at the site, as in Phase 2.
  - Visible in both rooms, nourishing in one: the same floor tile at the site in both rooms, with pB = 0. The
    views stay identical between the twins, and only the consequence differs.
- Food that is visible in one room only is excluded. It is a room cue, and the paper's cue result already
  covers that case.

**Controller.**
- A tabular Q-learner on true state: cell, heading, room and a binned z.
- It is rewarded by drive reduction, as in Keramati and Gutkin 2014: r = D(z) - D(z') with D(z) = |z* - z|^n.
- It is trained first, then frozen, so that the map cannot change the behaviour.
- With food in one room, the policy is not equivariant, by design.

**The state and the map.** Each condition uses the same frozen controller stream.
- Hidden: the map sees views, movement and heading only. Any effect comes through what the agent sampled.
- Input: z is one more input, with loss weight 0.
- Predicted: z is an input and a prediction target, with loss weight 1. A target that is not also an input
  would be supervision, which is excluded.

**Yoked controls.**
- One network on the identical stream with no z channel.
- One network whose z channel comes from a different agent's stream. This breaks the link between z and place
  while keeping the statistics of z.

**Baseline.** An untrained network with the z input.

**Comparison with Phase 2.**
- Controller networks and Phase 2 random-walk networks are measured on the same paths: the shared probe set
  and the controller's own paths. This removes the path artefact.
- The Phase 2 arm is chosen to match the controller arm's event dependence and loss weight.
- The paired difference on identical paths is the policy's contribution. The 4.1 floor applies only to
  comparisons across different path sets.

**Ceiling.** The controller's behaviour reveals the room, for example by heading for food. The ideal observer
must therefore include the controller's policy. That filter tracks z and the controller's action
probabilities in addition to the state. It must equal the Phase 2 filter when the policy is replaced by the
random walk (test).

**Cost.** The controller trains on CPU in minutes. The maps cost the same as Phase 2 networks, 1 NE each.
