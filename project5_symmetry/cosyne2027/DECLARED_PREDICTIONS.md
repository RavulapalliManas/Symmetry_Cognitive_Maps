# Declared predictions: does retention follow predictive worth? (2026-10-06)

Written before any new result in this directory was computed. Timing, stated plainly: the graded room-report
run (Round 5, program/DESIGN_round5_graded_20261006.md, committed b1a2037d with its own predictions P0-P4) was
launched minutes before this file was written, and none of its results exist yet. The landmark-pilot reanalysis
(step 2) and any predictive-difference training (step 3, second family) come after this file.

## Quantities (main-text retention pipeline; analysis/stage2_retention.py as used by r3_eval_worker.py)

- Lag: steps since the last input that differed between the rooms (main-text clock).
- Eligible steps: room steps with exact-filter ceiling B >= 0.99. Path-held-out decoder.
- Half-life h: lag at which room decoding falls halfway from the ceiling to the memoryless floor
  (half_lag_logit). Main text, translated rooms, n = 8: 14.6 (95% interval 14.0 to 15.2).
- Long-lag retention R20: fraction of the ceiling above the floor kept at lags >= 20 (rho_tail_logit).
  Main text: 0.010 (n = 8); Round 3 base_tr 0.021 and roomaux 0.990 (n = 6 each).
  R30 (lags > 30) is reported as secondary where enough eligible steps exist.
- Worth W: reduction of the converged k = 5 prediction error on knowable steps by knowing the room, as a fraction
  of that error (worth_summary.csv quantity v). Main text, translated rooms: W = 0.061.
- Payoff frequency F: fraction of knowable steps on which the room changes the next five views. Main text: 0.008.

## Outcome (a): retention rises with how often or how much the room pays for prediction

Across purely predictive conditions (no supervised room loss) whose W spans at least a factor of 10:
- a1. Spearman correlation between W and h over networks > 0, one-sided p < 0.05.
- a2. The highest-W condition has median h >= 29 steps (2x the baseline 14.6), OR median R20 >= 0.25.
- a3. Conditions are ordered by W in their median h, with at most one inversion.

## Outcome (b): a fixed horizon that predictive worth does not move

Across the same predictive conditions:
- b1. Every condition has median h between 10 and 22 steps (14.6 +- 50%).
- b2. Every condition has median R20 <= 0.10.
- b3. The supervised rate arms of Round 5 do move retention (Round 5 P0 holds: roomaux median R20 >= 0.90). Without
  b3, a fixed horizon could be a capacity limit, not an objective effect.

If neither (a) nor (b) holds, the result is reported as intermediate, with the numbers. The abstract's causal
paragraph follows whichever outcome the data support.

## What would not count

- The landmark pilot (wall 0.1, centre 0.25, corner 1.0) has four networks per condition and was trained for its
  own step budget, not 80,000 steps. It is exploratory. It can support or contradict the direction, but it cannot by
  itself confirm (a) or (b).
- The Round 5 rate arms vary a supervised reward, not W. They are plotted against reward rate p, never on the W axis.
- A condition whose visual difference makes the room readable from the current view on most knowable steps has no
  long silent lags; it does not test memory. Each predictive condition must keep enough silent, knowable steps at
  lags > 30 (exact-filter count >= 1,000 per condition before training).

## Correction (added 2026-10-06, after the pilot reanalysis; the predictions above are unchanged)

The line "The landmark pilot ... was trained for its own step budget, not 80,000 steps" is wrong. The pilot
checkpoints record n_steps = 80,000 (paths of 600 steps). Source: data/pilot_v1/README.md. The pilot remains
exploratory: 4 networks per condition, and its worth spans 4.2x (0.038 to 0.160), below the declared 10x, so it
cannot decide outcome (a) or (b).

Departure from the plotting rule above: figure panel c places the Round 5 report arms and the prediction-only
networks on one axis, the largest loss reduction per knowable step that remembering the room can give
(prediction: W x L_ref; report: p ln 2 / r, program/round6_review/data/payoff_ratio.txt). This axis is not W. Both
quantities are upper bounds on loss reduction, and their comparison is an inference, not a measured gradient.
