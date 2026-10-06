# Cosyne 2027: results, verdicts and limits (2026-10-06)

Deliverables in this directory: `cosyne2027_abstract.pdf` (two pages, A4) and `.tex`; `summary.txt` (289 words,
the text-box summary; `summary_body.tex` is the same text for LaTeX); `fig_cosyne.pdf` (built by `fig_cosyne.py`,
panel c table by `c_table.py`); `NUMBER_SOURCES.md` (every printed number recomputed by `verify_numbers.py`: 29 of 29
match); `DECLARED_PREDICTIONS.md` (outcomes a and b, commit ec36ad9a).

## Round 5: retention against room-report rate (translated rooms, seeds 20-25, 80,000 steps)

Design and predictions: `program/DESIGN_round5_graded_20261006.md` (commit b1a2037d, before training).
Source: `data/round5_eval/r5eval_arms.csv`, `r5eval_networks.csv`. R20 = fraction of the ideal-observer
ceiling above the memoryless floor kept at lags >= 20. Bootstrap: 10,000 resamples of networks.

| arm | p | n | R20 median [95% bootstrap] | R20 range | half-life median (steps) | networks never crossing half | Q median |
|---|---|---|---|---|---|---|---|
| base_tr | 0 | 6 | 0.009 [-0.009, 0.045] | -0.015 to 0.049 | 14.3 | 0 of 6 | 0.998 |
| room_p008 | 0.008 | 6 | 0.668 [0.313, 0.976] | 0.266 to 0.991 | 80.0 | 2 of 6 | 0.998 |
| room_p040 | 0.04 | 6 | 0.970 [0.943, 0.993] | 0.938 to 1.000 | never | 6 of 6 | 0.998 |
| room_p200 | 0.2 | 6 | 1.000 [0.971, 1.000] | 0.945 to 1.000 | never | 6 of 6 | 0.997 |
| roomaux | 1 | 6 | 0.954 [0.895, 1.000] | 0.888 to 1.000 | never | 6 of 6 | 0.995 |

| Declared prediction | Bar | Measured | Verdict |
|---|---|---|---|
| P0 replication | base_tr <= 0.10, roomaux >= 0.90 | 0.009, 0.954 | holds |
| P1 monotone | Spearman > 0 (p < 0.05) and ordered medians | rho 0.687, p 1.4e-5; roomaux 0.954 < p200 1.000 | FAILS (order) |
| P2 rarity | p = 0.008 median < 0.5 | 0.668 | FAILS |
| P3 graded | p = 0.04 or 0.2 strictly in (0.10, 0.90) | 0.970, 1.000 | FAILS (saturation) |
| P4 map intact | every median Q >= 0.95 | 0.995 to 0.998 | holds |

## Gap analyses on Round 3 networks (6 pairs; exact Wilcoxon p = 0.031 is the smallest possible at n = 6)

Source: `data/gaps_v1/`.

| Measure | base_tr mean | roomaux mean | pairs in direction |
|---|---|---|---|
| Value readout AUC, knowable steps | 0.509 (0.490 to 0.540) | 0.970 (0.879 to 1.000) | 6 of 6 |
| Value readout AUC, unknowable steps | 0.503 | 0.507 | p = 0.219 |
| Value carried to the twin room, knowable steps | 1.027 | -0.086 | 6 of 6 |
| Field repetition across rooms | 0.997 | 0.893 (0.789 to 0.982) | 6 of 6 |
| Position within a room, R2 | 0.957 | 0.955 | p = 1.0 |

## Declared outcomes (a) and (b): not decided

Landmark pilot (data/pilot_v1; 3 conditions x 4 networks, 80,000 steps; main-text clock):

| Condition | W | F | R20 median [95% CI] | half-life, main clock | half-life, junction clock (sensitivity) |
|---|---|---|---|---|---|
| wall c0.1 | 0.038 | 0.305 | 0.003 [-0.021, 0.027] | undefined, 4 of 4 | 14.9 (13.7 to 15.9) |
| centre c0.25 | 0.039 | 0.381 | -0.027 [-0.044, 0.019] | undefined, 4 of 4 | 14.8 (13.9 to 15.5) |
| corner c1 | 0.160 | 0.218 | -0.001 [-0.017, 0.019] | undefined, 4 of 4 | 14.8 (14.7 to 15.3) |

- (a) is not supported: R20 stays at the floor across the pilot's W range; Spearman(W, R20) = 0.0, n = 12.
- (b)'s conditions hold on the pilot (half-life 14.8 to 14.9 from the junction, R20 <= 0.10, b3 holds), but the
  pilot's W spans 4.2x, below the declared 10x. Outcome (b) is therefore not confirmed.
- The networks did not use the landmark to tell the rooms apart: room decoding is below half the ceiling one step
  after a landmark view in all 12. The ideal-observer W may overstate the worth the networks can use.
- Feasibility (no training): three-level predictive sets meeting the design rule exist (landmark contrast >= 0.5,
  W span 12.6x; tint at q = 0.1, 25.5x), each with drawbacks listed in data/pilot_v1/README.md. Not trained.

## What did not work

- P1, P2 and P3 failed. Retention is not a graded law of the report rate: it saturates by p = 0.04, and p = 0.008
  already keeps a median 0.668.
- The main-text 95% interval for the half-life (14.0 to 15.2) could not be traced. A bootstrap of the 8 network
  values gives 14.2 to 15.1. The abstract reports the range over networks (13.9 to 15.7).
- The first draft of this abstract (Report/cosyne/, matched-pair framing) was replaced on the user's instruction.
- The rate arms replace the requested weight arms (0.001, 0.01, 0.1). Rate and weight give the same mean
  gradient; the rate arms have noisier gradients.

## What we do not claim

- No statement about animals is a finding. Both animal statements are model predictions.
- The 338x payoff ratio compares two upper bounds on loss reduction. It is not a measured gradient, and it ignores
  the readout head and gradient clipping (program/round6_review/data/payoff_ratio.txt, commit b9ebb4cd).
- "Prediction pays too little" is supported by one matched-rate comparison, the bound, and a 4.2x landmark
  pilot that moved nothing. A purely predictive manipulation spanning 10x or more has not been trained.
- Rewarding the room lowers repetition in the model but does not abolish it (0.893).
- The main text says retention follows time, not usefulness. A later exploratory re-analysis (round6_review) finds
  a door-distance effect inside the window; the abstract states neither.
