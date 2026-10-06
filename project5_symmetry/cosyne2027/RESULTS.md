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

## Declared outcomes (a) and (b)

Not decided. Both are defined on purely predictive conditions (worth W varied without a supervised loss). The
landmark-pilot reanalysis and the feasibility check for such conditions were still running when this abstract was
built. Condition b3 holds: a supervised reward moves retention (Round 5 P0). The abstract therefore states the cause
as a comparison of payoff size at a matched rate, not as outcome (a) or (b).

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
- "Prediction pays too little" is supported by one matched-rate comparison and the bound. A purely predictive
  manipulation of payoff size has not been trained.
- Rewarding the room lowers repetition in the model but does not abolish it (0.893).
- The main text says retention follows time, not usefulness. A later exploratory re-analysis (round6_review) finds
  a door-distance effect inside the window; the abstract states neither.
