# Cosyne pilot reanalysis and predictive-family feasibility (cosyne_pilot_v1, 2026-10-06)

Source on cpu-angad: `~/symm/results/cosyne_pilot_v1/`. This directory is a copy without the checkpoints
and decoder caches. No training was run. No existing script or result was modified.

## Inputs

- Pilot checkpoints: 12 files, `ckpt_80000.pt`. They were downloaded from the pilot S3 prefix
  `pilot_20261004_optimized/artifacts/runs/pilot/<condition>/seed_0{0..3}/` with the presigned GET links in
  `~/symm/results/overfolding_review40k/all_access.json`. No copy existed on cpu-angad.
- Checkpoint metadata, read from all 12 files: conditions `landmark_wall_c0.1`, `landmark_centre_c0.25`,
  `landmark_corner_c1`. Seeds 0 to 3. `n_steps` = 80,000, `step` = 80,000. Path length 600, k = 5, hidden 500,
  truncation 200, `room_weight` 0, pixel noise sigma 0, hidden noise 0.03, translation, full heading code.
- This differs from `DECLARED_PREDICTIONS.md`. That file says the pilot "was trained for its own step budget,
  not 80,000 steps". The checkpoints say 80,000 steps.
- The pilot has no baseline (no-landmark) condition. Validation uses the 8 main-text translation networks
  (`~/symm/runs_l40s/j3_comp/compartment/translation/seed_20..27/ckpt_80000.pt`).
- `input/`: copies of `worth_lref.csv`, `worth_summary.csv`, `stage2_retention_networks.csv`, `per_network.csv`.

## Scripts

| File | Purpose |
|---|---|
| `pilot_common.py` | Landmark world: the `ceiling_exact` world with the condition's Maze float views. Stage-2 informative rule on those views. Maze path dataset. |
| `pilot_retention.py` | Copy of `stage2_retention.main` (as `r3_eval_worker.py` calls it, `--knn`). Adds R30 and a sensitivity clock. |
| `pilot_worth.py` | W and F through the unchanged `worth_exact.worth`/`summarise`. Silent knowable counts. Table checks. |
| `pilot_tint.py` | Tint W, with a noisy-observer copy of `worth`. Tint counts. |
| `run_retention_queue.sh`, `run_sensitivity_queue.sh`, `run_partB_chain.sh` | Job queues. Nice 19, 4 threads, one process per queue. |
| `aggregate.py` | Tables and `summary.json`. |

Measured peak RSS: retention 0.82 to 1.14 GB, worth 0.53 to 0.55 GB, tint 0.41 to 0.51 GB. All are below 4 GB.

## Validation

1. Tables (`check_tables.json`). The baseline Maze views equal `stage2_retention.render_table` views exactly.
   The informative sets are identical (80 states). The observation partitions are identical. For the three pilot
   conditions, `ceiling_exact.run_filter` on the landmark world and the independent `Maze.filter` agree to 0.0
   on 48 paths each. The arbitrary-cell landmark renderer reproduces the three named Maze placements exactly.
2. V1, same store paths, 8 main-text networks (`validation_v1.csv`). Mean h is 14.613 (saved: 14.618).
   The largest per-network difference in h is 0.024 steps. The largest per-network difference in R20 is 0.0014.
   The eligible counts are identical. The k-NN half-life is identical to 2e-15. The small logistic differences
   come from solver nondeterminism. No input differs.
3. V2, Maze-generated 200-step baseline paths, 8 main-text networks (`validation_v2.csv`). Median h is 14.81.
   The bootstrap 95% interval is 14.40 to 15.47. The range is 13.84 to 15.75. The main text reports 14.6.
4. Worth (`worth_pilot.csv`, baseline row). W = 0.06058 and F = 0.00794 on 57,774 steps. These equal
   `worth_summary.csv` exactly. The tint code with d = 0, q = 0 gives the same two numbers.

## Part 1: pilot networks, main-text clock (`pilot_networks.csv`, `pilot_conditions.csv`)

n = 12 networks, counted with `len()`. There are 4 per condition. Lag = steps since the last input that
differed between rooms. In these conditions this includes seeing the landmark. It also includes room-A steps
whose twin view in room B would show the landmark.

| Condition | W | F | h | R20 median [95% CI] | R30 median [95% CI] | Q median | n eligible | n eligible, lag > 30 |
|---|---|---|---|---|---|---|---|---|
| wall c0.1 | 0.0379 | 0.305 | undefined in 4/4 | 0.003 [-0.021, 0.027] | -0.002 [-0.038, 0.039] | 0.9978 | 44,515 to 45,031 | 5,515 to 6,031 |
| centre c0.25 | 0.0393 | 0.381 | undefined in 4/4 | -0.027 [-0.044, 0.019] | -0.015 [-0.076, -0.009] | 0.9979 | 41,550 to 42,044 | 2,550 to 3,044 |
| corner c1 | 0.1599 | 0.218 | undefined in 4/4 | -0.001 [-0.017, 0.019] | 0.016 [-0.020, 0.030] | 0.9979 | 45,643 to 45,849 | 6,643 to 6,849 |

- h is undefined in all 12 networks. rho is below 0.5 already at lag 1, the first scored bin.
  `half_lag` returns NaN in that case. The largest rho at lag 1 is 0.081. Under this clock, the pilot networks
  carry no decodable room signal on silent steps at any lag.
- The bootstrap intervals use 10,000 resamples of 4 networks. With n = 4, they are coarse.
- An exploratory Spearman correlation between W and R20 gives rho = 0.0, with p = 1.0 and n = 12.
  The Spearman correlation between W and h cannot be computed.
- The pilot's own analysis agrees (`per_network.csv`, step 80,000). Its retention bins are near 0, and its
  all-interior room accuracy is 0.502 for wall seed 0.

Sensitivity (not the main-text definition). With `--clock baseline`, the lag resets only at corridor and door
inputs, and landmark sightings count as silent. All 12 networks then cross: median h is 14.94 (wall),
14.84 (centre) and 14.82 (corner). The range is 13.66 to 15.88. R20 medians are 0.043, 0.034 and -0.006.
The pilot networks therefore keep the corridor-derived room memory with the baseline horizon (14.6).
They do not re-establish a room code from landmark inputs. In this sample, W does not move the horizon.
The memoryless floor under this clock is high at short lags (0.91 at lag 5 for corner seed 0), because landmark views are
in the eligible set.

## Part 2: feasibility of a purely predictive family (`feasibility.csv`, 120 rows)

Counts use 2,000 paths x 600 steps from the pilot training generator. Each count is the number of room steps
with no informative input in the last 30 steps (lag > 30) and with exact-filter B >= 0.99.

Landmarks (`worth_grid.csv`, `worth_cells_c05.csv`, `counts_landmark.csv`):

- The 3 named placements are corner, wall and centre, with contrasts 0.1, 0.25, 0.5 and 1. The finer grid
  puts the landmark at each of the 36 room-B cells, at c = 1 and c = 0.5, plus a few extra contrasts.
- For the noise-free ideal observer, the counts and F do not depend on contrast. W does depend on contrast.
  W is a quadratic in c, not proportional to c^2, because a landmark-independent term remains.
- Every landmark level passes the count requirement. The smallest count is 3,897 (cell 3,2). The named
  centre placement gives 4,008, and the named corner placement gives 102,613. The baseline gives 368,695.
- W ranges from 0.0075 (cell 5,5, c 0.01) to 0.218 (cell 4,3, c 1).

Tint (`worth_tint.csv`, `counts_tint*.csv`):

- The 8 named tint conditions (q = 0.25 and 0.5) fail the count requirement. They give 73 to 75 knowable
  silent steps at lag > 30 for q = 0.25, and 0 for q = 0.5.
- At q <= 0.1 every computed level passes. The minimum is 16,239 (d 1, q 0.1).

Verdict. A set of 3 or more levels exists that meets both rules: W spans at least 10x, and every level keeps
at least 1,000 silent knowable steps at lag > 30. Each family has a drawback, listed after the table.

| Set | Levels (W; count at lag > 30) | W span |
|---|---|---|
| Landmark, contrast >= 0.5 (recommended landmark set) | cell55 c0.5 (0.0174; 116,442), cell31 c0.5 (0.0603; 20,177), cell43 c1 (0.218; 24,244) | 12.6x |
| Landmark, any contrast | cell55 c0.01 (0.0075; 116,442), wall c0.25 (0.0409; 26,090), cell43 c1 (0.218; 24,244) | 29.1x |
| Tint, fixed q = 0.1 | d3 (0.0429; 31,550), d30 (0.137; 33,376), d100 (1.093; 33,376) | 25.5x |
| Landmark, c = 1 only | best is cell55 (0.047) to cell43 (0.218) | 4.6x, fails |
| Named landmark grid only | centre c0.1 (0.0338) to corner c1 (0.160) | 4.7x, fails |
| Named tint grid only | none passes the count | fails |

Drawbacks:

- The landmark W is the W of an ideal observer that detects any contrast exactly. The pilot networks did not
  use even the c = 1 corner landmark for room memory (Part 1). The low-W end of every landmark set depends on a
  low-contrast or far-corner landmark that a network may ignore. A network that ignores it lives in a world
  closer to the baseline, with W = 0.061.
- The landmark set with c >= 0.5 clears the bar by 12.6x against 10x. Its middle level was chosen by the
  geometric-mean rule in `aggregate.py`.
- The tint set needs d = 100 for its top level. That is an added 0.41 per pixel on 10% of room-B steps.
- Tint W comes from a modified worth estimator (see the deviations below). Tint F is 0.90 to 0.99, against
  0.008 for the baseline. Under tint, F measures a different event and is not comparable.
- W is not monotone in d at q = 0.1. The values are 0.054 (d 1), 0.043 (d 3) and 0.052 (d 10). They are
  not monotone in placement either. W also changes which steps are knowable: n knowable steps runs from
  57,774 to 296,588.

## Deviations from the main-text definitions

1. Paths for pilot retention: generated with the pilot generator (`Maze.sample`: uniform start state, paper
   action probabilities, 200 steps, seed 0 per path index). The main text uses stored `compartment/translation`
   paths. V2 shows that the main-text networks give the same h on these paths.
2. Views, informative rule and exact filter: the condition's float views (landmark included) replace the
   rendered baseline views. The stage-2 rule and `run_filter` are otherwise unchanged.
3. R30 is new. It uses the tail at lag >= 31 from a second `retention()` call with the same folds. The main
   pipeline caps eligible states at 3,000 per lag bin, so eligible counts at lag > 30 are at most 9,000.
4. When rho < 0.5 at the first lag, h is reported as undefined. `half_lag` gives NaN, and that is kept.
5. W for every condition uses the main-text L_ref (0.000360, the 8 main-text networks). It does not use the
   pilot networks' own loss.
6. Tint W (`pilot_tint.py`) replaces the exact key likelihood with the Gaussian gated likelihood of
   `Maze.filter`, targets the mean view (view + q eps in room B), and treats a gate-on step as not silent.
   With eps = 0, it reproduces the baseline exactly. With eps > 0, it is not the main-text estimator.
7. Tint lag clock: a gate-on step is informative (the `overfolding.collect` rule). Tint counts use
   `Maze.filter` on noisy inputs, and only on paths that contain a candidate step.
8. Counts use the training length (600) and the pilot generator. W uses the main-text paths
   (`real_world`, 2,000 x 200, seed 0). Landmark W runs other than the baseline and the three pilot conditions
   use horizons (1, 5) only. The k = 5 value does not depend on the other horizons.
9. Sensitivity runs (`sens_clockbase_*`) are not main-text measurements.
