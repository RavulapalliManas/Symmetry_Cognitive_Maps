# cosyne_gaps_v1: Round 3 roomaux vs base_tr, repetition score and TD value readout split by knowability

Date: 2026-10-06. Machine: cpu-angad. Every job ran under `nice -n 19` with BLAS/OMP threads = 4 and torch threads = 4, at most 2 jobs at a time.
Checkpoints: `~/symm/runs_round3/gpu/runs/{base_tr,roomaux}/seed_{20..25}/ckpt_final.pt` (translated two-room maze). Pairs are by seed. Data store: `~/symm/data/compartment/translation` (the checkpoint meta `store`).

## Files

| File | Content |
|---|---|
| `scripts/gap2_repetition.py` | Gap 2. Imports `run_compartments.collect`, `label_rooms`, `decode_room`, `repetition_index` unchanged. |
| `scripts/gap1_td_knowable.py` | Gap 1. c2 TD readout, with evaluation split by the exact-filter ceiling B and by lag. `--selftest` = ground truth. |
| `scripts/gap1_combine.py` | Concatenates `gap1_parts/*_summary.csv` and `*_curve.csv`. |
| `scripts/paired_stats.py` | Paired roomaux minus base_tr, exact two-sided Wilcoxon signed-rank (n = 6, smallest possible p = 0.03125). |
| `scripts/run_gap1_{base_tr,roomaux}.sh` | The two launch loops (one tmux session each). |
| `gap2_repetition_per_network.csv`, `gap2_repetition_paired.csv` | Gap 2 results. |
| `gap1_td_per_network.csv`, `gap1_td_curves.csv`, `gap1_td_paired.csv` | Gap 1 results (12 networks, 564 curve rows). |
| `gap1_parts/selftest_s20_selftest.csv` | Gap 1 ground-truth check. |
| `logs/` | stdout and `/usr/bin/time -v` of every run. `gap1_selftest_run1_superseded.log` is a first selftest run, superseded only to add a room-only agreement column. |

## Definitions (taken from existing code, not new)

- Repetition score: `run_compartments.repetition_index`. Median over the 100 highest-variance units of the Pearson correlation between a unit's mean-activity map in room A and in room B, over matched local cells visited at least 5 times in both rooms. 40,000 states per network.
- Room decoding: `run_compartments.decode_room`. `room_gen` = logistic regression, whole local cells held out. `room_seen` = 15-NN, random split. Both on all room-interior states, room-balanced.
- TD readout: `c2_td_discrimination` constants and zones. 1,000 training paths, 200 held-out paths, evaluations at episodes 1, 2, 3, 5, 8, 12, 18 and every 25. Criterion AUC >= 0.8.
- Knowable step: B >= 0.99, where B is the exact ideal-observer ceiling from `ceiling_exact.run_filter` (signal 'full'), computed as in `stage2_retention.batch_ceiling`. Unknowable: B < 0.99.
- Lag: steps since the last informative input, `stage2_retention.render_table` + `lags`.
- Cross AUC: goal zone of room A against the partner zone of room B. "strat" = stratified by local cell (c2 dwell analysis: per cell, at least 3 states per room, count-weighted mean). Unstratified = c2's original `cross`.
- Value transfer: `ratio_VB_VA` = mean V(B zone) / mean V(A zone). `leak` = c2's (V_B - V_farA) / (V_A - V_farA). Both on the same split of states.

## Deviations from the existing scripts

1. `LazyTrajectoryDataset` instead of `TrajectoryDataset` (same sorted files, same index order, same tensors).
2. Gap 1: `torch.manual_seed(seed)` before the forward pass, so the random initial hidden state is reproducible. c2 does not seed it.
3. Gap 1: states truncated per path to n = min(len(h), len(pos), len(act)) = 195.
4. Gap 1: the TD readout is trained on all steps, as in c2. Only the evaluation is split.

## Checks

- Gap 2 validation: base_tr repetition is 0.9965 to 0.9983 (6 networks). The manuscript's translated-room value is 0.997. PASS.
- Gap 1 knowable split (all 12 networks): knowable fraction of room steps = 0.159 to 0.197 on the 200 evaluation paths. The manuscript states 21% (62,043 of 301,357 room steps). The fraction depends on the path sample; the stage2 30,000-state samples give 0.151 to 0.183.
- Gap 1: inside rooms, B >= 0.99 agrees with lag >= 0 on 100% of steps in all 12 networks. The minimum lag of a knowable room step is 4. The lag 0-3 bin is empty, as expected.
- Gap 1: stored views equal rendered views at every evaluation step (the script aborts otherwise).
- Gap 1 selftest (seed 20 paths, no network): unfolded place code reaches criterion on all splits (AUC 1.0); noisy folded code stays at 0.498 to 0.510 on all splits; folded code plus a room-B offset ONLY on knowable steps gives stratified AUC 0.939 knowable, 0.495 unknowable; raw views (memoryless) 0.467 knowable, 0.506 unknowable. PASS.
- Gap 1 reproduction: base_tr all-steps cross AUC (unstratified) mean 0.498, range 0.479 to 0.514. The manuscript value for the original networks is 0.499. PASS.
- Memory: Gap 2 peak 0.90 GB (one process, 12 networks). Gap 1 per network 1.32 to 1.40 GB. Gap 1 selftest 2.62 GB: it holds 4 synthetic codes at once, so it is above the 1.6 GB docstring estimate, which covers the network runs only. All are below the 4 GB limit.

## Results (n = 6 pairs each; values from `*_paired.csv`)

- Repetition: roomaux mean 0.893 (range 0.789 to 0.982) against base_tr 0.997. Lower in 6 of 6 pairs, Wilcoxon p = 0.03125.
- Room decoding on all room states (`room_gen`): roomaux 0.597 against base_tr 0.510. Higher in 6 of 6, p = 0.03125. Most room steps are unknowable, so this value is capped near 0.6.
- TD cross AUC, knowable steps, stratified: roomaux 0.970 (0.879 to 1.000) against base_tr 0.509. Higher in 6 of 6, p = 0.03125.
- TD cross AUC, unknowable steps, stratified: roomaux 0.507 against base_tr 0.503, p = 0.219.
- TD cross AUC, all steps, unstratified: roomaux 0.626 against base_tr 0.498, p = 0.03125. No network reaches 0.8 on all steps in 1,000 episodes.
- Episodes to criterion, knowable steps: roomaux 2 to 12; base_tr never (censored at 1,001).
- Value transfer ratio V(B)/V(A), knowable steps: roomaux -0.086 (-0.305 to 0.141) against base_tr 1.027 (0.992 to 1.104), p = 0.03125.
- base_tr knowable AUC by lag (stratified): 0.680 at lag 4-10, 0.558 at 11-20, 0.492 above 20 (86 to 116, 168 to 225, 989 to 1,424 states per network).
