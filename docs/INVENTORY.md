# Inventory of existing work (master spec Part 2, experiment X0.2)

Paths are relative to the repository root. "Host" is cpu-angad (`~/symm/...`). "Archive" is
`~/symm/_cold_archive_20261019/<name>.tar.zst`; its file lists are in
`~/symm/scratch/p7_x0/archive_listings/`. "Drive" is the external drive named in
`project5_symmetry/DATA_CATALOGUE.md:18`, which is not mounted. X0.1 reproduction configs and
prediction files are in `project7_retention/reproduction/` and `project7_retention/predictions/X0.1_*.json`.

## 2.1 Models and training

| Item | Code path | Config | Test |
|---|---|---|---|
| Predictive RNN, 500 units, layer norm | `utils/Architectures.py::pRNN_th`; `utils/thetaRNN.py::LayerNormRNNCellEager` | hidden 500, dropout 0.15, hidden noise 0.03, h0 U(0, 0.1) (`experiments/run_ensemble_sweep.py:65-75`) | `test_ensemble.py::test_vmap_forward_is_bit_exact_per_model`, `test_replay.py::test_manual_rollout_reproduces_the_models_own_hidden_states` |
| Next-step and k-step losses | `pRNN_th` rollout from anchors; `training/ensemble.py::make_loss_fn`, `masked_mse` | k = 5 (0, 1, 3 in the horizon sweep), 32 anchors per 200-step path | `test_horizon_ensemble.py::test_k0_target_is_the_anchor_observation`, `::test_k0_and_k5_are_genuinely_different_objectives` |
| Training loop (vmap ensemble) | `training/ensemble.py` (`clip_per_slice`, `stacked_rmsprop`); runners `experiments/run_hd_invariance.py`, `run_multi.py`, `run_round3_train.py` | RMSprop, per-model clip 1.0, B = 8, 80,000 updates | `test_ensemble.py` (16 tests), `test_round3_train.py::test_every_arm_of_a_mode_starts_from_j3_comp_init` |
| Trajectory generation (random walk) | `environments/generate_trajectories.py`; `training/dataset.py` | 10,000 paths x 200 steps per store, `PAPER_ACTION_PROBS` | `test_dataset.py`; `test_round3_train.py::test_lean_store_matches_packed_store` |
| Heading full, one-bit (axis, parity), absent (const) | `environments/hd_encodings.py::MODES` | `--hd-modes full axis parity const` | `test_hd_encodings.py` (6 tests) |
| Heading noisy | `run_hd_invariance.py::sample_batches(hd_noise=...)` | `--hd-noise p` | no test |
| Compass ablation (archive) | deleted `runpod_runner.py` (git `411b7a58`); `experiments/run_hd_ablation.py` is a different, broken script (RA is a placeholder, line 222) | s4, 40,000 updates, heading zeroed or 0.25 | no test |
| Room-report networks | `run_round3_train.py` arm `roomaux`; `run_round5_train.py` (report rate p) | room weight 1, 80,000 updates | `test_round3_train.py::test_roomaux_changes_only_the_loss_and_scores_room_interior_steps_only`, `test_round5_train.py` (6 tests) |

## 2.2 Results that become regression tests

Published value: n is counted from the named file. Every value was recomputed from that file for
the X0.1 prediction files, except where the row says "not recomputed".

| # | Result | Published value (source) | Training config | Stored outputs | Test |
|---|---|---|---|---|---|
| 1 | Quotient law: C2 fold under axis and const, not under full and parity; C4 four-way ladder | C2 phase: full 0.967, parity 0.952, axis 0.501, const 0.502, n = 10 each (`Report/data/phase_block_fresh.csv`; `RESULTS_AND_IDEAS.md:77`). C4: 0.945, 0.855, 0.472, 0.248, n = 8 (`phase_s4_c4_block.csv`; `RESULTS_AND_IDEAS.md:80`) | `run_hd_invariance.py`, k = 5, 80,000 updates, j1_main seeds 20-29 (s4 20-27); exact command not recorded | Archive `runs_l40s` (`runs_l40s/j1_main/`); host `~/symm/results/j1_main/` | `test_phase_decoding.py` (10 tests, method only) |
| 2 | RA against SCI dissociation | Archive draft RA 0.217 / 0.114 / 0.097 and SCI 0.889 / 0.892 / 0.984 (`Report/archive/r_original_backup.tex:228,241`); data file RA 0.2232 / 0.1161 / 0.0981, SCI 0.8885 / 0.8922 / 0.9837, n = 5 / 3 / 3 (`Report/archive/stats_results_srsa.csv:14-16,29-31`). Current RA path: `isotypic_symmetry.csv`, 17 rows | Archive sweep, RTX 3060, 80,000 updates; producing code deleted (`runpod_runner.py`, git `411b7a58`) | git `c7a5398d^:project5_symmetry/results2/symmetry_sweep/`; drive `prnn_backup/checkpoints/symmetry_sweep` | `test_isotypic.py::test_ra_equals_p0_minus_p2`, `::test_ra_is_blind_to_c2_structure`; SCI and PAA: no test |
| 3 | Replay co-emerges with the fold at the same horizon k | Coverage / wake, s2, n = 6 per cell: k1 full 1.30, parity 0.80, axis 0.45, const 0.31; k0 0.30-0.37 (`replay_k{0,1,3,5}.csv`; `analysis/run_replay.py:7-18`; `NUMBER_MAP.md:123-124`). Phase k1 0.975 / 0.941 / 0.545 / 0.546 (`phase_horizon_k1.csv`) | `run_hd_invariance.py --k {0,1,3} --seeds s2=6`, 80,000 updates | Drive only (`DATA_CATALOGUE.md:40`) | `test_replay.py` (7 tests), `test_horizon_ensemble.py` |
| 4 | Compass ablation controlling both | Current lineage (const encoding in training): C2 phase const 0.502 against full 0.967; replay const 0.31 against full 1.30 at k1 (rows of 1 and 3; `Report/data/README.md:183-201`). Archive lineage: sRSA 0.615 / 0.260 / 0.258, n = 2 each (`r_original_backup.tex:271-296`), not recomputed | Current: as 1 and 3. Archive: s4, 40,000 updates, runner deleted | Archive lineage: git `c7a5398d^:.../results2/ablation/` | no test |
| 5 | Over-folding pilot and graded-cue sweep | Pilot: R20 medians 0.003 / -0.027 / -0.001, Spearman(W, R20) = 0.0, n = 12 (`cosyne2027/RESULTS.md:46-52`), not recomputed. Graded cue: room_gen Spearman 0.92 over d' (`NUMBER_MAP.md:125`), d' 0 to 3: 0.510 to 0.593 (`weakbreak_snr.csv`, 64 rows) | Pilot: `run_overfolding.py train --block pilot` (`~/symm/launch_overfolding/run.sh`), 12 networks, 600-step paths, 80,000 updates. Cue: `run_multi.py --groups weakbreak`, 80,000 updates | Pilot: S3 only (prefix mismatch, see Gaps). Cue: drive (`pod_backups`); replicate j6 finals in archive `runs_l40s` | `test_overfolding.py` (22 tests, method only); graded cue: no test |
| 6 | Translated-room half-life, secondary clock | 14.62 mean, 14.42 median, 13.94 to 15.68, n = 8 (`stage2_retention_networks.csv`, translation, step 80000, `half_lag_net_logit`; `program/ANALYSIS_20261005.md:24`) | j3_comp: `run_multi.py` compartment group, k = 5, 80,000 updates, seeds 20-27 (S = 16, L40S); `run_round3_train.py` arm `base_tr` reproduces its initial weights bit for bit | Host `~/symm/scratch/p7_side_inputs/runs_l40s/j3_comp/compartment/translation/seed_20..27/` (ckpt 0, 80000, final); full set in archive `runs_l40s` | `tests/project7_retention/test_side_retention.py` (7 tests, method); `test_metrics_synthetic.py::test_half_lag_recovers_a_planted_half_life` |
| 7 | Junction-contrast sweep and payoff ratio | No trained contrast pilot exists; the 5-80/255 sweep is oracle only: one-step value 256-fold, contrast squared (`EXPERIMENT_LEDGER.md` section 19; `project7_retention/reports/data/pomdp_quantities.csv`, tags `contrast_corrected_c*`). The "338" is 337.5 = report payoff at p = 0.008 (7.3619e-3 = p ln 2 / r, r = 0.7532) divided by the prediction payoff per knowable room step V = 2.1812e-5 (exact oracle, k = 5, rollout reading, upper bound) (`program/round6_review/data/payoff_ratio.txt:2,4`; `RESULTS_20261006.md:52`). It is a ratio of loss reductions, not of gradients; no gradient ratio was ever measured. L_ref 3.601e-4, n = 8 (`worth_lref.csv`) | Oracle: `worth_exact.py --part room`, `payoff_ratio.py`; L_ref from j3_comp translation networks | `project5_symmetry/program/round6_review/data/payoff_ratio.txt`; host `~/symm/results/worth/` | No test for the ratio; `test_pomdp_contrast_design.py` (9 tests) for the oracle sweep |
| 8 | Room subspace and position R^2 | Memory subspace W at 95%: 20 to 24 dimensions, median 21; position R^2 with W ablated 0.9972 to 0.9983, intact 0.9996, n = 8 (`r3causal_memory_networks.csv`; `program/si_round3_numbers_output.txt:203,216`). These are the base translation networks (j3_comp), not the room-report arm. Room-report tail retention 0.990 against 0.021 (`r3eval_networks.csv`; `EXPERIMENT_LEDGER.md` 2.10) | j3_comp (as 6); roomaux: `run_round3_train.py`, seeds 20-25, 80,000 updates | Host `~/symm/results/round3_causal/`; roomaux checkpoints in archive `runs_round3` | No test for W or R^2; `test_round3_train.py` (training only) |
| 9 | Dynamical-systems analyses | Translation: one fixed point shared by both rooms at 160 of 160 positions; rotation, identical held input: 44 of 160 positions with two or more stable points; slowest Jacobian mode 0.726 (translation), 0.788 (rotation), n = 8 per arrangement (`dynamics_fixed_points_*.csv`, `dynamics_summary.csv`; `program/ANALYSIS_20261005.md:58-60`) | j3_comp translation and rotation | Host `~/symm/results/dynamics/` | no test |

## 2.3 Metrics that must be kept

Synthetic tests: `tests/project7_retention/test_metrics_synthetic.py` (X0.2). Each test imports the
current code path and builds a positive and a negative case.

| Metric | Code path | Synthetic test | Result |
|---|---|---|---|
| PAA | `experiments/run_hd_ablation.py::compute_PAA_gain` | `test_paa_detects_rotated_seed_of_an_anisotropic_code`; `test_paa_detects_rotated_seed_of_an_isotropic_place_code` (strict xfail) | Anisotropic code: 0.692 rotated, -0.681 aligned (bar 0.05), pass. Isotropic place code: 0.033 rotated, fail (finding) |
| PAA, corrected (added 2026-11-19) | `experiments/run_hd_ablation.py::compute_PAA_gain_corrected` (turn about the centre of the occupied grid; the original turns the 1..16 block about 8.5, which is not a symmetry of the 1..18 `SymmetryArena`) | `test_paa_corrected_equals_original_on_its_grid_and_detects_a_turn_on_the_18_cell_arena`; `test_paa_isotropic_turn_is_indistinguishable_from_an_independent_seed` | Equals the original on 1..16 (0.6916 both). 18-cell arena, anisotropic code: 0.585 turned, -0.638 aligned, pass. Isotropic code: 0.012, still below the bar. Not fixable by any seed-to-seed statistic: with independent centres the turned and aligned seeds give 0.010 (SD 0.017) and -0.010 (SD 0.012), 20 draws each |
| RA (isotypic) | `analysis/isotypic.py` (`isotypic_spectrum`, `ra_from_spectrum`), used by `analysis/run_spectrum.py` | `test_ra_isotypic_detects_c4_aliasing_not_disambiguated_code`; `test_ra_detects_c2_aliasing` (strict xfail, known) | C4 fold 1.000, no fold -0.083, noise -0.001, pass. C2 fold -0.082 (known blind spot). Finding (20 November): `isotypic.rate_maps` keeps the last state per cell when given raw states, as `run_spectrum.py` passes them; on trained networks this halves RA (S4 0.133 against 0.230 on position means), and on noisy synthetic states a C4 fold reads 0.386 against 0.911 (`test_published_and_isotypic_ra_separate_on_noisy_states`) |
| RA (legacy) | `legacy/full_analysis_part1.py::compute_ra` | `test_ra_legacy_detects_c4_aliasing_not_disambiguated_code` (strict xfail) | C4 fold 0.566, fail (finding: binning off by one) |
| RA (legacy), corrected (added 2026-11-19) | `legacy/full_analysis_part1.py::compute_ra_corrected` (one bin per integer cell, exact quarter turn, cells occupied before and after the turn) | `test_ra_corrected_detects_c4_aliasing_not_disambiguated_code` | C4 fold 1.000, no fold 0.172, noise 0.001; pass |
| SCI | `evaluation/metrics.py::sci` (ratio; published convention); `legacy/full_analysis_part1.py::compute_sci` (1 - ratio) | `test_sci_metrics_ratio_low_under_collapse_near_one_without`; `test_sci_legacy_high_under_collapse_near_zero_without` | metrics: C4 fold 0.000, no fold 1.136, noise 1.000; legacy: 1.000, -0.056, 0.004; pass |
| C2-Contrast | `legacy/full_analysis_part1.py::compute_c2_contrast` | `test_c2_contrast_negative_only_under_c2_collapse` | Relative to mean distance: C2 fold -1.180, no fold 0.042, noise 0.002, C4 fold 0.000; pass |
| DTG | `evaluation/metrics.py::dtg_curve` over `metrics.srsa` | `test_dtg_sign_follows_the_metric_built_into_the_code` | Euclidean code +0.022, city-block code -0.022, noise 0.000; pass |
| Geodesic sRSA | `analysis/run_tda.py::metric_fidelity`, `geodesic_matrix` (BFS) | `test_geodesic_srsa_prefers_a_code_that_follows_walls`; `test_geodesic_matrix_matches_scipy_dijkstra` | Annulus: geodesic code 0.988, Euclidean code 0.903, noise -0.009; BFS equals Dijkstra exactly on 292 cells; pass |
| Persistent homology | `analysis/tda.py::betti1` (ripser, Z_47, shuffle floor) | `test_persistent_homology_counts_one_loop_in_a_ring_and_none_in_a_disk` | ring b1 = 1, disk b1 = 0; pass |
| Participation ratio | `analysis/stage2_subspace.py::participation_ratio` | `test_participation_ratio_counts_equal_variance_dimensions` | 10.000, 1.000, 2.999 (3 sampled dimensions); pass |
| Room and position decoders | `analysis/run_compartments.py::decode_room`; `analysis/stage2_retention.py::path_predictions`, `score`, `half_lag` | `test_room_and_position_decoders_separate_fold_rate_and_global_remap`; `test_retention_room_decoder_reads_room_only_when_present`; `test_half_lag_recovers_a_planted_half_life` | fold gen 0.504 seen 0.479; rate remap 1.000 / 1.000; global remap 0.415 / 1.000; position R^2 0.813 against -0.281 without position; retention decoder 0.981 against 0.496; half-lag 14.606 for a planted 14.6; pass |
| Replay detector | `analysis/run_replay.py::path_stats` (with `offline_rollout`) | `test_replay_detector_separates_continuous_paths_from_shuffled_positions` | walk continuity 1.000, step 1.0; shuffle 0.070, 8.198; pass |

## 2.4 The Stage 1-2 build

| Item | Code path | Config | Test |
|---|---|---|---|
| Shared world interface | `project7_retention/pomdp/model.py` | `World`, `Latent` | `test_pomdp_model.py` (7 tests); `pomdp_independent_bruteforce.py` |
| Exact oracle | `project7_retention/pomdp/oracle.py` | both lags (`lag_moved`, KL 0.01 nats; `lag_discriminating`) | `test_pomdp_oracle.py` (21 tests) |
| Six layout families | `project7_retention/pomdp/layouts.py::FAMILIES`; `CORRECTED` = stub 22, link 23 | `layouts.make(family=...)` | `test_pomdp_layouts.py` (29 tests) |
| Touch, odour, self-motion channels | `project7_retention/pomdp/senses.py`, `channels.py` | sniff rate, confusion, trace, noise | `test_pomdp_senses.py` (28 tests) |
| Calibration tool | `project7_retention/pomdp/calibrate.py` | target bound 0.9 | `test_pomdp_matched.py`, `test_pomdp_lagged.py` |
| Matched-information family | `project7_retention/pomdp/matched.py` | link start, randomised destination | `test_pomdp_matched.py` (21 tests; 2 strict xfail) |
| Lagged cue (decision D3) | `project7_retention/pomdp/lagged.py` | L = 2 to 32 | `test_pomdp_lagged.py` (9 tests) |
| Ridged floor | `project7_retention/pomdp/terrain.py` | `make_ridged` | `test_pomdp_terrain.py` (20 tests) |
| Quantity and matched scripts | `project7_retention/analysis/pomdp_quantities.py`, `pomdp_matched.py` | `oracle_tables_20261118/queue_tables.sh` | `test_pomdp_contrast_design.py`, `test_pomdp_matched.py` |
| Result tables | `project7_retention/reports/data/pomdp_quantities.csv` (155 rows), `pomdp_matched_routes.csv` (6 rows); development tables `*_dev.csv` | n = 500 paths x 200 steps, seed 0 | regenerated in X0.1 for the contrast rows c5 and c80 |

## Counts

- 2.1: 8 items, 6 with a test, 2 without (noisy heading, archive compass ablation).
- 2.2: 9 results. Each has method tests for part of its pipeline, and none had a regression test on
  its published number before X0.1. 3 have no test at all (4, 9, and the payoff ratio in 7).
- 2.3: 11 metric code paths, all with a synthetic test now. 2 fail it (PAA on an isotropic code;
  legacy RA). Corrected variants of both were added under new names (owner decision, 2026-11-19);
  the RA variant passes; the PAA variant fixes the turn centre but cannot fix the isotropic case. Before X0.2, 4 had a method test elsewhere (isotypic RA: `test_isotypic.py`;
  persistence: `test_tda.py`; replay: `test_replay.py`; decoders: `test_compartments.py`,
  `test_side_retention.py`), and 7 had none (PAA, legacy RA, SCI, C2-Contrast, DTG, geodesic sRSA,
  participation ratio).
- 2.4: 10 items, all with tests.

## Gaps and disagreements

- `~/symm/repo` lacked 85 `project5_symmetry` source files that the Mac copy has, among them
  `legacy/` and the round 4 to 6 runners. They were added without overwriting
  (list and sha256: `~/symm/results/project7/X0_20261119/sync/`). `training/inits.py` differs
  between the two copies in comments only; it was not synced.
- Item 2: the code that produced the published RA, SCI, PAA and C2-Contrast was deleted. The
  current RA path gives 0.090 / 0.107 / 0.235 on the 17 backup networks, not 0.098 / 0.116 / 0.223.
  The draft states n = 7 / 5 / 5; the data file has 5 / 3 / 3. Recovered (X0.1 cross-test, 20 November):
  the published networks are git `c7a5398d^:project5_symmetry/results2/symmetry_sweep/` (s1 and s2 seeds
  0-2, s4 seeds 0-4, with `evaluation.pkl`). On their stored `evaluation.pkl`, `runpod_runner.py` at git
  `411b7a58` (`_compute_ra_from_position_hidden`) gives RA 0.0980 / 0.1163 / 0.2234, and
  `analysis_pipeline.py` at git `c2bf361c` (`compute_sci_for_seed`) gives SCI 0.9811 / 0.8932 / 0.8879
  (`~/symm/results/project7/X0.1_20261119/r2_cross/r2_cross.csv`).
- Item 5, pilot: `~/symm/launch_overfolding/run.sh` writes to the S3 prefix `pilot_20261004_retry1`,
  and `cosyne2027/data/pilot_v1/README.md:8` read from `pilot_20261004_optimized`.
- Item 7: the spec's "prediction gradient about 338 times weaker" does not exist in any file. The
  only "gradient signal" text is `docs/build_prompts.md:281`.
- Item 8: the spec's "room-report result" numbers (20-24 dimensions, R^2 about 0.997) come from the
  base translation networks.
- `EXPERIMENT_LEDGER.md:312-313` cites `ANALYSIS_20261005.md:56` and `:58` for 160 of 160 and
  44 of 160; the lines are 58 and 59.
- The spec says 273 tests passed; section 19 counts 376 passed, 4 skipped, 2 xfailed.
