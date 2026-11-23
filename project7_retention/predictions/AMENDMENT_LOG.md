# L4 pre-registration and amendments

One record of the registered L4 analysis and every change to it, for the methods section. Each file is
read-only after it is written. A later file changes only the rules it names; everything else stays as
registered. Hashes are sha256 of the canonical JSON (`content_sha256`). Times are UTC, from each file's
`written_utc`.

Scoring status. L4 training started on 19 November 2026 at 14:59. Before the first L4 scoring run, no L4
checkpoint was on the analysis host. At 21:23 on 19 November 2026 the GPU mirror on cpu-angad held only
`runs/L4_pilot`. The pilot is three networks of seed 25, which is not an L4 seed. So no L4 network was scored
before any amendment below.

| File | Written | content_sha256 | What it fixes | Why | L4 networks scored before it |
|---|---|---|---|---|---|
| `L4.json` | 2026-11-19 12:16 | d36e19495d3e8704... | Registration: 37 worlds, seeds 20-24, measures, tests A1-A9 | Owner answers A1-A9 | 0; training had not started |
| `L4_amendment1.json` | 2026-11-19 15:28 | cb57e08d4bf96188... | Target selection (A6) is value-based; 10,000 held-out paths; L4 cap 28 GPU hours | The registered target derived_m1 carries the value of position (V5 within 1.4%) and falls 8% across the payoff sweep, while derived_m4 rises 14.5-fold | 0 |
| `L4_amendment2.json` | 2026-11-19 18:23 | 057de2414dd78e88... | Lags for derived targets (class-belief KL); the contrast sweep runs without the pilot rule, raw retention | The oracle lag counter never fires for derived classes; contrast 0 changes the bound (0.7354 against 0.7953), so it is not a value-zero control | 0 |
| `L4_amendment3.json` | 2026-11-19 20:13 | c9ed4e1893c6884b... | Within-group lags: only information about the class inside a look-alike group counts; secondary lag from derived.py | Under amendment 2 the class belief tracked position (event on 40.6% of steps against 9.1%); the registered secondary lag was undefined for derived targets | 0 |
| `L4_amendment4.json` | 2026-11-19 21:23 | 77836ef4228d207b... | Scorable world: at least 200 samples per seed in at least 4 lag bins within 1-32 steps; only remedy is more held-out paths, up to 100,000 | Frozen before the amendment-3 state recount was reported, so that the threshold cannot be fitted to the counts | 0 |
| `L4_amendment5.json` | 2026-11-20 10:21 | f12120f9683e1bcb... | For derived targets a claim counts on the secondary lag; confirmatory A1 runs on the contrast sweep; the payoff-sweep A1 is reported as not computable; an exploratory payoff-sweep analysis of last_room is registered before scoring | The amendment-3 primary lag is identically 0 for derived targets; in the timed worlds derived_m4 classes are side x last_room, and the registered 0.99 bound leaves 4 samples per bin at L = 8 against 200 | 0 (checkpoints of ensembles 1 and 2 were on cpu-angad from 20 November about 00:05, unscored; no L4 scoring output exists) |
| `L4_amendment6.json` | 2026-11-20 10:34 | bc739c617a0890af... | Each sweep's confirmatory target is the variable it was built to change, checked from the sheets alone: last_room for the payoff and cue-lag sweeps (both oracle lags), derived_m4 for contrast; a value claim needs payoff and contrast to agree, Holm across the two | Amendment 5 left the value claim on the contrast sweep alone, where contrast raises value and input salience together | 0 |
| `L4_amendment7.json` | 2026-11-20 12:09 | 4a06d99484fb2428... | Scorability per outcome (half-life: 4 bins of 200; single-lag outcome: 200 in that bin); payoff result "below the detectable range" rule | Amendment 4 decided scorability per world, which excluded short-lag worlds whose single-lag outcomes may be scorable | 0 |
| `L4_amendment8.json` | 2026-11-20 20:28 | 7fc779a9ba671e0a... | Path counts: each outcome is scored at its own smallest scorable count from count_table.csv (sha256 7a7b445b...; 10,000, 20,000 or 30,000), chunk 100, quota 3,000; prefix-stream property checked, with a negative control | Amendments 4 and 7 can be read per outcome or per world; the per-outcome reading keeps each outcome at the smallest count its remedy allows | 0 (27 score files on the mirror, all driver retests on pilot and synthetic networks) |

Driver code after amendment 8 (21 November 2026, before any L4 scoring): amendment 8 cites `retention_l4.py` sha256 e69c0224...; L4 is scored with sha256 5dcc50ad.... Two changes: a score job holds only the kept steps instead of whole hidden-state paths (peak memory at 30,000 paths fell from 2,457 MB to 808 MB, under the 2 GB rule), and the job function moved out of `drive`. On the seed-25 pilot networks the outputs are bit-identical at 10,000 and 30,000 paths, and the analysis sections and outcome gates are identical (scratch/p7_L3/e2e_a8, e2e_a8_v2). No analysis rule changed.

Separate registrations, extended cue-lag sweep: `L4x.json` (2026-11-20 18:08:52, content_sha256 3ef77bac4b7b18a3...; six lags L = 6, 8, 12, 16, 24, 32 pooled with L4's L8, L16, L32; frozen before training) and `L4x_amendment1.json` (2026-11-20 18:20:29, content_sha256 2bb69915ee1a18e2...; fixes the section-10 scoring count at 20,000 held-out paths, chunk 100, quota 3,000, for all six lags; written before any L4x run folder existed). Its reason field gives the time as "18:2x UTC"; written_utc is the exact time.
Separate registrations, L4d and cohort A for figure 3: `L4d_amendment1.json` (2026-11-21 09:19:38, content_sha256 aaf524d3788e9b0c...; the exact L4d scoring command (analysis/l4d_analysis.py stage, score, analyze), T1 on every defined lag (derived_m4 has only the secondary), T1 fallback to the random-intercept model as in L4's A1, optimizer order BFGS, L-BFGS, Powell, Nelder-Mead; no L4d network scored before it). `cohortA_fig3.json` (2026-11-21 09:06:14, content_sha256 d92ecf02...) and `cohortA_fig3_amendment1.json` (2026-11-21 09:20:00, content_sha256 153e0be2...; staging keyed by world name, a --seeds option, the contrast stage included): the confirmation cohort, seeds 25-29, scored under the same rules and reported beside the original seeds, never pooled. `cohortA_fig3_amendment2.json` (2026-11-21 17:14:45, content_sha256 77154d8a742bd9a8...; written before any cohort A network was scored): search at any depth, contrast family on seeds 26-30, section 8 on seeds 26-29 with the bar 4 of 4 (seeds 25 and 30 descriptive), command 2 with --pooled-seeds 26 27 28 29, driver sha256 01388a70... and cohort_stage.py sha256 10826fba...; originals scored on 5dcc50ad....
Separate registrations: `L5_combination.json` (form of the value-delay combination for the pooled split-order test, 2026-11-20 12:09, content_sha256 a3d36b4752728df6...); `L4d.json` (finite-data arm, 2026-11-19, content_sha256 ca895a76107da1cb...).
Decisions and measured values behind each change: `EXPERIMENT_LEDGER.md` sections 21 to 28.

## Training-code change during L4 (not an analysis amendment)

On 20 November 2026 the owner approved one change to the L4 training code, conditional on a passing GPU stress
test. Ensemble 0c9cec91a09b (the second of 13) hung after its final update. A child process stuck in the NVIDIA
UVM driver blocked the launcher. All 55 final checkpoints of ensembles 1 and 2 load. Ensembles 3 to 13 train with
`train.py` and `sampler.py` changed in two ways:
- sampler workers start from a forkserver;
- torch inductor compile workers are shut down after compilation.
On CPU the loss traces of the old and new code are bit-identical (3 networks, 2,000 updates; 6,000 values per
trace, maximum difference 0.0). The old and new file hashes are recorded in `runs/L4/code_sha256.txt`,
`code_sha256_v2.txt` and `CODE_CHANGE.txt`. No analysis rule changed.

## Driver code corrections after the original-seed scoring (not analysis amendments)

The original seeds 20-24 were scored with `retention_l4.py` sha256 5dcc50ad... (copy kept read-only in
`cpu-angad:~/symm/results/project7/L4_scoring_seeds20-24/code_of_record_5dcc50ad/`). The corrected driver is sha256
01388a70.... No analysis rule changed. Each correction has a regression test in `tests/project7_retention/test_retention_l4.py`.

- A1 duplicate column (21 November 2026). In section 2 (payoff A1) of `stage_analyze`, the rows held both `drho4` and the
  renamed `y`, so the frame had two `drho4` columns and the fit stopped with "TypeError: only length-1 arrays can be
  converted to Python scalars". The record (`L4_v2/analysis.json`) reports section 2 as not computable for that reason.
  The fix drops the old column before the rename. Test: `test_a1_payoff_rows_with_both_drho4_and_y`. Rerun of analyze
  only, on the record's score files (`L4_v2_A1fix/analysis.json`, sha256 0d70a01e...): every section other than 2 is
  identical to the record. Section 2, both oracle lags: effect -0.0303 (95% CI -0.1071 to 0.0464), 2 of 5 per-seed
  slopes positive, one-sided p 0.781, n = 25 rows (5 worlds x 5 seeds), random-slope model, verdict inconclusive.
  Section 3 (value claim) stays not computable because the contrast sweep is not scored.
- Run tag from the run's own world name (21 November 2026). `arena_s4_hd_harmonic1` (runs 41f7c5cf...) and
  `l4_arena_s4_hd_staged` (runs 9fc43209...) share one spec hash. The old driver tagged runs by spec hash, so both got
  the staged tag. In the record, the 50 staged score jobs failed on existing files, and the A4 row
  `l4_arena_s4_hd_staged|derived_m4` was computed from harmonic1's networks. The fix (`run_tag`) takes the tag from
  config['world'] when that is a registered tag and stops if its registered hash differs from the config hash. Test:
  `test_runs_sharing_a_spec_hash_get_separate_tags`. Rescore of both worlds, seeds 20-24, into `L4_pair_rescore/`
  (100 score files, 50 per world, each from its own runs; 0 failed; analysis.json sha256 dc78d83d...). A4 rows: harmonic1
  n = 50, 50 censored (100%), inconclusive (censoring); staged n = 50, 50 censored (100%), inconclusive (censoring). The
  mislabelled record row read the same (n = 50, 100% censored, inconclusive), so no reported outcome changes. Identity check
  on an unaffected world (cue-lag L8 seed 20, final checkpoint, both counts): the new score files equal the record except
  `peak_rss_mb` (`L4_identity2_L8_s20/`).

## Resource change for cohort A scoring (not an analysis amendment)

Parent decision, 21 November 2026, before any cohort A network was scored: cohort A (`cohortA_fig3_amendment2.json`)
is scored with `retention_l4.py` sha256 01388a70... as registered, with `--jobs 4` in place of `--jobs 2` in commands 2
and 4 (the cpu-angad limit was raised to 4 concurrent jobs, load guard 40). The number of concurrent score processes
changes no computed value: each score job is a separate process that writes its own file. No cache code is used for the
cohort. Score-path caches are for later experiments only, after a cold-cache and warm-cache identity check.

Cohort A started on 22 November 2026, 06:33 UTC, on the networks that had landed. That morning L4x had 60 of 60 networks and L4 had 180 of 185 (payoff v4: 0 of 5). The score jobs run through `analysis/l4_score_lane.py`. It issues the same score and cache commands that `drive` builds (retention_l4's drive_runs and count_score_jobs), 4 at a time, under the load guard and `guarded_run.sh`, and it never runs analyze. The registered `drive` command then skips every existing score file and runs analyze. For L4x this happens when its lane ends, because every planned network is scored. For L4 it happens once payoff v4 has landed and command 1 has staged `runs_L4`. The 180 L4 networks that landed first are staged by `cohort_stage.py` (10826fba) in `cohortA_fig3/runs_L4_part1`. The `checkpoint` field of their score files therefore names that folder. It is a path field, not a computed value.

## Exploratory pilot (not an L4 test)

`L4pilot_value.json` (2026-11-21 16:57:22, content_sha256 4d1a5138c32822d1...) registered cue lag 6 at payoff amplitudes
4x, 8x and 16x. The trainer refuses these worlds (bridge._offset: predicted means span more than 1), and the file counted
rooms_translation as a world that already split. Nothing from it was trained. `L4pilot_value_amendment1.json`
(2026-11-21 17:24:55, content_sha256 f5cd701bcecf6550...) replaces the levels with payoff_views 64 and 128 at the
registered amplitude (V5 1.440e-5 and 2.210e-5; target 3 x payoff v16 4.661e-6 = 1.398e-5), seeds 20 and 21,
2.14 GPU h. Success criterion: 2 of 2 networks split at v128 (exploratory, descriptive). Confound stated in the file:
more views also raise the payoff's share of the loss and the input.

`T_carpenter_twin.json` (2026-11-21 17:32:47, content_sha256 06106ac3b02094ed..., file sha256 81484222d9ecab23...):
registration of the Carpenter et al. 2015 twin on existing M6 networks (matched_junction against matched_none, seeds
20-24, paired, every checkpoint) and L4 rooms_translation (descriptive). Primary: final-checkpoint between-compartment
r lower in junction than in none in 5 of 5 pairs. Stated before measuring: the audit found the M6 `side` distinction
absent at the end in 35 of 35 networks, which predicts a fail; the rooms_translation expectation is a postdiction from
the fold index (0.633 to 0.909). CPU analysis approved by the parent on 2026-11-21. No network measured before it.

`T_timing_fig456.json` (2026-11-21 17:59:57, content_sha256 56cd10927722a354..., file sha256 53113ee1d347f625...):
split-time registration for figures 4-6 (owner decisions on draft v2). Primary acc_{T->t}; classes never /
present_at_start / acquired (gain bar 0.05); split time at the half level in log10(step + 1); predictors value, delay,
bound, G0 (step-0 class-mean-difference direction); per-figure Kendall tau-b with Holm, pooled Cox with the LR test
of value and delay added to bound and G0. Registered after the end-state results of figures 4-6 were known
(EXPERIMENT_LEDGER sections 35-38) and before any timing quantity was computed: only ckpt_0 and final checkpoints were
read (prefreeze.json). Figure 4 value and delay tests underpowered (6 worlds with an acquired median); figure 6 VIFs
of value and bound exceed 5. The owner's additions (input-feature predictors, nested model order, held-out family
test, use outcome) arrived after the freeze and go into a separate file.

`cohortA_fig4_amendment1.json` (2026-11-21T18:02:52Z, content_sha256 96ed7016d38387ea..., compact sorted rule on the amendment block): search-root correction for the cohort Y3 and S2 commands (runs/cohortA/Y3 and runs/cohortA/S2); nothing else changes. Written before any cohort A figure 4 network was scored. Parent.

`T_timing_fig456_amendment1.json` (2026-11-21 18:50:40, content_sha256 6fb74f9276694563... (amendment block, compact
sorted), file sha256 0d0b2583645eaa50...): the owner's four additions to T_timing_fig456.json. Input predictors E_total
and E_dist (cue channel of each world, step-0 inputs only); six-predictor VIFs (pooled at most 4.32; inside figure 6
up to 1,671); nested LR tests (bound, G0) -> (E_total, E_dist) -> (value, delay) and reversed; held-out family test,
figure 4 to figure 6 and back, Kendall tau-b, pass tau > 0 with p < 0.05, falsifier "if no block predicts held-out
order, there is no transferable acquisition rule in these features"; use outcome on g4_rooms_x1 only (the one world
causal_geometry accepts). Written after T_timing_fig456.json was frozen and after the pre-freeze classes and G0 were
known, before any timing quantity. timing.py unchanged (hash equal to the frozen one).

`Y3_loss_arms.json` (2026-11-21 19:05:15, content_sha256 0827d243b00260f2... (registration block, compact sorted),
file sha256 44477408c01b7d62...): two owner-approved Y3 arms on the 8 wall and odour worlds, seeds 20-24, 80,000
updates: arm L (squared error per sense column divided by its training variance) and arm E (wall input scaled to the
odour variance; secondary, descriptive, confounds salience with loss weight). Outcome dq of record per world, D =
dq_wall - dq_odour per level; primary: per-seed mean D over levels, arm L against the original, t-interval df 4;
equivalence margin 0.025 (half the original pooled D). Written with the original end states known: original pooled D
0.050, 90% interval [-0.002, 0.101] (n = 5), so the original gain is not above 0 at the seed level, and the
vanishes-against-shrinks decision is underpowered at 5 seeds (half-width 0.052); more seeds need an amendment before
scoring.

`Y3_loss_arms_amendment1.json` (2026-11-21 19:22:54, content_sha256 e659610f9f57c17a... (amendment block, compact
sorted), file sha256 59e7c52e5cc1ec40...): the trainer's facts for the Y3 loss arms, written after Y3_loss_arms.json
was frozen and before any arm network was trained or scored. Tree V3y (train.py 227a72f4d7cb, bridge.py e9593cf85263,
checked against TREE_RECORD.json). Arm L: --loss-norm column_variance_sense (non-vision predicted columns weighted by
1/variance from 2,000 x 200 random-walk paths, key 0x1A55, floor 1e-4; vision weight 1). Arm E: wall column_gain
sqrt(odour var / wall var) = 0.346585, 0.309157, 0.280417, 0.251851 (n1_r1, n1_r2, n2_r1, n2_r2); the Y3 input audit
gives gains 3-8% higher (cause not checked). Registered requirement: arm E scored with the recorded gains applied
(senses_retention.collect with bridge.layout(world, gains) and a gain-aware input check, separate module hashed
before arm E scoring), with a check of gains, layout and rebuilt variance.

`Y3_loss_arms_amendment2.json` (2026-11-21 19:27:06, content_sha256 f24ec68b1965ac16... (amendment block, compact
sorted), file sha256 6d625370a80887a1...): owner decision on the Y3 loss arms, before any arm network was trained or
scored. Seeds 20-31 for arm L, arm E and the original Y3 (record 20-24, cohort A 25-29 under this registration only,
new 30-31); margin 0.03 (90% half-width at the original seed SD: 0.028 at 12 seeds, 0.051 at 5); interval t over 12
seeds; the decision table of Y3_loss_arms.json with the new margin; arm E secondary and descriptive; the arm E
scoring-gain requirement of amendment 1 unchanged. States that the original D at 5 seeds is 0.050 (one-sided lower
bound -0.002), so the wall-over-odour gain is not established before these runs; the cohort A figure 4 analysis stays
separate.

`Y3_loss_arms_amendment3.json` (2026-11-21 19:31:18, content_sha256 c404259e0ffe81a9... (amendment block, compact
sorted), file sha256 96a8c0a6dc5d7d86...): arm E trains the wall worlds only (48 networks, seeds 20-31; an arm-E odour
ensemble would duplicate the original configs); its odour comparison uses the original Y3 odour networks of the same
seeds. Everything else in amendment 2 unchanged: 12 seeds, margin 0.03 (expected 90% half-width 0.028 at n = 12),
df 11. A crossed request for margin 0.025 is recorded as not applied (the parent confirmed amendment 2 stands).
Written before any arm network was trained or scored.

`Y3_loss_arms_amendment4.json` (2026-11-21 20:06:43, content_sha256 65cea6b7d106f73e... (amendment block, compact
sorted), file sha256 b3b2b5f95202ce9e...): record of a deviation. After amendment 1 the V3y bridge changed from
e9593cf85263 to 34f8dda5e92d (arm E gain in document.params.column_gain, stripped before the build; spec hash
unchanged; layout.obs[].gain recorded). TREE_RECORD.json went missing (cause unknown); original restored as
TREE_RECORD_r1.json (245f51de), new r2 0bff2d11; archive tree_V3y_20261121b.tar.xz (8bffe3883377, relayed, not found
on cpu-angad). Entry files L 3d490870bb04, E 8fc915cc351a. DEVIATION: arm training started 19:42 UTC on bridge r2,
before this record and before an r2 identity check; results go in a later note; if identity fails, arm L is stopped
and re-trained; no arm network is scored before that note. Arm E scorer requirement now names bridge r2.

`T_colgin_twin.json` (2026-11-21 20:25:01 UTC, content_sha256 d03d368654dcbb15..., file sha256 c8872c1226bfc6e7...):
registration of the Colgin et al. 2010 twin before any Colgin network trained (owner approval 2026-11-22). Two settings,
door 1 at 2,000 steps and door 3 at 800 steps, double against single, seeds 0-9 paired, dose arms at 200 steps (seeds
0-4). Primary per setting: paired SF stepness difference, exact one-sided Wilcoxon, Holm over the two settings,
Hodges-Lehmann with exact CI. The ratio of the two effects separates value-driven (about 2.19) from location-driven
(about 0.97), bands split at 1.46. Stated before training: the views alone give stepness 0.313 with the largest rise at
the midpoint; the abrupt criterion gained a step_frac >= 0.5 condition after the views showed the F test alone calls
144 of 147 noise-free fields abrupt.

`Y3_loss_arms_amendment5.json` (2026-11-21 20:33:06, content_sha256 324b88ea5b068843... (amendment block, compact
sorted), file sha256 48d64b820bff31d3...): check note after amendment 4, before any arm network is scored. r2
checkpoint identity PASSED (cbde9601..., equal to the V3 and V3y r1 value in TREE_RECORD_r1.json; hashes read from the
records). Gain check (c), recomputed from the saved variances: 3.19e-8 against float64 g^2 (fails 1e-9), 1.17e-11
against float32(g)^2 (passes); check (c) is defined against float32(g)^2, the gain the network receives, with the
float64 figure alongside; the definition was fixed after the float64 result was seen. TREE_RECORD loss: rsync
--delete from an older copy at 19:23:34 UTC (relayed, not checked).

`T_carpenter_faithful.json` (2026-11-21 21:01:08 UTC, content_sha256 8934f3ab2f5797bc..., file sha256 f69dcf2911aced9b...):
registration of the faithful Carpenter et al. 2015 twin before training (owner approval of the twin; parent approval
of the ring control, the random walk and the twin_worlds.py registration, 2026-11-22). Corridor-start world (side 6,
stub 7, link 7) against the ring control (link 11, room bound 0.5 by symmetry), random walk, 4,000-step paths, 32,000
updates, seeds 0-9 paired. Refuted when r_corridor < r_ring in at least 9 of 10 pairs at the end and rho <= 0 after
step 2,000 in at least 8 of 10. The rodent policy was dropped because it breaks the ring symmetry (forward 0 against
0.27 and 0.29 at translated poses), so the rodent analogy is weaker. twin_worlds.py is now sha256 b1fea5298f94459f...
(carpenter_ring added); the Colgin training worlds were re-verified to rebuild to their registered hashes and the 29
earlier twin entries are unchanged. Colgin runs from the frozen tree that keeps twin_worlds.py be978058.

`T_CL_pilot.json` (2026-11-21 21:16:41 UTC, content_sha256 1ab4da20e91fff87... (whole document without the hash, compact
sorted), file sha256 e4f700998c3ff1c2...): exploratory pilot of the continual-learning section, registered before any
pilot network trained (owner approval 2026-11-22, about $0.40). A = y3_floor_n1_r1 and y3_wall_n1_r1 (Y3 seeds 20-24,
ckpt_final); B = the same worlds with natural wall and floor textures, scene_seed 1 (cl_B_floor_n1_r1_nat1 b3dff2789acbe7fa...,
cl_B_wall_n1_r1_nat1 12417cda6a03f533...): oracle bound and V5 within 0.1% of A, no B view seen in A. Arms A->B and A->A,
80,000 updates each, --init-opt load, --data-offset 1000000. Trainer diff continual_trainer.diff 8a20655a (train.py
5323df5e -> 0625cdcd, sampler.py 6aa4fc7a -> df9a70cc). Measure: the A-end decoder (timing.fit_final_decoder) read on the
arm network's states on A paths; floor = the same decoder on checkpoint 0; S = (acc - floor) / (acc_src - floor); code
analysis/continual/pilot.py cbc61c1f. Go to core when the pooled 95% t-interval of D = S(A->A) - S(A->B) over the 10
sources lies above 0. Stated before training: the unit-permuted negative control failed its bar on floor (0.2276 against
chance 0.2501), so S can fall below 0; the rule uses the sign of D only. The core experiment needs its own registration.

`Y3_loss_arms_amendment6.json` (2026-11-21 23:33:20, content_sha256 a756be8337927a0a... (amendment block, compact
sorted), file sha256 1a336f8e444a9a83...): the gain-aware arm E scorer required by amendment 1, before any arm E network
is scored. Module project7_retention/analysis/senses_retention_gain.py (sha256 ee8533154f57573f...): V3y r2 bridge
installed (hash checked), collect_gain = the code-of-record collect with the input check against (o + offset) * gain,
checks (a)-(c) before scoring, scoring through the unchanged senses_retention.main. Tests 3 passed (code diff; planted
gain: record check rejects, gain check accepts; trainer's arm E config: checks pass and variances equal the recorded
ones exactly); a first run failed on a missing train.py constant, log kept. No Y3 arm scored.

`T_rate_remap_A2.json` (2026-11-22 08:15:14 UTC, content_sha256 908f4ba8aa34971d... (prediction block, sorted keys,
indent 1), file sha256 8837393e2ccf92e9...): registration of the rate-remapping test of the A2 networks (parent task,
ledger 22 Nov 08:20 UTC, test 6) before any network was measured with project7_retention/analysis/rate_remap.py
(sha256 5c441fb7...). Source: Leutgeb et al. 2005, CITATION_PROVENANCE.md rows 59-60 (abstract only; the A2 boxes match
the source's identical-chamber-in-different-places condition, which gave a change of location and rate). Decoder units:
top 10% by the residual-code weight on even held-out paths; FC and RD on odd paths. Supported when P1 (median FC >= 0.5
and above the unit shuffle) and P2 (median RD above the 95th percentile of 200 visit shuffles) hold in at least 4 of 5
networks; untrained networks as an unregistered control. Planted tests 4 passed before writing; a field shift also
passes P2, so P1 carries the distinction from global remapping.

`T_CL_core.json` (2026-11-22 08:14:49 UTC, content_sha256 c88432fb0a8b50f6... (whole document without the hash, compact
sorted), file sha256 b067f6b31764224c...): confirmatory core of the continual-learning section, registered before any core
network trained (parent approval under the owner's delegation; the ledger stamps it 08:20 UTC, later than this file by
both host clocks). 7 A worlds (floor x4, wall, odour, vision_C1), seeds 20-24; arms SEQ_B (nat1), CONT_A, SEQ_A2, FRZ_Win_B,
FRZ_W_B, FRESH_B, INT_AB, S1_B; the pilot networks stand in for SEQ_B and CONT_A in floor_n1_r1 and wall_n1_r1, and the
confirmatory survival tests (H1-H4, H6) use the 5 other worlds. Added: H_hold, the erosion split into write (input
Jacobian into the A-end distinction subspace at the cue, erasure.py input_jvp) and hold (twin-donor persistence,
donor_patch.py propagate_states), Q = ln(T_CONT/T_SEQ) - ln(w_CONT/w_SEQ) over wall and odour (n = 10): hold if Q and
E_hold lie above 0, write (the reverse) if Q lies below 0 with E_write above 0, else not separated. Write and hold code is
frozen by amendment before any core network is scored; survival code is pilot.py cbc61c1f. Launch gate: 2,000 timed updates
at <= 1.25 x 1.371 ms per network-update, because the pilot ran 2.0-2.2x slower than the Y3 logs; stop at $6.7.

`T_timing_floor.json` (2026-11-22 08:15:10, content_sha256 5c13ee631db41ce6... (registration block, compact sorted),
file sha256 861269a984d66164...): floor check of the timing instrument, before any planted run on real states. 40
timed worlds of figures 4 and 6 with a registered delay, 200 step-0 networks; a planted partial copy of each world's
registered latent at strengths 0.001, 0.003, 0.01, 0.03 (fraction of step-0 hidden variance) with a logistic ramp over
the real checkpoint steps; detect_T, the class rule and split time unchanged. Pass: at every strength the 95%
bootstrap interval of Kendall tau (acquired rate against log2(1 + delay)) inside (-0.3, 0.3) (two-sided: the parent's
upper-bound bar cannot detect a floor that lowers detection at long delays); never rate within 0.10 across delay
terciles at strengths 0.003 and 0.01. Parent decision under the owner's delegation.

`weights_20261121/latch/latch_registration.json` on cpu-angad (2026-11-22 08:16:21 UTC, file sha256 920d56c28572a6db...):
registration of the latch-onset test (parent task, ledger 22 Nov 08:20 UTC, test 2) before any network quantity was
computed (world-only oracle counts on 200 paths were read first). Networks: the 4 hold-requiring worlds with both acquired
and never networks (Y3 y3_odour_n1_r1, y3_odour_n2_r1, y3_wall_n1_r1; Y3b2 y3b2_wall), 8 acquired and 9 never, split
times from audit_20261121/timing/split.csv. R = T_rel(F twin) / T_rel(T_dyn), the donor_patch and jacobian_retention
instruments generalised to quarter_turn (class-shift twin, every predicted channel), gated by planted tests and a rooms
reproduction within 10%. P1 (R rises >= 2x across the split), P1b (R >= 2 at the onset checkpoint), P2 (never networks
R < 2 at 80,000), a split-time shuffle sham and the reverse outcome; R is computable only where the twin swap switches
predictions (F >= 0.1), which can leave P1 not testable.

`weights_20261121/latch/latch_amendment1.json` on cpu-angad (2026-11-22 08:39:51 UTC, file sha256 02a2a979df9072e2...):
amendment 1 of the latch-onset test, approved by the parent under the owner's delegation (option (a)), written before any
Y3 network quantity. Reason: lag coverage; with 2,000 recipient paths gate 2 (rooms M5 s20) gave T_rel(F twin) censored at
23.9 against the validated 26.75 (s21 9.5%, T_dyn 8.6% and 3.9%), and the gate script crashed on the censored value.
Change: 8,000 recipient paths (1,400-9,399) for every world, gate rule unchanged, censored values read as failures
(latch.gate_row, tested); latch.py sha256 10b5380c...; the 2,000-path outputs kept in latch/superseded_2000paths/.

`T_timing_strength.json` (2026-11-22 08:56:35, content_sha256 6b21e8bd7a010f7f... (registration block, compact
sorted), file sha256 b5353d4b38371b8d...): floor-modelled timing reanalysis after T_timing_floor FAILED, before any
strength run. Primary: world-clustered OLS of log10 final code strength (cross-fitted residual class-mean energy per
class over total variance, left-censored at 1.96 jackknife SE) on log2(1 + delay), 200 networks, 40 worlds. Validation
on the planted step-0 states: slope 95% interval inside [-0.1, 0.1] at all four strengths. Secondary: registered Cox
plus log strength, and plus a per-world floor covariate from the planted detection curves.
`T_gru_control.json` (2026-11-22 08:56:35, content_sha256 1413a444a79496cb... (registration block, compact sorted),
file sha256 c98d35126262f338...): GRU control on 8 Y3 worlds (5 where tanh never acquires, 3 where it does), seeds
20-24, 40 networks, tree Rcolgin (train.py 5323df5e, cells.py d9cf8144, bridge.py 094fd407), config identical except
cell (40 of 40). Primary: slope of the per-world GRU-minus-tanh difference in log10 final strength on log2(1 + delay),
8 worlds; prediction under H-hold: above 0. Secondary: joint Cox with the strength covariate. Quote $1.9-3.6 with
margin, cap $5. Launch needs the parent's approval of this hash.

`T_timing_endstate.json` (2026-11-22 09:29:56, content_sha256 b218e1f5dab923f4... (registration block, compact
sorted), file sha256 2550ed99eb1ec52d...): end-state delay test with the planted measurement bias removed, after the
T_timing_strength results were known and before this test was computed. Above-limit networks; D = slope of log10 S* on
log2(1 + delay) minus the slope of the matched planted offset (the world's planted deviation at the network's own
strength); world-cluster bootstrap; an end-state delay effect is claimed only if the interval of D excludes 0.
`T_gru_control_amendment1.json` (2026-11-22 09:29:56, content_sha256 400f912e5fd97b20... (amendment block, compact
sorted), file sha256 7e95ccea84720131...): GRU primary restricted to networks above the detection limit (per-world GRU
minus tanh mean log10 S*, slope on log2(1 + delay), at least 4 worlds); each cell's planted bias at its median
strength reported beside it; analysis code hashed in a further amendment before scoring; replaces the
strength-validation hold on the launch.

`T_timing_clean.json` (2026-11-22 09:36:51, content_sha256 ea62bf5ade4a55cd... (registration block, compact sorted),
file sha256 adf2fa727f43268e...): clean calibration of the end-state strength measure, before any clean run. Step-0
states with each network's step-0 latent code projected out (top principal directions of the step-0 residual class
means, 90% of energy, at most 50); plant in the complement at 8 strengths 10^-3.5 to 10^0; coverage bar 0.9 of
above-limit real networks inside the planted range; validation slope interval inside [-0.1, 0.1] at every strength;
the T_timing_endstate difference with the clean matching; outcomes stated, including a clean plant that still slopes.
Exploratory: step-0 latent code strength against delay.

## 2026-11-22T10:27:24Z T_timing_endstate_cohort.json (new registration; content_sha256 5809d894510aa48d651bd429cb26d2096f9467079c15f8b4aa5a2ded296934d6)
Parent decision "Clean calibration" (owner delegation). Confirmatory end-state delay test on cohort-A seeds 25-29 of the
36 timed worlds (Y3 13, Y3b2 4, S2 9, A1 2, A2 8; 180 networks planned, 105 complete in 21 worlds at writing). Reference:
the clean plant at 10^-2 to 10^0; restriction: above-limit networks inside the pooled planted range; D with a world-cluster
bootstrap (5,000); claim only if the interval of D excludes 0 (the restriction attenuates the slope toward 0). Secondary:
the registered pooled Cox with log10 S* added. Analysis once, when all are measured or at 2026-11-23T12:00Z. Code
timing_cohort.py; 7 tests pass. The original-seed version of the rule is exploratory and computed after this freeze.

## 2026-11-22T10:33:29Z T_timing_endstate_cohort_amendment1.json (amends T_timing_endstate_cohort, 5809d894…; content_sha256 fdf98098d483fe5c2dd65479318df8d707314b70bb67fe4144784bd8b2fa30a0)
Parent decision after the original-seed exploratory D (the in-range restriction is delay dependent: all 43 excluded
networks have delay > 5). Co-primary: fraction of networks below the calibrated range (below the limit or below the
lowest pooled reference median) on log2(1 + delay), world-clustered logistic, claim only if the interval excludes 0; the
instrument's positive low-strength bias works against it. Secondary: the same within Y3 + Y3b2. Readings: graded
weakening (in-range D below 0; L5 linear endpoint) against all-or-none (below-range fraction rises, in-range D near 0;
consistent with latch formation). Written before any cohort analysis; measurement code unchanged (base hash reproduced
after removing the added analysis functions); 10 tests pass.

## 2026-11-22T10:39:48Z T_timing_endstate_cohort_amendment2.json (amends T_timing_endstate_cohort and amendment 1; content_sha256 149956c8de06d4b053280d9ee110e2d2b30f75234354f0d59715976bc8e356e3)
Parent decision after the original-seed co-primary. Test 1: within long-hold worlds (delay > 5; 21 cohort worlds), the
below-range fraction on log2(1 + delay); equivalence bound |slope| < 0.5 per doubling (set before computing; at most a 3.0x
odds change over the 2.2-doubling span); world-clustered Wald and Firth profile intervals must both agree. Test 2: indicator
I(delay > 5) against continuous log2(1 + delay), delta AIC with a +-2 rule; LR tests descriptive. The indicator is
operational (no oracle "cue absent" flag for every experiment) and its cut was read from the original seeds. Firth profile
intervals become the reported intervals for the co-primary and family secondary; a claim needs both the clustered Wald
and the Firth interval. Measurement code and amendment-1 code unchanged; 14 tests pass.

## 2026-11-22T10:42:54Z T_timing_endstate_cohort_amendment3.json (code correction of amendment 2; content_sha256 c4907d76f93affa84ea7efe6c2208b87877e7bb02b4abdfb459d544e199312b9)
The first original-seed exploratory run of amendment 2 raised a singular-matrix error in the Firth profile (failed line
search accepted, weights underflowed); it wrote no output and no amendment-2 number exists. Fix in timing_cohort.firth_fit
only (reject non-finite or failed steps, intercept start, least-squares step); estimand and rules unchanged; regression
test added (fails before, passes after); 15 tests pass.

## 2026-11-22T10:47:11Z T_timing_endstate_cohort_amendment4.json (inheritance test on the cohort; content_sha256 58568934396ac62cbdabb37ec99262d05b010118e7f7c3c563ced8ffa188093b)
Parent decision after the A3 counterexample. Final below-range status on the network's step-0 code strength (raw log10 S*_0),
alone, with log2(1 + delay) and with cue family; Firth profile and clustered Wald intervals; 2 x 2 table. Against
inheritance: the s0 interval includes 0 once family is in the model; reported as "not informative" if fewer than 10
networks hold the minority status of their family. Cohort has step-0 checkpoints (105 of 105). Written before any cohort
analysis; original-seed result exploratory. 2 tests pass.

`weights_20261121/latch/latch_summary.json` on cpu-angad (2026-11-22, file sha256 b28d4be0db43c003...): aggregate fix of the
latch-onset test after all 149 network jobs, no network quantity changed. (1) The aggregate read censored half-lives stored
as the string 'inf' (and nulls) without parsing and crashed; it now parses them as latch.gate_row does. (2) Never networks
have a NaN split time, and NaN dictionary keys made each never checkpoint its own network (n_never 45 instead of 9); the
key now maps NaN to -1. Every verdict was the same before and after (P1 not testable, P1b fail, P2 fail, sham not
split-specific, reverse not testable); the first summary is kept in latch/superseded_aggregate_nan_key/. latch.py sha256
0a866ec6...

## 2026-11-22T11:25:53Z T_inherit_gain.json (new registration; content_sha256 ead8ccab9e928669c6c51b3024bf389a63eae3e2c163287cc5f6b10c11ab9708)
Parent decisions "Inheritance test" and "Latch test final". Causal test of inheritance: Y3 odour_n1_r1 and wall_n1_r1 x
recurrent init gain 0.5, 1.0, 2.0 (W_hh x gain before ckpt_0; trainer tree Rrg, train.py 6294f9fb) x seeds 20-24, 30
networks. Co-primary: final log10 S* and final F (latch.py), gain 0.5 above gain 2.0 within world, exact stratified
permutation, both required. Secondary: within gain 1.0, step-0 measurable vs not. Deviation recorded: the pre-check rule
(step-0 in range) selected nothing (1 of 105 networks in range); the parent chose "measurable at step 0" and the gains
after the CPU check. Vision dropped: its latch oracle exceeded the 1,900 MiB cap. Step-0 F within +-0.041 at every gain:
the inherited code is decodable only. Cap $3; quote $0.55-1.1.

`T_CL_core_amendment1.json` (2026-11-22 12:39:25 UTC, content_sha256 6515435684b1311f... (whole document without the hash,
compact sorted), file sha256 f04da2c2a9bf3f1a...): records the SEQ_A2 sources; no rule changes. 35 sources (core SEQ_B, 25;
pilot A_to_B, 10) from the trainer's record clcore_20261122/seqA2_sources.json (30504378...), each with config hash,
ckpt_final sha256 and its own init_ckpt sha256, plus 4 resume files at step 80,000. Check (seqA2_check.json): 35 of 35 were
initialised from their registered A source; 30 of 35 mirrored and matching; the 5 vision_C1 SEQ_B networks and
resume_9ff797b479351807.pt not yet mirrored (trainer checks them before staging). Written before any SEQ_A2 launch and
before any core scoring; the write and hold code amendment is still required before scoring.

Late log rows (parent, 22 Nov 2026 ~14:40 UTC, after the general audit). These files were frozen earlier but had no row here. Each row gives the file's own written time and its file sha256 (first 16 hex) as read now; identical on the Mac and cpu-angad unless stated. A late row records the file; it cannot prove the file was unchanged before this time.
- T_integrator_carpenter.json: written 2026-11-22T08:31:15Z; file 72bf9d3ccff2bc17; content 422f33a8 (indent-1 sorted, prediction block).
- cohortA_fig1.json: 2026-11-21T09:23:36Z; 1981b3a4eded1d0f.
- cohortA_fig1_amendment1.json: 2026-11-21T09:29:33Z; c5216907b9aa0269.
- cohortA_fig2.json: 2026-11-21T09:13:25Z; b6aab66955d78bdd.
- cohortA_fig2_amendment1.json: 2026-11-21T09:16:13Z; 5b79d5228030e7ff.
- cohortA_fig4.json: 2026-11-21T10:05:38Z; 72d2dc27ceb28906.
- cohortA_fig5.json: 2026-11-21T09:08:07Z; 5e1f239d1a9669f9.
- cohortA_fig5_v2.json: 2026-11-21T09:16:26Z; a7287871c9ec8922.
- cohortA_fig5_v3.json: 2026-11-21T09:56:00Z; 1b7fb2495f8d2678.
- cohortA_fig6.json: 2026-11-21T09:04:36Z; ef9b918f8b4c91df.
- cohortA_fig6_amendment1.json: 2026-11-21T09:07:41Z; 92f75cb945a98da0.
- P1.json fd61807424709b8d, P1c.json 91e9f32bc8a32553, P2.json d1cd909e08f4f684: were on the Mac only; copied to cpu-angad 22 Nov (hashes match).
- cpu-angad registrations in results/project7 (file sha256, first 16 hex): L4_diagnostics_20261121/real/registration_real.json ff6ae1b6946b04ee; real/registration_real_amendment1.json 84940f5b75670673; registration_c.json b1360e7b45b9ad79; registration_c_exploratory.json 2baf6d4776a14647; continual_design_20261121/registration_draft_CL.json 1f49550f3949ce4f (draft, superseded by T_CL_pilot); registration_draft_CL_v1.json 18f0d1d181a28f9d (draft); weights_20261121/donor_registration.json 79fd908398e26abe; q1_registration.json 4ad2fb8f26890675; restore_registration.json 987f56551d9e650f; restore_nc_registration.json a63785e6bf860bed; restore_nc_amendment1.json 83f7439d736d49f3; window_registration.json 2d00bdb98a180c55.
- Permissions: 10 files in predictions/ (L_mechanism, L_mechanism_draft, M1, M3, M7, P1, P1c, P2, T_integrator_carpenter, T_rate_remap_A2) and the 6 writable cpu-angad registrations above were writable; all are now read-only on both hosts. The audit found M1, M3 and M7 last modified 107 minutes after their written_utc and L_mechanism 14 minutes after. These files carry no content hash, so whether they changed after freezing cannot be checked.

## 2026-11-22T14:40:04Z T_timing_endstate_cohort_amendment5.json (value-frequency test; content_sha256 0ad25a803dbe4759dacc8135607d6ea77973fd01f28e24ede785aa7155f5633b)
Parent ledger "Test 3 scored". Predictor per world: frac5, the fraction of held-out steps with oracle V_5 > 1e-12 (the
frequency part of mean V_5; not the registered "value" predictor, mean V_1). Primary: world-level Spearman of log10 frac5
against the world in-range fraction, one-sided permutation p. The requested median log10 S* is a secondary, because
S* = max(S, L) puts S2's high detection limits in the outcome (on the original seeds this alone turned the family-adjusted
slope negative). Secondaries: network OLS (all and above-limit only), family as sense and as experiment x sense, a 90%
family-R2 guard, and a frequency-matched cross-family check (A2 against Y3 wall). Written after the exploratory
original-seed run, before any cohort analysis; 3 tests pass.

## 2026-11-22T14:51:08Z T_timing_endstate_cohort_amendment6.json (current-input visibility; content_sha256 3f4a1c2c52adc29965384550b05dc3ce4d400a36062a989ca5076cb774d6bc5d)
Parent: register if the input readout separates A2 from Y3 wall (it did on the original seeds: gap 1.55 log10). Predictor
per world: the input-only k = 1 readout of the latent from the current observations at the registered path counts
(network-free; the existing values serve the cohort). Primary: world-level Spearman against the cohort in-range fraction,
one-sided permutation p. Against: rho <= 0 or p >= 0.05; no A2/wall separation; counterexamples reported; boundary check
y3_floor_n2_r2 against y3_wall_n1_r1 and y3_odour_n1_r1. Limits stated: the outcome uses the same variance-fraction
measure, and causal F says wall networks hold a code below the S* floor. Written after the exploratory original-seed run,
before any cohort analysis; 2 tests pass.

`weights_20261121/latch/table/deviation_s2L16_dropped/deviation.json` on cpu-angad (2026-11-22, file sha256 c9fe01d3...):
deviation from the hold-table registration (sha256 750148b1...), decided by the parent under the owner's delegation.
S2 odour L16 is dropped (runtime: its oracle was killed by the 1,900 MB cap at chunks 40 and 10 and ran 1.5 h at chunk 4;
PID 3329890 killed after its command line was checked, log kept). The table is written first without S2
(hold_table.json, hold_table.py sha256 fd9e87f6...) and the S2 odour L8 row appended later
(hold_table_s2_odour_L8_row.json). The review checks' planted-hold hook lives in latch_planted.py (sha256 5640551c...),
so the table's latch.py stays 3a0e2186....

`weights_20261121/latch/table/hold_table_s2_odour_L8_row.VOID.txt` on cpu-angad (2026-11-22, file sha256 c7aa9f85...):
the S2 odour L8 hold-table row is void, decided by the parent. All 6 network jobs and all 12 curve jobs failed in
latch.subspace_K ("no group with two classes"); the row was written with n = 0. latch.py fits the class subspace on
states whose belief bound is >= 0.99; the S2 odour L8 oracle stores 101 such states (y3_odour_n1_r1: 15,590), and no
alias group has 2 classes with >= 20 states. S2 odour L8 is not measurable with the registered instrument. No
amendment; the S2 curve follow-up is dropped.

`weights_20261121/latch/ideal/ideal_table.json` on cpu-angad (2026-11-22, file sha256 a7538006...; ideal_ratio.py sha256
9cc5ae11...): analysis correction before reporting, under the ideal registration (sha256 7cab2be0...). The first
ideal_ratio.py paired network and ideal bins by the float mean lag. Bins wider than one lag (past lag 10) never matched,
so rho was cut at lag 10 and 7 of 10 worlds read "not covered". The fix pairs bins by causal bin index (cg.bin_of);
tests/project7_retention/test_ideal_ratio.py fails on the first version and passes on the fix. The first table is kept
in latch/ideal/superseded_binkey_20261122/. Earlier, ideal_compartments_full failed on a full /mnt/data (OSError 28)
and was rerun unchanged (latch/ideal/superseded_diskfull_20261122/).

`weights_20261121/latch/arms/arms_registration.json` on cpu-angad (2026-11-22T17:27:15Z, file sha256 c04058f8...):
exploratory secondary to T_gru_control.json and Y3_loss_arms.json (with their amendments), written before any arm
measurement. The ideal-referenced hold ratio rho (same bars as latch/ideal/ideal_registration.json) for the GRU cell
(4 worlds), arm L (y3_wall_n1_r1, y3_odour_n1_r1) and arm E (y3_wall_n1_r1, own oracle and ideal under the V3y r2
bridge), against the original networks of the same worlds, seeds 20-22. Scope narrowed by the parent for the owner's
deadline (end of 23 Nov): only worlds whose original networks are already measured (y3_wall_n1_r1, y3_odour_n1_r1,
y3_vision_patch) plus y3_floor_n1_r1 as the holding anchor; the other 7 Y3 worlds are skipped. Code: arm_latch.py (new
file; latch.py, latch_planted.py and planted_hold.py are unchanged). The oracle's p90 of dq squared at the anchors is
reported beside rho as a descriptive column.

## 2026-11-22T17:28:18Z value_of_hold_20261122/registration.json (new registration, intervention 8; file sha256 c2522e9da7a7d0c8f273c568763b1c80e4e4709589e67190ea2c11f053eb2794)
`~/symm/results/project7/value_of_hold_20261122/registration.json` on cpu-angad, read-only. Question: would holding the
Y3 latent lower the trained network's own prediction loss? At the certain anchors past each network's L_half, the
network's class code (latch's subspace Q) is moved to the true class at the lag-1 code magnitude; controls are the
same-size move toward a wrong class and along a random direction. Outcome: the change in the training loss (MSE, horizon
1 and horizons 1-5) against the ideal filter's expected gain V at the same anchors. Networks: y3_wall_n1_r1 and
y3_odour_n1_r1 seeds 20-22 at 80,000; rooms_translation seeds 20-22 as the positive reference. Bars: "would pay" when
S > 0 in 3 of 3 and median G/V >= 0.5; "not worth it" when median G/V < 0.1. A planted toy with a set answer gates the
network stage. Written before the code and before any computation.

`weights_20261121/latch/arms/arms_registration_amendment1.json` on cpu-angad (2026-11-22T17:32:05Z, file sha256
bee3656c...): amends arms_registration.json, written before any arm ratio was computed or read. Reads the loss arms as
a value intervention (parent). Effective value per anchor = sum of w_c dq_c^2 (p90 and mean), with arm L's weights from
V3y loss_norm_weights and arm E's dq from its own gained oracle. Unit correction: the parent's holding range
(3.4e-3 to 1.4e-2) is value_V, not dq^2; in dqq units the holding worlds span 1.6 to 15.6 at p90. Prediction: where arm
L's effective value p90 is >= 1.6, its median rho exceeds the originals' by >= 0.1; arm E stays within 0.1 of the
originals. Descriptive, n = 3 per arm and world.

## 2026-11-22T17:33:24Z T_extended_training.json (intervention 13; content_sha256 2781342cfa9768709e73c5b26bbbee09e0eaeff86ec22e81482ec3e08ce614f9)
Parent decision. y3_wall_n1_r1 and y3_odour_n1_r1, seeds 20-22, continued from the step-80,000 resume files (RMSprop
state included; ensemble sliced to the 6 networks, or the full 20-network ensembles) to 320,000 updates at the original
Y3 settings (constant learning rates). Primary: ideal-referenced rho at the required median lag at 80k, 160k, 320k
(latch.py and ideal_ratio.py hashes recorded); readings: plateau (rho > 0.3 at 320k, or delta CI above 0 with a monotone
rise), floor (delta CI contains 0), falling. The linear theory gives a logistic speed law (logit linear in updates, value
sets the speed) but no quantitative 4x prediction; a logit-linear extrapolation from pre-80k checkpoints is a descriptive
secondary. Cap $2; launch by 22:00 UTC.

## 2026-11-22T18:22Z T_extended_training.json: record of the continued runs' data stream (no change to the registration)
Trainer, 18:20 UTC, checked on instance 61781418: the continued runs (tree RCLext, train.py b3e6fe2a, --start-step 80000,
no --data-offset) train on each parent's own online stream from batch 80,001 (sampler online_batch(seed, b) with offset 0;
update 80,001 draws batch 80,001). The training noise is a fresh stream for the S 3 ensemble (manual_seed(TRAIN_STREAM +
20)); one warm-up no-grad forward on batch 0 consumes noise draws only. ext_checks.json (sha256 b75fede2...) ALL_PASS;
bit-identity of ckpt_80000 checked on wall seeds 20-22 locally and by sha256 for all 6 on the instance.

## 2026-11-22T18:27:27Z value_of_hold_20261122/donor/registration.json (follow-up registration, intervention 8; file sha256 a1a3c2358f17c5ceccc05bc7f5760112c2d22b8858300d4e13cd7de86100ba92)
`~/symm/results/project7/value_of_hold_20261122/donor/registration.json` on cpu-angad, read-only; approved by the parent
after the first readings (moved-code patch: Y3 loss rose for both classes; G_true - G_wrong > 0 in 9 of 9 networks).
Same networks, anchors and ideal V. At each anchor the hidden state is replaced with a real network state of the same
world state from another path, at a lag inside the band [ceil(L_half / 2), floor(L_half)] where the code is still
carried; the control is a twin-state donor at the same lag; a null donor of the same state in the anchor's own lag bin
measures the transplant cost. Primary: G_true and T = G_true - G_wrong at horizons 1-5 against V5. "Would pay": G_true
> 0 and T > 0 in 3 of 3 with median G_true / V5 >= 0.5; "not worth it": |median G_true / V5| < 0.1 and
|median T / V5| < 0.1; rooms must read "would pay". Gates: planted toy, matched donor norms (median ratio 0.95-1.05),
propagation, alignment, >= 500 paired anchors. Written before the code and before any computation.

## 2026-11-22T18:28:18Z T_horizon.json (intervention 14; content_sha256 146fc117612c14ad95fa3f9bd8819972da0c7008c6dd275126a387e900c980f3)
Parent decision. y3_wall_n1_r1 and y3_odour_n1_r1, seeds 20-22, from scratch at k = 1 and k = 20 (12 networks), against
the original k = 5 networks. Oracle value by k recorded before freezing (horizon_value.py): V (per-horizon mean) wall
6.2e-5 / 6.8e-5 / 5.5e-5 and odour 7.5e-6 / 1.5e-5 / 2.4e-5 at k 1 / 5 / 20; fraction of steps with V > 0 and p90 dqq
rise with k in both. Primary: exact world-stratified Jonckheere-Terpstra on rho, ordered k1 < k5 < k20; all horizon-
dependent parts of the instrument recomputed at k (needs a horizon-parameterised latch.py, by amendment, before scoring).
Cap $2; start by 23:00 UTC.

## 2026-11-22T18:30:33Z T_horizon_amendment1.json (content_sha256 aa578339069e41db88fcef32a0677f3089c086a8a02c9b6084394cdcebe1c055)
Parent approval with amendment, before launch: a fresh k = 5 arm (wall and odour, seeds 20-22, S 3, same tree; 18 networks
in total) replaces the original 20-network k = 5 networks as the primary comparison; the originals become a secondary.
Stated: in wall the per-horizon mean V is flat across k, so a wall rise would follow the frequency and tail of the stake,
not its mean; in odour the mean V rises about 3x. Cap $3.

## 2026-11-22T18:52:27Z value_of_hold_20261122/component/registration.json (last attempt at intervention 8; file sha256 41bdbaec9ab6a7ebdee2aee027566a6b69d40534d216ccfca6a9a1db2af7cf9d)
`~/symm/results/project7/value_of_hold_20261122/component/registration.json` on cpu-angad, read-only; approved by the
parent after the real-donor transplant failed its rooms reference. Same networks, anchors, ideal V, donor pools
(donor/pool_<tag>.npz, reused) and bars. The anchor keeps its own state outside the class subspace Q and takes a real
band-lag donor's component inside it: h' = h + Q Q^T (h_donor - h); true vs twin-state wrong donor at the same lag; null
donor of the same state at the anchor's lag bin. Gate added: matched component norms (median ratio 0.95-1.05). Closing
rule: if rooms does not read "would pay", intervention 8 is closed as not measurable with these designs. Written before
the code and before any computation.

## 2026-11-23T00:00:00Z Y3_loss_arms scoring, deviation record (no prediction file changed)
Scoring ran in `~/symm/results/project7/Y3_loss_arms_scoring_20261122/` on cpu-angad. Deviation 1: the registered
`senses_retention_gain.py` (sha256 ee853315...) completed the arm E scoring but raised ValueError in
`provenance.manifest` (the V3y r2 bridge lies outside the repository root), so no score file was written; 4 arm E jobs
failed at 18:11-18:17 UTC. The 80 final jobs ran through `helpers/gain_wrapper.py` (sha256 f9e616d9cc4b...), which patches
only `provenance.manifest` (absolute path for out-of-root modules) and sets torch threads to 4; the registered module, the
checks (a)-(c), the decoder and every score are unchanged. Deviation 2: networks scored in chunks of 4 seeds (2-3 for
original 29-31) per job to stay under the 1,900 MiB cap; decoder seeds and held-out paths do not depend on chunking.

## 2026-11-22T19:50:16Z T_horizon_amendment2.json (scoring instrument; content_sha256 35a6f4c1122fb7bd958a906898e1c08a8468eb0ef81304ebafdf921f7ac4bc5d)
The weights agent's run-time wrapper horizon_latch.py (eee2a2b9) over latch.py 3a0e2186, latch_planted.py 5640551c,
planted_hold.py 0dfbd591, ideal_ratio.py fb98aac1; check_k5.json (381bc9aa) passed (identical at --horizon 5); k = 20
binding check passed. Per-k oracle, gate, ideal, network and ratio commands (chunk 40, 40, 20 at k 1, 5, 20); networks by
run path, never by config hash; caveats: chunk 20 changes observation draws at k = 20 (noise across k), no independent
check of the k-step physics at k != 5. Written before any horizon network was scored.

## 2026-11-22T21:41:15Z T_horizon_amendment3.json (fixed-lag secondary; content_sha256 c30f9dba893c19650d80e36e020bec61c3c1b02a5364d774854fd06952d5d81e)
Parent approval. The registered primary compares different lags across k (the required median lag depends on k: wall 1,
14, about 20 at k 1, 5, 20). Secondary: rho at the k = 5 required median lag (wall 14, odour 23) for every arm with its own
k's ideal, same stratified Jonckheere-Terpstra test; uncovered lags give NaN, no substitution. Lags chosen after k = 1
was seen and before any k = 20 network was scored; the primary is reported as registered with the confound stated.

`T_CL_core_amendment2.json` (2026-11-22 21:41:47 UTC, content_sha256 4d44445ba6ab5d29... (whole document without the hash,
compact sorted), file sha256 2e45c95570e829b4...): freezes analysis/continual/core_measures.py (2836eb9d) for write, hold,
overlap, recovery, transfer and the registered readings, before any core network was scored with it. Added specification:
U = top singular directions of the source residual class means to 0.90 energy, at most 16; chain and donor rules; 10-point
log smoothing; Holm on one-sided p for H1-H4. Validation on three A sources only (V0, V2, V3 and synthetic checks pass); a
first-run bug (undefined chains counted as censored) fixed before freezing. Stated before scoring: the sources hold the
quarter turn about one step (twin-donor T 1.02-1.11 against 0.632 with W = 0), so E_hold has little range.

## 2026-11-22T23:35:56Z T_gru_control_amendment2.json (GRU analysis code; content_sha256 0a32bcb421a35437cf778a695af67c983b516d9c2a4bb09327d278896f9ab679)
The code rule of amendment 1: gru_strength.py (GRU-aware loader for the unchanged T_timing_strength measure; the registered
primary and the beside-it planted bias) tested on planted known answers (4 pass) and hashed before any of the 40 GRU
networks is scored. The joint Cox secondary is not part of this scoring.

`weights_20261121/latch/confirm/confirm_registration.json` on cpu-angad (2026-11-23T11:18:06Z, file sha256 5604b78b...):
confirmation of the loss-arm rho on seeds 23-31, 45 networks (n = 9 per cell), written before any F of arm L or arm E on
these seeds. Seeds 20-22 chose the direction and are excluded. Primary: three paired-by-seed one-sided exact sign-flip
tests (L > original in wall, L > original in odour, E < original in wall), Holm, median paired difference with a bootstrap
interval; null readings stated. Prior exposure disclosed: certain-anchor F exists for original wall seeds 23-24 and odour
seed 24, all-steps F for original odour seed 24; sensitivity on seeds 25-31. Secondary, values only: GRU seeds 23-24.
latch.py 3a0e2186, ideal_ratio.py fb98aac1, confirm_score.py 418f0226.

`weights_20261121/latch/planted/planted_registration.json` on cpu-angad (2026-11-23T11:22:30Z, file sha256 aac418e4...):
planted finite holds (T = 0, 3, 10, 30, 100) in rooms_translation, compartments_full, y3_odour_n1_r1 and cue_delay_20, and
T = 100 in y3_wall_n1_r1, with the existing ideals as reference. Written before any planted finite-T run outside wall; the
wall T = 0-30 curves were seen. Bars: rho monotone in T at each required median lag (5 of 5 worlds); the same T within 0.1
across worlds at each world's own lag (Q2a, fails by construction if lags differ) and at matched lag bins (Q2b, reported);
the T at which rho reads 0.8 and 0.3. Gate: the wall T = 10 rerun equals the stored curve within 1e-9. Exploratory: rho of 6
stored networks on the anchors the ideal keeps. latch_planted.py 5640551c, planted_hold.py 0dfbd591, planted_score.py 09f709bd.

## Cohort A figure 3, L4 analysis (23 November 2026, run once)

The registered drive ran at 11:40 UTC on 2,650 score files (185 networks, 10 checkpoints each, 37 worlds; 0 failed), with
`retention_l4.py` 01388a70..., `--jobs 4` and `--pooled-seeds 26 27 28 29`: `cohortA_fig3/L4/analysis.json`, sha256 8b3fdba4....
- Known defect, not corrected, no verdict affected. `DESCRIPTIVE_other_seeds` in section 8 scores seeds 25 and 30 over all 13
  worlds and treats a world without networks at that seed as never split. `cohortA_fig3_amendment2.json` asks for single-sweep
  taus. Those are in sections 4 and 7 of the same file (seed 25: payoff 0.671, cue-lag undefined; seed 30: contrast 0.577).
  The section 8 values 0.653 and 0.0 are not to be used. The driver stays at 01388a70....
- Code deviation. `pomdp/twin_worlds.py` changed on 21 November, 20:53 UTC (d2f8b734 registered, b1fea529 now), outside this
  registration. Four original-seed jobs rescored on 23 November (seed 20, final checkpoint, 10,000 paths: cue-lag L8, payoff
  v16, rooms_translation, arena_s4_hd_harmonic2) equal the record except `peak_rss_mb` (`cohortA_fig3/code_identity_20261123/`).
  Contrast worlds have no original score file to compare.
 
`weights_20261121/latch/matched/matched_registration.json` on cpu-angad (2026-11-23T12:09:54Z, file sha256 7b7d6b5c...):
matched-anchor robustness check of the part A confirmation, written before any matched-anchor value on the 45 networks
(known: part A's passes, and the subset check on 6 original networks of seeds 20-22). rho on only the anchors each arm's own
planted ideal keeps; the same three paired sign-flip tests, Holm, sensitivity on seeds 25-31. Stated in advance: a test that
fails on matched anchors is reported beside its registered pass and the paper then calls that contrast not robust. Gate per
network: the saved per-anchor curve equals part A's stored F curve within 1e-9. latch_split.py 646855e8, matched_latch.py
0dec8432, matched_score.py 782db721.

`weights_20261121/latch/matched2/matched2_registration.json` on cpu-angad (2026-11-23T12:26:34Z, file sha256 305e895c...):
matched-anchor values for the GRU control (wall and odour seeds 20-24, vision seeds 20-22, with originals on the same mask;
values only) and extended training (wall and odour seeds 20-22 at 80k, 160k, 320k; registered Delta, interval and readings
recomputed). Written before any matched value on a GRU or continued network. The registered all-anchor verdict of
T_extended_training stays and is reported beside the matched readings; a changed reading is named. Gates: per-network and
per-ideal curve equality within 1e-9, and the all-anchor test must reproduce extended_score.json. matched2_score.py 71a04689.

- G5_analysis_v1.json: written 2026-11-23T12:51:23Z; file 1f848c236a0c092a; content 3df05c1b (compact sorted prediction block). Fixes the G5 analysis (pair set, 1% rule and tie rule, network unit, intervals over the 21 layouts, view similarity as a labelled extra) before any G5 network is scored. G5.json is unchanged and states a direction and no pass rule. g5_auc.py 4b56a665, test_g5_auc.py d83d13cd (11 passed), geometry_g3.py 2673bb33 unchanged.

`cohortA_fig2_amendment2.json` (2026-11-23T12:54:48Z, content_sha256 0c55dba6bdb9a17e... (amendment block, compact sorted), file sha256 f925433bac8d5e03...): path-only amendment for the online arm (M7_bd93). No rule, statistic or threshold changes. (1) Scoring runs from the read-only code tree ~/symm/scratch/cohort_fig246/fig2, 67 of 68 registered files equal to their registered sha256; the repo's retention_l4.py (01388a70, registered 5dcc50ad) changed on 21 November 16:49 UTC after the registration. The registered tests/project7_retention/test_retention_l4.py (892fd762) was not found anywhere on cpu-angad or the Mac; it is not run. (2) COHORT pinned to gpu_mirror_61781410/runs/cohortA/M7_bd93/M7/c3fa756a035019b6 (5 networks, seeds 25-29); the sibling config e34ff53fa6091556 (room_weight 1.0) is not scored. OUT = causal_cohortA_online_20261123. Dry run on store-arm seed 28 from the frozen tree: parts files identical (largest absolute difference 0.0), confirm verdict file byte-identical to the stored one. Written before any online-arm network was scored. Parent decision of 23 November.

`cohortA_fig6_amendment2.json` (2026-11-23T13:45:56Z, content_sha256 2daa439897f20458... (amendment block, compact sorted), file sha256 8b95e1cd73cf5225...): path-only amendment. No rule, statistic or threshold changes. (1) Scoring runs from the read-only code tree ~/symm/scratch/cohort_fig246/fig6: 58 of 58 registered files equal to their registered sha256. The repo's pomdp/twin_worlds.py (b1fea529, registered d2f8b734, changed 21 November 20:53 UTC) and analysis/symmetry_part1.py (5b8b5115, registered 6ff77ddf) differ from the registration; the tree holds the registered versions. (2) The registered `collect --mirrors` roots matched 0 networks (the cohort networks sit at <mirror>/runs/cohortA/<A1|A2>/<A1|A2>/<hash>/seed_*). COHORT_ROOTS are two symbolic-link roots under ~/symm/results/project7/cohort_fig246_roots/fig6 that select 10 A1 and 60 A2 networks (seeds 25-29 only, list sha256 affe90a4e18f8154...). (3) Dry run from the frozen tree on the 70 original networks: 140 of 140 measurement files and the figure statistics equal the stored fig6_20261120 output (largest absolute difference 0.0). The import audit shows `collect` also imports pomdp/lagged.py and pomdp/matched.py, which the registration does not hash; their sha256 equal the values registered for them in cohortA_fig2.json and cohortA_fig4.json. Written before any cohort A figure 6 network was scored. Parent decision of 23 November.

`cohortA_fig4_amendment2.json` (2026-11-23T15:07:49Z, content_sha256 5a42950f9db67cb1... (amendment block, compact sorted), file sha256 c8b406df8e889147...): path-only amendment. No rule, statistic or threshold changes; amendment1 stays in force. (1) Scoring runs from the read-only code tree ~/symm/scratch/cohort_fig246/fig4: 62 of 62 registered files equal to their registered sha256. The repo's analysis/retention_l4.py (01388a70, registered 5dcc50ad, changed 21 November 16:49 UTC) differs; the tree holds the registered version. (2) The registered roots select 95 Y3 networks (65 + 30 + 0 over three roots), 45 S2 networks and 20 Y3b2 networks (--seeds 25-29 of 40 in runs/Y3b2), 160 in all, no duplicate (spec hash, seed) pair. (3) Dry run from the frozen tree on original seeds 20-24: 10 of 10 score files (6 trained, 4 untrained) equal senses_fig4_20261120/scores (largest absolute difference 0.0; only the metadata key seeds_requested differs). (4) Resource line: at most 4 jobs at once instead of the registered 2, each job one registered score command. Written before any cohort A figure 4 network was scored. Parent decision of 23 November.
