# Number audit: cosyne2027.tex against Report/data

Audit date: 2026-10-06. Read-only audit. Every value below was recomputed from the CSV with pandas
(scripts in `/tmp/cosyne_audit/{a,b,c}.py` plus inline one-liners; not kept in the repository).
All paths are relative to `project5_symmetry/Report/data/`. "flip" is `parity` in the CSVs.

## Table

| # | number | abstract wording | CSV | filter | recomputed | n (len) | verdict |
|---|---|---|---|---|---|---|---|
| 1 | 0.95 | summary: flip "at 0.95 decoding accuracy" | `phase_block_fresh.csv` | condition=s2, hd_mode=parity | 0.95169 | 10 | CONFIRMED |
| 2 | 0.50 | summary: unchanged signal "stayed at chance (0.50)" | `phase_block_fresh.csv` | s2, axis | 0.50053 | 10 | CONFIRMED |
| 3 | 10 networks each | summary and Results (2) | `phase_block_fresh.csv` | s2 parity; s2 axis; s1 parity; s1 axis | 10, 10, 10, 10 | 40 | CONFIRMED |
| 4 | 0.96 | summary: "performed identically (0.96)" | `phase_block_fresh.csv` | s1, parity and axis | 0.96256, 0.96351 | 10 + 10 | CONFIRMED |
| 5 | 0.952 | C2 flip | `phase_block_fresh.csv` | s2, parity | 0.95169 | 10 | CONFIRMED |
| 6 | 0.501 | C2 axis | `phase_block_fresh.csv` | s2, axis | 0.50053 (rounds to 0.501) | 10 | CONFIRMED |
| 7 | "ranges do not overlap" | C2 flip vs axis | `phase_block_fresh.csv` | s2 | flip min 0.9468 > axis max 0.5102 | 10 + 10 | CONFIRMED |
| 8 | 0.963 | C1 flip | `phase_block_fresh.csv` | s1, parity | 0.96256 | 10 | CONFIRMED |
| 9 | 0.964 | C1 axis | `phase_block_fresh.csv` | s1, axis | 0.96351 | 10 | CONFIRMED |
| 10 | 0.472 | C4 four-way, axis (cap 1/2) | `phase_s4_c4_block.csv` | hd_mode=axis | 0.47182 | 8 | CONFIRMED (see O2: below cap, t(7) = -14.1, p = 2.1e-6) |
| 11 | 0.248 | C4 four-way, const (cap 1/4) | `phase_s4_c4_block.csv` | hd_mode=const | 0.24784; t(7) = -1.36, p = 0.217 vs 0.25 | 8 | CONFIRMED |
| 12 | 0.997 | translated-room repetition | `compartments.csv` | mode=translation, seeds 0-7 | mean of per-network medians 0.99702 (median over networks 0.9968) | 8 | CONFIRMED |
| 13 | -0.080 | rotated-room repetition | `compartments.csv` | mode=rotation, seeds 0-7 | mean -0.07960 (median over networks -0.1118) | 8 | CONFIRMED (value is a mean over networks of per-unit medians) |
| 14 | 0.958 | silenced rotated-room repetition | `cue_sweep_replicate.csv` | arm=rotation, dname=d0p00, lesion=1, seeds 20-25 | 0.9580 (intact, lesion=0: -0.1370) | 6 | CONFIRMED value; different network set from rows 12-13 (see O4) |
| 15 | "translated rooms change little" | silenced translated rooms | `cue_sweep_replicate.csv` | arm=translation, d0p00, lesion 0 vs 1 | 0.9971 to 0.9824 | 6 | CONFIRMED |
| 16 | 1 to 8 episodes | TD criterion under rotation | `td_value_readout.csv` | code=network, condition=unmasked, mode=rotation | eps_to_crit_cross min 1, max 8 (mean 3.5) | 8 | CONFIRMED |
| 17 | never (translation) | TD criterion under translation | `td_value_readout.csv` | same, mode=translation | eps_to_crit_cross NaN for 8/8 | 8 | CONFIRMED within 1,000 episodes |
| 18 | 0.499 | AUC after 1,000 episodes, translation | `td_value_readout.csv` (auc_cross_final); cross-check `td_value_curves.csv` episodes=1000 | unmasked, translation | 0.49863 (both files) | 8 | CONFIRMED |
| 19 | 1,000 episodes | TD training length | `td_value_curves.csv` | code=network, unmasked | max(episodes) = 1000 | 8 per arrangement | CONFIRMED |
| 20 | 21% | room knowable on 21% of translated room steps | `ceiling_tworoom_summary.csv` | world=translation, signal=full | frac_room_steps_ge_099 = 0.20588 (= 62,043 / 301,357) | 301,357 room steps, 2,000 paths | CONFIRMED |
| 21 | about ten steps | networks hold the room | `stage2_retention_bins.csv` | mode=translation, step=80000, n_scored>0, mean over seeds per lag bin | net decoding 1.000 (lag 4) to 0.962 (lag 10); 0.814 for bin 11-15 | 8 | CONFIRMED |
| 22 | 14.6 | half-life of the room memory | `stage2_retention_networks.csv` | mode=translation, step=80000, column half_lag_net_logit | mean 14.618 (median 14.42; range 13.94-15.68) | 8 | CONFIRMED (95% CI 14.0-15.2 not recomputed; not in abstract) |
| 23 | "would lower their prediction error" | value of remembering | `worth_summary.csv` | translation, full, rollout, k=5, subset post_junction_B>=0.99 | v = 0.0606 (manuscript "up to 6.1%") | 2,000 paths, 57,774 steps | CONFIRMED source; wording see O7 |
| 24 | "room-report loss keeps it" | retrained control | `r3eval_networks.csv` | arm=roomaux, ckpt=final | rho_tail_logit 0.9899 (base_tr 0.0210); half-life inf | 6 | CONFIRMED |
| 25 | k=0 folds every signal alike | reconstruction objective | `phase_horizon_k0.csv` | condition=s2, by hd_mode | axis 0.539, const 0.539, full 0.536, flip 0.541 | 6 per signal | CONFIRMED (decoder floor near 0.55, see O8) |
| 26 | "one step restores the separation" | k=1 | `phase_horizon_k1.csv` | s2, by hd_mode | full 0.975, flip 0.941; axis 0.545, const 0.546 | 6 per signal | CONFIRMED for full and flip only |
| 27 | 500 units | network size | no CSV | Methods "hidden size 500"; `analysis/e1_mirror_test.py:157` hidden_size=500 | 500 | n/a | CONFIRMED from Methods and code, not from a data file |
| 28 | 8 networks per arrangement | Fig. 2b caption | `compartments.csv` | by mode | 8 rotation, 8 translation | 16 | CONFIRMED |
| 29 | 8 networks | Fig. 2d caption (translated rooms) | `stage2_retention_networks.csv` | translation, step=80000 | seeds 20-27 | 8 | CONFIRMED |
| 30 | Fig. 2c "raises repetition across rotated rooms only" | partial silencing | `lesion_compartments_silence.csv` | by mode and dose | rotation -0.198 to -0.025 (dose 0 to 0.6); translation 0.996 to 0.996 | 8 per maze | CONFIRMED |

Counts: CONFIRMED 30, MISMATCH 0, UNTRACED 0, STALE 0. No row needed a remote-only source.

## Overstatements and wording problems

O1. Theorem statement in the summary. "We prove that, under exact symmetry, a decoder of the network
state can name the twin with probability at most one over the number of twins." The theorem needs the
symmetry to leave every input unchanged, the heading signal included (Methods, "The theorem, formally").
Read as arena symmetry, the sentence contradicts the abstract's own result: the C2 arena is exactly
symmetric, and flip reaches 0.952. The Results paragraph (1) states the condition correctly.

O2. "networks in a four-fold arena reach these limits with nothing fitted". const reaches its cap
(0.248, t(7) = -1.36, p = 0.22). axis does not reach its cap: 0.472 against 0.5, t(7) = -14.1,
p = 2.1e-6, n = 8 (recomputed here). The manuscript says axis "comes close to the cap". Use "approach"
or "sit at or just below".

O3. "silencing their heading signal ... leaves the translated rooms unchanged". The data give 0.997
to 0.982 (n = 6). The manuscript says "changes little". "Unchanged" is stronger than the data.

O4. "The same networks keep translated identical rooms on one map ... and silencing their heading
signal merges the rotated rooms". These are not the same networks. Repetition 0.997 and -0.080 come
from the original two-room networks (`compartments.csv`, seeds 0-7, n = 8). Full silencing (0.958)
comes from the replicate cue-sweep networks trained without a cue (`cue_sweep_replicate.csv`,
seeds 20-25, n = 6; tab:provenance row "Full silencing in two rooms"). Their intact rotated baseline
is -0.137, not -0.080. Results (3) places 0.958 next to -0.080 without saying the baseline differs.

O5. "the pattern seen after head-direction lesions in rats". The manuscript says acute silencing "is
not a lesion" and "reproduces the direction of both results". Harland et al. (2017) report an increase
in radial-compartment repetition (per-animal t(5.2) = 3.30, p = 0.021, per CITATION_PROVENANCE.md),
not repetition at the translated-room level. Suggest "the direction of the change seen after
head-direction lesions in rats".

O6. "a value readout cannot learn a reward in one of two translated rooms without assigning it to the
other" and "never under translation". The data support 0/8 networks within 1,000 episodes (AUC 0.499,
leak 1.001). "Never" and "cannot" are as strong as the manuscript ("Under translation it never
does"), so this is not stronger than the source. It is bounded by 1,000 episodes and a linear TD(0)
readout of these frozen codes. The summary sentence drops the readout and the episode bound.

O7. "although remembering it would lower their prediction error". The manuscript says "by up to 6.1%
of its converged value", and that the room changes the next five views on only 0.8% of the steps where
it is known. The value is a model-based estimate (`worth_summary.csv`), not a test on the networks.
The abstract drops the size and the "up to". This is UNTESTED as a statement about the networks.

O8. "A reconstruction objective (k=0) folds every signal alike". The data show that all four signals
decode at 0.536-0.541 (n = 6 each). The manuscript says k=0 "separates twins no better than a code
that cannot separate them at all". Decoding at the floor shows no separation by that decoder. It does
not show that twin states are identical, which is what "folds" means elsewhere in the abstract.
"One step of prediction restores the separation" holds for full and flip only. "Restores" implies a
separation that existed before; "gives" is accurate.

O9. "An added room-report loss keeps it". This holds (0.990 retained, n = 6) "throughout the measured
delays". It is a retrained network with an added supervised loss. The wording is accurate; it omits
n = 6.

O10. "Fields repeat across translated rooms (median correlation 0.997)". The value is the mean over
8 networks of each network's median unit correlation. The definition matches the manuscript. The
rotated value -0.080 is a mean; the median over networks is -0.112.

## Mechanism and metric flags

- UNTESTED MECHANISM: O7 (prediction-error benefit is a filter-based estimate, not a network test).
- The k=0 numbers (row 25) come from the horizon sweep decoder, whose floor on a folded code is near
  0.55 (manuscript Methods, orbit-held-out decoder). The abstract treats 0.54 as a fold without that
  caveat.
- Ground-truth validation exists in the data folder for the history ceiling
  (`ceiling_validation_curves.csv`) and the worth estimate (`worth_validation_toy.csv`). This audit did
  not re-run those validations.

## Field-level rewrite (2026-10-18)

Recomputed this session from the files named. Model CSVs and rat outputs are on cpu-angad under
`/mnt/data/manasvenkatasairavulapalli/symm_cosyne/`; the figure script `analysis/fig_cosyne_fields.py` writes
`fig/fig_fields_stats.json` from the same files.

| number | wording | source | filter | recomputed | n |
|---|---|---|---|---|---|
| 84% / 0.844 (0.826-0.897) | twin share, room known | `field_class/field_class_translation.csv` | field_frac 0.5, threshold 0.99, visit_set resolved | median 0.8441 | 8 networks |
| 85% / 0.854 | twin share, room not known | same | visit_set unresolved | median 0.8543 | 8 |
| 10% / 0.097 | borrowed-position null | same, `shuffle_borrow_rate` | resolved | median 0.0970; p_image_vs_borrow max 0.001 | 8 |
| 0.441 | twin-heading share, unselected | `field_class/heading_check/heading_check_summary.csv` | translation, `unsel_multi_pooled_frac_d0` | resolved: median 0.4410 (0.4390-0.4491), recomputed 2026-10-18 | 8 |
| 0.303 vs 0.097 | rotated rooms residual | `field_class/field_class_rotation.csv` | resolved | 0.3035, borrow 0.0973 | 8 |
| 31% vs 9% | rats, parallel, shift | `harland2017/out/tests.csv`, `summary.txt` line 108 | thr 0.5, valid | 0.3066, cell shuffle 0.090 | 711 tests, 9 rats |
| 18% vs 10% | rats, radial, rotation | same | thr 0.5, valid | 0.1758, cell shuffle 0.098 | 529 tests, 7 rats |
| 0.287, 0.152 | thr 0.3 | `tests.csv` | thr 0.3 | 0.287, 0.152 | 1169, 880 tests |
| 6 of 7 | parallel r > radial r | `summary.txt` line 90 | rats with both layouts | 6/7 | 7 rats |
| 61 days | recording days | `summary.txt` inventory lines | sum over rats | 61 | 9 rats |
| 0.952, 0.501, 0.963, 0.964 | matched pair | `Report/data/phase_block_fresh.csv` | as rows 5-9 above | 0.9517, 0.5005, 0.9626, 0.9635 | 10 each |
| 0.472, 0.248 | C4 caps | `Report/data/phase_s4_c4_block.csv` | axis, const | 0.4718, 0.2478 | 8 each |
| 21% | room knowable | `Report/data/ceiling_tworoom_summary.csv` | translation, full | 0.2059 | 301,357 steps |
| 14.6 (13.9-15.7) | half-life | `Report/data/stage2_retention_networks.csv` | translation, step 80000 | 14.618 (13.94-15.68) | 8 |
| 0.990 vs 0.021 | room-report loss | `Report/data/r3eval_networks.csv` | roomaux vs base_tr, final | 0.9899, 0.0210 | 6 each |
| 98 of 98 | synthetic checks | `field_class/selftest/selftest_checks.csv` | run 2, column `passed` | 98 rows, 0 False (read 2026-10-18) | 98 |
| 14.4, 0.511 | 15-NN half-life and tail | `Report/data/stage2_retention_networks.csv` | translation, step 80000, `half_lag_net_knn`, `tail_net_knn` | 14.398 (13.885-15.069), 0.511 (0.496-0.530) | 8 |

### Symmetry-kinds rewrite (2026-10-18)

| number | wording | source | filter | recomputed | n |
|---|---|---|---|---|---|
| 38% / 0.377 | s2 const extra fields at the half-turn image | `field_class/field_class_s2_const.csv` | unresolved, field_frac 0.5 | median 0.3769; borrow null 0.024 | 10 networks |
| 24% / 0.239 (0.225-0.263) | at quarter-turn images | `field_class/field_class_s2_const_fields.csv`, `analysis/fig_cosyne_fields.py` quarter_shares | Euclidean <= 1 cell, coordinates 1..18 | median 0.2393; uniform chance 0.0186; 10/10 above | 6,659 extra fields |
| 0.389, 0.389, 0.088 | goal choices: goal, half-turn, each quarter-turn | `~/symm/results/checks/u1/u1_networks.csv` | s2, const, trained, readout q | f_true 0.389, f_180 0.389, f_90 0.088, f_270 0.088 | 10 |
| 0.736 (null 0.052) | s4 const extra fields at rotation images | `field_class/field_class_s4_const.csv` | unresolved | median 0.736; borrow 0.052 | 8 |
| Science 345:814-817 | Rich et al. 2014 | web search, Science supplement and Janelia accepted version | | | |
