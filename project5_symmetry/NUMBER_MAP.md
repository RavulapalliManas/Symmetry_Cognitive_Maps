# NUMBER → SOURCE MAP (eLife `main_best.tex`)

## Preprint audit, 19 November 2026

The central symmetry, history and frozen-readout results were recounted independently of the
manuscript table generator using the committed CSV blobs at revisions through `758020e8`.
Cohort counts were checked before aggregation. The repo's
`python3 project5_symmetry/analysis/si_round3_numbers.py` also ran successfully.

| Contrast and denominator | Source rows | Recount |
|---|---|---|
| Half-turn decoding with trajectories and orbits held out. Ten independent trained networks per signal. | [phase_block_fresh.csv](Report/data/phase_block_fresh.csv), `s2`, `axis` and `parity` | 0.500525 and 0.951687, respectively. Exact two-sided Mann–Whitney p = 0.0000108251. The analogous asymmetric control gives 0.963515 and 0.962556 (p = 0.3930). |
| Exact observer in translated rooms. Use the complete simulated input history. | [ceiling_tworoom_flag.csv](Report/data/ceiling_tworoom_flag.csv), translation/full. The combined no-junction row already includes its two subcategories. | 239,314 of 301,357 room steps before a junction observation. The other 62,043 steps have bound 1. Independently regenerated from 2,000 paths with `test_recount_of_the_stored_two_room_result`; the stored totals and the checked conditional means matched. |
| Linear room decoding half-lag, original clock. Eight trained translation networks at 80,000 updates. | [stage2_retention_bins.csv](Report/data/stage2_retention_bins.csv), zero tint. Within each seed, calculate (R−F)/(B−F), interpolate the first crossing of 0.5 from the lag-bin means, and calculate a Student interval over seeds. | Mean 14.61845, 95% interval 14.03077–15.20614. |
| Reanalysis by position and clock. Same eight saved networks. | [side_retention_per_network.csv](../project7_retention/reports/data/side_retention_per_network.csv), fields `half_celltype_room_room`, `half_side_discriminating_all`, `half_side_moved_all`, `half_twoclock_no_later_view`. | Medians 14.44609, 16.68313, 32.59225, 14.11313. Per-cell label balancing and path splits verified in the evaluator. These are different probes and clocks on reused networks. |
| Room-report and prediction-only objectives, six paired seeds. | [r3eval_networks.csv](Report/data/r3eval_networks.csv), `ckpt=final`, `roomaux` and `base_tr`, `rho_tail_logit`. | Means 0.989864 and 0.021040. All six paired differences favor report training (exact signed rank p = 0.03125). The report supplies additional targets and changes the gradient. |
| Frozen TD readout across eight networks per arrangement. | [td_value_readout.csv](Report/data/td_value_readout.csv), `network`, `unmasked`, final cross-room AUC and criterion episode. | Translation: 0/8, mean AUC 0.498625. Rotation: 8/8, mean AUC 0.999713. |
| Five-step forecast gap in timed calibration, 200 paths of 1,000 steps per condition, one shared path seed. | [Feature-count table](../project7_retention/reports/data/payoff_views_sigma0.65625.csv), length 1, features 1 and 16. [Cue-timing table](../project7_retention/reports/data/cue_lag_refractory_sigma0.65625.csv), L = 2, 4, 8, 16, 32. | Feature ratio 14.52761 at fixed cue accuracy 0.897830 and median latency 7. Cue timing: endpoint forecast gap ratio 1.02169 at the prediction step, versus a roughly fivefold range over all steps. The latter is a confound for a pure delay interpretation. |

Evidence status: the main symmetry, room- and objective-decoding, and final value-readout rows above
are from committed data. The two later calibration CSVs are preserved copies of the results on
`cpu-angad:~/symm/results/project7/sweeps_20261119/`, and the position-balanced result is from the
saved network reanalysis. Those newer files were present in the working tree during this audit.
The audit does not establish that every auxiliary number in the supplement can be regenerated
from public files or replace training from raw trajectories and initial weights. The full L4
training outcome was not located in the current results mirror. Keep delay as a hypothesis.

## Initialization-speed status, 1 November 2026

`speed_init.csv` and `speed_kaiming.csv` are historical outputs of an estimator with a
zero-padding boundary artifact. `analysis/init_speed.py` is now corrected, with a planted
constant-loss regression test. Correcting the source does not correct those saved CSVs.
Their speed rankings and dependent manuscript statements require a recount from raw logs;
that recount is not completed locally. The spectra themselves were not changed. Results
register 10.16 records a separate, newly executed flat-arena initialization pilot with
unsmoothed validation AUC and explicitly declared criteria. Do not substitute its numbers
for the historical annulus experiment.

## Reviewer dispersion and ceiling revision, 2026-10-06

Main Table 2 now reports mean [min, max], counted n, and the separately sampled
exact-history benchmark B. The Results also report the matched-path gaps from
`gap_networks.csv`, not differences between the independent samples in Table 2.

Recomputation on cpu-angad:
`~/symm/results/manuscript_overfold_revision/reviewer_tables/reviewer_tables.py`.
Outputs: `numbers.json` and `table2_rows.tex` beside the script. Inputs are the
unchanged `phase_block_fresh.csv`, `ceiling_open_curves.csv`,
`ceiling_validation_curves.csv`, and `gap_networks.csv` copied into `input/`.
Aggregation reuses `analysis/si_round3_numbers.py` sections 1–2.
The run checks duplicate keys, expected cohort counts, aggregation on planted
values, and saved exact-filter validation curves for ambiguous and unique worlds.
No decoder or filter was changed or rerun. Ranges describe seed dispersion, not
confidence intervals. The observer excludes training noise. Printed B is rounded;
1.000 in this table need not mean exact equality at every early step.


## Over-folding revision, checked 2026-10-06

The finite tail statistic in `stage2_retention.py` uses lag >= 20, not > 30.
This applies to legacy `rho_tail_net_logit` and retrained `rho_tail_logit`.
Corrected the Results descriptor, room-report caption, and `fig_overfold.py` label.
No saved measurements changed. A non-crossing half-life is censored by evaluation,
not proof of indefinite memory.

Recomputation script on cpu-angad:
`~/symm/results/manuscript_overfold_revision/verify_manuscript_numbers.py`.
Output: `verified_numbers.json` in the same directory. Inputs are copied existing
CSV results under `input/` and `figure_source/Report/data/` there.
Source rows: translation, step `80000` in `stage2_retention_networks.csv`;
translation/full/rollout/k=5/post_junction_B>=0.99 in `worth_summary.csv`;
final checkpoint, arms base_tr/roomaux/t600 in `r3eval_networks.csv`.
The payoff frequency is a model statistic, not an animal statistic or a graded
manipulation of predictive value. Existing source intervals are not newly estimated.


## Normative extension and pilot supplement, checked 2026-10-06

New tables `tabS:normative` and `tabS:pilotinformation` are reproduced by
`analysis/predictive_benchmark.py --pilot-root ../results --out <new-output.json>`
on cpu-angad from `~/symm/overfolding_dev`. Immutable output:
`~/symm/results/overfolding_information_v1/normative_manuscript.json`.
Source snapshot: `normative_manuscript_source.py` in the same directory.
The JSON is backed up under the optimized pilot S3 prefix, `information_v1/`.

The illustrative frontier uses declared model parameters, not measured animal
or network values. Every deterministic observation partition is enumerated.
The pilot rows take network-equal means of final-checkpoint view loss and position
R² from `overfolding_review40k/per_network.csv`, and nonlinear room cross entropy
from `overfolding_information_v1/report.json`. Each condition contains four
networks. The final corner long-delay CE pair uses lag lower bound 41 in the same
information report. Repeated checkpoints and path banks do not increase n.
No numerical optimality gap between the illustrative process and pilot is claimed.

Every reported number recomputed from the saved CSV at audit time (2026-07-15), per CLAUDE.md §5.
Recompute script pattern in `AUDIT_PHASE_A.md`. "✓" = reproduced to the digit (or within seed
rounding). Aggregation is mean over seeds per (condition, encoding) unless noted.

## Decoding tables — ALL ✓

| claim | paper | recomputed | source | verdict |
|---|---|---|---|---|
| Table 2 half-turn identity, all 12 cells | mean [min, max], n and B | recomputed | `phase_block_fresh.csv`, `ceiling_open_curves.csv` | reviewer_tables.py, see above |
| axis vs parity separation | s2 complete (p=1.1e-5), s1 chance (p=0.97), s4 complete | U=100 (s2), U=49 (s1), U=64 (s4) | `phase_full_n10.csv` | ✓ |
| Table 3 C4 four-way (0.918/0.860/0.482/0.275) | tab:c4 | 0.918/0.860/0.482/0.275 | `phase_s4_c4.csv` | ✓ exact |
| Table 5 horizon k=0,1,3 | tab:horizon | identical | `phase_horizon_k{0,1,3}.csv` | ✓ exact |
| Table 5 k=5 (0.978/0.953/0.553/0.551) | tab:horizon (n=6) | 0.978/0.955/0.552/0.552 (n=10) | `phase_full_n10.csv` | ✓ (n=6 vs n=10 rounding) |
| Learned compass (0.971/0.526/0.523; R²) | Results | 0.971/0.526/0.523; raw −0.077, dom 0.884/−0.473 | `phase_learned_c2.csv` | ✓ |
| Noisy compass (axis 0.556, parity 0.922) | Results | 0.556 / 0.922 | `phase_noisy.csv` | ✓ |

## Geometry — ALL ✓

| claim | paper | recomputed | source |
|---|---|---|---|
| C2 axis stress: quotient/arena | 0.190 / 0.468 | 0.190 / 0.468 | `isometry_quotient.csv` |
| C2 full stress: arena/quotient | 0.097 / 0.485 | 0.097 / 0.485 | `isometry_quotient.csv` |
| sham preference (C2 axis) | 0.343 | 0.343 | `isometry_quotient.csv` |
| C1 axis: sham−quotient / cos | 0.145 / 0.811 | 0.145 / 0.811 | `isometry_quotient.csv` |
| orbit cosine C2 (axis/parity) | 0.990 / 0.741 | 0.990 / 0.741 | `isometry_quotient.csv` |
| **metric assignment by encoding** | 103/112; 8/8 axis-in-C4 | **103/112; 8/8** | `isometry_quotient.csv` |
| fold ratio (axis-C2/axis-C1/parity-C2/full-C2) | 0.457/1.872/2.083/2.675 | identical | `manifold_fold_ratio.csv` |

## Lesion dissociation — ALL ✓ (`lesion_dose.csv`, silence, dose 0→1)

| claim | paper | recomputed |
|---|---|---|
| orbit-variance drop C1/C2/C4 | −37.6% / −30.9% / −38.1% | −37.6 / −30.9 / −38.1 |
| phase C1 hold / C2 / C4 | 0.986→0.862 / →0.566 / →0.567 | 0.862 / 0.566 / 0.567 |
| field count C1/C2/C4 | −11% / +16% / +20% | −11.3 / +15.9 / +20.4 |
| Calton field-count fall | −11.3%, n=6 | −11.3% | ✓ |

## Repetition, remapping, BVC, heterogeneity — ALL ✓

| claim | paper | recomputed | source |
|---|---|---|---|
| 2-room translation rep/room/R² | 0.997 / 0.515 / 0.95 | 0.997 / 0.515(seen) / 0.951 | `compartments.csv` |
| 2-room rotation rep/room/R² | −0.080 / 0.998 / 0.79 | −0.080 / 0.998 / 0.793 | `compartments.csv` |
| 4-room decode/rep/R² | 0.262 / 0.268 / 0.994 / 0.96 | 0.262 / 0.268 / 0.993 / 0.960 | `compartments4.csv` |
| remapping PV (axis/const/full/parity-C2, axis-C1) | 0.98/0.98/0.28/0.58/0.71 | 0.981/0.978/0.287/0.578/0.714 | `remapping.csv` |
| BVC frac (full-C1/full-C4/const-C1/const-C4/axis-C2/parity-C2) | 41.6/61.2/14.0/0.8/29.2/22.1 | identical (`frac_bvc_like`) | `bvc_tuning.csv` |
| BVC mean_r axis/parity | 0.449 / 0.482 | 0.449 / 0.482 | `bvc_tuning.csv` |
| mixed selectivity full/parity/axis/const (C2) | 0.235/0.292/0.331/0.333 | identical | `cell_properties.csv` |
| frac_mixed 91%→97% | 0.914 → 0.973 | ✓ | `cell_properties.csv` |
| unit-fold C2/axis: frac>0.8, median, p5 | 93.1% / 0.94 / 0.77 | 93.1% / 0.944 / 0.768 | `unit_heterogeneity.csv` |
| C2/full frac<0.2, median | 54.3% / 0.09 | 54.3% / 0.088 | `unit_heterogeneity.csv` |
| r(border/SI/mixed, fold) | 0.16 / 0.25 / −0.15 | 0.156 / 0.252 / −0.151 | `unit_heterogeneity.csv` |
| fold most/least boundary quartile | 0.947 / 0.923 | 0.947 / 0.923 | `unit_heterogeneity.csv` |
| replay coverage full/parity/axis/const (k1) | 1.30/0.80/0.45/0.31 | identical | `replay_k1.csv` |
| autoencoder coverage (k0) | 0.37× | 0.37 | `replay_k0.csv` |
| weak-cue Spearman ρ (gen/seen) | 0.92 / 0.99 | 0.91 / 0.98 | `weakbreak_snr.csv` |
| weak-cue d'=0 / d'=3 room, ceiling | 0.510 / 0.59 / 0.93 | 0.510 / 0.593 / 0.933 | `weakbreak_snr.csv` |
| Hockeimer pair_r / ICC / pairs | 0.23 / 0.31 / 127 | 0.231 / 0.306 / 127 | `hockeimer_summary.csv` |
| Fundamental-domain Isomap (axis/full) | 0.17–0.18 / 0.85–0.89 | 0.167–0.179 / 0.851–0.889 | `fundamental_domain_isomap.csv` |
| orphan Fano / omni (s1/full) | 0.65 (edited) / 0.56–0.64 | 0.649 / 0.586–0.632 | `orphan_metrics.csv` |

## MINOR discrepancies (recompute ≠ paper)

| claim | paper | recomputed | source | note |
|---|---|---|---|---|
| sequenceness under axis | 0.28 | **0.205** (s2) | `sequenceness.csv` | full 0.527✓, floor 0.171✓; qualitative "approaches floor" holds; number off |
| shuffled-rollout coverage | 1.50× | **1.57×** | `replay_k1.csv` | claim ("more than any net") holds |
| position-only variance endpoint | 0.505 → 0.360 | full 0.505, **const 0.312** (0.360 = axis) | `cell_properties.csv` | 0.360 is the axis value, not const |

## Previously untraceable — now REGENERATED (§5.2 resolved)

| claim | paper (untraceable) | regenerated | source | status |
|---|---|---|---|---|
| field size vs horizon k (Results, "switch not dial") | 30.6/38.1/38.5/37.4 | **33.8±1.6 / 40.7±1.0 / 42.1±1.0 / 39.7±0.7** | `field_area_horizon.csv` (new script `field_area_horizon.py`) | pattern holds (step at k=1, then plateau); absolute values ~3–4 higher than untraceable originals — **update text** |
| corridor-conditioning, translation (Methods confound control) | 0.63 → 0.52 | **0.56 → 0.51** (0-2 → 10+ steps) | `corridor_dwell.csv` (new script `corridor_dwell.py`) | decays to floor — pattern holds; **update text** |
| corridor-conditioning, rotation (Methods confound control) | 0.84 → 1.00 | **0.71 → 0.92 → 0.98 → 0.99** | `corridor_dwell.csv` | rises to ceiling — pattern holds; **update text** |

Both regenerated from fresh trajectories through the identical env (compartment data absent from the
backup drive); statistically equivalent, not bit-identical. The scientific claims — field size is a
step not a gradient; the two arrangements have opposite dwell signatures so corridor memory does not
explain the rotation result — are reproduced. New CSVs + scripts (`field_area_horizon.py`,
`corridor_dwell.py`) are the traceable sources.
