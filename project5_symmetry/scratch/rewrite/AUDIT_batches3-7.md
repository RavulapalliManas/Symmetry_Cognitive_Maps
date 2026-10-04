# Audit of numbers in the NEW text of batches 3-7

Date: 2026-10-04. Auditor: independent subagent. Branch: close-paper.
Manuscript state checked: Report/elife/main_best.tex (mtime 2026-10-04 08:46) and supplementary.tex (08:44).
Scope: every number in the NEW blocks of scratch/rewrite/EDIT_LOG_batch{3,4,5,6,7}.md.

## Verdict counts

- Number rows: 342. OK: 339. MISMATCH: 1. CANNOT TRACE: 2.
- Flags: 10. A flag is a correct number used with a claim that is stronger than the number, a test that the text omits, mixed sources, borderline rounding, or a cross-location conflict. Flags are listed after the non-OK rows.

## Method

1. I listed every data-derived number, n, test statistic, p-value, and range in each NEW block. Definitional constants (chance 0.5 and 0.25, the group-theoretic ceilings) are not rows.
2. I recomputed each value with my own short pandas or scipy code from the per-network source CSVs. I did not use the summary text files batch3_stats.txt, batch4_*.txt, batch5_replay_numbers.txt, cue_sweep_effective.txt, or learnability_numbers.txt. Tests are exact where the text says exact: scipy mannwhitneyu and wilcoxon with method='exact', and ttest_1samp for the one-sample t-tests.
3. All computation ran on cpu-angad (~/symm/venv/bin/python, OMP_NUM_THREADS<=4, nice -n 10). I copied the Report/data CSVs to /tmp/audit_b37 on cpu-angad for this work.
4. The input-distinguishability bound (0.934, 6.6%, 0.967, 0.000) has no stored source. I recomputed it by rendering all 324 x 4 states of each arena with environments/arena.py (get_obs_at, SymmetryArena size 18, F 7) and comparing each state with its half-turn partner.
5. checks/leak_mechanism.txt has no CSV behind it. I reproduced its values by re-running analysis/leak_mechanism.py on ~/symm/data/symmetry/s2 (peak about 80 MB). This is a reproduction with the original code, not an independent implementation.
6. Smith et al. 2019: I checked against the stored accepted-manuscript text /tmp/hdlesion_lit/smith2019.txt (lines 58, 280, 587-591). Bibliography: Crossref and the arXiv API. Canatar Eq. 4: PMC8131612.
7. I grepped the current manuscript for every changed number and for the old values that the batches replaced. I also checked whether each NEW block is still present verbatim in the file.

Source abbreviations (cpu-angad paths are under ~/symm/results/):

- PB: j1_main/phase_block_{s1,s2,s4}.csv (112 rows; identical to Report/data/phase_block_fresh.csv and phase_s4_c4_block.csv)
- E1 / E1S4: j1_main/e1/*.csv (C2, 40 networks) / checks/e1_s4/*.csv (C4, 16 axis and const networks)
- ARENA: arena rendering recomputation, 1296 states per arena (method item 4)
- ORIG: Report/data/phase_full_n10.csv (original sweep, orbit-held-out decoder)
- LRN / J2: Report/data/phase_learned_c2.csv / j2_learned/phase_block.csv
- UNTR: Report/data/e1_mirror_untrained.csv
- LEAK: re-run of analysis/leak_mechanism.py (method item 5)
- LN: checks/labelnoise_s1_{axis,const}_{20,21}.csv
- COMP / COMP4 / CORR: Report/data/compartments.csv / compartments4.csv / corridor_dwell.csv
- RB / RD: checks/room_block/*.csv (16 rows) / checks/room_dwell/translation_seed_*.csv (16 rows)
- WB: Report/data/weakbreak_snr.csv (64 rows)
- RK / SEQ / L2: Report/data/replay_k{0,1,3,5}.csv / Report/data/sequenceness.csv / checks/L2L3/networks/l2_s2_*_seed*.csv (280 rows)
- J5 / SRSA / B1: j5_d1, j5_d3 map_quality_*.csv and phase_block_*.csv / Report/data/srsa_reference.csv / Report/data/b1_readout_groundtruth.csv
- GT / V2 / MB / LES: checks/group_transfer/*.csv (106 rows) / checks/c2v2 / checks/c2_maskB / checks/c2_lesion
- SP / TDN: checks/spectral/fits_*.csv / checks/spectral/td_net_*.csv (32 rows)
- SMITH: /tmp/hdlesion_lit/smith2019.txt (accepted manuscript, hdl.handle.net/1893/30037)

## 1. MISMATCH and CANNOT TRACE rows

| Edit id | Quoted value | Recomputed value | Source file | Verdict | Note |
|---|---|---|---|---|---|
| B5-03 | cell-shuffle floor of *full* $0.26$ (also main_best.tex l.824) | 0.2531 (C2 mean, n=10) -> 0.25; 0.2608 is the C2 median; 0.2577 is the mean pooled over C1/C2/C4 (n=28) | SEQ (s2, full) | MISMATCH | The sentence's other two values match the C2 means (offline 0.5271 -> 0.53, waking 0.5609 -> 0.56). Only a median or a three-arena pool gives 0.26. Name the statistic and arena, or write 0.25. |
| B3-24 | synthetic phase-invariant code reads $0.498$ | no script or CSV found | grep of analysis/, experiments/ (local and cpu-angad repo); only KEY_RESULTS_BY_AUDIENCE.md:106 mentions it | CANNOT TRACE | Pre-existing number carried into the NEW block. No code in the repository builds the 500-d, 162-orbit synthetic code. |
| B5-03 | coverage AND sequenceness 'step up between $k=0$ and $k=1$' | sequenceness exists only in SEQ (no k column; one horizon). No k-resolved sequenceness file found | SEQ; RK has no sequenceness columns | CANNOT TRACE | Claim without a traceable number; pre-existing text retained in the NEW block. Coverage step is traceable (RK). |

## 2. Flags (numbers correct; the claim, test, source, or rounding needs attention)

| # | Edit id | Issue | Numbers (recomputed) | Source |
|---|---|---|---|---|
| F1 | B4-01, B3-07, B3-25 | Omitted test. The text states that floors are tested by a one-sample $t$-test and reports the C2-arena tests only. The C4-arena cells of Table 1 fail that test. | s4 *axis* phase_block 0.5053, t(7)=2.41, p=0.047; s4 *const* 0.5059, t(7)=2.62, p=0.035 (n=8 each). The mirror identity (max hidden diff 0.000, n=8 each) still holds, so the excess is decoder bias, but the text does not say so for C4. | PB, E1S4 |
| F2 | B6-09, B6-10 | Verb stronger than the numbers: 'all four encodings read at chance on orbit phase (0.500--0.506)'. Under the paper's own floor test, 4 of 8 cells reject 0.5. | d=1 *full* 0.5050, t(5)=8.83, p=0.0003 (6/6 above 0.5); d=1 *parity* 0.5051, p=0.009; d=1 *const* 0.5043, p=0.024; d=3 *parity* 0.5062, p=0.013 (6/6 above). *const* is input-identical under the half-turn, so these values measure a decoder floor near 0.504, not 0.500. | J5 |
| F3 | B4-03, B4-04, B4-11, B4-12 | Verb stronger than the numbers: 'fades within three steps', 'from the fourth step on it decodes at chance'. Against 0.5 this holds for steps 3-9 only. Against the memoryless floor that B4-12 names as 'the floor of the pipeline', the room signal persists in every network. | Network minus memoryless (stratified, paths held out, n=8): steps 0-2 +0.172; steps 3-9 +0.044 (8/8 positive, Wilcoxon p=0.0078); steps 10+ +0.016 (8/8, p=0.0078); all states +0.0065 (6/8, p=0.039). Steps 10+ read 0.477, below 0.5 (0/8 above, p=0.0078), so 'at chance' is false for that bin. The memoryless code reads 0.462 and 0.461 in bins 3-9 and 10+, outside the script's own ground-truth bar of 0.5 +/- 0.03 (room_dwell_control.py docstring). | RD |
| F4 | B7-01 | Verb stronger than the numbers: 'It also shows the interference' (fixed-point goal value 2.21 vs 4.23). The measured interference is a fall in within-room AUC. The fixed point does not reproduce that fall. | Fixed-point within-room AUC, translation: 0.9960 (room B learned) vs 0.9967 (masked); measured TD final 0.9764 vs 0.9971. Masking also changes the rotation fixed-point goal value (5.43 -> 6.13). Values 2.21 and 4.23 themselves are correct. | TDN (fp_auc_within, td_auc_within, fp_V_goalA) |
| F5 | B3-11 (sentence that contains the NEW block) | Mixed sources in one sentence, not disclosed. 'its $C_4$ fundamental-domain $R^2$ is +0.646 (minimum +0.535 across the four *const* networks)' comes from the original n=4 C4 analysis. The same sentence's 0.248 comes from the n=8 replicate sweep. | phase_s4_c4.csv: const n=4, domain_r2 mean 0.646, min 0.535, four-way accuracy 0.275 (the old value). PB: c4_block 0.248, n=8. | Report/data/phase_s4_c4.csv, PB |
| F6 | B5-04, B5-07 | Mixed readouts. 'from 0.37x waking under the autoencoder' and 'the autoencoder never leaves 0.37x' use raw coordinates. The section argues raw coordinates understate folded codes, and at k=0 every encoding folds. In the fundamental-domain readout the k=0 maximum is 0.38. | k=0 raw: full 0.368 (max). k=0 domain: *axis* 0.384, *full* 0.356 (n=6 each). In B5-07 the same sentence gives domain values at k=1 (0.69, 0.45-0.49, 0.37) and the raw k=0 value (0.37). | RK |
| F7 | B5-08 | Level not stated. 'changes within-copy coverage by at most 0.010 and copy confidence by at most 0.007' holds for encoding means only. | Encoding means: coverage max 0.0099 (*const*), confidence max 0.0065 (*const*). Per network (n=30 matched): coverage up to 0.023, confidence up to 0.015. | L2 (variant hd vs raw) |
| F8 | B7-01 | Borderline rounding. The per-network values are stored at 4 d.p., so the stored data cannot fix the third decimal. | Translation within-room AUC = 0.97650 (quoted 0.976; half-up gives 0.977), used twice. C4 *axis* three-quarter-turn leak = -0.00450 (quoted -0.004; half-up gives -0.005). | V2, GT |
| F9 | B3-24 | Ambiguous wording. 'the phase is unchanged after 25 steps with probability 0.797' reports P(phase at t+25 = phase at t). It does not report P(no change during 25 steps), which is smaller. | 0.797 reproduced (lag-25 same-phase probability, 100 paths, 20,000 states). | LEAK |
| F10 | B3-24 (scope of the blanket sentence) and text outside NEW blocks | Same quantity, two values, decoder not named at the point of use. B3-24 says other orbit-phase values come from the orbit-held-out decoder, but a reader who compares them with Table 1 sees a conflict. | main_best.tex l.1604 (Methods): *full* phase 0.981/0.978/0.984 vs Table 1 0.967/0.967/0.970. l.1229-1230 (Discussion): *axis* 0.971 (C1) and 0.552 (C2) vs Table 1 0.964 and 0.501. Each old value matches ORIG. | ORIG, PB |

## 3. OK rows

| Edit id | Quoted value | Recomputed value | Source file | Verdict | Note |
|---|---|---|---|---|---|
| B3-01 | 0.960 | 0.9596 (s1 const, n=10) | PB | OK | NEW block no longer verbatim in the current file (introduction rewritten after batch 7). The value stays in Tables 1 and 3. |
| B3-02 | n=10 per cell (s1, s2) | 10 rows per cell, seeds 20-29 | PB | OK |  |
| B3-02 | n=8 (s4) | 8 rows per cell, seeds 20-27 | PB | OK |  |
| B3-03 | Table 1 s1 full 0.967 | 0.9674 | PB | OK |  |
| B3-03 | Table 1 s1 parity 0.963 | 0.9626 | PB | OK |  |
| B3-03 | Table 1 s1 axis 0.964 | 0.9635 | PB | OK |  |
| B3-03 | Table 1 s1 const 0.960 | 0.9596 | PB | OK |  |
| B3-03 | Table 1 s2 full 0.967 | 0.9665 | PB | OK |  |
| B3-03 | Table 1 s2 parity 0.952 | 0.9517 | PB | OK |  |
| B3-03 | Table 1 s2 axis 0.501 | 0.5005 | PB | OK |  |
| B3-03 | Table 1 s2 const 0.502 | 0.5023 | PB | OK |  |
| B3-03 | Table 1 s4 full 0.970 | 0.9700 | PB | OK |  |
| B3-03 | Table 1 s4 parity 0.917 | 0.9173 | PB | OK |  |
| B3-03 | Table 1 s4 axis 0.505 | 0.5053 | PB | OK |  |
| B3-03 | Table 1 s4 const 0.506 | 0.5059 | PB | OK |  |
| B3-04 | both ~0.96 in C1 | parity 0.9626, axis 0.9635 | PB | OK |  |
| B3-04 | parity 0.952 | 0.9517 | PB | OK |  |
| B3-04 | axis 0.501 | 0.5005 | PB | OK |  |
| B3-05 | difference 0.451 | 0.4512 | PB | OK |  |
| B3-05 | 0.501 against 0.952 | 0.5005, 0.9517 | PB | OK |  |
| B3-06 | Delta = -0.001 (C1, parity - axis) | -0.00096 | PB | OK |  |
| B3-06 | p = 0.39 | 0.393 (exact two-sided Mann-Whitney, U=38, n=10 vs 10) | PB | OK |  |
| B3-07 | const C4 four-way 0.248 | 0.2478 (n=8) | PB | OK |  |
| B3-07 | t(7) = -1.36 | -1.357 | PB | OK |  |
| B3-07 | p = 0.22 | 0.217 | PB | OK |  |
| B3-07 | n = 8 | 8 | PB | OK |  |
| B3-07 | axis C4 four-way 0.472 | 0.4718 (n=8) | PB | OK |  |
| B3-07 | C2 axis 0.501 | 0.5005 | PB | OK |  |
| B3-07 | t(9) = 0.39 | 0.394 | PB | OK |  |
| B3-07 | p = 0.70 | 0.703 | PB | OK |  |
| B3-07 | n = 10 | 10 | PB | OK |  |
| B3-07 | C2 const 0.502 | 0.5023 | PB | OK |  |
| B3-07 | t(9) = 1.26 | 1.263 | PB | OK |  |
| B3-07 | p = 0.24 | 0.239 | PB | OK |  |
| B3-07 | largest mirrored state difference 0.000 | 0.000 (axis, const; max_view_diff 0, max_act_diff 0) | E1 | OK | This sentence was later replaced by B4-01. |
| B3-07 | n = 10 per encoding | 10 axis, 10 const networks | E1 | OK |  |
| B3-08 | n = 8 per encoding | 8 | PB | OK |  |
| B3-09 | Table 2 full 0.945 | 0.9453 | PB (c4_block) | OK |  |
| B3-09 | Table 2 parity 0.855 | 0.8552 | PB (c4_block) | OK |  |
| B3-09 | Table 2 axis 0.472 | 0.4718 | PB (c4_block) | OK |  |
| B3-09 | Table 2 const 0.248 | 0.2478 | PB (c4_block) | OK |  |
| B3-10 | n = 8 per encoding | 8 | PB | OK |  |
| B3-11 | 0.248 | 0.2478 | PB | OK | See flag on the R^2 values in the same sentence. |
| B3-12 | axis in C4 arena 0.472 | 0.4718 | PB | OK |  |
| B3-13 | C1 axis 0.964 | 0.9635 | PB | OK |  |
| B3-14 | MAE 0.024 | 0.0241 (12 cells; 0.0240 from rounded cells) | PB, ARENA | OK |  |
| B3-14 | twelve cells | 12 | PB | OK |  |
| B3-15 | C1 axis 0.964 | 0.9635 | PB | OK |  |
| B3-15 | 6.6% accidentally identical | 86/1296 = 0.0664 | ARENA | OK |  |
| B3-15 | bound 0.967 | 0.5 + 0.5 x 0.9336 = 0.9668 | ARENA | OK |  |
| B3-15 | const 0.960 'just under' 0.967 | 0.9596 | PB | OK |  |
| B3-16 | MAE 0.024 | 0.0241 | PB, ARENA | OK |  |
| B3-16 | twelve cells | 12 | PB | OK |  |
| B3-17 | Table 3 s1 full/parity distinguishable 1.000 | 1.000 (encoded heading differs between h and h+2 for full and parity) | ARENA | OK |  |
| B3-17 | Table 3 s1 full/parity predicted 1.000 | 1.000 | ARENA | OK |  |
| B3-17 | Table 3 s1 full/parity measured 0.967 | 0.9674 | PB | OK |  |
| B3-17 | Table 3 s1 full/parity measured 0.963 | 0.9626 | PB | OK |  |
| B3-17 | Table 3 s1 axis/const distinguishable 0.934 | 0.9336 (1210/1296) | ARENA | OK |  |
| B3-17 | Table 3 s1 axis/const predicted 0.967 | 0.9668 | ARENA | OK |  |
| B3-17 | Table 3 s1 axis/const measured 0.964 | 0.9635 | PB | OK |  |
| B3-17 | Table 3 s1 axis/const measured 0.960 | 0.9596 | PB | OK |  |
| B3-17 | Table 3 s2 full/parity distinguishable 1.000 | 1.000 (encoded heading differs between h and h+2 for full and parity) | ARENA | OK |  |
| B3-17 | Table 3 s2 full/parity predicted 1.000 | 1.000 | ARENA | OK |  |
| B3-17 | Table 3 s2 full/parity measured 0.967 | 0.9665 | PB | OK |  |
| B3-17 | Table 3 s2 full/parity measured 0.952 | 0.9517 | PB | OK |  |
| B3-17 | Table 3 s2 axis/const distinguishable 0.000 | 0.000 (1296/1296 states identical to partner) | ARENA | OK |  |
| B3-17 | Table 3 s2 axis/const predicted 0.500 | 0.500 | ARENA | OK |  |
| B3-17 | Table 3 s2 axis/const measured 0.501 | 0.5005 | PB | OK |  |
| B3-17 | Table 3 s2 axis/const measured 0.502 | 0.5023 | PB | OK |  |
| B3-17 | Table 3 s4 full/parity distinguishable 1.000 | 1.000 (encoded heading differs between h and h+2 for full and parity) | ARENA | OK |  |
| B3-17 | Table 3 s4 full/parity predicted 1.000 | 1.000 | ARENA | OK |  |
| B3-17 | Table 3 s4 full/parity measured 0.970 | 0.9700 | PB | OK |  |
| B3-17 | Table 3 s4 full/parity measured 0.917 | 0.9173 | PB | OK |  |
| B3-17 | Table 3 s4 axis/const distinguishable 0.000 | 0.000 (1296/1296 states identical to partner) | ARENA | OK |  |
| B3-17 | Table 3 s4 axis/const predicted 0.500 | 0.500 | ARENA | OK |  |
| B3-17 | Table 3 s4 axis/const measured 0.505 | 0.5053 | PB | OK |  |
| B3-17 | Table 3 s4 axis/const measured 0.506 | 0.5059 | PB | OK |  |
| B3-18 | n = 6 per cell | 6 per encoding at k=0, 1, 3 | Report/data/phase_horizon_k{0,1,3}.csv | OK |  |
| B3-18 | untrained, identical mirror states: 0.550-0.584 | acc_orbit 0.5504-0.5840 (n=6: 3 seeds x axis, const) | UNTR | OK |  |
| B3-18 | values near 0.54 | table axis/const 0.539-0.553 | Report/data/phase_horizon_k*.csv, main_best.tex Table tab:horizon | OK |  |
| B3-20 | learned compass C2 0.526 | 0.5258 | LRN (s2 learned) | OK |  |
| B3-20 | n = 10 | 10 | LRN | OK |  |
| B3-20 | replicate, trajectories held out 0.504 | 0.5041 | J2 (phase_block) | OK |  |
| B3-20 | n = 10 | 10 | J2 | OK |  |
| B3-21 | axis 0.552 (orbit-held-out) | 0.5522 | ORIG (s2 axis) | OK |  |
| B3-21 | parity 0.955 (orbit-held-out) | 0.9549 | ORIG (s2 parity) | OK |  |
| B3-22 | distinguishable fraction exactly 0.000 | 0.000 (1296/1296) | ARENA | OK |  |
| B3-22 | folded codes 0.501 and 0.502 | 0.5005, 0.5023 | PB | OK |  |
| B3-23 | n = 10 (C1, C2) | 10 | PB | OK |  |
| B3-23 | n = 8 (C4) | 8 | PB | OK |  |
| B3-23 | 112 networks | 112 rows, no duplicate checkpoints | PB | OK |  |
| B3-24 | phase same after 25 steps, 0.797 | 0.797 | LEAK | OK | Reproduced by re-running analysis/leak_mechanism.py on ~/symm/data/symmetry/s2 (the original script, not an independent implementation). See wording flag. |
| B3-24 | one-hot path label, orbit decoder 0.771 | 0.771 | LEAK | OK | Reproduced by re-run. |
| B3-24 | drifting vector, orbit decoder 0.871 | 0.871 | LEAK | OK | Reproduced by re-run. |
| B3-24 | untrained 0.550-0.584 | 0.5504-0.5840 (n=6) | UNTR | OK |  |
| B3-24 | one-hot path label, leak-free 0.500 | 0.500 | LEAK | OK | Reproduced by re-run. |
| B3-24 | drifting vector, leak-free 0.483 | 0.483 | LEAK | OK | Reproduced by re-run. |
| B3-24 | untrained, leak-free 0.488-0.500 | acc_block 0.4878-0.4995 | UNTR | OK |  |
| B3-24 | 112 networks | 112 | PB | OK |  |
| B3-24 | n = 10 (C1, C2) | 10 | PB | OK |  |
| B3-24 | n = 8 (C4) | 8 | PB | OK |  |
| B3-24 | orbit decoder 0.02-0.04 above leak-free on folded codes | s2 axis +0.039, s2 const +0.026, s4 axis +0.034, s4 const +0.020, learned +0.035 | PB, J2 | OK |  |
| B3-24 | 0.540 against 0.501 (C2 axis) | 0.5399 vs 0.5005 | PB | OK |  |
| B3-24 | flip probability 0.446 | flip_rate 0.446 in all 4 files | LN | OK |  |
| B3-24 | expected accuracy near 0.55 | 0.549-0.550 from clean acc_block 0.950-0.967 at flip 0.446 | LN | OK |  |
| B3-24 | leak-free scheme read 0.505-0.514 | acc_block 0.5050, 0.5143, 0.5115, 0.5110 | LN | OK |  |
| B3-24 | n = 4 networks | 4 (s1 axis 20, 21; s1 const 20, 21) | LN | OK |  |
| B3-24 | largest difference 0.000 | 0.000 | E1 | OK |  |
| B3-24 | n = 10 per encoding | 10 axis, 10 const | E1 | OK |  |
| B3-26 | C1 0.971 (orbit-held-out) | 0.9712 (s1 axis) | ORIG | OK |  |
| B3-26 | C2 axis 0.552 (orbit-held-out) | 0.5522 | ORIG | OK |  |
| B3-26 | 0.964 (leak-free) | 0.9635 | PB | OK |  |
| B3-26 | 0.501 (leak-free) | 0.5005 | PB | OK |  |
| B3-27 | p = 1.1e-5 (C2 parity vs axis) | 1.08e-5 (exact MW, complete separation; Bonferroni x3 = 3.2e-5) | PB | OK | Abstract rewritten after batch 7. The NEW block is no longer verbatim in the file. |
| B3-27 | p = 0.39 (C1) | 0.393 | PB | OK |  |
| B4-01 | largest mirrored state difference 0.000 | 0.000 in C2 (n=20) and C4 (n=16) axis/const networks | E1, E1S4 | OK |  |
| B4-01 | n = 10 per encoding (C2) | 10 | E1 | OK |  |
| B4-01 | n = 8 per encoding (C4) | 8 axis, 8 const | E1S4 | OK |  |
| B4-02 | largest difference 0.000 | 0.000 | E1 | OK |  |
| B4-02 | n = 10 per encoding | 10 | E1 | OK |  |
| B4-02 | C4 arena n = 8 per encoding | 8 | E1S4 | OK |  |
| B4-04 | 0.515 (seen-cell decoder, translation) | 0.5150 (n=8) | COMP | OK |  |
| B4-04 | p = 0.008, Wilcoxon | 0.0078 (exact, 8/8 above) | COMP | OK |  |
| B4-04 | n = 8 | 8 | COMP | OK |  |
| B4-04 | held-out paths 0.497 | 0.4969 (RD network path_logit); 0.4973 (RB path_logit) | RD, RB | OK |  |
| B4-04 | n = 8 | 8 | RD | OK |  |
| B4-04 | entry bin 0.645 | 0.6451 (stratified, n=8) | RD | OK |  |
| B4-05 | four-room generalisation decoder p = 0.008 | 0.0078 (0.2623 vs 0.25, n=8) | COMP4 | OK |  |
| B4-05 | four-room seen decoder p = 0.008 | 0.0078 (0.2678 vs 0.25, n=8) | COMP4 | OK |  |
| B4-05 | n = 8 | 8 | COMP4 | OK |  |
| B4-06 | p = 0.008 | 0.0078 | COMP4 | OK |  |
| B4-07 | 0.515 | 0.5150 | COMP | OK |  |
| B4-07 | 0.497 | 0.4969 | RD | OK |  |
| B4-08 | repetition +0.997 | 0.9970 (n=8) | COMP | OK |  |
| B4-08 | 0.497 | 0.4969 | RD | OK |  |
| B4-08 | 0.645 | 0.6451 | RD | OK |  |
| B4-10 | 8-bit storage | round(obs*255) to uint8 in PackedTrajectoryStore; noise added after decoding (run_multi.py sample_batches); no stored pixel exceeds 1.0 | training/dataset.py, experiments/run_multi.py, weakbreak store d3p00 | OK |  |
| B4-10 | effective level 0 | 0 (nominal 0 and 0.43) | WB (tint, recomputed as round(255 tint)/255 x sqrt(147)/0.05) | OK |  |
| B4-10 | effective level 0.95 | 0.9509 | WB (tint, recomputed as round(255 tint)/255 x sqrt(147)/0.05) | OK |  |
| B4-10 | effective level 1.90 | 1.9019 | WB (tint, recomputed as round(255 tint)/255 x sqrt(147)/0.05) | OK |  |
| B4-10 | effective level 2.85 | 2.8528 | WB (tint, recomputed as round(255 tint)/255 x sqrt(147)/0.05) | OK |  |
| B4-10 | two nominal levels each | 2 per effective level | WB | OK |  |
| B4-10 | Spearman rho 0.91 (generalisation) | 0.9139 | WB | OK | Computing the effective d' as d' x q/(255 tint) without rounding breaks the ties by float noise (rho 0.922). The quoted value treats paired levels as tied, which is correct. |
| B4-10 | rho 0.97 (within-trajectory) | 0.9684 | WB | OK |  |
| B4-10 | n = 64 | 64 | WB | OK |  |
| B4-10 | p < 1e-25 | 5.9e-26 and 4.4e-39 | WB | OK |  |
| B4-10 | nominal d'=0 vs 3, p = 0.000155 | 0.000155 (exact MW, room_gen, n=8 vs 8) | WB | OK |  |
| B4-10 | 8/8 networks in each pair | 8/8 in all four pairs (room_seen) | WB | OK |  |
| B4-10 | p = 0.0078 | 0.0078 (exact Wilcoxon, each pair) | WB | OK |  |
| B4-10 | repetition ~0.997 | 0.9968-0.9970 by level | WB | OK |  |
| B4-10 | repetition rho = 0.16 | 0.1642 | WB | OK |  |
| B4-10 | repetition p = 0.19 | 0.1949 | WB | OK |  |
| B4-10 | rate asymmetry rho = 0.00 | 0.0038 | WB | OK |  |
| B4-10 | rate asymmetry p = 0.98 | 0.976 | WB | OK |  |
| B4-11 | zero-cue generalisation 0.510 | 0.5098 (n=8) | WB (d'=0) | OK |  |
| B4-11 | Wilcoxon p = 0.023 | 0.0234 | WB | OK |  |
| B4-11 | n = 8 | 8 | WB | OK |  |
| B4-11 | held-out paths 0.497 | 0.4969 | RD | OK |  |
| B4-12 | corridor floor 0.51 (original decoder) | 10+ steps: gen 0.5062, seen 0.5144 | CORR (translation) | OK |  |
| B4-12 | n = 8 | 8 | RD | OK |  |
| B4-12 | entry bin 0.645 | 0.6451 | RD | OK |  |
| B4-12 | every network above 0.5 | 8/8 (min 0.6013) | RD | OK |  |
| B4-12 | Wilcoxon p = 0.0078 | 0.0078 | RD | OK |  |
| B4-12 | steps 3-9 0.506 | 0.5055 | RD | OK |  |
| B4-12 | step 10 on 0.477 | 0.4770 (bin 10 to 10^6, BINS in room_decoding_block.py) | RD | OK |  |
| B4-12 | memoryless 0.473 | 0.4732 | RD | OK |  |
| B4-12 | memoryless 0.462 | 0.4620 | RD | OK |  |
| B4-12 | memoryless 0.461 | 0.4612 | RD | OK |  |
| B4-12 | all states, paths held out 0.497 | 0.4969 | RD | OK |  |
| B4-12 | main-text decoders 0.512 | 0.5116 (gen) | RB (translation) | OK |  |
| B4-12 | main-text decoders 0.509 | 0.5089 (seen) | RB (translation) | OK |  |
| B4-13 | sigma = 0.05 | WEAKBREAK_SIGMA = 0.05 | experiments/run_multi.py | OK |  |
| B4-13 | d' = eps sqrt(N)/sigma | N = 147 view pixels; d'=3 gives eps = 0.012372 = 3.155/255 | experiments/run_multi.py, WB | OK |  |
| B4-13 | eight nominal levels | 8 | WB | OK |  |
| B4-13 | n = 8 per level | 8 per level | WB | OK |  |
| B4-13 | round(255 o) storage | torch.round(obs*255).to(uint8) | training/dataset.py:80 | OK |  |
| B4-13 | nominal 0, 0.43, 0.86, 1.29, 1.71, 2.14, 2.57, 3.00 | 0, 0.4286, 0.8571, 1.2857, 1.7143, 2.1429, 2.5714, 3.0 | WB | OK |  |
| B4-13 | effective 0, 0, 0.95, 0.95, 1.90, 1.90, 2.85, 2.85 | 0, 0, 0.9509, 0.9509, 1.9019, 1.9019, 2.8528, 2.8528 | WB | OK |  |
| B5-03 | full sequenceness 0.53 | 0.5271 (C2, n=10) | SEQ | OK |  |
| B5-03 | waking 0.56 | 0.5609 | SEQ | OK |  |
| B5-04 | k=1 raw full 1.30 | 1.3003 (n=6) | RK (replay_k1.csv) | OK |  |
| B5-04 | raw parity 0.80 | 0.7998 (n=6) | RK (replay_k1.csv) | OK |  |
| B5-04 | raw axis 0.45 | 0.4470 (n=6) | RK (replay_k1.csv) | OK |  |
| B5-04 | raw const 0.31 | 0.3105 (n=6) | RK (replay_k1.csv) | OK |  |
| B5-04 | k=1 domain full 0.69 | 0.6943 (n=6) | RK (replay_k1.csv) | OK |  |
| B5-04 | domain parity 0.45 | 0.4495 (n=6) | RK (replay_k1.csv) | OK |  |
| B5-04 | domain axis 0.49 | 0.4857 (n=6) | RK (replay_k1.csv) | OK |  |
| B5-04 | domain const 0.37 | 0.3669 (n=6) | RK (replay_k1.csv) | OK |  |
| B5-04 | parity vs axis p = 0.31 (k=1) | 0.3095 (exact MW, domain) | RK | OK |  |
| B5-04 | p = 0.59 (k=3) | 0.5887 | RK (replay_k3.csv) | OK |  |
| B5-04 | k=5 parity 0.47 | 0.4731 | RK (replay_k5.csv) | OK |  |
| B5-04 | k=5 axis 0.42 | 0.4211 | RK (replay_k5.csv) | OK |  |
| B5-04 | p = 0.041 | 0.0411 | RK (replay_k5.csv) | OK |  |
| B5-04 | n = 6 per cell | 6 | RK | OK |  |
| B5-04 | within-copy coverage full 0.836 | 0.8364 | L2 (variant hd) | OK |  |
| B5-04 | within-copy coverage parity 0.248 | 0.2483 | L2 (variant hd) | OK |  |
| B5-04 | within-copy coverage axis 0.300 | 0.3004 | L2 (variant hd) | OK |  |
| B5-04 | within-copy coverage const 0.189 | 0.1890 | L2 (variant hd) | OK |  |
| B5-04 | n = 10 each | 10 per encoding | L2 | OK |  |
| B5-04 | axis > parity p = 7.6e-5 | 7.58e-5 (exact MW) | L2 | OK |  |
| B5-04 | copy confidence full 0.491 | 0.4912 | L2 | OK |  |
| B5-04 | copy confidence parity 0.472 | 0.4723 | L2 | OK |  |
| B5-04 | copy confidence axis 0.131 | 0.1314 | L2 | OK |  |
| B5-04 | copy confidence const 0.095 | 0.0952 | L2 | OK |  |
| B5-04 | parity vs axis p = 1.1e-5 | 1.08e-5 | L2 | OK |  |
| B5-04 | autoencoder 0.37x waking | 0.3683 (k=0 full, raw) | RK (replay_k0.csv) | OK | See flag on raw vs fundamental-domain readout. |
| B5-06 | n = 6 | 6 | RK | OK |  |
| B5-07 | 0.69 (two bits) | 0.6943 | RK | OK |  |
| B5-07 | 0.45-0.49 (one bit) | 0.4495-0.4857 | RK | OK |  |
| B5-07 | 0.37 (zero bits) | 0.3669 | RK | OK |  |
| B5-07 | two, one and zero bits | bits(): full 2, parity 1, axis 1, const 0 | environments/hd_encodings.py | OK |  |
| B5-08 | coverage change at most 0.010 | 0.0099 (largest encoding-mean change) | L2 (hd vs raw) | OK | See flag: per network up to 0.023. |
| B5-08 | copy confidence change at most 0.007 | 0.0065 (largest encoding-mean change) | L2 (hd vs raw) | OK | See flag: per network up to 0.015. |
| B6-04/B6-09 | d = 1 or 3 | j5_d1, j5_d3 | J5 | OK |  |
| B6-04/B6-09 | sRSA 0.164-0.180 | srsa_e encoding means 0.1639-0.1803 (d=1: 0.169-0.180; d=3: 0.164-0.171) | J5 (map_quality_*.csv) | OK |  |
| B6-04/B6-09 | n = 6 each | 6 per encoding and delay, seeds 20-25 | J5 | OK |  |
| B6-04/B6-09 | untrained 0.243 | 0.2433 | SRSA (s2, untrained) | OK |  |
| B6-04/B6-09 | n = 5 | 5 | SRSA | OK |  |
| B6-09 | orbit phase 0.500-0.506 | encoding means 0.5004-0.5062 | J5 (phase_block_*.csv) | OK | See flag on 'at chance'. |
| B6-07 | six principal components | embedding pca6 | B1 | OK |  |
| B6-07 | 15 of 45 | 15 correct of 45 (pca6) | B1 | OK | Server copy identical. |
| B6-08 | intrinsic dimension 5-7 | topology arenas 5, 6, 7, 6 | Report/data/diffusion_maps.csv | OK |  |
| B6-10 | d = 1 or 3, k = 0 | --delay 1/3 with k=0 enforced | experiments/run_delay_recon.py, J5 | OK |  |
| B6-10 | n = 6 per encoding and delay | 6 | J5 | OK | Seeds 20-25. 'seeds of the C2 sweep' matches a subset of the replicate sweep (20-29), not the n=6 horizon sweep (0-5). |
| B6-10 | t < d target is the first view | obs[:, :1] expanded over d steps | experiments/run_delay_recon.py | OK |  |
| B6-10 | 0.164-0.180 | 0.1639-0.1803 | J5 | OK |  |
| B6-10 | 0.243 | 0.2433 | SRSA | OK |  |
| B6-10 | n = 5 | 5 | SRSA | OK |  |
| B6-10 | 0.500-0.506 | 0.5004-0.5062 | J5 | OK |  |
| B7-01 | C4 const 0.976-1.011 | 0.9762, 1.0106, 1.0008 | GT | OK |  |
| B7-01 | C4 axis half turn 1.007 | 1.0071 | GT | OK |  |
| B7-01 | C4 axis quarter turn -0.000 | -0.0003 | GT | OK |  |
| B7-01 | C4 axis three-quarter -0.004 | -0.0045 (borderline, see flag) | GT | OK |  |
| B7-01 | C4 full 0.018 or less | -0.0060, 0.0177, -0.0017 | GT | OK |  |
| B7-01 | n = 8 per encoding (C4) | 8 | GT | OK |  |
| B7-01 | C2 axis/const/learned 1.015-1.018 | 1.0149, 1.0182, 1.0148 | GT | OK |  |
| B7-01 | n = 10 each (C2) | 10 (learned from j2_learned) | GT | OK |  |
| B7-01 | C2 full 0.001 | 0.0008 | GT | OK |  |
| B7-01 | C2 parity -0.002 | -0.0025 (exact -0.00246) | GT | OK |  |
| B7-01 | C4 parity quarter 0.209 | 0.2090 | GT | OK |  |
| B7-01 | C4 parity three-quarter 0.083 | 0.0834 | GT | OK |  |
| B7-01 | Table tab:leak C2 full half 0.001 | 0.0008 | GT | OK | leak_1 = quarter, leak_2 = half, leak_3 = three-quarter turn (c1_group_transfer.py docstring) |
| B7-01 | Table tab:leak C2 parity -0.002 | -0.0025 | GT | OK | leak_1 = quarter, leak_2 = half, leak_3 = three-quarter turn (c1_group_transfer.py docstring) |
| B7-01 | Table tab:leak C2 axis 1.015 | 1.0149 | GT | OK | leak_1 = quarter, leak_2 = half, leak_3 = three-quarter turn (c1_group_transfer.py docstring) |
| B7-01 | Table tab:leak C2 const 1.018 | 1.0182 | GT | OK | leak_1 = quarter, leak_2 = half, leak_3 = three-quarter turn (c1_group_transfer.py docstring) |
| B7-01 | Table tab:leak C2 learned 1.015 | 1.0148 | GT | OK | leak_1 = quarter, leak_2 = half, leak_3 = three-quarter turn (c1_group_transfer.py docstring) |
| B7-01 | Table tab:leak C4 full -0.006 | -0.0060 | GT | OK | leak_1 = quarter, leak_2 = half, leak_3 = three-quarter turn (c1_group_transfer.py docstring) |
| B7-01 | Table tab:leak C4 full 0.018 | 0.0177 | GT | OK | leak_1 = quarter, leak_2 = half, leak_3 = three-quarter turn (c1_group_transfer.py docstring) |
| B7-01 | Table tab:leak C4 full -0.002 | -0.0017 | GT | OK | leak_1 = quarter, leak_2 = half, leak_3 = three-quarter turn (c1_group_transfer.py docstring) |
| B7-01 | Table tab:leak C4 parity 0.209 | 0.2090 | GT | OK | leak_1 = quarter, leak_2 = half, leak_3 = three-quarter turn (c1_group_transfer.py docstring) |
| B7-01 | Table tab:leak C4 parity -0.049 | -0.0493 | GT | OK | leak_1 = quarter, leak_2 = half, leak_3 = three-quarter turn (c1_group_transfer.py docstring) |
| B7-01 | Table tab:leak C4 parity 0.083 | 0.0834 | GT | OK | leak_1 = quarter, leak_2 = half, leak_3 = three-quarter turn (c1_group_transfer.py docstring) |
| B7-01 | Table tab:leak C4 axis -0.000 | -0.0003 | GT | OK | leak_1 = quarter, leak_2 = half, leak_3 = three-quarter turn (c1_group_transfer.py docstring) |
| B7-01 | Table tab:leak C4 axis 1.007 | 1.0071 | GT | OK | leak_1 = quarter, leak_2 = half, leak_3 = three-quarter turn (c1_group_transfer.py docstring) |
| B7-01 | Table tab:leak C4 axis -0.004 | -0.0045 | GT | OK | leak_1 = quarter, leak_2 = half, leak_3 = three-quarter turn (c1_group_transfer.py docstring) |
| B7-01 | Table tab:leak C4 const 0.976 | 0.9762 | GT | OK | leak_1 = quarter, leak_2 = half, leak_3 = three-quarter turn (c1_group_transfer.py docstring) |
| B7-01 | Table tab:leak C4 const 1.011 | 1.0106 | GT | OK | leak_1 = quarter, leak_2 = half, leak_3 = three-quarter turn (c1_group_transfer.py docstring) |
| B7-01 | Table tab:leak C4 const 1.001 | 1.0008 | GT | OK | leak_1 = quarter, leak_2 = half, leak_3 = three-quarter turn (c1_group_transfer.py docstring) |
| B7-01 | Table caption n = 10 (C2) | 10 | GT | OK |  |
| B7-01 | Table caption n = 8 (C4) | 8 | GT | OK |  |
| B7-01 | rotation AUC 1.000 | 0.9997 | V2 | OK |  |
| B7-01 | criterion within 1 to 8 episodes | eval episodes 5, 2, 2, 3, 8, 5, 1, 2 | V2 | OK |  |
| B7-01 | mean 3.5 | 3.5 | V2 | OK |  |
| B7-01 | n = 8 | 8 | V2 | OK |  |
| B7-01 | translation AUC 0.499 | 0.4986 | V2 | OK |  |
| B7-01 | after 1,000 episodes | --max-eps default 1000; last curve point 1000 | V2 | OK |  |
| B7-01 | 0/8 reach criterion | 0/8 | V2 | OK |  |
| B7-01 | translation leak 1.001 | 1.0011 | V2 | OK |  |
| B7-01 | rotation leak -0.092 | -0.0922 | V2 | OK |  |
| B7-01 | within-room control 0.976 (translation) | 0.97650 (borderline, see flag) | V2 | OK |  |
| B7-01 | within-room control 0.997 (rotation) | 0.9972 | V2 | OK |  |
| B7-01 | fall 0.023 (translation) | 0.0231 | V2 curves | OK |  |
| B7-01 | range 0.002-0.078 | 0.0023-0.0777 | V2 curves | OK |  |
| B7-01 | rotation fall 0.002 | 0.0023 | V2 curves | OK |  |
| B7-01 | Mann-Whitney p = 0.0047 | 0.00466 | V2 curves | OK |  |
| B7-01 | n = 8 each | 8 + 8 | V2 | OK |  |
| B7-01 | masked fall 0.003 | 0.0026 | MB curves | OK |  |
| B7-01 | smaller in every translation network | 8/8 | V2, MB | OK |  |
| B7-01 | Wilcoxon p = 0.0078 | 0.0078 | V2, MB | OK |  |
| B7-01 | n = 8 | 8 | MB | OK |  |
| B7-01 | masked cross AUC 0.499 | 0.4993 | MB | OK |  |
| B7-01 | rotation masked fall 0.004 | 0.0039 | MB | OK |  |
| B7-01 | rotation unmasked fall 0.002 | 0.0023 | V2 | OK |  |
| B7-01 | 592 fits | 592 (296 inv + 296 spec, trained, lam_rel 1e-3) | SP | OK |  |
| B7-01 | four arenas | a2, s1, s2, s4 | SP | OK |  |
| B7-01 | 20 shuffles | N_SHUF = 20 | analysis/spectral_learning.py | OK |  |
| B7-01 | passes in 591 | 591/592 | SP | OK |  |
| B7-01 | error 0.143 (invariant) | 0.1428 | SP | OK |  |
| B7-01 | best shuffle 1.597 | 1.5968 | SP | OK |  |
| B7-01 | error 0.059 (copy-specific) | 0.0585 (0.05851) | SP | OK |  |
| B7-01 | best shuffle 0.427 | 0.4269 | SP | OK |  |
| B7-01 | fixed point 0.999 (translation) | 0.9992 | TDN (fp_leak, mask 0) | OK |  |
| B7-01 | measured 1.001 | 1.0011 | TDN, V2 | OK |  |
| B7-01 | fixed point -0.125 (rotation) | -0.1253 | TDN | OK |  |
| B7-01 | measured -0.092 | -0.0922 | V2 | OK |  |
| B7-01 | n = 8 each | 8 + 8 | TDN | OK |  |
| B7-01 | goal value 2.21 (room B learned) | 2.2099 | TDN (fp_V_goalA) | OK |  |
| B7-01 | goal value 4.23 (masked) | 4.2294 | TDN | OK |  |
| B7-01 | rotation 1.000 before lesion | 0.9997 | LES, V2 | OK |  |
| B7-01 | 0.521 after lesion | 0.5209 | LES, V2 | OK |  |
| B7-01 | 0/8 reach criterion | 0/8 | LES, V2 | OK |  |
| B7-01 | leak 0.964 | 0.9641 | LES, V2 | OK |  |
| B7-01 | translation 0.499 | 0.4993 | LES, V2 | OK |  |
| B7-01 | lesion effect MW p = 1.6e-4 | 1.55e-4 (exact; complete separation, effect 0.479 vs -0.001) | LES, V2 | OK |  |
| B7-01 | n = 8 each | 8 + 8 | LES, V2 | OK |  |
| B7-01 | half-step lesion rotation 0.938 | 0.9381 | LES, V2 | OK |  |
| B7-01 | 8/8 reach criterion | 8/8 | LES, V2 | OK |  |
| B7-01 | within 0.997 -> 0.906 (rotation) | 0.9972 -> 0.9056 | LES, V2 | OK |  |
| B7-01 | within 0.976 -> 0.939 (translation) | 0.9765 -> 0.9388 | LES, V2 | OK |  |
| B7-02 | 60 degrees | 'arranged at 60o to one another' (l.58, l.280) | SMITH | OK |  |
| B7-02 | 7 of 12 (three compartments) | 'only 7/12 rats in the LMNx group' (l.587) | SMITH | OK |  |
| B7-02 | 6 of 12 (four compartments) | 'only 6/12 reached criterion' (l.589) | SMITH | OK |  |
| B7-02 | 9 of 9 shams | 'All rats (9/9) in the Sham group' (l.591) | SMITH | OK |  |
| B7-02 | model rooms related by a half-turn | rotation: g.(pos,h) = (R180 pos, h+2) | environments/compartment_arenas.py:28 | OK |  |
| B7-03 | goal field width 3 cells | SIGMA = 3.0 (Gaussian sigma) | analysis/c1_group_transfer.py | OK |  |
| B7-03 | two halves, four assignments, three random splits | n_splits = 3, 4 assignments | analysis/c1_group_transfer.py | OK |  |
| B7-03 | n = 8 per arrangement | 8 + 8 | V2 | OK |  |
| B7-03 | gamma = 0.9 | GAMMA = 0.9 | analysis/c2_td_discrimination.py:53 | OK |  |
| B7-03 | step 0.1 / units | ALPHA0 = 0.1; alpha = ALPHA0 / D | c2_td_discrimination.py:53,132 | OK |  |
| B7-03 | 3x3 goal zone | Chebyshev d <= 1 around (1,4) | c2_td_discrimination.py:59-60 | OK |  |
| B7-03 | 1,000 trajectories | --max-eps 1000 | c2_td_discrimination.py:232 | OK |  |
| B7-03 | 200 held-out | --n-eval 200 | c2_td_discrimination.py:233 | OK |  |
| B7-03 | at least three cells away | Chebyshev d >= 3 | c2_td_discrimination.py:60 | OK |  |
| B7-03 | criterion AUC >= 0.8 | CRIT = 0.8 | c2_td_discrimination.py:53 | OK |  |
| B7-03 | p = 0.5 or 1 | --lesion-p 0.5 / 1.0 runs | checks/c2_lesion/commands.txt | OK |  |
| B7-03 | cell visited at least 8 times | MIN_COUNT = 8 | analysis/spectral_learning.py:60 | OK |  |
| B7-03 | Eq. 4 of canatar2021 | Eq. 4 is the E_g, kappa, gamma formula | PMC8131612 (fetched 2026-10-04) | OK |  |
| B7-03 | ridge 1e-3 x mean K(x,x) | lambda = lam_rel x sum(eta), lam_rel 1e-3 | spectral_learning.py:26,62 | OK |  |
| B7-03 | P = 2 to 512, with replacement | P_GRID 2..512, i.i.d. with replacement | spectral_learning.py:30,63 | OK |  |
| B7-03 | 20 draws per P | N_DRAWS = 20 | spectral_learning.py:65 | OK |  |
| B7-03 | 20 shuffles | N_SHUF = 20 | spectral_learning.py:65 | OK |  |
| B7-03 | near-ridgeless 1e-5 | lam_rel 1e-5 | SP | OK |  |
| B7-03 | 495 of 592 | 495/592 | SP | OK |  |
| B7-03 | 206 of 296 (copy-specific) | 206/296 | SP | OK |  |
| B7-04 | smith2019 133(6):602-613 | 133, 6, 602-613 | Crossref 10.1037/bne0000341 | OK |  |
| B7-04 | smith2019 year 2019 | 2019-12 | Crossref | OK |  |
| B7-04 | canatar2021 12:2914 | volume 12, article 2914 | Crossref 10.1038/s41467-021-23103-1 | OK |  |
| B7-04 | canatar2021 year 2021 | 2021-05-18 | Crossref | OK |  |
| B7-04 | bhandari2018 arXiv 1806.02450 | title and authors match | arXiv API | OK |  |

## 4. NEW blocks not present verbatim in the current manuscript

I audited the numbers in these blocks. The current text differs because later edits replaced them.

- Abstract and introduction were rewritten after batch 7: B3-01, B3-27, B4-03, B5-01, B5-02, B6-01, B6-02. The new abstract quotes 0.952 and 0.501, and these agree with Table 1.
- B4-01 replaced the last sentence of B3-07. B4-02 extended B3-24. B6-09 replaced the end of B6-04.

## 5. Observations outside the NEW blocks

- Table tab:horizon (body not changed by B3-18): k=3 *const* reads 0.545 in the table. Recomputed 0.5445, which rounds to 0.544 (Report/data/phase_horizon_k3.csv, n=6).
- main_best.tex l.441: 'Mann-Whitney U=0' for C2 parity vs axis. U is 0 with axis as the first sample and 100 with parity first. The value is correct for one ordering.
- The old values that batches 3-7 replaced (0.275, 0.918, 0.860, p=0.97, t=34.8 and 35.2, 'n = 4 networks', 'small but real') no longer occur in main_best.tex or supplementary.tex. The strings 0.482 (l.1263, a correlation r) and 0.031 (l.1385, a p-value) still occur, but they are unrelated quantities.
- Line numbers refer to main_best.tex at mtime 08:46. Other agents edited the file during this audit, so the line numbers can move.

