# Claim review: replay extent (Claim A) and Spiers rate remapping (Claim B)

Date: 2026-10-04. Mode: adversarial audit (SMVF AUDIT, no edits). Manuscript: `Report/elife/main_best.tex`
(lines 832-887, 1440-1458, 1477-1511, 1792-1803, 1860-1873) and `Report/elife/supplementary.tex` (lines 513-562).

I did not edit the manuscript or any existing file. This report is the only file written in the repository.

## 0. Verdict

| Claim | Verdict | The one thing to change |
|---|---|---|
| A. Replay extent follows heading bits, not the fold | Half holds. "The fold does not reduce replay extent" holds in every decoder. "Extent follows the amount of heading information" is not established. "The fold sets the content of replay" is true by construction for the folded codes. | Retitle to the full-compass contrast. Report copy confidence against its waking baseline. |
| B. Weak, input-driven room signal "of the rate-based kind" | "Input-driven, not learned from the cue" holds. Two controls I ran and one already on cpu-angad support it more strongly than the quoted p = 0.44. "Rises with the trained cue", "the signature the prediction asked for" and "of the rate-based kind" overstate. | Say "the cue present at test". Give the size of the rate change (about 1%). Do not score the Spiers row as "partly". |

## 1. What I read and what I ran

Read: the manuscript sections above; `analysis/run_replay.py`, `l2l3_replay_theta.py`, `replay_coverage_stats.py`,
`l6_diagnostics.py`, `score_j6.py`, `cue_sweep_effective.py`; `Report/data/README.md`; on cpu-angad the L2 pre-registration
(`~/symm/results/checks/L2L3/PREDICTIONS_20261003T180111Z.txt`), `networks/verdicts.csv`, `groundtruth/groundtruth_L2.csv`,
the L6 pre-registrations, `L6/l6b/step0/*.csv`, `j6/scored/weight_pair_check.csv`.

Recomputed locally from `Report/data/*.csv` (python3, scipy exact tests): every number in sections 2(a) and 3(a).

New computations on cpu-angad (4 threads, niced, each under 5 minutes). Scripts and outputs are in
`~/symm/scratch/claim_review/`:

| Script | Output | What it does |
|---|---|---|
| `ridge_check.py` | `ridge_check_j1main.csv` (40 rows) | Runs the `run_replay.py` ridge decoders on the 40 replicate networks (j1_main, k = 5) and adds the control `run_replay.py` lacks: decoded coverage of 30 held-out waking paths, raw and domain. |
| `wake_path_cells.py` | `wake_path_cells.csv` (400 rows) | Counts raw and domain cells of 400 random 200-step waking paths of the present s2 store, and of the `run_replay.py` reference path. |
| `tint_decomp.py` | `tint_decomp.csv` (12 rows) | Same network, same paths, tint 0 against tint 2/255. Decomposes the change in the hidden state. Networks: j6 d0p00 (trained without cue) and d1p71 (trained at 2/255), seeds 20-25. |
| `l6_diagnostics.py` (existing, unmodified) | `trained_notint/d1p71_seed_*.csv` (6 rows) | The missing cell of the 2 x 2: networks trained on the cue, tested without it. |
| `synth_calib.py` | `synth_calib.csv` (16 rows) | Synthetic rate codes of gain sd 0.01 to 0.1 and additive offsets, same decoders. Reproduces the published `rate_weak` rows exactly for seeds 0 and 1 (block 0.7189, 0.7838). |

One trap for anyone who repeats `tint_decomp.py`: the forward pass draws a random initial state. Two passes over identical
inputs differ by up to 0.83 in one unit. Fix `torch.manual_seed` before each pass. With the seed fixed the two passes are
identical (max difference 0.0).

Literature: I fetched Spiers et al. 2015 from Europe PMC to check the quoted phrase and to find an effect size (section 5).

---

## 2. Claim A: replay

### 2(a) What holds, recomputed

Source 1: `Report/data/replay_k{0,1,3,5}.csv`, n = 6 networks per cell, ratio = column / `wake_cov`.

| k | readout | full | parity | axis | const | parity vs axis (exact MW) |
|---|---|---|---|---|---|---|
| 0 | raw | 0.368 | 0.323 | 0.368 | 0.303 | p = 0.041 |
| 0 | domain | 0.356 | 0.320 | 0.384 | 0.318 | U = 0, p = 0.0022, axis higher |
| 1 | raw | 1.300 | 0.800 | 0.447 | 0.310 | p = 0.0022 |
| 1 | domain | 0.694 | 0.450 | 0.486 | 0.367 | U = 11, p = 0.31 |
| 3 | raw | 1.113 | 0.799 | 0.487 | 0.299 | p = 0.0022 |
| 3 | domain | 0.919 | 0.495 | 0.460 | 0.337 | U = 22, p = 0.59 |
| 5 | raw | 1.040 | 0.821 | 0.498 | 0.251 | p = 0.0022 |
| 5 | domain | 0.926 | 0.473 | 0.421 | 0.318 | U = 31, p = 0.041, parity higher |

Shuffle at k = 1: 1.573 x the waking path. All values in the text of the section match (1.30, 0.80, 0.45, 0.31; 0.69, 0.45,
0.49, 0.37; p = 0.31, 0.59, 0.041; 0.47 against 0.42; autoencoder 0.37 raw and 0.38 domain; shuffle 1.57).

Source 2: `~/symm/results/checks/L2L3/networks/l2_s2_*_seed*.csv`, variant `hd`, n = 10 networks per encoding, k = 5.

| readout | full | parity | axis | const |
|---|---|---|---|---|
| within-copy coverage, offline / held-out waking | 0.836 | 0.248 | 0.300 | 0.189 |
| distinct cells, offline (200 steps) | 55.7 | 16.7 | 19.9 | 12.6 |
| distinct cells, decoded waking (195 steps) | 66.5 | 67.4 | 66.2 | 66.6 |
| copy confidence, offline | 0.491 | 0.472 | 0.131 | 0.095 |
| copy confidence, held-out WAKING | 0.495 | 0.487 | 0.106 | 0.103 |
| copy switches per step, offline | 0.025 | 0.066 | 0.228 | 0.184 |
| copy switches per step, decoded waking | 0.019 | 0.028 | 0.253 | 0.262 |
| fraction of steps with zero movement, offline | 0.552 | 0.761 | 0.651 | 0.752 |

Tests (exact two-sided Mann-Whitney, n = 10 against 10, floor 1.08e-5): axis against parity coverage U = 3, p = 7.58e-5;
parity against const coverage p = 4.3e-5; axis against const p = 1.08e-5; copy confidence parity against axis U = 100,
p = 1.08e-5 (the floor). The Methods sentence on heading encoding also reproduces: mean change at most 0.0099 (coverage)
and 0.0065 (confidence); single networks 0.0232 and 0.0148.

Sequenceness (`sequenceness.csv`, s2, full, n = 10): 0.527 offline, 0.561 waking, 0.253 cell-shuffle. Matches 0.53, 0.56, 0.25.

What survives every attack below:

1. The full compass replays far more than every weakened encoding. This holds at n = 6 (all k >= 1) and n = 10, in raw and
   domain coordinates, with ridge and with the classifier. Every such contrast is at the exact floor.
2. The fold does not reduce replay extent. In no decoder on the replicate networks does the unfolded parity code cover more
   of a copy than the folded axis code (classifier: axis higher; ridge: no difference, p = 0.58).
3. Replay needs prediction for the full, parity and axis encodings (k = 0 against k = 1, p <= 0.015).
4. The raw-coordinate decoder is invalid for folded codes. I measured it: held-out raw R^2 is -0.12 for axis and const
   (0.99 for full), and decoded waking positions sit 1.9 cells from the arena centre against a true 7.7 cells
   (`ridge_check_j1main.csv`, n = 10 per encoding).

### 2(b) Ranked concerns

**A1. Invalidates the inference "the fold sets the content of replay". The copy-confidence result is true by construction.**
Sentence: "What the fold sets is the content of replay. Offline, an unfolded network commits to one copy ... and a folded
network does not (0.131 under axis and 0.095 under const ...)."

- Observation 1 (ran, from the L2 files): the same classifier on held-out WAKING paths, where the agent is in one copy by
  definition, gives 0.106 (axis) and 0.103 (const). Offline values are 0.131 and 0.095. Offline equals the waking baseline.
- Observation 2 (read, `groundtruth_L2.csv`): on a synthetic folded code the copy confidence is 0.082, 0.082, 0.081 and 0.076
  for continuous, teleporting, shuffled and stuck replay. The readout cannot return a different value for any replay content.
- Observation 3 (read, `verdicts.csv`): the pre-registered prediction P1 (folded confidence <= 0.10 in every network) failed
  for axis in 10 of 10 networks and for const in 5 of 10. Axis offline confidence exceeds its waking baseline in 10 of 10
  networks (+0.025, Wilcoxon p = 0.002). The manuscript does not report these verdicts.
- What a non-trivial test is: only an unfolded network can pass or fail. It could lose the copy offline. It does not
  (full 0.491 offline against 0.495 awake; parity 0.472 against 0.487). It could also jump between copies. Full does not
  (0.025 switches per step against 0.019 awake). Parity does, in part: 0.066 per step against 0.028 awake, 2.4 times as
  often, while it covers a quarter of the cells. P3 (lifted switch rate <= 0.05) failed in 9 of 10 parity networks.
- Settling observation, not run: for parity, count copy switches that occur without a seam crossing in the decoded
  within-copy path. That separates true teleports from walks along the seam.

**A2. Weakens "extent follows the amount of heading information". Four encodings at three levels cannot carry it, and the
matched-bits pair separates.**

- The order full > {parity, axis} > const has 2 of 24 possible orders in its favour. An order test on four encodings cannot
  go below p = 0.083.
- With the decoder that passed the synthetic ground truth, the two one-bit encodings differ: 0.300 against 0.248,
  p = 7.6e-5. That gap (0.052) is 88% of the gap between zero bits and one bit (parity minus const, 0.059).
  Heading bits do not determine extent.
- On the zero-movement fraction, parity (1 bit) equals const (0 bits): 0.761 against 0.752, p = 0.48. Axis is lower (0.651).
- The manuscript reports both facts but keeps the title. The sentence "The encodings then order by the bits of heading
  they carry" rests on the ridge numbers at k = 1 only.
- Settling observation, not run: (i) more encodings at the same bit count (a second non-invariant one-bit code; a three-class
  code), or (ii) one network family, heading degraded at rollout time only. Either can return "not bits".

**A3. Weakens the graded reading. By the authors' own pre-registered guard, const and most parity networks do not replay.**

- The L2 pre-registration declares a rollout below 0.25 x waking coverage STUCK ("Replay that does not move"). All 10 const
  networks and 6 of 10 parity networks are below it; 0 of 10 axis networks (`verdicts.csv`; I recounted: const 10, parity 6).
- In the ridge analysis const sits on the autoencoder floor: domain 0.367, 0.337, 0.318 at k = 1, 3, 5 against 0.318 at
  k = 0. In raw coordinates const has no step at all (0.303 to 0.310, p = 0.82).
- So the data read "full replays; axis moves a little; parity and const mostly do not", not a dose-response curve.
- The manuscript's "A folded network replays on the quotient" holds for axis (P2 passed 10 of 10) and is untestable for
  const (all stuck).

**A4. Weakens "The replicate networks give the same ordering". The comparison crosses horizons, and the decoders disagree
by a factor of 1.3 to 2.1.**

- The replicate networks are k = 5 (checkpoint meta). At k = 5 the original analysis has parity above axis (0.473 against
  0.421, p = 0.041). The replicate has axis above parity (p = 7.6e-5). The text states "same ordering" against the k = 1 row.
- I ran the original ridge decoder on the replicate networks (`ridge_check_j1main.csv`, n = 10). Offline domain cells: 82.4,
  45.2, 42.7, 29.1. The original k = 5 networks give 83.4, 42.6, 37.9, 28.7. The two network sets agree.
- Ridge, like for like (offline / decoded held-out waking, own heading encoding): 1.07, 0.52, 0.54, 0.32. Parity against
  axis U = 42, p = 0.58. The original p = 0.041 does not replicate at n = 10.
- Classifier on the same networks: 0.84, 0.25, 0.30, 0.19. Ridge is higher by 1.28, 2.10, 1.80 and 1.67 times. Ridge
  inflates waking coverage too: decoded waking covers 76 to 84 domain cells against a true 65.4.
- The heading input (one-hot or encoded) is not the cause: it moves the classifier ratio by at most 0.010.
- Verdict on cherry-picking: the direction is not cherry-picked (parity is never higher on the replicates). The sentence
  hides the horizon mismatch, the decoder dependence of the pair, and the size disagreement.

**A5. Weakens every "x waking" number from `run_replay.py`. The denominator is one waking path, taken as true positions.**

- `wake_cov` is the true coverage of the first 200 states of one path, the same path for every network (88, 89, 90, 90 cells).
- On the present s2 store, 400 random 200-step waking paths cover 68.4 raw cells (sd 14.5; 5th to 95th percentile 44 to 90).
  9.2% of paths reach 88 cells. The original store is not on cpu-angad (its reference path has 88 to 90 cells; the same
  index on the present store has 59 to 62), so I cannot place the original path exactly. If the two stores share a
  distribution, every ratio in the section is about 23% below its value against a mean path.
- "Offline trajectories exceed the coverage of a wake path ... only with the full compass" (table) is not robust: 1.04 to
  1.30 (original, raw, one path); 1.14 raw and 1.07 domain (ridge on the replicates, against decoded waking); 0.84 with the
  classifier, below 1 in 10 of 10 networks. Against the mean true waking path, parity also exceeds 1 in raw coordinates
  (76.9 cells against 69.5, ratio 1.11), because ridge jitter adds cells.
- The point raised in the brief (raw waking cells against domain cells) is small: a waking path covers 64.2 domain cells
  against 68.4 raw cells, mean ratio 0.945 (400 paths). The possible range is 0.5 to 1. It lowers all four domain ratios by
  about 5.5% equally. It neither flatters nor penalises the folded codes inside the domain column.
- Settling observation, ran: section A4 gives the like-for-like ratios.

**A6. Weakens the account of what the correction does. The mechanism is right; the stated consequence is not what the data show.**
Sentences: "the decoded replay of a folded network shrinks toward the centre whatever the network does"; caption:
"the panel understates replay under axis and const".

- The mechanism holds (2(a) item 4). Raw coordinates must not be used for folded codes.
- But raw "coverage" of a folded code is decoder jitter, and it is not small: decoded waking paths cover 42 raw cells, and
  offline rollouts cover 49 (axis) and 25 (const). Like for like, axis reads 1.16 x waking in raw coordinates.
- The move from raw to domain changes the folded codes little: axis 39.8 to 43.2 cells at k = 1 and 44.8 to 37.9 at k = 5
  (down); const 27.6 to 32.7 and 22.6 to 28.7.
- It changes parity most: 71.2 to 40.0 cells at k = 1 and 73.9 to 42.6 at k = 5. Parity rollouts visit the same within-copy
  cells in both copies (see the switch rate in A1), and raw coordinates count them twice.
- So the reversal of the old claim comes from removing a double count for parity, not from rescuing axis. The caption's
  "understates" is unsupported for axis (raw 0.50 at k = 5; like-for-like domain 0.54 ridge, 0.30 classifier).

**A7. Weakens the table row "Replay appears at the same horizon as symmetry resolution and improves no further with a
longer one".** In the domain coordinates the same cell quotes, full rises from 0.694 (k = 1) to 0.919 (k = 3): U = 0,
p = 0.0022. In raw coordinates it falls (1.30, 1.11, 1.04; each step p <= 0.009). Neither readout is flat in k.

**A8. Cosmetic.**

- At k = 0, with no map, axis exceeds parity in domain coverage at the exact floor (0.384 against 0.320, p = 0.0022). The
  text omits it. It shows the ridge readout has encoding offsets that have nothing to do with replay.
- Three horizon tests of the pair are uncorrected. p = 0.041 does not pass a Bonferroni bound of 0.017.
- "the best of which reaches 1.30" is the best cell mean. The best single network is 1.39.
- Offline rollouts have 200 steps and the held-out waking paths 195 in the replicate (ratio inflated by at most 2.6%).
- p-values: all quoted correctly. p = 1.1e-5 is the n = 10 floor (complete separation); the Methods state this convention.

### 2(c) Strongest wording the evidence supports

The numbers from the ridge re-run are from reviewer scripts on cpu-angad. Commit a script and a CSV before any of them
enters the manuscript.

> Offline coverage separates the full compass from every weakened one, and it does not fall with the fold. With a
> classifier over within-copy cells, checked on synthetic codes and scored against held-out waking paths, an offline
> rollout covers 0.84 of a waking path under \textit{full} and 0.25, 0.30 and 0.19 under \textit{parity}, \textit{axis}
> and \textit{const} ($n = 10$ each, $k = 5$). That order agrees with the heading information each encoding carries, but
> four encodings at three levels cannot establish the relation, and the two one-bit encodings differ: the folded
> \textit{axis} code covers more than the unfolded \textit{parity} code ($p = 7.6\times10^{-5}$). A ridge readout of the
> same networks gives larger ratios (1.07, 0.52, 0.54 and 0.32 of decoded waking coverage) and no difference within the
> pair ($p = 0.58$), so the size of the ratios depends on the decoder and the absence of a cost of folding does not. All
> ten \textit{const} networks and six of ten \textit{parity} networks fall below the threshold of 0.25 that we declared in
> advance for a rollout that does not move. Copy confidence says nothing about replay in the folded codes: it is 0.13 and
> 0.10 offline against 0.11 and 0.10 on held-out waking paths, as low as the waking code makes it. In the unfolded codes it
> shows that rollouts keep the copy (0.49 and 0.47 offline against 0.50 and 0.49 awake), although \textit{parity} rollouts
> switch copy 2.4 times as often per step as their decoded waking paths.

Suggested title: "Replay needs the full compass, and the fold does not reduce it".

### 2(d) Numbers I could not reproduce

- None of the quoted values failed.
- I could not regenerate `replay_k*.csv` or its waking reference (88 to 90 cells). The original data store is not on
  cpu-angad, and I did not locate the n = 6 horizon checkpoints. I recomputed from the CSVs only.
- Statements that the data contradict are in A5 ("exceed ... only with the full compass", decoder dependent) and A7
  ("improves no further with a longer one").

---

## 3. Claim B: Spiers rate remapping

### 3(a) What holds, recomputed

| Quoted | Recomputed | n | File |
|---|---|---|---|
| synthetic weak rate code: asymmetry 0.043 against 0.039 (fold) | 0.0434 against 0.0389 | 3 and 3 | `synthetic_room_readouts.csv` |
| repetition unchanged 0.9996; block decoding 0.749 | 0.9996; 0.7494 | 3 | same |
| room decoding 0.507 to 0.573, rho = 0.89 | 0.5070 to 0.5732, rho = 0.893, p = 1.4e-17 | 48 | `cue_sweep_replicate.csv` |
| repetition 0.997 | 0.9972 to 0.9974 by level | 48 | same |
| pass-through 0.537 against trained 0.538, p = 0.44 | 0.5368 against 0.5384, U = 27, p = 0.437 | 12 and 6 | `cue_passthrough.csv`, `context_arms.csv` |
| path decoder 0.720 against 0.732, p = 0.067 | 0.7196 against 0.7325, U = 16, p = 0.067 | 12 and 6 | same |
| 0.504 without the cue | 0.5038 | 6 | `context_arms.csv` (j6_control, t0) |
| first sweep: rho 0.91 and 0.97; p = 0.000155; 8/8, p = 0.0078; rho 0.16 (p 0.19); rho 0.00 (p 0.98); 0.510, p = 0.023 | 0.914, 0.968; 0.000155; 8/8 in all four pairs, 0.0078; 0.164 (0.195); 0.004 (0.976); 0.5098, 0.023 | 64 | `weakbreak_snr.csv` |
| SI table and tests (0.573 against 0.538, p = 0.0022; others p >= 0.48; asymmetry 0.022 to 0.029; context 0.742) | all match | 6 per cell | `context_arms.csv` |
| table row: 0.497, 0.645 | 0.4973, 0.6450 | 8 | `room_decoding_heldout_paths.csv`, `room_entry_control.csv` |

New evidence that the signal is the cue passing through (all at test tint 2/255 unless stated):

| Observation | Value | n | Source |
|---|---|---|---|
| Trained on the cue, tested WITHOUT it: block decoding | 0.504 | 6 | `claim_review/trained_notint/` (ran) |
| Same networks: path-held-out decoding | 0.504 | 6 | same |
| Untrained network (step 0), cue at test: block decoding | 0.524 (0.501 without cue) | 6 | `L6/l6b/step0/` (existing; not in `Report/data`) |
| Change in hidden state from the cue, relative to mean activity, trained without cue | 1.04% | 6 | `tint_decomp.csv` (ran) |
| Same, trained on the cue | 1.06% (MW p = 0.59) | 6 | same |
| Change in room A states; in corridor states | 0.00000; 0.00003 (room B 0.0027) | 12 | same |

The 2 x 2 is now complete. Block decoding: train 0 / test 0 = 0.504; train 0 / test cue = 0.537; train cue / test 0 = 0.504;
train cue / test cue = 0.538. The test cue carries the whole effect. "Input-driven, not learned from the cue" holds.

### 3(b) Ranked concerns

**B1. Weakens "room decoding rises with the trained cue". The sweep cannot separate the trained cue from the test cue, and
every fixed-test-cue comparison shows no effect of training.**

- In `cue_sweep_replicate.csv` the test tint is the nominal float tint (0, 0.45, 0.90, 1.35, 1.80, 2.25, 2.70, 3.15 in units
  of 1/255) and the trained tint is its rounding (0, 0, 1, 1, 2, 2, 3, 3). Their correlation is 0.976 (n = 48).
- Spearman against the test tint is 0.910, against the trained cue 0.893. Partial rank correlation of block decoding with
  the trained cue given the test tint is 0.06; with the test tint given the trained cue it is 0.39.
- OLS on both: trained tint +0.0055 per 1/255 (se 0.0081); test tint +0.0180 (se 0.0088).
- Within a fixed trained cue, the higher test tint decodes better: +0.0081, 16 of 24 pairs, Wilcoxon p = 0.016.
- Does the trend survive within a fixed test tint? The sweep file cannot answer; each test tint has one trained tint. The
  two fixed-test-tint comparisons that exist both return no effect of the trained cue: test 2/255 (0.537 against 0.538) and
  test 0 (0.504 against 0.504, my run).
- The manuscript's next sentence says the signal is the cue. The first sentence should not credit the trained cue.
- Settling observation, not run: test the no-cue networks at 1/255 and 3/255 (12 runs of `l6_diagnostics.py`, about
  5 minutes) to complete the dose-response at fixed training.

**B2. Weakens "of the rate-based kind" and "shows the signature the prediction asked for". The change is a 1% perturbation
that is half gain-like and mostly tied to position and heading. It is not a room-wide rate code.**

Direct measurement (`tint_decomp.csv`, 12 networks, 7,300 to 8,300 room-B states each, same paths with and without tint):

| Property of the cue-induced change | Value (trained without cue / trained on cue) |
|---|---|
| Field-shape correlation, with against without cue (median unit) | 0.99999 / 0.99998 |
| Median unit rate change, abs(log ratio) | 0.0064 / 0.0065 |
| Spread of the per-unit gain (sd of log ratio) | 0.0137 / 0.0151 (MW p = 0.31) |
| Share of the change explained by a per-unit gain | 0.583 / 0.580 |
| Share explained by a constant per-unit offset | 0.285 / 0.281 |
| Share explained by local cell and heading (144 conditions) | 0.794 / 0.789 |
| Units whose change has one sign in >= 90% of cells | 0.42 / 0.43 |

- For the name: fields do not move, and 58% of the change scales with each unit's own activity. In format it is a rate change.
- Against the name: (i) the gain sd is 0.014, seven times below the manuscript's "weak" synthetic rate code (0.1);
  (ii) it is identical in networks that never saw the cue; (iii) it ends when the agent leaves the room; (iv) it does not
  generalise across positions.
- Point (iv) in numbers: (block - 0.5) / (path - 0.5) is 0.17 in the networks (0.537 and 0.720). A synthetic gain code
  matched on the path decoder (gain sd 0.05: path 0.714) gives block 0.605, ratio 0.49 (`synth_calib.csv`, n = 2 seeds).
  The synthetic noise model is arbitrary, so this comparison is indicative. The decomposition above is the direct evidence.
- "The signature the prediction asked for": the prediction asked for a rate signal that the network forms and that departs
  before position does. No position-based measure is reported, and repetition cannot detect a change of this size (field
  correlation 0.99998). The paragraph later concedes that the test "does not decide the rate-leads-position prediction".
  The two sentences conflict.
- Block decoding alone cannot name the format: a pure additive offset gives the same decoder pattern (offset sd 0.005:
  path 0.596, block 0.547; `synth_calib.csv`).

**B3. Weakens the quoted support for "not learned". p = 0.44 at n = 12 and 6 has little power; other evidence carries the claim.**

- The exact Mann-Whitney test at these sizes reaches 80% power at a shift of 1.62 pooled sd = 0.018 in block decoding
  (simulation, 4,000 draws per point). The whole cue effect is 0.033. The test could detect a learned part only if it were
  55% of the effect or more.
- Interval for trained minus pass-through, block decoding: +0.002, Welch 95% CI -0.014 to +0.017. Learned share: point 5%,
  upper bound 51%.
- The path-held-out decoder is tighter: +0.013 (CI -0.004 to +0.030; paired by seed 5 of 6 positive, p = 0.094). Learned
  share: point 6%, upper bound 14%. This also hints at a learned part of about 0.013; do not call it zero.
- The n = 12 group is 6 seeds x 2 stores. Same-seed correlation is 0.39 for block decoding and 0.92 for rate asymmetry.
  A paired-by-seed analysis (n = 6) is the honest unit.
- "Not learned" needs one qualifier. Training on any data raises the pass-through: untrained networks read 0.524 (block)
  and 0.528 (path) at the same test cue, trained networks 0.537 and 0.720. The network does not learn the cue; training
  does sharpen the view code that carries it.

**B4. Weakens the comparison with Spiers et al. There is no common unit, and the animal condition is different.**

- The manuscript gives no animal effect size. Spiers et al. do report some (section 5): peak compartment against other
  compartments, Cohen's d 0.55 to 0.79; 13 of 68 cells kept their peak-rate pattern against 3 expected by chance.
- The model number is a decoder accuracy (0.537) or, from my measurement, a median rate change of 0.6% and a gain sd of
  0.014. Neither is in Spiers' units. "Slight" in animals and "weak" in the model are not shown to be the same order.
- The synthetic 0.749 does not bridge the gap. It calibrates the readout on one arbitrary noise model. It says the network
  signal (0.54 to 0.57) is weaker than a 10% gain code under that model, and nothing about animals.
- Spiers' compartments were visually identical. The model shows no room signal in that condition (0.497, 0.504), and none
  after training on a cue once the cue is removed (0.504). The table verdict "partly, input-driven" over-claims; the model
  does not reproduce the animal result in the animal's condition.
- Settling observation, not run: apply Spiers' neighbourhood analysis to the model (peak-rate room against the other
  room, with a split-half control for the selection of the peak), with and without the cue, and report Cohen's d.

**B5. Weakens "That readout cannot see a weak rate code". True for the unmatched readout; the matched readout in the same
CSV does see it, and it shows almost nothing in the networks.**

- `synthetic_room_readouts.csv`: occupancy-matched asymmetry is 0.0295 (weak rate code, range 0.0294 to 0.0296) against
  0.0109 (fold, range 0.0101 to 0.0115). It also separates gain sd 0.05 (0.0184; `synth_calib.csv`).
- In the networks it reads 0.0074 (no cue), 0.0084 (pass-through) and 0.0088 (trained on cue). Paired by seed, 2/255 minus
  no cue: +0.0014, 4 of 6 positive, p = 0.31. Pooled over all 30 network pairs in `context_arms.csv`: +0.0012, 21 of 30,
  p = 0.006.
- So the null on rate asymmetry is not only an insensitive readout. A readout that detects gain sd 0.05 puts the networks
  far below it, in agreement with the direct estimate of 0.014.

**B6. Cosmetic.**

- The SI under-reports one variant: hidden-state drive with additive entry raises the matched asymmetry at 2/255 (0.0124
  against 0.0088 for the control, p = 0.0043).
- The step-0 control that supports "input-driven" is on cpu-angad only (`L6/l6b/step0/`), not in `Report/data`.
- Synthetic readouts use n = 3 codes; ranges are given in the CSV and not in the text.

### 3(c) Over- and under-claims, quoted

Over-claims:

1. "room decoding rises with the trained cue from 0.507 to 0.573" (B1). The driver is the test cue.
2. "shows the signature the prediction asked for, weakly" (B2). The prediction concerned a rate signal formed by the network.
3. "The model shows Spiers' combination of repetition with a slight rate-based discrimination only in this weak,
   input-driven form" and "a weak cue adds a room signal of the rate-based kind" (B2, B4). Half gain-like, 1% in size,
   position- and heading-specific, absent without the cue.
4. Table verdict "partly, input-driven" (B4).
5. "That readout cannot see a weak rate code" (B5), as a full explanation of the flat asymmetry.

Under-claims:

1. "Almost all of this signal is the cue reaching the hidden state" rests in the text on p = 0.44. The 2 x 2, the identical
   1% response in both groups, the zero persistence and the step-0 control support it more strongly than the text shows.
2. "In this architecture the reconciliation with Spiers' partial fold cannot come from a steady-state residual" is supported
   and can stay.

### 3(d) Strongest wording the evidence supports

Numbers from `tint_decomp.csv` and `trained_notint/` are from reviewer runs. Commit scripts and CSVs before use.

> With that decoder, a replicate sweep ($12$ networks per trained cue level) shows a weak room signal that grows with the
> cue while repetition stays at $0.997$: room decoding rises from $0.507$ to $0.573$ (Spearman $\rho = 0.89$, $n = 48$).
> The sweep cannot say which cue drives the rise, because the trained and the test cue rise together ($r = 0.98$). Three
> controls show that it is the cue present at test. Networks trained with no cue and tested with the cue at $2/255$ decode
> the room as well as networks trained on it ($0.537$ against $0.538$, $n = 12$ and $6$; difference $0.002$, 95\% interval
> $-0.014$ to $0.017$). Networks trained on the cue and tested without it decode at chance ($0.504$, $n = 6$). The cue
> changes the hidden state by the same $1.0\%$ of mean activity in both groups, and the change ends when the agent leaves
> the room. A decoder that holds out paths but not cells bounds any learned component at $14\%$ of the cue effect ($0.732$
> against $0.720$, $p = 0.067$). The change leaves field shapes intact, and $58\%$ of it scales with each unit's activity,
> but it corresponds to a gain standard deviation of $0.014$ across units and it depends on position and heading, so a
> decoder trained in one set of cells transfers weakly to another ($0.537$, against $0.720$ within cells). We do not count
> this as the rate-based discrimination of Spiers et al., whose compartments were visually identical: without a cue the
> model shows none ($0.504$), and with a cue it shows the cue.

Suggested table verdict: "not reproduced; a cue passes through".

### 3(e) Numbers I could not reproduce

- None of the quoted values failed.
- Not checked (outside the data files named in the brief): "8,008 context parameters"; "time constant of 20 steps";
  "A first version ... gave the same result" (the server file `L6/prediction_verdicts.csv` shows gated block decoding of
  0.520, 0.527 and 0.545, which agrees in direction).
- p = 0.19 for repetition is 0.195 before rounding.

---

## 4. What would change these verdicts

- A1: a copy readout that returns different values for different replay content on a folded synthetic code. None exists
  in the repository.
- A2: a second one-bit, non-invariant encoding that lands on parity, and a three-class encoding that lands between one and
  two bits. Then "follows the amount of heading information" becomes a tested relation.
- B2: a decomposition in which the gain share is near 1 and the change generalises across cells (block close to path).
- B4: a Cohen's d from Spiers' own analysis on the model that falls in 0.55 to 0.79 with no cue present.

## 5. Provenance of the Spiers numbers (literature check)

Source: Spiers HJ, Hayman RM, Jovalekic A, Marozzi E, Jeffery KJ. "Place field repetition and purely local remapping in a
multicompartment environment." Cerebral Cortex 2015. PMID 23945240, PMCID PMC4400414, doi 10.1093/cercor/bht198.

- Abstract, fetched from `https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1093/cercor/bht198&resultType=core&format=json`:
  "unlike studies in which rats foraged in 2 compartments, place fields showed a high degree of spatial repetition with a
  slight degree of rate-based discrimination." The abstract frames the question as "environments containing multiple
  visually identical compartments".
- Full text, fetched from `https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4400414/fullTextXML`, two independent reads
  that agree: "significant differences in rate when the peak compartment was compared with compartments at a distance of
  1 (P < 0.05, Cohen's d for first day = 0.64, Cohen's d for last day = 0.55)", "2 (... 0.77 ... 0.76), or 3 compartments
  from the peak (... 0.79 ... 0.63)"; "A 2-factor ... ANOVA revealed a main effect of compartment distance
  [F2,64 = 15.1, P < 0.001]"; "Of the 68 cells ... 13 had the same peak rate pattern ... significantly higher (P < 0.001)
  than the 3 matches predicted by chance"; Discussion: "the effects are mild in degree compared with previous studies".
- Status: the fetch tool extracts text through a small model. The two reads agree, but confirm each quote against the PDF
  before any of these numbers enters the manuscript. The quotes with ellipses are not continuous text.

## 6. Code for the local recomputations

The tables in 2(a) and 3(a) and the statistics in B1 and B3 come from this code, run from `project5_symmetry/`. The other
local statistics (pairwise tests, within-pair differences, the power curve) use the same calls on the same columns.

```python
import numpy as np, pandas as pd
from scipy import stats
D = "Report/data/"
mw = lambda a, b: stats.mannwhitneyu(a, b, alternative="two-sided", method="exact")
# A: coverage ratios and the matched pair, per horizon
for k in (0, 1, 3, 5):
    d = pd.read_csv(f"{D}replay_k{k}.csv"); d["raw"] = d.off_cov / d.wake_cov; d["dom"] = d.dom_cov / d.wake_cov
    g = d.groupby("hd_mode")[["raw", "dom"]].mean().round(3)
    p, a = d[d.hd_mode == "parity"], d[d.hd_mode == "axis"]
    print(k, g.loc[["full", "parity", "axis", "const"]].values.tolist(), mw(p.dom, a.dom).pvalue, mw(p.raw, a.raw).pvalue)
# B1: trained cue against test cue (tints in units of 1/255)
t = pd.read_csv(f"{D}cue_sweep_replicate.csv").query("arm == 'translation' and lesion == 0").copy()
t["test"] = t.d_nominal * 0.05 / np.sqrt(147) * 255; t["train"] = np.round(t.test)
rk = stats.rankdata
def res(y, x):
    X = np.column_stack([np.ones(len(x)), x]); return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
b, tr, te = rk(t.block_logit), rk(t.d_eff), rk(t.test)
print(np.corrcoef(t.train, t.test)[0, 1], np.corrcoef(res(b, te), res(tr, te))[0, 1], np.corrcoef(res(b, tr), res(te, tr))[0, 1])
X = np.column_stack([np.ones(len(t)), t.train, t.test]); beta = np.linalg.lstsq(X, t.block_logit.values, rcond=None)[0]
s2 = ((t.block_logit.values - X @ beta) ** 2).sum() / (len(t) - 3); print(beta, np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X))))
# B3: pass-through against trained on cue; Welch interval; learned share of the cue effect
p = pd.read_csv(f"{D}cue_passthrough.csv"); c = pd.read_csv(f"{D}context_arms.csv").query("arm_cell == 'j6_control'")
t2, t0 = c[c.level == "t2"], c[c.level == "t0"]
for m in ("block_logit", "path_logit"):
    x, y = t2[m].values, p[m].values; d_ = x.mean() - y.mean(); vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1)); h = stats.t.ppf(0.975, df) * np.sqrt(vx + vy)
    eff = y.mean() - t0[m].mean(); print(m, mw(y, x).pvalue, d_, d_ - h, d_ + h, eff, d_ / eff, (d_ + h) / eff)
# power of the exact test at n = 12 and 6: normal samples, shift in units of the pooled sd, 4,000 draws per shift
```
