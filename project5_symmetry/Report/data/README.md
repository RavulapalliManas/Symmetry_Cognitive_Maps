# Result CSVs behind the paper

These tables preserve the saved symmetry results. The [number map](../../NUMBER_MAP.md)
lists the data and calculations behind the current preprint's central claims. The
[retention study](../../../project7_retention/README.md) holds the position-balanced
reanalysis and the oracle calibration tables. Some analyses used archived checkpoints
or path banks in addition to these tables.

- `phase_full_n10.csv` -- orbit-phase decoding, n=10 (s1/s2), n=8 (s4). Table 2, abstract.
- `phase_groupB.csv`, `phase_horizon_k{0,1,3}.csv` -- horizon sweep (k=0..5).
- `compartments.csv` -- in-silico Grieves (2-room), n=8 per arrangement.
- `compartments4.csv` -- full Spiers four-in-a-row: 4 translation-related identical rooms fold
  completely (room decode 0.26 vs chance 0.25, repetition 0.99, within-room R2=0.96, n=8).
- `field_stats.csv` -- place-field counts + rate-map symmetry index. AUTHORITATIVE for field
  COUNTS (s1/full mean 1.78, the value the paper cites); `cell_properties.csv` computes n_fields
  by a different method (1.75) and is not the source for the reported count.
- `field_area_horizon.csv` -- mean place-field AREA vs prediction horizon k (`analysis/field_area_horizon.py`,
  full encoding, C2): 33.8/40.7/42.1/39.7 at k=0/1/3/5 (step at k=1, then plateau). Regenerated
  2026-07-15; the "switch not dial" claim. Same field-area method as field_stats.py.
- `corridor_dwell.csv` -- room decode conditioned on steps-since-room-entry, BOTH arrangements
  (`analysis/corridor_dwell.py`): translation decays 0.56->0.51, rotation rises 0.71->0.99 --
  opposite dwell signatures, the confound control showing corridor memory does not explain the
  rotation result. Regenerated 2026-07-15 from fresh trajectories (compartment data absent from the
  backup drive; statistically equivalent, not bit-identical).
- `map_quality_group{A,B}.csv` -- sRSA and cross-seed correlation.
- `replay_k{0,1,3,5}.csv` -- offline replay coverage vs wake/shuffle.
- `sequenceness.csv` -- replay sequenceness with time-shift and cell-shuffle nulls.
- `tda_topology.csv` -- topology-before-geometry (null result; see Limitations).
- `speed_*.csv`, `spectral_*.csv` -- initialization study.
  **Estimator correction, 1 November 2026:** the historical `init_speed.py` smoother used
  zero padding, which can create false boundary crossings and alter final-loss estimates.
  The implementation is corrected and tested. These historical CSVs remain unchanged;
  learning-speed rankings require a raw-log recount before reuse. Raw recurrent spectra
  alone do not establish driven stability. The separate new flat-arena pilot uses direct
  validation AUC and fixed sustained criteria; see results register 10.16.
- `rate_maps.npz` -- top-40 units by spatial information, 8 conditions. Source sweep j1_main, seed 20; date 2026-10-04.
  Command: `analysis/rate_maps.py --runs ~/symm/runs_l40s/j1_main --data-root ~/symm/data/symmetry --conds s1/full s1/axis
  s2/full s2/parity s2/axis s2/const s4/full s4/const --seed 20 --top 40 --out ~/symm/results/rate_maps_v8_top40.npz` (server copy).

- `phase_s4_c4.csv` -- C4 four-way phase decoding in the s4 arena (Table 3; n=4, 16 networks).
- `phase_nonlinear.csv` -- nonlinear phase-decoding control (linear/kNN/MLP, C2 arena).
- `phase_learned_c2.csv` -- LEARNED (angular-velocity) compass: folds C2 (0.531) and C4 (0.525)
  arenas, decodes C1 (0.969); the fold arises from an unanchored path-integrated compass, no
  imposed encoding. Retires the oracle-HD limitation.
- `manifold_robustness.csv` -- fold ratio in the full hidden space and under PCA, Isomap and
  t-SNE, showing the fold (ratio < 1 for axis/C2, > 1 otherwise) is not a PCA artefact.
- `remapping.csv` -- population-vector correlation between symmetry-related positions
  (Leutgeb-style remapping metric): ~0.98 under the invariant encodings (failure to remap /
  folded), ~0.25-0.29 under `full`. The matched contrast survives: s2 axis 0.98 vs parity 0.58.
- `cell_types.csv` -- per-network cell-type composition (place / border fraction, Skaggs info,
  fields per place cell rising with the fold). The HD-tuning column reflects the supplied
  encoding, not emergent tuning, and is not used as a claim.
- `prospective.csv` -- prospective-firing control across prediction horizons; a NULL (delta*=0),
  reported as such -- the place fields track current position, not a future one.
- `topology_robustness.csv` -- Betti-1 estimate under PCA-6/PCA-20/Isomap/spectral embeddings,
  testing whether the topology-before-geometry null is a linear-reduction artefact.
- `diffusion_maps.csv` -- diffusion-map geometry: topology loop scores + intrinsic dimension, and
  the C2 fold ratio in diffusion distance (axis 0.22 vs full 3.79). Figure: figS_diffusion.pdf.
- `hockeimer_field_di.csv`, `hockeimer_summary.csv` -- exploratory directional-tuning analysis in Hockeimer et al. (2023) CA1 city-block data (JHU doi:10.7281/T15HMQD4, external).
  Repeating fields in same-orientation (translation-related) alleys share directional preference
  (pair r=+0.23, shuffle p=0.007; mixed-model ICC=0.31, 5 rats). The matched-directionality control accounts for the observed correlation.
  Regenerate with analysis/hockeimer_reanalysis.py from the downloaded dataset.
- `isotypic_symmetry.csv` -- C4 isotypic spectrum (P0..P3, RA, odd) for the clean 17-network
  full-HD sweep; RA vs odd s1-vs-s2 separation ("Two natural readouts fail").
- `isotypic_hd.csv` -- same spectrum for the 112 HD-invariance networks; the confounded
  odd(parity) - odd(axis) drop per arena. Both from `../../analysis/run_spectrum.py`; the
  reported p-values are two-sided Mann--Whitney U on the `RA`/`odd` columns.

- `exp0_learned_phase_v2.csv`, `exp0_axisconst_phase_v2.csv` -- Experiment 0 (within-episode
  symmetry breaking): does the network maintain a coherent internal orbit-frame within a single
  episode, even though absolute phase is at chance across episodes? Target is z(t) = orbit
  phase at t XOR orbit phase at episode start (a per-episode-relative, not absolute, label);
  decoded with GroupKFold-by-episode logistic regression, `class_weight='balanced'`, reported
  as BALANCED accuracy (chance = 0.5 regardless of z's base rate). An earlier version of this
  script reported raw accuracy and was invalidated: P(z=1) rises from ~0.08 near episode start
  to ~0.46 by 100+ steps purely from position continuity under a random walk (independent of
  the hidden state), so a majority-class-only classifier scored ~0.93 at t=0-10 using zero real
  information -- caught by comparing against the majority-class baseline, now reported alongside
  every number in these files. Corrected result, n=10 seeds each of learned/axis/const, C2
  arena: within-episode balanced accuracy is nominally above chance (Wilcoxon signed-rank vs
  0.5, exact two-sided, uncorrected) at every dwell bin for all three encodings, decaying from
  ~0.66-0.74 near episode start toward the across-episode baseline (~0.52-0.53) by ~100+ steps.
  The effect at the longest bin (100+ steps) is far weaker for `learned` (p=0.049, right
  at the edge) than for axis/const (p<=0.0098), so `learned`'s decay reaches the boundary
  of detectability while axis/const remain more robustly above chance there -- but none actually
  drops to non-significance. Decodable-but-drifting (outcome c) throughout, not the clean
  spontaneous-break (a) or instantaneous-fold (b) alternatives. From
  `../../analysis/run_within_episode_phase.py`.

- `weakbreak_snr.csv` -- referee item 1, graded-cue SNR sweep (translation compartment maze,
  fixed pixel noise sigma=0.05, room-B tint eps swept over 8 values spanning single-step
  d'=eps*sqrt(N)/sigma in {0..3}, n=8 seeds/point, from the rebuilt float-precision cue
  mechanism in `environments/arena.py`/`generate_trajectories.py` and the noise injection in
  `experiments/run_multi.py`). Fixes the old amplitude-only sweep, which was a step function in
  the Eq. 1 bound (every prior amplitude sat at the ceiling). room_gen and room_seen both rise
  smoothly and monotonically with d' (Spearman rho=0.92 / 0.99, n=64, p<1e-25; d'=0 vs d'=3
  exact two-sided Mann-Whitney U p=0.000155, n=8 v 8), confirming the sigmoid design works.
  BUT the predicted Spiers-signature ordering (rate discrimination departing at lower d' than
  position, repetition surviving) was NOT observed as designed: field-shape repetition stays
  at ceiling throughout (~0.997, p=0.88 d'=0 vs d'=3, rho=0.17 n.s.) and the rate-asymmetry
  readout (median relative firing-rate difference between rooms, top-100-variance units, no
  position matching) is flat across the whole sweep (p=0.88, rho=0.02 n.s.) -- no evidence this
  measure picks up a rate-based signal at all, let alone one that leads position. Room
  decodability stays well below even the conservative single-observation Bayes ceiling at every
  d' (e.g. d'=3: room_gen=0.59 vs acc_max(T=1)=0.93), consistent with "information present, not
  fully recruited." Honest negative on the specific rate-leads-position prediction, as
  pre-registered; reconciliation with Spiers' partial fold has to come from the residual (the
  d'=0 room_gen=0.510, itself significantly above chance, Wilcoxon p=0.023, n=8) rather than
  from a graded rate/position dissociation in this architecture. From
  `../../analysis/run_weakbreak_snr.py`.

- `isomap_manifold.csv` -- Tier-2 item 7, "the manifold IS the quotient." A genuine Isomap
  embedding (n_neighbors=150, n_components=2, cosine metric, Levenstein et al.'s parameters),
  not PCA -- complements the existing `fig:manifold` panel (PCA, single rotational C2 arena,
  axis vs full), whose "Isomap/t-SNE" claim is numeric only (`manifold_robustness.csv`), not a
  displayed embedding. Here: compartment maze, translation vs rotation, matched at k=3 (the
  Theorem predicts translation folds, rotation lifts). New diagnostic: matched_cell_dist_norm
  -- for every local cell present in both rooms, the distance between room A's and room B's
  per-cell centroid IN THE EMBEDDING, normalised by the embedding's spread. n=8 seeds/condition:
  translation 0.133 +- 0.015 sd, rotation 1.308 +- 0.157 sd (exact two-sided Mann-Whitney U
  p=0.000155) -- room B's copy of a cell lands almost on top of room A's under translation and
  nearly 10x further away under rotation. Figure: `fig_isomap_manifold.pdf`
  (biorxiv/figures), one representative seed per condition, coloured by room identity. From
  `../../analysis/run_isomap_manifold.py`. Checkpoints: horizon_k3 (referee item 2's sweep);
  trajectory data regenerated locally (deterministic, seed-reproducible) after the training pod
  was lost -- nothing scientifically depends on the pod's survival. `isomap_manifold_3d.csv`
  repeats the same matched-cell-distance check at n_components=3 instead of 2 (same n_neighbors,
  cosine metric): translation 0.172 +- 0.019 sd, rotation 1.720 +- 0.221 sd (n=8, exact
  two-sided Mann-Whitney U p=0.000155) -- the separation holds, if anything slightly larger, so
  the 2D panel is not hiding structure that only resolves in higher dimensions.

- `horizon_sweep_compartment.csv` -- referee item 2, horizon sweep on the compartment maze
  (translation, k in {0,1,3}; k=5 training was interrupted when the GPU pod was lost mid-run,
  k=10 never started -- PARTIAL sweep, 3 of 5 planned points). n=8 seeds/k, room decode
  conditioned on steps-since-room-entry (`analysis/run_compartments_horizon.py`), steady-state
  (>10 steps) reported as primary per the existing Methods convention. Steady-state room_gen:
  k=0 0.508+-0.014 (Wilcoxon vs chance p=0.25, n=8), k=1 0.502+-0.011 (p=1.00), k=3 0.510+-0.010
  (p=0.055) -- none individually significant, and NO rise with k across the three points tested
  (Spearman rho=+0.07, p=0.73, n=24 seed-level points). Repetition stays near ceiling throughout
  (0.98-0.99). Supports "the fold is architecture-robust to horizon choice" over "the residual
  is horizon-limited" for k=0..3, but this is NOT yet the full story: k=5 and k=10 (the larger
  horizons, where an objective would have the most reason to recruit a weak corridor cue) are
  still missing, so a late-emerging horizon dependence at higher k cannot be ruled out from this
  data alone.

- `isomap_manifold_k01.csv` -- same matched-cell-distance check as `isomap_manifold.csv`, at
  k=0 and k=1 instead of k=3, n=8 seeds/condition. k=0 (autoencoder control, no rollout):
  translation 0.201+-0.015, rotation 0.213+-0.027, Mann-Whitney p=0.23 (NOT significant) -- the
  geometric fold is itself prediction-dependent: with nothing to predict, translation and
  rotation are not geometrically distinguishable. k=1: translation 0.188+-0.013, rotation
  0.263+-0.043, p=0.000155 (floor) -- already separated with one step of rollout, growing much
  larger by k=3 (0.13 vs 1.31, see isomap_manifold.csv). Independent, decoder-free confirmation
  of "the fold requires prediction," in Report/elife/supplementary.tex Fig. S12's section.

Numbers not backed by a CSV here are deterministic arena enumerations (the Eq. bound's
distinguishable/predicted columns, the 6.6% and 1228/1296 counts, the ODI values) or are
figure-derived (manifold fold ratios, gridness); all are reproducible from the analysis scripts.

- `isometry_quotient.csv` -- IS THE NEURAL MANIFOLD A MAP OF X, OR OF X/G? Kruskal stress-1 (optimal
  scale) of neural geodesic distances (Isomap on position-conditioned means) against three candidate
  metrics: the arena metric d_X, and the quotient metrics d_{X/G}(x,y) = min_g ||x - g.y|| for G = C2
  and C4. 112 networks (3 arenas x 4 encodings x 10 seeds; 8 for s4).
  Headline: the HD encoding determines WHICH SPACE the manifold is a metric map of. By argmin stress,
  110/112 networks: `full` and `parity` -> X; `axis` -> X/C2; `const` -> X/C4. In the C2 arena the
  folded (`axis`) code fits X/C2 at stress 0.190 against 0.468 for the arena itself, the mirror image
  of `full`, which fits X at 0.097 against 0.485 for the quotient.
  Controls: `stress_sham` uses a SHAM order-2 group (translation by half the arena) with the same
  "min over images" compression as C2 but which is not a symmetry of any arena. This is essential,
  because d_{X/G} <= d_X pointwise, so ANY group shrinks long distances and a compressed code would
  prefer a quotient metric for trivial reasons. It does not: s2/axis prefers the true C2 over the
  sham by 0.343. `stress_shuffled` is a position-shuffled ceiling (~0.56).
  `fold_cos_c2/c4` is a metric-free check: median cosine between H(x) and H(g.x). s2/axis = 0.990
  (the orbit is one point) vs s2/parity = 0.741 (same one bit, opposite invariance; U=100, p=9.1e-5).
  NOTE the s4/`axis` row is marginal (X/C2 0.364 vs X/C4 0.347) -- C4 compresses more than C2 and has
  no sham control, so that row should not be over-read.

- `cell_properties.csv` -- single-cell properties across arena symmetry (C1/C2/C4) x HD encoding,
  112 networks. Skaggs spatial information, sparsity, selectivity, field count, field area,
  coherence, place-cell fraction, and a variance decomposition into EV_pos / EV_hd / EV_add (best
  additive model f(x)+g(h)) / EV_conj (full conjunctive f(x,h)), with `mixed` = EV_conj - EV_add,
  i.e. NONLINEAR MIXED SELECTIVITY: the variance position and heading explain jointly but neither
  explains additively.

  HEADLINE. Ablating the compass does two SEPARABLE things, and only one of them is the fold.
  Decomposing the full->const effect into a part present in C1 (no symmetry, so nothing can fold =
  degradation) and the extra part in C2 (the interaction = folding):

      metric          C1 full->const   C2 full->const   FOLD (C2-C1)   p
      spatial_info        -0.329           -0.305          +0.024      0.011
      sparsity            +0.093           +0.088          -0.006      0.98
      selectivity         -0.362           -0.255          +0.107      0.21
      field_area          +7.17            +8.09           +0.92       0.26
      coherence           -0.330           -0.416          -0.086      1.0
      mixed               +0.089           +0.097          +0.008      1.2e-4
      n_fields            +0.584           +0.940          +0.356      9.1e-5   <-- the fold

  FIELD COUNT carries BY FAR the largest symmetry-specific component (0.61 of the degradation
  effect, i.e. the fold adds 61% on top of what the ablation does where nothing can fold). With
  bootstrap CIs over networks, coherence carries a smaller real one (-0.26: a folded map is less
  locally coherent, since a cell now fires in two places), and spatial information (+0.07),
  sparsity (-0.06) and mixed selectivity (+0.09) have small but detectable components. Field area
  and selectivity are not distinguishable from zero. So the bulk of what ablating the compass does
  to a place cell -- less spatial information, higher sparsity, bigger fields, worse coherence --
  happens just as much in the C1 arena, where there is no symmetry to collapse onto. That part is
  information loss, not folding.
  Consequence for reading the animal data: an HD lesion that lowers spatial information and raises
  sparsity (Harland et al. 2017 report exactly this) is showing degradation; only REPETITION
  diagnoses the quotient. This is also why Calton et al. (2003), recording in a cue-controlled
  cylinder where the symmetry is broken, find no change in field number (1.29 -> 1.53, n.s.) --
  there is nothing to fold onto.

  MIXED SELECTIVITY. The units are strongly conjunctive for position-by-direction (90-97% of units
  have mixed > 0.05), and ablating the compass makes them MORE so (0.225 -> 0.332 from full to
  const), while pure directional tuning collapses (EV_hd 0.109 -> 0.003). Removing head direction
  from the ACTION stream does not remove heading from the code: heading then enters only through
  the egocentric view, which binds it to position. This bears directly on the CA1 limitation, where
  a conjunctive place-by-direction code is the alternative we cannot separate from folding.

- `bvc_tuning.csv` -- DOES THE NETWORK LEARN BOUNDARY-VECTOR CELLS? Referee-proofing: Uria et al.
  (2020) showed a purely predictive RNN grows BVCs, so the charge is "your derivation is the BVC
  model of repetition (Grieves, Duvelle & Dudchenko 2018) with extra steps." Every unit's rate map
  is fitted to the best single idealised BVC (Gaussian over distance to the wall at a given
  ALLOCENTRIC bearing; 4 directions x 13 distances x 5 widths) and, for comparison, to the best
  single Gaussian place field (same functional family, same number of free parameters).
  ANSWER: yes, and it helps us. The network grows BVC-like units -- 41.6% of units in C1 under
  `full` are better fitted by a BVC than by any place field, 61.2% in C4. But BVC tuning REQUIRES
  the compass: ablating it drops that to 14.0% (C1) and 0.8% (C4). A BVC's bearing is allocentric
  and undefined without a heading signal.
  DECISIVE: `axis` and `parity` carry the same one bit and support comparable boundary populations
  (C2: 29.2% vs 22.1% BVC-like; parity is if anything the better boundary fit, mean r 0.482 vs
  0.449), yet only `axis` folds (orbit phase 0.552 vs 0.955). Same boundary code, opposite maps.
  No BVC model can produce that, because it has no representation of WHICH bit the compass carries.
  Boundary cells are downstream of the compass, not upstream of the fold.

- `manifold_fold_ratio.csv`, `manifold_coords.csv` -- the geometry figure, which was an ORPHAN.
  `manifold_s2.png` backed a MAIN-TEXT figure and no script in the repo produced it, and it was a
  raster PNG in an otherwise-vector paper. `analysis/export_manifold.py` regenerates it from the
  checkpoints. Fold ratio = d(x, R^2 x) / d(x, neighbour) in the FULL hidden space, so it is not a
  projection artefact; below 1 means orbit partners sit closer than spatial neighbours, i.e. the
  code folded. n = 10 networks per condition (the old figure was a single representative network):
  axis/C2 = 0.457 +/- 0.004 (FOLDED), axis/C1 = 1.872, parity/C2 = 2.083, full/C2 = 2.675.
  The ordering and the sub-1 result for axis/C2 reproduce; the exact values differ from the old
  n=1 figure, whose numbers cannot be checked because it had no generating script.

- `anisotropic_decoding.csv` -- SPIERS' MEASURE: the fold, converted into a cost. Every other
  measure in this paper describes the code; this one describes what the code COSTS an animal that
  has to use it, which is the currency an experimentalist reads in.
  Spiers et al. (2015) decoded position from CA1 in four identical compartments and found the error
  was strongly ANISOTROPIC -- large along the axis on which the compartments repeat, small across
  it -- and that collapsing the compartments onto one frame removed it. Our two-compartment maze has
  the same geometry (room B is room A shifted 13 rows in the same columns), so the repetition axis
  is the row axis. We decode the occupied cell with a classifier (Spiers used maximum-correlation
  template matching; both COMMIT to a cell, which a regression would not -- a regression hedges
  between the rooms and lands in the corridor, whereas a folded code puts the animal CONFIDENTLY in
  the wrong room), and split the error into the two components. n = 8 networks per mode.

      mode          along   across   collapsed   wrong room
      translation    5.99     0.00       -0.00        46%     <- folded
      rotation       0.04     0.00       -0.00         0%

  The folded network's error is ENTIRELY "wrong room, right place within it": 46% of states decode
  to the wrong room, and 0.46 x the 13-row room offset = 6.0, which is the 5.99 observed. Collapsing
  the rooms removes the error completely. Translation vs rotation: U=64, p=4.7e-4 (n=8 v 8).

  COMPARE TO SPIERS WITH CARE. Their reported errors are in "bins", but the bin size is NOT the
  3.3 cm their Methods state for the correlation analysis -- at 3.3 cm their errors would be worse
  than chance, which no working decoder produces; it is ~1 cm. So compare the ANISOTROPY and the
  collapse, not the absolute numbers. Their strongest control is the bin-SWAP: scrambling compartment
  identity cost their decoder nothing (19.84 vs 20.18), i.e. there was no compartment information
  there to begin with. Our 46%-wrong-room (chance = 50%) is the same statement.

- `srsa_reference.csv` -- A1, the sRSA reference scale (2026-10-02; `analysis/srsa_reference.py`,
  self-test 6/6; run on cpu-angad). 135 rows: arenas s1/s2/s4 x codes x 5 seeds, fresh trajectories
  from the project's generator and policy, srsa() on 5,000 subsampled timepoints as in
  `run_map_quality.py`. Ideal place code (500 Gaussian fields, sigma 2.4 cells) 0.998; shuffled
  positions 0.000; raw views 0.239-0.252; untrained pRNN_th 0.242-0.258; ideal code folded onto
  X/C2 0.327, onto X/C4 0.095. With full heading, training closes 59% (C1), 44% (C2), 40% (C4) of
  the gap between the untrained network and the ideal code (trained values: map_quality_groupB.csv).

- `e1_mirror_untrained.csv` -- E1 on UNTRAINED pRNN_th (2026-10-02; `analysis/e1_mirror_test.py`;
  cpu-angad). s2 arena, 100 trajectories plus their re-rendered half-turn mirrors, 3 seeds x
  {axis, const, full}. axis/const: mirrored inputs identical and hidden states identical (max
  difference 0), yet the paper's orbit-held-out phase decoder reads 0.571 / 0.566 (range
  0.550-0.584); holding out trajectories AND orbits (block scheme) gives 0.494 / 0.495; mirror-
  augmented data gives 0.500. full: 0.709 / 0.623 / 0.697. The orbit-held-out decoder leaks phase
  through trajectory identity.

- `b1_readout_groundtruth.csv` -- which Betti-1 readout is right on codes of known topology
  (2026-10-02; `analysis/b1_readout_groundtruth.py`; cpu-angad). 180 rows: ideal place codes (500
  Gaussian fields) on 5 arenas (open 0, annulus 1, annulus folded onto X/C2 1, theta 2, figure-8 2)
  x sigma {1.5, 2.4, 3.5} x 3 centre seeds x 4 embeddings, tda.betti1 with a 16-shuffle null.
  Correct out of 45: PCA-6 (the run_tda.py setting) 15; PCA-20 40; Isomap-6 39; Spectral-6 44.
  PCA-6 reads b1 >= 1 on the open square in 9/9 codes. B1 (analysis/b1_winding.py) uses Spectral-6.

- `phase_block_fresh.csv` -- orbit-phase decoding on the REPLICATE sweep (j1_main: the 112 networks of the
  main sweep retrained from seeds 20-29, 20-27 in C4), leak-free scheme (`analysis/phase_decoding_block.py`
  block_decode: trajectories AND orbits split in halves, train on one half of each, test on the other
  halves, mean of four assignments). 112 rows: condition, hd_mode, seed, phase_acc (= phase_block). Source
  for Tables tab:phase and tab:bound and Fig. fig2_dissociation (2026-10-04). Built on cpu-angad from
  ~/symm/results/j1_main/phase_block_{s1,s2,s4}.csv; statistics in `analysis/batch3_phase_stats.py`.

- `phase_s4_c4_block.csv` -- the C4 four-way phase accuracy of the same networks (c4_block), s4 only.
  32 rows: hd_mode, seed, phase_acc. Source for Table tab:c4 and Fig. fig_ceiling (2026-10-04).

- NOTE on `weakbreak_snr.csv` (2026-10-04): training read views from a uint8 store (round(255 * obs)), so
  the room-B tint the networks TRAINED on was rounded: nominal d' 0, 0.43, 0.86, 1.29, 1.71, 2.14, 2.57,
  3.00 trained at 0, 0, 0.95, 0.95, 1.90, 1.90, 2.85, 2.85. Evaluation used the unrounded tint. Restated
  by effective d' in `analysis/cue_sweep_effective.py` (room_gen rho 0.91, room_seen 0.97, repetition
  rho 0.16 p=0.19, rate asymmetry rho 0.00 p=0.98, n=64). The paper's "p = 0.88" for repetition is the exact
  Mann-Whitney test of nominal d' 0 vs 3 (p=0.878), printed next to the Spearman rho (nominal rho 0.17,
  p=0.18); the 2026-10-04 text reports rho with its own p.

## Added 2026-10-04 (overnight): sources for the new Results section, Methods and SI sections
All built on cpu-angad from ~/symm/results/checks/ (checkpoint path columns dropped). Statistics quoted in the text
come from the analysis scripts named; the scripts read these same rows.
- `goal_transfer.csv` -- Table tab:leak. analysis/c1_group_transfer.py: goal value carried from copy 0 into copy k
  (leak_k; 1 = in full, 0 = kept), trajectories and orbits held out. 106 rows: s2 (full, parity, axis, const, learned;
  n=10), s4 (n=8), a2 annulus (n=6). Numbers in the text: analysis/learnability_stats.py section A.
- `td_value_readout.csv` -- two-room TD(0) value readout (analysis/c2_td_discrimination.py). 70 rows: unmasked
  (network n=8 per arrangement, untrained n=3), room_B_masked (n=8), lesion (lesion_p 0.5 and 1.0, n=8). Columns
  auc_cross_final, auc_within_final, eps_to_crit_cross, leak_final. learnability_stats.py sections B-D.
- `kernel_theory_fits.csv` -- analysis/spectral_learning.py fits (kind ideal/trained; lam_rel 1e-3 main, 1e-5
  near-ridgeless; target inv/spec; passed = theory beats every one of 20 eigenvalue shuffles). 1,640 rows; trained
  lam_rel 1e-3: 591/592 passed. `td_fixed_point.csv` -- LSTD fixed point vs measured value leak (24 rows).
- `room_decoding_heldout_paths.csv` -- two-room replicate networks (j3_comp), analysis/room_decoding_block.py:
  gen/seen (the paper's decoders), path_logit (paths held out), block_logit, dwell bins. 16 rows.
- `room_entry_control.csv` -- analysis/room_dwell_control.py: network vs memoryless code, entry bins raw and
  balanced by local cell, translation, n=8 each.
- `e1_mirror_c4.csv` -- analysis/e1_mirror_test.py --cond s4 on the replicate C4 networks (axis, const; n=8 each):
  max_hidden_diff 0.000 in all 16.
- `other_architectures.csv` -- SI "Other architectures" (L1): GRU, LSTM, transformer; trained n=5, untrained n=2
  per signal; phase_block, leak_1, e1 columns, validation losses. 84 rows.
- `slow_units_room.csv` -- SI "Slow units" (L5): control vs slow arms, paired seeds 0-7 (8 pairs), trained (step final)
  and untrained (step 0), plus j3_comp reference rows (seeds 20-27); dwell-binned room decoding. 64 rows.
- `training_dynamics_rooms.csv` -- SI "Training": two-room checkpoints (steps 0-80,000), true checkpoints and proxies
  (is_proxy); room_xhalf (variance differing between rooms, cross-half), repetition, room_path_logit, loss_win. 176 rows.
- `context_arms.csv` -- SI "A slow context state" (L6b): 4 context variants (IM, IA, EM, EA = hidden-state or view
  drive x gain or additive) x levels t0/t1/t2 (tint 0, 1/255, 2/255) x seeds 20-25 (72 rows), plus the no-context
  control (j6 networks at d0p00/d0p86/d1p71 = the same effective inputs; 18 rows, arm_cell "j6_control").
  block_logit, rate_asymmetry, ctx_block_logit, repetition, ccgp. Built from ~/symm/results/checks/L6/l6b/.
- `cue_sweep_replicate.csv` -- the replicate graded-cue sweep (j6; analysis/score_j6.py): translation and rotation
  arms, intact and test-time lesion, 8 nominal levels (4 effective) x 6 seeds. 192 rows. Discussion: block_logit
  (paths and local cells held out) rises with d_eff 0.507 -> 0.573 (translation, intact, rho 0.89, n=48).
- `synthetic_room_readouts.csv` -- readout ground truth on synthetic codes (analysis/l6_synth_summary.py): fold,
  rate (gain sd 0.4), rate_weak (gain sd 0.1), global remap; n=3 each. rate_weak: block_logit 0.749, rate_asymmetry
  0.043 vs fold 0.039, repetition 0.9996 -> the paper's rate-asymmetry readout cannot see a weak rate code.
- `four_room_replicate.csv`, `four_room_vs_null.csv`, `four_room_null_calibration.csv` -- four-room replicate (C4R,
  2026-10-04; analysis/room_decoding_block4.py, room_dwell_control4.py, c4r_summarize.py): 8 networks (seeds 20-27,
  new trajectory draw), the paper's decoders (gen 0.260, seen 0.264), path-held-out decoding (0.238), dwell bins;
  matched no-room codes on the same states (memoryless, path identity); null calibration over 32 path samples
  (memoryless path_logit 0.235 +- 0.015). Declared test inconclusive; comparison with the null codes is post hoc.
- `cue_passthrough.csv` -- pass-through test (2026-10-04): j6 networks trained with zero room-B tint (d0p00 and d0p43,
  seeds 20-25, n=12) evaluated at test tint 2/255 on the untinted base store (l6_diagnostics.py --eval-base
  weakbreak/d0p00 --eval-tint 2/255). block_logit 0.537, path_logit 0.720; compare the networks trained at 2/255 and
  tested at 2/255 (context_arms.csv, j6_control t2: 0.538, 0.732; MW p=0.44, 0.067). The cue-graded signal is
  input-driven.
- `kernel_spectra.csv`, `kernel_learning_curves_s2.csv`, `kernel_invariance_gain.csv`, `td_value_curves.csv`,
  `annulus_phase.csv`, `gru_five_step.csv`, `blind_navigation.csv`, `blind_navigation_pair.csv` -- exported by
  analysis/learning_physics_stats.py (2026-10-04) from ~/symm/results on cpu-angad; the script prints every number
  of the Results sections "What an aliased map lets a downstream learner learn" and "The spectrum of the code
  predicts how fast a readout learns" (output kept in scratch/rewrite/learning_physics_numbers.txt).
  - `kernel_spectra.csv` (228 rows): per network, share of centred variance that differs between positions of one
    orbit (frac_nontriv_cen_xhalf, cross-half estimate), effective dimension, share of the goal's power in the top
    modes. s2, trained, n=10: full 0.384, parity 0.255, axis 0.0001, const 0.0002.
  - `kernel_learning_curves_s2.csv` (720 rows): ridge-readout learning curves in the C2 arena, measured (E_mean) and
    from kernel theory (E_theory), by number of training positions P and target (invariant goal, goal in one domain).
  - `kernel_invariance_gain.csv` (128 rows): factor by which averaging the kernel over a group lowers the number of
    training positions needed (gain_meas_0.1 measured, gain_th_0.1 theory). s2/c2 full 1.70; s4/c4 full 2.18.
  - `td_value_curves.csv` (1,504 rows): TD(0) value readout on frozen two-room codes by episode; leak = goal value
    carried into room B (1 carried in full, 0 kept).
  - `annulus_phase.csv` (24 rows): disambiguation accuracy (phase_block: paths and orbits held out) in the annulus
    with a half-turn-symmetric layout, n=6 per signal: full 0.983, parity 0.935, axis 0.492, const 0.494.
  - `gru_five_step.csv` (20 rows; L1b): GRU trained with the five-step rollout, seeds 20-24 per signal; phase_block,
    leak_1 (value carried to the half-turn partner), max_hidden_diff (mirror identity). parity 0.908, 0/5 >= 0.93.
  - `blind_navigation.csv` (80 rows), `blind_navigation_pair.csv` (160 rows): closed-loop navigation with the view
    blanked on 5 of every 6 steps (analysis/u1b_blind_loop.py); share of trials ending at the goal (f_true), its
    rotated images (f_90, f_180, f_270) or none; paired-goal outcome matrix J[e1][e2] and matched/offset2 shares.
- `blind_navigation_groundtruth.csv` (10 rows), `blind_navigation_pair_groundtruth.csv` (20 rows) -- the same test on
  hand-built codes (u1b_blind_loop.py --selftest): oracle 0.97, memoryless 0.07, random 0.025; aliased codes give
  offset2 = 1.0 (far design), anchored codes matched >= 0.965. analysis/si_navigation_tables.py prints both SI tables
  and every quoted number (output kept in scratch/rewrite/si_navigation_numbers.txt). Declared predictions:
  scratch/rewrite/u1b_predictions.txt. Failed: P3 (untrained 0.498 vs memoryless 0.07), P2 for const in C2 (quarter-turn
  images 0.245 of reached trials vs limit 0.10), and the paired prediction for full networks (both true goals reached
  in 0.319 (C2) and 0.457 (C4) of trials vs 0.80).
- `replay_within_domain.csv` (80 rows) -- per-network rows of the replicate replay analysis (analysis/
  l2l3_replay_theta.py, variant hd; s2, n=10 per signal): source off (offline rollout) and wake_dec (decoded held-out
  waking paths); wc_cov (within-domain coverage), copy_conf (domain confidence, max 0.5), switch (domain switches per
  step). Statistics: analysis/replay_coverage_stats.py --export. Offline/waking coverage 0.836, 0.248, 0.300, 0.189;
  confidence offline vs waking: axis 0.131 vs 0.106, const 0.095 vs 0.103; below the declared 0.25 guard: parity 6/10,
  const 10/10.
- `replay_ridge_replicate.csv` (40 rows) -- analysis/replay_ridge_replicate.py (written by the claim-review agent on
  2026-10-04, read and adopted): the run_replay.py ridge decoders on the replicate networks with decoded held-out
  waking coverage as reference. Domain ratio (off_own_dom / wake_dec_dom) 1.07, 0.52, 0.54, 0.32; parity vs axis
  p=0.58; held-out raw-coordinate R2 -0.12 for axis and const.
- `cue_trained_tested_without.csv` (6 rows) -- j6 networks trained with the room-B tint at 2/255 (d1p71, seeds 20-25),
  evaluated with no tint (l6_diagnostics.py, eval tint 0; run by the claim-review agent). block_logit 0.504, path_logit
  0.504: with cue_passthrough.csv and context_arms.csv this completes the 2 x 2 of trained cue x test cue.

## Provenance index for the paper text (added 2026-10-04)

The paper's text names no script or file. This index gives, for each analysis, the data file in this folder and the
script that produced it (scripts are in `../../analysis/` unless marked). Section names are the paper's.

| Where in the paper | Data file(s) here | Script |
|---|---|---|
| Results, annulus arena | `annulus_phase.csv` | `experiments/run_annulus_c2.py` |
| Results, ceiling; Methods, C4 first sweep | `phase_s4_c4.csv`, `phase_s4_c4_block.csv` | `run_phase_decoding.py` |
| Methods, mirror identity | `e1_mirror_untrained.csv`, `e1_mirror_c4.csv` | `e1_mirror_test.py` |
| Methods, delayed reconstruction | `srsa_reference.csv` | `experiments/run_delay_recon.py`, `srsa_reference.py` |
| Methods, single units | `cell_properties.csv`, `cell_types.csv`, `orphan_metrics.csv`, `compass_symmetry.csv` | `cell_properties.py`, `cell_types.py`, `orphan_metrics.py`, `compass_symmetry.py` |
| Results, learning; Methods, readouts | `goal_transfer.csv`, `td_value_curves.csv` | `c1_group_transfer.py`, `c2_td_discrimination.py` |
| Results, spectrum | `kernel_spectra.csv`, `kernel_learning_curves_s2.csv`, `kernel_invariance_gain.csv` | `spectral_learning.py`, `learning_physics_stats.py` |
| Results, navigation; SI navigation | `blind_navigation*.csv` (four files) | `u1b_blind_loop.py`, `si_navigation_tables.py` |
| SI, replay | `replay_k{0,1,3,5}.csv`, `replay_within_domain.csv`, `replay_ridge_replicate.csv` | `run_replay.py`, `l2l3_replay_theta.py`, `replay_ridge_replicate.py`, `replay_coverage_stats.py` |
| SI, field size | `field_area_horizon.csv` | `make_paper_figures.py` data step |
| SI, other architectures | `other_architectures.csv` (formerly the server file `checks/L1/l1_networks.csv`), `gru_five_step.csv` | `l1_adapter_run.py` |
| SI, training | `training_dynamics_rooms.csv` (formerly `checks/dynamics/all_checkpoints.csv`) | `training_dynamics.py` |
| SI, slow units | `slow_units_room.csv` (formerly `checks/L5/L5_room_networks.csv`) | `experiments/run_l5_slow_context.py` |
| SI and Results, cue controls and context state | `cue_sweep_replicate.csv`, `cue_passthrough.csv`, `cue_trained_tested_without.csv`, `context_arms.csv`, `synthetic_room_readouts.csv`, `weakbreak_snr.csv` | `score_j6.py`, `l6_diagnostics.py`, `cue_sweep_effective.py`, `training/context_arms.py` |
| Results, compartment mazes | `four_room_replicate.csv`, `four_room_vs_null.csv`, `four_room_null_calibration.csv`, `corridor_dwell.csv` | `room_decoding_block4.py`, `room_dwell_control.py`, `run_compartments.py`, `run_compartments4.py` |
| SI, fundamental-domain geometry | `fundamental_domain_isomap.csv` | `fundamental_domain_isomap.py` |
| SI, successor representation | `sr_alignment.csv` | `sr_alignment.py` |
| SI, single-unit descriptive statistics | `cell_types.csv`, `orphan_metrics.csv` | `cell_types.py`, `orphan_metrics.py` |
| Methods, CA1 reanalysis | external data: Hockeimer et al. 2023, JHU repository doi:10.7281/T15HMQD4 (`AlleySuperpopDirVisitFiltered.csv`) | `hockeimer_reanalysis.py` |
| Methods, decoder calibration and geometry | `b1_readout_groundtruth.csv`, `isometry_quotient.csv`, `manifold_fold_ratio.csv` | `isometry_quotient.py`, `export_manifold.py` |

Two new entries for files that had no description:
- `fundamental_domain_isomap.csv` (10 rows): ratio of neural distance between a position and its half-turn
  corresponding position to that between a random pair, C2 arena, five networks per signal (axis, full).
- `orphan_metrics.csv` (112 rows): per-network field-count dispersion (Fano factor, chi-square against Poisson),
  gridness, and opposite-heading rate-map correlation.
- `sr_alignment.csv` (72 rows): per-network linear CKA between the learned code and the successor
  representation of the full arena, the folded arena, a sham-folded arena and smooth Gaussian kernels;
  predictions declared before scoring in `../../scratch/rewrite/sr_PREDICTIONS_20261004T104500Z.txt`.

Entries added 2026-10-04 (v8 restructure):
- `cityblock_pernetwork.csv` (8 rows): per network, Pearson r of directional indices between fields of one
  unit in alleys of the same orientation (`r_same`) and of orthogonal orientation (`r_orth`), all field pairs
  in both orders. Script `analysis/cityblock_pernetwork.py` (reads `cityblock.csv`). Mean r_same 0.622,
  mean r_orth 0.015, same > orth in 8/8 networks, exact Wilcoxon p = 0.0078.
- `rate_maps_symmetry.csv` (8 rows): per condition of `rate_maps.npz`, the half-turn (and quarter-turn)
  correlation of unit rate maps, median and quartiles over all stored units and over place cells, and the
  units shown in the matched-pair figure. Script `analysis/rate_maps_symmetry.py`.
- Two-cue schematic `figures/fig_twocue.pdf`: no data; `analysis/fig_twocue.py`.
