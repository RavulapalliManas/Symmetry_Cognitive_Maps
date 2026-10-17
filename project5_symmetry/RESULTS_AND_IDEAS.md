# Results and ideas register: symmetry paper (written 2026-10-03)

## How to use this file
- This file keeps every result, failure and idea from the 2026-10-02/03 sessions, so that work can be added to the paper or to the next paper later.
- Every number names its source. Remote paths are on cpu-angad under `~/symm/results/`. The full log of each step is `scratch/rewrite/LEDGER.md`.
- Literature evidence (exact quotes, links) is in `scratch/rewrite/LIT_CHECK_novelty.md` and `scratch/rewrite/LIT_CHECK_round2.md`. The mark ✓ means that I read the quote in the source text.
- Recompute every number before it goes into the paper (global rule §5.1). This file is a register, not a source of truth.

**Terms (2026-10-04, CONTRACT_v3).** This register keeps the internal shorthand. The paper does not use it.
Mapping to the paper: fold / folded stay (user decision 2026-10-04; defined once as perceptual aliasing,
Whitehead and Ballard 1991, applied to positions a symmetry relates); lift -> separate; orbit-mate
-> partner; copy -> fundamental domain ("domain"); orbit-phase decoding -> disambiguation accuracy; compass and
encoding -> head-direction signal. Paper title: "A learned spatial map separates symmetric places by how the
head-direction signal transforms, not by how much it tells".

## 0. System-level objectives (user, 2026-10-04)
The main result is not the fold by itself. It is that a network given almost no specification (one
domain-general objective, predict the next view; no spatial prior, no built-in map) ADAPTS its
representation to the structure of its interaction with the world. The fold is the measurable form of
that adaptation in symmetric worlds. Every experiment must serve one of these objectives.

| Objective | Question | Experiments that answer it | Status |
|---|---|---|---|
| O1 Adaptation | With minimal specification, what does the learner build, and how does the environment x self-motion structure set it? | fold dissociation, group floors, annulus, fresh seeds, untrained-fold control, L1 (architecture) | done; L1 running |
| O2 Consequence | What does the adapted code buy and cost downstream? | group transfer, TD value, interference + masking, lesion -> learning, kernel theory | done |
| O3 Trajectory | How does adaptation unfold during learning? | training dynamics (staged: fold first, separation later) | done |
| O4 Biology | Where does adaptation match animals, and what is the LEAST added specification that closes each gap? | Smith 2019 match; L4 anchoring (landmark-reset ring), L5 slow units, L6 context pathway; L2/L3 replay and theta | L2/L3 done; L5 running; L4, L6 under review |
| O5 Bridge | Because specification is low, the environment controls the code: a model system for how environmental constraints shape the development of predictive maps | §1b; next paper (L7, L8) | framing |

Rule for O4: every added mechanism is extra specification. Prefer generic mechanisms (L5: mixed time
constants) over dedicated circuits; when a dedicated circuit is added (L4: head-direction ring), justify
it by biology, state its parameter cost, and first show that adaptation alone does not produce the
behaviour (the learned-compass networks fold: consistency 0.533).

## 1. The principle
A predictive learner represents space only up to the symmetries that its own self-motion signal cannot break. This one rule sets three things:
1. What the code represents: the quotient X/G (the "fold").
2. What a downstream learner can do with the code: transfer across look-alike places, no discrimination between them, interference between them.
3. How learning proceeds: shared structure first, distinctions later.

## 1b. Why study the fold, and where it leads

### The question
What does a predictive learner, brain or machine, learn about space when the world does not let it tell
places apart? Most rodent recordings use symmetric arenas (squares, cylinders, identical compartments).
So the regime where the fold applies is the regime where most place-cell and grid-cell data come from.

### Why the fold matters: four implications
1. Interpretation of data. Field repetition, rotational errors, the effects of head-direction lesions and
   a low RSA score can be signatures of the fold, not defects of the code or the animal.
2. Function. The fold decides what can be learned on top of the map: transfer across look-alike places,
   no discrimination between them, and interference that grows with experience. These have behavioural
   counterparts (Grieves 2016; Smith 2019).
3. Mechanism. The rule names which self-motion signal breaks which symmetry. That gives a causal handle:
   a lesion of the head-direction system should fold rotated, not translated, compartments.
4. NeuroAI. The abstraction a predictive world model learns is set by the invariances of its inputs, and
   kernel theory then predicts its transfer, interference and learning speed with nothing fitted.

### Where it leads (kept separate from this paper)
- Long-term goal: how environmental constraints control the DEVELOPMENT of predictive representations,
  comparing animals raised in small, symmetric, crowded lab spaces with animals in large natural arenas.
- What this paper contributes to that goal:
  1. a controlled, quantifiable environmental constraint (the symmetry group G of the arena and of the
     self-motion signal);
  2. evidence that the constraint sets the end state of the code (the quotient), the downstream
     learning physics, and the training trajectory (staged: fold first, separation later);
  3. a validated toolkit (leak-free decoding, group transfer, spectral learning account, training
     dynamics) that the developmental study can reuse.
- What stays in the next paper: development across environments, lab vs wild rearing, curricula, and
  experience-dependent escape from the fold (L7, L8).

## 2. Results register

### 2.1 Representation: the fold
| Result | Number (n) | Source |
|---|---|---|
| Fold replicates on fresh seeds (leak-free decoder, C2) | full 0.967, parity 0.952, axis 0.501, const 0.502 (n=10 each) | `j1_main/phase_block_s2.csv` |
| Paper's decoder on the same nets | axis 0.540, const 0.528 (paper: 0.552, 0.552) | same |
| Fold is exact | mirrored paths give identical states, max diff 0.000 (axis, const; n=10 each); mirror-trained decoder 0.500 | `j1_main/e1/` |
| Group-specific floors (C4) | const 4-way 0.248 (floor 0.25; t=-1.36, p=0.22, n=8); axis 0.472 (C2 ceiling 0.5) | `j1_main/phase_block_s4.csv` |
| Fold on a looped arena (annulus) | full 0.983, parity 0.935, axis 0.492, const 0.494 (n=6 each) | `j4_a2/phase_block_*.csv` |
| Learned compass folds, does not anchor | sign consistency 0.533 (fold ground truth 0.535, anchoring 1.0; n=10) | `j2_learned/e4.csv` |
| Fold as a spectral fact | non-invariant variance: folded 0.0016-0.0035, lifted 0.22-0.60; C1 control 0.20-0.50 | `checks/spectral/summary_spectra.csv` |

### 2.2 Utility and generalization (frozen-network readouts)
| Result | Number (n) | Source |
|---|---|---|
| Generalization set = orbit of the invariance group | goal leak to copies, C4: const 0.98/1.01/1.00; axis 0.00/1.01/0.00; full <= 0.02; parity 0.21/-0.05/0.08 (n=8 each); C2 and annulus: axis, const, learned 0.99-1.02, full and parity ~0 | `checks/group_transfer/` |
| Room-specific value learning (TD) | rotation: criterion in 3.5 episodes (range 1-8), 8/8; translation: never, cross AUC 0.499 (0/8) | `checks/c2v2/` |
| Interference cost of the fold | within-room value falls 0.0231 under translation vs 0.0023 rotation; final 0.977 vs 0.997 (p=0.0086) | `j3_comp/c2/*_curve.csv` |
| Interference mechanism (causal test) | masking room-B learning: drop 0.0231 -> 0.0026, 8/8 smaller (p=0.0078); vs rotation p=0.40 | `checks/c2_maskB/` |
| HD lesion -> learning (model) | rotation: cross AUC 1.000 -> 0.521 (0/8 reach criterion), leak -0.09 -> +0.96; translation unchanged 0.499; interaction p=0.0002 | `checks/c2_lesion/` |
| Time course | translation: leak >= 0.9 by episode 2 (median); rotation: leak 0.2-0.3 early, ~0 by episode 200 | `checks/c2v2/*_curve.csv` |
| Room memory on entry | path-held-out room decoding 0.634 in steps 0-2 after entry (8/8 > 0.5, p=0.0078), 0.493 after step 10 | `checks/room_block/` |

### 2.3 Learning physics (kernel theory on frozen codes)
| Result | Number (n) | Source |
|---|---|---|
| Theory predicts readout learning curves, nothing fitted | beats 20 eigenvalue shuffles in 591/592 fits; error 0.117 vs shuffle 1.45 (log10) | `checks/spectral/summary_fits.csv` |
| TD fixed point predicts value leak | translation 0.999 vs measured 1.001; rotation -0.125 vs -0.092 | `checks/spectral/td_pass.csv` |
| Interference at the fixed point | goal value 2.21 (room B learned) vs 4.23 (masked), translation | `checks/spectral/summary_td.csv` |
| Fold imposed by hand: sample-efficiency gain | 1.39-1.70 (C2), 2.18 (C4); ceiling |G| = 2 and 4 | `checks/spectral/summary_gain.csv` |
| FAILED: "folding speeds invariant learning" | true for axis (E(P=16) 0.039 vs full 0.132), false for const (0.219): speed tracks task-model alignment | `summary_curves.csv` |

### 2.4 Training dynamics
| Result | Number (n) | Source |
|---|---|---|
| Rotated rooms learn in two stages | separation 0.106 -> 0.011 (steps 0-250, toward the fold), then 0.015 -> 0.398 (steps 1000-8000); repetition 0.746 -> 0.975 -> 0.139 (n=8) | `checks/dynamics/all_checkpoints.csv` |
| Translated rooms fold at once | separation 0.000 from step 500; room decoding 0.495-0.500 at every step | same |
| Order of emergence depends on arena | C2: separation before map (10/10); C4: map before separation (8/8) | `checks/dynamics/summary_order.csv` |
| Map improves after loss converges | loss at 90% by 4,000-10,000 steps; map by 6,250-56,000 | `summary_timing.csv` |

### 2.5 Behaviour (closed loop)
| Result | Number (n) | Source |
|---|---|---|
| Rotational errors follow the group | C4 axis: 0.490 goal, 0.490 at 180, 0.000 at 90/270 (8/8); C4 const: 0.230 at each image | `checks/u1/u1_networks.csv` |
| With blanked views the learned map matters | goal reached: trained full 0.904, untrained 0.497, memoryless 0.07 | `checks/u1b/u1b_networks_single.csv` |
| Folded networks fold, they do not anchor | paired-goal test: quotient signature in 0.972-0.999 of trials, matched rotations 0.0 | `checks/u1b/u1b_networks_pair.csv` |
| FAILED declared prediction: full networks in the paired test | (goal, goal) in 0.319 of trials (C2, n=10) and 0.457 (C4, n=8) vs 0.80 declared; second leg ends at the half-turn image of goal 2 in 0.414 / 0.271 (far design); near design 0.700 / 0.588; oracle 0.97. Cause not tested | `Report/data/blind_navigation_pair.csv`, `analysis/si_navigation_tables.py` |

### 2.6 Methods results
- Path-identity leak: the orbit-held-out decoder reads 0.771-0.871 on codes with no position information; holding out whole paths gives 0.483-0.500. Source: `checks/leak_mechanism.txt`.
- The block decoder has low power for weak signals: at a true ceiling near 0.55 it reads 0.505-0.514 (n=4). The claim that the C2 fold is exact rests on the mirror identity plus symmetric sampling, not on the block decoder.
- Betti-1 readout: PCA-6 (the paper's setting) is right in 15/45 ideal codes; Spectral-6 in 44/45. Source: `Report/data/b1_readout_groundtruth.csv`.
- sRSA scale: ideal 0.998, shuffle 0.000, untrained 0.24-0.26, folded ideal (C2) 0.327. Source: `Report/data/srsa_reference.csv`.

### 2.7 Failed predictions and negative results (keep them visible)
1. B1 annulus: both declared topology predictions failed; folded nets read b1 = 3-4. The cause is unknown.
2. E3 (delayed reconstruction): no map forms (sRSA 0.164-0.180, below untrained); the test cannot address the objective question.
3. A2 shuffle pass rate is a weak metric: untrained 0.83-0.89 vs trained 0.995-0.998.
4. U1: an untrained network reaches the goal 0.79 with views visible; U1 then shows input symmetry, not the map.
5. U1b: untrained nets did not fall to the memoryless level (0.49 vs 0.07); C2 const errs to quarter turns (0.120 of reached).
6. Parity in C4: the heading-history prediction failed for the main 90-degree copy; the 0.21 vs 0.08 asymmetry is unexplained.
7. C4 transfer R^2: the within-copy control failed; the leak readout carries the C4 result.
8. Training dynamics P1 failed at the untrained proxy only (estimator noise).
10. L1 lift prediction (P3) failed in 17/30: GRU parity 1/5, LSTM parity 2/5, transformer 0/10 (folds under
    full and parity: 0.492, 0.514). The fold itself held 42/42. checks/L1/l1_verdicts.txt.
11. L4 (landmark-reset ring) never passed its ring-only gate under either learning rule; not trained.
12. L5 (slow units) makes the room code persist in translation (dwell 10+ 0.567 vs 0.488, 8/8) but does not
    escape the fold (bar 0.60) and costs entry discrimination in rotation (-0.065, 0/8).
13. L6b 2x2 (float tints): no variant met the declared compromise; IA at the strongest cue exceeds the
    no-context control on block decoding (0.573 vs 0.538, p=0.0022). The paper's rate-asymmetry readout is
    insensitive (synthetic weak rate remap 0.043 vs 0.039 fold; block 0.749). With block decoding the
    replicate sweep shows a weak cue-graded room signal at ceiling repetition (Spiers-type, partly cue-driven).
9. L6 pilot (context gain, multiplicative, internal drive): the declared compromise (rate code without
   position lift) FAILED. block_logit 0.520-0.545 vs bar 0.55 (baseline 0.514-0.533); rate asymmetry flat.
   The gated context holds room information that does not reach the hidden state. L6b 2x2 pending.

14. U1b paired test, full networks (found 2026-10-04 during the v5 rewrite; it was not in this list before): declared
    (goal, goal) >= 0.80 of trials; got 0.319 (C2) and 0.457 (C4) in the far design. The readout of the full code is
    drawn to the half-turn image of a distant goal. In the paper: one sentence in Results, full account in the SI.
15. L1b (GRU with the five-step rollout): PARTIAL under the declared rule. parity 0.908 [0.883, 0.928], 0/5 >= 0.93;
    paired gain over the next-step GRU +0.038, 4/5, p = 0.19.
16. Replay (L2), declared P1 and P3: aliased confidence <= 0.10 failed in axis 10/10 and const 5/10; switch rate <= 0.05
    failed in parity 9/10. Below the 0.25 "does not move" guard: parity 6/10, const 10/10. The claims "extent follows
    heading information" and "the fold sets the content of replay" are withdrawn (CLAIM_REVIEW_replay_spiers.md).
17. Spiers rate remapping: not reproduced. The cue-graded room signal is the cue present at test (2 x 2: 0.504, 0.537,
    0.504, 0.538); the matched rate asymmetry in the networks (0.007-0.009) is below the aliased synthetic code (0.011).

### 2.8 Pending
- Radial-arm cue-vs-noise sweep (j6, 96 nets): training done 2026-10-03 17:19 UTC; analyses running in `checks/j6/`. Predictions on file: `checks/j6_PREDICTIONS.txt`. Evaluation is noise-free, as in the original sweep (`analysis/run_weakbreak_snr.py`).

## 3. Corrections the paper needs (user approval required)
1. DONE 2026-10-04 (batch 3, scratch/rewrite/EDIT_LOG_batch3.md): Results 431-437 and Methods 1430-1443:
   the "real residual" claim is wrong; the fold is exact. Also fixed every quote of the old table values.
2. DONE 2026-10-04 (batch 4, EDIT_LOG_batch4.md): two-room residual = path identity (held-out paths 0.497,
   n=8); entry memory real after cell balancing (0.645 in steps 0-2 vs memoryless 0.473, 8/8, p=0.0078;
   analysis/room_dwell_control.py). Four-room maze: path-held-out test NOT run (checkpoints not on
   cpu-angad); text says so.
3. DONE 2026-10-04 (batch 3): phase, C4 and bound tables use leak-free values on the replicate sweep;
   Fig 2 and the ceiling figure regenerated from Report/data/phase_block_fresh.csv, phase_s4_c4_block.csv.
4. DONE 2026-10-04 (batch 6): SI topology captions no longer cite persistent homology (PCA-6 15/45).
5. DONE 2026-10-04 (batch 6): objective claims narrowed to 'among the objectives tested'; new Methods
   paragraph 'Delayed reconstruction' (no map, sRSA 0.164-0.180; phase 0.500-0.506).
6. DONE 2026-10-04 (batch 7, EDIT_LOG_batch7.md): new Results section 'What the fold makes learnable'
   (goal transfer table, TD discrimination, interference + masking, kernel theory, lesion -> learning);
   Smith 2019 in the Discussion with the two differences and the untested parallel arm; provenance in
   Report/CITATION_PROVENANCE.md. Numbers: analysis/learnability_stats.py.
7. DONE 2026-10-04 (batch 5, EDIT_LOG_batch5.md; with item 11). Original note: CHECK the replay section ("Folded maps replay less", main ~677-690): L2 shows replay coverage tracks
   heading bits, not the fold, across encodings (parity, lifted, replays as little as axis; folded
   translation rooms replay as much as rotation). The copy content of replay and theta does follow the
   fold. If the paper's claim compares encodings, it needs correcting; if it compares horizons k only,
   narrow the title.
8. DONE 2026-10-04 (batch 4): restated by effective d' (analysis/cue_sweep_effective.py); new Methods
   paragraph 'Graded-cue sweep'; repetition now reported as Spearman rho with its own p (0.19 effective); the paper's p=0.88 was the
   endpoint Mann-Whitney (d' 0 vs 3, p=0.878) printed beside rho, not a transcription error (retracted).
   Original note: Cue sweep (main 1264-1278; weakbreak_snr.csv): training rounded the tint to multiples of 1/255
   (training/dataset.py:80), so the "evenly spaced d' 0..3" design trained only 4 effective levels
   (0, 0.95, 1.90, 2.85) and nominal d' 0.43 had no cue. Restate the sweep by effective d' (or rerun with
   the tint applied in float at batch time); the Spearman rho against nominal d' overstates the grading.
10. LAYOUT: Table 7 (what the model reproduces) overflows the page by 411pt (pre-existing: 422pt before
    batch 3). Rows run off the page. Fix with longtable or a split.
11. DONE 2026-10-04 (batch 5). Replay section (item 7) is worse than a title problem: coverage AND sequenceness decode RAW position
    with ridge, which a folded code defeats (estimate -> arena centre). In the fundamental domain
    parity and axis replay alike (paper's own replay_k*.csv; L2: axis > parity). Batch 5.
9. DONE 2026-10-04 (batch 6). Original: CHECK the within-episode phase paragraph (Methods ~1444-1466): the label z = phase(t) XOR phase(0) is
   unchanged by the half-turn, so its decodability is consistent with an exact fold. The wording
   "the fold is decodable-but-drifting" reads as if the fold were partial. Reword, no claim change.

## 4. Connections
### Neuroscience
| Phenomenon | Model | Literature | Status |
|---|---|---|---|
| Repetition: parallel yes, radial no | translation folds, rotation lifts | Grieves 2016 ✓ | reproduced |
| Slower learning in parallel compartments | no room-specific value + interference | Grieves 2016 ✓ | mechanism tested in the model |
| HD lesion makes radial compartments repeat | test-time lesion folds rotation only | Harland 2017 ✓ | reproduced |
| HD lesion impairs radial learning | room value lost under lesion | Smith 2019 ✓ | MATCH; parallel arm and error analysis untested |
| Rotational errors when disoriented | closed-loop errors on group images | Margules & Gallistel 1988 via Cheng ✓ | reproduced (input-level) |
| Map orientation per trial follows the chamber group | same group, but the model folds | Keinath 2017 ✓ | DIFFERS: mice anchor |
| Similar contexts: generalize, then discriminate | rotation nets: fold, then separate | Carpenter 2015 ✓, McHugh 2007 ✓, Sahay 2011 ✓, Wills 2005 ✓ | same order, different level |
| Grid cells merge identical rooms with experience | translation fold is permanent | Carpenter 2015 ✓ | DIFFERS |
| Last-entryway coding persists >= 5 s | entry memory fades in ~10 steps | Keinath 2020 ✓ | DIFFERS |
| Slight rate-based discrimination | none in this model | Spiers 2015 | DIFFERS |

### NeuroAI
| Thread | Contribution | Literature |
|---|---|---|
| Predictive maps | what a predictive map represents in a symmetric world | Levenstein 2024; Stachenfeld 2017 ✓; Raju 2024 ✓ (closest precedent) |
| Equivariance / symmetry breaking | information-matched Curie principle in a learned model | Nguyen 2023 Lemma 1 ✓; Kaba & Ravanbakhsh 2023 (wording unverified) |
| Geometry -> learning | zero-parameter prediction of transfer, discrimination, interference | Canatar 2021 ✓; Bietti 2021 ✓; Bhandari 2018 ✓ |
| Learning dynamics | progressive differentiation in the network's own training | Saxe, McClelland & Ganguli 2019 ✓ |
| Abstraction vs separability | folded = all abstraction; lifted = all separability | Bernardi 2020 ✓ |

Insight to develop (INFERRED): animals sit in Bernardi's "compromise" geometry (shared map plus a low-dimensional room signal, i.e. rate remapping). Our model sits at the two extremes. The departures from animals point to that missing geometry.

## 5. The Levenstein lens: what to add to the model, and how
Levenstein et al. 2024 explain place cells and replay with one objective (sequential prediction) and one architecture, and test each claim by a controlled manipulation (horizon, inputs, offline rollout). In that spirit, each departure from animals is a hypothesis about a missing mechanism. Each one gets a minimal model change and a diagnostic that we already built.

| ID | Departure or question | Hypothesized missing mechanism | Minimal model change | Diagnostic (already built) | Prediction | Cost | Scope |
|---|---|---|---|---|---|---|---|
| L1 | Is the fold specific to this architecture? | none: theory says any optimal predictor folds | train a GRU/LSTM and a small transformer predictor on the same data, axis vs parity | leak-free phase decoding; group-transfer leak | same fold pattern | GPU ~2 h | this paper |
| L2 | Replay | the same principle should govern replay | none: run existing nets offline (Levenstein's rollout) | decode replayed position with copy-aware decoders | folded nets' replay switches copies; lifted nets' replay stays in one copy | CPU ~0.5 day | this paper |
| L3 | Theta-sequence content | predictions during the k-step rollout | none: read existing rollouts | decode predicted positions per rollout step | folded nets predict into both copies | CPU ~0.5 day | this paper |
| L4 | Mice anchor; nets fold (Keinath 2017) | a heading state that persists and commits | HD ring attractor on angular velocity, or a random global orientation per episode held in a slow state | E4 sign consistency; paired-goal test | consistency -> ~1 with half the episodes flipped | GPU, model build | revision |
| L5 | Entry code persists >= 5 s (Keinath 2020) | slow context state | slow units (larger neural timescale) or a gated memory | dwell-binned path-held-out room decoding | entry memory lasts tens of steps; check that the fold does not break globally | GPU | revision |
| L6 | Rate remapping (Spiers 2015) | context gain on a shared map | multiplicative context latent, or clone splitting as in CSCG | CCGP plus shattering dimensionality (Bernardi); repetition with room decoding above chance | compromise geometry: high repetition and decodable room | GPU | revision / next |
| L7 | Grid cells escape the translation fold (Carpenter 2015) | accurate long-range path integration | allocentric velocity input; longer truncation and paths that span both rooms | path-held-out room decoding under translation | rises above 0.5 with experience | GPU | next paper |
| L8 | Development: small symmetric vs large natural arenas | experience structure | training curricula, arena size and symmetry | training-dynamics toolkit (`analysis/training_dynamics.py`) | staged separation depends on arena | GPU | next paper |

### How to work on each item
1. Write the hypothesis and the numerical prediction to a timestamped file before training.
2. Check the diagnostic on codes with a known answer (ground truth) first.
3. Make the smallest model change that tests the hypothesis; keep everything else fixed.
4. Train at least 6 seeds per cell; keep one writer per output file.
5. Score with the existing scripts; report failures in this file.
6. Decide the scope: this paper, a revision, or the next paper.

Recommended order: L2 and L3 first (cheap, existing networks, and they test the "unifying" claim for replay); then L1 (generality, the main NeuroAI objection); L4-L6 for a revision; L7-L8 for the next paper.

## 6. Other ideas parked
- Effective symmetry from sensory noise (world-model framing): repeated structure plus noise makes places alias. The j6 sweep tests the neuroscience version.
- Experiments to propose to rodent labs: (a) HD lesion in PARALLEL compartments (model: no effect on learning); (b) error analysis in Smith-type tasks (model: choices go to the rotated compartment's associate); (c) paired-goal reorientation (anchoring vs folding).
- Explain the parity C4 asymmetry (0.21 vs 0.08); test longer heading-history windows.
- The untrained const network already folds in C2 (input symmetry alone); state this in the paper.
- Calibrate model steps to seconds before any time-scale comparison with animals.

## 7. Where things live
- Scripts: `analysis/` (c1_group_transfer, c2_td_discrimination, room_decoding_block, phase_decoding_block, phase_decoding_power, leak_mechanism, e4_anchoring, b1_winding, b1_readout_groundtruth, a2_spatial_info_shuffle, spectral_learning, training_dynamics, u1_closed_loop, u1b_blind_loop, parity_c4_heading, summarize_l40s_results), `experiments/` (run_multi weakbreak_rot, run_delay_recon, run_annulus_c2, post_training_pipeline.sh).
- Checkpoints: cpu-angad `~/symm/runs_l40s/` (j1_main, j2_learned, j3_comp, j4_a2, j5_d1, j5_d3, j6_weakbreak finals). Intermediate j6 checkpoints stay on the stopped L40S disk (instance i-07c280837979de177, us-east-2).
- Tracker: claude-mem work state, list `symmetry-paper-utility`.

## 8. Closing map: what we have, what ties the paper up (2026-10-03)

### Proposed story (one line per section)
1. Question: what does a predictive learner represent when the world does not let it tell places apart?
2. Principle: it represents space up to the symmetries its own self-motion signal cannot break (the fold).
3. Evidence: matched-information dissociation, exact fold, group-specific floors, replication (§2.1).
4. Consequences: transfer, no discrimination, interference; predicted by kernel theory (§2.2, §2.3).
5. Learning: fold first, separation later, in the network's own training (§2.4).
6. Biology: field repetition, the head-direction lesion interaction, the lesion-learning match with
   Smith 2019, rotational errors; and where the model departs from animals (§4).
7. Limits and model additions (L1-L6), then the bridge to development (§1b; next paper).

### Status per claim
| Claim | Evidence | Status | Still needed to close |
|---|---|---|---|
| Matched-information fold (axis vs parity) | §2.1; n=10 fresh seeds, annulus n=6 | DONE | correct the residual text; leak-free numbers in tables |
| Fold is exact | mirror identity 0.000; symmetric sampling | DONE | one Methods paragraph (path-held-out decoding) |
| Group-specific floors and generalization set | C4 0.248 / 0.472; goal leak by copy | DONE | figure panel; Methods for group transfer |
| Utility: transfer, discrimination, interference | §2.2; mechanism tested by masking | DONE | Results section; figure |
| HD lesion -> learning | model interaction p=0.0002; Smith 2019 match | DONE (model) | text; cite Smith 2019; state untested parallel arm |
| Learning physics | §2.3; 591/592 fits | DONE | short theory section or SI |
| Training dynamics | §2.4 | DONE | frame as model training, not animal development |
| Behaviour (closed loop) | §2.5 | DONE | SI; caveat on input-level U1 |
| Effective symmetry from noise (radial arm) | j6, 96 nets | RUNNING (analysis) | score against j6_PREDICTIONS.txt |
| Architecture generality | L1 (2026-10-04): fold 42/42 in GRU, LSTM, transformer; lift in GRU/LSTM only (parity weaker,
0.87-0.91 vs pRNN 0.95); transformer lifts nothing, even under full (0.49) | DONE, MIXED | decide main vs SI; GRU + k=5 rollout next |
| Replay and theta content | L2, L3 | RUNNING | strengthens the "unifying" claim |
| Model additions for animal departures | L4, L5, L6 | RUNNING | likely SI or revision; Discussion either way |
| Corrections (§3) | evidence in hand | NEEDS USER APPROVAL | apply after approval |

### Writing that ties it up
1. Front matter: the question in §1b, the principle, the strongest evidence, and the bridge to development.
2. Results in the order of the story above; demote B1, A2 pass rate, C1 learning curves, E3.
3. Methods for every new analysis; data README entries; final number audit (§5 rules).
4. Discussion: the four implications (§1b), the model-animal departures with L4-L6 outcomes, the next paper.

### Decisions only the user can make
- Title; which results go to the main text vs SI; approval of the corrections in §3.

## 9. Design checklist for every experiment and model addition (user rule, 2026-10-04)
No item runs until all seven answers are written here and the user approves.
1. Biological question: which observed phenomenon, in which species and circuit, with sources read.
2. Mechanism: a known biological component (not an arbitrary module); equations; fixed vs learned parts;
   parameter values with their biological or numerical justification.
3. Minimal change: same data, training length, unit count and parameter budget as the baseline.
4. Controls: (a) matched model without the mechanism; (b) a condition where the mechanism should NOT
   change the result; (c) a check that the result is not true by construction.
5. Prediction declared before training, and the result that would count AGAINST the hypothesis.
6. Diagnostic validated on ground truth.
7. Interpretation rule and scope (this paper, revision, next paper).

L6 design received 2026-10-04 (agent D): internal context latent c (8 units, tau 20, driven by the
hidden state) gating units multiplicatively, h = h_raw * (1 + tanh(W c)); paired init; +8,008 params.
Gaps: internal drive is not the LEC-like external pathway; additive control missing; repetition is high
by construction under a positive gain, so the real test is whether c carries room (ctx_block_logit).
Proposed redesign: 2x2 (drive from observation vs from hidden state) x (multiplicative vs additive),
matched parameters, trained on a store that keeps the tint in float.

Status 2026-10-04: L4 and L5 jobs HELD in ~/symm/queue/held/ on the L40S; L6 paused after its first job;
designs requested from the agents for review. L1 continues (architecture control; not a biological claim).

L4 design received and reviewed 2026-10-04 (cpu-angad ~/symm/results/checks/L4/DESIGN_landmark.txt):
Phase A oriented exposure, instar Hebbian landmark->HD weights W_v (eta 0.01, 100,000 steps, frozen);
Phase B disoriented: ring u = roll(W r, 9 x turn) + g * (W_v v - mean), single-bump attractor; g chosen as
the smallest value in {0.02, 0.05, 0.1, 0.2, 0.5} passing a RING-ONLY test (s2 commit >= 0.80, split
0.3-0.7, flips <= 0.10; s1 correct >= 0.80); if none passes, no training. Arms (8 seeds): ring_lm (s2),
ring W_v = 0 (s2, expect fold), offset (readout positive control only), ring_lm_s1 (C1, no-anchoring
condition). Added specification: 5,292 frozen Hebbian weights + 1 gain. Prediction: ring_lm anchors
(corrected consistency >= 0.90, 30-70% flipped); against: <= 0.65. Ring-only test running on CPU; GPU
training awaits the user after its numbers.

### 2026-10-04 overnight: two controls approved in principle by the user ("okay do stuff overnight", reply to my
### question whether to queue them). Neither adds a mechanism; both are documented here before training.

L1b. GRU with pRNN's k=5 rollout (architecture control).
1. Question: not biological. Does pRNN's 5-step rollout objective, rather than the recurrent cell, explain why
   parity lifts the fold more in pRNN (0.952) than in a next-step GRU (0.869) or LSTM (0.905)?
2. Mechanism: the L1 GRU cell (models/alt_predictors.py), trained with pRNN_th's k=5 rollout (after each step,
   five predicted steps with zero observation input and the true actions, targets obs t+1..t+5). Nothing else.
3. Minimal change: the L1 GRU's data, encodings, seeds 20-24, hidden size, 30k steps and early-stopping rule.
4. Controls: (a) L1 next-step GRU (exists); (b) axis/const must still fold (mirror identity 0.000, acc_mirror
   0.5): the objective cannot change an input identity; (c) untrained GRU-k5 full/parity below 0.9.
5. Prediction before training: if the rollout explains the lift, GRU-k5 parity phase_block >= 0.93 in >= 4/5
   seeds. Against: parity <= 0.905 (no better than the next-step LSTM). Between: report as partial.
6. Diagnostics: phase_block, leak_1, e1 through l1_adapter_run.py (validated in L1 against stored pRNN rows).
7. Interpretation: SI, architecture generality, this paper.

C4R. Four-room maze replicate with held-out-path room decoding (replication).
1. Question: Spiers et al. 2015 four identical compartments. The paper reports room decoding 0.262 / 0.268
   against 0.25 (p = 0.008). In two rooms the analogous excess was path identity. Is it here too?
2. Mechanism: none new. pRNN_th as in the paper's four-room networks (same config), new seeds.
3. Minimal change: identical training to the paper's four-room networks, n = 8.
4. Controls: (a) the paper's two decoders on the new nets must reproduce an excess near 0.26; (b) a memoryless
   code (one-hot local cell + noise) through the same pipeline sets the floor; (c) entry bin balanced by cell.
5. Prediction before training: with whole paths held out, room decoding is at chance (mean within 0.25 +- 0.01,
   Wilcoxon against 0.25 p > 0.05). Against: mean >= 0.26 with 8/8 networks above 0.25.
6. Diagnostics: room_decoding_block / room_dwell_control extended to four rooms; ground truth: the memoryless
   code must read 0.25 +- 0.02.
7. Interpretation: replaces the four-room hedge sentence in Results; this paper.

### 2026-10-04 SR alignment (reviewer T6Hv W4), analysis/sr_alignment.py, Report/data/sr_alignment.csv
Declared before scoring (PREDICTIONS_20261004T104500Z). Self-test PASS. Held: folded networks (axis, const)
prefer the folded SR over the full SR (C2 10/10 each; C4 const 8/8) and over the sham-folded SR (10/10);
full prefers the full SR (10/10, 8/8). FAILED: half prefers the full SR (0/10 in C2, 0/8 in C4; its
similarity structure is as close to folded as to full, CKA 0.477 vs 0.475). FAILED: SR beats a smooth Gaussian
kernel (0/76). Consequence: demote the SR remark; global similarity (CKA, RSA) is not a test for the fold.
Design for view size x arena size: scratch/rewrite/DESIGN_view_arena_SR.md (awaiting user approval).

### PARKED 2026-10-04 (user: "leave these ablations for now")
- View size x arena size sweep: design and current-input limits ready (scratch/rewrite/DESIGN_view_arena_SR.md,
  Report/data/view_arena_bounds.csv). Only F = 3 moves the limit (C1 axis 0.905 at N = 18, 0.875 at N = 24);
  revised grid 60 networks, about 3-4 GPU-h. Not run.
- Hidden-size ablation (100, 250, 1000; C2 axis and half): never run; listed as a limitation.
- Training-length check (when disambiguation accuracy plateaus, from saved checkpoints, CPU only): not run;
  could cut training 4x if accuracy settles by about 20k steps.

## 10. State of the work, ideas discussed, and open questions (2026-10-15)

The user dropped the Cosyne 2027 abstract on 2026-10-15. This section records the over-folding results
(2026-10-04 to 10-06), the literature review of 2026-10-15, and the directions discussed. No experiment in
10.3 is designed or approved.

Over-folding: the network merges two rooms that the exact Bayes filter over the full history can tell
apart. Numbers in 10.1 are copied from the named files, not recomputed on 2026-10-15.

### 10.1 What the over-folding program analyzed

| Result | Number (n) | Source |
|---|---|---|
| Room memory after the last informative input | half-lag 14.6 steps [14.0, 15.2] (n = 8); lost after about 30 steps | `program/ANALYSIS_20261005.md` §2 |
| Memory is worth something to prediction | worth 0.061 of the converged loss (k = 5) | same, §1 |
| Truncation is not the cause | 600-step truncation: half-life 14.99 against 14.84 for 200 steps, p = 0.69 (n = 6) | same, round-3 addendum |
| A room-report loss keeps the room | tail retention 0.990 against 0.021, 6/6 pairs, p = 0.031 | same |
| Rotation attractors come from the heading-room correlation | 38/120 positions against 0/120 with decorrelated heading, p = 0.031 (n = 6) | same, round-4 addendum |
| Report rate sweep (median tail retention) | p = 0: 0.009; 0.008: 0.668; 0.04: 0.970; 0.2: 1.000; 1: 0.954 (n = 6 each) | `program/round6_review/RESULTS_20261006.md` §2 |
| Payoff per event | report at p = 0.008 pays 337.5 times the prediction payoff | same, §3 |
| Door effect (declared confirmation) | near minus far 0.213, 12/12, p = 0.00049; untrained 0.045 to 0.064 | same, §7 |

Reading [INFERRED, RESULTS_20261006.md §5]: the payoff size per event, not rarity and not truncation, limits
what the network keeps. This is a loss-payoff argument, not a measured gradient.

Explainer figure (2026-10-15): `program/figures/fig_fold_explainer.png`, script `analysis/fig_fold_explainer.py`,
outputs `~/symm/results/fig_fold_explainer/` on cpu-angad (stats.json, room_decoding_by_lag.csv). One j3_comp
network per maze (seed 20); held input: 0 of 5 translation positions and 5 of 40 rotation positions keep two end
points (split > 0.1). Panel f uses the 30 Round 5 networks.

Not done:
- Round 6 (payoff titration and the k = 1 door test) trained on 2026-10-06. Its evaluation is not in the
  repository.
- The realized-d5 residual (0.025, confirmation set) is not explained (RESULTS_20261006.md §8).

### 10.2 What the literature review found

Agent notes (20 agents, three rounds) are in `scratch/rewrite/lit_20261015/`. Agent quotes are unverified
unless the row says "checked". I checked rows marked ✓ against the primary source.

| Topic | Finding | Effect on this work |
|---|---|---|
| Quotient bound | special case of causal states (Shalizi and Crutchfield 2001), bisimulation (Givan et al. 2003), MDP homomorphisms; Nguyen et al. 2023 Lemma 1 not read | the fold theorem is not new |
| Levenstein et al. 2024 | no symmetric arena and no symmetry claim (agent regex over both bioRxiv versions) | no overlap on the fold |
| Raju et al. 2024 (CSCG) | repeated fields in identical rooms without a compass, explained as failed context splitting | competing account; a training-length test at fixed symmetry separates them |
| Duvelle et al. 2021 | four identical boxes: global map, minimal repetition (✓ PDF heading "Place cells encoded position mainly in a global reference frame"); "Doors were not overrepresented" (agent quote, not checked) | not cited in the paper; contests the door effect |
| Sun et al. 2025, Nature 640:165 ✓ | next-input-predicting RNNs, LSTMs and transformers "achieved high accuracy in predicting next sensory inputs without developing the orthogonalized representations"; softmax RNNs and Hebbian soft winner-take-all RNNs orthogonalize; CSCG matches the learning order | prior art for over-folding; data public (Figshare doi 10.25378/janelia.27273552) |
| McCallum 1993, 1995 (utile distinctions) | keep a state distinction only when it helps; criterion not read | owns the concept "keep what pays" |
| Gradient starvation, simplicity bias | Pezeshki et al. 2021; Hermann and Lampinen 2020 (agent) | the established names a referee will use |
| Vafa et al. 2024 | next-token validity near 100% with an incoherent implied map (agent) | same pattern in a transformer |
| Schaeffer, Khona and Fiete 2022 | results reflect implementation choices; asks for hyperparameter sweeps | no hidden-size or learning-rate sweep exists here |

Citation checks for the paper:
- Smith 2019 is a behavioural study. The field-repetition lesion result is Harland et al. 2017.
- An agent did not find Sharp 1990, which `references.bib` cites. Check it.
- Nobody found a researcher named "Sabrina Du". Ask the user for a paper or affiliation.

What stays new [INFERRED]: retention measured against the exact Bayes ceiling while payoff is varied, and a
law that predicts when the merge happens. No agent found either; the searches were partial.

### 10.3 Directions discussed (none designed)

1. Ideal-observer analysis as a model-comparison method. Compute what is knowable at each step, then ask
   whether a model and CA1 drop the same distinctions in the same order. First step: check that the Sun et
   al. data support an ideal observer.
2. The payoff law. Tests proposed by agents:
   - a report rate x per-event payoff grid (product law: iso-retention slope -1);
   - a collapse of retention onto p x Delta x T (agent derivation, no source);
   - replay anchored at room entries against random-start replay, before and after the merge;
   - the lazy-limit output-rescaling control (Chizat et al. 2019);
   - a soft winner-take-all hidden layer, after Sun et al. 2025.
3. Offline decoding of room identity from rollouts against waking activity, on existing networks. No
   training.
4. Hippocampal principles that scale to AI. Agent verdicts, not measured:

| Principle | Hippocampal evidence | Evidence at scale | Verdict |
|---|---|---|---|
| Content-addressable memory | moderate (CA3) | attention is a modern Hopfield update; retrieval models | already transferred |
| Fast exact store beside a slow learner | moderate | KV cache plus weights; delta-rule fast weights | already transferred |
| Experience replay | causal (ripple manipulations) | DQN, Rainbow | transferred as sample reuse, not consolidation |
| Latent prediction | indirect | SPR, BYOL, JEPA | transferred; predictive coding networks lag backprop beyond about 7 layers |
| Pattern separation, state splitting | strong (Sun et al. 2025 ✓) | no scaled test found | open |
| Consolidation into slow weights; BTSP | moderate | no scaled test found | open |

5. A state-splitting test: three aliased task families (two-room gridworld, Sun et al. tracks, a small route
   task after Vafa et al.), a transformer and a GRU at three sizes, four splitting mechanisms. Metrics:
   retention against the ideal observer, detour robustness, transfer.

### 10.4 Open decisions for the user
1. The fold paper: continue it, rebuild it around over-folding, or set it aside for direction 10.3.4/10.3.5.
2. Evaluate Round 6, or not.
3. Which citations go into the manuscript: Duvelle 2021, Sun 2025, McCallum 1993/1995, Vafa 2024.

### 10.5 Field-level analysis and symmetry kinds (2026-10-17)

Outputs on cpu-angad under `/mnt/data/manasvenkatasairavulapalli/symm_cosyne/`. Scripts: `analysis/field_class.py`,
`analysis/harland_partner.py`. Numbers recounted from the CSVs on 2026-10-17.

| Result | Number (n) | Source |
|---|---|---|
| Translated rooms: extra fields at the twin, room known to the exact filter | 0.844 (0.826-0.897), placement shuffle 0.266, 8/8 networks | `field_class/field_class_translation.csv` |
| Same, room not known | 0.854 (0.825-0.884), 8/8 | same |
| Twin-heading share of partner activity, unselected (untuned 0.25) | translation 0.441; s2 full 0.331 vs same heading 0.30; rotation 0.357 vs 0.32 | `field_class/heading_check/heading_check_summary.csv` |
| Rats, parallel layout, extra fields at the translated partner | 0.307, cell shuffle 0.090, 711 tests, 9 rats | `harland2017/out/tests.csv` |
| Rats, radial layout, at the rotated partner | 0.176, cell shuffle 0.097, 529 tests, 7 rats | same |

- The open-arena "over-folded" class is not supported: in s2 full, partner activity does not prefer the twin heading
  (0.331 vs 0.30). Only the room result is a single-unit over-folding claim.
- Exploratory (postdiction): in s2 const, 0.239 of all extra fields (0.225-0.263, 10/10 networks) lie at quarter-turn
  images, uniform chance 0.019; closed-loop goal choices in the same networks go 0.088 to each quarter-turn image
  (`checks/u1/u1_networks.csv`). A quarter turn is a symmetry of the square walls, not of the s2 landmarks
  (approximate symmetry). Recomputed 2026-10-18 by `analysis/fig_cosyne_fields.py`.
- The rat deposit identifies one lesion rat (5420); the lesion effect is not testable from it.

Symmetry kinds. The map folds under the input symmetry group, the arena symmetries that also leave the egocentric
view, the speed and heading input, the policy and the start distribution unchanged. A global symmetry holds on every
path, so the fold is forced. A local symmetry holds inside a region only (room interiors); the history breaks it,
and over-folding is the learner's response to it. A reflection mirrors the egocentric view, so it is not an input
symmetry unless the views are mirror-symmetric.

Declared predictions, written before the analyses below produced data:
- P-TG (`analysis/twin_geometry.py`, running): the normalized twin separation S(lag) in translated rooms halves within
  14.6 +- 3.7 steps (25% of the decoder half-life) and is within noise of 0 beyond 30 steps; in rotated rooms S stays
  above its translated value at every lag. Failure: a half-life outside that interval, or a k-nearest-neighbour
  decoder that stays above 0.6 beyond 30 steps (room information present but not linearly readable).
- Relative frame: already measured, not a new prediction (`analysis/run_within_episode_phase.py`; Methods paragraph
  "Position relative to the start of an episode", `Report/elife/main_best.tex` 989-1008). Balanced accuracy for
  "still in the start half" is 0.66-0.74 near episode start and decays to 0.52-0.53 by 100+ steps (n = 10 per
  signal). Open question: is its decay time the same as the room-memory half-life (14.6 steps)? Not computed.
- P-MR (mirror rooms) is withdrawn as a test: no room-interior view is flip-symmetric (design review 2026-10-18,
  not enumerated), so the bound already predicts no fold and the run could only confirm. A useful version needs
  an arena whose views are mirror-symmetric, so the reflection is a true input symmetry.
- Scaling (design only, not approved): the half-life already rises with training, 13.69 at 32k to 14.62 at 80k
  steps, paired +0.92, 7/8 networks up (recounted 2026-10-18; the agent's p = 0.0097 not recomputed) (`Report/data/stage2_development_checkpoints.csv`); tail retention
  stays at the floor (max 0.043). The payoff, capacity and context-splitting accounts must be separated on tail
  retention, not on the half-life.
