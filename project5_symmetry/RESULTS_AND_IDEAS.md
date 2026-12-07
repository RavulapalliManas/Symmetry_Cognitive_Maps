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
| The room is erased, not overlaid, inside the rooms (exploratory) | twin-state difference 0.0001 place steps at lags 21-30 against 1.073 for step-0 networks; gated MLP 0.001 and sparse-code decoder 0.012 (median, n = 8); corridor arm keeps 0.59 to lag 50. Centred kNN and single-latent AUC failed their gates | `EXPERIMENT_LEDGER.md` §108 |
| Where new place fields form after a wall change is not explained by next-view error (exploratory) | E beyond SR: cross minus own -0.030 [-0.194, 0.103] (n = 10 + 10). SR beyond E: 0.374 [0.128, 0.601] with linear rank controls, but linear controls fail known answers; with piecewise-linear controls SR given E and a geometry-only map gives 0.144 [-0.087, 0.224]. BVC place-cell model: duplicate fields near an inserted barrier 0.377 of cells; networks 0.028 against 0.016 with no world change. The §113 "SR beats E" reading is superseded by §116 | `EXPERIMENT_LEDGER.md` §104, §107, §113, §116 |
| Relearning after a wall change is fast, and the map is kept (exploratory) | savings 0.983 [0.954, 0.999] in held-out loss: 920 updates against 53,595 for fresh networks (n = 10); geometry kept 0.977 against 0.995 with no change and 0.488 at step 0. One-barrier change only; shared view statistics not separated from map reuse | `EXPERIMENT_LEDGER.md` §117 |
| A learned policy slows map acquisition in the first arena (exploratory; RL_for_pRNN code by S. Du) | A1 map ratio at 999,424 steps, median of 5 seeds: random policy 0.277, PPO need reward 0.445, PPO curiosity 0.525 (lower is better; fresh asymptote 0.290). Steps to 80% of the random-policy level: random 557,056; need 4 of 5 censored; curiosity 5 of 5 censored. Curiosity covers the arena (7.41 of 7.43 bits), so coverage does not explain it. Yoked replay (§125): shuffling the PPO episodes leaves curiosity at 0.525 against 0.525 in order (4 of 5 seeds within 0.05), so the content of its experience, not its order, sets the map; for need, shuffling lowers the ratio in 5 of 5 seeds (0.381 against 0.445) but stays 0.094 above random, so both order and content contribute. Curiosity moves forward on 0.211 of steps against 0.600 for random. Action-matched random (§126): a random policy with curiosity's action frequencies reaches 0.495 against 0.525 for shuffled curiosity and 0.287 for random (within 0.05 in 3 of 5 seeds, partial), so the frequencies reproduce most of the curiosity deficit; with need's frequencies it reaches 0.303 against 0.381 (below in 5 of 5), so need's deficit comes from where it acts, not how often it moves forward. Confound (ledger note after §126): every map ratio here is measured on a random-walk probe with forward 0.6, so the deficits may be a train/test shift of input statistics, not worse maps. Probe-statistics test (§130, line 6575): each deficit stays when the networks are scored on a probe with the arm's own action frequencies. Arm minus random stays above 0.05 for curiosity in 5 of 5 seeds (median 0.112), for curiosity-matched random in 4 of 5 (0.120) and for need in 4 of 4 (0.147; one network excluded on the CPU check). The frequency shift on the probe therefore does not explain them; the networks are worse. The arms with deficits also have lower sRSA, participation ratio and Skaggs information on the default probe (descriptive). The pRNN RMSprop update norms differ by less than 10% between arms (descriptive). State-conditional matched random (§135): a random walk that picks actions with need's frequencies at each position and heading reaches 0.369 against 0.381 for shuffled need and 0.303 for mneed (within 0.05 of shuffled need in 5 of 5 seeds), so need's per-state action statistics, which also set its occupancy, reproduce the content part of its deficit without history beyond the current state | `EXPERIMENT_LEDGER.md` §123, §124, §125, §126, §130, §135 |
| sRSA does not time map formation in these worlds | gain below 0.1 in 56 of 60 networks; in the wall and odour worlds sRSA falls from about 0.30 at step 0 at every horizon (k = 1, 5, 20); step-0 position share does not predict onset in rooms (+0.204 [-0.188, 0.561], bar -0.6) | `EXPERIMENT_LEDGER.md` §118 |
| No single cell or noise change sets the 10 to 20 step memory horizon (exploratory) | 50-step dark hold, no LayerNorm: +0.08 in rooms and in noisy Y1, Holm p 0.083 and 0.143 (bar +0.10; n = 5 + 5). Off-quotient mass, no LayerNorm: -0.051, Holm p 0.107. Leaky cell (alpha 0.2): interior room memory 0.287 against 0.092, Holm p 0.012, but dark hold 0.117 against 0.397 and off-quotient 0.493 against 0.283; its rooms networks are undertrained (held-out loss 4.1 times). No noise and no dropout: no readout reaches its bar | `EXPERIMENT_LEDGER.md` §115 |
| Training, not the input scale, sets the about 10-step memory (exploratory, one registered test) | Two copies driven by the same inputs converge to 10% in 9.9 steps (rooms k5, n = 5). Scaling the input after training: 71 and 4.2 steps at x 0.5 and x 2, loss 147 and 57 times. Training with the input x 0.5 or x 2: 10.7 and 8.8 steps (Y1 noisy 23.9 and 22.3 against 23.7), all inside the registered 1.25 band; held-out loss 0.91 to 1.12 times. Confound: the input gain also scales the input-weight learning rate (RMSprop). Interior room use G 11-15 fell in both trained arms (0.062, 0.059 against 0.092; descriptive). Rooms dark-hold failures are a code shift (refit decoder keeps 0.93 at 50 dark steps) | `EXPERIMENT_LEDGER.md` §119 to §122 |
| The room is lost after interior steps in every prediction-only setting tested (exploratory census) | 99 of 101 prediction-only networks lose, 0 keep (width 250-1,000, window, path, data source, noise, LayerNorm, horizon, input gain, 320,000 updates); room report keeps 20/20; leaky cell alpha 0.2 keeps 5/5 (median 0.696) but is undertrained (4.1x loss) | `EXPERIMENT_LEDGER.md` §127 |
| View correction does not erase the room in a hand-built attractor (registered prediction FAILED) | room retention rises with view gain, 0.593 to 0.947 (Spearman +0.943) while place error falls 4.96 to 0.04 cells; the trade-off account of the loss is not supported in this model class | `EXPERIMENT_LEDGER.md` §128 F2 |
| Only the group with a slow contraction keeps the room (postdiction) | tau10 16.6 steps (leaky cell, keeps 5/5) against 7.2 to 12.5 in groups that lose; whether the slow state causes the keep is section 129 | `EXPERIMENT_LEDGER.md` §128 F1, §119 |
| The leaky cell keeps the room at matched loss (registered decision, exploratory) | returned 0.667 at 320,000 updates, 5/5 KEEP, rollout loss 1.33 x the parents' (bar 1.5 x); retention falls to 0.241 at lags 31-50; masked training on its schedule still loses (0.027, 5/5) | `EXPERIMENT_LEDGER.md` §129 result at 320,000 |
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

### 10.6 Experimental settings for compression, context reuse, and replay (2026-10-18)

The user authorized building all three proposed directions with three parallel Sol agents, including
replay. Each agent owned one experiment module and its test file. The parent reviewed the source,
ran validation on an existing AWS workstation, and integrated these records. No training, new cloud
resource, commit, or push occurred. These settings are research extensions, not replications or
claims about the named researchers' opinions. Source checks are in `Report/CITATION_PROVENANCE.md`.

The task boundary is experimental preparation and reference validation. Neural transfer, circuit
mechanisms, and replay findings remain unmeasured. Run commands and input contracts are in README.

**Compression setting.** `experiments/symmetry_compression.py` owns
`symmetry_compression_resolved_binary_v1`. The encoder receives resolved context C and local state X;
the decoder also receives independent action A. Targets specify the local transition and a separate
context channel. The context contrast changes predictive payoff. A matched condition changes the
local target correspondence by an invertible context permutation, preserving target marginals.

The objective is expected summed squared error plus beta times code entropy, with a bound on the
number of deterministic code symbols. Constant, local, context, parity, and full codes are explicit
baselines. All symbol/action outcomes and candidate predictions remain in the output JSON. There is
no fitted train/test split: the finite support is enumerated. The recorded seed is unused.

Declared implementation predictions: absent context payoff permits merging context; nonzero payoff
requires both factors for zero error. Matched invertible correspondences must have the same optimal
objective. A failed limiting case or unequal matched optima invalidates this reference calculation.
Entropy cost alone does not identify neuronal factorization. This is not the recurrent maze optimum.

**Context reuse setting.** `experiments/context_reuse.py` prepares real MiniGrid views using
`project7_retention.worlds`. Each local path occurs in both rooms under both initial rule cues.
The cue is an explicit observation input and disappears after the initial step. It is crossed with
physical room identity. This tests cue-conditioned rules, not a hidden room label or a room-specific
reward manipulation. Proposed exits become stops in both paired copies, confining paths to room interiors.

The shared task reports a local goal field. The conflicting task reverses its sign under the other
cue. Both tasks use identical paths and sensory histories. Fixed ridge readouts fit on room-A training
paths; standardization uses training data only. Room-A and room-B test sets contain unseen complete
paths. All post-cue steps enter the assay. Repeated steps are not independent network replicates.

The context-blind and retained-context oracle codes validate task solvability. The latter receives
privileged local coordinates and exact cue memory. Supplied frozen activity can be scored through
the same splits, with input-digest and episode-order checks. These checks do not establish how that
activity was trained. Success requires lower held-out error than the training-mean baseline; solving
the conflicting rule also requires improvement over the context-blind code. A frozen readout assay
does not measure learning speed, navigation behavior, or a causal modular circuit mechanism.

**Replay setting.** `experiments/replay_context.py` asks whether supplied candidate states admit one
complete query-consistent physical path. Dynamic programming retains a witness and distinguishes
impossible, unique, and ambiguous paths. The induced quotient is evaluated separately. Locally
possible edges do not imply a complete physical path. The partition is declared, not certified as
an input symmetry. Optional context evidence must come from an independent measurement.

Wake and shuffled-wake sequences accompany every evaluation under matched query lists and lengths.
Raw candidates and the shuffle permutation remain in the result. Preparation uses the existing
compartment world and marks corridor states separately. It produces synthetic aliasing controls.
The recurrence wrapper delegates to existing `analysis.run_replay.offline_rollout` and explicitly
names its mode `predictive_view_feedback`. It does not implement zero-view replay with adaptation.

The proposed neural question is whether quotient-consistent replay can lack a physical path after
context is independently resolved. A complete physical witness falsifies a claimed impossibility.
An invalid wake control invalidates the comparison. Incomplete candidate sets can produce false
impossibility, so candidate coverage must be established before interpreting neural data.

**Execution record.** Code starts from base revision `c234a65e88037a067cffa4d397e3270032b4eac6`
with the current source snapshot, including uncommitted dependencies. Tests and CLI controls ran
on AWS `research-box`, instance `i-0ff587abd9c055629`, region `us-east-1`, through SSM. The isolated
environment adds test/MiniGrid dependencies and reads existing research packages without modifying
their environment. Runs use one CPU and a 2 GiB cgroup memory cap. Each validation service has a
120-second runtime limit. The compression calculation is finite; context arrays have their own cap;
replay bounds states, edges, candidate entries, and JSON size. Library memory is covered by the cgroup.

The test-only baseline failed on the missing modules, exit 2. The current focused command in README
returned `38 passed, 1 warning`, exit 0. The warning is the existing TorchScript deprecation.
The CLI sequence returned exit 0 and verified the compression JSON, paired input artifact, context
raw/summary rows, and replay control/result JSON. These are engineering checks, not scientific results.

Remote root: `/var/tmp/manas-symmetry-settings-20261018/`. Logs: `red.log`, `green_v1.log`,
`cli_v1.log`; control artifacts: `artifacts_v1/`. Source archive: `source_v1.tgz`.
Durable prefix:
`s3://pythia-fork-experiments-434457397267/capstate/acq/overfolding/settings_20261018_0150a315/`.
The prefix holds `source_v1.tgz` and `validation_v1.tgz`, the latter containing logs and control artifacts.
SSM identifiers: RED `e84d4f98-2fed-40b9-b089-b7455511b6ea`, tests
`372d9185-1dd6-4315-8fe8-19d82f81604a`, CLI `bfd6f8c8-334b-462c-b65c-8a7fd736cac0`.

Next: specify a compatible cue-aware recurrent training comparison and a decoder candidate-coverage
protocol before a neural campaign. The saved Round 6 payoff evaluation remains a separate pending task.


### 10.7 Matched cue-aware recurrent training pilot (2026-10-18)

The user authorized training on one AWS L4 with a total budget of USD 20. The parent owns
integration and launch. Three Sol agents own the trainer, replay decoder, and managed launcher.
This continues 10.6. It does not repeat the named laboratories' experimental protocols.

Question: does a conflicting cue-conditioned objective preserve cue information and support
held-out rule readout better than prediction alone or a shared-rule objective? Train the same
pRNN core with an auxiliary linear head in prediction-only, shared-rule, and conflicting-rule
arms. Auxiliary weights are zero for prediction-only and one for both task arms. Pair core/head
initialization, paths, initial states, and injected noise within seeds 0, 1, and 2. All models
share the same train/test path bank. Training uses room-A training paths. Neither physical room
identity nor its memory is inferable from these paired room-interior inputs.

Fixed pilot configuration: hidden size 256, horizon 5, path length 64, batch size 8, training
paths 128, held-out paths 64, and 20,000 updates. Save initial, every 2,000-update, and final
checkpoints. Preserve both explicit cue channels; dropout is zero. Pixel loss covers the original
147 channels. The auxiliary target aligns with current hidden states at indices 1..T-k-1.
Export includes the terminal observation with STOP speed and its actual heading. No test-based
checkpoint selection occurs. Completing updates does not establish convergence.

Primary outcome: held-out conflicting-rule mean squared error from the SAME frozen ridge
readout for every arm. Fit standardization and ridge on training paths, with alpha fixed at one.
Compare paired seeds against prediction-only, the training-mean baseline, and the context-blind
code. The retained-context oracle verifies solvability. Report every seed and raw path rows;
time points are not independent network replicates. The prediction-only task head is untrained,
so its head error is not the primary comparison. Shared-rule error and retained-cue decoding
are secondary readouts. Failure to improve on context-blind readout fails the rule-memory test.
These readouts do not identify a causal circuit or navigation behavior.

Replay fits local state and independent cue readouts on training paths. Disjoint calibration
paths set the candidate radius. Disjoint test paths check coverage in both rooms. Prespecified
coverage gates require point coverage at least 0.95 and whole-path coverage at least 0.90.
Keep both physical room copies in every candidate set. Failure withholds interpretation;
wake coverage never certifies offline coverage. Replay uses predicted pixel feedback with cue
channels clamped to zero. Preserve graph witnesses, raw candidates, and no-signal controls.
Any physical impossibility remains conditional on offline candidate coverage.

Implementation: `experiments/train_context_reuse.py`, `analysis/context_replay_decode.py`, and
`experiments/context_reuse_launch/{run.sh,user-data.sh}`. Reuse the existing architecture,
ensemble optimizer, data preparation, frozen readout, and graph checker. Base revision is
`c234a65e88037a067cffa4d397e3270032b4eac6`; the uploaded source snapshot includes uncommitted
working-tree dependencies. No commit or push is authorized.

Engineering evidence on AWS research-box `i-0ff587abd9c055629`, us-east-1:
- Missing-module baseline failed with exit 2, `training_red_v1.log`.
- Initial export failed its unchanged bitwise test across I/O chunk sizes, `training_green_v1.log`.
  Fixed the implementation to use one episode per recurrence; training remains vectorized.
- Focused trainer, decoder, context, and replay tests returned `35 passed, 1 warning`, exit 0,
  `training_green_v2.log`. The warning is the existing TorchScript deprecation.
- A tiny trained end-to-end pipeline completed every arm, export, frozen readout, and replay,
  exit 0, `neural_smoke_v1.log`. This checks implementation, not scientific performance.
Logs and artifacts live under `/var/tmp/manas-symmetry-settings-20261018/`.
SSM test command: `2cd99249-cf60-42f6-b173-ad7c20248d31`.
SSM integration command: `5beeaa66-4387-4936-8011-8d89c050aa9e`.

Launch reservation: one g6.2xlarge L4 in us-east-2, with 80 GiB encrypted gp3 root storage.
Use the existing SSM/S3 profile, a managed systemd worker, incremental S3 sync, and an absolute
termination timer. Reserve USD 2 for storage and transfers. Bound worker lifetime to 16 hours at
a conservative USD 1.05 per hour, including compute, root volume, and public IPv4. Do not extend
the deadline or reset it on a retry. These are enforced resource limits, not measured invoices.
Host RSS cap is 12 GiB, CUDA allocator cap is 20 GiB, and planned arrays cap is 2 GiB.
Evaluation loads one checkpoint at a time. Every output has one writer.

Durable campaign prefix:
`s3://pythia-fork-experiments-434457397267/capstate/acq/overfolding/context_training_20261018_0150a315/`.
Source, resolved configuration, live pricing response, launch record, logs, checkpoints, and
raw evaluation records belong here. Launch accepted: `i-02885d95dac14d605`, `us-east-2a`, at `2026-10-17T21:57:38+00:00`.
Absolute termination deadline: `2026-10-18T13:57:22+00:00` (19:27:22 IST on 2026-10-18).
AMI: `ami-0081110460c371f65`; instance profile: `overfolding-pilot-ssm`.
Services: `context-reuse.service` and `context-reuse-budget.timer`.
Worker logs: `/opt/context-reuse/artifacts/{bootstrap,worker,train}.log`.
The run's `pricing.json` records the live AWS Pricing API response. The compute quote is
USD 0.9776 per hour for g6.2xlarge Linux shared tenancy in us-east-2.
`run-config.json` resolves all training and evaluation commands. `source-manifest.json`
records working-tree file hashes. `launch-record.json` records the accepted request.
First GPU attempt failed before data generation or training. PyTorch 2.14 rejected an unindexed
`torch.device('cuda')` in the CUDA allocator memory-cap call. Worker exit code is 1.
Failure logs remain in `artifacts/train.log`; the instance initiated termination automatically.
The timer and S3 upload worked. Resolve the CUDA index without removing the memory cap.
A retry must use a separate output prefix and the original campaign deadline. No training result is claimed.


Retry 2: `i-04d36e2e2e849e8c9`, us-east-2a, accepted at `2026-10-17T22:04:06+00:00`.
Resolve an unindexed CUDA device with `torch.cuda.current_device()` before allocator setup;
preserve explicitly indexed devices. The memory cap is unchanged. A CPU-mocked regression failed
on the original source and passed after this correction: `2 passed, 8 deselected`, exit 0.
Exact focused command: `python -m pytest -q tests/project5_symmetry/test_context_training.py -k cuda_allocator`.
SSM RED `a9586653-e42f-4d83-bb4f-d83a8e0503bc`; GREEN `56738448-650b-4f9d-9267-9f86e0413d0a`.
Their complete records are `cuda_index_red.json` and `cuda_index_green.json` in the campaign prefix.
Retry outputs use `attempt_02/` under that prefix. Its source, resolved configuration, and launch
record are separate. The original deadline remains `2026-10-18T13:57:22+00:00` across BOTH attempts.
Retry startup verified: all nine arm/seed models produced finite first-update loss and gradient
records. Every initial checkpoint, `paired.npz`, configuration, and the running status reached S3.
The active worker and the absolute budget timer were verified through SSM. Verification command
`34dcdd41-796c-4c78-a417-79ce372d42a6` checks the actual first-update rows and service state.
Training is running, not complete. The runner evaluates each final checkpoint after training;
readout and replay results are pending. No scientific performance claim follows from this startup check.

### 10.8 Scientific interpretation of the cue-aware pilot (2026-10-18)

The pilot supports task-dependent retention of a transient cue for a spatial readout.
The conflicting-rule objective preserves information that the fixed readout uses on held-out paths.
It does not establish a general compression law, learned modules, or a biological replay mechanism.
Section 10.7 remains the historical registered protocol. Its startup status is superseded here.

#### Completed experiment and inference unit

All nine models completed the registered updates. All final checkpoints and evaluation records
reached S3. The worker and final upload returned exit 0; the successful L4 instance is terminated.
The initial failed GPU attempt remains in the campaign record. No checkpoint selection used test performance.
The inference unit is the network seed, with three matched seeds per arm.
All models share one path bank. Seed ranges describe this pilot; they do not establish population uncertainty.

#### Task readout and the cue-only alternative

The primary score uses the same frozen ridge procedure for every arm, with training-only preprocessing.
Mean squared error (MSE) measures the average squared difference between prediction and target.
The table reports conflicting-rule MSE from `report_final/aggregate.json` in the analysis archive below.
Each seed uses 64 distinct held-out paths. Each path occurs under both rule cues.
Each seed therefore contributes 8,192 scored time rows, without treating rows as independent networks.

| Training objective | Mean MSE | Minimum seed MSE | Maximum seed MSE | Network seeds |
|---|---:|---:|---:|---:|
| Prediction only | 0.244600626 | 0.244597811 | 0.244604438 | 3 |
| Shared rule | 0.244592624 | 0.244589454 | 0.244595553 | 3 |
| Conflicting rule | 0.000744912 | 0.000654770 | 0.000846824 | 3 |

0.244605886 is the context-blind MSE on the same paths, from `interpretation.json:diagnostic_baselines`.
The balanced signed targets also give this error for the zero and training-mean predictors.
All arms numerically beat that baseline under the literal registered inequality.
That criterion is too permissive to distinguish useful task performance here. We do not change it retrospectively.
The prediction-only and shared-rule errors remain near that baseline.

Cue retention alone can improve this task without localizing the agent.
The target is the cue sign multiplied by a positive spatial goal field.
A predictor that knows the sign can output the signed training mean of that field everywhere.
0.102977864 is this post hoc cue-only MSE, from `aggregate.json:baseline`, on the same held-out paths.
The baseline uses the true cue and a training-only field mean. It uses no local-state input or test fitting.
Every conflicting-rule seed beats this baseline. Thus, its task readout uses more than the cue sign alone.
This is evidence for a cue-conditioned spatial-field estimate, not proof of a complete cognitive map.

The shared-rule objective also improves its own field readout over prediction alone.
0.000707024 is its shared-rule MSE, averaged across network seeds, from `aggregate.json:task.shared.shared`.
0.013438973 is the prediction-only baseline for that field, from `aggregate.json:task.prediction.shared`.
Generic task supervision therefore improves field accessibility without preserving useful rule-cue accessibility.

#### Persistent linear accessibility, not complete information loss

100% is late cue-decoding accuracy in every conflicting-rule seed, from `cue_lags.csv`.
Approximately 50% is the corresponding accuracy in the other arms, from the same file.
The exploratory late bin covers post-cue steps 33 through 64.
Each seed contributes 32 distinct test paths to this decoder assay.
Each path has both cues; each seed contributes 2,048 late-bin rows.
The cue readout uses a disjoint waking test split, separate from calibration.

The matched core can retain the cue under the conflicting objective.
Fixed architecture or hidden size alone therefore cannot explain its absence from the other linear readouts.
The objective intervention also changes gradients and the optimization trajectory. Those effects are not separated from task relevance.
Near-chance linear decoding does not prove irreversible loss under every nonlinear decoder.
No intervention identifies the circuit that maintains or uses the cue.

Room-B evaluation adds no independent transfer evidence.
The paired rooms have identical observations, actions, headings, and cue histories for every matched path.
Deterministic exports give identical predictions and targets across the within-room and translated-room evaluations.
The raw recount verifies this equality. The valid generalization claim concerns held-out local paths in this generator.

#### Replay: feasible candidates, but an unidentifiable room contrast

All models pass the registered waking candidate-coverage thresholds, from `coverage.csv`.
The smallest test point coverage is 0.998291, from the conflicting-rule seed-zero row.
The smallest whole-episode coverage is 0.9375, from the prediction-only seed-zero row.
Each model has 64 test cue episodes derived from 32 distinct paths in this coverage assay.
Candidates remain broad, and waking coverage does not guarantee coverage during offline generation.

24 offline sequences per arm admit a physical graph path, from `replay.csv`.
These are repeated sequences from the network seeds, not independent network replicates.
24 shuffled wake sequences per arm fail physical feasibility, from the same file.
The no-signal control also passes feasibility for every sequence.
Feasibility alone therefore does not establish learned replay content or a replay mechanism.
Generation uses predicted pixel feedback with cue channels clamped to zero.
The waking cue decoder does not measure cue retention during this offline phase.

The physical-versus-quotient comparison cannot identify the proposed replay failure in this construction.
Every local candidate expands into both physical rooms at every step.
Both interiors have the same observation-labelled transitions under translation.
Any quotient witness therefore lifts to a path within either room.
Physical and quotient feasibility coincide for these candidates; every feasible physical result retains room ambiguity.
The corridor cannot resolve this issue because the decoder supplies no corridor candidates.
The absence of quotient-only witnesses neither confirms nor refutes room switching.
The generic graph checker detects a planted physical impossibility with a quotient witness; the neural assay lacks that contrast.

#### Connection to the motivating research directions

For the Ganguli-related question, the result motivates testing how task relevance interacts with an explicit representational constraint.
It does not test the nonnegativity and energy constraints in [Whittington et al.](https://arxiv.org/abs/2210.01768v2).
No capacity or compression intervention occurs in this pilot.

For the Rajan-related question, cue-conditioned task use precedes a test of reusable recurrent modules.
[Márton et al.](https://arxiv.org/abs/2105.14108v2) explicitly reuse pretrained modules across tasks.
Our dense core has no corresponding module intervention. A direct signed-field representation could solve this task without factorized codes.

For the Peyrache-related question, room identity must become observable before its offline preservation can be tested.
The [Levenstein author account](https://www.levensteinlab.org/research-1/hippocampusfromcircuitstodynamics) motivates predictive recurrence and replay.
Our result concerns decoded candidate consistency. It does not reproduce an in-vivo replay experiment.
These connections describe research questions, not the named researchers' personal views.

#### Ranked next experiments

1. Independently cross a transient observed room cue with the rule cue. Compare room-dependent and room-invariant objectives.
   Hold out cue–goal combinations, not duplicated sensory histories. Register the cue-only baseline before training.
   Validate a joint room/local-state decoder on disjoint waking paths before allowing room-specific candidate exclusions in replay.
   This is the next experiment to pursue because it tests task memory and removes the replay identifiability failure.
2. Test the representation with paired cue flips and controlled state perturbations.
   Distinguish direct signed-field coding from reusable spatial and context components through held-out recombinations.
3. Introduce a declared capacity, noise, or energy constraint after the task and decoder identify the relevant distinction.
   Test the tradeoff against matched optimization controls before proposing a compression law.

#### Reproducible evidence and corrections

Campaign prefix:
`s3://pythia-fork-experiments-434457397267/capstate/acq/overfolding/context_training_20261018_0150a315/`.
Raw inputs and outputs remain in `attempt_02/artifacts/`; the exact training source is `attempt_02/source.tgz`.
The interpretation archive is `attempt_02/scientific_interpretation_v1.tgz`.
It contains `recount.py`, `aggregate.py`, input hashes, raw-derived CSVs, selected claim checks, and complete verification output.
The remote analysis root is `/var/tmp/manas-symmetry-settings-20261018/scientific_interpretation_v1`.
The final output directory is `report_final/`. Earlier analysis outputs are superseded.
Analysis uses one CPU with a 2 GiB memory cap. It does not load the hidden-state banks.

The initial vectorized target reconstruction failed exact equality by one floating-point rounding unit.
An independent scalar formula then matched every raw target exactly. The equality gate remained unchanged.
The first cue-only diagnostic used float32 arithmetic; its corrected baseline uses float64 arithmetic.
The archived failed and intermediate records preserve these corrections. Neither correction changes the task-arm scores.
Selected scientific checks cover claims, provenance, denominators, and assay logic, not certification of the historical manuscript.

Exact successful commands, executed under the bounded AWS service:
`venv/bin/python scientific_interpretation_v1/recount.py --root scientific_interpretation_v1`, then
`venv/bin/python scientific_interpretation_v1/aggregate.py scientific_interpretation_v1`, from the remote settings root.
SSM command `605b95e0-ecb5-42fb-9aae-225a779d45d9` returned exit 0 with empty stderr.
Output includes `RECOUNT_VERIFIED` and `AGGREGATE_VERIFIED`.
The recount verifies all raw task summaries, waking coverage records, and graph records against saved outputs.
Planted controls include exact and incorrect predictions, absent effects, cue-only shortcuts, and distinguishable graph outcomes.
Independent scalar recount `6cdd4481-c25b-43c4-adda-64fa5ef3daf6` also returned exit 0.
For reproduction, stage the manifest's inputs in a fresh analysis directory before running the scripts.
The recount refuses to overwrite `report_final/`. Preserve existing outputs when repeating the analysis.

### 10.9 Strengthening the central symmetry contribution (2026-10-18)

This is a prospective research amendment, not a new result or an execution authorization.
It uses published work by Kanaka Rajan, Blake Richards, and Adrien Peyrache as research lenses.
It does not attribute personal views to them. Sources and access limits are recorded in
[the existing provenance ledger](Report/CITATION_PROVENANCE.md#2026-10-18-central-symmetry-contribution-planning).

#### Central question and contribution boundary

Ask when a learner retains an inferable distinction between symmetric locations, and when that distinction changes its predictions.
The existing exact observer separates unavailable identity from identity recoverable through past inputs.
The central extension should connect this distinction to the model's native outputs through controlled interventions.
Native outputs mean predictions produced by the trained model, without fitting an analyst's decoder.
Learning a room decoder is evidence of accessibility; it does not establish predictive use.

The novelty target is a symmetry-specific causal account of retained identity and generalizing prediction.
This remains a target until the proposed comparisons succeed and the closest alternatives are excluded.
The historical novelty inference in section 10.2 does not establish a new law or literature priority.
The historical payoff interpretation in section 10.1 remains a hypothesis, not an identified learning mechanism.
Adding architectures, odors, population embeddings, or generated sequences does not resolve that gap by itself.

[Richards et al.](https://spiral.imperial.ac.uk/bitstreams/e27712c0-c693-4554-9c86-d6abdca7df75/download)
separate objective functions, learning rules, and architectures.
Apply that separation here: a room-report loss changes the learning signal as well as the task.
[Márton et al.](https://arxiv.org/html/2105.14108v2) demonstrate reuse of pretrained recurrent modules.
Our dense recurrent code needs a functional transfer intervention before any corresponding modularity claim.
[Levenstein et al.](https://www.biorxiv.org/content/10.1101/2024.04.28.591528v1)
already connect sequential predictive learning to spatial representation and offline simulation.
Predictive replay alone is therefore not the proposed contribution.

The closest comparisons must extend beyond the named researchers.
[Sun et al.](https://www.nature.com/articles/s41586-024-08548-w) already show accurate prediction without hippocampal-like orthogonalization in several network families.
[Raju et al.](https://pubmed.ncbi.nlm.nih.gov/39083616/) connect aliased sensory sequences to inferred latent contexts using clone-structured causal graphs.
[Marzen and Crutchfield](https://arxiv.org/abs/1412.2859) provide prior theory for predictive compression.
Our distinction must concern the controlled information structure and functional consequences of forgetting.
Neither generic context coding nor generic objective dependence establishes novelty.

#### Existing evidence that constrains the design

- The manuscript already contains interventions and dynamics analyses.
  The [main text](Report/elife/main_best.tex), section `sec:overfold`, reports selective impairment of room decoding after subspace erasure.
  The [supplement](Report/elife/supplementary.tex), table `si:tab:swap`, reports matched-path swaps using a fixed room decoder.
  Its declared swap prediction fails across the specified conditions. A new decoder-flip analysis would repeat that endpoint.
- Selective causal use in prediction remains unresolved.
  The supplement's paragraph `Predictive value and interventions` reports the separate landmark pilot.
  Energy-matched random removals cause greater prediction damage than candidate room-subspace removal.
  That pilot does not establish a selective room-memory contribution to prediction.
- Objective-induced retention does not isolate predictive relevance from acquisition difficulty.
  Room-report supervision supplies a direct learning signal that pure prediction does not supply.
  The [existing study report](Report/overfolding_study_report.tex), subsection `Predictions and controls proposed before the pilot`, already proposes withdrawing that supervision.
  Promote that proposal rather than present it as a newly invented experiment.
- Prediction payoff depends on the information supplied to the predictor.
  The main text's retention Methods condition the worth calculation on actual future movement inputs and call it an upper bound.
  New movement predictors withhold those future inputs. Their risks cannot share that oracle interpretation without matched conditioning.
- The cue-aware pilot cannot identify room-specific replay errors.
  Section 10.8 explains why both physical rooms remain candidates throughout its offline assay.
  A physical-versus-quotient replay conclusion requires a different, identifiable contrast.

#### Ranked experiments and falsifiers

1. **Establish history-dependent prediction using existing archives.**
   Start with the registered P1 local predictors and P2 matched-input challenges in
   [the preparation registry](../map_dynamics/registries/preparation.yaml).
   Determine whether permitted history improves forecasts when the complete current inputs match.
   Use P3 to determine whether the forecast horizon changes that advantage.
   Match initial position, heading, legal action distribution, training exposure, target, and permitted side information.
   Include histories that identify the room and histories that leave it ambiguous under an exact observer.
   Include futures shared across twins and futures that differ before the declared horizon.
   These contrasts separate information availability from the predictive need for identity.
   Validate the observer on planted distinguishable and indistinguishable cases before interpreting a gap.
   If a current-input or finite-window predictor explains performance, a long-term spatial-memory account loses its functional basis.
   Do not revise frozen tests, select an endpoint using test scores, or duplicate existing campaign jobs.

2. **Test directional effects on native predictions using compatible frozen checkpoints.**
   Use connected-room histories that independently identify the actual room, followed by matched local observations.
   Query the same legal future action sequence from twin locations until their predicted physical futures can differ.
   Score the output against both correct-room and twin-room futures using the original prediction loss.
   The signed preference is twin-future loss minus correct-future loss.
   A positive preference measures correct-future discrimination; it does not by itself identify the mechanism.
   Future movement inputs must match across twins and must not reveal room identity through their realized values.
   Otherwise label the result an action-conditioned diagnostic with its narrower information set.

   First compare intact states with valid whole-state donors from matched twin histories.
   Whole-state substitution tests history dependence, without localizing a room component.
   Then test candidate subspace substitutions with same-room, energy-matched random, and displacement-matched controls fitted on training data.
   Hybrid states can leave the training distribution; displacement matching alone does not exclude that problem.
   The predicted effect is a shift toward the donor's physical future, rather than an arbitrary loss increase.
   Preserve shared local predictions as a secondary specificity check.
   Compare teacher-forced and feedback rollouts to separate conditional errors from accumulated generation errors.
   Equal-future targets must give no signed preference, and same-room donors must not produce a room-directed shift.
   A decoder flip without a corresponding native-output shift rejects the tested functional interpretation.
   Register horizons, contrasts, equivalence margins, and exclusions before evaluating new held-out paths.

3. **Separate memory acquisition from persistence under prediction training.**
   Reuse the report-withdrawal proposal in the existing study report.
   Compare prediction-trained starts continued on prediction with report-trained starts continued on the same prediction objective.
   Keep report supervision active in a capacity-reference arm.
   Use identical fresh training streams, matched continuation updates, and a common optimizer reset at the continuation boundary.
   Continued optimizer state is a separate factor if later tested.
   Fit diagnostics on training paths and evaluate fixed continuation endpoints on new paths.
   Pair initialization seeds where valid; endpoint states remain different because their training histories differ.

   Persistent identity plus better held-out prediction after withdrawal supports an acquisition or optimization explanation for baseline forgetting.
   That result would show that the pure objective admits a better memory-preserving solution within the tested protocol.
   Retained identity without a forecast benefit leaves the local-prediction explanation viable.
   Decay after withdrawal is compatible with retention pressure, but does not prove optimal compression.
   No outcome alone identifies biological synaptic learning rules.
   This experiment requires a separately versioned executable protocol and available authorized compute before launch.

#### Transfer, population activity, and the animal connection

The Rajan-related extension asks whether learned dynamics support held-out recombinations of room, local geometry, and task rule.
Compare output-only adaptation, full adaptation, and learning from scratch with matched data and parameter-update budgets.
Preserve the expanded campaign's failed output-only arms in the denominator.
The registry records a parameter-freezing defect, so those arms cannot establish transfer failure or support the intended adaptation comparison.
Even successful output-only transfer establishes reusable features, not distinct recurrent modules.
Module reuse requires a further intervention that changes the proposed component while preserving another computation.

The Peyrache-related extension asks which distinctions an internally generated population trajectory preserves.
[Peyrache et al.](https://pubmed.ncbi.nlm.nih.gov/25730672/) measure coherent head-direction population activity across waking and sleep.
[Viejo and Peyrache](https://pubmed.ncbi.nlm.nih.gov/32433538/) measure head-direction stability before hippocampal sharp-wave ripples.
Neither observation establishes room-specific replay in our networks.
Use the native physical-future test before interpreting a fitted offline decoder as replay content.
An animal prediction is conditional: after informative experience, delayed context discrimination should depend on whether future behavior requires that distinction.
That prediction needs behavioral measurements and adequate sensory-history controls in animals.
Existing field repetition cannot establish that an animal lost population-level identity information.

Population topology remains a secondary measurement with initialization, time, input, and trajectory controls.
Persistent loops do not establish attractor dynamics, grid cells, or memory use.
Recovery after controlled perturbations would address dynamics; functional output tests address use.
Keep those questions separate even when they concern the same neural population.

#### Execution and manuscript decisions

The next action is an archive compatibility audit for the native-output experiment, followed by a frozen analysis specification.
Check source revision, checkpoint availability, matched histories, action inputs, and raw targets before committing compute.
Assign one writer per output and use a bounded AWS analysis service if compatible artifacts exist.
This amendment launches no job and extends no allocation or deadline.
Do not restart the stopped query-task or context-report branches through this planning record.

Keep the broader program visible: sensory access, arena geometry, architecture, objective, learning rule, optimizer, and experience remain separate factors.
Task relevance, active checking, early experience, internal needs, and transfer remain distinct research questions.
Advance richer inputs or architectures when they discriminate a named competing account.
Scripted entities cannot support a social-cognition claim.

Use independently trained networks as replicate units, with paths and checkpoints treated as repeated measurements.
Preserve paired seed results, failed arms, censored arms, and unstarted arms.
Choose additional replication from a prospective precision target, without using test outcomes to select a favorable contrast.
The manuscript can claim a measured observer-to-representation gap under its stated assays.
A causal account of predictive memory, reusable modules, an optimal compression law, and animal mechanisms remain contingent on their respective tests.

#### Execution checkpoint

The owner authorizes execution of this plan after its preparation.
The [bounded CPU protocol](../map_dynamics/configs/protocols/symmetry_causal_followup_CPU.yaml)
reuses the archived connected-room endpoints and the original expanded-campaign transfer parents.
The core model, environment, trajectory collector, and original trainer match their archived source bytes.
Fresh split manifests record independent random streams and exact file-overlap checks against the original training bank.

The [canonical preparation registry](../map_dynamics/registries/preparation.yaml), entry `symmetry_causal_followup`, owns live status and exact commands.
It records the initial test-import problem, the contained legacy gradient-state side effect, and successful focused AWS checks.
The first scientific worker stops during S3 archival because its request content type differs from the signed value.
Its partial outputs and source remain preserved. A separately recorded attempt corrects transport and continues unfinished executions.
No model, horizon, matched-history window, seed set, or continuation update count changes.
The execution deadline stays fixed. No new instance is allocated.

Native assay eligibility and raw scores require separate interpretation.
A lack of distinguishable physical futures within the trained horizon is an unidentifiable test, not evidence against memory use.
Withdrawal scores distinguish the existing fixed report head from a refitted decoder.
The prediction-only parent's report head is an untrained reference.
All new comparisons remain exploratory; none enters the manuscript as a completed causal result at this checkpoint.

#### Evaluated results, 18 October 2026

The AWS evaluation completes under the unchanged execution bound.
The recovery worker, independent recount, refitted decoder, and summary each return exit code `0`.
The original transport failure remains preserved; the recovery changes transport without changing scientific settings.
The native-bank arrays match across attempts before their metadata merge.

24 native records pass raw verification, with every record classified `assay_unidentifiable`.
18 withdrawal branches pass checkpoint-based recount, with every branch completed.
15 corrected transfer arms pass raw-forecast recount; the complete transfer denominator retains the original 90 registered arms.
36 withdrawal endpoints complete refitted decoding.
144 decoder fits converge under the registered iteration cap.
540 method/bin cells pass independent probability-based scoring.
The [registry](../map_dynamics/registries/preparation.yaml), entry `symmetry_causal_followup.evaluation`, owns exact paths, commands, and evidence.

The table reports mean balanced accuracy on inferable room-interior states, measured after the last twin-distinguishing input.
Each cell averages the same six network seeds; paths, endpoints, and continuation branches are repeated measurements.
The decoder fits the first registered training paths and scores the held-out test paths without selection.

| Continuation | Initial hidden decoding, lag21+ | Final hidden decoding, lag21+ | Final sample SD | Final hidden decoding, lag11–20 |
|---|---:|---:|---:|---:|
| Prediction → prediction (`P_to_P`) | 0.517368 | 0.517354 | 0.007038 | 0.608801 |
| Report → prediction (`R_to_P`) | 1.000000 | 0.519524 | 0.008158 | 0.764677 |
| Report → report (`R_to_R`) | 1.000000 | 0.888077 | 0.145073 | 0.991237 |

0.542949 is the complete current-input baseline at lag21+, shared by these endpoints on the fixed test bank.
0.486267 is the hidden-state path-label control for the final `R_to_P` endpoints at lag21+, averaged across six seeds.
0.512573 is the original fixed-head balanced accuracy for those endpoints, averaged across six seeds.
The fall therefore appears with a refitted linear decoder as well as the original head.
The retained shorter-lag decoding prevents a claim that report withdrawal removes every contextual signal.
The long-lag result supports objective-dependent linear accessibility over this bounded continuation.
It does not establish absence of nonlinear information, a critical period, or an attractor mechanism.

0.000390 is the final prediction MSE for `P_to_P`, averaged across six seeds.
0.001657 is the corresponding final MSE for `R_to_P`.
0.003588 is the corresponding final MSE for `R_to_R`.
0.056156 is the repeated-observation baseline on the same test bank.
Withdrawal improves prediction from the report-trained starting point, but it does not reach the prediction-trained parent within the registered update budget.
Every branch uses the same optimizer reset; this is not exact continuation of the historical optimizer state.

−0.001315 is the mean corrected-head minus full-adaptation difference in adaptation-averaged forecast MSE, with three paired seeds.
−0.009248 is the corresponding corrected-head minus scratch difference.
Each seed first averages the fixed worlds equally; worlds and forecast offsets do not increase the replicate count.
These comparisons support reusable predictive computation under this adaptation protocol.
They do not identify reusable anatomical compartments or establish that the retained state variable causes prediction.
The comparator values reuse the earlier raw-verified scores, and the original failed-head rows remain in the archive.

The native intervention adds no causal-use result because its valid matched queries have no differing futures within the trained horizon.
We preserve that identifiability failure without extending the horizon or changing eligibility.
The decoder uses one registered linear fit across fitting lags; more specialized or nonlinear readouts remain untested.
The path-label control is one fixed permutation per split, not an estimated null distribution.
The eligible test data share the same fixed paths across networks, so seed uncertainty does not measure generalization across environments.
The short-lag bins contain fewer eligible paths than the long-lag bin; all counts remain in the raw summary.

The fixed-head probabilities produce normalization warnings after float32 probabilities are stored as float64.
8.940697e−8 is the measured maximum probability-sum error across the saved fixed-head arrays.
Independent scoring reproduces the recorded values without renormalizing or changing any gate.
No pixel-level, trajectory-level, or seed-level p-value is reported.

The source is `/var/tmp/manas-symmetry-causal-20261018/analysis/evaluation_summary.json` on the existing AWS host.
`analysis/summarize.py` writes that file from the raw recount and decoder outputs, with source hashes and every seed value.
The archive is `s3://pythia-fork-experiments-434457397267/capstate/acq/overfolding/symmetry_causal_followup_20261018/analysis/evaluated.tgz`.
The full worker and recount commands remain in the registry and archived status files.

For the symmetry paper, the next priority is a prospectively identifiable native-prediction intervention, with its horizon fixed before outcomes.
Independent arena replication follows to test whether the withdrawal contrast generalizes.
Lag-specific or nonlinear decoding follows to bound the current readout limitation.
These remain proposed experiments, not additional authorized launches.


### 10.10 X0–X5 evaluation and paper boundary (2026-10-18)

The new campaign adds a measured learning failure and a task-demand comparison; it does not establish the proposed causal memory mechanism.
549 registered records complete execution under the frozen protocol.
1 historical replay record remains blocked by missing exact checkpoints.
No records remain active, failed in execution, censored, or unstarted.
The [preparation registry](../map_dynamics/registries/preparation.yaml), entry `full_program_campaign`, retains every denominator and verification command.
These findings are exploratory. No test scores select an endpoint, seed, retry, or protocol revision.

#### Task relevance and sensory prediction

The table reports final accuracy at the longest fixed cue age, 64 transitions.
Each row uses the same three paired network seeds.
All other fixed ages remain in `interpretation_v1/core_seed_table.json`; the longest age is not a selected optimum.

| X1 objective and task | Trained response accuracy | Refitted linear context accuracy | Stored sensory MSE |
|---|---:|---:|---:|
| Sensory prediction | Not trained | 0.500000 | 0.003731 |
| Joint prediction and shared response | 1.000000 | 0.500000 | 0.016154 |
| Joint prediction and context-dependent response | 0.500000 | 0.500000 | 0.012083 |
| Shared response | 0.994792 | 0.500000 | 0.079288 |
| Context-dependent response | 0.500000 | 0.500000 | 0.079578 |
| Direct context supervision | 0.500000, context head | 0.500000 | 0.080366 |
| Direct context-dependent response supervision | 0.500000 | 0.500000 | 0.079459 |

0.041346 is the repeat-observation sensory MSE in these same cells.
0.500000 is the current-input context baseline in these same cells.
The supervised context head predicts context; the other trained actors predict task responses.
The sensory error includes current-observation reconstruction and future offsets, rather than a single long-range forecast.
Its aggregation reproduces stored per-trial errors; independent forecast reconstruction is not performed here.
The refitted shared-response readout of the predictive parent scores 0.875000 at this age.
That readout differs from a trained actor and does not require context identity.

Shared-task competence separates response learning from the failed context-dependent endpoint under this protocol.
The failed direct-supervision controls prevent a capacity-rescue or objective-specific forgetting claim.
Chance linear decoding does not establish absence of nonlinear information or architectural incapacity.
X1 initialization checkpoints exist, but initialization probes were not recorded for this recount.
A dedicated context-blind trained baseline was not recorded.

#### Population activity, checking, and experience

0.268727 is the predictive parent's mean saved longest H1 lifetime after training, across three seeds.
0.101745 is the corresponding initialization value.
0.038998 is the final marginal-shuffle reference.
H1 lifetime measures persistence of loops across distance thresholds, using the diagnostic's normalized activity distances.
These are seed-level summaries of saved topology outputs, not an independent topology replay.
Initialization already contains loop persistence. Time-matched spatial nulls and time-mean residual controls remain unmeasured.
Neither these loops nor zero-input persistence establishes attractors, grid cells, replay content, or behavioral memory use.

4.885415 is the predictive parent's mean held-out squared error for the population-dynamics model of finite perturbation log gain.
4.250409 is the cue-age-plus-interference comparator, across the same three seeds.
The population descriptor does not improve the mean error in this condition.
Finite perturbation gain is not information loss or response accuracy.
All arm-specific seed values and contrasts remain available, without selecting a favorable arm.

48 active-checking learners fail the frozen competence criterion.
Axis fitting identifies a direction in 24 prescribed-history cases; the other 24 remain `assay_unidentifiable`.
This status does not turn unmeasured interventions into measured null effects.
Feedback continues prediction learning on frozen-policy experience and then measures diagnostic decoding.
There is no subsequent behavioral rollout establishing full policy–representation development.
The active task also changes population size, action space, and actor-critic procedure relative to the forced-route task.
Those changes prevent attribution to autonomous experience alone.

0 common-phase branches meet the frozen validation criterion, out of 36.
0.9 is the required response accuracy at every fixed cue age.
The 9 prediction-only pretraining records have no trained behavioral actor, so their unmet criterion fields are not behavioral failures.
Common-phase `validation_0` contains pretrained weights; it is not random initialization.
Experience-order differences under this learning failure cannot establish a critical period or irreversible development.

#### Physical transfer and prospective predictions

0.500000 is the final parity-response accuracy in every 405 adaptation curve, including head-only, full, and scratch modes.
0.500000 is the majority-response baseline in every evaluation.
1.000000 is the saved history observer accuracy in every evaluation.
The recount rescored saved observer choices; it did not replay the history filter.
Scratch failure prevents attribution of this failure to pretraining or negative transfer.
Parity behavior remains separate from refitted full-room decoding at the saved pre-query endpoint.

81 untouched prediction rows pass recorded ordering, descriptor, initialization-hash, and split checks.
0.500000 is their adaptation-error outcome in every row.
Predicting a constant failure level does not establish population-based discrimination between transfer outcomes.
The size and cue-age inputs are constant across these layouts; matched routes also keep path length constant.
The prospective checks compare recorded hashes and descriptors, without independent checkpoint reconstruction.
The separate scale seed changes landmark layout relative to development baselines; the frozen matrix omits a baseline-valued scale case.
Comparisons against development therefore cannot isolate a scale effect.

The campaign supports a bounded negative result about learning under the tested conditions.
It does not add an established causal memory mechanism or a validated prospective transfer mechanism to the symmetry paper.
The first next step is a prospectively registered competence study with a successful long-delay positive control before extending this matrix.
Independent arena replication follows after competence; time-controlled population analysis follows after task-relevant memory is established.
These are ranked proposals, not authorized new launches.
Scripted entities cannot establish social cognition, and network seeds remain the replicate units.

#### Sources and closeout

`recount_full_program_core.py` and `recount_full_program_transfer.py` each return exit 0 on the existing AWS CPU host.
The combined focused command `PYTHONPATH=src python -m pytest -q tests/test_full_program_core_recount.py tests/test_full_program_transfer_recount.py --tb=short` returns 17 passed.
Earlier RED logs and the incorrect synthetic expectation in GREENv1 remain preserved; the corrected test changes no scientific scorer.
The summary command is `/var/tmp/manas-symmetry-settings-20261018/venv/bin/python /var/tmp/manas-map-program-20261018-bf7a/analysis_evidence_v1/summarize_v1.py`.
It writes `analysis_results_v1/interpretation_v1/{summary,core_seed_table,transfer_seed_table,X4_criteria}.json` on that host.
`summarize_limits_v1.py` writes `limitations_audit.json` beside them and preserves inapplicable pretraining fields separately.
The registry records the exact frozen source hashes, full commands, terminal statuses, and archive exit evidence.
The archive is `s3://pythia-fork-experiments-434457397267/capstate/acq/overfolding/full_program_20261018_bf7a/analysis/evaluated_v1.tgz`.
Its receipt is `analysis/evaluated_v1_receipt.json` under the same campaign prefix.
Upload and readback return HTTP200, with matching size and SHA256 and no missing required members.
The dedicated instance is terminated, and AWS reports `InvalidVolume.NotFound` for its root disk.
The shared CPU host remains running. This campaign monitor is deleted. Final billing is not reconciled.


### 10.11 Environment, memory, and behavior synthesis (31 October 2026)

The existing [research report](Report/overfolding_study_report.tex) now integrates the environment-to-representation-to-memory-to-value/behavior chain.
Its historical approximate-symmetry body remains verbatim; the new synthesis labels separate studies and evidence limits.
`analysis/replot_environment_memory.py` regenerates nine empirical plates from 46 local source files.
Source hashes, per-panel filters, denominators, derived tables, and limitations are recorded in `outputs/environment_memory/provenance.json`.
The source tables were not changed. There was no training, checkpoint inference, or decoder refitting.

`analysis/environment_memory_theory.py` exactly enumerates a separate illustrative context/control problem.
Perfect future sensory prediction is compatible with either remembering or dropping a cue that determines a later action.
An informative cue and independent noise have equal observation entropy but different context information gain.
This example is a derivation, not a new trained-network or animal result.

The replot preserves two-goal failure, the failed graded report-rate predictions, censored path measurements, and larger-room prediction failure.
The original retention table has a low position-quality value for translation seed 26; the independent common-probe table does not share it.
This discrepancy remains unresolved without checkpoint-level records; the outlier was not removed.
Door panels show local lag-cell summaries, not a regeneration of unavailable movement-matched raw records.
Intrinsic motivation is a proposed policy extension, not a measured explanation of these predictors.
The report distinguishes passive prediction, supervised report targets, intrinsic action rewards, and extrinsic rewards.

### 10.12 Physics of map formation and circuit mechanisms (31 October 2026)

Section 6 of the [research report](Report/overfolding_study_report.tex) adds a dynamical account of
cue writing, propagation, and decision access, plus four falsifiable hypotheses linking these to
learning, internal state, policy, and offline dynamics. Eleven additional bibliography entries draw
on twelve checked primary sources, including the already cited Levenstein preprint. The detailed
evidence ledger is `outputs/environment_memory/physics_literature.json`. CURBD is now cited as
the peer-reviewed 2026 Neuron paper; its fitted currents need not be causal or synaptic.

`analysis/replot_map_dynamics.py` reads 30 saved source files and produces plate 10 plus seven
derived tables. All 40 open-arena networks show slower map-tangent than matched-normal decay,
with negative reported finite-time exponents in both. The nominated translated-room local
timescale account fails in all eight networks: decoder half-lag mean 14.62 steps versus local
perturbation e-fold mean 2.38, compared with 2.45 for matched random directions. These are different
observables; their mismatch is not a general impossibility result for transient memory.
With cue-controlled heading decorrelation, multiple sampled stable endpoints fall from 38/120
and 27/120 to zero under the two fixed-input variants, while mean room decoding remains
0.998/0.995. Six paired networks give exact signed-rank probability 0.03125 for each variant,
without multiplicity adjustment. The test concerns training statistics and declared clamps.

The audit preserves additional failed criteria and corrects interpretations: only 31/160 baseline
identical-input rotation probes meet the strict room-pure two-basin criterion; local TwoNN
dimension cannot establish context collapse, and all 192 heading-specific estimates miss the
declared absolute 2–4 range. The specified raw-weight low-rank criterion fails in eight networks.
The older July trajectory script reuses a consumed input with the stored post-input state, so its
claimed next-input alignment is unsupported. The historical note now carries a correction banner.

`analysis/map_dynamics_physics.py` generates plates 11–12 from exact constructed systems:
nonnormal transient gain, unstable products of stable one-step spectra, feedback-dependent
joint stability, and equal stationary occupancy with opposite probability currents. Analytic checks
pass. These are logical examples, not new RNN, replay, animal, or training results.
The prior integrated section and historical report body remain verbatim. New source hashes,
artifact checks, build status, and focused-review findings live in `outputs/environment_memory/physics_checks.json`.

### 10.13 Representational organization across learning and interaction (31 October 2026)

Section 7 of the [research report](Report/overfolding_study_report.tex) develops a method for
comparing environmental and neural geometries on matched histories and held-out conditions.
A new chain-rule method attributes local pair-distance deformation to the actual optimizer step;
a separate analytic response passes a finite-difference check. Applying it to the RNN remains proposed.
`analysis/representation_geometry.py` regenerates three plates from five saved result tables and
a separate exact transition reference. No training, checkpoint inference or topology refitting occurs.

- Full-hidden-space folding ratios across ten networks per condition average 0.457 (symmetric axis),
  1.872 (asymmetric axis), 2.083 (parity), and 2.675 (full). A separate robustness table uses a
  different estimator and is not pooled with these numbers.
- Full-population position-mean distance agreement with maze shortest-path distance improves
  from initialization to 80,000 updates in all 32 topology networks. This is descriptive metric
  organization; additional input, Euclidean and sham controls are needed beyond the initialization comparison.
- Known-code topology calibration is 15/45 for PCA6, 40/45 PCA20, 39/45 Isomap6, 44/45 Spectral6.
  These are 45 reference codes, not networks. The same 16 final networks yield 5/16, 9/16, 8/16, 9/16.
  Pipeline choice includes distance metric as well as embedding. Missing matched spectral-init
  results prevent claims about when spectral topology appears.
- Excluding 16 proxy rows gives 160 true room-development rows, 2 arrangements × 8 networks × 10
  checkpoints. Uncentered kernel participation ratio reaches 3.43/3.33 while room-differing
  variance reaches 0.435/0.000289. Overall dimension and context-specific organization dissociate.
- The exact 144-state doorway reference preserves coordinates and uniform stationary occupancy.
  Pair shortest-path distance changes 1→15; at discount 0.95, normalized successor-feature distance
  changes 0.196→0.375. Full-state targets are analyst-only; backup iteration is not a neural
  learning timescale. This is a construction, not a fitted predictive-network finding.

The bounded local data inventory and source hashes are in `geometry_data_audit.json`; results,
paired tables, reference arrays, eight primary sources, and current report checks are under
`outputs/environment_memory/geometry_*`. Only selected rate maps and final PCA illustrations
are local; no complete hidden trajectories or checkpoints were found in the audited scopes.

### 10.14 Executed local training and controlled worlds (31 October 2026)

The user authorized local training after the geometry-method extension. The new lightweight
range-sensor suite has nine worlds, all sharing 81 locations and a common movement backbone.
One/two-door movement is crossed with one/two-door appearance; other contrasts cover an open
grid, branching, added loops, retexturing and removal of texture variation. It is not MiniGrid vision.

Three frozen exploratory cohorts completed 54 models: nine worlds × two models × three seeds.
Every model ran 600 updates; checkpoints 0/100/300/600 give 216 complete local records with
weights, optimizer/RNG, fitting/testing inputs and all hidden units. Four independent histories per
location define each fitting/testing bank; those physical paths match across worlds. The current-input
control has 21,064 parameters versus 20,392 for the 48-unit GRU. Both forecast three sensory steps;
future actions enter the forecast branch only. All 54 validation losses improve over initialization.

- GRU prediction MSE and coordinate R² exceed the matched current-input control in 27/27 pairs.
- Branching GRU coordinate R² averages 0.601 but fitted-controller goal reach is only 12.5%.
  Adding loops changes the task and raises the descriptive reach rate; cross-world starts are not
  identical because distance-based eligibility differs, so this is not a matched-start causal result.
- At fixed one-door connectivity with no texture variation, GRU MSE 0.0168 and R²0.582 beat
  control 0.0257 and 0.385, yet goal reach is 56.25% versus 75%. All three seeds share that routing order.
- The untrained open-world GRU already reaches 100%; high final routing alone is not a learning effect.
- Exact matched-appearance probes give identical untrained hidden states. Final GRU CKA remains
  about 0.988/0.992 across transition contrasts, and graph-preference difference-in-differences
  changes sign. Strong connectivity-specific geometric organization is not established.
- A post-hoc readout-support audit reproduces all 18 original outcomes, then replaces one of four
  fitting histories per location with a reset example, keeping sample count and labels fixed.
  Aliased-world GRU reach changes 56.25%→59.38% with one seed worse; no consistent rescue.
  Full navigation hidden trajectories are saved.78/84 failed branching-GRU trials occupy at most
  two distinct locations in their last 32 steps, a behavioral pattern rather than an attractor proof.

Navigation uses ridge-fitted oracle action-value targets on all locations in the same world, not
RL or unseen-world transfer. Corner goals may admit local heuristics. Finite realized occupancy
is not exactly matched even though every world has uniform stationary occupancy. The three cohorts
were added sequentially after earlier outcomes; no seeds or per-model budgets were expanded.
The initial protocol's terminal-only wording did not describe intermediate coordinate scoring;
that deviation is preserved, with all checkpoints/terminal models retained and no test selection.

`experiments/local_worlds_pilot.json` replays all nine worlds. Original campaign records, source
snapshots, three initial engineering failures, and the separate readout audit remain under
`outputs/local_worlds/`, indexed by `campaign_index.json`. `analysis/local_world_results.py`
recomputes tables/figures and independently checks saved coordinate scores and trajectory splits.
Nineteen focused tests pass, including streaming equivalence and optimizer-checkpoint continuation.
Report section 8 adds these results while preserving prior extensions and the historical body.

### 10.15 Animal-modeling objective and information distinctions (31 October 2026)

The owner clarifies the governing goal: explain animal learning and behavior with simple
mechanisms, interpret animal experiments, propose discriminating experiments, and evaluate
AI transfer separately. The current priorities live at the start of [the program](program/PROGRAM.md).
Root [project instructions](../AGENTS.md) preserve this direction across sessions.

The owner's subsequent clarification keeps this as one research axis. The broader program
also concerns dynamics, architecture, learning and geometry. Depth and rigor apply to every
branch; the proposed animal-assay sequence does not determine every next experiment.

Report section 9 adds analytical and design clarification, not new experimental evidence.
It distinguishes fixed random landmarks, episode-specific remapping, independent noise,
and sensory aliasing. The pilot's random colors are fixed per location. Squared-error
prediction learns conditional means; a constant optimum does not imply hidden-state collapse.

A common-distribution, fixed-decision Bayes-risk decomposition separates unavailable
evidence, lost evidence, and suboptimal policy use. Restricted fitted decoders do not estimate
those exact terms. Sequential policies require a separately declared continuation/distribution.
Need effects on perception, recurrence, and policy/value are competing mechanisms. Animal
choices, delay errors, checking, uncertainty calibration, and selective interventions define
the proposed comparisons. No animal dataset is fitted and no new training is run in this amendment.

### 10.16 Flat-arena initialization and representation development (1 November 2026)

The owner selects representation development through experience as the active study.
The first experiment isolates recurrent initialization in a fixed flat arena, before
changing geometry or introducing a structured spiking model. The maintained design and
biological interpretation are at the start of [the research program](program/PROGRAM.md).

**Executed comparison.** `experiments/initialization_development.json` freezes 36 instances:
three recurrent structures (random, orthogonal, identity), two gains, three weight seeds,
and two independently crossed experience streams. A 48-unit ReLU RNN has 11,032 parameters.
Every instance completes 600 updates, with six checkpoints including initialization.
All other initial parameters match within weight seed; recurrent Frobenius norms match
within gain. Spectral radius and singular spectrum are measured rather than matched.
The same training stream serves every arm at a given experience seed. Fixed validation
and disjoint physical fitting/testing histories serve all arms. No checkpoint is selected.

The immutable run root is
`outputs/local_worlds/local-worlds-campaign-20261101T013425-388f9427/`.
`analysis/initialization_development.py` independently recomputes all 216 coordinate scores,
checks matching parameters and streams, and reloads the final weights for noise/occlusion
tests. Raw source snapshots, optimizer states and full population activity remain available.
Derived tables and figures live in `outputs/local_worlds/initialization_analysis/`.

**Bounded findings.** The following are descriptive means of six crossed instances per
condition, not six independent weight-seed replicates or evidence of an optimal prior.

| Initialization | Initial coordinate $R^2$ | Final coordinate $R^2$ | Validation-loss AUC per update |
|---|---:|---:|---:|
| Random, gain 0.5 | 0.5153 | 0.7827 | 0.10631 |
| Random, gain 1 | 0.3975 | 0.7840 | 0.10631 |
| Orthogonal, gain 0.5 | 0.5068 | 0.7806 | 0.10614 |
| Orthogonal, gain 1 | 0.3695 | 0.7800 | 0.10666 |
| Identity, gain 0.5 | 0.6198 | 0.7990 | 0.10591 |
| Identity, gain 1 | 0.7293 | 0.7324 | 0.10888 |

The stronger identity initialization starts with more accessible position information,
but the weaker identity condition finishes higher in every matched weight/stream cell.
The gain-one learning curve is nonmonotonic. This demonstrates why initial representation
and acquired representation must be distinguished; it does not establish a universal
relation between persistence and learning speed. The fixed optimizer and finite budget
remain part of the comparison.

All 36 reach the declared sensory-loss criterion. None confirms coordinate $R^2$ at least 0.8
at two successive recorded checkpoints; these acquisition times remain censored. A final
point above 0.8 is not retrospectively treated as a sustained crossing. Validation AUC is
unsmoothed. Input-frame presentations and optimizer updates are recorded separately from
any interpretation of animal learning time.

Activity-field counts, areas and threshold sensitivity use nonnegative model activity.
High cross-history tuning consistency already occurs at initialization. Single-unit maps
can change while coordinate readouts improve; consistency across histories is not the
same as temporal stability on identical repeated input. The illustrative unit index is
fixed rather than selected by spatial tuning, and all units remain in the tables. This
is not a validated biological place-cell classifier or a claim of cognitive-map necessity.

Noise and sensory occlusion lower fixed-readout position quality. Occlusion begins after
eight observed frames, retaining previous action and realized movement. It is a sixteen-frame
runtime evidence-loss test, not forgetting of learned weights across days. A post-hoc
support diagnostic evaluates two new 1,024-path uniform-action banks; both the original
frozen readout and a refitted readout are reported. The refit has more examples than the
original 324-path fitting bank, so this is not an isolated causal effect of probe distribution.
The gain-one identity condition remains the lowest group on both supplemental readouts.

**Estimator correction.** The legacy `analysis/init_speed.py` smoothed loss with zero
padding. A constant loss of one could appear to cross a target of 0.7 at the boundary.
The implementation now preserves constant edges, validates clocks, and accepts an explicit
criterion. Historical `speed_init.csv` and `speed_kaiming.csv` remain unchanged and require
raw-log recount before their rankings are reused. No corrected historical ranking is claimed.

**Verification and limits.** Forty-three focused tests pass, including planted activity
fields, censored acquisition, crossed-factor controls, stream equivalence, checkpoint
continuation and initialization matching. Coordinate recount matches exactly; recomputed
prediction loss differs by at most $1.5\times10^{-8}$. All workers record zero new swap; maximum tracked
training MLX peak is about 8.9 MiB, excluding host/Python memory. One fixed arena, three weight
seeds and two experience streams limit generalization. The first analysis invocation hit a
NumPy API incompatibility in trapezoid integration; the corrected calculation is explicit,
and no training run was repeated. LIF learning, arena-factor effects and long-term interference
remain unexecuted branches, with comparisons specified in the program.

### 10.17 sRSA, initialization dynamics, and later learning (1 November 2026)

**Criterion amendment.** The owner specifies $\mathrm{sRSA}>0.6$ as the operational map
criterion. Coordinate $R^2$ remains a different assay; the frozen original protocol and
its failures remain intact. `experiments/initialization_characterization.json` defines
canonical Spearman correlation of cosine neural distance with Euclidean physical distance
on 1,024 fixed unaveraged held-out states. Position-balanced states, endpoints and position
means are sensitivity assays. They do not replace a failed primary score. The analytical
Gaussian place code scores 0.9980 and matched random activity scores 0.00037; these calibrate
the assay and are not trained networks. Current observations score 0.1053 on identical samples.

**What was initialized.** The local pilot changes only recurrent structure and gain.
All input/head parameters match within weight seed; all trial states start at zero.
The same Frobenius norm does not imply matching spectra or matching computations.
The raw gain-one iid matrix has mean spectral radius 1.083 but operator norm 1.941;
identity and orthogonal matrices have both norms one at initialization. The independent
legacy archive contains eight reported seeds for each of ten recurrent variants: identity
component, random gain, orthogonal, and Kaiming changes. Those historical speed rankings
still need raw-log recount after the smoothing correction; they are not current evidence
for a best prior. Generic clustering, Dale constraints, intrinsic leak/adaptation, input
alignment, nonzero trial states and developmental pretraining remain distinct unexecuted
initialization interventions, with matched controls specified in the program.

**Initial characterization.** `analysis/initialization_characterization.py` reads all 216
saved checkpoints and measures circuit spectra, non-normality, learned-change participation
ratio, spatial geometry, constant-input residuals and same-input perturbation recovery.
The mathematical cell reproduces saved trajectories within the frozen tolerance.
At update 600, two of 36 instances exceed the primary threshold. Both are identity/gain-0.5,
experience stream 101, weight seeds zero and one. Their scores are 0.6150 and 0.6241.
Neither has a preceding passing checkpoint. Their position-balanced scores are below 0.6;
this sampling sensitivity prevents a distribution-independent map claim.

| Recurrent initialization | Mean initial sRSA | Mean sRSA at 600 |
|---|---:|---:|
| iid, gain 0.5 | 0.1353 | 0.5172 |
| iid, gain 1 | 0.1509 | 0.5282 |
| Orthogonal, gain 0.5 | 0.1244 | 0.5543 |
| Orthogonal, gain 1 | 0.1327 | 0.4994 |
| Identity, gain 0.5 | 0.2335 | 0.5691 |
| Identity, gain 1 | 0.3158 | 0.4527 |

These are means of six crossed instances in each condition, not six independently sampled
weight priors. The separate open-arena GRU and current-input families do not exceed 0.6
at their endpoints under this assay. They are reference scores, not matched architecture
comparisons. Outputs are `outputs/local_worlds/initialization_characterization/`.

**Later learning intervention.** The new protocol `experiments/late_learning_rules.json`
is registered before execution and keeps all 36 parents, including failures. Each starts
at update 600 with restored weights, Adam moments, update clock and random states, then
receives 1,400 identical subsequent minibatches within a parent triplet. Full BPTT retains
temporal gradients; one-step credit detaches each previous recurrent state while keeping
the same forward dynamics; head-only learning freezes the encoder and recurrence. All end
at update 2,000, with five common checkpoints. The 108 branches are dependent continuations
of 36 parents. They are not 108 independent initializations or a comparison from naive states.

| Later learning | Mean sRSA at 2,000 | Primary passes / 36 | Newly passing parents | Mean coordinate $R^2$ | Mean prediction MSE |
|---|---:|---:|---:|---:|---:|
| Full temporal credit | 0.4946 | 1 | 0 | 0.8215 | 0.08191 |
| One-step temporal credit | 0.4287 | 0 | 0 | 0.7630 | 0.08257 |
| Frozen representation, plastic prediction head | 0.5202 | 2 | 0 | 0.7765 | 0.08740 |

All branches start with mean sRSA 0.5202 and coordinate $R^2$ 0.7765. No previously failing
parent crosses the primary threshold at any later saved checkpoint. Both initially passing
full-credit branches also pass at 800; one falls below by 1,200. The sole final full-credit
pass is 0.600478, close to the threshold. The frozen-representation passes are preserved
exactly by construction. Their persistence is a control result, not evidence that freezing
is the best learning strategy. One-step credit gives lower final sRSA than full BPTT in
35 of the 36 matched parents. The descriptive mean paired difference is -0.06592;
crossed seeds and the single arena limit generalization.

Full-credit coordinate decoding improves while sRSA decreases. Lower prediction error also
does not guarantee higher sRSA. This establishes a dissociation between these measured
quantities in this pilot. It does not show that all spatial information is lost, that an
agent navigates worse, or that animals use the same learning mechanism. The primary
criterion remains failed for most instances. Averaging activity by location would change
the final full-credit count from one to six, so assay definitions materially affect the claim.

**Settling is separate.** Many networks settle under constant valid input before training,
when sRSA is low. At the final checkpoint, the mean fraction of tested starts confirming a
near-fixed residual within 128 steps is 0.943 for full BPTT, 0.914 for one-step credit and
0.970 for frozen representations. Raw recurrent spectral radii exceed one while most tested
trajectories settle. Finite-time Jacobian gains can exceed one while the tested finite
perturbations later shrink. These are trajectory-conditioned finite probes, not proofs of
an autonomous attractor, an asymptotic stability theorem or a long-term memory mechanism.

**Evidence and verification.** The immutable continuation root is
`outputs/local_worlds/local-worlds-campaign-20261101T021401-83ba7079/`.
`outputs/local_worlds/late_learning_analysis/` contains all 540 checkpoint scores, individual
crossings, paired differences, clamped/driven curves, raw-score sensitivity, readout tables,
source snapshots and figures. `analysis/late_learning_rules.py` verifies parent weights and
activity, optimizer clocks, matched experience RNG states, and bitwise unchanged head-only
representations. Fifty-three focused tests pass across the MLX and scientific Python
environments. No new swap is recorded. Initial NumPy matrix multiplications emit FP-status
warnings after LAPACK despite bounded weights; an independent explicit-contraction recount
matches all 540 non-normality values within $2.8\times10^{-16}$. The final implementation uses
explicit contractions and reruns the scoring without those warnings. Training is not repeated.

**Scope of learning rules.** One-step credit still uses instantaneous backpropagation.
It is not e-prop, Hebbian learning, STDP or a biologically local rule. An eligibility-trace
or spiking comparison remains unexecuted. The primary literature and its checked scope
are in the citation ledger. These results motivate testing whether the predictive objective
preserves the desired spatial relations under fresh probes, rather than assuming a larger
training budget must produce them. No animal data, policy intervention or interference
protocol is represented by this continuation.

**Training-duration clarification, 1 November.** The 600-to-2,000 continuation is an
early-training experiment. Its null acquisition and declining sRSA do not establish
asymptotic failure or a persistent initialization ranking. The earlier initialization
runner specifies 80,000 optimizer updates with batches of eight and 200-movement-step
trajectories. This does not establish a universal 60,000-update minimum, but it prevents
using the short pilot as evidence about long-run behavior. The previous interpretation
that an objective explanation should precede a duration test is withdrawn.

`analysis/training_experience_audit.py` reconstructs both complete short-pilot training
streams and verifies exact terminal RNG-state matches. It measures approximately 10.46
unique locations per 24-frame training history and 28.8% stationary transitions. The
common-backbone diagnostic histories visit 4.88 locations and have 60.4% stationary
transitions. Balanced endpoints do not make their temporal distribution or full timepoint
occupancy match training. The existing uniform-action test bank is closer to the training
policy. The declared primary assay remains unchanged; its result is scoped accordingly.
The audit, archived source and hashes live in `outputs/local_worlds/training_experience_audit/`.
No new network training is performed in this clarification.

The program now specifies a proposed duration comparison through 80,000 updates, retaining
all 36 full-credit parents and including a 60,000-update checkpoint. The same sampler must
be retained to isolate duration. Longer histories and heading-persistent exploration are
separate factors. No new training endpoint or long-run result is claimed.

### 10.18 One account of the whole record (26 November 2026)

Scope. This section reads ledger sections 1 to 94 and this register as one body of work. Four readers extracted every result with its status. I checked the numbers quoted here against the ledger text. No new computation is in this section. It is interpretation: each principle names the evidence for it, the evidence against it, and the test that could break it. External sources marked "not opened" were not read in this session and need a check before any paper use.

Question. A recurrent network learns to predict its next egocentric views. What does its state keep about the world, for how long, and what decides it?

#### Principle 1. The state starts at what the inputs can distinguish, and training refines it

- The fold follows the invariance of the head-direction input, not the information in the world: 0.967 (full heading) against 0.501 (axis heading), n = 10 (ledger 2.1). The four-way case sits at the 1/|G| floor, 0.248 against 0.25 (ledger 2.2).
- The fold is present before training. Untrained networks already have off-quotient mass 0.62 (ledger 31). Place tuning is present at step 0 in 0.742 to 0.876 of units in 70 of 70 networks, so the word "emerge" is refused for every property (ledger 58).
- The trained state is a contracting, input-driven map. Leading Jacobian modulus 0.848 and current-input variance share 0.784 over 3,836 networks (ledger 57). Pose explains 0.89 to 0.90 of state variance, and the same-pose history displacement is 0.0000 after 20 steps in 23 of 23 groups (ledger 84).
- Theory. A contracting recurrent network driven by discrete inputs organises its states by the recent input suffix (Markovian architectural bias, Tino, Cernansky and Benuskova 2004; read by ledger 84 agent L). The ideal predictor keeps the causal-state partition of the past (computational mechanics, Crutchfield and Young 1989; predictive state representations, Littman, Sutton and Singh 2002; both not opened). The networks sit between the two: the folded causal-state machine has 1,279 states against 2,557, with agreement ARI 0.42 to 0.54 (ledger 2.9).
- Animal side. Rats show partner fields in parallel compartments, 0.307 against shuffle 0.090, 9 rats (ledger 2.15). This is the strongest model-to-animal match in the record.
- Against. Rats separate look-alike compartments with experience; the networks do not. The Carpenter twin failed: repetition rises over training in 10 of 10 networks, and r_junction < r_none in 1 of 5 pairs (ledger 38). A clone-structured graph (CSCG) separates where the network repeats: repetition 0.086 against 0.849 (ledger 38).

#### Principle 2. Prediction keeps a hidden context only where coming views will reveal it

- Room identity decays with half-lag 14.6 steps (ledger 2.9). At the door, where the room matters later, prediction alone keeps nothing: G is -0.001 at horizon 13 and -0.002 at horizon 20, n = 6 each (ledger 64). A memory given by report training is lost when report training stops: RP G 0.001, 6 of 6 below 0.1 (ledger 76).
- Holding is local and selective. The state holds the room within about three moves of a view that reveals it (ledgers 84 and 87; G1 holds in 24 of 26 world cells, outside the maze the bar is not met). Place sets the reach, not the forecast horizon (ledger 92). An independent recompute reproduced the direction of selectivity but not its size (ledger 93).
- A report objective changes the mechanism. Tail retention is 0.990 against 0.021 (ledger 2.10). The held code is one translation of the map, which explains 96.4% to 98.1% of the displacement energy (ledger 68). Recurrent feedback holds it: clamping the room coordinate removes it, and crossed edits invert the room labels in 10 of 10 networks (ledger 77).
- Reading. Next-view prediction yields a filter of recent input, with memory only where the forecast pays for it within a few steps. A held, location-independent context code needs a training signal that pays for it at the time it is needed.
- Animal side, against. In Harland et al. 2017 data, compartment identity in rats stays near 1 at all times since entry (late alpha 0.73 to 1.08, seven rats), while network identity decays (ledger 41, workstream H). Rats keep what the networks lose.

#### Principle 3. The training signal per distinction sets what is kept, not its value to an ideal observer

- For. Raising the loss weight of a cue raises its retention: +0.461, 9 of 9 seeds, Holm p 0.0059 (ledger 38). Extended training raises it (ledger 38). Across modes, log learning time falls with log value, slope -0.410 (wall) and -0.365 (odour), n = 12 seeds (ledger 39). Raising one cue weight slows the other modes: 51 of 51 non-cue modes fall, -0.069 (ledger 39). Any report rate of 0.8% or more already gives retention 0.668, so retention is a step function of the report rate, not a graded law (ledger 2.12).
- Against the value version. Exact information value does not predict retention. Landmark worth gives Spearman 0.0, n = 12 (ledger 2.14). The registered L4 value test failed on cohort A (ledger 38). Separation against exact worth gives -0.132 against a bar of -0.3 (ledger 44). The two-factor value-and-delay account is not supported (ledger 39).
- Correction (26 November 2026, ledger 103): the line above overstates the case. Across worlds, the mean prediction-loss value of a latent over all steps does predict the hold ratio: Spearman 0.854, n = 15 worlds (ledger, all-steps value, latch/value_all), and 0.904 with per-network rho (ledger 103). The failures above are within-family sweeps (payoff, contrast, landmark worth) and anchor-level statistics. Value measured as the loss reduction the latent gives is a form of payment, so this supports principle 3 across worlds and leaves the within-family failures unexplained. Usable value (V5 times step-0 linear decodability) gives 0.968 but fails the registered rule (gain 0.064 [-0.055, 0.279] against a bar of 0.2); its partial over V5, 0.835, rests on the 5 M6 worlds that share one geometry (0.432 without them, post hoc). The 15 worlds are not independent.
- Reading. These networks keep what the optimiser is paid for in gradient, at a speed set by that payment. The report payoff is 337.5 times the predictive payoff per event (ledger 2.13), which explains why a small report rate is enough. This is the "rational about what it can afford" framing in a precise form: the budget is gradient and training time, not information.
- Theory. In deep linear networks each input-output mode is learned in a time inversely related to its strength (Saxe, McClelland and Ganguli 2014; opened by the theory agent). The measured slope is -0.37 to -0.41, not -1, so the linear theory predicts the order but not the rate.
- Scope limit. All of this is under RMSprop. Its second-moment normalisation is the leading candidate for the cross-mode slowdown (ledger 39). A different optimiser could change the law.
- Update (ledger 98, register tests; 26 November 2026). Retrained with SGD and Adam, seeds 20-24: the non-cue modes still lose gain in 5 of 5 seeds under each optimiser (SGD -0.020 to -0.285), so RMSprop normalisation is not a necessary cause and that candidate is withdrawn. The retention gain from a raised loss weight holds under Adam (+0.255 to +0.407, 5 of 5) and in 3 of 5 SGD seeds. What carries the competition is not identified.

#### Principle 4 (exploratory). Rule changes enter the recurrent dynamics first; spacing follows the views slowly

- After a wall is added, blind movement stops at the wall within 50 to 165 updates, and map spacing follows the new views after 6,023 to 13,406 updates (ledger 86). Recurrent weights carry 59% to 94% of the fast change, and four singular components carry most of it (ledger 94). Before continued training, box-trained networks ignore a visible new wall in 5 of 5 seeds (ledger 85).
- Spacing follows current views (ledger 85), and magnification follows view change in 35 of 36 worlds (ledger 82). Predictive distance does not beat view similarity, and training lowers its partial correlation in 21 of 21 layouts (ledgers 31 and 38).
- Needs as input compete with place. Place error with real needs is 1.55 cells against 0.30 with shuffled needs, n = 5, with a need-invariant decoder (ledger 94). This matches the mode competition of principle 3, and it is untested as a cause.
- Theory. The order fits a split between a model of which moves are possible and a model of what is seen at each place (CSCG, George et al. 2021; Tolman-Eichenbaum Machine, Whittington et al. 2020; both opened). The Tolman-Eichenbaum Machine predicts the opposite speeds. Principle 3 offers a simpler account: a new wall makes a large, low-rank prediction error, so gradient descent learns it first.
- Animal side. Local field change with stable far fields matches Rivard et al. 2004, Alvernhe et al. 2011 and Widloski and Foster 2022. Rats change behaviour on the first run (Alvernhe et al. 2008), and that study also found far-field change in 29% (CA1) and 54% (CA3). The network learns in about 100 updates what animals infer at once.

#### What failed across the whole record

- Offline activity. No test found structured replay. Replay readouts passed on untrained networks (ledger 31), the fold-paper coverage ratios did not reproduce (ledger 31), adaptation gave sequences in 2 of 36 worlds (ledger 85), spontaneous activity covered 4 cells in 140 steps (ledger 82), and need-directed silent activity failed every registered test (ledgers 86 and 94). Prioritised replay (Mattar and Daw 2018) needs a value term that this objective does not have. The absence is expected. Update (ledger 98, register tests): read through the network's own predicted views, networks trained with true needs and without actions expect the views of the needed goal for about 10 silent steps (vdir10 0.175 to 0.364 on fresh seeds 5-9, measure fixed before training) and matched yoked-need networks do not (-0.003 to 0.004). This is an expectation of goal views, not a replayed path. A route test with planted known answers (ledger 98, register tests) shows the expectation jumps to the goal's views from the second silent step (8 of 10 networks), like a planted blend and unlike a planted walk.
- Value and delay laws. Registered tests of graded value, delay and timing failed or lost their instrument (ledgers 2.12, 38, 39).
- Experience-dependent separation in animals. Carpenter, Colgin and Calton comparisons failed or went in the opposite direction (ledgers 38 and 41).
- Generalisation of the learned predictor in map_dynamics. Held-out forecasts failed by late overfitting (ledger 3.10), and the X0 to X5 transfer curves stayed at chance (ledger 3.13).

#### Instruments

Many headline numbers changed because the instrument failed a planted or untrained control: replay readouts, betti-1, TwoNN (12,142 on a lattice of true dimension 2), the probe floor (23 of 100 false splits), the timing floor, the rate-map fill defect, and a decoder that reads need as place (ledgers 31, 38, 25, 84, 86, 94). The rule that survives: every measure runs on an untrained network and on a planted answer before it is read.

#### The account in one paragraph, and what would break it

A next-view predictor begins as a filter of recent input that already folds what the input cannot tell apart. Training writes in the distinctions that the loss pays for, in order of payment. It keeps a hidden context only where coming views will pay for it, and it holds a context across time only when an objective pays for it then. Wall rules enter the recurrent dynamics first because their errors are large; spacing follows the views. Animals keep and separate more than this, so the model is a lower bound on what prediction alone can give.

The strongest competing account is that a trained predictor approximates the ideal latent-state model and the shortfalls are a capacity or training-length limit. Extended training raises retention (ledger 38), and width raises door forecast G at lags 4 to 10 from 0.324 to 0.770 (ledger 65, first of the two sections with that number). Both favour the competitor in part. At lags above 50, width leaves G near 0 (-0.001 to 0.002). Tests that discriminate:

1. Optimiser swap. Repeat the loss-weight arms with SGD and with Adam on separate second moments. Principle 3 predicts that the slope and the cross-mode slowdown change; the capacity account predicts no change.
2. Mode spectrum. Compute the input-output correlation modes of the wall change. Principle 4 via principle 3 predicts that the top modes match the four recurrent components found in ledger 94.
3. Long training at fixed width. If door retention keeps rising toward the ideal observer, the capacity account wins; if it saturates below, principle 2 stands.
4. Decoder-free silent-view test for need-directed activity (ledger 94).

#### Biology check of the principles (26 November 2026; literature agent; primary sources opened unless marked)

- Task demand (principles 2 and 3). Bower et al. 2005 (PMC6725980): no context-dependent firing in 0 of 21 cells when the repeated segment needed no separation; with barriers 13 of 19 cells, after removal 7 of 19 (chance 9.75%). Ainge et al. 2007, J Neurosci (PMC6672960): 46% of fields differed by goal box. Against: Ainge, van der Meer, Langston and Wood 2007 (Hippocampus 17:988; abstract only) found context activity also when the task did not need it; lesions hurt only with 2 to 10 s delays. The model does not predict coding without a payoff.
- Need state (principle 3). Kennedy and Shapiro 2009 (PMC2705558): 30 of 46 cells (65%) remapped between hunger and thirst in the memory task, 10 of 24 (42%) in random foraging. Larger with demand, but not absent without it; no test of the difference was found.
- Look-alike compartments (principle 1). Spiers et al. 2015 (PMC4400414): repetition "does not diminish with extended experience", as in the networks. Carpenter et al. 2015: grid firing becomes one continuous map with experience (page summary), which the model does not produce.
- Goal prior (section 98 path test). Gauthier and Tank 2018 (PMC7023678): reward cells 4.2% of cells with fields in both conditions; active near reward, not tested in silence or under need. Carey et al. 2019 (UNVERIFIED, snippet): replay biased away from the preferred outcome after revaluation; if confirmed, this conflicts with a need-to-goal prior.
- Wall change (principle 4). Widloski and Foster 2022 (PMC9473153): in the animal the fast element is replay rerouting, with stable maps; in the model it is the blind movement rule. The mapping is not established.
- Open data to test these: CRCNS hc-5, hc-6, hc-22, hc-3 (listing only, not opened) and DANDI 001361 (opened: CA1 2-photon, 11 mice, reward-relative code). No dataset found for hunger against thirst.
- Model predictions not yet tested in animals: (a) moving only the time at which a context report is paid moves the delay-period context code; (b) adding a need-specific prediction demand at fixed behaviour raises need remapping; (c) look-alike repetition falls only when compartment identity predicts later views; (d) map change after a barrier scales with view change, not route change (transparent against opaque barrier at one place).
- Source check (26 November 2026; abstracts from the Europe PMC API unless marked; full text of Bittner 2017 only). Carey, Tanaka and van der Meer 2019 (Nat Neurosci 22:1450, doi:10.1038/s41593-019-0464-6) is now checked at abstract level: hunger against thirst on a T-maze, "replay content was shifted away from the restricted outcome", and the shift "did not reverse with experience". This conflicts with a need-to-goal prior in offline activity; the networks' silent goal-view bias points the other way. Pfeiffer and Foster 2013 (Nature 497:74) checked: pre-navigation sequences are "strongly biased to progress from the subject's current location to a known goal location", so animals produce paths where the networks produce a jump. Corrections to statements made from memory in chat: equal correct and rotational choices under disorientation are Margules and Gallistel 1988, not Cheng 1986 (Cognition 23:149; full text not read); Bittner et al. 2017 fields peak before the plateau location; Wilson et al. 2005 (J Neurosci 25:6877) report a smaller change of aged CA3 fields in a novel room, not an absence of remapping, with CA1 normal. Learmonth, Nadel and Newcombe 2002 checked: "In the small space, the children did not use the landmark to reorient, but in the large space they did." Priestley et al. 2022 (Neuron 110:1978): BTSP signatures "enriched during the exploration of a novel context"; no numbers reached. Carpenter et al. 2015 (PMC4425461) checked: grid patterns replicate at first and form "a single, continuous representation" with prolonged experience.
