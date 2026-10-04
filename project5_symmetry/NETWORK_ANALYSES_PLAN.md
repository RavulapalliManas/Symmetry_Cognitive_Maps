# Network analyses to close the symmetry paper

Written 2026-10-02. Companion to `ISSUES_TO_CLOSE.md` (experiments E0-E5 there). This file covers
the network-side analyses that make the results interpretable for ML readers: metric calibration,
the manifold view, and downstream utility. Every experiment declares its predictions before data.

Tags: [MEASURED] I ran it. [SOURCED] fetched source. [INFERRED] my reasoning. [TO VERIFY] not checked.

---

## 0. Boundary with the next paper (hard rule)

| This paper (symmetry) | Next paper (development program) |
|---|---|
| Arenas: C₁, C₂, C₄ squares; two- and four-room mazes; city-block; topology arenas incl. annulus-C₂ | Arena size, enclosure, crowding, natural irregularity |
| Manipulations: head-direction encoding, objective, horizon, in-silico lesion | Rearing sequences (develop in A, test in B) |
| One architecture (`pRNN_th`, hidden 500) | Grid-cell-capable architectures |
| Readouts on frozen trained networks | Behaving agents over development |
| Utility = what a frozen map supports in the arena it learned | Generalization across environments |

No experiment in this file changes arena size, adds crowding, trains in sequence, or changes the
architecture.

---

## 1. What already exists (checked 2026-10-02)

- **Map quality.** `analysis/run_map_quality.py` gives sRSA, spatial information, field sharpness
  and cross-seed similarity; output is in `map_quality_group{A,B}.csv`.
  - Mean sRSA under full heading is 0.683-0.698 in C₁, 0.574-0.578 in C₂, and 0.527-0.544 in C₄.
  - Folded codes drop to 0.161-0.369 [MEASURED].
  - sRSA therefore mixes "is it a map" with "did it fold".
- **Topology.** `analysis/run_tda.py` and `tda.py` compute persistent H1 (ripser, cosine, Z₄₇,
  PCA-6) against a per-cloud shuffle null, across training checkpoints. They run in four topology
  arenas (`environments/topology_arenas.py`: open, annulus, theta, figure-8).
  - Result: persistent homology does not recover the loops (Limitations; SI §"Population
    manifolds").
  - Diffusion maps recover single loops (loop score 0.61-0.83) but not higher genus (SI).
- **Annulus with C₂ landmarks.** `environments/topology_arenas_c2.py` exists. Its docstring
  predicts that a folded code "should traverse the neural loop twice per physical revolution". No
  script or data file references it, so it was never run [MEASURED: repo search].
- **The SI section is mislabelled.** "The wake manifold has the topology of X/G, not X" reports
  distance ratios: 0.17-0.18 under *axis* against 0.85-0.89 under *full*. That is geometry, not
  topology. The square's quotient X/C₂ is still a disk, so topology cannot separate X from X/C₂
  there [INFERRED]. The section title overclaims.
- **Unmerged work.** `origin/gen_stud` has an unmerged `run_epsilon_sweep.py` ("information
  quantification", May). If that is the shuffled information metric you mean, it needs merging or
  porting.

---

## 2. Metric calibration: why ~0.6 sRSA is or is not a good value

### A1. sRSA reference scale (no checkpoints needed; CPU, minutes)
- **Question:** what sRSA does a perfect place code reach in these arenas, under the project's own
  sRSA definition? Is 0.6 near that ceiling or far below it?
- **Method:** compute sRSA with the project's own `srsa` function, on the same trajectories and
  sampling, for:
  1. an ideal unfolded place code: Gaussian fields, width set to the networks' measured field
     width (autocorrelation half-width 4.0 cells, sigma ≈ 2.4, per `topology_arenas.py`)
  2. an ideal folded code: the same fields defined on X/G
  3. shuffled positions (floor)
  4. raw views (input-only)
  5. an untrained network (step-0 checkpoint), once checkpoints are available
- **Predictions:**
  - The ideal unfolded code stays well below 1, because neural distance saturates beyond the
    field width [INFERRED]. If it lands near 0.6-0.7, the networks are near ceiling.
  - The ideal folded code drops by a computable amount. If that drop matches the drop in the axis
    networks, the fold explains the whole sRSA loss, and map quality is otherwise intact.
- **Output:** report each network's sRSA as a fraction of the ideal unfolded and ideal folded
  references, next to phase decoding.

### A2. Shuffle-calibrated spatial information
- **Method:** Skaggs information per unit, against a per-unit circular-shift shuffle (for example,
  1,000 shifts). Report the fraction of units above the 95th percentile, by arena and encoding.
- **Prediction:** most units pass under every encoding, since folded maps are "folded, not
  broken".
- **Check first:** whether `run_map_quality.py` already applies a shuffle, and what
  `gen_stud/run_epsilon_sweep.py` computes.

---

## 3. The manifold view: what it adds, and the tests that use it

### Why the manifold view matters (for the paper's text)
| Readout | What it answers |
|---|---|
| Single-cell scores | Report folding even in C₁, where none is possible (main text) |
| Decoders | Whether information is present |
| The population manifold | What space the code is a map of: X or X/G |

The manifold is the readout that answers the paper's question directly. Gardner et al. 2022 made
this move for grid cells, showing the population activity of a module lies on a torus
[SOURCED in the paper's bib; pipeline details TO VERIFY before writing]. Our analogue: the folded
manifold should be a map of X/G.

### B1. The annulus winding test (the topological signature of the fold; needs training)
- **Question:** does the fold change the manifold's topology, or only its metric?
- **Method:**
  1. Train *full*, *parity*, *axis* and *const* networks on `AnnulusC2Arena`, 6 seeds each.
  2. Build the position-conditioned manifold.
  3. Run persistent H1 against the shuffle null.
  4. Take circular coordinates from persistent cohomology, as Gardner et al. did [TO VERIFY].
  5. Measure the winding number of the neural loop per physical revolution.
- **Predictions (declared now):**
  - b1 = 1 for every encoding, because the quotient of an annulus by a free half-turn is an annulus.
  - Winding number 1 for *full* and *parity*, and 2 for *axis* and *const*.
- **Risk:** persistent homology failed to find loops in the plain topology arenas. Mitigation: use
  diffusion-map circular coordinates as a second readout, since diffusion maps did recover single
  loops.
- **Cost:** 24 models. On CPU, training is about 138 ms per step per model (memory note, RunPod
  EPYC, 2026-07-10). That is about 3 hours per model at 80,000 steps, so a GPU is better.

### B2. Correct the SI overclaim (text only)
- Retitle the section as geometry.
- Let B1 carry any topological claim.

---

## 4. Utility: what a folded map can be used for (frozen networks)

### C1. Readout learning speed: transfer against discrimination (E2 in `ISSUES_TO_CLOSE.md`, refined)
- **Tasks:**
  - (T1) within-copy position
  - (T2) a goal at both partners, testing transfer
  - (T3) a goal in one copy only, testing discrimination
- **Readouts:** ridge, kNN, and MLP.
- **Learning curves:** over 5% to 100% of training positions.
- **References:** raw inputs, an untrained network, and the ideal codes from A1.
- **Predictions:**
  - Folded maps: transfer is perfect and discrimination is at chance. Both are forced.
  - Unfolded maps: transfer R² of 0.8 or more, predicted from the within-copy R² of 0.88-0.92
    [MEASURED].
- **Key comparison:** learning speed under T2. Does folding buy faster learning from few samples
  [exploratory]?

### C2. Discrimination learning in the two-room maze (the model analogue of Grieves 2016)
- **Question:** does a folded map slow learning to tell the rooms apart, as rats in the parallel
  arrangement learned more slowly?
- **Method:** train a value readout by temporal-difference learning, on frozen hidden states. The
  reward sits in one room only. Measure episodes to criterion under translation (folded) and
  rotation (separated). Use n = 8 networks per arrangement (existing compartment networks).
- **Prediction:** the translation networks learn more slowly or never reach criterion. The rotation
  networks learn quickly.
- **Boundary:** a readout on a frozen map, in the arena it learned. No behaving agent and no
  development, which stay in the next paper.

---

## 5. ML hygiene for every main result
- n = 10 seeds per cell, with bootstrap confidence intervals and effect sizes next to p-values.
- Dumbest baselines on every readout: shuffled labels, raw inputs, and an untrained network.
- Ablations already present: encoding, objective, horizon, lesion. Add the E3 objective control if
  you choose it.
- Nonlinear decoders: present for phase decoding. Extend them to C1 and C2.
- Fresh-seed replication (E5), if checkpoints must be retrained anyway.

---

## 6. Order and compute

| Step | Needs | Where | Why first |
|---|---|---|---|
| A1 references (ideal, folded, shuffle, views) | No checkpoints | cpu-angad, minutes | Answers "why 0.6" today |
| E0 code check | Nothing | here | Settles the reconstruction-control question for free |
| A2, E1, C1, C2, E4 | Existing checkpoints | cpu-angad, after copying from the drive | Cheapest information |
| B1 annulus training, E3, E5 | Training | One L40S spot instance | Only training work in the plan |

Kill risks to run early:
- **C1:** unfolded maps may transfer as well as folded maps. That would remove the "benefit of
  folding" story.
- **B1:** persistent homology may fail to find the loop at all. Mitigated by diffusion coordinates.
