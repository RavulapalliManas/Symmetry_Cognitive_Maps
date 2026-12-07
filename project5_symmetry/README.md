# project5_symmetry — landmark symmetry and predictive cognitive maps

A predictive RNN (`pRNN_th`, after Levenstein et al. 2024) trained in MiniGrid arenas with
graded rotational landmark symmetry (C1 / C2 / C4). Visual discriminability differs across these layouts.

**Exact symmetry.** When the complete observed history is invariant under a symmetry and the
prior is balanced within each orbit, history alone cannot identify the orbit member. When a cue
or movement signal breaks the symmetry, the remaining decoding gap is an empirical question.

## Results at a glance

Orbit-phase decoding (chance = 0.500). Under folding onto the quotient `X/G`, the hidden
state obeys `h(x) = h(R²x)`, so which element of the orbit produced it is unrecoverable.

| arena | full (2 bit) | parity (1 bit) | axis (1 bit) | const (0 bit) |
|---|---|---|---|---|
| s1 (C1, no symmetry) | 0.982 | 0.973 | 0.968 | 0.967 |
| s2 (C2) | 0.978 | 0.953 | **0.553** | **0.551** |
| s4 (C4) | 0.984 | 0.930 | **0.547** | **0.520** |

`axis` and `parity` have equal marginal heading entropy under uniform headings.
The half-turn leaves `axis` unchanged and flips `parity`. The temporal statistics
of the two encodings also differ. The table above uses the original decoding cohort.
The current paper emphasizes the replicate with both paths and position orbits held out.

The current-view reconstruction control had low disambiguation accuracy even with full heading.
One-step prediction improved disambiguation when the heading distinguished the paired positions.

| k | full | parity | axis | const | axis vs parity |
|---|---|---|---|---|---|
| 0 (autoencoder) | 0.536 | 0.541 | 0.539 | 0.539 | p = 0.59 |
| 1 | 0.975 | 0.941 | 0.545 | 0.546 | p = 0.0022 |
| 5 | 0.978 | 0.953 | 0.553 | 0.551 | p = 0.0022 |

Full numbers, the C4 ladder, and the engineering notes are in `../outputs/gpu_runs/RESULTS.md`.

## Reproducing

Requires a CUDA GPU (measured on an RTX 5090, torch 2.11 + cu128; sm_120 needs torch >= 2.7).

```bash
# 1. trajectories (deterministic given the arena seed)
python project5_symmetry/experiments/run_ensemble_sweep.py --help   # generates data on first use

# 2. the symmetry x HD-encoding sweep: 48 models as ONE vmap ensemble, ~68 min
python project5_symmetry/experiments/run_hd_invariance.py \
    --out runs/hd_invariance --seeds s1=6 s2=6 s4=4 \
    --hd-modes full axis parity const --n-steps 80000

# 3. the objective control: one ensemble per rollout horizon (each k is a distinct graph)
for k in 0 1 3; do
  python project5_symmetry/experiments/run_hd_invariance.py \
      --k $k --seeds s2=6 --hd-modes full axis parity const \
      --out runs/horizon/k$k --n-steps 80000
done

# 4. readouts
python project5_symmetry/analysis/run_phase_decoding.py --runs runs/hd_invariance \
    --group c2 --out phase.csv          # primary readout
python project5_symmetry/analysis/run_phase_decoding.py --runs runs/hd_invariance/s4 \
    --group c4 --out phase_s4_c4.csv    # the C4 ladder
python project5_symmetry/analysis/run_spectrum.py --runs runs/hd_invariance --out spectrum.csv
```

## Which readout to trust

Three were tried. Only one survives.

| readout | what it measures | verdict |
|---|---|---|
| `RA = P0 - P2` | rotational autocorrelation | **blind to C2 folding**: reads ~0 for a C2-folded code and ~0 for noise alike. Cannot separate s2 from s1 (p = 0.095). |
| `odd = P1 + P3` | power in the characters a 180° rotation flips | **confounded**: drops under `axis` even in s1, where there is no symmetry. 79% of the s4-sized effect appears in the C1 arena. |
| **orbit-phase decoding** | can a decoder name which element of the orbit produced `h`? | **primary.** Immune to spectral reshaping; clean null in s1. |

`domain_r2` is *not* a positive control — recovering a folded coordinate from an unfolded
code needs a nonlinear map, so a linear decoder scores ~0 there. It is a second folding
indicator pointing the other way. The genuine sanity check is `max(raw_r2, domain_r2)`,
which separates "folded" from "stopped encoding space".

## Layout

```
environments/
  arena.py              SymmetryArena: the 18x18 MiniGrid, s1/s2/s4 landmark layouts
  hd_encodings.py       full / axis / parity / const: 4x4 maps on the heading block
  topology_arenas.py    open, annulus, theta, figure-8 (b1 = 0, 1, 2) for the topology study
  two_room.py           translation arena is NOT an exact symmetry -- see its docstring
training/
  ensemble.py           vmap model-ensembling: S models as one GPU job, bit-exact per model
  inits.py              recurrent-init variants (tau, gain, orthogonal)
experiments/
  run_hd_invariance.py  the symmetry x HD x horizon sweeps
  run_topology.py       arenas with controlled b1, log-spaced checkpoints from step 0
  run_init_study.py     paired init sweep on annulus_w4
  run_cpu_worker.py     single-model CPU trainer. Kept as a documented negative result:
                        a CPU fleet costs more GPU throughput than it is worth.
analysis/
  run_phase_decoding.py orbit-phase decoding, C2 and C4 quotients   <- primary readout
  run_spectrum.py       C4 isotypic spectrum (secondary)
  tda.py, run_tda.py    persistent H1 (ripser, PCA-6, cosine, Z_47)
  topo_before_geom.py   saturation-step comparison across training
```

## Notes for anyone rerunning this

- **Each distinct `k` is a distinct computation graph**, hence a distinct inductor compile.
  Conditions, HD encodings and seeds all share a graph and ride in one ensemble; horizons
  do not.
- **Do not train on the CPU alongside the GPU.** Measured: 27 pinned CPU workers drop GPU
  utilisation from 95% to 28% (memory-bandwidth contention; `taskset` does not help), while
  the GPU trains each model 153x faster.
- **`ripser` with `maxdim=2` is roughly n⁴**: n=300 costs ~1 s, n=1200 does not finish.
  These arenas are planar (b2 = 0), so `maxdim=1` suffices.
- The test suite pins the things that fail silently: per-model gradient clipping, the
  ensemble's bit-exactness, that `k=0`'s target is exactly `obs[anchor]`, that a folded
  synthetic code reads chance while a dead one is distinguishable, and that checkpoints do
  not serialise the whole ensemble.

```bash
python -m pytest tests/project5_symmetry -q
```

## Approximate-symmetry experiment

The [study report](Report/overfolding_study_report.tex) now begins with the integrated environment,
memory, value, and behavior synthesis (31 October 2026), followed by the preserved historical
approximate-symmetry pilot. The [compiled PDF](Report/overfolding_study_report.pdf) includes the
replotted results, animal literature, formal distinctions, controls, and unrun hypotheses.

Regenerate the nine empirical plates with `python3 project5_symmetry/analysis/replot_environment_memory.py`
from the repository root. `analysis/environment_memory_theory.py` reproduces the exact illustrative
context/control example and framework diagram. Figures live in `Report/images/environment_memory/`;
source hashes, filters, per-network summaries, and limitations live in `outputs/environment_memory/`.

Section 6 develops map formation as a driven dynamical computation, with a source audit and four
falsifiable circuit hypotheses. Run `python3 project5_symmetry/analysis/replot_map_dynamics.py`
for the saved dynamical evidence and `python3 project5_symmetry/analysis/map_dynamics_physics.py`
for the separate exact operator and density/current examples. No new training is required.

Section 7 specifies how to measure representational geometry during learning and interaction.
`python3 project5_symmetry/analysis/representation_geometry.py` regenerates saved geometry,
topology-calibration and developmental comparisons plus a separate exact doorway/transition
reference. The source audit, paired tables, reference arrays and methods ledger live under
`outputs/environment_memory/geometry_*`. Missing complete recordings limit new neural-trajectory analyses.

### Local world training pilot

The [research report](Report/overfolding_study_report.pdf), section 8, now records **54 completed
local models** across nine controlled 81-location worlds, with three seeds and a GRU/current-input
comparison. The world suite separates connectivity, reported barriers, loops and texture ambiguity.
This is a new small range-sensor model, not the legacy pRNN or a reinforcement-learning campaign.

Use the existing Apple Silicon lab environment for training:

```sh
/Users/manasvenkatasairavulapalli/Projects/maclab/.venv/bin/python project5_symmetry/experiments/local_world_training.py --profile
/Users/manasvenkatasairavulapalli/Projects/maclab/.venv/bin/python project5_symmetry/experiments/local_world_training.py --campaign
```

The default [protocol](experiments/local_worlds_pilot.json) replays the combined nine-world pilot.
The first execution used three frozen exploratory cohorts; their original configs remain with the
run records. All weights, optimizer/RNG states, fixed probe banks, and full hidden recordings at
four checkpoints per model live under `outputs/local_worlds/`. Its `campaign_index.json` identifies
the three campaigns and the separate frozen-readout audit. Analysis and figures live in
`outputs/local_worlds/analysis/`; `analysis/local_world_results.py` accepts those campaign paths
and optional `--readout-audit`. Training uses the lab's MLX environment; plotting uses the existing
project Python environment. Dependency locks were not changed.

The GRU improves prediction and coordinate decoding in all 27 matched seed/world pairs, but
navigation does not improve uniformly. In the texture-aliased condition it routes worse than the
current-input model; a small readout-calibration control does not consistently rescue it. The
untrained open-world controller already reaches every goal. See results register 10.14 and the
experiment ledger for limits, exploratory additions and protocol-deviation details.
The analysis script reaggregates local tables. The profile and campaign commands above execute
new model runs.

### Initialization and experience

The active [study design](program/PROGRAM.md#active-study-representation-development-through-experience-1-november-2026)
and [results register 10.16](RESULTS_AND_IDEAS.md#1016-flat-arena-initialization-and-representation-development-1-november-2026)
record a completed 36-instance ReLU-RNN pilot in one flat arena. It crosses recurrent
structure/gain with weight seeds and independently crossed experience streams. Its
[frozen protocol](experiments/initialization_development.json) differs from the earlier GRU pilot.

Reproduce the read-only checkpoint analysis in the MLX lab environment, then draw the figures
with the project's plotting environment:

```sh
/Users/manasvenkatasairavulapalli/Projects/maclab/.venv/bin/python project5_symmetry/analysis/initialization_development.py --analyze outputs/local_worlds/local-worlds-campaign-20261101T013425-388f9427
python3 project5_symmetry/analysis/initialization_development.py --plot
```

The output owner is `outputs/local_worlds/initialization_analysis/`. It contains per-instance,
checkpoint, unit and occlusion tables; full analysis source/hash records; acquisition curves;
activity-field examples; and robustness plots. The campaign index links the new study
separately from the original 54-model cohort. Analysis requires the complete campaign and
fails if parameter, stream, probe, split or score checks disagree. The source registry flags
historical initialization-speed CSVs for raw-log recount after the smoothing correction.

To execute a fresh training reproduction, use the existing guarded runner with
`--campaign --config project5_symmetry/experiments/initialization_development.json`.

The [sRSA amendment](experiments/initialization_characterization.json) applies the owner's
strict map criterion, $\mathrm{sRSA}>0.6$, and measures spectra, non-normality, clamped settling,
and driven perturbation recovery at every saved checkpoint. Two of 36 parents pass at 600.
[Results register 10.17](RESULTS_AND_IDEAS.md#1017-srsa-initialization-dynamics-and-later-learning-1-november-2026)
also records the completed [later-learning comparison](experiments/late_learning_rules.json):
all parents branch into full temporal credit, one-step credit and frozen representation
with a plastic head. No previously failing parent reaches the primary threshold at a later
saved checkpoint. Prediction loss and coordinate decoding can improve while sRSA falls.
The 108 branches share 36 parents and are not independent seed replicates.

Reproduce the fixed sRSA/dynamics assays in the scientific Python environment:

```sh
python3 project5_symmetry/analysis/initialization_characterization.py
python3 project5_symmetry/analysis/initialization_characterization.py --plot
python3 project5_symmetry/analysis/initialization_characterization.py --config project5_symmetry/experiments/late_learning_characterization.json --out outputs/local_worlds/late_learning_analysis
python3 project5_symmetry/analysis/late_learning_rules.py
```

The output owners are `outputs/local_worlds/initialization_characterization/` and
`outputs/local_worlds/late_learning_analysis/`. They contain individual outcomes, paired
controls, source snapshots, sensitivity assays, and scientific PNG/PDF figures. The later
analysis verifies restored parent weights and optimizer moments, identical experience RNG
states, and bitwise unchanged frozen representations. Its local campaign completes in
198 seconds with no recorded new swap. This is not an animal learning-time estimate.
One-step credit uses instantaneous backpropagation; eligibility-trace, Hebbian and LIF
learning remain unexecuted comparisons. The program records distinct initialization
interventions and the matched controls needed to interpret them.

The 600-to-2,000 continuation is early training. The earlier initialization runner specifies
80,000 updates with 200-movement-step trajectories; the short pilot cannot establish
asymptotic map failure. `python3 project5_symmetry/analysis/training_experience_audit.py`
reconstructs both actual local experience streams, checks saved RNG agreement and compares
training with diagnostic histories. Its output owner is
`outputs/local_worlds/training_experience_audit/`. The program records a proposed duration
comparison through 80,000 updates; that continuation has not been launched.


The over-folding implementation uses the existing compartment renderer and `pRNN_th`.
Run these commands on the fleet from the repository root. Keep outputs outside the source tree.
`environments/overfolding.py` owns the finite-state observer and predictive-value calculator.
`experiments/run_overfolding.py` owns the condition manifest and ensemble trainer.
`analysis/overfolding.py` owns retention, nulls, development fits, statistics, and plots.

First enumerate the default grid without training:

```bash
python3 -m project5_symmetry.experiments.run_overfolding enumerate --out /path/to/results/values.json
```

This writes the baseline, landmark placements and contrasts, and intermittent tint conditions.
It reports raw pixel-mean MSE gaps. Supply `--loss-floor` from a measured baseline loss to obtain `v`.
An absent floor leaves `v` undefined; it does not substitute a guessed loss.

Create the schedule with three explicit landmark choices. These example choices are placeholders
for enumeration and the pilot, not measured threshold locations:

```bash
python3 -m project5_symmetry.experiments.run_overfolding plan \
  --below landmark_corner_c0.1 --near landmark_wall_c0.5 --above landmark_centre_c1 \
  --out /path/to/results/plan.json
```

The manifest contains the pilot, dial sweep, capacity, unlearning, horizon, truncation,
size, hidden-noise and signal controls. Pilot selections remain explicit in the manifest.
After the pilot, regenerate the manifest with the selected conditions before the sweep.
To change the contrast grid, edit the serialized conditions consistently, then enumerate
that manifest with `enumerate --plan /path/to/results/plan.json`. This also recalculates each horizon.

Run a block inside a fleet `tmux` session. Register the job in `~/fleet/RUNS.md` and arrange
incremental durable storage before a full launch. The trainer does not provision hardware or upload data.

```bash
python3 -m project5_symmetry.experiments.run_overfolding train \
  --plan /path/to/results/plan.json --block pilot --out /path/to/runs/overfolding \
  --ensemble-size 1 --max-mem-gb 2 --device cuda
```

Use `--ids` to select exact manifest rows. Compatible models share a `vmap` job when
`--ensemble-size` exceeds one. Jobs must share horizon, hidden size, truncation and trajectory length.
The memory estimate includes the path bank and recurrent intermediates. Oversized jobs fail before training.
Increase the declared cap only after sizing the intended GPU job. A smoke run can use
`--smoke-steps 2 --smoke-length 40 --n-paths 8 --batch-size 1 --device cpu` in a separate output root.
Smoke overrides are recorded in checkpoint metadata. Existing run directories are never overwritten.

Each model stores its configuration, training log, initial checkpoint and final checkpoint.
Development conditions save intermediate checkpoints. Capacity uses an auxiliary room loss on every
interior time step. Unlearning loads the weight-one capacity source by default, removes its room loss,
and preserves recurrent RMSprop state. Pass `--source-root /path/to/runs/overfolding` for that block.
The recurrent state persists through truncation boundaries within each trajectory.
State resets at the next trajectory. Cue gates and pixel noise are fresh on every training draw.

Analyze one checkpoint at a time:

```bash
python3 -m project5_symmetry.analysis.overfolding \
  --checkpoint /path/to/ckpt_final.pt --n-states 40000 --length 600 \
  --max-mem-gb 2 --out /path/to/results/retention.csv --plot
```

This writes lag-bin counts and scores to CSV, checkpoint metrics to JSON, and a PDF when requested.
`--data` reads existing clean float trajectory files one at a time and adds the declared evaluation noise.
Without it, evaluation generates fresh paths from a seed separate from the training bank.
`--probe` applies the entry-triggered cue schedule and uses an observer with a latent entry timer.
Do not combine `--probe` with old stored paths: the stored observations do not contain that schedule.
Continuously tinted legacy runs have no natural cue-off steps. Their natural retention estimate is
unavailable; the probe is a distinct intervention, identified in its JSON output.

Every decoder holds out paths and balances local cells separately within training and test folds.
The network, memoryless code and random path-identity code use the same selected rows.
The analysis leaves the retained fraction unclipped. It marks missing bins, flat curves and
unidentified tails. It does not interpret an extrapolated or absent plateau as zero.
Signal controls also report decoding across all room-interior steps, separately from silent-step retention.
`--power-target 0.55` runs the label-noise check on a rotated positive control and reports a path-bootstrap interval.
The nominal target assumes that the original code identifies the room perfectly.

For the translated landmark pilot, compare corridor lag conventions and decoder
families on a single collected set of paths, then ablate a training-fitted room
subspace at held-out prediction anchors:

```bash
python3 -m project5_symmetry.analysis.overfolding_interpret \
  --checkpoint /path/to/ckpt_final.pt --out /path/to/results/interpret.json \
  --n-states 40000 --length 600 --seed 100000 --max-mem-gb 2 \
  --max-anchors 1024 --n-random 10
```

The output preserves the original clock and adds the last-distinguishing-input
clock. Fixed linear and gradient-boosted tree decoders share path folds and
balanced samples, including memoryless and path-identity controls. Ablations
remove a cell-heading-matched mean-difference subspace fitted on training paths.
The subspace retains 95% of the training difference energy; it is a candidate
room subspace, not evidence of room information by itself. Equal-rank random
removals, removed energy, fixed position decoding, and fixed room decoding are
reported alongside prediction loss. Rollout noise and future action inputs match
across interventions. Removal occurs once at each anchor, not at every recurrent
step. Random controls match rank, not removed energy. These are exploratory
analyses and do not establish the cause of forgetting.

Focused checks: `python3 -m pytest tests/project5_symmetry/test_overfolding_interpret.py -q`.

Summarize completed network records and verify the original-clock scores against
the previous evaluation:

```bash
python3 -m project5_symmetry.analysis.overfolding_interpret_report \
  --root /path/to/results/overfolding_interpret_final_v1 \
  --reference-dir /path/to/results/overfolding_review40k
```

This writes `report.json` and `interpretation.{png,pdf}`. It marks incomplete
coverage and preserves individual networks. Fold-level position R² values are
weighted by scored anchors; this is not a pooled R².

Add `--energy-matched` to the interpretation command for the follow-up protocol.
It adds orthogonal random subspaces matched to training energy within 10%, using
the existing `stage2_subspace.random_equal_variance` method. Every attempted match
records its training energy ratio and validity. Held-out energy is reported
separately and does not select controls. A network enters the matched-control
summary only when all its planned matches pass; raw failed attempts remain saved.
Follow-up evaluation seeds are 100000, 200000 and 300000, each in a separate
output directory. Evaluation banks repeat measurements of the same networks;
they are not additional trained-network replicates.

For exploratory decoder-accessible room information from a saved checkpoint:

```bash
python3 -m project5_symmetry.analysis.overfolding_information \
  --checkpoint /path/to/checkpoint.pt --out /path/to/information.json \
  --n-states 40000 --max-mem-gb 2 --seed 100000
```

This reuses the corrected clock, whole-path folds, local-cell balancing, and
linear/nonlinear decoders. It reports binary cross entropy in bits for hidden
activity, current input, and the path control. The score above the balanced
prior is `1 - cross_entropy_bits`; negative scores remain unclipped. The gain
over current input is its cross entropy minus the hidden-state cross entropy.
Neither score is an exact mutual-information estimate; the gain is not
conditional mutual information. Calibration and decoder expressiveness affect
the scores. A low score does not prove information is absent. Prediction-use
claims still require the intervention controls.

The approach follows the observer-dependent motivation of
[Xu et al., 2020](https://arxiv.org/abs/2002.10689), without claiming to find the
optimal decoder in a predictive family. Probability scoring uses scikit-learn's
[log loss](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.log_loss.html),
converted from natural logarithms to bits. The focused tests are
`tests/project5_symmetry/test_overfolding_information.py`.

The paper's finite normative example is reproduced with
`python3 -m project5_symmetry.analysis.predictive_benchmark --out /path/to/new.json`.
Add `--pilot-root /path/to/results` to reproduce the contextual pilot table.
This enumerates deterministic encoders of a three-symbol observation process;
it is not an optimizer for the recurrent maze networks. The explicit scope and
derivation appear in the eLife supplement, section "Prediction under a
representation constraint". Focused check:
`python3 -m pytest tests/project5_symmetry/test_predictive_benchmark.py -q`.

Aggregate the original per-checkpoint summaries after normalization:

```bash
python3 -m project5_symmetry.analysis.overfolding \
  --summaries /path/to/results/per_network/*.json --values /path/to/results/normalized_values.json \
  --out /path/to/results/statistics.json --permutations 1000 --bootstrap 1000 --plot
```

Use `--pair CONDITION_A CONDITION_B` for each comparison registered before training.
The output retains both values, so an approximate match is visible. The collapse fits landmarks
and predicts tint without refitting. Its null permutes values across conditions and refits the pipeline.
Threshold intervals resample networks within conditions. Separate horizon/size settings are not pooled.
Capacity, pilot and noise-control runs do not enter the primary collapse.
Development fits require a transition within the observed training window. The timing regression
reports insufficient data when fewer than three positive-value conditions unfold.

### Semantics that differ from the draft equations

- The existing trainer predicts lags zero through `k`, with a pixel-mean squared loss.
  `V` matches that indexing; `V_future` reports the draft's future-only average.
- The observer receives SpeedHD, not primitive turn actions. It marginalizes unobserved turns.
  Its room ceiling conditions on being inside either room, rather than assigning corridor mass to room A.
- Future cue timing is not an input. The tint contribution therefore uses the difference of
  conditional target means, proportional to `q²`. The draft's `q` expression assumes known future gates.
  Enumeration reports `V_gate_known` and both noise-normalized tint expressions separately.
- Enumeration averages over uniform silent cell-heading pairs and shared primitive action sequences.
  This matches the translated full-heading comparison; it is not a general value calculator for
  hidden-action policies or compass inputs that reveal the room. Treat those signal controls separately.
  Finite-trajectory occupancy weights are not substituted for uniform state weights.
- Landmark identity is a green floor tile, interpolated in float RGB against the original view.
  Placement coordinates are fixed in `Maze`; visibility is measured from the renderer.
- The variance metric uses the manuscript's cross-half estimator, with a full-sample estimate also reported.
  Sparse cell coverage yields an unavailable value. No animal-learning claim is implemented or tested.

Verification:

```bash
python3 -m pytest tests/project5_symmetry/test_overfolding.py -q
```

The tests cover planted room information and nulls, exact symmetry, rendering and transitions,
brute-force predictive value, probe filtering, original-model equivalence, and capacity/unlearning.
They also check the schedule and recovery of known retention, collapse and development curves.

## Experimental settings for compression, context reuse, and replay

These settings implement extensions inspired by the cited research. They are not replications of
those papers. Current execution covers exact references, oracle readouts, and synthetic controls.
Trained-network experiments remain unrun. Questions, predictions, and validation are recorded in
[RESULTS_AND_IDEAS.md, section 10.6](RESULTS_AND_IDEAS.md#106-experimental-settings-for-compression-context-reuse-and-replay-2026-10-18).

- `experiments/symmetry_compression.py` enumerates deterministic encoders of resolved context and
  local state. Context payoff varies independently of target correspondence. An invertible change
  of coordinates is a matched negative control, not a destruction of shared structure.
- `experiments/context_reuse.py` prepares paired paths in the existing translated rooms. An initial
  rule cue is crossed with room identity. Shared and conflicting rules use the same inputs.
  Training uses room A; testing holds out complete paths and includes transfer to room B.
- `experiments/replay_context.py` checks complete paths in physical and induced quotient graphs.
  It preserves ambiguous candidates and reuses the existing predicted-view feedback recurrence.
  Its prepared examples are synthetic controls, not neural replay observations.

Run on AWS in an environment with the repository dependencies. Each output path must be new.
The following commands prepare and evaluate the reference controls without training:

```bash
python3 -m project5_symmetry.experiments.symmetry_compression \
  --context-contrast 1 --beta 0.1 --max-codes 4 --seed 0 --out /path/to/new-compression.json

python3 -m project5_symmetry.experiments.context_reuse prepare \
  --n-train 4 --n-test 3 --steps 12 --seed 7 --out /path/to/new-context-data
python3 -m project5_symmetry.experiments.context_reuse evaluate \
  --data /path/to/new-context-data/paired.npz --alpha 1e-8 --out /path/to/new-context-scores

python3 -m project5_symmetry.experiments.replay_context prepare \
  --steps 8 --seed 3 --world translation --out /path/to/new-replay-control.json
python3 -m project5_symmetry.experiments.replay_context evaluate \
  --input /path/to/new-replay-control.json --seed 3 --out /path/to/new-replay-result.json
```

For a context assay on frozen network activity, add `--representation hidden.npz` to `evaluate`.
The file must contain `hidden[episodes, steps+1, units]`, matching `episode_id`, and `data_sha256`
from the prepared configuration. The network must receive the explicit cue channels. Existing
checkpoints without those channels cannot be evaluated as cue-conditioned learners unchanged.
The supplied activity must exclude analyst labels. The loader checks alignment, not its training history.

For replay data, provide a JSON bundle with a labelled graph, partition, matched wake/offline
queries, and candidate states at each step. Incomplete candidate sets can create false impossibility.
A path witness establishes consistency, not an offline state's true location. The induced partition
is not automatically a verified input symmetry. Independent context evidence must be supplied separately.

Focused validation, including the existing recurrence checks:

```bash
python3 -m pytest -q tests/project5_symmetry/test_symmetry_compression.py \
  tests/project5_symmetry/test_context_reuse.py \
  tests/project5_symmetry/test_replay_context.py tests/project5_symmetry/test_replay.py
```


## Cue-aware recurrent training pilot

The matched pilot trains prediction-only, shared-rule, and conflicting-rule arms together.
Protocol, budget, run status, and inference limits are in `RESULTS_AND_IDEAS.md` section 10.7.
Run on the authorized AWS L4 worker; these paths are remote artifacts.

```bash
python -m project5_symmetry.experiments.train_context_reuse train \
  --out TRAIN --device cuda --seeds 0 1 2 --hidden-size 256 --k 5 \
  --steps 64 --batch-size 8 --n-train 128 --n-test 64 --n-steps 20000 \
  --checkpoint-every 2000 --max-seconds 3600 --max-mem-mb 2048
python -m project5_symmetry.experiments.train_context_reuse evaluate \
  --checkpoint TRAIN/conflict/seed_00/ckpt_final.pt --data TRAIN/paired.npz \
  --out EXPORT --device cuda --max-mem-mb 2048
python -m project5_symmetry.experiments.context_reuse evaluate \
  --data TRAIN/paired.npz --representation EXPORT/hidden.npz --out READOUT
python -m project5_symmetry.analysis.context_replay_decode \
  --checkpoint TRAIN/conflict/seed_00/ckpt_final.pt --data TRAIN/paired.npz \
  --out REPLAY --device cuda --max-mem-mb 2048
```

Apply the same frozen readout to every arm. The prediction-only task head is untrained.
The managed launcher in `experiments/context_reuse_launch/` owns budget, S3 sync, and termination.
Do not run its user-data script on a shared host: it shuts down its instance.
