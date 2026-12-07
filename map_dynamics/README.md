# Learning when to share a cognitive map

This package prepares the computational study in the supplied design documents.
It implements a pinned legacy adapter, an exact C2 reference world, a sparse Bayesian observer, and held-out diagnostic readouts.
The X1 forced-route task and a bounded CPU development learner are implemented.
The frozen exploratory X1 spatial pilot and the visually approved series pilot completed on authorized spot L4 allocations.
The original confirmatory campaign remains unexecuted. Exploratory versions of the dynamics, checking, rearing, and transfer tasks now run in the series.

The separate USD50 X0–X5 campaign is closed after bounded AWS evaluation.
549 records complete execution; the remaining historical replay record is blocked by unavailable original checkpoints.
No records remain active, failed, censored, or unstarted. These statuses describe execution, not successful learning.
The independent core and transfer recounts return exit0 without raw-score disagreements.
Shared-rule responses learn, but long-delay context controls fail the registered competence criterion.
Every physical transfer curve ends at chance. The campaign does not establish a transferable context-memory mechanism.
The dedicated L4 instance is terminated and its root volume is removed. The shared CPU host remains running.
`full_program_campaign` in [preparation.yaml](registries/preparation.yaml) owns commands, complete denominators, archive verification, and the analysis failures.
The [evaluated paper notes](../project5_symmetry/RESULTS_AND_IDEAS.md#1010-x0x5-evaluation-and-paper-boundary-2026-10-18) separate measurements from unsupported mechanisms.
Final AWS billing is not reconciled. Closed campaigns retain their original budgets, deadlines, and results.

The maintained [perception, rearing, and policy design](docs/decisions/perception_rearing_policy.md)
records the discussion, biological interpretation, novelty limits, and ordered experiment amendments.
The [approved arena gallery](docs/arena_gallery.html) preserves the layouts reviewed before implementation. Current implementation and run status appear below.
It retains direct sensory prediction and optional visual encoding within the same study.
Current amendments and source evidence live in `discussion_checkpoint` in
[preparation.yaml](registries/preparation.yaml); the supplied specification remains unchanged.

## Symmetry causal follow-up

The [symmetry causal follow-up protocol](configs/protocols/symmetry_causal_followup_CPU.yaml)
implements the native-output intervention, report-withdrawal continuation, and corrected output-only transfer comparisons.
The existing AWS CPU host completed the serial worker under the fixed deadline and memory cap.
An archive-header failure interrupted the first attempt; its outputs and failure remain preserved.
The transport-corrected attempt keeps the original experiment settings and deadline.
Current status, commands, artifacts, and the completion monitor belong to `symmetry_causal_followup` in
[preparation.yaml](registries/preparation.yaml).
The [paper plan](../project5_symmetry/RESULTS_AND_IDEAS.md#109-strengthening-the-central-symmetry-contribution-2026-10-18)
defines the claim boundaries. Independent recount verified every registered native, withdrawal, and corrected-transfer record.
At long lags, refitted room decoding falls after report supervision is removed; continued supervision retains higher decoding.
The native-output assay remains unidentifiable at its frozen horizon. Corrected output-only adaptation improves the measured transfer curves.
The [evaluated results](../project5_symmetry/RESULTS_AND_IDEAS.md#evaluated-results-18-october-2026)
separate prediction error, fixed heads, refitted decoding, controls, and seed replication.

## Setup

Run installation and model checks on an approved AWS host. The Mac holds source files and orchestrates transport.
From this package directory on AWS:

```bash
uv sync --locked --extra science
MAP_DYNAMICS_LEGACY_ROOT="$PWD/legacy_reference" uv run --locked --extra science pytest -q tests
uv run --locked map-dynamics --root . validate
uv run --locked map-dynamics --root . needs
uv run --locked map-dynamics --root . prepare --experiment X1
```

The optional `science` dependencies pin the CPU environment tested on the fleet.
The source snapshot in `legacy_reference/` preserves the selected legacy implementation and its license.
Its provenance records the candidate checkout revision and file fingerprints.
The original training revision is absent from the selected checkpoints.

`prepare` prints a JSON draft. To save it, supply `--output` with a new path on the fleet.
The command refuses to overwrite an existing file.
The draft includes unresolved requirements and keeps `launchable` false.
It is not a frozen campaign or a run record.

```bash
uv run --locked map-dynamics --root . prepare --experiment X1 --output /YOUR/FLEET/OUTPUT/x1_draft.json
uv run --locked map-dynamics --root . audit-legacy --source-root /YOUR/LEGACY/CHECKOUT
```

`audit-legacy` inventories selected source files without importing the model or loading checkpoints.
It does not certify compatibility or reproduce a manuscript result.
The `replay-legacy` command produces a reference evaluation and source-linked artifact bundle.
The later intervention experiments remain unimplemented.

```bash
uv run --locked --extra science map-dynamics --root . replay-legacy \
  --config configs/protocols/X0_replay.yaml \
  --output /YOUR/FLEET/OUTPUT/reference_evaluation
```

The output path must be new. The command retains failed run status and refuses to overwrite earlier results.
It records complete recurrent states for the selected legacy cell and uses fitting data for decoder preprocessing.
The observer sees legacy SpeedHD inputs and marginalizes hidden turns.
It does not receive analyst action identities.
Policy use remains unavailable because these checkpoints have no trained policy head.

## Code organization

The X0–X5 campaign runner is the package `map_dynamics.full_program`.
Its manifest and scheduling live in `manifest.py`, the shared training utilities in `support.py`,
the six stage implementations in `stages/`, and the driver in `runner.py`.
`python -m map_dynamics.full_program` still starts the campaign with the same arguments.

The campaign tools live in `scripts/full_program/`: the AWS launcher, the instance bootstrap, and the two recount scripts.
The recount scripts share the hashing, atomic write, and deadline helpers in `recount_common.py`.
Each recounter keeps its own provenance record shape, output names, exit codes, and error strings.
`scripts/decode_room_withdrawal.py` stays in `scripts/` because the symmetry causal follow-up owns that recipe.

The withdrawal decoder imports the parent-repository analysis modules without binding them in the interpreter.
The pinned tree in `legacy_reference/` keeps its integrity check, and the decode of the follow-up is unchanged.
`tests/test_legacy_pin_isolation.py` holds that boundary.

The preparation validator accepts a supplied input that the maintained manifest records as extended.
It still rejects any change to the other supplied design files, and it still rejects a file that does not match its pin.
`docs/SOURCES.md` is the one extended input; the source ledger grew, and the supplied original stays unchanged as a record.

The descriptive geometry metric in `src/map_dynamics/predictive_movement.py` reports no value for a degenerate control.
The visual-only control returns `None` instead of a number computed from a near-zero residual.
The other metrics keep their values, and the well-defined partial correlation changes only in its last digits.

## Current status

The [cue-relocation follow-up](docs/decisions/perception_rearing_policy.md#cue-relocation-follow-up-18-october-2026)
completes its registered cases under a separate USD20 total AWS authorization.
Recurrent prediction has lower error at later forecast offsets after cue relocation; the current-view control wins at the immediate offset.
The history advantage also appears in the unchanged arena. This supports useful predictive history in this environment, not a reusable spatial map.
The raw recount and archive return success; final billing is not reconciled.
The dedicated A10G is terminated and its root disk is deleted. Its temporary security group and termination schedule are removed.
`cue_relocation_campaign` in the preparation registry owns its allocation, checks and results.

The [expanded predictive-representation plan](docs/decisions/perception_rearing_policy.md#expanded-predictive-representation-experiments) specifies local baselines, predictive history, horizon, environment structure, spatial evidence, experience order, transfer, and model controls.
The versioned A10G campaign ends with 276 completed jobs. Its total authorization is USD50; final billing is not reconciled.
Its frozen matrix contains 291 jobs across the eight experiment families; P2 reuses trained models.
`predictive_expansion_plan` in the preparation registry records the live service, archive, checks, inference boundaries, and closeout status.
The raw-forecast recount returns exit0 with no missing expected artifacts or score mismatches for completed jobs.
All 15 head-only transfer jobs fail because the freeze code also freezes an aliased output weight. Those adaptation measurements remain unavailable; no source change or retry occurs.
The results support learned sensory prediction, but current-view controls limit claims about reusable spatial representations.
Pretraining improves adaptation against scratch recurrent models; pretrained current-view controls perform better than the recurrent reference in the tested transfer conditions.
The [maintained interpretation](docs/decisions/perception_rearing_policy.md#expanded-predictive-results-18-october-2026) covers all experiment families and their limits.
AWS confirms instance termination and root-volume deletion. The dedicated security group and termination schedule are removed; the completion monitor is disabled. S3 results remain archived.
The [geometry and landmark extension](docs/decisions/perception_rearing_policy.md#geometry-and-landmark-extension-18-october-2026)
adds non-square MiniGrid environments and independent landmark controls. Its actual previews are separate from the running square campaign; training integration remains pending.
It adds no compute authorization and leaves the separately registered multisensory campaign unchanged.

The multisensory symmetry campaign completes under its separate USD50 total AWS cap.
Its [protocol](configs/protocols/multisensory_symmetry_L4.yaml) compares sensory evidence, architecture, task relevance and population width.
219 registered runs complete training; no arms fail, remain censored, or remain unstarted.
1,095 population recordings pass the AWS numerical recount with no mismatches or missing expected artifacts.
Training, evaluation and archive exit records report success. The L4 is terminated and its root volume is removed.
The invoice remains unverified; the reservation is not measured spending.

At the registered final endpoint, predictive generalization fails its repeat-frame comparison in most runs.
89 of the prediction-only runs exceed that held-out forecast baseline, from the archived learning audit.
96 prediction-only runs enter that comparison; these are dependent conditions across the paired seeds.
Every run beats repetition on saved fitting paths. The exploratory diagnosis identifies a fitting-to-testing gap, not its causal mechanism.
This blocks treating that endpoint as successful generalizing prediction or evidence for predictive compression.

The stage-resolved follow-up identifies late-training overfitting.
219 runs beat repetition at the saved early stage, from `forecast_diagnosis_v1/summary.json` in the interpretation archive.
30 runs beat repetition at the registered final stage, from the same source.
208 runs decrease fitting error while increasing held-out error between those stages, from the same source.
These are dependent conditions; each matched scientific contrast retains three paired seed replicates.
The exact conditional-mean diagnostic supports fitting sampled training continuations; it does not identify a unique neural mechanism.
In the primary transient-odor comparison, excess forecast error comes almost entirely from vision.
The [follow-up diagnosis](docs/decisions/perception_rearing_policy.md#stage-resolved-forecast-diagnosis-18-october-2026) preserves all stages and the registered endpoint.
No early checkpoint replaces that endpoint, and no retraining occurs.

Task-dependent cue use remains measurable under the tested supervision and architectures.
The table reports refitted context-goal mean squared error after transient odor, with population width fixed at 128.
Context training combines prediction with a room-dependent goal loss; shared-task training adds a room-invariant goal loss.

| Architecture | Initialization | Prediction only | Shared task | Context task |
|---|---:|---:|---:|---:|
| Vanilla RNN | 0.042505 | 0.042643 | 0.039980 | 0.039466 |
| GRU | 0.041778 | 0.042784 | 0.040049 | 0.019308 |
| Causal Transformer | 0.042093 | 0.043459 | 0.041377 | 0.040132 |

3 paired seeds contribute to each cell, from `interpretation_v1/groups.json` in the registered archive.
The oracle context-blind error is 0.039771 on these paths.
The fitted current-input error is 0.043022 on the same paths.
The context-blind reference receives the true local goal field; it is not a fitted sensory agent.
Seeds change both initialization and the trajectory bank, so their variation includes both sources.
The [design record](docs/decisions/perception_rearing_policy.md#completed-results-and-measurement-limits) gives seed ranges, training stages, transfer results and inference limits.

Room decoding and goal error are separate assays. Population persistence also occurs in no-cue controls and initial models.
These measurements establish neither memory duration nor attractors, grid cells, reusable modules or social cognition.
This campaign adds no offline replay experiment. Earlier replay limitations remain in [the prior interpretation](../project5_symmetry/RESULTS_AND_IDEAS.md#108-scientific-interpretation-of-the-cue-aware-pilot-2026-10-18).
The [recount recipe](scripts/recount_multisensory_symmetry.py) verifies saved arrays and path rows without refitting or tuning the estimators.
`multisensory_symmetry_campaign` in [preparation.yaml](registries/preparation.yaml) owns current execution status and artifact locations.

The scaffold contains the supplied design, proposed experiment dependencies, configuration templates, and preparation tools.
The package runs selected legacy reference evaluations and bounded X1 software-development checks.
The exploratory spatial pilot uses the separately frozen CUDA protocol below.
The visually approved experiment series is now implemented in `series_tasks.py`, `active_learning.py`, and `series.py`.
Its focused fleet checks pass. The separately authorized pilot completed under `configs/protocols/series_L4_pilot.yaml`.
The first selected-checkpoint replay completed on the fleet.
The current milestone is the completed exploratory series pilot and recomputed endpoints.
The confirmatory campaign is not authorized.

AWS is the exclusive provider for future compute and new billable resources.
Historical GCP paths below identify existing artifacts; they are not instructions to launch new work there.
The [independent branch protocols](configs/protocols/independent_branches_preparation.yaml) preserve spatial evidence, memory dynamics, active checking, rearing, internal needs, transfer, and mechanism comparisons.
These protocols specify contrasts, controls, measurements and unresolved implementation needs. They do not authorize additional branch training.

### Approved experiment series

The `series` command runs task relevance, spatial location, memory probes, active checking, early experience, internal needs, and barrier transfer.
The forced-route arms reuse the existing final-response learner. Active movement uses a separate versioned action/input contract and on-policy recurrent actor-critic.
Each run preserves its configuration, source fingerprints, parent checkpoint, optimizer/random states, diagnostic bank, and population recordings.
Memory probes inherit a frozen parent. Transfer reports behavior before adaptation separately from weight learning under a fresh optimizer.
Rearing groups share the later task and adaptation budget. Need comparisons include fixed-weight energy probes and standardized map tests.
The spatial arms sample field peaks; they test location rather than the reliability gradient.
These are exploratory implementations. Passing checks does not support the original hypotheses.

```bash
uv run --locked --extra science-gpu map-dynamics --root . series \
  --config configs/protocols/series_L4_pilot.yaml \
  --output /YOUR/NEW/FLEET/OUTPUT --archive-root gs://YOUR/AUTHORIZED/ARCHIVE
```

The new pilot has its own two-GPU-hour authorization including setup. The original pilot allowance is not reused.
The current source, checks, launch state, and remaining work live in `approved_series_implementation` in [preparation.yaml](registries/preparation.yaml).

The pilot completed every declared row. Frozen-parent probes remain separate from training runs and independent replications.
The [summary recipe](scripts/summarize_series.py) recomputes forced policy accuracies from saved activity and weights and active returns from recorded rewards.
The recomputation matches the recorded forced endpoints. The shared-rule task learned; context-dependent tasks remained at chance.
Final greedy active evaluations reached no goals. These learning failures block scientific interpretations of rearing, checking, needs, and transfer.
The next scientific work needs working context-task and active-task learning controls before those comparisons can support claims.
The new VM and its boot disk are removed. The full source, checkpoints, recordings, and analysis remain archived.

The [frozen interpretation recipe](scripts/interpret_series.py) now locates failures within the saved pilot.
The context cue reaches the recurrent state, but its influence contracts across the delay.
Cue reversal changes no final decisions in the tested context-specific networks.
Active recordings show repeated ineffective actions and sparse cue exposure.
These findings locate current memory-use and exploration failures; they do not establish why training produced them.
The [design record](docs/decisions/perception_rearing_policy.md#frozen-pilot-interpretation) separates these observations from proposed causes and next controls.
Exact results, resource limits, and archive paths live in `approved_series_interpretation` in the preparation registry.

### Learning controls

The [CPU control protocol](configs/protocols/learning_controls_CPU.yaml) checks visible context and a short navigation task before delayed comparisons.
The cue overlay preserves routes, query timing, and episode length across forced conditions.
The direct-delay and curriculum arms share initialization and total update budgets.
They run only if the visible-cue control reaches the declared criterion. The navigation control runs independently.
The [runner](scripts/run_learning_controls.py) reuses the existing learners and preserves failed, blocked, and incomplete rows.
One initialization supplies calibration evidence, not a confirmatory comparison.
Current execution and artifacts live in `learning_controls_calibration` in the preparation registry.

The bounded CPU calibration completed and its endpoints were recomputed from saved recordings.
Visible-cue learning and short-route navigation pass their declared criteria.
The curriculum solves the longest-delay calibration while matched direct training remains at chance.
The curriculum fails the criterion across cue ages. A refitted response readout recovers information where the trained actor fails.
This result directs the next control toward timing robustness. It does not support an architecture-wide memory limit.
The service stopped successfully; no new GPU allocation or automatic retry occurred.

```bash
PYTHONPATH=src python scripts/run_learning_controls.py --root . \
  --config configs/protocols/learning_controls_CPU.yaml --output /YOUR/NEW/FLEET/OUTPUT
```

Run this command on the fleet under the recorded memory and time limits.
The protocol does not authorize a GPU allocation or a memory-architecture sweep.

### Memory failure diagnosis

The [diagnostic protocol](configs/protocols/memory_diagnostics_CPU.yaml) separates timing-dependent readout, sensory context, training schedule, and learning objective.
The [frozen readout analysis](scripts/analyze_memory_diagnostics.py) tests age-specific, pooled, and cross-age decoding on saved states.
The [matched training runner](scripts/run_memory_diagnostics.py) compares direct, sequential, and mixed timing exposure under PPO and supervised response learning.
A stationary cue-first assay holds location and background fixed while varying the wait before the query.
The moving condition retains the fixed-horizon calibration and its changing cue location.
Actual PPO gradient profiles come from sampled rollouts before selected updates, stored with full checkpoints.
The [summary recipe](scripts/summarize_memory_diagnostics.py) recomputes accuracy from raw held-out predictions and preserves incomplete arms.
Execution status, the preserved manifest-path launch failure, resource limits, and archive paths live in `memory_failure_diagnosis` in the preparation registry.
The diagnosis remains exploratory. It does not establish an animal mechanism or authorize a paid GPU launch.

The training process stops at its unchanged limit with completed and censored arms preserved.
Every original trained actor in the completed networks fails the criterion across all cue ages.
Actual PPO gradients weaken across the delay during direct training.
Cross-age readouts expose a timing-dependent code in the saved curriculum network.
Failures also occur with stationary input, so changing arena scenes is not necessary.
Mixed supervised training improves the descriptive average over mixed PPO on moving routes, but does not supply a reliable rescue.
The incomplete stationary supervised comparisons remain unresolved.
The preparation record contains exact counts, gradients, commands, censoring, and archive paths.

A [frozen readout intervention](scripts/test_frozen_readout_intervention.py) replaces the actor in the sole network with a qualifying pooled response decoder.
The new actor passes the unchanged criterion at every tested cue age on fresh routes.
The original actor fails on identical recurrent states; removing the cue returns the replacement actor to chance.
Recurrent and critic tensors remain byte-identical to the parent checkpoint.
This isolates a readout failure in one selected network, not a reliable training rescue across initializations.

The adversarial audit separates these measurements from a causal explanation.
These diagnostics use task-only learning; they do not test whether sensory prediction causes map sharing or context loss.
The supervised comparator retains critic and entropy losses, so it is not a pure supervised-learning control.
The fresh-route intervention reuses reset states and recurrent noise from the original evaluation.
Its result establishes route generalization under that fixed noise sample, not generalization to new noise samples.
The audit reproduces the raw intervention scores but leaves the cause of unsuccessful training unresolved.

### Proposed objective comparison

The [X1 objective protocol](configs/protocols/X1_objective_comparison.yaml) specifies the next exploratory comparison for review.
It compares prediction alone, prediction with shared or context-specific decisions, and task learning under those same rules.
A separate context-supervision control uses cross-entropy alone, without critic, entropy, or predictive losses.
The protocol fixes matched experience, new testing noise, context retention, cross-context spatial transfer, and explicit negative-result interpretations.
The predictive-only model trains once per initialization and supplies diagnostics for both rules.
The proposed compute cap includes setup, training, analysis, archival, and shutdown.
The [runner](scripts/run_objective_comparison.py) now implements matched random streams, round-robin checkpoints, pure supervision, and fixed cross-context spatial evaluation.
The full-dimension CPU engineering profile completes while final testing stays closed.
Focused checks cover matching, checkpoint continuation, supervision gradients, and planted spatial-transfer cases.
The owner approves one fresh spot L4 allocation with a total two-hour cap, including setup through shutdown.
GCP preempts that allocation during setup; the instance and boot disk are removed before CUDA validation or training.
No training result is available. The configuration blocks another allocation until the owner approves a replacement within the remaining budget.
The owner subsequently approves the AWS-only execution plan. The replacement has a conservative remaining cap covering setup through shutdown.
The objective runner now requires S3 and propagates archival failures. The AWS scripts reuse the declared CUDA update/continuation check.
The deployment requires an AWS Scheduler target and a guest timer for independent termination; the managed script retains host and CUDA memory caps.
AWS rejects the attempted spot allocations for insufficient capacity. No AWS GPU instance, CUDA check, or scientific training starts.
The owner requests A10G. Spot requests for `g5.xlarge` in three zones and `g5.2xlarge` in one zone also fail for insufficient capacity.
No spot A10G instance starts. The owner then approves on-demand with a USD10 ceiling.
The first on-demand allocation installs dependencies and detects A10G, then fails its CUDA check because the check reuses a checkpoint path across arms.
The worker archives the failure and requests shutdown before training. The corrected check uses a distinct path per arm; all assertions remain unchanged.
The corrected allocation is `i-0b0f1738be54a2e44`; independent termination is armed before the original deadline.
The failed allocation and its boot volume are removed. The replacement uses the remaining allowance; scientific settings stay unchanged.
The corrected CUDA check passes all declared check arms.
The archived training logs and endpoint checkpoints cover every planned network. The final evaluation archive is incomplete.
The [analysis recipe](scripts/summarize_objective_comparison.py) recomputes available predictions, coordinate errors and sensory-error means on AWS.
Its calibration passes and its comparisons find no score mismatches within the declared numerical tolerance.

The shared-rule actors solve their task in every available seed. Context-dependent actors remain at chance.
Direct context supervision improves short-delay performance in the available seeds but fails the requirement to succeed at every delay.
The result is a failure to learn delayed context under this training recipe; it does not identify a predictive-objective mechanism.
Spatial errors vary across task-trained seeds. The original archive lacks initial baselines and two endpoint evaluations.
The checkpoint follow-up below recovers those evaluations from the preserved endpoints.
The zero job/archive markers conflict with incomplete scientific artifacts; the early-stop cause remains unverified.
Both the GPU and CPU analysis instances are terminated, and the task-tagged volume list is empty.
Exact values, denominators, commands and artifact paths live in `objective_comparison_preparation.result_analysis` in the preparation registry.
The owner authorizes a checkpoint-only follow-up and a separate capped AWS CPU allocation.
The [follow-up recipe](scripts/analyze_checkpoint_followup.py) prepares missing endpoint and initial evaluations, matched pre/post-query outputs, and spatial-decoder sensitivity checks.
These additional fits are exploratory. They preserve the original protocol, model weights, evaluation scores and family splits.
The follow-up completes every requested evaluation and diagnostic job. Its recount finds no missing artifacts or score mismatches.
Context-dependent task actors and their age-specific output refits remain at chance across the declared seeds and ages.
Direct context supervision retains accessible short-delay information, but the tested readouts do not recover reliable long-delay performance.
Readouts can disagree on identical states. A lower post-query probe score does not establish erasure by the query.
Predictive states decode position better than paired initial states and current input in every seed under both reported spatial estimators.
The extreme coordinate errors depend on scaling and regularization; changing the solver alone reproduces the original errors.
This supports learned spatial decodability under the conditional assay, not a remapping mechanism or a general navigation claim.
The AWS checks pass and the worker terminates. The task-tagged volume inventory is empty; the final invoice remains unverified.
Exact paired values, commands, artifact paths and limitations live in `objective_comparison_preparation.checkpoint_followup`.
The owner now stops query and memory-access work and authorizes a predictive-only movement experiment.
Its [protocol](configs/protocols/predictive_movement.yaml) matches spatial exposure while changing experienced transitions in the existing arena.
The primary outcome is held-out sensory prediction; initial models and shuffled temporal sequences supply controls.
The [implementation](src/map_dynamics/predictive_movement.py) withholds future movement from prediction branches and contains no query or policy objective.
`predictive_movement_preparation` in the preparation registry owns the current AWS allocation and execution status.
The predictive movement campaign completes all declared endpoints and shared initial evaluations.
The independent forecast recount has complete coverage and finds no score mismatches.
Every paired initialization predicts its trained movement regime better than the counterpart trained on the other regime.
Intact temporal training also beats shuffled temporal training and the initial/repeat-frame baselines on held-out forecasts.
The secondary geometry metric changes with training after accounting for current visual similarity; it remains descriptive.
These results concern experience-specific prediction in one arena, not a general navigation or biological mechanism claim.
The ten Luna literature searches and checked source boundaries are integrated into [SOURCES.md](docs/SOURCES.md#checkpoint-follow-up-literature-18-october-2026).
The AWS allocation and current execution state belong to `objective_comparison_preparation.AWS_deployment` in the preparation registry.
The [AWS launcher](scripts/launch_objective_AWS.py) packages the source, requests one instance and arms independent termination before the worker can start.
Its required archive prefix must be new. The recorded allocation cap cannot be expanded through its command-line arguments.
Exact checks and profile artifacts live in `objective_comparison_preparation` in the preparation registry.

Run the engineering profile on the fleet under its recorded memory and wall limits:

```bash
PYTHONPATH=src python scripts/run_objective_comparison.py --root . \
  --config configs/protocols/X1_objective_comparison.yaml \
  --output /YOUR/NEW/FLEET/PROFILE --profile --device cpu --max-wall-seconds 120
```

### X1 forced-route development

`transient.py` reuses the exact C2 world. Two reserved RGB pixels display the context cue and final binary query.
The overlay replaces those pixels throughout each trial; it is a new observation protocol, not legacy checkpoint input.
Matched twins remain within corresponding domains. Delay counts transitions from the last cue frame to the decision.
Repeated cue frames repeat one noisy symbol. The context observer counts this as one evidence event.
The shared rule reports the query. The context-specific rule reports query XOR context.
Correct responses earn one; incorrect responses earn zero. Feedback appears after commitment.

`learning.py` reuses the unchanged legacy pRNN cell and predictive rollout with the extended input.
It adds policy/value heads and predictive, task, joint, detached-actor, and frozen-population loss routing.
PPO applies only to the final response. Every optimization epoch replays the full episode from its saved initial state and noise.
The new protocol uses Adam, no observation dropout, and an explicit combined update. It does not reproduce the historical training schedule.
Checkpoints contain model, optimizer, random states, counters, protocol, and implementation fingerprints.
Diagnostics use fixed paired histories and family splits; fitting data alone determine decoder preprocessing.
Population files contain the complete hidden trajectory, initial state, and noise.

Run the development command on the fleet inside its managed runner, with an external memory cap:

```bash
systemd-run --user --scope -p MemoryMax=2G -p CPUQuota=200% \
  env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
  uv run --locked --extra science map-dynamics --root . develop-x1 \
  --config configs/protocols/X1_development.yaml --output /YOUR/NEW/FLEET/OUTPUT
```

The command refuses existing output directories. `--stop-after` stops at a total rollout-update count.
Use `--resume /PATH/checkpoint.pt` and a new output directory to continue the identical configured protocol.
Caps restrict this command to short CPU development. They do not authorize the registered pilot.
The full-scale learner, room-report capacity control, fixed-readout transfer, and final campaign protocol remain pending.
Development choices and verification records live in `implementation.X1` in [preparation.yaml](registries/preparation.yaml).

The X1 draft uses the registered task and learning-mode combinations.
Evaluation delays remain evaluation settings and do not multiply the training arms.
Development seed identifiers are proposed preparation defaults, not frozen campaign decisions.
Positive controls require separate implementation and budgeting.

The source inventory records the current parent checkout as a candidate.
It does not declare that the current revision matches the submitted manuscript or original checkpoints.
Existing source files and historical results remain in the parent repository.

### Cue perception development

X1 also supports `identity`, `frozen_cnn`, and `trainable_cnn` visual pathways.
The CNN processes frames independently before the unchanged recurrent cell. It has no temporal state or pretrained weights.
The frozen CNN is a random-feature control. All pathways predict the same raw RGB targets.
Encoder initialization preserves the paired backbone, policy/value heads, and subsequent random draws.

`cue_contrast` changes the rendered cue separately from `cue_reliability`, which controls its truthfulness.
Zero contrast removes symbol identity. Nonzero representable contrast leaves the exact observer's validity-based posterior unchanged.
This is a rendering-sensitivity assay, not a calibrated perceptual threshold or a natural landmark task.
The observer rejects positive contrast that collapses under float32 rendering.

Diagnostics fit raw-cue, encoder-cue, post-cue recurrent, and delayed recurrent readouts on fitting families only.
The presented symbol and true context remain separate analyst targets. Neither enters the model as a label.
Population files include visual features as well as the complete recurrent trajectory, initial state, and noise.
The extended checkpoint contract records the encoder and contrast. Changed source/protocol rejects incompatible continuation.

Use the existing managed CPU command with `configs/protocols/X1_perception_development.yaml`.
Its limits remain development limits. The declared encoder-by-contrast runs and their status are recorded in
`discussion_checkpoint.development` in [preparation.yaml](registries/preparation.yaml).
The immediate-response control accepts `delay=0` and preserves the cue alongside the decision query.
The [immediate development config](configs/protocols/X1_immediate_development.yaml) trains the existing learner with task-only reward and one cue frame.
It also records delayed probes of that network. Predictive training still requires enough future frames for its horizon.
The control does not provide context labels to the learner. Zero contrast remains the uninformative condition.
Development verification does not establish successful recognition or isolate a forgetting mechanism.
Focused tests and the declared visible/null controls completed on the fleet.
Commands, artifacts, failed test attempts, and remaining scientific requirements are recorded in
`discussion_checkpoint.immediate_response_development` in [preparation.yaml](registries/preparation.yaml).
Scene-embedded cues remain pending. The approved series now implements exploratory rearing schedules and agent-selected movement with declared internal energy.

### Arena and spot-L4 pilot preparation

The [spatial L4 pilot](configs/protocols/X1_spatial_L4_pilot.yaml) fixes the arena, cue field, model, arms, splits, and stopping rules.
The Gaussian field changes cue reliability with distance to symmetry-related centers. Contrast stays fixed outside the null controls.
Each run uses a declared start site. The cue appears once, then disappears during the forced delay.
The observer uses the public reset protocol to determine reliability; true position never enters the learner.
This is a calibration arena, not a scene-embedded landmark-recognition task or free navigation.
Site comparisons change local views as well as reliability. Matched immediate/delayed comparisons remain within each site.

The learner now accepts `device="cuda"`, saves the CUDA random state, and copies diagnostic recordings to CPU.
Use `uv sync --locked --extra science-gpu` for the CUDA dependencies; `science` retains the CPU build.
The extras are mutually exclusive. The `develop-x1` command remains bounded CPU development.
The focused CPU checks and L4 smoke run passed, including CUDA checkpoint continuation.
`pilot-x1` runs the separately authorized exploratory pilot; it does not expand `develop-x1` caps.
The project owner authorizes one spot L4 for at most two GPU-hours, including setup.
The VM has an enforced lifetime and automatically deletes its boot disk. Pilot checkpoints stream to cloud storage.
The launch scripts are [start_L4_pilot.sh](scripts/start_L4_pilot.sh) and [run_L4_pilot.sh](scripts/run_L4_pilot.sh).
See `discussion_checkpoint.gpu_pilot_preparation` in [preparation.yaml](registries/preparation.yaml).

The pilot completed every declared run. The near-site immediate response cleared the fixed recognition criterion in both network initializations.
The delayed task-only and joint endpoints remained at the null-control accuracy within the fixed training budget.
This establishes immediate recognition for the near-site calibration task. It does not identify the cause of delayed learning failure.
All conditions and seeds remain in the saved results, including middle/far immediate responses and the null controls.
The [summary script](scripts/summarize_spatial_pilot.py) recomputes policy accuracy from checkpoints, recorded activity, and held-out targets.
Its CPU results match the CUDA endpoint accuracies. The run record links the full table and cloud archive.
The next analysis uses the existing decoder trajectories before a delayed supervised capacity control or further paid training.
The pilot VM and its boot disk are removed. The source, raw outputs, analysis recipe, and allocation record remain archived.

### Biological datasets, novelty, and learning algorithms

On 2026-10-16, six Luna reviews examined biological datasets, prior work, learning algorithms, and optimality.
The source-linked shortlist and unresolved access checks are in `research_review` in [preparation.yaml](registries/preparation.yaml).
No dataset was downloaded or analyzed during this review.

The preferred neural-learning anchor is the [Sun cue-delay-choice dataset](https://doi.org/10.25378/janelia.27273552).
The [de Cothi data and code](https://zenodo.org/records/6734981) provide a rat-human behavioral comparison.
Odor memory, delivered cue updates, fish avoidance, and fly orientation provide narrower complementary comparisons.
These tasks do not jointly establish a cross-species neural learning mechanism.

[Sun et al.](https://doi.org/10.1038/s41586-024-08548-w) already compare map development with recurrent, LSTM, Transformer, and latent-state models.
The proposed contribution therefore needs controlled evidence access, memory or policy interventions, and prospective predictions beyond model rankings.
Learning objectives, credit assignment, architecture, and sensory access remain separate experimental factors.
Bayes context accuracy, reward-optimal control, bounded-memory performance, and learning efficiency require different benchmarks.
All extensions remain proposed; the review does not change hypothesis status or authorize a campaign.

## Inputs needed before scientific work

Run `map-dynamics --root . needs` for the maintained requirements in [preparation.yaml](registries/preparation.yaml).

- For M0, locate a checkpoint with its configuration, trajectories, and the source manuscript.
- For M0, identify and test its source revision, input semantics, and heading aliases.
- For M1, implement the observer, split isolation, complete-state recording, and source-linked analysis.
- For M2, resolve the task timing, training delays, rewards, optimizer schedule, splits, and stopping budgets.
- Before launch, obtain hardware, compute limits, output paths, durable storage, and campaign authorization.

The historical external-drive locations were unavailable during initial inspection.
That observation does not establish that the assets are absent from the fleet or other storage.

## Design and provenance

| File | Role |
|---|---|
| [RESEARCH_SPEC.md](docs/RESEARCH_SPEC.md) | Scientific questions and inference boundaries |
| [IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) | Milestones, interfaces, data contracts, and acceptance criteria |
| [SOURCES.md](docs/SOURCES.md) | Supplied source ledger; inherited claims remain unaudited |
| [experiments.yaml](registries/experiments.yaml) | Original X0–X5 dependencies and proposed protocols |
| [claims.yaml](registries/claims.yaml) | Original hypotheses, all untested |
| [preparation.yaml](registries/preparation.yaml) | Current unresolved preparation and launch requirements |
| [assets.csv](registries/assets.csv) | Selected source inventory; no model compatibility claim |
| [PACKAGE_MANIFEST.json](PACKAGE_MANIFEST.json) | Input locations and checksums after migration |

The original package [README](docs/DESIGN_README.md), [agent instructions](docs/DESIGN_AGENTS.md),
and [manifest](docs/PACKAGE_MANIFEST.json) remain unchanged as supplied records.
The [combined document](docs/map_dynamics_research_and_repo_spec.md) also remains unchanged.
Historical links inside those supplied documents use their original package layout.
The table above gives the maintained paths in this checkout.

Configuration templates live under `configs/`.
Preparation tools and the implemented reference pipeline live under `src/map_dynamics/`.
Later scientific modules will be added with their real implementation and focused checks.
The [contributor instructions](AGENTS.md) govern changes to this package.

Setup follows the [uv project layout](https://docs.astral.sh/uv/concepts/projects/init/)
and [locking workflow](https://docs.astral.sh/uv/concepts/projects/sync/).
Preparation parses configuration with [PyYAML safe loading](https://pyyaml.org/wiki/PyYAMLDocumentation).

## Verification record

On 2026-10-15, installation and preparation checks ran on `cpu-angad` with Python 3.12.
`uv run --locked pytest -q tests` returned `9 passed` and exit code 0.
`uv run --locked map-dynamics --root . validate` returned `preparation_consistent` and exit code 0.
The validator kept scientific execution unverified and launchability false.

Source on the fleet: `~/symm/map_dynamics/`.
Initial draft plans: `~/symm/results/map_dynamics/setup/prepared/`.
Verification logs: `~/symm/results/map_dynamics/setup/`.
The fleet run registry records setup under `map-dynamics-setup`.

The initial install failed with exit code 134 when the worker thread pool could not initialize under the memory cap.
Restricting worker threads resolved installation without changing the cap.
The initial preparation tests failed because the API and CLI were not yet implemented.
The logs preserve those failures in `install.log` and `tests_before.log`.

These results establish preparation behavior. The later learning and causal acceptance criteria remain unexecuted.

### Reference pipeline milestone

On 2026-10-15, the focused suite returned `23 passed` and exit code 0 on cpu-angad.
The suite reports one deprecation warning from the preserved legacy TorchScript code.
The check used `MAP_DYNAMICS_LEGACY_ROOT=.../legacy_reference .venv/bin/python -m pytest -q tests`.
Scientific tests include exact input identity, transition equivariance, known observer posteriors, family splits, decoder nulls, weak-signal detection, and fixed-versus-refitted readouts.

The real command `map-dynamics --root . replay-legacy --config configs/protocols/X0_replay.yaml --output ~/symm/results/map_dynamics/x0/reference_01` returned exit code 0.
The bundle contains `report.json`, `metrics.csv`, `manifest.json`, `splits.json`, input banks, and complete-state recordings.
Logs live in `~/symm/results/map_dynamics/x0/`.

The selected checkpoints are weight-only. They cannot reproduce exact optimizer or RNG continuation.
The audit verifies evaluation compatibility with the pinned source, not identity with the original training environment.
The manuscript fingerprint and `flip` alias remain unreconciled.
No cloud archive of this new bundle is verified.
The X1 pilot and all causal or transfer claims remain untested.

### X1 software-development milestone

On 2026-10-16, `MAP_DYNAMICS_LEGACY_ROOT=.../legacy_reference uv run --locked --extra science pytest -q tests`
returned `41 passed` and exit code 0 on cpu-angad. The inherited TorchScript deprecation warning remains.
The tests cover paired inputs, cue posteriors, response timing, gradient routing, prediction isolation, and exact checkpoint continuation.
The capped `develop-x1` command returned `complete_development_run` and exit code 0.
The artifact directory contains checkpoints, fixed diagnostic banks, population recordings, metrics, and source provenance.
Independent review identified a runtime flag missing from the continuation contract. The regression now rejects a changed execution path.
The final development artifact directory is `smoke_reviewed/`; the initial run and failed regression logs remain preserved.
Logs and outputs live under `cpu-angad:~/symm/results/map_dynamics/x1_development_20261016/`.
Preparation validation returned `preparation_consistent` with launchability false.
These checks establish execution and continuation. They do not establish learning quality or support a study hypothesis.

### Perception software-development milestone

On 2026-10-17, the focused command `MAP_DYNAMICS_LEGACY_ROOT=legacy_reference uv run --locked --extra science pytest -q tests/test_x1.py`
returned `24 passed` and exit code 0 on cpu-angad. The inherited TorchScript warning remains.
The tests include cue-contrast rendering, known positive/null readouts, framewise encoding, gradient routing, paired initialization, and exact continuation.
The preserved red run returned six expected failures before implementation.

The sequential development matrix completed all nine declared encoder-by-contrast arms, each with exit code 0.
Each arm uses the same seed and four updates, within the existing CPU development caps.
These are execution checks, not independent scientific replicates or evidence of learning quality.
The matrix report and per-arm checkpoints, diagnostics, banks, and population files live at
`cpu-angad:~/symm/results/map_dynamics/perception_development_20261017/`.
Completed artifacts are archived at `gs://perseus-swe-rl/scratch/map_dynamics/perception_development_20261017/`.
The source/config snapshots, failed tests, final tests, and matrix driver are retained with those artifacts.
The preparation validator returned `preparation_consistent` with exit code 0; scientific launchability remains false.

### Package code organization milestone, 19 October 2026

The reorganization and the two defect fixes ran on the Mac checkout. No training, allocation, or scientific analysis ran.
Before the change, the suite reported 10 failures: the withdrawal decoder, the preparation validator, the legacy import, and the geometry control.
The withdrawal failures were order-dependent; the suite passed or failed on import order alone.

The focused command `MAP_DYNAMICS_LEGACY_ROOT="$PWD/legacy_reference" .venv/bin/python -m pytest -q tests`
returns `351 passed, 2 skipped` and exit code 0.
`PYTHONPATH=src .venv/bin/python -m map_dynamics.cli --root . validate` returns `preparation_consistent`.
The engineering profile `python -m map_dynamics.full_program --root . --config configs/protocols/X0_X5_campaign.yaml --out <new path> --device cpu --profile`
completes its 7 selected cases and returns exit code 0.
The profile is an engineering check. It does not establish a scientific result.

The recorded source bundle in the campaign archive remains the record of the code that produced the closed campaign.
The current tree reproduces the campaign's execution behaviour, not its byte-for-byte source manifest.
No hypothesis status, denominator, archived result, or scientific limit changes.
`docs/decisions/perception_rearing_policy.md` records the rationale, the affected boundaries, and the regression tests.
