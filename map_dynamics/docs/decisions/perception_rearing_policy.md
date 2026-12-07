# Perception, rearing, and state-dependent policy learning

Decision date: 17 October 2026. Status: accepted study direction; scientific hypotheses remain untested.

This is the maintained design record for the discussion of cue perception, developmental experience, and policy feedback.
The audience is the project owner and implementation contributors. The supplied research specification remains immutable.
The README owns current implementation status. `registries/preparation.yaml` owns experiment amendments, source evidence, run pointers, and unresolved requirements.

## Scientific question

New authorization, 18 October 2026: the owner requests completion of the supplied X0–X5 program and approves a separate USD50 campaign.
This request reactivates the original memory, checking, experience-order and prospective-transfer aims below.
The earlier movement-only direction remains the record of that completed campaign; its source, results, budget and deadlines remain unchanged.
`full_program_campaign` in the preparation registry owns new implementation, execution and result status.
The first new comparison adds pure supervised response learning to the existing matched-objective assay.
Current-X1 dynamics reuse the parent Jacobian and intervention methods rather than rebuilding them.
Active checking requires successful task learning and controlled future evidence; transfer requires predictions frozen before new outcomes.
The independent scale axes require physical units, not a relabeling of room-side changes.
All new findings remain exploratory unless their selection, split and evaluation were fixed before inspecting the corresponding outcomes.
The executable exploratory protocol is `configs/protocols/X0_X5_campaign.yaml`.
The source passes the bounded AWS engineering profile before allocation. The campaign uses one dedicated L4 and preserves every registered execution status.
Initial zonal allocation requests failed because AWS lacked capacity. Regional placement succeeds without changing the scientific source, budget or original stop.

### X0–X5 evaluation closeout, 18 October 2026

The broader question concerns task relevance, population dynamics, active checking, experience order, and transfer under symmetry.
The campaign completes its permitted executions and bounded AWS recount without extending the original deadline.
The historical replay remains blocked. Execution success does not establish the proposed mechanisms.

| Branch | Execution denominator | Evaluated finding and boundary |
|---|---:|---|
| X0 historical replay | 1 blocked | Exact original checkpoints remain unavailable; no substitute replay is scored. |
| X1 task relevance | 21 complete | Shared-rule actors meet competence. Context-dependent actors and the context-supervision control fail the frozen criterion. |
| X2 population dynamics | 21 complete | Initial, final, and zero-input measurements are retained. Saved topology scalars do not establish spatial attractors or grid cells. |
| X3 active checking | 48 complete | Every learner fails the competence criterion. Prescribed-history axes and prediction-only feedback cannot rescue a behavioral-use claim. |
| X4 experience order | 45 complete | None of the 36 common-phase branches meets criterion. The 9 prediction-only pretraining records have no applicable behavioral criterion. |
| X5 physical transfer | 414 complete | Every 405 adaptation curve ends at chance. The 9 prospective predictor records are separate from those curves. |

0.003731 is the predictive parent's mean stored sensory MSE at cue age 64, across three network seeds.
0.041346 is the repeat-observation comparator in the same cells.
The loss includes current-observation reconstruction and future offsets; this is not evidence for long-delay room memory.
0.5 is the final physical response accuracy for every adaptation curve.
1.0 is the saved history observer accuracy on those same evaluations.
The history filter is not independently replayed by this recount.

Prospective predictions precede untouched outcomes and match recorded descriptors and initialization hashes.
Every untouched outcome has the same adaptation error, so low prediction MSE cannot establish useful outcome discrimination.
Size, path length, and cue-age predictors are constant-input baselines in this layout split.
Scale cases use a separate landmark seed and omit the baseline-valued scale arm.
A comparison against development baselines therefore changes layout as well as scale.

Population topology retains initialization, marginal-shuffle, and zero-input comparisons.
Full time-matched spatial nulls and time-mean residual controls remain absent.
The independent recount aggregates saved topology scalars; it does not independently replay the topology estimator.
X1/X3 differences also change population size, actions, and training procedure, so they do not isolate autonomous experience.

The maintained paper notes, section10.10 of `project5_symmetry/RESULTS_AND_IDEAS.md`, record measured values and the next scientific decision.
The AWS source is `/var/tmp/manas-map-program-20261018-bf7a/analysis_evidence_v1/summarize_v1.py`.
Its output is `analysis_results_v1/interpretation_v1/summary.json` under that root.
`summarize_limits_v1.py` separates common-phase criterion failures from inapplicable pretraining criterion fields.
The registry owns exact recount commands and the verified `analysis/evaluated_v1.tgz` archive.
No new training, protocol revision, seed retry, or allocation follows from this interpretation.

Earlier execution direction, 18 October 2026: the owner stops the query and memory-access branch.
The active experiment studies predictive representations through movement statistics with matched spatial exposure.
Earlier query protocols and results remain historical. They are not prerequisites for further predictive-learning experiments.
The active question is how experience, environmental structure and prediction horizon shape predictive spatial representations.
The broader program below remains a design record; stopped branches are not active execution requirements.

How do sensory experience and behavioral demands jointly shape a predictive spatial representation?
The original question remains when a learner shares spatial structure, preserves contextual distinctions, or checks the environment again.
The rearing arm asks whether earlier experience changes those outcomes after the learner enters a common environment.
The policy arm asks how internal needs and external sensory evidence change behavior and the experience available for subsequent learning.
Both arms remain in the program. Neither requires a complete simulated visual cortex or mandatory animal-data acquisition.

The relevant distinctions are:

1. Evidence available in the permitted sensory and movement history.
2. Cue information accessible in visual features immediately after exposure.
3. Information accessible in recurrent activity during the delay.
4. Information used by the current policy.
5. How the resulting actions change future evidence and weight learning.

These are operational measurements, not an assertion that biological perception and memory occupy independent serial modules.
Successful decoding does not establish behavioral use. Failed decoding does not establish that all information is absent.

## Architecture and learning factors

The reference remains the preserved pRNN cell driven directly by local RGB and declared arrival signals.
A comparison adds a framewise visual encoder before the same recurrent cell and prediction, policy, and value heads.
The encoder receives the complete frame; it receives no cue label, context, coordinate, route ID, or Bayes belief.
The initial encoder comparison has no additional recurrent state, pooling, batch normalization, or pretrained weights.
It distinguishes an identity pathway, a frozen random convolutional encoder, and a trainable convolutional encoder.
Frozen random features are a control for a fixed transformation, not a model of mature visual cortex.
Pretrained visual encoders and recurrent sensory feedback remain later mechanism-specific comparisons.

Keep these factors separate:

| Factor | Main distinction |
|---|---|
| Sensory access | Which visual, motion, and later nonvisual signals are available |
| Sensory encoding | Identity, fixed features, or plastic features |
| Memory architecture | pRNN first; GRU/LSTM, Transformer, Mamba, and structured models later |
| Objective | Sensory prediction, task return, or a declared combination |
| Credit assignment | BPTT and explicitly derived online/local alternatives |
| Optimizer | Adam, SGD, or the preserved legacy schedule |
| Experience | Imposed histories, active sampling, rearing order, and offline replay |

RFLO and e-prop are computational learning algorithms motivated by locality and eligibility traces.
BTSP and STDP refer to biological plasticity mechanisms and their explicit computational models.
Replacing Adam does not implement a biological plasticity rule.
The layer-normalized legacy cell couples units; a local rule requires a derivation for that cell.
Changing the cell, normalization, objective, and rule together cannot isolate an update-rule effect.

## Cue perception and environmental variables

Cue validity is the probability that a displayed symbol identifies the true context.
Cue contrast controls its rendered appearance. Duration controls exposure, not independent evidence count.
Repeated copies of one noisy symbol remain one evidence event.

| Variable | Required separation or control |
|---|---|
| Visibility | Contrast, size, occlusion, and clutter versus cue validity |
| Discriminability | Immediate cue-identity readout versus delayed context readout |
| Recognition across views | Same cue under position, viewpoint, texture, and lighting changes |
| Sensory redundancy | Different locations producing the same current observation |
| Sensorimotor correlations | Cue identity, heading, movement, and context correlations |
| Predictive relevance | Whether a distinction changes targets within the trained horizon |
| Exposure | Dwell, viewing frequency, speed, and repeated versus independent samples |
| Learning history | Prior environments, presentation order, and common later adaptation |
| Sensory conflict | Visual evidence against motion or another declared modality |
| Visual complexity | Clutter and predictability separately from cue information and task difficulty |

Naturalness is not defined by one image-complexity score. NCA-generated images are an optional renderer, not a necessary environment family.
Changing background predictability can change raw-pixel prediction demands without changing cue truthfulness.
The initial fixed-pixel cue remains a calibration signal. It does not establish landmark recognition or natural vision.
Scene-embedded cues and controlled appearance changes follow a working perception assay.

The first implementation changes contrast without adding pixel noise.
For any representable nonzero contrast, an exact observer can still identify the displayed symbol.
Its posterior therefore depends on cue validity, not contrast magnitude.
At zero contrast, symbol identities coincide and the context posterior remains the prior.
Positive contrast that collapses under float32 storage must fail rather than silently become zero contrast.
This experiment tests learner sensitivity to rendering; it does not claim a calibrated biological detection threshold.

Diagnostic cue classifiers fit on fitting families only and never backpropagate into the agent.
Record the presented symbol separately from true context in analyst metadata.
Measure raw input and encoder cue access, post-cue recurrent context access, delayed access, and task behavior.
Equal immediate classification accuracy does not imply identical internal representations.
A separately trained immediate-response capacity control remains necessary before attributing a scientific failure to forgetting.
The implementation accepts zero delay: commitment occurs on the last cue frame, with the cue and query both visible.
With one cue frame this is a single-frame trial. The agent receives no preceding context-specific history or precommitment reward.
Zero contrast removes the symbol in this condition as well. With no cue exposure, zero delay remains an uninformative control.
The control uses task-only learning through the existing policy and recurrent cell, with the same optional visual encoder.
It does not use an auxiliary context label or a prediction target that discloses context.
Predictive learning still requires a training episode longer than its declared prediction horizon.
The immediate development config also records delayed probes of the same trained network.
Those probes test transfer from immediate-response training; they are not a matched delayed-training comparison.
Short development runs verify execution and continuation, not that the learner reaches a recognition criterion.

## Rearing and policy feedback

The rearing bridge changes experienced statistics and then evaluates all groups on common histories.
Candidate manipulations include cue-heading correlations, visual redundancy, route structure, and cue availability.
Vary one declared factor first. Terms such as lab-like and wild-like must resolve to these parameters.
They are not evidence that laboratory and wild animals differ in the predicted way.
Match total experience and use a common final adaptation phase. Separate optimizer continuation from reset.
Report history dependence unless recovery and alternative controls justify a stronger critical-period or hysteresis claim.

Internal body state, such as modeled energy, is distinct from recurrent memory state.
The planned policy reads the predictive state and declared body variables, not the true external world state.
The predictive-state variants withhold body state, provide it as input, or additionally predict it.
These are distinct input/objective experiments. Reward timing and body observations must enter the observer's information contract.

The reference closed loop lets the map learn prediction while the policy learns its declared reward.
Stop policy gradients at the map to isolate indirect effects through sampled experience.
Joint task gradients are a separate comparison.
Intrinsic prediction-error reward, external reward, and homeostatic reward remain separate declared conditions.
Prediction error must not automatically be interpreted as information gain; unpredictable noise is a competing source of error.

Distinguish immediate action changes under fixed weights from policy learning and representational learning.
Use frozen-map, frozen-policy, standardized-history, and cross-yoked predictive-learning controls where they identify the stated contrast.
Do not apply uncorrected on-policy PPO to another policy's replayed actions.
Future movement used by a conditional prediction branch must never enter the live action-selection state.
Prediction under recorded actions does not by itself establish correct counterfactual planning under arbitrary actions.

## Ordered experiment amendments

### Visual review before implementation

The project owner requests images of the arenas and experiment designs before simulator implementation proceeds.
The [arena gallery](../arena_gallery.html) contains the real current arena render and proposed schematics for the following series.
The gallery is a design artifact. It does not establish executable protocols, successful learning, or new scientific results.
The pinned pilot and supplied specification remain unchanged.

| Design | Existing study owner | Manipulation | Main comparison and interpretation |
|---|---|---|---|
| Task relevance | X1 | Shared versus context-dependent response rule | Match sensory histories and compare coding development and decisions; task difficulty remains a competing explanation |
| Spatial development | X1 and X2 | Relocate paired cue fields and decisions independently | Balance exposure and cue age; a spatial pattern does not establish propagation of plasticity |
| Memory dynamics | X2-D | Quiet, distracting, or conflicting delay under frozen weights | Compare time-specific and transferred readers, then targeted/control perturbations; failed decoding does not prove erasure |
| Active checking | X3 | Direct route versus informative or uninformative detour | Separate checking cost from reliability; detour preference alone does not establish information-seeking |
| Early experience | X4-R | Reliable versus unreliable early cues, then common adaptation | Match total experience and current recognition; do not infer irreversible developmental effects |
| Internal needs | X3-S | Explicit modeled energy with competing goals | Freeze weights for immediate choices, then allow learning and use common map probes; choices alone do not establish map changes |
| Transfer | X5-T | Held-out routes, landmark locations, or extent in separate tests | Freeze predictions before transfer; distinguish no-update behavior from adaptation |

The gallery uses the current half-turn-symmetric square as the shared base.
The transfer panel adds illustrative paired barriers; the final held-out layout bank remains a protocol decision.
Cue and response markers, heat overlays, and drawn paths are analyst annotations, not extra agent inputs.
The current cue remains a reserved-pixel overlay sampled at reset.
Proposed spatial cue encounters, active navigation, distractors, experience schedules, energy, and transfer barriers are not implemented by this gallery.
Network and layout replication, final budgets, cue schedules, goal values, splits, and prospective selection rules must be fixed before a scientific launch.
Architecture and learning-rule comparisons remain separate replications after an interpretable effect.
The project owner approves the visual designs and their implementation.
The project owner separately authorizes a new spot-L4 pilot capped at two GPU-hours, including setup.
This authorization does not reuse the completed spatial pilot allocation or authorize a confirmatory campaign.

### Approved implementation contract

`series_tasks.py` adds cue and decision waypoints, route-matched interference, and an active movement environment.
The existing `C2World` accepts paired barriers while the pinned legacy implementation remains unchanged.
Forced tasks retain their existing input width and final-response learner.
Active tasks use local RGB plus realized speed, axis heading, previous action, previous reward, and explicit energy.
Movement and responses are agent-selected in active tasks. Coordinates and context labels remain analyst metadata.
The active observer conditions on chosen actions and includes cue absence, arrival signals, and feedback.
Active training uses fresh complete episodes and one recurrent actor-critic replay per update.
The return objective is a discounted finite-horizon sum; returns are zero after the declared deadline.
The exact actor-gradient check distinguishes the discounted sum from averaging by realized episode length.

The series runner preserves parent checkpoint links, phase schedules, source hashes, raw banks, population states, and optimizer/RNG state.
Rearing groups continue optimizer state into the common phase. Transfer starts from parent weights with a fresh optimizer.
Memory probes use a frozen parent rather than counting another independent network.
Need comparisons include fixed-weight energy probes and a common route with standardized energy.
The initial spatial arms sample field peaks. Their comparison tests cue/decision location; it does not isolate a reliability-gradient effect.
The exploratory pilot config fixes update and wall-time budgets before launch. Failed, incomplete, and unstarted arms remain in its summary.
The approved pilot completed and its saved-state endpoint recomputation passed.
The shared-rule task learned, while context-dependent forced tasks remained at chance.
Final greedy active evaluations reached no goals. Those learning failures block mechanism, rearing, checking, needs, and transfer conclusions.
The transfer parent did not learn the context task, so its child does not test transfer of successfully learned contextual distinctions.
The next scientific protocol needs working context-task and active-task learning controls. Implementation success is not evidence for the proposed hypotheses.
Artifacts and allocation closeout remain in `approved_series_implementation` in the preparation registry.

The original X0-X5 program and untested claims remain intact. Amendments do not create an exhaustive Cartesian sweep.

| ID | Question and comparison | Endpoint and failure interpretation | Dependencies |
|---|---|---|---|
| X1-P | Does visual processing change immediate cue access and later retention? Identity, frozen random CNN, trainable CNN; contrast null and nonzero controls | Cue-symbol access, context access, policy accuracy; an encoder effect does not establish a V1 mechanism | Existing X1; immediate-response capacity control before scientific interpretation |
| X2-D | Does context disappear, recode, suffer interference, or remain unused? Matched histories and targeted versus control perturbations | Held-out response prediction and fixed/refitted readouts; clustering alone cannot establish attractors | X1-P calibration and original X2 |
| X4-R | Does rearing change later learning after current evidence is matched? Different cue-motion statistics followed by common tests and adaptation | Initial cue access, retention, adaptation cost, interference; a difference explained by current sensory difficulty is not an isolated memory effect | X1-P and original X4 controls |
| X3-S | How do internal needs and external evidence change policy and subsequent maps? Frozen and adaptive maps/policies, declared state access | Acute choices, experienced evidence, standardized retention, later weight changes; changed routes alone do not identify improved memory | Active environment, state contract, valid observer, original X3 |
| X2-RP | Does learned structure constrain offline replay? Decode online and offline activity with ambiguity-aware readouts | Coherence, content, and direction controls; undecodable room identity blocks room-specific replay claims | Verified online code and original dynamics tests |
| X5-T | Can pre-transfer measurements predict new-environment learning and compensation? Freeze predictions before held-out layouts | Transfer, adaptation, and interference against cue-age, route, and size baselines | Working mechanism from preceding experiments |

Architecture families, multisensory perturbations, learning rules, and organism comparisons are selected replications after the first interpretable result.
They are retained directions, not claims of implementation or a commitment to run every combination.
Animal comparisons require a species, accessible dataset, and a matched observable; no animal acquisition is a dependency.
The existing dataset shortlist in `preparation.yaml` remains the owner of those candidates.

## Frozen pilot interpretation

The frozen analysis locates memory-use and exploration failures in the exploratory series.
It does not establish a new cognitive-map mechanism.
The analysis uses saved initial and final checkpoints with matched routes, queries, reset states, and recurrent noise.
It preserves the original family split and performs no parameter updates.
The analysis is post hoc; the existing testing families do not become a fresh confirmatory sample.

100% context decoding at cue onset occurs in each context-specific initialization.
50% context decoding at the decision equals the guessing baseline in each initialization.
Each estimate uses 32 testing trials from eight route families.
Matched hidden-state distances contract across the delay and approach the float32 numerical scale.
Most final pairs retain nonzero differences; chance decoding does not establish complete information loss.
Reversing the earlier cue changes no tested final decisions in either initialization.

The diagnostic gradient of final cross-entropy with respect to the cue is much smaller than its gradient with respect to the current query.
This calculation diagnoses the frozen network; it does not reproduce the stochastic PPO gradient during training.
Vanishing gradients and temporal credit assignment remain candidate explanations for the learned weights.
These are established recurrent-network issues, discussed by [Pascanu and colleagues](https://arxiv.org/abs/1211.5063).
The current observations do not establish attractors, a universal memory limit, or a biological mechanism.

The forced series uses task-only learning from fresh initialization, except for the declared parent-weight branches.
It preserves the legacy cell, not a previously trained spatial map.
The prediction loss is inactive in these forced arms.
This pilot therefore cannot identify predictive learning as the cause of context contraction.
The successful shared-rule comparator reads the current query and does not require context memory.

Zero training cue encounters occur in the cheap, costly, and null-cue checking arms of seed 9.
Each of those arms contains 128 training episodes.
Their final model parameters are exactly equal.
The differing cue costs and reliabilities never affect those training histories.
Their equality cannot establish insensitivity to information or checking cost.
Other active arms encounter cues rarely and do not acquire successful greedy navigation.

Recorded policies repeat ineffective actions, including turning in place, staying, and moving against a boundary.
These are observed action patterns; they do not prove a latent dynamical attractor.
Privileged graph search finds reachable cue and goal sites within the episode deadline.
Reachability does not supply an observation-only navigation baseline or rule out all implementation errors.

The pilot design runs broader comparisons before delayed-task and navigation learning controls work.
That limits interpretation of rearing, checking, need-dependent control, and transfer.
The next priority is a matched delay curriculum with a continuously visible-cue control.
A separate short-route navigation control should establish goal learning before testing cue detours.
Only after these controls work should a matched memory architecture comparison test whether the contraction depends on the recurrent cell.
These are proposed next controls, not implemented changes or authorization for another paid run.

The deterministic recipe is `scripts/interpret_series.py`.
Its structured results and the cue-retention plot live under the existing pilot archive's `interpretation.tar.gz`.
Known positive/null decoder and distance controls recover their chosen answers.
CPU replay preserves all checked saved policy decisions.
The exact command, exit code, and boundaries live in `approved_series_interpretation` in `registries/preparation.yaml`.

## Learning controls after the failed pilot

The project owner requests the proposed controls with efficient and correct execution.
The new protocol uses bounded CPU training and reuses the existing on-policy learners.
No historical GPU allowance is reused.

The visible-cue control precedes the direct-delay and delay-curriculum comparisons.
The original task freezes movement during cue exposure, so changing its cue duration would also change the route.
`FixedHorizonCueTask` instead changes the cue overlay on a fixed underlying route.
Episode length, query timing, route generation, and model initialization remain matched.
The brief-cue curriculum moves cue presentation earlier within the fixed trial.
The direct-delay comparator receives the same number of updates at the longest age.
Both groups use the same final evaluation bank at each cue age.
Cue presentation occurs at different positions along the route; this is a learning control, not a pure duration assay in fixed sensory conditions.

The navigation control puts a rewarding goal one forward movement from reset, followed by an explicit goal claim.
It retains the existing action interface, step cost, goal utility, and terminal versus truncated distinction.
It adds no privileged input, action mask, or shaping reward.
The navigation control runs independently of visible-cue success.

The protocol declares one initialization, fixed update budgets, and hard process limits before training.
Delayed arms remain blocked if the visible-cue criterion fails. All declared outcomes remain in the record.
There are no automatic retries or performance-dependent extensions.
An architecture comparison remains dependent on working learning controls.

The method search found prior work on delay curricula and memory dynamics in [Haviv and colleagues](https://proceedings.mlr.press/v97/haviv19a.html).
This control adapts an established strategy; it is not a novelty claim or a faithful reproduction of their experiment.
The frozen config is `configs/protocols/learning_controls_CPU.yaml`.
Current checks, artifacts, and conclusions belong to `learning_controls_calibration` in `registries/preparation.yaml`.

The fixed CPU calibration completed every declared arm without retries.
The visible-cue control reaches perfect held-out performance from a guessing baseline.
The short-route navigation control also reaches perfect final greedy performance from no initial successes.
Saved initial weights match exactly across the forced arms.
The curriculum reaches perfect performance at the longest cue age, while matched direct training stays at chance.
This supplies a constructive long-delay solution using the existing cell in this calibration.
It does not establish that the historical waypoint task is solved.

The curriculum fails its prospective criterion across all cue ages.
At a shorter cue age, the trained policy performs below chance while a refitted response readout performs above the declared criterion.
Reversing the cue changes the policy's responses; removing cue identity returns performance to chance.
These observations support a timing-dependent failure to use the representation.
Temporal recoding, interference during the curriculum, and other causes still need matched tests.
The existing recordings do not establish an attractor or a biological mechanism.

The criterion stays unchanged. No failed age is removed from the result.
An architecture comparison remains deferred because timing robustness fails, and the current cell already solves the longest delay under one training history.
The next proposed comparator mixes cue ages under a fixed budget and uses fresh evaluation routes.
This is a new protocol to specify, not an automatic retry of the completed calibration.
Exact endpoints and denominators trace to `scripts/summarize_learning_controls.py` and the structured preparation record.

## Neuroscience and novelty boundaries

The owner requests a bounded diagnosis of the memory failures before further interpretation.
The frozen protocol is `configs/protocols/memory_diagnostics_CPU.yaml`.
The new diagnosis first tests age-specific, pooled, and cross-age readouts on saved states.
It then crosses training schedule, response objective, and sensory conditions with paired independent initializations.
The stationary condition presents the cue at reset and holds the view and location fixed during the delay.
Its trial length varies; the moving condition retains the existing fixed horizon and changing cue location.
PPO retains the existing objective. The supervised comparator replaces the actor objective with response cross-entropy and retains critic and entropy terms.
Supervised labels are training information, not inputs to the agent.
The frozen protocol calls this richer teaching information; that description needs correction for the deterministic binary task.
The chosen action and its correctness reward already determine the correct target.
The supervised comparison therefore changes the response loss and how it uses feedback, not the information recoverable from feedback.
The frozen source and protocol remain unchanged; this correction affects interpretation only.
Actual PPO gradients are captured on sampled training rollouts before selected updates and stored with those rollouts and full checkpoints.
This separates a measured training gradient from the earlier frozen cross-entropy sensitivity diagnostic.
The run preserves failed arms, time limits, and the existing success criterion.
No paid GPU launch or animal-mechanism claim follows from this diagnosis.
The canonical preparation record owns exact resources, outputs, checks, and current status.

The process limit stops the training writer before every declared arm completes.
The source summary retains an interrupted row as running; service closeout establishes that the process has stopped.
Unrun and interrupted arms are censored, not measured learning failures.
Every original trained actor in the completed networks fails the unchanged criterion across all cue ages.
Fresh moving-route comparisons include all declared schedules, objectives, and initialization seeds.
Stationary PPO comparisons also complete; stationary supervised comparisons remain partly unrun.
The raw recomputation checks held-out policy predictions and refitted decoder results against the saved source outputs.
Actual sampled PPO gradients show temporal attenuation during direct training.
The saved curriculum supports age-specific linear decoding but poor transfer of the decoding rule across ages.
Pooled linear decoding also fails at an age where the age-specific decoder recovers the response.
This supports timing dependence under the tested readouts, not absence of information or a universal readout impossibility.
Stationary-input failures show that changing arena scenes are not necessary for failure.
Mixed supervised learning improves the descriptive average over mixed PPO on moving routes but does not meet the criterion in every age.
The feedback audit reconstructs the binary target from saved actions and correctness rewards and verifies saved-policy replay.
The diagnosed problems remain computational learning and readout failures.
Their relative causal contributions, including recurrent noise and actor-critic interference, remain unresolved.
The diagnosis supplies neither an animal mechanism nor evidence that predictive map sharing caused the failures.

The pooled response decoder qualifies across ages in one completed network, moving mixed supervised seed12.
Candidate selection uses the earlier held-out results and is post hoc.
The frozen intervention fits its actor on original fitting families and evaluates new routes without changing recurrent weights.
The preparation registry records the new route seed and reused state-noise seed before that evaluation.
93.75% is the replacement actor's minimum accuracy across ages, with 32 testing trials per age from eight route families.
75% is the original actor's minimum on those same states, with the same denominator.
50% is the replacement actor's accuracy after cue removal at every age, with the same denominator.
The unchanged all-age criterion passes for the replacement actor and fails for the original actor.
The saved intervention verifies byte equality for every non-actor tensor and equality with the fitted classifier on the original banks.
Raw trial recounts reproduce every fresh score in `frozen_readout_intervention/raw_recount.json`.
This intervention isolates a readout failure in the selected network; it does not identify why joint training learned the inferior actor.
Replication across independent initializations remains necessary before claiming a reliable training repair.

An adversarial audit on 18 October separates a demonstrated intervention from an explanation of training.
The code and raw records support the intervention scores; the audit finds no demonstrated target leakage in these paths.
The intervention changes the actor after the recurrent network has learned, so it does not identify why joint optimization learned the inferior actor.
The new routes reuse the original reset and recurrent-noise samples; balanced targets prevent those samples alone from identifying the answer.
Removing the cue creates identical-input pairs with opposite targets, so chance performance is a structural leakage control rather than an independent generalization estimate.

The direct-training gradient profiles show attenuation developing during unsuccessful training.
Their sampling interval cannot establish whether attenuation initiated the failure or followed other unsuccessful updates.
The supervised comparator combines response cross-entropy, critic regression on sampled-action rewards, and entropy regularization through the shared recurrent core.
It does not isolate pure supervised sequence learning or the causal effect of critic gradients.
No inspected PPO sign, replay, or truncation error explains the forced-task results; this inspection does not certify the entire implementation.

The diagnostic task can be solved by retaining the cue and combining it with the query, without learning reusable spatial structure.
Its task-only objective therefore cannot explain predictive map sharing, active evidence-seeking, or the broader pilot failures.
The original predictive-only, joint, and task-only comparison remains the relevant registered causal contrast.
Further readout refinement does not resolve that missing contrast or the unidentified training cause.
The original hypotheses retain their untested status.

Levenstein and colleagues supply the sequential-prediction and replay reference.
Their discussion identifies prior experience, multi-environment learning, and cortical hierarchy as future directions.
Du and colleagues supply a direct precedent for sensory-prediction-error-driven exploration.
The verified McGill item is a showcase proceedings abstract, accompanied by a poster; these are not independent experiments.
An older local review that failed to identify Sabrina Du is superseded by the matching primary publication.
Sun and colleagues already study spatial-map learning trajectories and compare model families.
Madar and colleagues already compare plasticity models against measured place-field shifts.
Input sparsity interacting with memory architecture is also quantified by Lin and colleagues.

Neither adding an encoder nor coupling prediction to exploration is a novelty claim.
The candidate contribution is a prospective mechanism linking controlled sensory evidence and experience history to map differentiation, retention, policy compensation, and transfer.
Existing work must be cited when an endpoint overlaps it. No exhaustive novelty claim is established by this review.

Primary sources and the exact supporting excerpts are maintained in `discussion_checkpoint.sources` in `registries/preparation.yaml`.
The reference links are [Levenstein](https://doi.org/10.1101/2024.04.28.591528),
[Du](https://doi.org/10.26443/msurj.v21i2.437),
[Sun](https://doi.org/10.1038/s41586-024-08548-w),
[Madar](https://doi.org/10.1038/s41593-025-01894-6),
[Fiser](https://pubmed.ncbi.nlm.nih.gov/27618309/),
and [Lin](https://arxiv.org/abs/2510.09951v3).

## Implementation boundary and migration

The immediate-response increment extends X1-P software development within the existing development caps.
`configs/protocols/X1_immediate_development.yaml` uses task-only updates and does not optimize prediction.
Other predictive conditions keep their raw RGB prediction targets.
The encoder is framewise and preserves the backbone input width; its initialization must not change paired backbone, head, or rollout-noise initialization.
Encoder parameters, task contrast, source fingerprints, and optimizer/RNG state belong in the checkpoint contract.
Changed source or protocol rejects old continuation rather than silently reinterpreting a checkpoint.
The pinned `legacy_reference/` remains unchanged.

Development runs verify execution, gradient routing, calibration nulls, and artifacts. They cannot support the registered scientific hypotheses.
The full pilot still needs a frozen protocol, capacity controls, independent layouts, replicate planning, hard compute budget, and durable archive.
An available L40S is hardware availability, not an approved GPU-hour budget.

## Arena development and pilot freeze request

The project owner requests arena development, an explicit distribution of information, a fixed pilot design, and spot-L4 learning pilots.
Verification remains focused on changed behavior and one GPU smoke run; this request does not add a broad test campaign.
The project owner selects a spatial cue gradient and authorizes two GPU-hours including setup.
The exploratory pilot is frozen in `configs/protocols/X1_spatial_L4_pilot.yaml` before learning runs.

The existing separation between visual contrast and cue reliability remains binding.
An information field requires a declared observation likelihood, with position and context withheld from ordinary agent inputs.
Its spatial arrangement must preserve the intended paired controls rather than disclose context through an unintended channel.
The original research specification and proposed hypotheses remain unchanged.

CUDA support preserves the recurrent architecture and objective definitions.
The checkpoint contract records the selected device and saves its CUDA random state when CUDA is used.
Continuation checks concern the same device and runtime, not numerical equality across CPU and GPU.
`science-gpu` selects a separately locked CUDA PyTorch build; `science` keeps the existing CPU build.
The development CLI remains CPU-only. The separate `pilot-x1` command runs the authorized CUDA pilot.
Current preparation, source links, and unresolved launch requirements live in `discussion_checkpoint.gpu_pilot_preparation`.

The reliability field is q(x)=0.5+(q_peak-0.5) exp(-d(x)^2/(2 sigma^2)).
Here d(x) is the distance to the nearest of the two C2-related centers. The width sigma is fixed in grid cells.
The field is identical at paired spatial states. It changes the probability that the cue reports the true context.
The cue appears at a known reset site and repeats one draw if exposure lasts several frames.
The observer uses the declared reset distribution and cue likelihood, not analyst metadata.
This protocol samples an arena field at declared sites; it does not yet study active movement through a continuously visible field.
The reserved RGB cue remains a calibration stimulus. It does not establish natural landmark recognition.

The pilot fixes direct visual input, the preserved recurrent cell, and the hidden-state width.
It compares task-only immediate and delayed responses at each site, with zero-contrast null controls.
One delayed near-site arm adds joint prediction and task learning. The second seed repeats every declared arm.
Independent networks are the replicate unit. Trajectory families keep twins and both queries within one split.
The near-site immediate arm has a prospective recognition criterion in the frozen config.
Stopping depends on update and time budgets, never on observed performance. Failed and incomplete arms remain in the results.
Cross-site differences combine local visual changes and reliability changes; they cannot alone identify a causal gradient effect.
The pilot is exploratory and does not change the original hypotheses to supported.

## Return to the X1 objective comparison

On 18 October, the owner approves preparation of a bounded comparison protocol after the adversarial audit.
`configs/protocols/X1_objective_comparison.yaml` owns the proposed numerical settings, arms, measures, limits, and launch requirements.
This preparation does not authorize training or a new GPU allocation.

The comparison restores sensory-prediction learning and contrasts shared with context-specific task demands under the same inputs.
Prediction-only receives identical data and prediction targets under both response rules.
It therefore trains once per initialization and supplies two diagnostic response scores without becoming two independent networks.
Joint and task-only models each train under both rules.
The context-supervision capacity control uses cross-entropy alone; it does not retain the confounded critic objective from the previous diagnostic comparator.
The planned population size follows the reference specification; this is a new active-input and optimizer protocol, not an exact legacy-training replication.

The protocol measures context before the final query and records the actual cue age at that frame.
Spatial transfer uses common orbit coordinates and a decoder fitted in one context, then tested unchanged in the other context.
Context means and preprocessing use fitting families only.
The analysis also reports within-context errors and untrained/current-input baselines, so decoder transfer alone cannot establish development of a learned map.
The existing Ridge and logistic estimators support these proposed measures; the orchestration and cross-context evaluation still need integration.

The original X1 template leaves the training delay distribution unresolved.
This draft uses a balanced mixed distribution under a fixed trial horizon and preserves the original evaluation ages.
It retains the cue-position and pre-cue-history confound of that fixed-horizon assay rather than describing it as isolated elapsed time.
Testing routes and internal noise use separate streams from training and decoder fitting.
The protocol separates final testing from development diagnostics and prohibits post-test head replacement or tuning.

Matched comparisons estimate changes in context retention alongside changes in spatial errors and sensory prediction.
Improved behavior alone does not establish a map change.
Improved context with poorer spatial transfer indicates a tradeoff rather than preservation of reuse.
Successful controls with no predicted representation change produce a negative result.
Failed task learning or capacity controls limit the inference; they do not trigger an automatic expansion of debugging.
The small, single-layout comparison remains exploratory and does not support a claim of statistical significance or biological equivalence.

The proposed allocation has a fixed total deadline that includes setup and closeout.
Incomplete arms remain censored, and no faster model, new seed, or relaxed threshold substitutes after a resource limit binds.
The next implementation scope is the integration listed in the protocol, followed by one exact-path profile before requesting compute approval.
No existing runner accepts this draft as a complete scientific campaign.

The source search confirms that [scikit-learn's guidance](https://scikit-learn.org/stable/common_pitfalls.html) requires fitting preprocessing on training data alone.
The protocol applies that rule to both context means and estimators.
The current attempt to reopen the existing Low remapping reference encounters publisher and PMC browser challenges.
This preparation adds no new quantitative or novelty claim from that inaccessible text.

## Objective runner integration and CPU profile

The owner authorizes the runner integration and bounded CPU profile after protocol preparation.
`objective_comparison.py` now uses separate route, reset/noise, action, and analysis streams.
The existing collector accepts optional generators; its default behavior retains the original random draws.
The pure context control optimizes cross-entropy alone, while the main modes retain their declared prediction and task losses.
Checkpoint blocks restore the same configuration, parameters, optimizer, counters, and random state before continuation.
The runner requires a new compute authorization before the scientific campaign and rejects CPU fallback for that campaign.

Validation diagnostics exclude testing families before model evaluation.
The campaign opens final testing after its fixed training work stops, including a resource stop.
Spatial means and readouts fit fitting families only and remain fixed across testing contexts.
Complete population banks, source snapshots, per-update metrics, checkpoint files, and raw prediction rows support recomputation.
The initial baseline is recorded once per initialization because all its arms start with identical weights.

The focused checks pass on the fleet, including exact continuation and known shared/remapped spatial codes.
The single CPU profile runs the declared model width, episode length, training batch, and diagnostic family count.
Its predictive, joint, task-only, and pure-supervision paths each execute an update and produce validation artifacts.
Final testing remains closed in this profile; these artifacts do not test scientific learning hypotheses.
The preparation registry owns the exact command, exit status, timing, warning, and artifact paths.

The runner enforces process and per-network deadlines and streams campaign outputs to the declared GCS prefix.
Paid provisioning must also install an independent allocation-lifetime shutdown; a Python deadline does not stop an idle VM.
CUDA verification and a new paid-compute approval remain outside the completed CPU profile.

The owner subsequently approves one fresh spot L4 allocation for this frozen comparison.
Its total two-hour cap includes setup, CUDA verification, training, evaluation, archival and shutdown.
The deployment scripts retain the scientific settings and use a fixed GCE deletion timestamp.
A single CUDA check exercises matched inputs, objective updates and checkpoint continuation before training.
The preparation registry owns the allocation, service, archive and execution status.
GCP preempts the approved allocation during dependency installation, before CUDA validation or training.
Cloud audit events and the closeout record preserve this infrastructure failure.
The instance and boot disk are absent; no replacement runs automatically.
The configuration blocks another allocation until explicit replacement approval within the remaining aggregate budget.

## AWS execution and independent branch preparation

The owner approves the AWS-only plan and its execution after the GCP interruption.
The objective runner replaces its GCS dependency with bounded incremental S3 uploads that propagate failures.
The scientific comparison retains its existing model, objectives, sensory histories, splits, endpoints and measurement settings.
The replacement allocation uses the remaining aggregate allowance. AWS termination scheduling and a guest timer remain independent of training.
Existing GCP scripts and archives remain historical records; no new work runs on those hosts.

`configs/protocols/independent_branches_preparation.yaml` owns the prepared branch contrasts, controls, measurements, confounds and implementation dependencies.
It covers spatial evidence, memory dynamics, active checking, early experience, internal needs, transfer, and architecture/credit-assignment replications.
These branches can progress independently where their inputs permit. Their preparation does not allocate training resources or establish scientific effects.
The current replacement budget funds the objective comparison; subsequent branch training requires a declared cap.
AWS rejects the attempted spot allocations for insufficient capacity before any GPU instance starts.
The archive transport check passes with a fake CLI. AWS script syntax and uploaded source are checked separately.
CUDA validation and scientific training remain unexecuted; source preparation does not establish either result.
The owner requests A10G after the L4 capacity failures.
Spot requests for g5.xlarge in us-east-1d, us-east-1a and us-east-1b fail before allocation.
A g5.2xlarge request in us-east-1a also fails before allocation.
Each failure reports InsufficientInstanceCapacity. These infrastructure failures provide no evidence about learning or memory.
The owner then authorizes on-demand A10G with a USD10 ceiling. The remaining allocation-time cap stays unchanged.
The on-demand g5.xlarge allocation succeeds and its independent termination schedule is enabled.
The preparation registry preserves the requests, failures, price snapshot, instance and deadline.
Allocation does not establish that CUDA validation or scientific training succeeded.

The first on-demand check fails because its arms reuse the same checkpoint filename; the overwrite guard rejects the second save.
The correction assigns a distinct filename to each arm without removing assertions or changing scientific behavior.
The corrected on-demand allocation uses the reduced allowance and ends before the original deadline.
Its CUDA check passes matched-input, objective-update and exact-continuation assertions; the campaign initializes on CUDA.
The failed attempt and its boot volume are removed. Check success is an implementation result, not evidence for the learning hypotheses.

## Exploratory checkpoint follow-up

On 18 October 2026, the owner requests recovery of missing evaluations, matched query-state analysis, and spatial-decoder robustness.
The owner also requests ten Luna literature searches and approves a separate capped AWS CPU allocation.
The preparation registry owns the compute cap, execution coverage and new artifact paths.
No new recurrent training, architecture change or threshold relaxation belongs to this follow-up.

The recovery uses the archived configuration, source and checkpoint endpoints.
Initial model tensors must match across arms before a shared initial baseline is reused.
New evaluations use a separate output directory and cannot replace original campaign artifacts.

The query analysis compares context readouts before and after the query on the same recorded episodes.
It compares the trained output and fitted outputs on identical states, without advancing recurrence between output functions.
These fitted outputs are age-specific; success does not establish one common output layer that rescues every age.
Cross-time decoding tests whether a readout transfers between those states.
Pre-query output is a counterfactual diagnostic because the final query has not yet reached the agent.
Query-stratified diagnostics provide analyst query labels and cannot establish an implementable pre-query policy.
An accessibility change does not by itself identify query-induced overwriting or the cause of unsuccessful training.

The spatial audit retains the registered conditional coordinate assay.
Additional SVD Ridge fits inspect sensitivity to scaling and regularization.
Validation families select the reported alternative; testing scores never select penalties, normalization or alignment.
The audit reports every declared variant, fitting spectra, coordinate support and per-trial errors.
A numerically improved decoder cannot replace the original score or establish a biological remapping mechanism.

These additional fits follow inspection of final testing results and remain exploratory.
The original restriction against post-test adaptation remains part of the frozen protocol.
The owner's new request authorizes separate diagnostics, not a revised confirmatory endpoint or a trained-policy rescue claim.
The checked literature in [SOURCES.md](../SOURCES.md#checkpoint-follow-up-literature-18-october-2026) motivates these distinctions.
Active checking, rearing, internal needs and transfer remain independent branches of the broader scientific question.

### Completed follow-up and interpretation

The AWS follow-up recovers every missing endpoint and shared initial evaluation from preserved checkpoints.
The summary recounts classification predictions and coordinate errors without finding missing artifacts or score mismatches.
The preparation registry owns exact values, denominators, commands and archive paths.
The worker terminates and the project-tagged volume inventory is empty. The final invoice remains unverified.

Context-dependent task actors remain at chance across the declared seeds and ages.
Age-specific output refits on the same post-query states also remain at chance in those task arms.
The tested output refit does not rescue this failure.
This does not establish that no information exists under another decoder or that the architecture cannot learn the task.

Direct context supervision supplies a different result at short delays.
One context-supervised endpoint supports correct output despite a lower fitted linear-context score on identical post-query states.
Another endpoint improves under a fitted context readout, which identifies an output limitation for that endpoint and delay.
These comparisons show why a probe score cannot define retained information by itself.
They do not establish query-induced erasure, a common output-layer rescue across delays, or reliable long-delay learning.
The query transition also changes movement, sensory input, time and noise.

Predictive training improves coordinate decoding over paired initial states and current input in every declared seed.
That comparison holds for the original assay and for the separately validation-selected spatial estimators.
It supports learned spatial decodability under the conditional assay.
It does not establish a general navigation ability, unconditional map sharing or a biological mechanism.

The extreme coordinate errors reproduce when SVD replaces the solver at matched scaling and regularization.
Changing scaling and regularization reduces those errors in separately fitted diagnostics.
The extreme scores therefore depend on the estimator specification, not an isolated solver failure.
They affect within-context decoding as well as cross-context transfer, so they cannot establish selective remapping.
The original scores remain part of the record.

The next memory experiment should establish short-delay learning before testing delayed retention and credit assignment.
That proposal needs a separate protocol and compute authorization before training.
Spatial learning now has a paired initial comparison; active checking, rearing, internal needs and transfer retain their existing designs.

### Multisensory symmetry and architecture campaign, 18 October 2026

The owner authorizes a separate on-demand L4 campaign with a USD50 total cap.
The [frozen protocol](../../configs/protocols/multisensory_symmetry_L4.yaml) tests how symmetry-breaking evidence changes context coding under architecture and width constraints.
This is an exploratory campaign. Its software checks do not support a scientific hypothesis.
The supplied study specification, legacy source and earlier pilot results remain unchanged.

The environment uses connected square compartments with cyclic room symmetry.
Repeated visual features and repeated odor preserve that symmetry.
Continuous room-dependent odor breaks it; transient odor removes the informative channel after initial exposure.
Parity odor preserves a subgroup of room shifts.
The separate exact-history filter quantifies available evidence in noiseless conditions without another moving entity.
A joint-state filter for other-agent conditions remains unimplemented, so complete room identifiability cannot be assumed there.

The architecture comparison changes the recurrent computation, rather than the visual encoder alone.
Vanilla RNN, GRU and causal Transformer models receive the same sensory and arrival-action inputs.
Analyst coordinates and room labels enter targets and analysis, never the input stream.
Prediction-only, shared-task and room-dependent objectives keep their different target semantics explicit.
Two population widths test a resource constraint; equal population width does not equate parameter count or complete memory.
Separate random streams match minibatches across widths and match noise within each width.

The scripted agent provides relative observations when it shares a room with the observer.
Its fixed-anchor and symmetric conditions change whether its location supplies an absolute reference.
The moving-object control supplies identical observations to the fixed-anchor agent.
This comparison can test the use of information from another moving entity; it cannot establish social cognition.
Vision consists of egocentric ray features, and odor consists of prescribed spatial fields.
These are controlled computational inputs, not naturalistic vision or olfactory dynamics.

The campaign records the same diagnostic paths at initialization and fixed training stages.
Population analysis uses full activity with training-fitted scaling and distance normalization.
Persistent homology reports continuous lifetimes with unit-shuffle references.
A separate analysis removes the training mean at each sequence position to expose a temporal-code confound.
This control is required because sequence-position signals can create activity cycles without spatial coding.
These measurements do not establish grid cells, an attractor, or equality between neural topology and arena topology.

Room decoding, population separation and frozen task readouts test different aspects of the representation.
Current-input and context-blind references accompany the refitted readout.
The trained head is scored against its own objective; prediction-only heads are not reported as trained task behavior.
Frozen ring-to-chain transfer uses independent trajectories and no adaptation.
Independent network seeds define replication; paired rooms, dependent frames and training checkpoints are not extra replicates.

The preparation registry owns the live allocation, checks and artifacts.
The managed worker uploads results incrementally and retains an independent absolute termination timer.
The existing runtime limit remains in force, even though the owner approves a larger spending cap.
Active policies, early experience and internal needs remain separate branches of the broader program.

#### Completed results and measurement limits

The campaign measures task-dependent access to spatial context, with a forecast-generalization failure that limits the predictive interpretation.
The original protocol, endpoint, seeds and estimators remain unchanged.
219 registered arms complete training, including every declared condition and seed.
1,095 recordings complete population analysis and numerical recount.
The recount finds no missing expected artifacts or numerical mismatches.
The trained models, raw populations, failures and source amendment remain archived.

The archive is `s3://pythia-fork-experiments-434457397267/capstate/acq/overfolding/multisensory_symmetry_20261018_0150a315/`.
`interpretation_v1/recount.json` owns coverage and arithmetic agreement.
`recordings.json`, `groups.json` and `paired_contrasts.json` retain every checkpoint and the paired seed differences.
The executed recipe is `interpretation_v1/source_presigned.py`; its maintained source is [recount_multisensory_symmetry.py](../../scripts/recount_multisensory_symmetry.py).
It recomputes raw head and forecast errors, path-row readout means and stored persistence lifetimes.
It does not independently rerun ridge fitting or the persistence estimator.
The recount service returns exit zero, recorded by SSM `4d4c1f03-b856-4c4d-b237-17de97b6916c`.
`report_tables.py` and `report_compact.py` recompute the reported means from seed rows on AWS.
Their full readouts are `operations/290795a0-c98f-479c-9232-c314d39c1010.json` and `operations/de76f4f9-ab53-4c82-94e5-8d616f487cf0.json`.
The earlier verbose readout exceeds the SSM output limit; the compact readout preserves the required numbers without changing the analysis.

##### Forecast generalization

The repeat-frame baseline predicts the next sensory vector by copying the current vector.
189 runs exceed that baseline on held-out paths, from `learning_audit.json`.
219 runs enter that descriptive count; conditions are dependent and are not independent replication units.
89 prediction-only runs exceed the baseline, from `learning_counts.py` and its archived command output.
96 prediction-only runs enter that comparison.
Every saved fitting-path forecast beats its corresponding repeat-frame reference.
This diagnosis is exploratory because the observed forecast failure prompted it.
The result identifies a fitting-to-held-out generalization gap; it does not identify the cause.
Source inspection finds no time-alignment or export-order defect in the inspected path.
The next action is unobserved at prediction time by protocol, but this uncertainty does not explain worse-than-repeat error by itself.

The following forecast errors use transient odor and population width 128.
Each row averages the paired seeds from `learning_audit.json:groups`.

| Architecture | Fitting forecast MSE | Held-out forecast MSE | Held-out repeat MSE |
|---|---:|---:|---:|
| Vanilla RNN | 0.015572 | 0.105086 | 0.066715 |
| GRU | 0.010476 | 0.159703 | 0.066715 |
| Causal Transformer | 0.004390 | 0.124498 | 0.066715 |

The final-endpoint contrast therefore cannot establish a tradeoff between successful predictive generalization and context retention.
It also does not establish an optimal compression law.
The supervised goal contrasts below remain observations under this limitation.

##### Stage-resolved forecast diagnosis, 18 October 2026

The follow-up identifies late-training overfitting, extending the earlier endpoint diagnosis.
The original endpoint remains a failed predictive comparison; the failure does not describe every earlier training stage.
The analysis uses every registered arm and original training snapshot, without retraining or checkpoint selection.
876 recordings enter the analysis, from `interpretation_v1/forecast_diagnosis_v1/seed_rows.jsonl` in the campaign archive.
Transfer recordings remain separate from this analysis of training dynamics.
The maintained recipe is [analyze_multisensory_forecasts.py](../../scripts/analyze_multisensory_forecasts.py).

The table counts runs whose held-out forecast error is below their matched repeat-frame error.
219 registered runs enter each stage, from `forecast_diagnosis_v1/summary.json:stages`.
These conditions are dependent observations, not additional independent replicates.

| Optimizer updates | Runs below repeat-frame error |
|---|---:|
| 0 | 0 |
| 300 | 219 |
| 1000 | 148 |
| 3000 | 30 |

208 runs decrease fitting error while increasing held-out error between the saved early and final stages.
This count comes from `summary.json:paired_300_to_3000`.
The fixed bank is generated before optimization; subsequent updates resample its episodes rather than fresh movement sequences.
Training and held-out banks use the same generation laws with separate random streams.
This supports late-training overfitting, rather than failure to learn any generalizing predictor.
The [scikit-learn guidance](https://scikit-learn.org/stable/modules/learning_curve.html) describes the training-versus-validation distinction used here.

The following example uses transient odor, the main population width, and prediction-only training.
3 paired seeds contribute to each row, counted from `summary.json:primary_groups`.
Seed changes include both network initialization and the trajectory bank.

| Optimizer updates | GRU fitting forecast MSE | GRU held-out forecast MSE |
|---|---:|---:|
| 300 | 0.041981 | 0.043362 |
| 1000 | 0.026619 | 0.077756 |
| 3000 | 0.010476 | 0.159703 |

0.066715 is the matched held-out repeat-frame MSE, from the same seed rows.
0.040200 is the realized MSE of the full-state conditional-mean forecast on those held-out paths.
That reference receives privileged true state; it is not an agent-accessible baseline or the context-blind goal reference.

The diagnostic enumerates legal next observations and averages them using the source movement probabilities.
The conditional mean minimizes expected squared error under the declared information, as described in the [CMU decision-theory notes](https://www.stat.cmu.edu/~cshalizi/sml/21/lectures/02/lecture-02.html).
Let `mu` denote that mean, `prediction` the saved model output, and `target` the saved next observation.
The diagnostic computes the exact identity:

```text
model_MSE = mean((target - mu)^2)
          + mean((prediction - mu)^2)
          - 2 * mean((prediction - mu) * (target - mu))
```

The last mean is residual alignment, not a normalized correlation or a statistical significance test.
It measures whether departures from the conditional mean match the sampled next-observation residual.
Fitting-path alignment exceeds held-out alignment in every registered arm at the final stage.
For the transient-odor GRU, final fitting alignment averages 0.030459 across the paired seeds.
The matched held-out alignment averages 0.001258, from the same rows.
This supports fitting sampled training continuations, beyond merely identifying an unavoidable uncertain next movement.
It does not identify an internal path code or prove that repeated experience alone causes the failure.
The deviation term also includes state-estimation and approximation errors; it is not a pure memorization measurement.

In the primary transient-odor prediction comparison, visual channels account for almost all final excess error over repetition.
This result holds separately for each tested architecture mean, from `summary.json:channels`.
It does not establish that odor or entity channels behave similarly in other conditions.

The exact state tables also show that room shifts leave the postcue conditional forecast unchanged for transient odor without an entity.
The continuous-odor control does not retain that invariance, from `summary.json:postcue_room_shift_invariant_conditional_forecast`.
Thus the transient prediction objective does not require absolute room identity after cue removal.
The room-dependent goal objective introduces that requirement separately.
Absent an explicit activity cost, this contrast does not identify energy-efficient compression.

Planted fitted, null, and opposite residual controls pass before the analysis.
The oracle reproduces every scored saved target using the reconstructed sampled command.
Every held-out forecast score agrees with the earlier numerical recount.
An independent readout recomputes all saved group means from seed rows and finds agreement.
SSM `c6026b14-3542-48e5-a3fc-7f220182639d` records the analysis service as inactive with exit zero.
SSM `e2d031d2-9411-4394-a313-0a13ec6a3a94` records the seed readout as inactive with exit zero.
The executed source, input hashes, seed rows, report, summary and command records remain in `forecast_diagnosis_v1/`.
The source review inspects timing and algebra; the executed target checks provide the numerical verification.
The analysis stays exploratory and cannot retroactively select an early checkpoint as the successful registered endpoint.

The first proposed follow-up compares a reused trajectory bank against refreshed trajectories under matched optimization and exposure budgets.
A validation rule fixed before the new run must remain separate from its final test bank.
This would test experience reuse as a cause; it does not assume that more data will resolve every approximation error.
The next priority tests permitted-history prediction when matched current inputs have different future distributions.
Population topology follows successful predictive generalization and causal state-use controls, rather than substituting for them.
These are proposed directions, not launches or a change to another active campaign.

##### Training and context access

The [README table](../../README.md#current-status) compares the same refitted context-goal target across objectives.
It includes the fitted readout at initialization; an initial decoder is not a learned room code.
The context objective adds a room-dependent goal loss to sensory prediction.
The shared objective adds a different, room-invariant goal loss.
Their trained-head errors cannot be compared as errors on the same target.
Prediction-only task heads remain untrained and are not reported as trained goal performance.

For transient odor, the GRU context objective improves the refitted context-goal error against prediction-only training in every paired seed.
The seed ranges below come from `groups.json` and `paired_contrasts.json`.

| Quantity | Minimum across seeds | Maximum across seeds |
|---|---:|---:|
| Final refitted goal MSE | 0.017500 | 0.021065 |
| Paired prediction-minus-context MSE | 0.022158 | 0.024334 |

0.019292 is the trained context-head mean error on the same held-out task.
These results support task-dependent use of an informative history in this setting.
They do not establish a reusable module or a complete cognitive map.

The following room-decoding values show evolution over weight training for the same GRU condition.
They use refitted decoders on disjoint paths at each stage.

| Optimizer updates | Room balanced accuracy, mean | Seed minimum | Seed maximum |
|---|---:|---:|---:|
| 0 | 0.283854 | 0.265625 | 0.296875 |
| 300 | 0.415365 | 0.265625 | 0.523438 |
| 1000 | 0.743490 | 0.687500 | 0.796875 |
| 3000 | 0.802083 | 0.773438 | 0.843750 |

The Transformer context condition exposes room identity to a linear decoder while its mean goal error remains above the oracle context-blind reference.
0.634115 is its room accuracy, from the final held-out group.
0.040132 is its refitted goal error, from the same group.
0.039771 is the oracle context-blind goal error on these paths.
Room decoding uses a balanced subsample; goal error uses every retained frame, so this is a dissociation between assays.
Neither assay measures navigation behavior.
Both average postcue frames; they do not establish retention at the final timestep or a memory lifetime.

Continuous odor with context supervision yields lower goal errors than initialization for every tested architecture at the main width.
0.001735 is the vanilla RNN mean, from `groups.json`.
0.002091 is the GRU mean, from the same file.
0.005975 is the Transformer mean, from the same file.
Prediction-only training lacks this large goal-readout improvement; that observation is not proof that it discards all room information.
No-cue room decoding remains near the chance reference in the tested conditions.
The width comparison does not establish a monotonic capacity law or equal parameter, energy or complete-memory budgets.

##### Topology controls

Persistence alone does not identify room retention.
For the no-cue GRU context condition, the following lifetimes occur despite room decoding near its chance reference.
Each cell is a mean over paired seeds; shuffle values are conditional references within each network.

| Population | H1 lifetime | Mean unit-shuffle H1 | Time-control H1 | Mean time-control shuffle H1 |
|---|---:|---:|---:|---:|
| Initialization | 0.258945 | 0.083909 | 0.228966 | 0.085219 |
| Final | 0.203637 | 0.091808 | 0.201446 | 0.093751 |

The time control removes the training-episode mean at each sequence position.
It leaves path-dependent temporal structure and interactions with input history.
The residual analysis fits a new scaler and radius, so subtracting these lifetimes does not estimate a temporal contribution.
Unit shuffles destroy temporal and cross-unit structure; they are not a complete biological null or network-level significance test.
These results do not establish attractors, grid cells or equality between population topology and arena topology.

##### Transfer and replication

The model remains frozen for ring-to-chain transfer, with readouts fitted on the original ring training paths.
0.016172 is the transient-odor GRU context error on transfer paths, from `groups.json`.
0.042221 is its matched transfer oracle context-blind error, from the same group.
0.045666 is its matched transfer current-input error, from the same group.
Geometry and trajectory distribution change together, so the transfer difference cannot isolate a geometry effect.
No initial transfer population is recorded, and no adaptation occurs.
The anchored agent and matched object receive identical observations and produce matching scored outputs.
This control cannot establish social cognition.
This campaign adds no offline replay measurement; the earlier replay identifiability failure remains unresolved.

3 paired seeds define the replicate units in each contrast.
Each seed changes both network initialization and the generated trajectory bank.
Frames, room twins, conditions and training stages are not additional independent replicates.
Architecture differences remain specific to the tested data, optimizer, update budget and population definition.
The Transformer population omits its complete sequence memory, so equal plotted width is not equal complete state.

##### Closeout and next questions

All worker and archive exit records report success.
AWS confirms instance `i-01107f659e0ffd247` is terminated and volume `vol-089469654cb5cb871` is absent.
`operations/resource_closeout.json` records that check.
The original deadline remains unchanged; no replacement instance is allocated for this campaign.
Actual invoiced cost remains unverified.

The next priority is forecast generalization under a fresh registered protocol, before a predictive-compression interpretation.
Next, measure cue-age-dependent access and causal use of the retained state before proposing reusable context modules.
Then validate room-sensitive waking decoder coverage before interpreting room-specific offline replay.
Explicit energy or nonnegativity constraints, active policies, early experience and internal needs remain separate proposed branches.
These priorities authorize no new compute or tuning of the completed campaign.

## Predictive-only movement experiment

The owner approves the movement-statistics comparison and a new AWS GPU pilot under a USD20 ceiling.
The fixed arena, renderer, recurrent cell, prediction horizon and learning budget remain matched across conditions.
Two mixtures of legal transition permutations change future sensory statistics.
Starting once from every position-heading state gives equal exposure at every frame within each training epoch.
The temporal controls shuffle complete observation-motion pairs and preserve total exposure; their sequences are intentionally nonphysical.

The agent receives full RGB, realized arrival speed, axis heading and the previous primitive action.
The final signal slot stays zero. No query, reward, phase marker, position or analyst label enters the network.
The prediction branch receives zero future movement inputs and predicts future RGB alone.
This is an explicit unconditional forecasting objective, not an unannounced change to the preserved legacy implementation.

The primary comparison evaluates every trained network on fresh common trajectories from both movement regimes.
Initial models, repeat-current-frame prediction and temporally shuffled training provide baselines.
State geometry against realized futures is secondary and descriptive, with current visual similarity included as a nuisance measurement.
No coordinate or context decoder defines the primary result.
Three paired initializations are replicates; trajectories, pixels and distance pairs do not increase independent network replication.

The engineering profile uses validation histories. Final testing does not select penalties, training duration, checkpoints or movement maps.
Permutation matching uses SciPy's established sparse bipartite matching implementation.
The new protocol owns numerical settings; the preparation registry owns execution, failures, exact source snapshots and cleanup.
This pilot tests experience-specific prediction in one arena, not general navigation or a biological mechanism.

The completed pilot favors matching training and test movement statistics in every paired initialization.
Intact sequence training also improves held-out forecasts over its shuffled controls, initial models and repeat-current-frame prediction.
The raw forecast recount covers every declared job and finds no score mismatch.
The declared state-distance metric also changes relative to future observations after accounting for current visual distances.
This geometry result is descriptive and does not establish a unique mechanism or exclude contributions from motion inputs and history.
The preparation registry stores exact per-seed scores, raw-array paths, counting boundaries and cleanup status.
The next predictive-learning direction is prediction horizon, followed by transfer to changed connectivity; it does not reopen the query branch.

## Expanded predictive-representation experiments

Planning amendment: 18 October 2026. Status: proposed for owner review, not an executable campaign or spending authorization.
The owner requests an expanded experiment plan before execution.
This amendment puts the local-prediction comparison before the previously proposed horizon and transfer experiments.
It preserves the completed movement pilot, the original specifications, and the separately registered multisensory campaign.
`predictive_expansion_plan` in the preparation registry owns preparation status and launch requirements.

### Question and interpretation

When does sensory prediction require a representation of spatial relationships beyond local observation-to-observation statistics?
The simpler competing explanation is that a predictor learns current-view and movement regularities without extracting reusable spatial structure.
The movement pilot establishes experience-specific forecasts; its geometry measurement does not distinguish those explanations.
Its shuffled sequences are a temporal null, not a matched test of a beneficial curriculum.
The proposed comparisons below can return local sufficiency, history-dependent prediction, transfer, or failure to learn.
None of those outcomes automatically establishes a biological mechanism or a general cognitive map.

Predictive latent representations already have published computational precedents, including [Recanatesi et al.](https://www.nature.com/articles/s41467-021-21696-1).
The contribution must therefore specify which competing explanation the controlled comparisons distinguish.
[Stachenfeld et al.](https://gershmanlab.com/pubs/Stachenfeld17.pdf) motivate separating movement policy, connectivity, and predictive scale.
Their successor representation predicts discounted state occupancy; our sensory forecasting objective remains distinct.
[Bengio et al.](https://cognitivemedium.com/assets/rmnist/Bengio2009.pdf) motivate testing a training schedule against a common target distribution.
Source excerpts, inspected locations, and boundaries are in [SOURCES.md](../SOURCES.md#expanded-predictive-study-planning-18-october-2026).

### Shared contract

- Keep query tasks, context-report supervision, actor/critic training, and memory-access diagnostics outside this expansion.
- Keep the pinned recurrent cell as the reference. Change one declared factor within each comparison.
- Preserve full RGB and declared motion inputs unless the experiment explicitly changes sensory access.
- Withhold future movement from every forecast branch. Conditional forecasting under supplied future actions would require a separate protocol.
- Use prescribed legal trajectories. Coordinates, layout identity, movement-regime labels, and split labels remain analyst metadata.
- Pair initializations and complete trajectory banks where possible. Separate model, movement, observation-noise, and minibatch random streams.
- Evaluate models on common held-out trajectory families. The old testing bank is historical and cannot select new settings.
- Fit preprocessing, representations used by secondary estimators, and estimator choices on fitting/validation data only.
- Start exploratory comparisons with three paired network initializations. Freeze their identifiers and all layout lists before launch.
- Treat networks and independently generated layouts as replication levels. Pixels, offsets, state pairs, and trajectories are repeated observations.
- Count independent movement draws, not only trajectories. The movement pilot shares permutation draws across starting states.
- Use future sensory mean squared error as the primary outcome, reported separately by forecast offset and test condition.
- Report paired network differences and every run. Fix a practical equivalence margin before claiming that simpler and recurrent models match.
- Use prediction-related population measurements as secondary outcomes. Embedding plots or decoder success alone cannot establish abstraction.
- Preserve failed, incomplete, null, and unstarted arms. Do not add seeds or adjust criteria after viewing testing outcomes.
- Use fixed training endpoints selected before testing. Match update counts, anchors, and data exposure; report compute separately.
- For stochastic sensory targets, distinguish predictable structure from irreducible uncertainty using a declared observation model.
- Initial and repeat-frame predictors remain common controls. Reuse archived parents only when source, data, and protocol contracts match.

The strongest claim requires convergent forecast and transfer evidence across independent environments.
A positive result on one layout supports a claim about that layout, not environment-wide generalization.
Exploratory seed counts are not a power calculation for a confirmatory study.

### P1-local-prediction: can a simpler predictor explain the pilot?

Question: does observed history improve forecasting beyond the current RGB and motion inputs?
Compare a linear current-input predictor, a feedforward current-input predictor, finite-window predictors, and the pinned recurrent predictor.
The proposed finite windows contain four or sixteen observed frames; each predicts the same future targets from common anchors.
Train on both movement regimes separately and test every model on both common banks.
Match training examples and update budgets. Report total parameter counts, including all forecast heads, and include a comparable-capacity feedforward model.
Keep the repeat-frame, initial-network, and existing shuffled-training controls visible.

The primary contrast is recurrent minus current-input prediction error on identical held-out anchors, separately for each offset and regime.
A finite-window gain shows useful observed history, without establishing a spatial map.
Current-input performance within the declared equivalence margin supports local sufficiency for this task.
An uncertain comparison remains uncertain; failure to reject a difference is not evidence of equivalence.
Dependencies: new matched baseline learners and fresh banks. The original pilot runner remains frozen.

### P2-predictive-aliasing: when is history necessary for prediction?

Question: can the learner distinguish identical current observations whose permitted histories imply different futures?
Construct paired legal routes with identical complete current RGB and motion inputs at the forecast anchor.
Earlier observations distinguish the routes, and their future observation distributions differ within the scored horizon.
Include a control where the permitted histories also match, so no learner can distinguish the futures from its inputs.
Include distinct-view controls where the current frame is sufficient.
Compare the P1 predictor families on balanced route families, with route identities excluded from inputs.

The primary contrast is the recurrent advantage over current-input prediction on the aliased anchors versus distinct-view controls.
An exact finite-state observer conditions on permitted history and marginalizes unavailable future movement to define the available predictive advantage.
An observer given the true hidden state is an analyst oracle, not an admissible learner baseline.
Success supports use of predictive history; it does not identify a unique internal representation.
Failure despite an observer advantage is a learning or model failure under the tested protocol.
Dependencies: P1 measurement contract and verified route twins. No context query or context decoder enters the task.

### P3-prediction-horizon: does predictive scale change what is learned?

Question: does learning longer futures improve relationships that short-range prediction does not capture?
Proposed training horizons are one, five, and fifteen steps on identical trajectories and common forecast anchors.
Compare the pinned recurrent learner and the strongest prospectively selected finite-window/current-input baseline.
Use the same observed prefix, available future targets, update count, and mean loss normalization.
Score all models at common forecast offsets using a declared rollout rule, including extrapolation beyond the training horizon.
Record the additional computation and supervision from longer horizons; equal updates do not imply equal compute.

The primary contrast is the horizon-by-model interaction in future prediction error, especially on P2 aliased anchors.
Secondary population measurements compare future relationships after accounting for current observations and motion.
Worse learning at longer horizons can reflect optimization or irreducible uncertainty; it does not establish absent spatial structure.
Do not describe a horizon effect as a pure temporal-scale mechanism unless those alternatives are tested.
Dependencies: P1 and P2 banks, longer legal sequences, and a new versioned runner.
The old runner explicitly rejects horizons beyond its pilot limit; do not relax that gate.

### P4-environment-structure: what relationships does prediction preserve?

Question: do learned forecasts follow visual similarity, physical proximity, or traversable connectivity?
First vary visual symmetry on fixed connectivity, using repeated versus distinctive landmarks.
Separately vary a doorway or barrier while preserving the remaining textures and landmark assignments.
Use matched-view anchors before the changed connection becomes visible, and record unavoidable changes elsewhere in the observation stream.
Compare future sensory predictions with analyst models based on current appearance, Euclidean distance, and legal transitions.
Analyst transition models may use the world graph; they are explanatory oracles rather than sensory-input-matched agents.

The primary contrast tests whether forecast differences follow the changed legal futures on new route families.
Secondary activity comparisons test held-out pair relationships rather than selecting an appealing embedding.
A barrier also changes experience. Match exposure on common states where possible and report residual differences instead of asserting perfect matching.
Replicate structural conclusions across independently generated layouts.
Dependencies: P1/P2 contracts and reviewed layouts. Arena images must be shown before new arena implementation, following the owner's standing request.

### P5-spatial-evidence: how does information distribution change prediction?

Question: does the position of informative landmarks affect learned forecasts under matched movement exposure?
Separate a visibility manipulation from a reliability manipulation in scene-embedded landmarks.
Visibility changes landmark contrast with its identity relation fixed.
Reliability changes how often a visible symbol identifies its physical region, with contrast fixed.
Compare uniform evidence with a spatial gradient and its reflected placement.
Match the evidence-value distribution, route visits, and encounter durations across the two gradient placements.
Draw a noisy symbol once per encounter; repeated frames retain that draw and do not count as independent evidence.

The primary contrast is future prediction error near and away from informative regions, relative to the corresponding input-only baseline.
Declare a stable-scene target mask for this branch so unpredictable symbol noise does not dominate its primary score.
Report complete RGB error separately; the mask is a planned target amendment, not an after-the-fact score filter.
The exact observation model supplies a lower bound on error from unpredictable cue outcomes.
Visibility is not reliability, and a spatial performance gradient alone does not show that plasticity propagated through the network.
Dependencies: P1, an explicit scene-rendering contract, and reviewed gradient images. Reserved-pixel cues remain a labelled calibration control.

### P6-experience-order: does a curriculum improve later prediction?

Question: does presentation order change later learning when total experience and final conditions match?
Reuse the same multiset of intact trajectory blocks under A-then-B, B-then-A, and balanced interleaved schedules.
Block boundaries reset episode state in every schedule. Do not shuffle individual frames in this comparison.
Follow every schedule with the same balanced adaptation sequence and evaluate on the same fresh target distribution.
Define the candidate beneficial order and its primary endpoint using the predictive task before final testing.
Preserve the optimizer state in the main comparison; branch the same phase-boundary checkpoints into an optimizer-reset control.

The primary outcome is error across a fixed common-adaptation interval, with final error and interference reported separately.
A final difference supports experience dependence. A curriculum benefit requires improvement against interleaving on the declared common target outcome.
An effect removed by the optimizer-reset comparison implicates optimizer history under that intervention, not necessarily representational history alone.
Do not infer irreversibility, a critical period, or a beneficial schedule from specialization on A versus B.
Dependencies: P1 baselines, intact stored trajectory blocks, and complete optimizer/RNG checkpoints.

### P7-predictive-transfer: what can be reused in a changed environment?

Question: do learned predictive states reduce learning cost outside their training experience?
Test new legal routes, changed landmark appearance, and changed connectivity as separate transfer families.
Compare matched parent checkpoints with randomly initialized models and the P1 local/finite-window baselines.
Distinguish fully frozen forecasting, adaptation of a forecast head over frozen recurrent states, and full predictive adaptation.
Train a scratch model on exactly the same transfer observations and update budget.
Keep the forecast-head architecture fixed across pretrained and scratch representations, and fit it on transfer fitting data only.

The primary outcome is future sensory error across a fixed transfer-learning interval on held-out transfer trajectories.
Report frozen error and final error separately. Changed RGB appearance can defeat a frozen output head without disproving reusable latent structure.
Changed connectivity can invalidate learned forecasts; test adjustment after permitted new observations instead of demanding immediate knowledge of unseen transitions.
Freeze predictions about transfer ordering before opening its final test bank.
Dependencies: a prospectively selected source endpoint and independent transfer layouts; P3, P4, and P6 supply optional parent contrasts.

### P8-model-and-objective-controls: which conclusions depend on the learner?

Question: are the selected effects specific to a training objective, architecture, capacity, or optimization protocol?
Run focused replications on the P2 and P7 contrasts rather than crossing every factor with every experiment.
First compare predictive training with current-frame reconstruction and the temporal null while keeping the reference core fixed.
Then compare the reference core with a GRU at comparable parameter budgets under the same predictive objective.
Test width and optimizer changes separately if a named result depends on them; preserve the other settings within each comparison.
Report complete state and parameter budgets. Equal output width does not imply equal model capacity.

The primary outcome is the change in the selected predictive-history or transfer contrast, not the architecture's aggregate ranking.
These controls can limit a conclusion to a model or objective. They cannot establish prediction as universally necessary.
Changing Adam to another optimizer does not implement a biological learning rule.
Credit-assignment algorithms require their own derivation for the layer-normalized cell and remain deferred.
Dependencies: P1/P2 evaluation contracts; meaningful P7 transfer measurements for transfer-specific replications.
Check the separate multisensory campaign for reusable, contract-compatible artifacts before scheduling overlapping architecture or width runs.

### Dependencies, decisions, and resource boundary

The root agent owns this plan and its preparation record. No helper owns a competing output file.
The dependency graph is P1 to P2; P1/P2 to P3/P4; P1 to P5/P6; source parents plus independent layouts to P7.
P8 follows P2 or P7 for the particular contrast it replicates.
P5 and P6 can proceed independently after the common baseline contract; an uninformative P3 result does not block them.
Run P1 first because local sufficiency would most directly change the interpretation of the existing pilot.
Then run the P2/P3 predictive-history comparison. Expand P4/P5 and P6/P7 as separate, budgeted batches.
Keep P8 selective. Do not launch the Cartesian product of architectures, horizons, worlds, gradients, schedules, and transfer families.

Alternatives considered: a broad factorial sweep, a transfer-only study, and the staged contrasts above.
The staged option preserves broad scientific coverage while resolving simple explanations before expensive model comparisons.
Active sampling, internal needs, reward learning, and local credit assignment remain visible in the broader program but outside this predictive-only expansion.
P6 preserves an experience-development question without returning to query or access diagnostics.

The plan can fail if motion inputs reveal the needed distinction, if shuffling merely destroys predictability, or if changed targets alter irreducible error.
P1 input-only controls, P2 exact input twins, and P5's declared observation model detect those routes.
It can also fail through unbalanced experience or output-head mismatch during transfer.
P6 block manifests and P7 separate frozen-head and adapted-head measurements detect those routes.
No amount of plotting resolves those alternatives.

Before execution, freeze each batch's arm/seed/layout list, meaningful effect or equivalence margin, training budget, primary outcome, and split manifest.
Review actual arena images before implementing P4/P5 layouts. Schematics do not establish that a renderer satisfies the contract.
Record source revision, inherited checkpoint/config availability, AWS hardware, hard dollar/deadline limits, memory estimate, and incremental S3 destination.
Stream one checkpoint or recording at a time and assign one writer per artifact. Bound recording size and pairwise analyses before launch.
Reuse the established managed AWS runner and independent termination pattern when their contracts fit; do not modify an active campaign.
No new budget is assumed, and the closed movement-pilot allowance cannot fund this expansion.
Current output: a reviewable design. Executable protocols, implementation checks, throughput estimates, and paid execution remain future work.

### Authorized A10G execution amendment

The owner now requests implementation and execution on an AWS A10G, with a new USD50 total cap.
The versioned protocol is [predictive_expansion_A10G.yaml](../../configs/protocols/predictive_expansion_A10G.yaml).
The old movement-pilot protocol, its runner limits, and its results remain unchanged.
The new reference uses the pinned cell with width128, zero initial state, and no internal noise.
Those are explicit new settings, not a numerical replication of the earlier noisy width500 pilot.
The reset-at-anchor control shares the native cell, parameters, and autonomous forecast decoder with the recurrent reference.
Direct linear/MLP heads remain distinct comparators; their architecture is not attributed to history access alone.

P1/P2/P3 retain the permutation sampling design and matched per-frame exposure.
P4/P7 instead hold primitive-action probabilities fixed across layouts and use a common physical evaluation-start pool.
This avoids nonlocal policy changes from rerunning global assignment after inserting walls.
Wall collisions can change exposure; these arms do not claim equal per-frame visitation.
Their source checkpoints come from the P4 base arena under that same primitive-action policy.
Walls also change rendered views, so these comparisons do not isolate connectivity from all sensory consequences.
P7 includes a pretrained reset-at-anchor adaptation control and a scratch MLP control.
P8 includes a temporal-shuffle control as well as reconstruction, GRU, width, and optimizer comparisons.

P2 reports naturally occurring input-twin and identical-history denominators under the actual map mixture and arrival-input contract.
Zero available coverage leaves that contrast unresolved; it does not count as a negative result about recurrent learning.
The exact observer is checked on planted history-positive, history-uninformative, and fully observed cases.
Validation found sparse natural input twins and no natural identical-history pairs in the sampled bank.
P2 therefore also uses prespecified challenge banks, without selecting on trained scores or realized future errors.
The positive bank selects current-input twins whose permitted histories give different exact observer forecasts.
The negative bank supplies identical legal no-op histories through the declared anchor, followed by the ordinary future movement mixture.
Its paired hidden starts imply different futures. The conditional pair prior gives an analytic squared-error risk.
This negative bank tests an information limit under an explicit intervention; its error is not an in-distribution competence criterion.
The positive observer uses the natural history prior. It is a reference forecast, not a bound for the selected challenge population.
P5 uses encounter-persistent marker draws and a fixed stable-scene target mask.
Its full uncertainty bound is not implemented, so no claim about reaching that bound follows from the pilot.
Actual arena scenes and actual manipulated input examples are rendered before training.
Population states are saved at common anchors; geometry-only claims remain secondary pending the specified motion/history controls.

Batch selection uses validation-only hardware throughput. The resolved protocol hash is fixed before testing.
The managed worker preserves the full run denominator, curve checkpoints, raw forecasts, and complete optimizer/RNG checkpoints.
It streams outputs to S3 and stops at the original deadline; no new instance, budget extension, or automatic retry is authorized.
The preparation registry owns deployment status, exact artifacts, failures, and final closeout.

### Geometry and landmark extension, 18 October 2026

The owner requests non-square arenas and richer cue manipulations.
Square geometry was a reference implementation choice, not a scientific requirement.
The running square protocol remains a fixed baseline. This amendment extends the environment design without changing its trained arms.

`predictive_arenas.py` implements square, rectangular, circular, L-shaped, annular, and connected two-room MiniGrid environments.
The circular and annular boundaries are staircase approximations on a square lattice.
Each geometry supports absent, repeated, distinct, relocated, sparse, dense, and permuted-identity landmarks.
Landmarks are traversable floor objects. Changing their identities or positions does not change legal movement.
Sparse and dense controls use the same color palette and equal color proportions.
The permuted-identity condition changes colors at fixed sites. It is not a multisensory conflict manipulation.

The next comparisons are exploratory proposals:

| Comparison | Question | Fixed factors and primary outcome |
|---|---|---|
| Cue relocation within one arena | Does a predictive learner transfer beyond the original landmark locations? | Keep geometry, movement policy, cue count, colors, and model fixed; compare frozen and adapted prediction against reset-at-anchor and scratch controls. |
| Landmark identity permutation | Does changed appearance disrupt learned relationships between locations? | Keep landmark sites and legal transitions fixed; report immediate error and adaptation cost against unchanged-cue and recoloring controls. This does not alone identify a spatial mechanism. |
| Sparse versus dense cues | Does landmark availability change the benefit of permitted history? | Keep geometry, palette, color proportions, objective, and movement policy fixed; report recurrent-minus-local error alongside cue encounters and visible cue area. |
| Transfer across arena shapes | Which predictive relationships survive changed boundaries and routes? | Keep cell, motion channels, lattice spacing, view size, and per-update batch budget fixed; compare pretrained and scratch learners within each target geometry. |
| Cue removal after pretraining | Does predictive learning continue after familiar landmarks disappear? | Use the same target geometry and actions; compare adapted, frozen, and scratch models. Forecast failure can reflect changed RGB targets as well as lost localization. |

Cue relocation is first because it holds geometry fixed. Shape transfer follows with independent target layouts.
These previews have different areas and cue exposure. Raw mean RGB error across shapes cannot isolate a geometry effect.
Landmark projection onto nonconvex shapes changes placement; record actual coordinates rather than claiming matched spatial statistics.
Within each shape, compare the same histories and targets across learners. Across shapes, report local baselines and movement/visibility distributions.
Before training this extension, freeze target-layout splits, initialization identifiers, transition budgets, output cap, and the remaining allocation time.
The existing C2 twin sampler cannot be assumed valid for arbitrary shapes. Training integration must enumerate valid states and legal actions without requiring a half-turn partner.
Visibility, reliability, cue duration, moving landmarks, and boundary deformations remain separate extension factors; the new gallery does not claim to implement them all.
No extra training job or paid allocation follows from rendering these environments.

The implementation follows the [MiniGrid custom-environment tutorial](https://minigrid.farama.org/content/create_env_tutorial/).
The existing source ledger records the inspected API and its scope.

### Expanded predictive results, 18 October 2026

The study supports learned sensory prediction, with limited evidence that its performance requires long history.
It does not establish reusable spatial abstraction. The current-view control remains competitive in the principal comparisons.
All means below use the frozen network initializations, not selected networks.
The replicate unit is the network seed. Transfer and adaptation branches share parent networks.

276 jobs complete in the archived matrix. Another 15 jobs fail in the head-only transfer mode.
The raw recount returns exit0 with no missing expected artifacts or score mismatches among completed cases.
The training and worker exits remain2 because the frozen matrix is incomplete.
The archive exit is0. Failed arms remain in the denominator and are not retried.

The archive root appears in `predictive_expansion_plan` in [preparation.yaml](../../registries/preparation.yaml).
`campaign/recount.json` traces raw recordings and verifies scores.
`campaign/descriptive_summary.json` stores group means, seed counts, and paired comparisons.
`campaign/descriptive_summary_source.py` computes those summaries on AWS without fitting models or loading checkpoints.
That descriptive script is post hoc. It does not change the frozen training protocol or select successful networks.

| Family | Measured result | Interpretation and limit |
|---|---|---|
| P1: local prediction | 0.01131 recurrent future RGB mean squared error under regime A, n=3. The matched reset-at-anchor baseline is0.01124. Under regime B, recurrent error is0.00944 against reset error0.00996, n=3 each. | History helps modestly under B and does not improve the group mean under A. These descriptive comparisons do not establish practical equivalence or a map. Direct linear and MLP heads are separate architectures. |
| P2: predictive aliasing | 0.01295 recurrent error on the selected A input-twin challenge, n=3. The reset baseline is0.01369. The finite-window control gives0.01263, n=3. | Permitted recent history can improve prediction in selected ambiguous cases. This does not require longer history than the finite window. Positive observers use the original stream prior and are not selected-population error floors. Identical-history negative pairs receive identical predictions in the recount; the no-op intervention is not an in-distribution learning criterion. |
| P3: prediction horizon | 0.00809 one-step error for the one-step-trained recurrent model under A, n=3. The model trained over the longer horizon gives0.01298 at that same one-step offset, n=3. | Extending the loss horizon does not automatically improve immediate forecasting. Raw averages over different scored horizons are different estimands. This does not demonstrate a longer-range spatial representation. |
| P4: environment structure | 0.03423 recurrent error in the primitive-action base arena under A, n=3. The reset baseline is0.03229. Reset also has lower group mean error in each tested barrier layout. | These arena contrasts do not establish a recurrent-history advantage. Walls change rendered views and legal movement; collisions change visitation. No isolated connectivity mechanism follows. |
| P5: spatial evidence | 0.01101 recurrent stable-scene error with increasing visibility, n=3. The reset baseline is0.01173. With the reflected visibility field, recurrent error is0.01158 against reset error0.01126, n=3 each. | The relative result depends on field placement. Reliability conditions also differ descriptively, without a uniform gradient advantage. This pilot lacks the full uncertainty bound and nuisance-adjusted population analysis. |
| P6: experience order | 0.01349 regime-A adaptation-average error after AB with continued Adam, n=3. Interleaving gives0.01243. The regime-B values are0.01059 and0.01039 respectively, n=3 each. | The proposed general AB benefit is not supported. The recounted balanced adaptation score is worse for AB than interleaving in every paired seed under both optimizer branches. Reverse order and optimizer reset change the pattern. This does not establish a critical period or irreversible development. |
| P7: predictive transfer | 0.03743 regime-A adaptation-average error for pretrained recurrent transfer to barrier1, n=3. The scratch recurrent baseline is0.04648. The pretrained reset control gives0.03352, n=3. | Pretraining reduces adaptation error against scratch, including the unchanged-arena control. Its benefit is not specific to recurrent spatial history. Head-only adaptation is unavailable because the output-weight alias is also frozen. That bug blocks separating output adaptation from full adaptation. |
| P8: learner controls | 0.01003 regime-A error for the wider recurrent control, n=3. The reference gives0.01131. Reconstruction-trained error is0.07711, while temporal shuffling gives0.03071, n=3 each. | Width changes performance, and the selected objective and temporal statistics matter for this forecasting task. GRU and SGD configurations perform worse than the reference under this budget. These results do not establish universal architecture or optimizer rankings, or a biological plasticity rule. |

The simplest account consistent with these results is learned sensory and movement statistics with some benefit from recent history.
Pretraining and changed cue distributions affect prediction, but those effects do not by themselves identify reusable spatial structure.
The study leaves geometry and biological mechanism claims unresolved.
The head-only failure is an implementation error, not a learning failure or an information limit.

The next scientific priority is cue relocation with fixed geometry and a matched current-view control.
Transfer across arena shapes follows with independent target layouts and explicit exposure measurements.
A separately versioned correction must enable the output module by parameter identity and test a head-only update before that comparison runs again.
No new training or allocation follows from this interpretation. The broader geometry and cue environments remain implemented previews.

### Cue relocation follow-up, 18 October 2026

The owner approves a separate predictive-only follow-up with a USD20 total AWS cap.
The question is whether useful predictive history survives relocation of familiar landmarks when geometry and legal movement remain fixed.
This is an exploratory comparison. A recurrent advantage would establish useful history for these forecasts, not a reusable map or biological mechanism.

The versioned contract is [cue_relocation_A10G.yaml](../../configs/protocols/cue_relocation_A10G.yaml).
The square `PredictiveArena` uses its distinct landmarks as the source and its relocated landmarks as the changed target.
The unchanged source layout is a second target condition. Landmark count and colors stay fixed; landmark positions change.
Record every actual coordinate, transition table and view table before training.
The source arena differs from the older legacy arena, so its trained endpoints cannot be inherited without changing the source question.
Train fresh paired source models using the pinned recurrent cell and its reset-at-anchor control.

Each network initialization supplies source training and frozen, fully adapted, and scratch target comparisons.
Frozen evaluation reuses the source weights. Full adaptation resets Adam state; scratch uses the paired original initialization.
Source training uses the declared source epochs. Adapted and scratch models receive identical target updates and trajectories.
Use the same movement maps, trajectory draws, anchors, forecast offsets, and future-input withholding for every learner.
No hidden coordinates, layout identifiers, future actions, rewards, context reports, or query supervision enter model inputs.
The reset control uses the same autonomous decoder and parameter count but receives the current frame alone.
Head-only adaptation is outside this contrast; its older implementation failure remains in the closed study.

The primary zero-shot outcome is recurrent-minus-reset future RGB mean squared error after relocation, separately for every forecast offset.
The primary adaptation outcome averages the same error over the declared learning curve with normalized trapezoidal integration.
Report the unchanged-arena contrast beside relocation. Report pretrained-minus-scratch error to distinguish generic pretraining from history-dependent transfer.
The secondary stable-scene score excludes every RGB pixel that differs between the source and relocated view at that physical state.
Use the same mask in both conditions. Keep the full RGB target for training and for the primary score.
The secondary score prevents direct changed-marker error from dominating that diagnostic, but does not equate the input distributions.
Record visible cue area and cue encounter rates rather than claiming exposure is matched by equal landmark count.

Keep all paired network seeds, failed cases, and deadline-censored cases. Shared source parents do not increase the independent network count.
The fixed layout pair does not support generalization across target environments. Do not report pixel or trajectory p-values as network replication.
If the local control matches or beats the recurrent model, the experiment does not support a need for accumulated history.
If both pretrained families improve similarly over scratch, generic pretraining remains a competing account.
If the recurrent advantage disappears on the stable-scene score, changed marker targets remain an alternative channel.

The existing canonical registry owns progress and failures. Source and raw results stay on the dedicated AWS allocation and S3.
The Mac stages source and displays images; it does not run the numerical checks or store raw results.
One allocation includes setup, focused checks, training, raw recount and archival under its original deadline.
The launcher arms independent termination, requests root deletion, and prohibits replacement or deadline extension.
The protocol is not frozen for scientific execution until the focused checks and actual-arena render complete.

#### Completed cue relocation results

The recurrent learner uses predictive history in this four-landmark environment, and its later-offset advantage survives the tested relocation.
That advantage also appears in the unchanged arena. These results do not establish that landmarks mediate prediction or that the model learns reusable spatial structure.
The initial forecast favors the current-view control, so the horizon-average result must not replace the registered per-offset comparison.

42 registered cases complete. The raw recount verifies every completed curve score against saved NPZ recordings without a score mismatch.
Training, recount, worker and archive each return exit0. Failed preparation and the capacity rejection remain recorded; no scientific case fails or is retried.
The AWS archive appears in `cue_relocation_campaign` in [preparation.yaml](../../registries/preparation.yaml).
Its `campaign/recount.json` stores group means, ranges, paired seed differences and the raw source trace.
The `recount` function in `src/map_dynamics/cue_relocation.py` computes those quantities on AWS.
The groups and analysis contrasts follow the versioned protocol; no checkpoint is selected from final test performance.

All entries below are RGB mean squared error, averaged over the declared forecast offsets. Lower values indicate lower prediction error.
Each learned-model entry uses the paired network initializations, n=3. The repeated-frame baseline uses the same fixed evaluation bank.
The stable-scene score removes target pixels that differ between source and relocated worlds.

| Comparison | Unchanged cues | Relocated cues |
|---|---:|---:|
| Frozen pretrained recurrent model | 0.00594317 | 0.00594805 |
| Frozen pretrained current-view control | 0.00923852 | 0.00927526 |
| Repeated current frame | 0.04240933 | 0.04242436 |
| Stable-scene recurrent model, before adaptation | 0.00573126 | 0.00572931 |
| Stable-scene current-view control, before adaptation | 0.00906980 | 0.00910289 |
| Pretrained recurrent adaptation-average error | 0.00737623 | 0.00732835 |
| Pretrained current-view adaptation-average error | 0.00927085 | 0.00920777 |
| Scratch recurrent adaptation-average error | 0.02690508 | 0.02705017 |
| Scratch current-view adaptation-average error | 0.02675310 | 0.02667053 |

At the first forecast offset, recurrent error exceeds local error in every paired initialization, for both cue conditions.
The second offset gives mixed paired signs. The later offsets favor recurrence in every pair.
The recurrent advantage persists after changed target pixels are excluded, so direct marker-pixel error cannot account for the entire difference.
This secondary score does not remove changed cues from the inputs or identify which history the model uses.

Pretraining lowers adaptation-average error relative to scratch for both families.
Pretraining includes extra optimization, so this comparison does not isolate source-specific reuse from additional training.
The recurrent advantage is already present in the unchanged arena. The before-adaptation errors are close across cue conditions, without a powered equivalence conclusion.
A model using walls, heading and recent movement could produce this pattern without using the displaced landmarks.
That alternative remains untested. This campaign does not supply a cue-removal, motion-only or finite-window comparison.

The independent replicate is the network initialization. All networks share the declared trajectory banks, and target branches share source parents.
The experiment uses one fixed source/target layout pair. It does not establish transfer across independent environments or biological mechanisms.
Validation records unequal cue exposure despite equal landmark counts and colors. Those validation measurements are not substituted for a test-set exposure estimate.
No pixel or trajectory p-value is reported.

The next priority is cue removal within this fixed geometry, to test whether landmarks affect the forecasts at all.
A motion-only control follows to test whether movement history accounts for the advantage.
Independent target layouts and shape transfer remain the broader generalization direction.
These are proposals, not new launches under the closed allocation.

The dedicated instance terminates after successful recount and archival. AWS confirms root deletion.
The temporary security group and termination schedule are removed. The USD20 cap is an authorization; final billing is not reconciled.


## Symmetry causal follow-up, 18 October 2026

The owner authorizes the experiments in [the central paper plan](../../../project5_symmetry/RESULTS_AND_IDEAS.md#109-strengthening-the-central-symmetry-contribution-2026-10-18).
The [CPU protocol](../../configs/protocols/symmetry_causal_followup_CPU.yaml) reuses original connected-room endpoints and failed transfer-arm parents.
It separates native-output interventions, optimizer-reset report withdrawal, and corrected output-only adaptation.
The fixed report head and a training-fitted room decoder answer different questions.
The preparation registry's `symmetry_causal_followup.refitted_decoding` records the latter contract before endpoint inspection.

Execution uses the existing shared AWS CPU host without another allocation.
The first worker fails because its S3 request header differs from its signed value.
The failed attempt remains archived; a separate transport-corrected attempt continues execution-status pending cases without scientific tuning.
The original execution deadline remains binding.
[The preparation registry](../../registries/preparation.yaml) owns commands, statuses, failures, archive paths, and the completion monitor.
No result from an unidentifiable native query establishes absence of memory use.
Population persistence and generated predictions do not establish biological attractors or hippocampal replay.

### Evaluated follow-up

The [evaluated results](../../../project5_symmetry/RESULTS_AND_IDEAS.md#evaluated-results-18-october-2026)
report objective withdrawal, corrected transfer, and the native assay's identifiability failure.
The raw recount verifies all registered records without removing original failed attempts.
Refitted long-lag room decoding falls after report withdrawal; continued report supervision retains higher decoding with variable seed outcomes.
Shorter-lag decoding remains above the current-input baseline under the registered assay.
The result concerns linear accessibility after bounded optimizer-reset continuation, not complete information loss or irreversible development.

Corrected output-only adaptation improves the measured forecast curves relative to the reused full-adaptation and scratch comparators.
The network seed is the replicate; fixed worlds, paths, and checkpoints remain repeated measurements.
The native query bank lacks differing futures at the frozen prediction horizon, so it cannot connect that context code to native predictive use.
The next proposed priority is an identifiable native-output assay, followed by independent arenas and richer readouts.
The existing campaign closes without another allocation or deadline extension. The shared CPU host remains available to its other owners.

## Package code organization and input provenance, 19 October 2026

The owner asks for the new code to be cleaned up and organized. The request changes no hypothesis, no denominator, and no measurement.
Three defects blocked that work, and each one is recorded here with its boundary.

The withdrawal decoder imported the parent-repository analysis packages at module import time.
That bound the parent copies of `utils` and `project5_symmetry` in the interpreter, so the pinned tree in `legacy_reference/` failed its own integrity check for every later test.
The suite therefore passed or failed on import order alone.
The decoder now loads those modules inside a private view of the path and the module table, and it restores both afterwards.
`analysis/stage2_subspace.py` and `analysis/teleport_jezek.py` exist only in the parent repository, so that dependency stays and the decoder still reads the same analysis code.
The modules shared with the pinned tree are byte-identical, so the decoding result is unchanged.
A future run records a different digest for the decoder script itself, because the script changed.

The preparation validator rejected the package because the supplied source ledger grew after the package was supplied.
The validator now accepts a supplied input that the maintained manifest records as extended, and it still rejects every other supplied file that does not match its original checksum.
The source ledger is the only extended input, and the supplied original stays unchanged as a record.

The descriptive geometry metric guarded the product of two residual norms, so a visual-only control returned a number computed from a near-zero residual.
The control now reports no value, and the projection uses a closed form that raises no numerical warning.
No recount recomputes that metric, and the archived value stays as recorded.
The well-defined values keep their values, and the partial correlation changes only in its last digits.

The X0-X5 campaign runner is now a package, and the campaign tools are grouped under `scripts/full_program/`.
The move changes no identifier, default, message, or output key.
The campaign's own source manifest lists the package files instead of the former single module, so the archived source bundle remains the record of the code that produced the closed campaign.
The engineering profile completes the same seven selected cases and returns exit code 0, and the suite returns 351 passed and 2 skipped.

The required regression tests are the legacy-pin isolation check, the geometry control, the supplied-input extension check, and the manifest, schedule, and dependency checks.
These checks establish implementation properties. They do not support any hypothesis in this document.
