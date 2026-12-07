# Navigation, recurrent development and generalization: study design

Design date: 4 November 2026. Status: design draft, not an executable protocol.

The owner requires end-to-end design before new experiments or numerical analyses.
Continuous and discrete action spaces are core requirements. This document defines
the scientific and engineering contract, with unresolved decisions explicitly open.
No simulation, model training, numerical analysis, calibration or test suite was
executed during this design pass. `PROGRAM.md` owns priorities; existing registers
own execution/results. Historical allocations and failed results remain unchanged.

## 1. Question and competing mechanisms

How do circuit and learning constraints, interacting with sensorimotor experience,
shape the distinctions a recurrent representation preserves and the computations
it can reuse in changed navigation tasks?

The target is generalization through development. Lower dimension, place-like
fields and successful navigation are individually insufficient explanations.

| Candidate mechanism | Alternative | Discriminating test | Functional outcome |
|---|---|---|---|
| Learning preserves history needed for later decisions | Current views, route identity or elapsed time suffice | Paired ambiguous histories, current-input/window controls, relevance changes, fixed/refitted readouts | Held-out decisions, navigation, transfer and adaptation |
| Constraints influence development through generated experience | Direct circuit/optimization effects suffice | Common legal experience followed by separate native-policy learning; crossed experience sources in valid predictive/decision assays | Constraint effects under controlled versus autonomous experience |
| Dynamics selectively preserve useful state while permitting variation | Generic smoothing, activity suppression or capacity explains robustness | History/state substitutions, matched perturbations and timing interventions | Decision error, retention, recovery and behavioral variability |

Each protocol selects one primary contrast, estimand and failure interpretation.
The table is not a Cartesian sweep. A candidate first contrast changes temporal
credit within the same cell, objective and legal experience; its selection remains
open until the question, alternatives and effect margin are resolved. Scaling
tests a relationship across capacity, worlds and experience rather than just size.

## 2. Shared physical world and action interfaces

Use continuous planar geometry, position and heading, walls, local landmarks and
explicit task variables. Coordinates and context labels are analyst metadata.
The proposed minimal body is a non-inertial unicycle controlled by bounded forward
speed and signed angular velocity. It is a navigation abstraction, not a biomechanical
mouse. Freeze length/time/angular units, body radius, command bounds, decision
duration, physics substeps and sensor sampling together.

Both action interfaces use identical integration, rendering and collision code.
Specify stop versus slide at collisions and whether rotation continues. Shared
swept/substep collision detection must prevent wall tunnelling. Render only at the
common observation times. Simulator resolution must not change distance per action,
sensor footprint, observations per metre or physical prediction horizon unnoticed.

- Continuous control uses bounded speed/turn commands.
- Discrete control is a finite subset of the same physical commands. A candidate
  codebook crosses three forward-speed levels, including zero, with left/zero/right
  turning. This is a proposed engineering choice, not an established biological prior.
- Recurrence and prediction receive commands in the same physical coordinates,
  rather than action IDs in one condition and richer physical information in another.
- Policy heads differ: categorical over the codebook versus a bounded continuous
  density. Freeze the density transformation and log-probability correction; action
  clipping does not preserve the original sampling density.

The finite codebook includes exact zero speed, but a smooth continuous density
does not sample an exact boundary stop with positive probability. Before claims
about waiting or cue dwell, freeze a common physical stop deadband or operational
stopping tolerance. A deadband must be shared by both interfaces; retain the sampled
command and its likelihood separately from applied motion. An explicit stop atom
would instead define a hybrid policy and must be labelled accordingly.

Action discretization and spatial discretization are separate factors. MiniGrid
remains a preserved reference/calibration arm, not the discrete half of the primary
comparison. Comparing it against a different continuous simulator bundles many changes.

There is no claim of exact native-policy equivalence. Continuous controls can change
reachability, precision, occupancy, collisions and learning. Distinguish:

1. Common-support histories: identical legal physical trajectories for controlled
   representation assays. Identical predictor inputs constitute one shared assay,
   not two independent action-space experiments.
2. Native-policy behavior: each controller uses its own commands. Measure physical
   time, distance, occupancy, collisions and informative encounters.
3. Command generalization: unseen magnitudes/combinations, separate from new goals,
   appearances or transition structure. Adding a new action head/adapter is adaptation.

Feasible-path references must respect each controller's commands and collision/time
constraints. A continuous geometric shortest path need not be attainable by the codebook.
Categorical and differential policy entropy are not equivalent exploration budgets.

## 3. Sensors, tasks and information contract

The proposed initial new-world sensor is an explicitly specified body-centered
local range/appearance observation with occlusion. A controlled ray sensor is a
candidate; RGB/CNN encoding is a separate sensory comparison. Freeze dimension,
field of view, range, noise and sampling. Neither is the legacy RGB sensor without
a tested mapping.

Live inputs are current observation and declared previous-transition signals:
commanded motion, realized egocentric displacement/rotation, previous reward if
included, and task instruction if required. Fix indexing and normalization.
Absolute heading is a named information comparator, not an inherited convenience.
No true position, context label, route ID, observer belief or GPS goal vector enters
the actor unnoticed. A privileged critic/teacher changes the training contract.

Audit every reward, termination, timeout, padding, reset, collision-feedback and
action-mask channel. A known start with exact odometry may eliminate intended
localization uncertainty. Keep physiological need, intrinsic reward, external reward
and representation loss distinct; specify where each enters if used.

| Task role | Definition | Purpose |
|---|---|---|
| Competence calibration | Visible goal, low memory demand | Detect control, sensory and optimization failures |
| Main memory/generalization assay | Informative encounter followed by locally aliased regions; correct goal depends on retained context | Test history-dependent computation |
| Shared-rule control | Same geometry/sensory structure, context-independent goal rule | Separate memory demand from generic navigation |
| Information controls | Continuously available cue and genuinely indistinguishable permitted histories | Positive learning reference and impossibility boundary |

Counterbalance context, cue, goal side, starts and routes according to the question.
Repeated-looking rooms need not be ambiguous once motion feedback is included.
Fixed cue patches, episode-specific maps and resampled sensory noise are different
conditions. Landmark count does not establish equal information.

Freeze reward values and success/wrong-goal/collision/timeout logic. Costs must have
physical-time meaning. Distance-based reward shaping is privileged training information;
feedback must not reveal the answer before the tested decision.

Specify which targets actually depend on the remembered context at each trained
horizon. A goal-relevant context can be irrelevant to short-horizon sensory prediction.
Prediction-only context loss in that case is not a failure of a sufficient predictor.
Use a controlled reward/task or sensory-transition distinction when retained context
is the hypothesis, and keep target relevance separate from observation availability.

Use independent geometry, appearance, cue/task and trajectory identifiers. Freeze
separate tests for new trajectories, appearances on unchanged transitions, goals/task
relevance, recombined familiar structures, new transitions and new command support.
Do not combine them into one OOD number. Split whole route families and counterfactuals.
Appearance-seed holdouts are not independent unseen layout families.

## 4. Architecture, timing and gradient graph

Preserve the historical normalized ReLU pRNN and executable optimizer as a separate
lineage. The proposed bridge starts with a 500-unit pRNN-derived core, a versioned
causal input interface and explicit prediction/actor/value heads. This is an extension,
not a literal paper reproduction. Proposed 1000/10000-unit models remain later capacity
hypotheses requiring a scientific rationale and cost, not an approved dense sweep.

At a decision: assimilate the current observation and previous-transition signals;
update live state; actor/critic read that state; sample a physical command; execute
and record the resulting transition. Hypothetical predictions start from cloned
state and specified commands. Future realized heading, displacement, collisions and
observations are not inputs available to the current actor. Prediction branches never
mutate live memory.

For an interventional action-conditioned forecast, choose the future command
sequence at the prediction anchor and hold it open loop. Commands selected later
by a policy observing future sensory data can themselves reveal that future data.
If such teacher-forced behavior commands are used in a different predictive assay,
declare the extra conditioning and do not interpret it as the same forecast task.

All recurrent variables count as memory: gates, sensory recurrence, adaptation
variables and latent caches. A framewise encoder has no temporal state. Identity,
frozen random and learned encoders are separate conditions, not interchangeable
models of mature vision. Pixel and feature prediction are different objectives;
detaching a learned target does not automatically prevent feature collapse.

A GRU is a possible competence/architecture comparator under the same information
contract. Report width, parameters, recurrent state, compute and credit horizon
separately. Equal width is not equal capacity. Hand-tuned attractors, coupled
populations and LIF circuits require a mechanism-specific comparison and full state
contract; they are not default additions.

Separate initial connectivity, initial neural activity, learned prior experience
and optimizer state. Any initialization contrast must name the pre-exposure
computation it changes, such as cue persistence or movement-driven updating, and
assess alternative changes in sensory geometry and trainability. A recurrent-weight
spectral radius alone does not specify effective dynamics in a normalized nonlinear
cell. Learned starting circuits must count prior experience as well as new exposure.
Do not assign a low-rank component a biological meaning without a tested mapping.

| Training mode | Encoder/core gradient | Role |
|---|---|---|
| Prediction only | Predictive loss | Acquisition under legal controlled/collected experience |
| Task only | Declared task loss | Task-trained comparator |
| Joint | Predictive and task losses | Combined pressure |
| Task stop-gradient | Predictive loss only; all task paths stop | Actor, critic and entropy terms cannot update representation |
| Frozen representation | None; activity still evolves | Accessibility and head adaptation |

These are comparison roles, not mandatory full-factorial arms. Freeze every loss
coefficient/reduction, parameter group and target. Distinguish future prediction
from current-observation reconstruction. Evaluate predictive error against persistence
and current-input baselines. Squared-error means alone do not establish uncertainty
representation in ambiguous worlds.

Keep objective, credit assignment, optimizer and homeostatic/replay mechanisms
separate. Alter gradient truncation without resetting forward state for a credit
contrast. One-step truncation is not e-prop, Hebbian learning, STDP or BTSP. Population
normalization couples units; a local rule needs a derivation or an explicitly separate
cell change. Match or declare neural noise and optimizer-state interventions.

For a gradient-horizon intervention, preserve optimizer update times, observations
per update, loss normalization and forward state. Freeze detach boundaries for both
the live recurrence and prediction branches. A rollout branch must not restore the
temporal credit that the comparison is intended to remove.

Specify prediction horizon, gradient horizon, state-carry duration and episode length
in physical time and update counts. Updates, repeated exposure and unique experience
are different denominators. Historical reference work must reach the owner's requested
late-learning regime, including 60000 updates or later; that count is not a universal
physical exposure prescription for the new task. Short preflights cannot establish
absence of emergence.

## 5. Complete learning and transfer procedure

### Controlled experience

Use legal trajectory banks to isolate a representation/credit mechanism. If a
terminal supervised decision is included, declare its labels and privileged
supervision. Do not describe it as autonomous reinforcement learning. Compared
learners receive identical permitted physical histories with appropriately paired
initial conditions and independent, recorded random streams.

Yoked/replayed trajectories may train predictors. Ordinary on-policy actor losses
must not be applied to foreign-policy trajectories. A subsequent on-policy actor
trained on frozen representations is a separate stage, with its own endpoint/budget.

### Autonomous navigation

A recurrent on-policy actor–critic/PPO learner is proposed, not already implemented
as a matched scalable continuous/discrete pipeline. Freeze physical-time discounting,
returns/advantages, action likelihoods, recurrent sequence reconstruction, update
schedule and policy-version logging. Recompute states under updated parameters from
documented reset/burn-in histories; cached old-policy states are not automatically
exact. Preserve neural-noise and policy-sampling conventions.

For co-development, compare native-policy learning with controlled/crossed experience
in valid predictive/decision assays. Report residual exposure differences. This is
not automatically a complete causal-mediation analysis.

Treat an action-interface effect as the total effect of the declared control and
policy-learning setup. A claim about quantization alone additionally needs controls
for changed reachability, action support, representation and optimization. Parameter
matching or equal nominal speed cannot by itself supply that identification.

### Development and transfer

Freeze initial, early, intermediate, late and post-change checkpoints before test
inspection. Learning time and within-episode neural time are separate axes. Reuse
fixed diagnostic histories and separately record native-policy behavior.

Apply the same held-out probes to the untrained checkpoint. Separately fit its
diagnostic readouts on fitting data, keeping probe capacity fixed, to distinguish
acquired computations from useful random features or pre-existing geometry.

For each held-out change: measure zero-shot behavior with all parameters/statistics
fixed; head/readout adaptation with encoder/core frozen; full adaptation under a
declared optimizer rule; and old-task retention afterward. Use separate model copies
for branches. A new actor/head is not zero-shot transfer. Do not choose checkpoints
from final test performance. Report success, feasible path efficiency, physical time,
errors, adaptation cost and retention separately.

Freeze recurrent-state initialization, carry/reset behavior, target-environment
burn-in and permitted observations before scoring each transfer branch. Weight
freezing alone does not define zero-shot transfer. A new goal rule must be supplied
through declared instruction or evidence; an unannounced random rule switch cannot
require immediate knowledge of its hidden answer. Score adaptation only relative
to information actually available at that point.

## 6. Mechanistic tools and measurement interpretation

| Quantity | Candidate tool/procedure | Boundary |
|---|---|---|
| Linear dimension | Centered covariance spectrum, participation ratio, PCA | Not intrinsic dimension; whitening alters displayed scale |
| Intrinsic dimension | Multiple local estimators/scales with matched sampling | Synthetic calibration, noise/duplicates and temporal dependence matter |
| Spatial geometry | Held-out distances/decoding conditioned on heading/history | Position means do not describe every recurrent state |
| Topology, if needed | Fixed-metric persistence/Ripser.py with calibrated nulls | Embeddings can manufacture/remove apparent features |
| Retention | Paired histories, fixed/refitted decoders, real-state swaps | Recoding differs from loss; decoding differs from use |
| Behavioral use | Cue/history/state interventions with matched controls | Neural separation alone is insufficient |
| Driven recurrence | Legacy Jacobian or PyTorch derivatives/JVPs, finite-time responses | Fixed sensory input excludes policy–world feedback |
| Closed-loop robustness | Repeated body/world/sensor/state perturbations during behavior | Stable goals may coexist with variable/divergent neural trajectories |

Fit preprocessing, subspaces, readouts and intervention directions on fitting data
only. Match perturbation energy relative to state scale; test amplitudes, saturation
and supported-state violations. Use random/matched directions and real-state
substitutions where appropriate. Predictive projection is not automatically a causal
memory coordinate. Separate acute state perturbation from connectivity/plasticity
interventions during acquisition.

Report runtime memory against physical time, distance and time since informative
evidence. Separate it from interference under subsequent weight learning and the
ability to continue learning. Preserve sRSA above 0.6 as the owner's operational
geometry criterion, not a complete definition of map function or attractor dynamics.

Finite exact observers remain legacy calibrations. Continuous noisy worlds need a
declared approximate belief observer with convergence/error checks. Keep history,
current-input and true-state references distinct; do not call particle/discretized
approximations exact or supply observer beliefs to the learner unnoticed.

## 7. Replication, failure and reproducibility

Independent trained agents and world families are replicates. Frames, neurons,
state pairs and checkpoints are nested observations. Separate circuit, world,
appearance, experience, sensor-noise and training RNG streams. Pair valid contrasts
while retaining world replication.

Freeze the primary estimand, practical/equivalence margin, replicate allocation,
uncertainty method and multiplicity rules. Use paired agent/world contrasts and
hierarchical uncertainty where appropriate; do not expand seeds to obtain significance.
Selection/calibration data cannot become untouched confirmatory data.

Define competence before scientific outcomes. Preserve failures and failure rates.
If the reference cannot learn the task, report it and follow a prespecified diagnostic
branch; geometry differences cannot establish successful generalization. Do not
silently add supervision, channels, retries or easy tasks. Qualify any analysis
conditioned on successful learners.

Each execution needs an experiment ID, full config, hypothesis/alternatives,
estimand, gradient/information graph, source/environment hashes, seed/split manifests,
selection/end/failure rules, analysis recipe, resource bound and cost.
Record observations, actions, commanded/realized motion, rewards/terminations,
policy versions, exposure/update counters and losses. Separate analyst metadata.
Save parameters, world/controller/recurrent state, optimizer, RNGs, normalization and
protocol state for continuation. Retain diagnostic banks, perturbation definitions,
all run statuses and immutable evaluation outputs. Keep replotting, reanalysis,
adaptation and retraining separate.

## 8. Reuse, new capabilities and animal comparison

Proposed stack: Python/PyTorch, Gymnasium-style contracts, existing legacy adapters,
independent analysis functions and provenance-linked figures. Pin versions only
after compatibility is checked. Documentation access does not establish installation.

- `utils/Architectures.py` and `utils/thetaRNN.py`: preserved recurrent/rollout lineage.
  Custom normalization is not interchangeable with stock LayerNorm.
- `map_dynamics/src/map_dynamics/learning.py`: encoder and gradient-boundary patterns.
- `active_learning.py`: capped small categorical learner, not an existing 500-unit
  continuous/discrete learner.
- `physical_rooms.py`: floating coordinates with lattice movement/four headings;
  `predictive_arenas.py`: lattice geometry. These inspected paths do not implement
  the shared continuous plant proposed here.
- Existing Jacobian, manifold, state-intervention and geometry scripts are methods
  to adapt and validate, not proof of validity in a changed cell/world.
- RatInABox is an optional trajectory/continuous-space reference. Predefined spatial
  cell activities must not become targets in a claim of de novo emergence. Add body
  mechanics when they distinguish the target computation, not for appearance alone.

Known fidelity issue: `project5_symmetry/training/train.py` header says RMSprop
epsilon `1e-8`, but executable `RMSPROP_EPS` is `1e-6`. Resolve provenance before
paper-fidelity claims; preserve historical behavior instead of silently fixing it.

Animal comparison requires a matched behavioral/sensory contract, longitudinal
learning outcomes, neural variability and held-out changes, plus a spike/calcium
observation model and animal/session splits. Fitting activity establishes compatibility,
not unique identification of the learning mechanism. Synthetic-agent work can proceed
without making animal-data acquisition mandatory; animal claims need animal evidence.
AI transfer remains a separate claim.

## 9. Design-release decisions: open, not executable defaults

| Decision | Required closure before the corresponding experiment/analysis |
|---|---|
| Primary contrast | Mechanism, alternatives, estimand and meaningful effect margin |
| World/sensors | Exact generator, units, aliases, cue access, occlusion/noise, task/reward/resets |
| Controls | Codebook/bounds, integration/clock, collision rule, density and attainable references |
| Architecture | Exact input/cell/encoder/heads, every memory state, capacity and lineage |
| Learning | Loss graph/weights/reductions, horizons, optimizer/actor update, experience, duration/checkpoints |
| Replication/splits | Fixed allocation, manifests, selection and uncertainty plan |
| Measurements | Calibration banks, acceptance/failure thresholds, sampling/intervention/resource limits |
| Engineering stage | Paper-specified timing/leakage, cloned-state, physics, reset/continuation and ground-truth tests |
| Animal comparison | Dataset fit, observation model and claim boundary, if biological validation is proposed |
| Compute | Peak-memory/throughput plan and bounded cost; separately required current quote and explicit launch authorization |

The end-to-end structure is specified; numeric choices above are not invented to
make the draft look runnable. First close relevant decisions in a versioned protocol.
Then execute only the predesigned engineering/calibration stage; a scientific test
requires its separately frozen protocol. If calibration changes a scientific
assumption, preserve and version the design. No experiment or analysis begins simply
because this draft exists. Software validation does not establish a mechanism.

## 10. Sources and review scope

Primary literature and qualifications are in `../Report/CITATION_PROVENANCE.md`,
including the Levenstein/Abrate methods, world-model dimensionality and scalable
animal-modelling reviews. Existing navigation/RNN and animal-model precedents prevent
treating this combination as automatically novel.

Tool-source checks on 4 November 2026:

- [Gymnasium spaces](https://gymnasium.farama.org/api/spaces/) describe finite and
  continuous interfaces, not physical equivalence.
- [MiniGrid source](https://github.com/Farama-Foundation/Minigrid/blob/main/minigrid/minigrid_env.py)
  exposes discrete actions and image/direction/mission channels that wrappers must audit.
- [RatInABox](https://ratinabox-lab.github.io/RatInABox/documentation.html) supports
  continuous motion/imported trajectories and spatial-cell templates; it is optional.
- [PyTorch transforms](https://docs.pytorch.org/docs/stable/func.html),
  [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
  and [Ripser.py](https://ripser.scikit-tda.org/en/latest/) are candidate tools.
  Their use in this proposed pipeline has not been numerically verified.

Three independent read-only reviews covered architecture/learning, environments/actions
and mechanistic tests, followed by an independent coherence review. Principal
objections are incorporated above, including predictive target relevance, continuous
stopping, credit/update boundaries, transfer-state preparation and untrained probes.
This is a design
review, not manuscript certification, scientific validation or a report of tests run.

## 11. Component definitions and literature comparison

Added 4 November 2026. This is a definition/source pass, not a numerical analysis.
Components C1–C10 describe the model and learning process. C11–C13 are measurement
and evaluation contracts; they are not additional neural modules. A paper comparison
must specify these contracts rather than compare only architecture names.

### 11.1 Model and learning components

| ID | Component and precise definition | Required specification and comparison |
|---|---|---|
| C1 | Generative world: latent physical/task state and the transition process under applied commands | Geometry, hidden context, stochasticity, task/reward rule, reset distribution and physical clock. Shared layout does not imply shared task or observability. |
| C2 | Body/control interface: command domain and mapping from sampled command to realized motion | Discrete codebook or bounded continuous density, stop/deadband, duration, bounds, collision and integration. Continuous-time neural dynamics, continuous spatial state and continuous action space are three separate properties. |
| C3 | Observation/information contract: stochastic measurement of world/body state and all side channels available at decision time | Sensory field, occlusion/noise, proprioception, compass, instruction, reward, masks, termination and initialization. Match history available to the agent before interpreting memory. |
| C4 | Sensory encoder: transformation of current observations before the recurrent update | Identity/fixed/trainable mapping, any temporal state, pretraining, modality and targets. Encoder invariance and recurrent memory are separate explanations. |
| C5 | Recurrent computation: update of every carried neural/latent state at fixed parameters | Exact cell equation, nonlinearity, normalization, gates, leak/time constants, connectivity, noise, all state variables and discretization. Connectivity rank, activity rank and intrinsic dimension are different. |
| C6 | Starting constraints: distribution over pre-learning circuits and states | Initial matrices, input alignment, state/reset prior, learned pre-experience and optimizer state. Predict a starting computation; do not infer it from a weight label alone. |
| C7 | Output computations: predictions, actor, value and diagnostic readouts of state | Each head's inputs, capacity, extra state and gradient path. Separate sensory world prediction, goal policy and analyst decoding. Readout/input-vector adaptation is not zero-shot transfer. |
| C8 | Objective: which errors, returns or resource costs learning optimizes | Predictive target and horizon, task loss/reward, reconstruction, activity/weight penalties and coefficients. Reward relevance need not imply sensory-prediction relevance. |
| C9 | Update rule: how permitted signals change parameters | BPTT/credit window or derived online eligibility rule, optimizer, state carry, update clock and stabilization. Differentiate objective, credit assignment and optimizer. |
| C10 | Experience process: distribution and order of physical histories supplied during development | Prescribed versus policy-generated histories, policy version, curriculum, replay, coverage and independent evidence events. Unique experience differs from repeated optimization exposure. |

For a compact notation, let the physical state be $x_t$, the current observation
$o_t$, the encoder output $z_t$, the complete recurrent state $h_t$, and a declared
task instruction $g_t$. Let $m_{t-1}$ contain only permitted previous-transition
signals. The actor samples the current physical command $u_t$. One causal convention is

$$
x_{t+1}\sim\mathcal{P}(\cdot\mid x_t,u_t),\qquad
o_t\sim\mathcal{O}(\cdot\mid x_t),
$$

$$
z_t=E_\phi(o_t),\qquad
h_t=F_\theta(h_{t-1},z_t,m_{t-1},g_t),\qquad
u_t\sim\pi_\psi(\cdot\mid h_t,g_t).
$$

Here $\mathcal{P}$ is the world transition kernel, $\mathcal{O}$ the observation
kernel, and $\phi$, $\theta$ and $\psi$ the encoder, recurrent and policy parameters.
This is a definition of interfaces, not a fitted animal model. Physiological state,
if included, needs an explicitly declared measurement/dynamics and input path.
The learning operator changes parameters on its own stated update clock; it is
not part of the frozen-parameter recurrence equation. Prediction branches and
additional heads follow the separate timing and gradient contracts above.

### 11.2 Neuroscience/model comparisons by component

| Primary source | Component it informs | Established result and comparison limit |
|---|---|---|
| [Levenstein et al., 2024 v1 preprint](https://www.biorxiv.org/content/10.1101/2024.04.28.591528v1) | C3, C5, C7–C9 | Sequential sensory-predictive models distinguish spatial tuning from coherent offline dynamics. Match orienting/future-motion inputs and rollout target semantics. A sensory predictor is not automatically a learned goal-directed policy. |
| [Recanatesi et al., 2021](https://www.nature.com/articles/s41467-021-21696-1) | C7–C8, C11 | Predictive spatial exploration separates linear participation ratio from nonlinear dimension estimates. Their trends can differ; finite-scale smoothness matters. Prediction accuracy does not uniquely identify a compact latent computation. |
| [Dubreuil et al., 2022](https://www.nature.com/articles/s41593-022-01088-4) | C5–C7 | Low-rank dynamics and population organization have complementary computational roles in their task families. Rank alone does not specify flexible computation or biological population count. |
| [Driscoll et al., 2024](https://www.nature.com/articles/s41593-024-01668-6) | C5, C7, transfer | Related cognitive tasks reuse dynamical motifs; learning a task-input vector can exploit existing recurrence. This is not zero-shot transfer or proof of resource scarcity as the cause. |
| [Sun et al., 2025](https://www.nature.com/articles/s41586-024-08548-w) | C9–C11 | Models can match a hippocampal endpoint while differing in developmental progression. Compare longitudinal behavior and activity, not only final geometry; the result does not identify a unique biological learning algorithm. |

Jensen et al. (2024), already audited in the provenance ledger, is a useful C3/C7
planning comparison with explicit position/wall inputs. It must not be treated as
the same sensory-localization problem as an egocentric partially observed agent.

### 11.3 C11: representation and biological comparison

Define the population being measured, sampling distribution, training checkpoint,
runtime condition, distance/norm and readout family. Report separately:

- linear covariance dimension;
- local nonlinear intrinsic dimension, conditional on scale/noise assumptions;
- topology and spatial metric geometry;
- information retained about specified history variables;
- information used for decisions;
- reused dynamics versus newly learned computation.

Match heading/context/history and raw-versus-averaged activity conventions. High
variance is not equivalent to high causal importance. Compare acquisition and
perturbation signatures with an explicit spike/calcium observation model. Matching
a representation or final performance establishes compatibility, not unique circuit
or learning-rule identification.

### 11.4 C12: five distinct robustness contracts

| Robustness claim | Perturbation and fixed quantities | Required outcome |
|---|---|---|
| Optimization | Initial seed/hyperparameters/gradient horizon, within stated training distribution | Convergence/failure distribution, gradient/signal conditioning and training cost |
| Driven state | Initial neural state or prescribed sensory/parameter perturbation with fixed weights and specified subsequent inputs | State/output sensitivity, finite-time amplification/decay and retained distinctions |
| Closed-loop behavior | Body, sensory or neural perturbation while policy interacts with the world | Goal errors, recovery time, collisions and valid behavioral alternatives |
| Distribution shift | A defined change in appearance, task, transition law or action support | Zero-shot loss, calibration and bounded adaptation cost |
| Plasticity | Later learning under a defined task sequence | Old-task retention and continued acquisition, separately |

The word stable must name the relevant contract. Strong contraction is a possible
driven-state property, not a universal navigation objective. For example, assume
fixed parameters, the same future inputs for two states, and uniform contraction
factor $0\leq \rho<1$ in a specified norm. After $k$ updates, iteration gives

$$
\lVert h_k-h'_k\rVert\leq \rho^k\lVert h_0-h'_0\rVert.
$$

For an $L$-Lipschitz readout $r$, where $L$ bounds output sensitivity in the chosen
norms, this implies

$$
\lVert r(h_k)-r(h'_k)\rVert
\leq L\rho^k\lVert h_0-h'_0\rVert.
$$

This conditional derivation explains diminishing robust readout separation; it does
not prove exact information disappears at infinite precision. Near-neutral modes,
non-expansion, separate basins and state-dependent gating require separate analysis.
An autonomous policy can change subsequent inputs, so the same-input assumption
fails for the full neural–body–world loop.

| Primary source | Guarantee or evidence | Scope restriction |
|---|---|---|
| [Miller and Hardt, 2019](https://arxiv.org/abs/1805.10369) | Strictly contractive recurrent models admit finite-context approximations under additional regularity assumptions | Not all meanings of stability, not closed-loop navigation or continual retention |
| [Revay and Manchester, 2020](https://proceedings.mlr.press/v120/revay20a.html) | Implicit parametrization with contraction/non-expansion conditions in a learned metric | Norm choice and matrix/activation assumptions matter; not a certificate for our unchanged cell |
| [Arjovsky et al., 2016](https://proceedings.mlr.press/v48/arjovsky16.pdf) | Structured unitary recurrent transport supports long-dependency training | Linear norm preservation does not certify memory through nonlinear updates or behavioral robustness |
| [Erichson et al., 2021](https://www.stat.berkeley.edu/~mmahoney/pubs/lipschitz_rnns_iclr21.pdf) | Continuous-time linear-plus-Lipschitz recurrent model with sufficient stability conditions | A chosen discretization, action domain, full feedback loop and later learning require separate checks |
| [Zhou et al., 2026 preprint](https://pmc.ncbi.nlm.nih.gov/articles/PMC13001500/) | Data-constrained navigation models combine bounded chaotic dynamics with reliable goal outcomes | Fitted model evidence, not biological chaos or de novo acquisition under our learning rule |

An especially relevant constraint comparison is
[Qian and Pehlevan, October 2026 preprint](https://arxiv.org/html/2610.04697v1).
Their minimal recall analysis distinguishes weight-norm and integrated squared-activity
costs, which favor different dynamics; noise sensitivity introduces an additional
tradeoff. The linear analysis fixes readout scale and the delay target; nonlinear
extensions are qualitative. These costs are not parameter count, measured energy
or inference latency, and the task is not navigation. This motivates defining the
constraint precisely before comparing its representational effect.

### 11.5 C13: scalability contracts and comparator architectures

Record separately: full recurrent state size; trainable and fixed parameters;
training arithmetic and peak storage; batch-one online latency and persistent
memory; unique physical experience; and held-out world/task performance.
An efficiency claim names its resource budget and required performance/robustness.
State-matched, parameter-matched, experience-matched and compute-matched comparisons
answer different questions and generally cannot all be satisfied at once.

For a simple dense rate RNN, let hidden width be $n$, input/output widths $d$ and
$q$, batch size $b$, and training sequence length $T$. Direct dense-operation counting
gives

$$
P=\Theta(n^2+nd+nq),\qquad
C_{\mathrm{sequence}}=\Theta\!\left(bT(n^2+nd+nq)\right).
$$

Here $P$ is parameter count and $C_{\mathrm{sequence}}$ is forward/BPTT arithmetic
under straightforward dense implementation. Ordinary stored-activation BPTT adds
order $bTn$ recurrent activation storage, plus inputs, outputs, gradients, parameters,
optimizer state and workspace. Truncation changes the stored horizon and gradient;
checkpointing trades recomputation for storage. These are asymptotic accounting
definitions, not measured throughput, peak bytes or a GPU fit claim.

| Primary source | Component/comparison it supplies | What it does not establish |
|---|---|---|
| [LRU, Orvieto et al., 2023](https://proceedings.mlr.press/v202/orvieto23a.html) | Linear/diagonal recurrence, initialization and signal normalization; efficient scan training of known sequences | Animal correspondence or robust navigation transfer |
| [S4, Gu et al., ICLR 2022](https://arxiv.org/abs/2111.00396) | Structured linear state-space layers and recurrent/convolutional sequence computation | A whole deep network is not necessarily linear; benchmark gains do not identify a navigation mechanism |
| [Mamba, Gu and Dao, COLM 2024](https://arxiv.org/html/2312.00752v2) | Input-selective state-space updates and hardware-aware scan implementation | Model width is not total carried state; sequence efficiency is not a closed-loop robustness guarantee |
| [RFLO, Murray, 2019](https://elifesciences.org/articles/43299) | Local/random-feedback approximation to online recurrent gradients | Approximation quality, cell compatibility and behavioral transfer need evaluation |
| [E-prop, Bellec et al., 2020](https://www.nature.com/articles/s41467-020-17236-y) | Eligibility traces and learning signals for online approximate recurrent learning | Extra neuronal/synaptic state must be counted; locality does not guarantee a spatial code |

Associative scans/convolutions act on already available input sequences. They do
not parallelize the sequential agent–environment interaction that generates future
observations. Constant-memory inference means independent of elapsed sequence
length for fixed architecture, not independent of state size, layers or concurrent
agents. Count gates, adaptation variables, channel-by-state SSM memory and caches.

Retain an interpretable recurrent reference and a competent gated comparator. Add
one structured/linear recurrent comparator when efficient memory is the hypothesis;
add selective recurrence when selective retention is the question. These are roles
to evaluate, not an instruction to implement every architecture listed here.

### 11.6 Paper/model comparison record

For every candidate paper or implementation, record: primary source/version;
scientific claim; C1–C10 definitions; source of supervision/privileged information;
training and runtime horizons; what was fixed and varied; C11 measurements;
which C12 robustness guarantee was proved versus empirically tested; which C13
resource was measured; and the exact transfer protocol. Record unavailable fields
as unknown rather than assuming comparability.

Compare computational hypotheses and experimental contracts before comparing
scores. The current review supplies definitions and literature anchors; it does
not show that any proposed comparator passes our navigation or animal-data tests.

## 12. Environment reuse and paper-derived scientific lenses

Added 4 November 2026. Owner clarification: "Gym2d" means OpenAI Gym. The UCSB
reference is to dynamical neuroscience/geometry; Nina Miolane's Geometric Intelligence
Lab and its Geometric and Dynamical Principles of Neural Computation course are a
close institutional match. This is a source-grounded interpretation, not an
attribution of unexpressed opinions to researchers. The present focus is C1–C4;
it does not impose an environment architecture on every program question.

### 12.1 Reuse by scientific role

| Reusable element | Candidate source | Scientific boundary |
|---|---|---|
| Interaction/space/seeding conventions | OpenAI Gym lineage; current Gymnasium interface | An API does not specify a physical world, observation model, task or learning algorithm. Freeze termination/truncation semantics. |
| Continuous geometry and trajectory machinery | RatInABox Environment/Agent | Candidate infrastructure; default movement imports a behavioral prior. Control/dynamics must be mapped to our command contract. |
| Prescribed or imported trajectories | RatInABox or a recorded trajectory source | Valid controlled experience, not proof of autonomous exploration. Interpolation changes available temporal information. |
| Predefined spatial responses | RatInABox Neurons | Calibration or explicitly imposed-prior controls. Analytic geometry-aware responses are not evidence of de novo learned maps. |
| Neural-manifold geometry | Neurometry/related geometric tools | Each estimator requires its own topology, metric and sampling assumptions; a toolkit name is not a validity guarantee. |

Adoption is conditional. Record whether each borrowed function supplies infrastructure,
a behavioral prior, a sensory feature, an imposed representation, a target or analyst
knowledge. We can reuse some components without adopting the rest of the package.
The earlier non-inertial unicycle remains a proposed abstraction, not a description
of RatInABox's default motion or an already verified adapter.

### 12.2 Three structures the world must distinguish

1. Sensory identity: what the current observation can distinguish.
2. Action-conditioned relations: which future observations/outcomes follow a
   specified command sequence and history.
3. Metric/physical geometry: distances, headings, barriers and travel costs.

Task equivalence is a further contract: two situations can permit the same optimal
decision for one goal but require different decisions for another. Equivalence must
refer to declared prediction/control queries and horizon, not visual resemblance.
Different histories behind an identical view may need distinct states. Different
views may support shared computations. A physical map is not automatically the
complete inferential state of a partially observed organism.

### 12.3 Published-work lenses and design consequences

- **Levenstein: learned recurrent dynamics.** Spatial tuning and coherent internally
  generated trajectories are different tests. Inspect whether predictions respect
  actual movement/transition constraints, and match orienting/future-command inputs
  before attributing an effect to learning or recurrence.
- **George: history and reusable relations.** CSCGs distinguish latent contexts behind
  aliased observations. Schema rebinding preserves structure while adapting observation
  mappings. For our RNNs, test whether transfer reuses a computation rather than assuming
  that similar behavior demonstrates structural reuse. Rebinding is an adaptation mode.
- **Ganguli: information, dynamics and constraints.** Memory measurements depend on
  signal/noise, input alignment and dynamics, not size alone. Pattern-formation models
  also require an audit of sensory/target statistics and constraints. Check whether
  spatial structure was supplied before claiming it emerged.
- **UCSB geometry/dynamics: what a geometric measurement identifies.** Distinguish
  intrinsic dimension, topology, metric, curvature and vector-field dynamics. Acosta
  et al.'s curvature method uses a known topology template. It can study deformation
  conditional on that template; imposing a ring/torus and fitting it cannot independently
  establish unknown neural topology.

These are design questions derived from papers, not an advisory endorsement from
their authors. They do not constitute a new universal theory of spatial learning.

### 12.4 Candidate environment contrasts and decisive controls

| Contrast | What it can resolve | Necessary qualification |
|---|---|---|
| Same traversable structure, changed appearance | Reusable transition knowledge versus sensory associations | New correspondence must be inferable; separate encoder/head/recurrent adaptation and zero-shot tests. |
| Changed connection/door with remaining cues controlled | Selective revision of transitions versus broad relearning | Views/contact feedback at the changed connection are evidence. Use a visual sham where valid; do not claim globally identical sensory histories. |
| Same adjacency, changed metric embedding | Relational versus distance/time-sensitive knowledge | Same adjacency is not the same physical transition kernel at a fixed clock. Report time/exposure changes. |
| Same world/task, changed cue access or patchiness | Inference demand versus retention/learning failure | Audit permitted-history uncertainty and possible movement/reset side channels. |
| Same informative event, changed intervening delay/motion | Time, distance and interference dependence of memory | Observation count, update count and independent evidence can covary with speed. |
| Different permitted histories with identical current views | History-dependent state specialization | A current-view/window baseline and history observer test whether memory is necessary and possible. |

Not every row should become an experiment. Select the smallest contrast that
distinguishes the nominated mechanism. A useful sharpened question is:

> When sensory similarity, transition structure and task relevance favour different
> distinctions, which distinctions does development preserve, and what determines
> whether they can be reused?

Before numerical work, close the selected generator, information contract, controller
adapter, target relevance, intervention, split and failure rules. For learned behavior,
decide whether wall avoidance, stochastic drift and movement correlations are physical
dynamics, imposed controller priors or learned policy outputs. A borrowed wall-aware
controller must not become an unnoticed source of navigation competence.

Primary sources and inspection limits are recorded in the provenance ledger's
environment-reuse/lenses entry. No package was installed or benchmarked, and no
simulation, numerical analysis or new study was executed for this review.

## 13. Joint geometry, dynamics and biological inference

Added 4 November 2026. The owner selects intrinsic dimension, curvature and
recurrent dynamics as a central joint thread, informed by Miolane's work and
developing both theoretical models and biological understanding. This is analytical
design, not numerical analysis or evidence that a proposed mechanism occurs.

### 13.1 Question and distinct quantities

How does experience change the geometry of task-relevant distinctions and the
dynamics that preserve or transform them, and which changes explain generalization
and behavioral recovery?

| Quantity | Definition and qualification |
|---|---|
| Computational dimension | Variables sufficient for specified prediction/control queries under a task, tolerance and history distribution |
| Intrinsic neural-state dimension | Number of local coordinates for the specified state support if a smooth manifold exists; estimated dimension additionally depends on noise and sampling scale |
| Linear dimension | Covariance/PCA dimension; nonlinear embedding can increase it without additional latent coordinates |
| Extrinsic curvature | Bending within neural activity space under a specified ambient metric |
| Intrinsic curvature | Curvature of the manifold's internal metric; a ring has extrinsic bending but zero local intrinsic Riemann curvature |
| Recurrent dynamics | Input-dependent state evolution and perturbation propagation at fixed parameters, distinct from slower learning |
| Observed geometry | What subsampled and filtered spike/calcium measurements reveal, not automatically the full-state geometry |

A smooth low-dimensional manifold is a hypothesis, not a consequence of a low-dimensional
task. History, context, uncertainty and residual dynamics may invalidate one chart.
Discrete contexts may create separate sheets without raising local dimension.
Position-conditioned averages can remove the distinctions under investigation.

Smooth changes of coordinates do not change mathematical intrinsic dimension.
Nondegenerate Gaussian observation noise gives full-dimensional raw support; a
lower-dimensional claim must then concern a separated latent structure or a stated
finite-scale effective dimension, rather than silently equating noisy samples with
an exact low-dimensional manifold.

### 13.2 Conditional mathematical bridge

Assume locally a smooth full-state embedding $h=\iota(\xi)$, where $\xi$ contains
latent coordinates and $J=D\iota$ has full column rank. Fix a constant positive-definite
neural measurement metric $W_{\mathrm{metric}}$. Its induced metric is

$$
G(\xi)=J^\top W_{\mathrm{metric}}J.
$$

Let $P_{\mathrm{normal}}$ be the normal-space projection under that metric. For a
latent direction $v$, the second fundamental form is

$$
\mathrm{II}(v,v)=P_{\mathrm{normal}}D^2\iota[v,v].
$$

For a trajectory remaining on this embedded manifold, the chain rule gives

$$
P_{\mathrm{normal}}\ddot h=\mathrm{II}(\dot\xi,\dot\xi).
$$

This links curvature to normal acceleration, not to perturbation recovery. A path
can also turn within a flat manifold. For an analytical continuous-time driven
model $\dot h=\mathcal F(h,i)$ with smooth input $i$ on the interval considered,

$$
\ddot h=D_h\mathcal F\,\mathcal F+D_i\mathcal F\,\dot i.
$$

Input changes can therefore bend trajectories. Discrete updates and collisions
require corresponding finite-time treatment. For general curved state spaces,
stability analysis must account for moving tangent/normal frames and coupling,
not just eigenvalues of one projected Jacobian.

### 13.3 Exact counterexample: shape does not determine stability

Consider a two-dimensional analytical neural state in polar coordinates, locally
near a circle of radius $R>0$, with angle $\alpha$:

$$
\dot r=-\lambda_{\perp}(r-R),\qquad \dot\alpha=\omega.
$$

Here $r$ is radial position, $\lambda_{\perp}$ the transverse recovery rate and
$\omega$ the angular speed. In the fixed Euclidean neural metric, the invariant
circle has intrinsic dimension one and extrinsic curvature $\kappa=1/R$.
Radial perturbations decay for positive $\lambda_{\perp}$ and grow locally for
negative values, with identical geometry. Phase motion/memory is distinct from
radial recovery. This is a mathematical counterexample, not a simulation or an
animal model. It motivates measuring embedding, computation and recovery separately.

### 13.4 Measurement metric, noise and task use

Global gain and per-neuron rescaling change curvature. Freeze the measurement and
normalization convention and report gain sensitivity. Whitening changes the metric.
Local curvature does not determine global proximity between distant states/folds.

For a task readout, robustness depends on its derivative, dynamical propagation
and the actual noise distribution. Under a Gaussian measurement model with constant
covariance $\Sigma$, the embedding's local information metric is
$J^\top\Sigma^{-1}J$; state-dependent covariance adds further Fisher terms.
This is not interchangeable with Euclidean extrinsic curvature. Geometric changes
need a link to held-out task distinctions and decisions before a functional claim.

### 13.5 Direct Miolane-group precedents

| Source | Contribution | Scope here |
|---|---|---|
| Acosta et al., CVPRW 2023 / arXiv v3 | Differentiable embeddings and extrinsic curvature; simulated and circular-track CA1 examples | Conditional on a topology template. The real-data example also supervises latent angles with measured position: suitable for behavior-anchored deformation, not discovery of the complete state. |
| Dinc et al., 2025 preprint v1 | Low-dimensional latent computation can coexist with high linear activity dimension and stable readouts under changing tuning | Theoretical/decoding framework, not a navigation developmental result or proof of increased intrinsic dimension |
| Kurtkaya et al., ICML 2025 | Slow-point structures and limit cycles support delayed responses; training constraints affect mechanism selection | Similar task-window trajectories can hide different longer-term dynamics; quantitative learning laws are task/model-specific |

Inspect episode endings, post-response losses and resets. Requiring output to return
to baseline can change the learned mechanism; this differs from observing an
unchanged circuit for longer. Precise primary versions are in the provenance ledger.

### 13.6 Candidate mechanisms and discriminating outcomes

| Candidate | Prospective signature | Alternative or falsifying result |
|---|---|---|
| Development preserves necessary history distinctions | Conditional state organization develops with retained-context decisions and predicts held-out behavior | Current-view/window models suffice, histories are uninformative, or sampling/measurement explains geometry |
| Learning establishes selective dynamical correction | Useful movement/history modes persist while matched nuisance perturbations recover | Generic gain suppression explains recovery, useful distinctions decay equally, or sensory input explains apparent correction |
| Transfer reuses a computation despite changed sensory embedding | Encoder/head adaptation preserves latent updating and its held-out predictions; cue-free probes constrain recalibration | Transition computation must be rebuilt or sensory matching alone explains transfer |

No universal increase/decrease of dimension or curvature is predicted. An intervention
identifies a mechanism in the model; animal causation requires corresponding evidence.

### 13.7 Shared biological/model measurement contract

Choose one phenomenon, such as sensory/self-motion recalibration or context
acquisition, before selecting an assay. Circular-track geometry and branching
history-dependent navigation are different benchmarks.

Apply declared observation/noise/subsampling transformations to model activity for
comparison with recordings. Calcium dynamics can introduce apparent smoothing and
memory. Specify population/area, tracked-cell selection, observed-neuron count,
occupancy, heading/speed, reward/licking and recent-history controls. Scaling observed
population size can change measured geometry without changing computation.

Use fixed prospective probes across learning checkpoints. Fit charts/readouts only
on fitting data, then test reconstruction, predictions and behavior on held-out data.
Calibrate curvature/derivative estimators on known geometries and noise. A supervised
position chart answers a position-linked question; it cannot discover extra history
dimensions by construction.

Models permit full-state intervention, input-clamped probes, weight freezing and
exact derivatives where valid. Biological recordings primarily provide partially
observed transition statistics; common inputs and unrecorded areas can mimic
recurrence. Cue conflict/darkness probes constrain models but do not isolate
transverse contraction alone. Existing-data comparison need not require new animal
acquisition; biological mechanism claims still need biological evidence.

No estimator, dataset or model was run for this framework. The exact contrast,
sampling, metric, observation model, calibration and failure rules must be closed
in a released protocol under section 9 before numerical analyses or experiments.

## 14. Sensory capacity, recurrent depth and behavioral objectives

Added 6 November 2026. Owner-directed design amendment, not an executed study.
The single 500-unit pRNN-derived core in section 4 remains a reference, not an
established sufficient architecture. Publication is set aside during this review.
The source checks and figure-version qualifications are recorded in the
[citation ledger](../Report/CITATION_PROVENANCE.md#sensory-capacity-depth-and-objectives-6-november-2026).

### 14.1 Environment and inference demands

The owner confirms that populated environments include both many objects/cues
and other moving animals/agents. Specify physical layout, object identities and
appearances, occlusion, resource dynamics, other-agent policies and accessible
social signals independently. Private goals, identities and internal states of
other agents are not supplied as observation labels by default. Scripted,
fixed-learned and concurrently adapting other agents define different worlds.
Changes in their policies can change the experience distribution.

The proposed target is selective retention and reuse under a declared family of
navigation/foraging/interaction demands. Sensory forecasting, identifying objects
across views, recalling a transient cue, learning relations and choosing actions
are separate requirements. Define which distinctions each task requires, when
evidence is available, and which changes must generalize before choosing capacity.
Exact finite-state observers remain calibration tools where applicable; a
continuous multi-agent reference must declare its approximations and privileges.

### 14.2 Capacity and depth are independent design variables

Specify modality-appropriate learned sensory processing and its fusion with
movement/internal-state signals. Rich visual encoding is a separate problem from
the symbolic sensory identities used in TEM/TEM-t. A framewise encoder isolates
perceptual processing from temporal memory; adding recurrent perception makes
its complete state part of the memory budget. Learned object slots or identity
binding are possible hypotheses, not implicit properties of any encoder.

Account separately for encoder parameters, trainable recurrent parameters,
online recurrent state, precision/noise, any fast associative storage and head
parameters. No neuron count or parameter count alone establishes sufficiency.
Distinguish these meanings of depth:

- sensory transformations within the current observation;
- stacked recurrent populations, with an explicit update order;
- multiple transformations inside one recurrent transition;
- repeated inference/rollout updates and their physical-time interpretation;
- the temporal gradient horizon used for parameter learning.

The existing `RNN2L` in `utils/Architectures.py` changes target and timing semantics;
it is not an otherwise matched stacked-depth comparison. Compare depth against
width under explicitly different state or parameter budgets, retaining the same
input/target/experience contract. Inspect every layer and specify which layers
the heads can access. Layer depth alone does not identify biological hierarchy
or a slow/fast timescale separation.

Normative principles constrain objectives, information and resources; they do
not select a unique layer count. Each imposed factorization, memory rule or
hierarchy needs a computational purpose and comparison. The TEM hierarchy is
not equivalent to simply stacking generic recurrent layers.

### 14.3 Candidate heads and learning signals

An engineering candidate combines an observation encoder, a replaceable recurrent
core and separate predictive/behavioral heads. Its head targets and gradient
paths must be closed before implementation:

| Head | Target and proposed learning signal | Representation gradient contract |
|---|---|---|
| Action-conditioned observation forecast | Future measured sensory outcomes; likelihood appropriate to ambiguity, noise and modality, with a declared command/horizon convention | Updates forecast head, encoder and core in predictive/joint modes |
| Actor | Actions improving declared external/internal-state-dependent returns; recurrent actor-critic from actual interaction is a candidate | Updates actor; encoder/core only in declared task/joint modes |
| Value | Returns or bootstrapped targets under the declared reward/discount/policy convention | Updates value head; encoder/core only when the mode permits |
| Reward/continuation prediction, if used | Observed rewards and genuine termination, with time-limit handling specified | Separate model-based-planning extension; not required merely to add heads |
| Diagnostic readouts | Analyst labels for location, object/context or need | Evaluation only; no gradient into the agent unless explicitly declared supervised training |

Current-input reconstruction may be a sensory-learning control; it does not by
itself test historical inference. Predicted learned features need an explicit
target/anti-collapse contract. A probabilistic sensory head does not establish
a calibrated posterior over location, context or another animal's intentions.

For the joint candidate, specify reductions, scales and coefficients of predictive,
actor, value and any resource losses, plus whether task signals reach each shared
layer. Prediction-only, task-only, stopped task gradients and frozen representation
are targeted controls from section 4, not a mandatory full factorial. Separate
physiological need dynamics, extrinsic reward, intrinsic reward and representation
loss. Rewarding raw surprise is not a default information-seeking objective.

A learned actor using recurrent state is not automatically a planner. If online
counterfactual rollouts are claimed, define the rollout policy, model inputs,
uncertainty, compute cost and how predictions affect action selection. A goal
change must be conveyed through an observable instruction or experience.

### 14.4 GPU execution and scientific access

Candidate engineering optimizations include independent-world/model batching,
fixed-shape compiled recurrent chunks, fewer host/device transfers and activation
checkpointing with matched recomputation/random-state semantics. Benchmark them
only under an approved execution protocol; no throughput or hardware-fit claim is
made here. Preserve per-model losses/clipping and all state/reset boundaries.
Different batch/update schedules, precision, normalization, sensory resolution or
credit horizons change numerical/learning conditions and must be reported.

Retain access to every recurrent layer, input history, sensory embedding, head,
fast-memory state and parameter checkpoint. Use bounded probe recording alongside
training rather than assuming every activation can be stored. GPU throughput,
physical experience, online memory, training storage and behavioral/neural fidelity
are distinct outcomes. These requirements select no final cell, depth, size,
modality set, loss coefficients or run allocation.

## 15. Initialization-dependent context updating: candidate problem

Added 7 November 2026. Status: a specified research question for bounded theoretical
and calibration work, not an established novelty claim, executable protocol or launch
authorization. This section narrows the initialization axis without replacing the
broader program. The [primary-source audit](../Report/CITATION_PROVENANCE.md#initialization-gap-methods-audit-7-november-2026)
records overlap and access limits.

### 15.1 Consequential question and novelty boundary

In an environment where permitted history identifies the current context, does initial
sensory–recurrent organization bias learning toward a particular incorrect interpretation
of that history? Can an initial circuit measurement and the statistics of experience
predict that error on held-out histories?

The scientific distinction is between unavailable information, information that a
fixed starting circuit already supports, and a context-updating computation acquired
through learning. The question matters if it explains which information a learner
systematically loses or misuses, rather than merely predicting learning speed.

Initialization-dependent acquired organization, input/output alignment, dynamical
scaffolds, curriculum effects, hidden-context discovery and frozen-core adaptation
all have direct precedents. Neither combining these ingredients nor applying them
to navigation establishes novelty. The proposed advance requires a quantitative,
prospective prediction of a specific learned inference error and a discriminating
native-output intervention beyond those accounts. If a published mechanism already
predicts the effect, narrow the contribution accordingly or stop this branch.

### 15.2 Minimal task and information contract

**Experimental grounding amendment, 8 November 2026.** The grammar below is an
artificial candidate, not a literal replication of an animal task. Before choosing
it, specify a published paradigm's cue/history, ambiguity interval, measured response,
reward feedback, learning schedule and available recordings. The
[source audit](../Report/CITATION_PROVENANCE.md#experimental-paradigm-grounding-8-november-2026)
identifies Sun et al.'s 2ACDC as an acquisition/expectation anchor and Grieves et al.'s
compartment discrimination as a spatial anchor. Neither establishes the model's
finite retention window in animals. In 2ACDC, reward collection alone cannot
distinguish cue use from licking both sites and stopping after reward; wrong-zone
licking is unpunished. Score appropriate pre-feedback anticipation and include that
alternative strategy. A W-maze alternation task instead supplies consequential
history-dependent choice, with self-paced delay and movement confounds. Select one
primary task/data contract rather than merging paradigms or launching all of them.
Any changed reward, penalty or choice requirement is a declared adaptation. A model's
initial matrix is not identified with animal development or measured early activity.

One artificial candidate is a finite controlled extension of the existing aliased-room setting. A transient
sensory cue supplies evidence about an initial binary context. Later visible boundary
events can preserve, exchange or reset context according to a fixed learned rule.
Use at least one order-sensitive combination: reset followed by exchange must differ
from exchange followed by reset. Intervening views are locally ambiguous.

Context here is an environmental/task mode, such as which sensory outcome a later
resource port delivers, not a supplied room label or a reset of the agent's position.
The full generator state contains physical pose and this mode. Crossing a designated
boundary changes the mode; the event's visible appearance identifies the boundary
type, not the resulting current mode. The preserve, exchange and reset rules act on
that mode. A later port produces the mode-dependent sensory forecast target. This
finite-state task definition must be implemented with legal physical trajectories;
the port/gate geometry and rendering remain protocol-release decisions.

At a scored forecast query, current contexts have different future sensory conditional
means within the trained horizon. This makes native squared-error prediction sensitive
to the distinction and prevents repetition of the earlier unidentifiable native assay.
Future commands are selected before the forecast and do not depend on subsequently
observed information. Counterfactual histories share current input and permitted future
side information, while differing in history in a way that changes the correct forecast.

The learner receives rendered observations and the declared movement channels, not
true context, update-operation labels, observer beliefs, route identifiers or a
privileged goal vector. Visible event appearances are intentional evidence; their
mapping to context transitions must be learned from experience. Audit heading,
resets, collision feedback, rewards, padding and event timing for unintended clues.

This is initially a cued context-updating assay with forced legal trajectories. It is
not autonomous exploration, spontaneous discovery of unsignaled latent causes, or a
complete model of animal navigation. A later unsignaled task would require a separate
inference specification and comparison with latent-discovery models.

### 15.3 Competing computations and known-answer cases

Design diagnostic histories that separate the following predictions before training:

| Candidate computation | Diagnostic error or correct prediction |
|---|---|
| Current-input or short-window rule | Fails after identifying evidence leaves its input window |
| Memory of entry context without updating | Correct on retention trials; predicts the original context after a valid change |
| Last-event rule without retained context | Fails when the same last event has different meanings given preceding context |
| Route or elapsed-time rule | Fails on counterbalanced routes/times with differing context histories |
| Correct context updating | Composes familiar events in held-out orders using the permitted evidence |

An exact finite-state observer with known generator parameters supplies the
full-history Bayes reference, not a learning-matched competitor. It must use the
same realized sensory/movement history, including omissions and forecast side
information. Calibrate the assay on explicit correct-updater, entry-memory,
last-event and memoryless references. Add an indistinguishable-history negative
case where even the observer cannot identify context. These calibrations remain
unimplemented; a task diagram alone does not establish identifiability.
The full-history Bayes reference does not establish an optimum for the network's
memory capacity, learning rule or training budget. No optimal-compression claim
follows from an excess-risk comparison without a separately matched resource constraint.

### 15.4 Intervention, experience and population

The initial scientific treatment is sensory–recurrent alignment. Compare a
functionally characterized recurrent component with recurrent-coordinate permutations
that preserve its eigenvalues, singular values and norm while input/output weights
remain fixed. This changes coupling to the sensory/readout directions; it does not
isolate recurrence independently of alignment. Do not choose a component merely for
its rank. First establish its intended driven function in the actual normalized cell.

A complete relabeling of all neuron-specific parameters, state and noise must preserve
the function as an engineering control. An arbitrary orthogonal rotation need not
preserve a componentwise nonlinear network and is not an equivalent control.

Cross the initial treatment with retention-first versus updating-first experience.
Use the same multiset of intact legal episodes, total exposure and optimization
opportunities in different block orders, followed by a common mixed-training phase.
Keep the objective, architecture, numerical precision, optimizer treatment, resets
and saved noise conventions fixed. Do not shuffle frames into invalid trajectories.
The existing one-history permutation proposal cannot identify this interaction.

The population is independently drawn starting circuits, experience banks and world
families from frozen generators. Paired permutations, forks, checkpoints and individual
probe histories remain nested repeated measurements. The earlier short local pilot
does not provide independent replication across layouts or establish a persistent
initialization effect. A prior learned circuit is a separate treatment from an
untrained recurrent initialization; its prior exposure must be counted.
Use the same optimizer algorithm and reset schedule, but do not assume that its
learned moments will match after different experience orders. An initialization
effect can be mediated by optimization. Excluding a simple speed explanation does
not establish independence from the learning rule; any stronger mechanism must be
tested under its stated optimizer and temporal-credit conditions.

### 15.5 Estimand, readouts and selection

The primary outcome is native held-out forecast excess risk relative to the same-process
full-history Bayes reference. The primary causal estimand is the difference between
initializer risk contrasts under the two experience orders, at a budget fixed before
confirmation. Average world families according to a declared target distribution.
Keep every assigned training run in this estimate, including failures.

Do not select networks or checkpoints because final familiar competence matches.
Competence is affected by initialization; such selection can bias the comparison.
Report fixed-exposure learning curves and censored acquisition times. An arm-level
competence-equivalence gate, with a predeclared useful margin and all runs retained,
can qualify a functional interpretation. Failure of that gate leaves acquisition
speed or optimization as live explanations.

Report entry-context and current-context error signatures on predeclared diagnostic
histories. Initial coding, spatial geometry, dimension, readout accessibility and
finite-time propagation are explanatory measurements, not replacements for native
performance. Fit all measurement choices on development data; confirmation uses fresh
circuits, worlds and physical histories.
Score all frozen forecast queries. Any inferable/ambiguous stratification is defined
by the observer before outcomes, not by learner accuracy. Report continuous agreement
with the candidate rules; preserve mixed or unclassified failures rather than forcing
every network into an explanatory category.

Use the same core frozen from initialization with a trained prediction head to test
inherited computation. Compare reactive/window predictors and the fully trained
reference with matched training access. Relevant published baselines include an
applicable sequence-state model and a latent-inference model where task semantics
permit; faithful adaptation, tuning opportunities, internal memory and test-time
update costs must be disclosed before model comparisons support a claim.

The original Levenstein controls do not substitute for a tuned alternative recurrent
family, and our earlier unconverged GRU/LSTM runs do not supply one. Test the decisive
contrast in a faithful rate-cell reference and at least one independently tuned gated
recurrent baseline. The frozen-core/trained-head reference above tests inherited memory.
Share observations, movement/forecast side information, legal histories and held-out
queries. Allocate and disclose comparable development opportunities; copying one
cell's learning rate or using equal hidden width does not establish fairness. Report
state size, parameter count, data exposure, effective updates, convergence, and training
and inference costs separately. Preserve failed configurations and tuning denominators.

Keep forward memory, future target horizon, and temporal gradient truncation separately
specified. A gradient-detached continuation retains forward state; a reset removes it.
Vary the critical objective or credit-assignment factor within a cell before assigning
its effect to cell identity. Do not bundle next-step versus multi-step targets with
unequal future movement information. These requirements define a staged discriminating
comparison, not an architecture sweep or a new launch. If a tuned alternative explains
the failure, narrow the finding to the tested cell/learning conditions. Better baselines
repair identification; they do not by themselves establish novelty.

### 15.6 Meaning of reuse and mechanistic evidence

The first reuse test is frozen-parameter forecasting on held-out combinations of
familiar events, routes and delays. Hold event counts and delay ranges within trained
support for the initial composition test; longer delays are a separate extrapolation
assay. New sensory appearances with adapter training are a separate adaptation test,
not zero-shot composition or a novel assay by themselves.

Use whole recurrent states produced by valid paired histories as intervention donors.
Histories with identical current inputs but different current context test native
history use; same-context donor shams control generic state replacement. Further
contrast histories sharing current context but differing in entry context. The exact
observer must establish which other forecast-relevant quantities are matched.

Such substitutions can distinguish effects consistent with current-context versus
entry-context use. They do not by themselves identify a unique neural subspace or
prove mediation through the original weight component. Subtracting an initial matrix
component from trained recurrence is not a validated scaffold test: the decomposition
may lose its functional meaning and ablation can cause general damage. Any acquisition-
versus-runtime weight intervention needs a separately validated selective manipulation.

### 15.7 Scientific decision and release requirements

Proceed beyond bounded development only if the theory predicts the content or boundary
of the initialization-by-experience error, not merely another initializer ranking,
and the closest published mechanisms do not already explain that prediction. Where
claimed, derive a condition that removes or reverses the advantage before testing it.

Narrow or stop if the frozen starting circuit already explains performance, the effect
is fully explained by initial sensory access, differences disappear under prespecified
common training, only learning speed changes, or the native intervention has no
content-specific consequence. Geometry differences alone do not establish the advance.
A null is informative if it removes one of these candidate explanations.

Before a scientific protocol is executable, close: the exact world/event generator
and probe pairs; initial component and manipulation; source-pinned cell/optimizer and
credit horizon; signed or quantitatively bounded mechanistic prediction; meaningful
risk/equivalence margins; fixed budgets and stop rules; replication based on development
variance; baseline adaptation; and complete methods access for the closest unresolved
papers. The published Dinc abstract is verified but full methods remain inaccessible
in this audit. No statistical power, convergence budget or successful mechanism is
asserted without those checks. Specialist novelty review has not been obtained.

Biological interpretation needs a corresponding observable learning error and a
held-out animal/human prediction or comparison. Otherwise the outcome concerns an
artificial learner. No new training, numerical analysis or allocation accompanies
this specification.

## 16. Fast and slow recurrence at matched context retention

**Design for discussion, 1 December 2026.** This is a proposed comparison. Runtime, statistical margins and confirmation size are provisional until the development phase. No training evidence or launch authorization is recorded here.

### 16.1 Question and strongest alternative

Can explicit slow recurrence preserve the history that identifies a context while keeping a fixed goal readout usable in a matched unlabelled region? The strongest explanation to beat is that one recurrent state can acquire equivalent memory after tuning its leak and allowing gradients to reach the cue. The input to the current cell can already drive multiple effective timescales. A nominal leak, a raw recurrent eigenvalue, and one late decoding time are inadequate matches. Clockwork RNNs and hierarchical multiscale recurrent networks already implement distinct update rates. The proposed contribution is a controlled and causal dissociation between retaining context and reusing a spatial code. See [Koutník et al.](https://proceedings.mlr.press/v32/koutnik14.html) and [Chung et al.](https://arxiv.org/abs/1609.01704).

### 16.2 Same task for memory and transfer

Use twins from the existing compartment renderer with a known correspondence across interiors. Paired legal paths start with sides distinguished by a landmark or junction observation. Align position, heading, commands, and pixels throughout the ambiguous interior suffix. A later view that is predictable from the earlier history but differs across compartments gives the sensory objective a reason to preserve context. Measure prediction before supplying that view. Pick identical-location and identical-input probes at 4, 8, 16 and 32 steps since the cue. Use fresh held-out paths and textures. Include an ambiguous-from-start control, an intact identifying cue, and a cue-identity shuffle. Use exact input equality, legal movement and the known-history observer as instrument checks. If the native sensory task does not distinguish the paired outcomes at the forecast query, revise the task on development worlds first.

Fit the same prespecified linear goal readout to labels from one compartment only. Calibrate on independent source points and paths using the existing matched-source procedure. Hold the readout fixed and score disjoint shared goal fields in the other compartment on a fourth path bank. Do not supply coordinates, context or correspondences to the recurrent networks or fit target labels. The scorer uses the known correspondence to define shared goals. Use context-dependent forecast performance in the same held-out trajectories to guard against a model that transfers only by collapsing context.

### 16.3 Comparison and matching

Use the same compact predictor inputs, data, optimizer, output dimensions and sensory losses. Share action and start tapes across arms, balance update and tuning budgets, and use a common backpropagation window spanning cue and forecast. Keep the standard 128-unit cell as the reference. Tune a fully connected 128-unit recurrence with a global leak on development seeds. Include a fully connected variant with heterogeneous per-unit leaks so different rates alone receive a competitive control. The proposed 96/32 fast–slow model has a fixed slow update fraction, with both heads reading its concatenated state. Compare with and without previous-slow-to-fast feedback. Record parameter counts and step costs. A parameter-matched sensitivity should test any gain that survives the equal-width comparison.

Select the longer-memory comparison by held-development context retention and sensory fit, with target goal outcomes blinded. Match initial cue strength as well as absolute held-out retention at all tested delays, using the same preselected balanced probe on independent episodes. Also compare the native context-dependent forecast on the held-out query and the separate visual/cue errors. Candidate equivalence margin is five percentage points in balanced accuracy per lag, with simultaneous uncertainty over independent seeds. Large enough variance or insufficient overlap blocks the architecture-specific comparison. Do not use a longer half-life or a nonsignificant difference as evidence of equivalence. If the longer-memory models do not reach the retention match in the allowed search, report the observed trade-off and leave the longer-memory explanation open.

### 16.4 Primary effect, causal test and decision

At retained-context and held-out source-fit match, compare paired target NMSE and goal shape. A candidate useful advantage is a reduction of .05 normalized error units against the retention-matched single state. A separate noninferiority bound of +.02 NMSE versus the current cell tests whether retaining context carries a transfer cost. Treat parent lineages as the independent unit. Fix practical margins, denominator, exclusion rules, checkpoint selection and confirmation count from development repeatability and the magnitude of interest before unsealing confirmation. Keep target error blinded during matching and preserve all failed matches. If there is no advantage against the longer-memory control, do not attribute performance to a split state.

On the same probes, exchange slow states between two real histories with matched current views, headings and commands, freeze the fast state and heads at the intervention, and replay the identical suffix. Compare changes in the native context-dependent prediction, in shared goal predictions, and later in fast state with and without the feedback link. Use within-context and norm-matched shams, and a source-bank-fitted context direction in the single-state model for an analogous edit. Check the joint fast–slow pair lies in the measured support or restrict the interpretation accordingly. A context-specific effect with stable shared goal transfer supports selective use. A broadly disruptive edit does not. Confirm with fresh lineages before elevating the result.

### 16.5 Vast.ai development setup and storage

One interruptible RTX 3090 with 24 GiB VRAM, 35 GiB container disk, and a 50 GiB local volume on the same host. The checked marketplace pair was GPU offer 61218404 and volume offer 61218407, machine 157690. Minimum GPU bid was about $0.127 per hour. At a proposed $0.13 bid, estimated container storage is $0.0052 per hour and 50 GiB volume storage is $0.0074 per hour. The 2-hour development cap covers throughput and feasibility, not the confirmation campaign. Estimated cost is about $0.30 for the cap and up to 5 GB of metered transfer, or $0.47 if the volume stays allocated for 24 hours total. Volume-only cost for 24 hours is about $0.18. Recheck availability and rates before any commitment. Explicit approval is required for paid allocation and every GPU launch.

Use the volume for resumable checkpoints, configs, tape keys, and per-seed results. Save checkpoints atomically and stream summaries and sampled activations by seed. For example, a chunk of 64 trajectories by 96 steps by 128 units is about 3.15 MB in float32 before autograd or other buffers. Record the actual peak memory and throughput before scheduling confirmation. Verify a checksum copy to the project storage hub before releasing the rental. The volume is host-bound and bills while allocated. See [Vast.ai storage types](https://docs.vast.ai/guides/instances/storage/types) and [Vast.ai volume management](https://docs.vast.ai/guides/instances/storage/volumes).

### 16.6 Prepared implementation and review entry points

The prospective code is in [fast_slow_retention](../analysis/fast_slow_retention/experiment.py). It uses the existing deterministic translated-compartment renderer and normalized compact RNN cell. It selects a legal matched entry after one informative frame, keeps both histories paired, and requires a later different view before scoring the native prediction. Two independently seeded, translation-tied wall textures are reserved for development and confirmation. Checks compare the sustained cue history with an identical-input control and an exchanged cue. The first comparison uses only next-view prediction. The cue and reveal are pixels from the renderer. No context labels enter training. Parameter matching remains a follow-up sensitivity.

From the repository root, the module is `python -m project5_symmetry.analysis.fast_slow_retention.experiment --out RUN_DIRECTORY`. These are prepared commands for a separately approved run. The output directory must be a durable mounted run location for GPU jobs. The `check` entry point audits legal paths, observation equality, known forecast and calibration cases, and equivalence calculations without training a recurrent model. See section 16.7 for the executed checks.

1. Run `check` first. Use `train --phase development` and `assess --phase development` for a development run. A pilot can restrict `--arms` and `--seeds`, with identical settings for both commands. The default grid contains thirteen arms and four lineages. The two-hour feasibility quote in section 16.5 does not estimate the full grid.
2. Freeze explicit practical margins and fresh confirmation seeds with `freeze --confirm-seeds ... --reveal-margin ... --view-margin ...`. The default proposed balanced-retention margin is .05 per lag. The code requires the development grid, selects the split and closest longer-memory controls from memory and sensory results alone, and freezes the feedback variant at the selected split leak. Record the frozen version in the experiment ledger before beginning confirmation.
3. Use `train --phase confirmation` then `assess --phase confirmation`. Confirmation uses the locked settings and seed lists. Checkpoint and tape hashes accompany each model.
4. Run `match` before `transfer`. Match tests positive late context retention, the retention curve and native forecast/sensory equivalence against both single-state controls, and source-only calibrated goal error on a held-out bank. The default source limits are .75 maximum normalized error and .08 maximum paired gap. Failed matches stay in the output. Primary target-goal scores are generated only after both gates pass. The optional feedback arm is matched separately against the split without feedback, so it cannot block the primary comparison. The command `intervene` then prepares per-pair slow-state or context-direction edits and controls using the frozen source heads. The saved support distances show whether the edited states are far from the independent same-cell and same-heading bank.

Preparation status. The renderer and synthetic instrument checks passed. The experiment stages remain unrun.

### 16.7 Renderer and known-answer check results

Completed 1 December 2026. The configured CPU analysis host timed out and its configured cloud project was unavailable. The bounded software check used the local CPU with thread limits and temporary output. The clean re-run took 7.21 seconds.

- **Renderer.** All 36 canonical cells passed in each of the plain, development-texture and confirmation-texture scenes. The intact, ambiguous and exchanged-cue conditions gave 324 paired cases. Legal actions, exact equality after the first frame, unchanged later targets across controls and distinct reveal frames passed. The held-out forecast indices were 34–44 steps after the cue frame, beyond the last retention probe at 32.
- **Retention.** The planted room feature gave perfect decoding at all five delays and chance for identical inputs. Removing it only at the last delay reduced that probe to chance. The equivalence decision accepted identical curves and rejected a mismatch confined to the last delay.
- **Source fit.** The analytical gain fixture matched predictors at .040 normalized source error, with gains .80 and 1.00. A planted held-out source mismatch failed the gate. The shared target fixture scored about .000045 normalized error and its reversed copy scored about 3.993. These are synthetic checks of the procedure.

The first attempt reached the pass printout, with matrix multiplication warnings and a nonzero exit from the macOS timing wrapper because its kernel query was denied. Equivalent explicit contractions replaced the warned matrix products. The final command used `/usr/bin/time -p` and promoted runtime warnings to errors. It exited zero. No recurrent training, model evaluation, target-goal scoring on trained checkpoints, or Vast launch was run.

### 16.8 Prepared one-seed Vast development pilot

Prepared 1 December 2026. [Pilot runner](../analysis/fast_slow_retention/pilot.sh) fixes one development seed (16311), the standard RNN and the uniform-leak, heterogeneous-leak and fast–slow arms at the one proposed leak setting (0.25). It uses 120 updates per arm, 16 path pairs per batch and eight evaluation repeats. Checkpoints are written every 30 updates. The runner allows 75 minutes for the known-answer checks, training and development assessment within a two-hour rental window. The GPU allocator is capped at 2 GiB of measured allocation. One float32 state stack at the chosen training batch size takes 1.5 MiB before autograd. The runner requires an actual volume mount, serializes writers and produces a checksum list for completed outputs. The experiment is a feasibility pilot for throughput and the behavior of the controls. It does not freeze an architecture, evaluate target goals or perform confirmation. Use a separate run name and budget for the full sweep.

The runner expects the CUDA PyTorch 2.6.0 image and the checked CPU environment's package versions from [pilot requirements](../analysis/fast_slow_retention/pilot-requirements.txt). In the approved rental, install those requirements in that image, extract the audited source bundle and invoke the runner with the mount path and a run name. Archive artifacts by checksum to the project storage hub before releasing storage. The owner reported that the CPU storage hub is down and designated Vast volume 63397895 as the pilot archive. An end-to-end export check is still pending. Only Bash syntax and packaging were checked in preparation. No GPU or pilot was started.

Live Vast snapshot on 1 December 2026 at approximately 04:02 IST. Existing volume 63397895 is 50 GB and unattached, at USD 0.0074074 per hour on host 157690. Its GPU offers are currently marked unrentable. Local volumes cannot attach across hosts. The other usable quote was one interruptible RTX 3090 on host 25791, GPU offer 30007241 and 50 GB volume offer 30007250. Minimum bid USD 0.1067 per GPU-hour and proposed cap USD 0.11. Container disk (35 GiB) quoted USD 0.02139 per hour, candidate volume USD 0.01667 per hour. The two-hour estimate is USD 0.42 including five GB of metered transfer at the higher direction rate, with the existing volume's independent billing excluded. Allocation of another volume and the GPU launch require explicit approval. Recheck offer, price and backup access before launch.

At 04:34 IST, the approved alternate GPU offer 30007241 was unavailable. The Vast account held volume 63397895 and had no instances, so no byte transfer was verified. Vast supports copying across hosts between an instance and a volume or between two volumes. For the replacement pilot, stage checkpoints on the rental host and use a round-trip checksum through volume 63397895 before training. Verify the completed run against its manifest after export. The replacement quote was one interruptible RTX 3090, GPU offer 63364207 at a proposed USD 0.16 per GPU-hour cap and staging volume offer 63364208 at USD 0.01389 per hour for 50 GB. Two hours, including container disk and up to 5 GB of transfer, are about USD 0.40 in new charges. The existing archive volume is billed separately. A replacement rental and a change to the prelaunch transfer gate await approval. No new storage was allocated and no training started.

The owner approved the USD 0.40 replacement and a checksum gate before training. Vast started RTX 3090 instance 63403890 with staging volume 63403889. The mounted staging volume wrote an 8,192-byte random sentinel. At the USD 0.16 per GPU-hour bid the instance stopped during preflight. The live minimum subsequently exceeded the cap. Source upload and training never started. Vast accepted a staging-to-archive copy, followed by an archive-to-stopped-container copy. The returned sentinel matched both its manifest and the original SHA-256 `16250303fc37c7ffcbcefd378372835bb64979ffbe6b79f7c5a13de4f07685bf`. The verified archive probe is under `fast_slow_dev_63403890_transfer_probe/` on volume 63397895. The temporary instance and staging volume were stopped or idle at the pending cleanup check. Automatic approval review blocked their release until explicit deletion approval. At 04:39 IST an on-demand RTX 3090 was offered on the archive's own host at USD 0.346667 per GPU-hour plus USD 0.005185 per hour for 35 GB of container storage. An hour including up to 5 GB of transfer would cost about USD 0.37, excluding the archive volume's existing recurring charge. This offer would mount volume 63397895 directly. A new launch requires approval.

The owner approved cleanup and the direct on-demand retry. Vast no longer lists instance 63403890 or staging volume 63403889, and still lists the original 50 GB archive volume 63397895. The offer was available when first rechecked, but the rental request did not create an instance. A subsequent unfiltered query showed the same offer marked unrentable. The archive still has the verified probe from the prior attempt. A direct-mount preflight and one-hour outer deadline were prepared and passed Bash syntax validation only. No new charge or training was verified.

The owner approved fixed-price RTX 3060 offer 55013160. At the prelaunch recheck it was gone while staging offer 55013164 remained. The account still listed no rentals and only the retained archive volume 63397895. No training or source upload was attempted. The recovery is one fixed-price rental with a temporary stage, a fresh byte and checksum round trip through the original archive before training, and a full manifest verification from the archive before releasing the temporary resources. Source bundle SHA-256 and staged runner Bash syntax passed locally. No remote execution has validated the staged runner. Quote and obtain explicit approval for the replacement before launch.

### 16.9 Executed one-seed Vast development pilot

Completed 1 December 2026 on an on-demand RTX 3060 (Vast instance 63412544 on host 153905). The live quote was USD 0.066667 per GPU-hour and USD 0.18435 for the two-hour budget, including staging and transfer. The temporary rental lasted about 11 minutes. Source, logs, final checkpoints, retention report and manifests are under `fast_slow_dev_63412544/` on the retained 50 GB Vast volume 63397895. The transfer-control file is under `fast_slow_dev_63412544_transfer_probe/`. A fresh 8 KB probe was sent from staging to the archive and returned to a distinct staging directory. SHA-256 and byte equality passed before source upload or training. The completed run was exported and read back, and every manifest entry passed. Vast confirmed that rental 63412544 and staging volume 63412543 were released and the original archive remained.

The renderer and known-answer cases passed. Each scene covered 36 paired paths and three cue conditions with reveal queries at steps 34–44. The retention probe recovered the planted signal, scored 0.5 under ambiguity, and fell to 0.5 at the erased final lag. Planted matched source NMSE was 0.04 in both arms, and the planted source and late-lag mismatches were rejected. Archive reconstruction found four final checkpoints at 120 updates on seed 16311, identical training and probe tapes across arms, distinct probe-fit and assessment tapes, 0.5 ambiguity accuracy at every lag, and swapped-cue scores equal to intact scores after label reversal.

| Arm | Room probe accuracy at lags 0, 4, 8, 16, 32 | Held-out view MSE | Paired reveal contrast |
|---|---|---:|---:|
| Current RNN | 1.0000, 1.0000, 0.5000, 0.5000, 0.5000 | 0.05480 | 1.94e-07 |
| Uniform leak | 1.0000, 1.0000, 0.5104, 0.5000, 0.5000 | 0.06214 | -6.7e-06 |
| Heterogeneous leak | 1.0000, 1.0000, 1.0000, 1.0000, 1.0000 | 0.05492 | -3.17e-07 |
| Fast–slow split | 1.0000, 1.0000, 0.5000, 0.5000, 0.5000 | 0.05529 | 1.85e-07 |

Training took 91.6 seconds, and development assessment took 20.6 seconds. Peak measured PyTorch allocation was 36.90 MiB. The heterogeneous-leak control retained decodable room identity through the longest lag. All four models had near-zero paired reveal contrast, so this early checkpoint does not show that any model used retained identity to predict the correct future view. The fast–slow arm did not preserve late-lag decodability in this seed. This pilot establishes feasibility and exposes a dissociation between decoding and forecast use in one development run. It did not match learned models on source-goal fit or evaluate target-goal transfer. The full sweep and confirmation remain on hold.

### 16.10 Prepared saved-checkpoint cue diagnostic

The next question is whether the decodable step-32 cue has causal leverage over held-out sensory predictions, and why its average reveal contrast was nearly zero at 120 updates. The leading alternatives are decay between the probe and the reveal, an intact but weak state difference, low sensitivity of the native linear head in the cue direction, wrong orientation of the predicted pixel difference, and cancellation across individual paths. A surviving effect on training textures alone would instead implicate texture generalization. Compare the same seed-matched initialized networks to test whether any of the effect already exists before learning. The readout test is related to the output-null analysis of [Kaufman et al.](https://www.nature.com/articles/nn.3643). The present head has 147 outputs for 128 state coordinates, so low gain should not be described as an exact null space without checking rank.

Use the four verified checkpoints from `fast_slow_dev_63412544/` without training. The unit is one training seed. Within each arm, score 288 paired assessment paths at each of the two textures, with the same route tapes in both. The native linear head gives the direction and magnitude of the sensory response to the exact state difference. Exchanging the entire paired state at step 32 and replaying the identical suffix should exchange the reveal forecasts. Record per-pair state norm, survival ratio, relative head gain, output-to-target amplitude ratio, signed cosine, absolute and signed contrast, and the swap-induced MSE change. Use float32 and float64 inference at 120 updates to diagnose small differences. Initialization is scored in float64. This exploratory audit uses development data and the training texture, with no confirmation selection, source-goal fit, or target labels.

[pilot_cue_diagnostic.py](../analysis/fast_slow_retention/pilot_cue_diagnostic.py), SHA-256 `0fc221ff51d1598fa26dc28e25f750200fd74859bb1b2dbd8c981ceec388fd58`, passed Python compilation and the small NumPy fixtures for correct, opposite, orthogonal, extinguished, weak, attenuated, and cancellation cases. Those sub-second software checks ran locally without pilot data. The saved-checkpoint inference and the explicit swap have yet to run. A separate approved rental is required. The full sweep remains on hold.
