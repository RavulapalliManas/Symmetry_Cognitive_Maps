# Predictive maps under symmetry: research program

## Proposed scope for review, 2 December 2026

**Project question.** When does sensory learning let a recurrent map share
structure across repeated places while preserving the distinctions needed for
navigation? The proposed scope has two open questions.

**Prerequisite.** For each comparison, specify which symmetry-related states can
be distinguished from the complete history available before the decision. The
existing symmetry result supplies the impossibility bound when those histories
have identical distributions and the prior is balanced. Recheck the bound when
sensors, movement inputs, policy, reward timing or reset rules change. Use
informative histories to test what learning adds. See the
[interpretation amendment](#interpretation-amendment-31-october-2026).

1. **Does sensory prediction change which spatial rules generalize across repeated
   regions?** This is the representation-geometry question in the current
   manuscript. Hold sensory inputs and training experience fixed. Vary the
   prediction target and compare transfer of a frozen readout at matched source
   fit. The archived odor intervention in ledger §163 changed relative transfer
   under the visual and odor rules. The stronger learned, forecast-specific
   advantage is open. Ledger §164 supplies the bounded answer criterion on fresh
   lineages against current-odor reconstruction and a same-input reservoir.
   Use its registered result to determine how far the claim goes, then close
   this contrast.

2. **At fixed reward, can the learned map support the right action after a
   policy switch before the map receives new experience?** Use one pair of
   repeated rooms, one informative earlier cue and one decision. Establish which
   first action yields higher expected return from each matched history under
   each specified continuation policy. Compare a matched readout of the frozen
   map with a current-input control and an observer given the permitted history.
   If the observer can distinguish the choices and the frozen map falls short,
   the discriminating follow-up is whether experience under the new policy
   closes the gap on the same held-out histories. Match cue exposure to test
   the alternative that the new policy simply encountered more evidence.
   Seqarena establishes a role for sampled experience in map acquisition.
   The earlier active-checking arms failed their competence gate, so action
   use after a switch remains open.

The [handoff](../HANDOFF.md) and [experiment ledger](../../EXPERIMENT_LEDGER.md)
hold the evidence and run status. The [navigation design](NAVIGATION_STUDY_DESIGN.md)
holds the existing information and decision contracts. Treat synthetic spatial
fields as readout probes. For the decision task, specify the goal, delivered
reward, and policy whose expected return defines value.

Select new analyses by which of the two answers they can change and what result
would change it. Initialization, architecture, scale, richer environments,
intrinsic motivation, and animal comparisons remain available for specific
explanations or future questions. Defer their standalone comparisons during this
scope. The older sections record the broader program.

## Active study: representation development through experience, 1 November 2026

**Current status: theory and study rationale under review, 3 November 2026.**
The current priority is how generalization is shaped by constraint-driven development
in navigation. The owner prioritizes representation compression/expansion and
reorganization, joint development of representations and self-generated experience,
and coexistence of behavioral robustness with neural flexibility. The initialization
reviews below remain relevant background. The 20-run first batch and 130-run proposal
remain an unexecuted design record, not a current recommendation to launch or implement.
No replacement allocation is selected.

**Owner clarification, 8 November 2026.** Ground the question in an experimental
paradigm as well as computational neuroscience. Specify the animal's permitted
evidence, acquired behavior and measurement before selecting a model campaign.
The [experimental-paradigm audit](../Report/CITATION_PROVENANCE.md#experimental-paradigm-grounding-8-november-2026)
compares compartment discrimination with cue–delay–response learning and W-maze
alternation. These supply different constraints, not interchangeable demonstrations
of a finite forgetting horizon. A task/data-feasibility contract is the next bounded
milestone; no final paradigm, architecture, run allocation or animal mechanism is selected.

**Owner clarification, 7 November 2026.** Initialization remains an active research
axis to develop, not a discarded idea or merely background for another proposed
study. The owner requires sufficient thinking, theoretical development and empirical
work to establish a consequential contribution, with research quality taking priority
over speed, experiment count and journal expectations. The recent publication-readiness
discussion does not select the relevance-switch or correction-source proposal over
initialization. Other program axes remain open.

The broad claim that initialization affects learned geometry or learning speed already
has direct precedents. The [recent initialization review](../Report/CITATION_PROVENANCE.md#recent-initialization-representation-and-memory-papers-1-november-2026)
includes Krause and Mante's task-organization preprint, Dinc and colleagues' rank/strength
comparison, and Pachitariu and colleagues' critical-initialization study. Their existence
does not settle how a characterized starting circuit interacts with sensorimotor
experience to acquire and reuse a specified navigation computation. Neither sparse
search results nor moving a published effect into navigation establishes novelty.

A candidate question is whether initial connectivity changes which reusable computation
learning acquires, beyond a pre-existing representation, sensory-input alignment or
finite-budget optimization advantage. The final computation need not exist initially.
Before selecting a campaign, specify the competing mechanisms and a prediction that
distinguishes them across held-out experience distributions. Measure initial function,
learning trajectories and later behavior separately. Manipulating a proposed initial
component before versus after acquisition could distinguish a learning scaffold from
a continuing computational dependency, but requires matched interventions and remains
a design candidate. Loss of general performance would not identify that mechanism.

Use the existing initialization protocols, results register and literature ledger.
Preserve the short-training and probe-distribution limitations of the executed pilot;
it does not establish a best initialization or a learning mechanism. Apply the global
research standard to measurement calibration, independent evidence reconstruction,
falsification and fresh confirmation across independently trained histories. This
clarification does not revive an earlier run allocation or authorize new compute.

**Methods-based gap assessment, 7 November 2026.** The
[new primary-source audit](../Report/CITATION_PROVENANCE.md#initialization-gap-methods-audit-7-november-2026)
finds direct precedents for acquired functional organization, alignment, dynamical
scaffolding, context discovery and frozen-core transfer. The broad gap discussed
above is therefore not established as novel. The
[candidate problem specification](NAVIGATION_STUDY_DESIGN.md#15-initialization-dependent-context-updating-candidate-problem)
asks whether initialization and experience predict a particular incorrect
context-updating computation despite informative histories. It specifies a bounded
calibration task, full failure denominators, native outcomes and explicit stop rules.
Initial component subtraction and selecting only equally competent endpoints are
not accepted causal tests. Proceed only with theory/source closure and calibration
preparation until the stated scientific release requirements are met; this does
not authorize executing calibration or a scientific campaign.

**Owner clarification, 6 November 2026.** Publication is set aside while the
scientific foundations are reconsidered. Symmetry is a controlled instrument for
studying acquisition and reuse of cognitive computations, rather than the required
endpoint of every study. The intended environments contain both many objects and
sensory cues and other moving animals/agents. Co-design perception, memory,
recurrent depth, behavioral objectives and GPU implementation around explicit
inference and reuse demands. The earlier 500-unit single-core proposal remains a
reference; its adequacy for this richer setting is not established. Review the
Behrens cognitive-map perspectives and TEM/TEM-t with their sensory, memory and
training assumptions intact. The [capacity, depth and objective amendment](NAVIGATION_STUDY_DESIGN.md#14-sensory-capacity-recurrent-depth-and-behavioral-objectives)
records the current questions and candidate training contract. These remain design
choices, not a selected final architecture, validated animal simulation or launch
authorization.

**Current theoretical question.** How do starting circuits, learning mechanisms and
experienced sensorimotor structure determine which distinctions an agent preserves,
which transformations it can reuse, and how those choices support generalization?
Navigation is the preferred setting, including comparison with available animal
activity and behavioral data. Define each generalization test by what changes and
what remains shared; new appearances, goals, transitions and observation uncertainty
are different tests. Treat selective stabilization and reusable computations as
candidate mechanisms, not established results. Lower dimensionality is not a
universal developmental endpoint. Distinguish a representation that is sufficient
for familiar behavior from one that supports specified held-out situations. This
direction does not select a mandatory architecture or claim a novel general theory.

**Design requirement, 4 November 2026.** The owner requires an end-to-end design
before new experiments or numerical analyses, including mechanisms, architecture,
environment/task construction, tools, continuous and discrete action spaces,
training, held-out generalization, robustness and failure interpretation.
The maintained [navigation study design](NAVIGATION_STUDY_DESIGN.md) specifies
these contracts and open release decisions. Compare action interfaces within a
common physical world; spatial discretization is a separate factor. A draft design
is not an executable protocol, and no new run allocation is selected here.

The [component dictionary and literature comparison](NAVIGATION_STUDY_DESIGN.md#11-component-definitions-and-literature-comparison)
defines the world, control, information, encoder, recurrence, initialization,
heads, objectives, learning and experience separately. Its measurement contracts
distinguish neural correspondence, different robustness claims and different
scaling resources. Compare these contracts across papers before interpreting
architecture-level performance differences. This remains design/literature work.

**Environment reuse clarification, 4 November 2026.** Consider reusable components
from RatInABox and the OpenAI Gym lineage; the owner clarified that OpenAI Gym was
the intended reference. Audit every imported component's physical, sensory,
behavioral and representational assumptions. The
[environment reuse review](NAVIGATION_STUDY_DESIGN.md#12-environment-reuse-and-paper-derived-scientific-lenses)
uses primary work associated with Levenstein, Dileep George, Surya Ganguli and
UCSB geometry/dynamics to formulate competing explanations, without attributing
unexpressed views to those researchers or selecting a mandatory toolkit.

**Geometry, dynamics and biology emphasis, 4 November 2026.** The owner selects
intrinsic dimension, curvature and recurrent dynamics as a central joint thread,
with particular interest in Miolane's work and developing both models/theory and
biological understanding. The [joint framework](NAVIGATION_STUDY_DESIGN.md#13-joint-geometry-dynamics-and-biological-inference)
distinguishes computational, intrinsic and linear dimension, geometric embedding
from recurrent stability, and full model state from biological measurements.
It records candidate mechanisms, not new experimental findings. The requirement
to complete design before execution continues to apply.

**Owner clarification, 1 November 2026.** The question includes whether hand-tuned or
random initial connectivity can be characterized mathematically as a prior over
representations. It is broader than initialization affecting behavior or identifying
a particular laboratory project. Existing theory provides restricted correspondences;
do not assume a universal mapping from a recurrent matrix to a learned spatial code.
Distinguish a map present before learning, dynamics that facilitate its acquisition,
and an optimization advantage. The [matrix and representation literature check](../Report/CITATION_PROVENANCE.md#initialization-as-a-representational-prior-1-november-2026)
records the established results and limits. This clarification selects no run allocation.

The [recent-paper follow-up](../Report/CITATION_PROVENANCE.md#recent-initialization-representation-and-memory-papers-1-november-2026)
identifies a direct initialization-to-learned-connectivity-organization precedent in
Krause and Mante's August 2026 preprint. An initialization may alter how learning
creates a computation even when the final organization is absent initially. Therefore
the rationale must allow this mechanism as well as useful pre-existing computations;
it must not require that the final map or its organization already be encoded before learning.

**Owner follow-up, 2 November 2026.** Examine how memory depends on recurrent state
size, synaptic parameter count and task demands; whether learning produces reusable
computations, structural adaptation or selective renewal; and how sensory encoders
and recurrent dynamics develop together. These are connected research axes, not a
new required architecture or run sequence. Distinguish emergent functional modularity
from imposed rewiring/reset rules, and retention from continued ability to learn.
Joint encoder–recurrence training has precedents; its existence does not establish
an animal mechanism or identify which component causes a measured memory change.
The [capacity, adaptation and encoder review](../Report/CITATION_PROVENANCE.md#memory-scaling-adaptive-organization-and-encoderrecurrence-coupling-2-november-2026)
records the sources and limits. No new experiment allocation is selected.

**Literature correction, 2 November 2026.** Navigation, relational abstraction and
hippocampal world modelling already have substantial joint precedents, including
TEM (2020), Jensen et al. (2024), and longitudinal animal/model comparisons by Sun
et al. (2025). Do not frame this broad intersection as an unestablished research
area, or infer novelty from the absence of every proposed axis in a single model.
Distinguish direct human neural comparisons from human behavior and rodent replay.
The [Nature-family paper clarification](../Report/CITATION_PROVENANCE.md#nature-family-world-models-and-the-scope-of-the-research-gap-2-november-2026)
records exact model inputs, comparisons and the remaining qualifications.

**Owner clarification on population geometry, 2 November 2026.** Here, uneven
information means spatially patchy sensory cues. The owner asks whether learned
grid–place interactions constrain population dynamics, and how the interacting codes
and their coupling develop without preset spatial tuning. This is a candidate
mechanistic question, not a selected architecture or launch allocation. The supplied
population-geometry screenshot is a projection of position-conditioned activity;
its appearance alone does not establish high intrinsic dimension or lost topology.
The [figure and co-emergence audit](../Report/CITATION_PROVENANCE.md#patchy-cues-population-geometry-and-gridplace-co-development-2-november-2026)
records the source-code qualifications, direct co-emergence precedent, animal
evidence and proposed discriminating tests. Acquisition, online maintenance and
retention during subsequent learning must remain distinct outcomes.

**Further owner clarification, 2 November 2026.** The organizing question is broader
than grid–place coupling: under which combinations of environment, task demands,
experience and learning process do recurrent world models develop constrained
representations, and how do those representations accommodate change? Grid–place
interactions remain one candidate mechanism. Distinguish intrinsic dimension from
linear activity dimension, task-sufficient information from all retained information,
and fixed-weight stability from plasticity during adaptation. Objective, temporal
credit assignment, and homeostatic/replay mechanisms are separate interventions.
The [world-model dimensionality review](../Report/CITATION_PROVENANCE.md#world-model-dimensionality-task-constraints-and-adaptation-2-november-2026)
records direct precedents and a proposed task-relevance change test. This amendment
selects no architecture, experiment allocation or compute launch.

The independent reviews find that the proposal can identify a bundled initialization
effect but does not yet establish why the chosen rank-eight component is the relevant
prior computation. It has not been shown to provide useful cue retention in the actual
normalized cell. Input alignment can also alter initial sensory geometry and gradient
propagation. Moreover, the recurrent-permutation control appears only under the
single-regime history; it cannot identify alignment as the cause of an order interaction.
These are limitations of the scientific rationale, beyond the earlier checks of budget
matching and internal consistency. Numerical controls remain useful; their existence
does not supply the missing mechanistic hypothesis. See the
[initialization rationale review](../Report/CITATION_PROVENANCE.md#initialization-rationale-review-1-november-2026).

**Source-grounded clarification after the Levenstein/Abrate methods audit.** The
initialization list and run counts below remain proposals. They are not a locked
campaign. The next question is how a starting circuit interacts with movement-generated
experience to acquire and maintain a spatial representation. Preserve a 500-unit
Levenstein-derived reference; a faithful Abrate reference is a separate sigmoid model
with different sensory inputs, preprocessing, objective and optimizer settings.
Borrowing Abrate's movement schedules for our pRNN is an extension, not a reproduction.

Abrate's main sequence carries learned weights through crawl, walk, run and adult
experience. Its reverse-order control already forms spatial representations at the
adult stage. Therefore developmental order is not established as necessary. Distinguish
experience composition, temporal order, unique physical exposure, optimizer reuse and
initial connectivity. Compare orders of intact trajectory blocks rather than shuffling
individual observations into physically invalid sequences. A learned starting circuit
must report both new-environment acquisition and total prior-plus-new experience.

Keep spatial fields, population geometry, cue-free state memory and interference during
later learning as separate outcomes. The owner's sRSA criterion is an operational
geometry threshold, not a sufficient test of attractor dynamics or behavioral use.
Nine-step truncated BPTT with carried state in Abrate also makes gradient horizon and
forward-state duration separate experimental factors. Source and code qualifications
are in the [methods audit ledger](../Report/CITATION_PROVENANCE.md#levenstein-and-abrate-methods-audit-1-november-2026).

### Proposed execution plan, 1 November 2026

Status: proposed design, not an implemented runner, completed experiment or rental
authorization. This section supersedes the earlier 139-run allocation and 80,000-update
endpoint retained below. The primary experiment is hypothesis-testing; biological
interpretations and additional architecture families remain exploratory.

**Question and interpretation.** Does the starting circuit interact with the order of
movement-generated experience to change map acquisition and its persistence after
identical later training? A finite-budget difference supports history dependence over
the tested duration. It does not establish asymptotic multistability, a phase transition
or a biological developmental mechanism. The principal alternative is a difference in
optimization speed that disappears during common later experience.

**Fixed model and world.** Use the existing 500-unit normalized ReLU rollout pRNN,
prediction horizon five, 200-step episodes and batches of eight. Keep architecture,
objective, optimizer settings and physical arena fixed across the main contrasts.
Resolve the trainer's epsilon/header discrepancy against the original source before
claiming literal paper fidelity. Freeze the exact optimizer configuration for all arms.
The primary arena is a flat square with fixed landmarks and no representation-training
reward. Positions are analysis labels, not network inputs. Explicitly audit absolute
heading, attempted versus realized speed, future rollout commands, episode starts,
landmark rendering and every reset. The complete observation/transition lookup must
agree with the actual simulator on valid transitions, collisions and headings.

**Information audit before interpreting memory.** Quantify image aliases, position and
heading coverage, wall occupancy, displacement, run lengths, sensory-change rates and
new locations per history. Compare current-image and untrained-network baselines.
A known-environment belief-state observer tests which locations are distinguishable
from the same observations, motion and reset prior. Its knowledge is a diagnostic upper
reference, never supplied to the trained network. A memory interpretation requires
information in history beyond the current view. An exactly unidentifiable position
cannot be treated as a learning failure. Fixed random landmarks and independently
resampled noise are different information conditions.

**Two explicit experience regimes.** The controlled extension uses synthetic movement
policies, not labels for rat developmental ages. In forward/left/right/stop order,
regime A uses probabilities (0.60, 0.15, 0.15, 0.10), the current paper-style walk;
regime B uses (0.80, 0.05, 0.05, 0.10), a more persistent walk. Equal stop probability
does not guarantee equal coverage, realized distance or information. Measure those
differences. Use the same uniform start-position/heading distribution in both. Preserve
the exact regime-specific batches while reordering them across histories. Broad
behavioral claims require later animal-derived trajectories or faithful Abrate data.

**Five histories.** Four blocks of 20,000 optimizer updates form an 80,000-update
history: AABB, BBAA, balanced interleaving of intact A/B trajectory batches, AAAA, BBBB.
The first three contain exactly the same A and B batches, with the within-regime batch
order preserved. Interleaving mixes complete batches, never individual frames. The
single-regime arms distinguish experience composition from order. After update 80,000,
all arms receive the same independent 20,000-update A stream. Reset RMSprop accumulators
at this boundary in every arm; use matched initial activity and independently controlled
neural-noise streams. There is no optimizer reset at the earlier reporting boundaries.
The final endpoint is 100,000 updates. Report unique physical transitions, realized
distance, batch exposure and optimizer updates separately. Do not stop a failing arm
early because it misses the map criterion.

**Initial circuits.** The factorial uses the legacy random-plus-diagonal reference and
the previously proposed input-aligned rank-eight-plus-diagonal initialization. They are
initialization packages; their direct contrast alone does not isolate one matrix
property. Add orthogonal-plus-diagonal, matched-norm identity, and recurrent-coordinate
permutation of the structured matrix under AAAA. The permutation holds input/output
weights fixed and preserves the recurrent eigenvalues and singular values. Measure its
input overlap rather than assuming complete misalignment. A complete neuron relabeling
of every corresponding model quantity must preserve the function. Input/output weights
and biases match within paired blocks. Match the orthogonal random component's norm
to the realized random component, and the identity matrix's total norm to the reference.
Report unmatched statistics. None of these priors is asserted to be a literal animal
genotype or an optimal initialization. The learned circuit at update 80,000 supplies
the experience-dependent prior for the common final phase.

Characterize each initial circuit under identical valid inputs: raw spectra/singular
values, input alignment, activity distribution, prediction error, spatial geometry,
state-perturbation propagation and gradient propagation. Use the actual normalized-cell
Jacobian and finite perturbations. Raw matrix eigenvalues are not memory timescales.

**Allocation.** The main factorial has two initializations, five histories, five weight
seeds and two experience streams: 100 learning trajectories. Three additional
initializations under AAAA add 30, giving 130 proposed 500-unit trajectories. All end at
100,000 updates. The first paid full-training subset is 20 of these trajectories:
two initializations, AABB/BBAA, five weight seeds and one experience stream. It does not
replace the second experience stream or the control histories. Counts are a practical
replication allocation, not a demonstrated power calculation.

**Primary evaluation.** Freeze one common bank of 1,024 unaveraged held-out episode-end
states, sampled from valid independent A histories with declared position/heading
stratification and warmup. Reserve separate training, development and final-test seeds.
Use the current-time encoding state consistently, without averaging forecast phases.
Report a second assay under each training regime's natural occupancy. Neither assay
replaces the other after results are seen. The map criterion remains strict
$\mathrm{sRSA}>0.6$, using Spearman correlation of cosine activity distances and
Euclidean location distances. Sustained acquisition requires two consecutive saved
passes. An untrained pass is acquisition time zero, not learning-induced emergence.
Nonreachers remain censored; threshold crossing alone is not attractor evidence.

Save checkpoints at updates 0, 100, 500, 1,000, 2,000, 5,000, 10,000, 20,000, 40,000,
60,000, 80,000, 82,000, 85,000, 90,000 and 100,000. Record loss and resource usage more
frequently. Report final common-phase sRSA and time to sustained criterion as primary
outcomes. Estimate the initialization-by-order contrast using AABB versus BBAA. Also
report paired effect sizes, individual runs and uncertainty across weight seeds,
conditional on the two sampled experience streams. Pairwise neural distances are not
independent statistical replicates. Do not infer equivalence from a nonsignificant
difference, or select the winning prior after observing final test results.

**Fields and geometry.** At each checkpoint measure same-unit rate maps, split-history
reliability, field count/size/centroid, heading modulation and spatial information with
nulls that preserve temporal dependence. Analyze the full population, not only cells
selected independently at each checkpoint. Audit occupancy and directional sampling.
Separate reliability within a fixed network from changes across learning. Track both
unaligned same-unit maps and population geometry; any fitted alignment must be learned
on development probes and tested on independent probes. Use frozen and refitted
decoders to distinguish representational drift from loss of accessible information.

**Runtime memory and dynamics.** With weights fixed, withdraw vision while retaining
the declared motion signals; compare identical future paths with and without a state
reset. Assay delays of 1, 2, 5, 10, 20, 50, 100 and 200 timesteps, recording localization
error and calibrated observer uncertainty. Attempted motion during unobserved wall
collisions may itself be ambiguous. Compare finite state perturbations and matched
future inputs/noise, measuring representation and task-readout recovery. Clamped-input
settling, driven recovery and autonomous replay are distinct assays. Do not label a
settling trajectory a spatial attractor without the corresponding spatial test.

**Forgetting during later learning.** A prespecified subset has two initializations,
two orders, three weight seeds and two experience streams: 24 parent networks. From each
100,000-update checkpoint, pair 40,000 further updates in the original arena with
40,000 updates in a second landmark layout: 48 additional continuations. Verify the
second layout's rendered observations differ. Score old and new arenas separately at
0, 1,000, 5,000, 10,000, 20,000 and 40,000 extra updates. Retain old decoders alongside
refitted decoders. New-arena competence is necessary before attributing old-map loss to
interference. Frozen-weight repetitions supply implementation controls, not extra
independent training replicates.

**Mechanism extensions.** A separate matched credit-assignment experiment compares
200-step credit, nine-step credit with carried activity, and nine-step activity resets.
Keep loss reduction and update frequency common by accumulating truncated gradients
over the same 200-step episode before each optimizer step. This is a controlled credit
comparison, not a literal reproduction of Abrate's per-window updates. A continuation
tests later plasticity only; claims about first emergence require training from the
initial circuit. Eligibility-trace/Hebbian/STDP rules need their own explicitly defined
learning signal and are not represented by renaming short BPTT. Hand-tuned attractor,
positive-rate E/I and clustered LIF references remain separate circuit families with
their supplied spatial information and permanent constraints declared.

**Replication and scale.** Repeat the AABB/BBAA contrast on a second fixed landmark
layout with two initializations, three weight seeds and two experience streams: 24 new
500-unit trajectories. Repeat that subset at 1,000 units: 24 trajectories. The 10,000-unit
dense exploration uses the two priors, two orders, three weight seeds and one experience
stream: 12 trajectories. These are later allocations, not part of the first 20-run quote.
Match initial readout drive and retain width-aware optimizer conventions. Compare whole
populations and repeated fixed-size 500-unit samples. Factorized recurrence is a separate
parameterization comparison, never silently substituted for the dense 10,000-unit model.
Use matrix-vector/JVP/VJP assays and budget storage for large checkpoints explicitly.

**Behavior and animal validation.** A later goal-memory task uses a briefly observed
goal cue followed by a delay and a return decision. Keep representation weights frozen,
give policy heads equal training experience and compare image-only, untrained-recurrent
and state-reset controls. Equal-size random lesions accompany representation-targeted
lesions. Learned representations trained on prescribed paths do not by themselves
establish a behavior mechanism. Information-seeking and reward-driven policies form a
separate closed-loop intervention with replayed/yoked-experience controls. Physiological
need is a separate state variable, not a synonym for either reward. A faithful Abrate
reference uses the released simulator/data and separate sigmoid architecture; synthetic
persistence schedules do not reproduce juvenile locomotion. Animal predictions remain
model predictions until compared with suitable animal measurements.

**Preparation and compute.** First implement the protocol manifest, independent RNGs,
valid-trajectory cache, reference parity checks, intervention fixtures and exact
checkpoint/resume. Verify the first batch covers both initializations and orders.
Benchmark training, evaluation and checkpoint I/O on the actual quoted GPU before a
full allocation. A paid benchmark also requires its own quote and explicit approval.
Use cpu-angad for records and analysis, Vast for training, and the Mac for orchestration.
Present GPU model, hourly rate, measured runtime estimate and total cap before each
launch, as required by the global cloud rule. Report failures and retain complete
learning trajectories. This plan is not a launch approval and makes no runtime claim.

### Earlier scale proposal, retained for design history

The following proposed allocations and endpoints predate the execution plan above.
Their 139-run total, additional 60-run mechanism allocation and 80,000-update final
endpoint are superseded. Their architecture and source qualifications remain relevant.

**Owner's scope clarification.** The primary study must use 500 recurrent units,
with 1,000- and 10,000-unit scale experiments. The 48-unit local model is an engineering
pilot, not a replacement for the existing 500-unit pRNN. The nine-cohort 48-unit GPU draft
in `experiments/map_development_l4/protocol.json` is superseded and must not be launched.
No Vast instance has been rented. Current code/fixture checks do not validate the new study.

The proposed reference is the existing PyTorch pRNN with its egocentric visual/action
interface, custom normalization, predictive rollout, neural noise and documented RMSprop
rule. A literal 500-unit reference reproduction is distinct from the new width-controlled
experiment. Width comparisons must normalize the initial readout variance; the inherited
readout's fixed 0.01 standard deviation changes total output drive with population size.
Data, initialization, neural-noise and evaluation RNG streams must be separated so that
changing hidden width does not change the training trajectories or evaluation intervene
on the training RNG. Random seeds do not identify corresponding neurons across widths.

**Proposed main contrasts.** At 500 units: legacy random-plus-diagonal recurrence;
orthogonal random component with matched self-connection; scaled-identity persistence;
low-rank-plus-diagonal structure; and a simultaneously permuted recurrent low-rank control
with sensory/head weights held fixed. The last contrast preserves recurrent eigenvalues
and singular values while changing input alignment. A complete neuron relabeling,
including input, bias, normalization parameters, readout, initial state and neural-noise
realizations, must preserve the function
and supplies an implementation check. Initial parameters, functional geometry and driven
dynamics are all characterized before training. No claim of simultaneous spectral,
activity, timescale and norm matching is allowed unless those quantities are measured.

The proposed replication is five weight seeds crossed with two experience streams in
each of two fixed landmark layouts. All conditions receive the same physical histories
within a block. The 1,000-unit study repeats the five contrasts on three weight seeds,
two experience streams and one layout; comparison uses the corresponding 500-unit subset.
The exploratory 10,000-unit study uses dense random, dense low-rank-plus-diagonal initialized,
and factorized low-rank-plus-diagonal circuits with three paired weight seeds on one
layout/stream. The last two start from the same mathematical recurrent function, while
their learned parameter spaces differ. The factorized model is a distinct architectural
comparison, not an equivalent dense RNN. These counts give 139 proposed core trajectories,
not a power calculation or executed runs. The 500-unit mechanism subset uses two prespecified
priors, three weight seeds and two experience streams: five extra learning/state controls
beyond the main full-credit condition give 60 additional trajectories. This is a staged
proposal, not a rental quote.

The proposed structured initial matrix is
$W_0=0.5I+0.45UU^\top$, with eight orthonormal columns in $U$. Construct $U$ from
$W_{in}S$ using a fixed random input-direction matrix $S$, without positions or task labels.
Its eight nominal linear modes have eigenvalue 0.95 and the other modes have eigenvalue
0.5. These are properties of the raw matrix, not claims about memory timescales in the
normalized nonlinear cell. The input-alignment control uses $P W_0P^\top$, while keeping
input and output weights fixed. It preserves the complete recurrent spectrum and singular
values. The overlap with the sensory input subspace must be measured, not assumed absent.

Dense and factorized versions start from this same mathematical recurrent function.
The factorized model subsequently learns $aI+MV^\top$, initialized with $a=0.5$, $M=U$
and $V=0.45U$; the dense model can change every recurrent entry. This isolates a
parameterization/constraint comparison, not a width-only experiment. A full-random
residual backbone would be another condition, not silently supplied to only one model.
The original random/orthogonal pair matches self-connection and random-component power;
all five priors do not simultaneously match every matrix statistic.

All primary training endpoints are fixed at 80,000 optimizer updates, with 60,000 retained
as a checkpoint. The 500-unit reference keeps the existing 200-step trajectories, batch
eight and predictive horizon five. Dataset reuse must be reported separately from new
physical experience. Frozen offline-bank replication and fresh-experience training are
distinct protocols, not interchangeable interpretations of a training step. The proposed
main learning study draws fresh trajectories, generated from a verified observation/
transition cache, so rendering does not require stepping the visual simulator repeatedly.
The small literal reference reproduction retains the legacy offline bank. Neither data
generation method supplies positions or world labels to the network. Two landmark layouts
must be explicitly verified to differ; changing an arena seed does not change a hard-coded
landmark arrangement. Longer
episodes with truncated gradients and episodes with state resets are paired controls on
identical physical histories; these interventions are separate from initialization.

**Mechanistic and structured-circuit comparisons.** Preselect the random and structured
priors for a 500-unit comparison of full credit, 25-step credit with carried state,
25-step activity resets, one-step credit, current-input-only recurrence, and a frozen
representation with plastic readout. Do not pick priors from their test performance.
Use a separate leaky positive-rate circuit family for persistent excitatory/inhibitory
and clustered constraints, with degree/sign/strength-matched rewiring. Releasing a
constraint after initialization is a separate control. The pRNN's across-unit normalization
cannot be assumed to preserve a biological Dale-law interpretation. Published clustered
and continuous-attractor models supply preconfigured-circuit references, not proof of
learning a spatial map. The structured models need source-level method verification
before implementation; the citations establish motivation, not a completed replication.

**Measurements and inference.** Keep strict sRSA greater than 0.6 on a fixed unaveraged
held-out assay, balanced for position/heading, and report uniform-natural-history scores
separately. Larger populations also receive fixed-size 500-neuron subsample analyses.
Track same-unit fields, population geometry, frozen versus refitted decoders, finite-time
perturbation recovery and learning-induced weight changes. Use the actual normalized-cell
Jacobian, not the simple ReLU expression for an unnormalized cell. At 10,000 units, use
matrix-vector/JVP/VJP methods rather than constructing dense Jacobian products or SVDs.
Separate cue-free runtime memory from forgetting during later training in a second
landmark layout. Continued training in the first layout, frozen weights and second-layout
competence distinguish interference from lack of learning. Animal-mechanism claims still
require animal evidence and predictions beyond this artificial-agent study.

**Compute.** Dense recurrence has 250,000, 1,000,000 and 100,000,000 weights at the three
requested widths. Four FP32 recurrent training buffers require 4 MB, 16 MB and 1.6 GB
respectively, excluding input/head parameters, activations and workspaces. The final width
therefore needs an actual throughput/memory profile, not the tiny-model L4 estimate.
Benchmark single models before batching; compare cost per completed, validated run.
The previous runtime/price estimate is superseded. No paid launch or extra model family
is authorized by this design record alone.

The owner selects a focused question: how does experience in a flat arena change a
population representation, and how does that development depend on the starting circuit?
Measure acquisition, activity fields, stability, robustness, and persistence separately.
This focus selects the next study; it does not replace the broader research goal below.
Primary sources and their claim boundaries are recorded in the
[citation ledger](../Report/CITATION_PROVENANCE.md#experience-initialization-and-field-development-1-november-2026).

### Separate three meanings of initialization

1. **Initial parameters and architecture:** recurrent connectivity, input projections,
   biases, gain, intrinsic timescales, and topology. These determine
   which computations and changes the circuit can readily express.
2. **Initial activity:** the neural state at the start of a trial or a perturbation. A state
   reset is a different intervention from changing the recurrent weights.
3. **Prior experience:** a previously trained circuit or a developmental curriculum.
   Compare histories followed by the same new experience, retaining an untrained reference.

An initialization is a computational hypothesis about a starting system. A random seed is
not an animal's genotype. Identity recurrence is an idealized persistence mechanism, not
an anatomical claim about self-synapses. Animals bring developmental wiring, intrinsic
properties, and prior sensorimotor experience; assigning a model parameter to one of these
requires a corresponding measurement or intervention. Huszár et al. (2022) provide direct
evidence that embryonic birthdate relates to adult connectivity and assembly dynamics.
They do not establish that a particular artificial initialization represents that process.

For a ReLU recurrent layer, the local state Jacobian is $J_t=D_tW_{hh}$, where $D_t$ selects
units with positive preactivation. Orthogonal recurrent weights do not make every driven
Jacobian orthogonal. Initial gain and structure can affect cue writing, finite-time memory,
and gradient propagation differently. Test those effects under a declared input trajectory;
raw spectral radius alone does not identify the memory mechanism.

The learning rule is a separate intervention. The objective defines what is learned;
credit assignment defines which earlier activity receives an error signal; the optimizer
defines how that signal changes weights. Changing Adam to SGD does not by itself test a
different biological plasticity mechanism. The current continuation from update 600 changes
credit assignment and the locus of plasticity while keeping the predictive objective fixed.

### Characterize the starting computation, not only the weight distribution

| Intervention | Question it can distinguish | Required matched control | Execution status |
|---|---|---|---|
| Recurrent gain and random/orthogonal/identity structure | Does the initial circuit change acquisition under identical experience? | Other weights, Frobenius norm within gain, crossed weight and experience seeds | 36-instance pilot complete |
| Spectra and non-normal connectivity | Does transient amplification matter beyond eigenvalue magnitude? | Isospectral matrices, reported singular norms, active-state Jacobian products | Saved networks characterized; new isospectral training unexecuted |
| Input alignment with recurrent modes | Does sensory access to a slow mode explain an initialization effect? | Permute recurrent coordinates alone; a complete neuron relabeling must preserve the whole function | Proposed; not represented by existing seed comparisons |
| Sparse/clustered or excitatory/inhibitory structure | Does generic wiring constrain the acquired computation? | Degree/sign/gain controls and shuffled cluster assignments; distinguish initial from permanently enforced topology | Proposed; no Dale-constrained result |
| Intrinsic timescales and starting neural states | Does memory depend on cellular persistence or a recurrent loop? | Separate leak/adaptation from recurrent gain; vary initial activity under identical input | Clamped/driven perturbations measured; leak/adaptation training unexecuted |
| Prior experience | Does a developmental history help new learning beyond its initial representation advantage? | Equal prior exposure, naive reference, common later experience, fresh arenas | Proposed; a random seed is not a developmental curriculum |

For driven dynamics, measure the local Jacobians and their ordered products,
$\Phi_{t,k}=J_{t+k}\cdots J_{t+1}$. The operator norm $\|\Phi_{t,k}\|_2$ measures
worst-direction infinitesimal gain along that trajectory. A finite state perturbation is
a separate assay because it can change the active ReLU units. Positive transient gain,
later recovery, fixed-input settling, and useful cue retention can coexist. Their relations
must be measured rather than inferred from a single spectrum. A change in map score during
training is not evidence of a dynamical bifurcation without an associated dynamical test.

### The first executed comparison

[The frozen protocol](../experiments/initialization_development.json) crosses random,
orthogonal, and identity recurrence with two gains, three weight seeds, and two experience
streams. It uses a 48-unit ReLU RNN in one fixed 81-location open arena, with the existing
range-sensor interface and predictive target. All other initial parameters match within
weight seed. Recurrent Frobenius norms match within gain; spectra are measured, not matched.
Training streams are crossed independently of weight seeds. The optimizer and exposure
budget are common. There are 36 trained instances and 216 complete checkpoints.

The analysis verifies parameter matching, probe matching, RNG-state matching, independent
physical probe histories, and saved coordinate scores. Learning speed uses unsmoothed
validation-loss AUC and separately declared sustained criteria. Nonreachers remain censored.
Spatial readouts, individual activity maps, and population similarity retain initialization
as a baseline. The new activity-field assay uses fixed peak thresholds and reports their
sensitivity; it does not certify biological place cells or measured spike rates.

Results and limits live in [results register 10.16](../RESULTS_AND_IDEAS.md#1016-flat-arena-initialization-and-representation-development-1-november-2026).
The strongest initial spatial readout does not become the strongest final readout in this
pilot. An initial advantage therefore cannot substitute for a measurement of learning.
The single arena, two experience streams, fixed optimizer, and finite budget prevent a
universal best-initialization claim. The diagnostic common-backbone probes differ from
training paths. A post-hoc comparison adds uniform-action histories and reports both the
original frozen readout and a refitted readout, without selecting a model by either score.

### Map criterion and later learning, 1 November amendment

The owner specifies the operational map criterion as $\mathrm{sRSA}>0.6$. The
[evaluation amendment](../experiments/initialization_characterization.json) uses canonical
Spearman correlation between cosine neural distance and Euclidean physical distance.
The primary assay keeps 1,024 held-out states unaveraged. Balanced samples and position means
are sensitivity assays, not replacements for a failed primary score. Coordinate $R^2$
remains a separate accessibility measure. The original 600-update protocol is unchanged.

Two of 36 parents exceed the map threshold at update 600. None confirms two successive
saved passes. Both passing parents have identity recurrence at gain 0.5. Their next-checkpoint
persistence was unknown at that endpoint. Many untrained networks already settle under
clamped input while failing the map criterion. Thus neither coordinate decoding nor
constant-input settling can stand in for the declared map measurement.

The [fixed continuation](../experiments/late_learning_rules.json) branches all parents,
including failures, into full temporal credit, one-step temporal credit, and frozen
encoder/recurrent representation with a plastic prediction head. All start from update
600 with restored weights, optimizer moments and random states. They receive identical
subsequent experience and end at update 2,000. This compares learning between updates 600
and 2,000 after shared early BPTT; it does not establish mature or late-stage behavior.
It cannot identify which rule first learns a map from a naive circuit.
The 108 branches are paired continuations of 36 parents, not independent seed replicates.

The comparison is narrower than a biological learning-rule study. One-step credit still
backpropagates instantaneous prediction error and is not Hebbian learning, STDP or e-prop.
Bellec et al. motivate a later eligibility-trace comparison with explicit learning signals.
Schuessler et al. motivate measuring the structure of the learned weight change rather
than equating it with initial connectivity. Neither source guarantees map emergence.
The [results register](../RESULTS_AND_IDEAS.md#1017-srsa-initialization-dynamics-and-later-learning-1-november-2026)
owns the completed continuation outcomes and limits.

The completed continuation produces no new primary-criterion crossings among previously
failing parents. Final passes are one of 36 for full temporal credit, zero for one-step
credit, and the same two retained passes for the frozen representation. Mean full-credit
coordinate decoding improves while mean sRSA falls. This dissociation occurs within a short
training window. It cannot distinguish delayed map formation from a persistent mismatch
between the predictive objective and measured geometry. It does not establish loss of all
spatial information or worse navigation.

### Training duration and trajectory audit, 1 November clarification

The earlier initialization runner specifies 80,000 optimizer updates, batches of eight,
and offline trajectories of 200 movement steps. The local pilot ends at 2,000 updates,
with batches of 32 and 24 observed frames per history. The earlier endpoint does not prove
a universal 60,000-update minimum. The short pilot cannot establish long-run emergence
failure, asymptotic initialization rankings, or permanent geometric degradation.

The local training sampler starts uniformly over 81 locations and draws fresh histories
at every update. East, north, west, south and stay each have probability 0.2, independently
at every step. Each history resets recurrent state to zero. Inputs contain allocentric
blocked-edge cues, fixed tile colour, previous action and realized movement; 15% of frames
lose the observation channels. The prediction head receives three future actions and
predicts the corresponding observations. No learned exploration policy generates this data.

The earlier trajectory sampler uses forward probability 0.60, left/right turn probabilities
0.15 each, and stop probability 0.10. Heading persists between turns. It uses egocentric
pixel observations and a speed/heading action encoding. Optimizer, architecture, noise,
sensory interface and experience process also differ. Equal update counts are not a
replication or equal amounts of information.

`analysis/training_experience_audit.py` reconstructs both complete 2,000-update local streams
and matches their terminal saved RNG states. A training history visits about 10.46 distinct
locations on average. The primary diagnostic backbone histories visit about 4.88 and remain
stationary for about 60.4% of transitions, versus about 28.8% in training. Their endpoints
are balanced, but their full timepoint occupancy and temporal correlations differ. This
limits interpretation of the declared sRSA assay; its failures remain preserved.

The next duration comparison should retain all 36 full-credit networks and continue their
weights, optimizer and experience streams to a fixed 80,000-update endpoint, including a
60,000-update checkpoint. Keep the existing sampler fixed to isolate training duration.
Measure the full learning curves and initialization-by-training-time differences; do not
choose the best early networks. Report the declared diagnostic sRSA and a separately fixed
training-policy probe assay. Longer histories and heading-persistent exploration require
separate matched comparisons. More updates do not increase the 24-frame within-history
context. This long-run comparison is proposed, not executed; the local runner currently
bounds updates at 2,000 and needs a separately registered, profiled resource budget.

### Measurements for the arena study

| Question | Measurement and control |
|---|---|
| How fast does a useful representation develop? | Plot loss and held-out spatial/task readouts against new experience and optimizer updates separately. Use fixed criteria, preserve nonreachers, and compare initialization. SGD updates are not animal learning time. |
| How do activity fields form? | Track the same units; measure field number, size, location, amplitude and spatial coverage under matched probe histories. Compare current sensory features and untrained networks. Balance occupancy and heading where relevant. |
| What stays stable? | Separate cross-history tuning consistency, same-unit map changes, and population geometry. Stable tuning may reflect direct sensory drive. Changing individual fields can coexist with a stable population computation. |
| What is robust? | Separate nuisance noise, cue reliability/loss, neural perturbations, and changed geometry. Test recovery and useful readout with a frozen decision rule, alongside calibrated/refitted alternatives. |
| How long does a representation persist? | Separate cue retention during activity, repeat evaluation of frozen weights, and forgetting during subsequent learning. Frozen deterministic weights do not lose a map merely because calendar time passes. |
| What causes variation? | Cross weight seeds, experience streams, and independently generated arenas. The current study crosses only the first two; its SS partition is descriptive, not a population variance estimate. |

For arena effects, manipulate boundary geometry/connectivity, landmark layout/density,
sensory reliability, and experienced trajectories independently where possible. Keep
physical probes or explicitly declared matched occupancy common. A wall manipulation can
change both available cues and transitions; appearance/movement controls must distinguish
them. Rich random texture can support localization without a learned relational map.

For learned-map persistence, compare exposure to a new arena against equal-budget continued
training in the original arena and a frozen-weight control. Reprobe the original environment
at common checkpoints. Report retention and reacquisition separately. An occlusion-induced
runtime error is not a measure of forgetting across days. Priestley et al. (2022) motivate
measuring rapid changes around field formation; Vaidya et al. (2025) motivate longitudinal
field persistence and retrieval, including renewed plasticity in apparently stable fields.

### From a rate RNN to structured and spiking circuits

Compare an unrestricted rate RNN with generic persistent/clustered connectivity and matched
shuffled controls. Separate fixed recurrent structure from learned recurrent weights and
input plasticity. Arena-specific hand wiring supplies task information and must be labelled.
The current identity and orthogonal conditions are controlled priors, not fitted anatomy.
An initial topology that can change during learning differs from a topology enforced by
a permanent connectivity mask; compare those interventions separately.

A LIF comparison must specify excitatory/inhibitory organization, synaptic and membrane
timescales, adaptation, noise, and an actual plasticity rule. Breffle et al. (2024) show that
clustered LIF circuitry can express fields and preplay without experience-dependent learning;
that supplies a necessary preconfigured-circuit baseline. Bono et al. (2023) provide a
spiking predictive-map learning rule. Neither validates a direct replacement of our RNN.
Compare information access, experience, readout, and held-out predictions across models.
Spikes or a more detailed topology alone do not identify a better animal explanation.

A remaining discriminating comparison is whether a generic starting circuit improves learning
and retention on fresh arenas beyond its initial sensory-code advantage. If an effect
disappears after matching input accessibility or sampling, revise the initialization account.
The LIF and interference studies remain proposals; neither is represented as executed here.

## Proposed study: which senses a predictive map uses, 2 November 2026

**Status: proposal for owner review. No code, training or launch is authorized.**
The owner asks for a novel and useful extension of the symmetry paper to multisensory
integration, with olfaction as the second sense. The owner also asks how representations
change when the model chooses what to sense and when the model is forced to use a sense.
The [literature check](../Report/CITATION_PROVENANCE.md#multisensory-and-olfactory-spatial-maps-2-november-2026)
records the sources and their limits.

### Question

The symmetry paper gives a necessary condition. Twins can be separated only if some
input differs between them. The paper also shows that the condition is not sufficient:
networks merge rooms that their inputs have already told apart (over-folding; room
decoding falls to half its ceiling after 14.6 steps, n = 8, `main_best.tex` lines 404-418).
Animals show the same gap. Disoriented mice aligned their maps to an ambiguous room
geometry and not to nongeometric cues that could resolve it (Keinath et al., 2017).

The question is therefore: **when a second sense breaks a symmetry that vision leaves,
what decides whether the predictive map uses it?** The theorem sets which places a
map can separate. This study asks what sets which of those separations the learner makes.

### Accounts the design must tell apart

1. Reliability. The map weights each sense by its inverse noise variance, as in
   maximum-likelihood cue combination (Ernst & Banks, 2002). A noisy odor that breaks the
   symmetry loses to a clean odor that does not.
2. Symmetry. A sense matters for twin separation only through the symmetries it breaks.
   Reliability then sets precision within the folded arena, not which places are merged.
3. Predictive value. A sense is used where it lowers the prediction error. An odor that
   breaks the symmetry but does not help predict the next view stays unused.
4. Availability over time. A sense sampled rarely is used only if its last sample lasts
   in memory until the next one. The over-fold half-life sets the scale.

Accounts 2 to 4 are not exclusive. The design measures each one separately.

### Sensory encoding

Keep the paper's network (pRNN_th, 500 units, k = 5) and its 7x7 view unchanged.
Append K odor channels to the input, read out directly at the agent's position, as
the view is read out directly. Each channel is a fixed smooth concentration field built
from Gaussian sources. The fields are not a diffusion or plume simulation.

The encoding factors, each with a stated symmetry:

- Mono odor: one sample per step. It does not depend on heading, so its symmetry group
  is the set of rotations that leave the concentration field unchanged.
- Stereo odor: left and right samples offset from the nose. The left-right difference
  depends on heading, so a half-turn reverses it. This follows the bilateral comparison
  that rats use to locate odors (Rajan et al., 2006).
- Odor as input only, or odor as input and prediction target. This factor tests
  account 3 directly.
- Fixed fields (repeatable structure), fields resampled per episode (context inference),
  and per-step resampled noise (irreducible noise). These stay separate conditions.

Main matched pair, after the paper's axis and flip design. In the half-turn arena, a
symmetric odor field places its sources in half-turn pairs. An asymmetric odor field uses
the same sources, amplitudes and widths, with one source moved off its pair. Report the
entropy of each field and the position decodable from odor alone, measured before training.

### Studies, ordered by information per unit cost

S0. Zero compute. Extend `map_dynamics` `symmetry_audit` to report the preserved symmetries
of each channel separately and of the joint input. Write the predicted ceiling 1/|G| for
every condition before any training. Reanalyze the 18 October campaign archive: under
prediction-only training, compare room decoding and repetition between continuous and
repeated odor. This is the step most likely to change the plan. If prediction-only
networks ignore an odor that breaks the symmetry on every step, account 3 leads.

S1. Matched odor pair. Half-turn arena (C2) and asymmetric arena (C1), symmetric and
asymmetric odor, axis heading signal so that vision and heading do not separate twins
in C2. Primary metric: path-held-out twin decoding. Prediction under account 2: asymmetric
odor separates twins in C2 and symmetric odor does not; in C1 the two are equal.

S2. Reliability against symmetry. Cross per-step odor noise (four levels, chosen to span
odor-only position decoding from near chance to near ceiling) with odor symmetry, in C1 and C2.
Two metrics: twin decoding, and position decoding within the folded arena (R² within
one half). Account 2 predicts a dissociation. Noise lowers within-half precision under
both odors. Noise does not let a symmetric odor separate twins. Account 1 predicts that
both metrics follow noise alone.

S3. Intermittent sampling and memory. Odor present every n steps, n from 1 to 40. Measure
room decoding against lag since the last odor sample, as in the over-fold analysis.
Prediction: twin separation holds while n is below the measured memory half-life and
fails above it. The 14.6-step value comes from a different maze; it is a scale, not a
preregistered threshold.

S4. Chosen against forced sensing. Three arms with the same mean number of odor samples:
- Chooser: a learned sniff gate with a cost per sample.
- Fixed rate: samples at a constant rate.
- Yoked: receives the chooser's sample times without choosing them.
Movement stays exogenous and identical across arms, so trajectories do not differ.
Prediction: the chooser samples most at steps where the exact Bayesian filter says vision
cannot know the twin, such as room entry. If the yoked arm matches the chooser, the
sample timing matters and the act of choosing does not.

S5. Forced removal and cue conflict.
- Remove odor at training (vision-only rearing) and at test (acute silencing).
- After training with both senses, turn the odor field by a half-turn relative to the
  visual layout.
Prediction in C2: a split response. Position within a half follows vision, and the
choice of half follows odor. That would show the fields jump to their twins. In C1,
where both senses break the symmetry, reliability decides the response.

### Animal predictions

These extend existing apparatus. They are predictions, not results.

1. Visually identical compartments with a distinct odor in each, against no odor and
   against the same odor in all. The account predicts less repetition only with distinct
   odors. Cheng, Overington and Jeffery (2024) found that most cells remapped between
   differently scented symmetric boxes and some repeated; they ran no unscented control.
   Spiers et al. (2015) changed odor together with color and floor.
2. The two-cue square with a head-direction lesion (paper prediction), plus an odor on one
   side. The paper predicts repeated fields with two cues and a lesion. The account
   predicts that a one-sided odor removes that repetition, and a matched odor on both
   sides does not.
3. Sniffing. Rats should sniff more on entering visually identical compartments than on
   entering distinct ones. The study found no published test of sniff rate against spatial
   ambiguity; sniff rate is known to change with task state (Kepecs et al., 2007).

### Use outside neuroscience

A robot or agent in a symmetric building has the same aliasing problem. The study gives a
test for a cheap extra sensor: does it break a symmetry the camera leaves, and does the
learner keep its reading long enough to use it? This is a separate transfer claim and
needs its own task and baseline.

### Risks and controls

- Loss weighting can decide which sense the network uses. A smooth odor field is easy to
  predict, so it contributes little gradient. Report results with each sense's loss
  normalized by its variance, and with raw loss.
- Input size and activation can differ between conditions. Match the number of odor
  channels and their mean activation across the matched pair, as the paper did for axis and flip.
- A current-input decoder can read odor without any map. Report the current-input
  reference and the exact-filter ceiling next to every decoding result.
- The October campaign overfit a reused trajectory bank. Use fresh trajectories per update,
  or fix a validation rule before the run.
- Base rate. In the paper the matched-pair prediction held (flip 0.952, axis 0.501, n = 10
  each). Over-folding shows the learner does not always reach the theorem bound.
- Strongest case against the study. If inputs differ, a capable learner may separate twins
  whatever the sense, and S1 then confirms only the theorem. The new content is in S2 to S5.
- What would change this plan. If S0 shows that prediction-only networks ignore an odor
  that breaks the symmetry on every step, prediction value (account 3) is the first question,
  and S1 must include odor as a prediction target.

The first deliverable is S0. Compute for S1 and later needs a Vast.ai quote and owner approval.

## Current research goal, 31 October 2026

The owner's clarification is that environmental information distribution is one axis of
the research. It does not replace the broader questions about emergence, dynamics,
architecture, learning, representational geometry, memory, and behavior. The common
standard is depth and rigor: a defined question, relevant literature, explicit assumptions,
discriminating controls, reproducible evidence, and conclusions calibrated to that evidence.
Choose the next study from unresolved explanations in the work. The sequence below is a
proposed study along the information/internal-state axis, not a compulsory route for the program.

Explain animal learning and behavior with simple, testable mechanisms. Use those models to
interpret experimental data and propose better experiments. Test any resulting improvement
to AI separately. World construction and predictive performance support this goal; neither
substitutes for explaining what an animal learns, remembers, chooses, or checks.

One question is how environmental evidence, internal need, representations,
memory, and policy develop together. Policy changes subsequent experience, which changes
learning. The [original follow-up specification](../../map_dynamics/docs/RESEARCH_SPEC.md)
already defines this feedback. Its [maintained design record](../../map_dynamics/docs/decisions/perception_rearing_policy.md)
holds the implementation history and failed competence tests. The current emphasis is
animal explanation, with held-out behavioral and intervention predictions.

### Information, retention, and use

- Fixed random landmarks are repeatable structure. Episode-specific remapping tests context
  inference and binding. Independently resampled noise tests irreducible unpredictability.
  These are different conditions. The local pilot used fixed tile colors.
- Squared-error prediction learns a conditional mean. A constant optimum requires the
  relevant conditional means to coincide. This does not force every hidden state to forget,
  and higher observation entropy does not imply less useful information.
- Distinguish evidence absent from the full permitted history, evidence lost from recurrent
  state, and evidence unavailable to the current policy. Report section 9 gives an exact
  decomposition for a fixed decision and common evaluation distribution.
- Physiological state, intrinsic reward, extrinsic reward, and the prediction objective
  enter different parts of the system. Test their effects on sensing, recurrence, and policy
  separately before attributing a changed representation to any one mechanism.

### Proposed study along this axis

1. Anchor the next mechanism study to an animal assay and inspect available trial-level data.
   Specify the sensory and internal-state information the animal could access. Define the
   held-out sessions, conditions, and primary behavioral measurements before fitting.
2. Establish task competence with a history-aware positive control. Compare a current-input
   policy, a belief-based model, and the smallest adequate recurrent model. Preserve errors
   and learning curves; a task solved at initialization cannot identify learned memory.
3. Track fixed diagnostic histories across checkpoints while also recording agent-generated
   trajectories. Compare active and yoked experience to separate sampling from learning.
4. Manipulate cue reliability, delay, checking cost, and need at encoding versus retrieval.
   Predict specific choices and checking behavior. Compare state effects on recurrence with
   effects confined to the policy/value readout.
5. Test nuisance robustness, recovery, uncertainty calibration, and generalization across
   conditions, subjects, seeds, and independently generated layouts where applicable.
   Stable geometry is insufficient if the representation preserves the wrong distinction.
6. Freeze predictions for an animal manipulation or held-out dataset. Use the outcome to
   revise the mechanism and experiment. Evaluate AI transfer on a separately declared task.

These are proposed priorities for this axis, not an executed protocol or a claim of animal validation.
The local 54-model pilot supplies complete checkpoints and a prediction/control dissociation.
It does not fit animal data, include physiological needs, or jointly learn a policy with
intrinsic and extrinsic rewards. Earlier context-dependent and checking campaigns failed
their competence criteria; they do not establish that coupling.

The main counterexample to the proposed direction is that a simpler reactive or belief-based
model may predict the animal measurements as well as the RNN. A held-out, history-dependent
behavioral contrast that the simpler model misses would justify the recurrent mechanism.
If need changes choices while fixed-probe memory remains unchanged, favor a change in access
or value over a claim that need reorganizes the map.

## Original specification, 4 October 2026 (condensed copy)

The full text is the user's message of 2026-10-04 in the chat transcript. This copy keeps every definition,
formula and claim; prose is shortened. Quantities and their stress tests are binding for all analyses.

Object: one recurrent layer trained only to predict its next k views. Thesis: under exact symmetry the
representable is fixed by the inputs and recurrent predictors reach it; under approximate symmetry what is
represented is fixed by what prediction rewards, which can be much less.

Setting: finite world, states S = cell x heading (x room); actions; transition T; view O (maybe noisy); start
mu; fixed policy pi (part of the world). Inputs x_t = (o_t, m_t), m_t = phi(a_t, heading_t); history H_t = x_{1:t}.
Learner h_t = f(h_{t-1}, x_t), loss = mean over j=1..k of l(o_hat_{t+j}, o_{t+j}). Label Y = function of state.

D1 Effective symmetry G_eff: world symmetries that also leave every input distribution unchanged; twins =
  states related by a non-identity element. Depends on signal, policy, start. Fixed points -> per-orbit ceiling.
  Rooms joined by a corridor: local symmetry, local twins, theorem does not apply. Approximate: pairing nominal.
D2 Identifiable state: histories equivalent if same distribution over all future inputs for every future
  action sequence. Posterior is sufficient, not minimal. Exact only by enumeration in small worlds.
D3 Ceiling B_Y(t) = E[max_y P(Y_t = y | H_t)] by the exact forward filter. = 1/|G_eff| for orbit-member labels
  under free action. Current-input limit <= B. Audit: any decoder above B leaks. Depends on time. Linear decoder
  below B needs a nonlinear check before interpreting a gap.
D4 Fold: three measurements reported together. A = separation accuracy (path-held-out, twin-paired) read
  against B and floor F; phi = differing variance share of mean states (split-half product); Q = map quality on
  the folded world. Similarity (cosine, PV, symmetry index) is never evidence. Report A,Q for every subgroup.
  Exactness test (twin replay, max diff 0) only under exact symmetry.
D5 Retention: silent step = input identical at the paired state with the other Y (checked by rendering).
  Lag tau since last informative step. rho(tau) = (R - F)/(B - F), fit rho_inf + (rho_0 - rho_inf) exp(-tau/tau_m).
  Only on steps with B >= 0.99. Long lags via designed probe trajectories.
D6 Predictive worth V_Y^(k) = E L*_k(Z without Y) - E L*_k(Z) >= 0; v = V / L_ref (empirical reference loss in the
  matched world where Y is worthless). Carries k, loss, policy, typical payoff gap. Only where Y identifiable.
D7 Over-folding Omega_Y = 1 - rho_inf on steps with B >= 0.99; declared when the interval excludes 0, a nonlinear
  decoder agrees, and the power check passed.
Regimes: forced fold (B at chance); over-folding (B high, worth low); separation (B high, worth high).
D8 Usefulness: ridge readout on frozen mean states, P* = min P with relative error <= 0.1; kernel theory with
  nothing fitted; y = y_sym + y_diff, alpha = ||y_diff||^2/||y||^2; K_lambda = K_sym + lambda K_diff; optimal lambda
  for a declared task mix. alpha = task worth.
D9 Unfolding subspace U: standing (95% of differing-part variance) or evoked (trajectory minus paired trajectory
  after an informative input). Write strength, holding time tau_U (nudge-and-follow), read strength.
  Prediction tau_U = tau_m. Interventions: swap U with twin's (room flips), ablate U (A -> floor, Q intact),
  block write. Controls: random subspace of equal dim/variance, within-room swap, thresholds, principal angles
  with the map subspace, participation ratio.
D10 Unfolding time t_u: sigmoid midpoint of rho_inf over training checkpoints; width w = 2 s ln 9. Report
  per network, censored if never; per unit of experience; two learning rates for 1/v scaling.

Claims: 1 bound (proved); 2 tightness (fold paper); 3 a fold is a map (fold paper); 4 design rule (fold paper);
5 retention plateau = function of worth alone with threshold v* (open); 6 tau_U = tau_m and ablating U folds
with map intact (open); 7 map first, separation later, t_u ~ 1/v (open); 8 best degree of folding predicted by
kernel theory; does prediction land near it (open). Shared risk for 5-7: optimiser, not objective.

Stages: 1 fold paper (replace current-input limit with exact B; paired path-held-out decoder for every number;
one closing panel: B vs retention for corridor and weak cue). 2 over-folding and development in the two-room
maze (same network; D9 on saved checkpoints). 3 richer worlds, rearing, continuous symmetry.

Guardrails: one learner; one decoder with memoryless and path-identity nulls; every accuracy against ceiling
and floor; predictions declared before training; network is the unit; claims about the learner.


## Interpretation amendment, 31 October 2026

The original specification above remains a historical record. The integrated [research report](../Report/overfolding_study_report.tex) now makes its claim boundaries explicit:

- An exact indistinguishability result requires invariance of the experienced input process, including supplied movement signals, priors, and policy. Local room-interior twins joined by an identifying corridor do not satisfy a global impossibility theorem.
- Finite-horizon sensory equivalence, equivalence under all permitted actions, and reward/control equivalence are distinct. Squared-error forecasting can preserve only conditional means.
- Prediction loss alone does not force forgetting: an optimal predictor may carry additional ignored memory. A compression optimum requires a declared constraint and encoder family.
- A decoder's accuracy, ranking AUC, normalized decoding excess, and mutual information are different quantities.
- Policy changes can alter apparent retention in unchanged networks; learning comparisons require common probes.
- Intrinsic action rewards, extrinsic rewards, and representation-learning targets act at different places in the loop. No intrinsic-policy campaign is represented by these replots.

The exact context/control illustration and replot recipes are registered in the [results register](../RESULTS_AND_IDEAS.md), section 10.11. Existing failed predictions remain failed; this amendment adds no universal worth-retention law.

## Dynamics and circuit extension, 31 October 2026

Section 6 of the [maintained report](../Report/overfolding_study_report.tex) develops the next
mechanistic target: cue writing, trajectory-dependent propagation, and downstream use.
The exact operator derivation, metric/noise assumptions, and four falsifiable hypotheses live
there. This extends the program; it does not replace failed predictions with untested claims.

The saved evidence supports slower contraction along driven map tangents than normal directions
in 40 networks. It does not identify an autonomous continuous attractor. The nominated local
perturbation account of translated-room retention fails its declared criterion in all eight networks.
Cue-controlled heading decorrelation changes sampled constant-input basins while high room
decoding remains; it does not establish a complete online behavioral mechanism. TwoNN dimension
does not count discrete room labels, and its declared absolute dimension clause also fails.
Source hashes and network-level summaries are in `outputs/environment_memory/dynamics_*`.

The four hypothesis families are selective cue transport, occupancy versus directional transition
flow, internal-state gating of writing/persistence/access, and checking behavior that compensates
for bounded memory. Physiological state, intrinsic reward, extrinsic reward, and supervised report
pressure are distinct variables. Proposed tests compare common probes, active versus yoked
experience, encoding versus retrieval manipulations, and content-specific interventions.

Prioritize checkpoint availability and a competent delayed-action positive control before new
training. Then measure cue-to-prediction and cue-to-policy influence at saved learning stages;
compare online and explicitly specified offline regimes; only then compare structured circuits and
claim biological mechanisms from intervention predictions. An occupancy-matched reversal task
can distinguish a state-density scaffold from learned transition flow. All new interventions are
proposals, not completed experiments or authorized cloud launches. Regeneration commands are
in the README; results and exact constructions are registered in section 10.12 of the results register.

## Representational geometry methods, 31 October 2026

Section 7 of the [maintained report](../Report/overfolding_study_report.tex) specifies conditional
probe banks, competing sensory/Euclidean/geodesic/predictive/task geometries, checkpoint
alignment, local noise-aware metrics, cross-condition generalization, update-level deformation
attribution, and selective interventions.
Separate parameter learning, runtime trajectories, and exact reference-model backup indices.

New saved-data reanalysis shows metric fidelity improving in 32/32 topology networks and similar
growth of uncentered kernel participation ratio despite different room-specific separation.
Topology pipeline calibration and alternative readouts are reported separately; the original PCA
assay recovers only 15/45 ideal-code controls. No complete local population trajectories were
found in the bounded inventory, so the new work does not claim their reconstruction or new
cross-checkpoint alignments. Selected high-information maps are not an unbiased population sample.

The exact doorway reference holds coordinates and uniform stationary occupancy fixed while
changing connectivity. Its successor-feature predictions are analyst references with privileged
state targets, not trained RNN results. The next mechanism test should compare these predictions
with common-probe neural geometry, then test content-specific behavioral errors. The full
measurement sequence, controls and distinctions remain in the report; no new campaign is launched.

## Executed local-world pilot, 31 October 2026

The user's subsequent instruction explicitly authorized local training. Section 8 of the
[maintained report](../Report/overfolding_study_report.tex) records the new experiment; the preceding
theory/availability statements refer to the inherited data, not these newly generated checkpoints.
Nine small range-sensor worlds and 54 models now provide 216 complete local checkpoints.
The original four-world cohort was extended with three existing families and then two missing
visual/connectivity controls. All extensions are exploratory and preserve every seed and endpoint.

Predictive training improves held-out sensory loss in all models, and the GRU exceeds its
current-input control in prediction and coordinate decoding in every seed/world pair. This does
not establish a cognitive map: untrained features already solve open-world corner routing; the
branching controller mostly fails; and aliased-world GRUs route worse despite better decoding.
The matched-appearance factorial yields high cross-condition CKA and mixed graph-preference
contrasts. A post-hoc reset-support readout intervention is not a consistent rescue. Full generated
navigation traces are retained for testing more specific access and closed-loop error hypotheses.

Continue from the actual checkpoints rather than reconstructing hidden trajectories from scalar
tables. Task-necessity controls, nonlinear/readout support, long-delay context decisions, agent-led
evidence sampling, needs and intrinsic/extrinsic policy learning remain distinct proposed branches.
The new pilot does not change their status to supported. Reproduction lives in the README and
`outputs/local_worlds/campaign_index.json`; results register 10.14 states the new evidence boundaries.
