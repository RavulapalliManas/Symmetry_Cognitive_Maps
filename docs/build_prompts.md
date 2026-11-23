# Build prompts: what a predictive map keeps

*For a coding agent working inside the fold-paper repository. 18 November 2026.*

*Revised 18 November 2026 after the Stage 1–2 report: head-direction definitions, two lag definitions, the side variable, corrected contrast-sweep expectations, payoff-length and cue-lag sweeps, and the revised matched-information design.*

## How to use this file

Put this file and `what_a_predictive_map_keeps.md` in the repository under `docs/`. The second file is the science; this file is the build. Give the agent the **Standing instructions** once, at the start of the session. Then give it one stage at a time, in order. Do not start a stage until the previous stage's acceptance tests pass and you have read its report.

There are fourteen stages, in four groups:

1. **Foundations:** survey, interface, oracle, scenes, trajectories.
2. **The deciding run and the theory:** longer training, the contrast sweep, the minimal model.
3. **Senses, twins and two networks:** the matched-information test, the gridworld twins, the prefrontal module.
4. **Richer worlds and data:** the continuous arena, the foraging world, the rule analyses, the neural-data comparisons.

Stages 5 and 6 can run in parallel with stage 7 once stage 4 is done. Everything after stage 9 depends on the two-network harness.

Each prompt is self-contained: it says what to read, what to build, how to check it, and what to report. The agent should not invent science beyond what the prompt and `what_a_predictive_map_keeps.md` state. If something is ambiguous, it writes the question in its report and makes the narrowest reasonable choice.

---

## Standing instructions (give once, at the start)

> You are working in the repository for a computational neuroscience project. The project trains small recurrent networks, about 500 units, by next-step prediction of egocentric observations. It asks which hidden variables (position, heading, which room, trial type, internal state, threat, another agent) the learned map keeps, compared with an ideal observer, and what decides that. The scientific plan is in `docs/what_a_predictive_map_keeps.md`. Read sections 3 and 5 of it before writing any code, and reread the relevant section before each stage.
>
> Rules for all work in this repository:
>
> 1. **Do not change existing results silently.** The repository already produces published-poster results (translated rooms, fourfold arena, compass ablation, over-folding pilot). Any refactor must reproduce those numbers within seed noise, and the reproduction is a test you keep.
> 2. **Use the framework the repository already uses for networks and training.** Do not port to a new framework unless a stage tells you to. The oracle and world code may be vectorised NumPy or the same framework as the networks; choose whichever runs batched filtering fastest on one GPU and say why.
> 3. **Everything is config-driven and seeded.** Every run is fully described by one config file and a seed. Results are written under `runs/<experiment>/<config-hash>/<seed>/`. Never overwrite a run directory.
> 4. **Predictions are written before training.** Whenever a stage computes oracle quantities that predict a result, save the prediction to `predictions/<experiment>.json` with a timestamp and content hash before any network is trained on that world. Never edit a prediction file after training starts. Add a new file instead.
> 5. **Write tests.** Every new module gets unit tests. Every stage has acceptance tests, listed in its prompt. Run the full test suite before reporting.
> 6. **Keep memory and compute modest by default.** Default configs must run on a 16 GB laptop with local runs capped near 6 GB RAM. Larger sweeps are configs meant for the RTX 3060 or an L40S, and are marked as such.
> 7. **Report at the end of each stage** in `reports/stage_XX.md`:
>     - what was built
>     - test results
>     - any number that differs from what the prompt expected
>     - every choice you made that the prompt left open
>     - open questions
>
>     Keep it short and factual.
> 8. **Do not add scientific claims.** You build and measure. Interpretation belongs to the researcher.

---

## Stage 0: Repository survey and reproduction

> **Goal.** Understand the existing code and lock in the current results before anything changes.
>
> **Read.** The whole repository. `docs/what_a_predictive_map_keeps.md`, sections 1 and 5.
>
> **Do.**
> 1. Write `docs/REPO_MAP.md`. List each module, what it does, and how the pieces connect:
>     - the network
>     - the training loop
>     - the environments
>     - observation construction
>     - head-direction conditions
>     - trajectory generation
>     - analysis metrics (PAA, RA, SCI, C2-Contrast, DTG, geodesic sRSA, participation ratio, persistent homology)
>     - decoding of room identity
>     - the room-report networks
>     - plotting
>
>     Note anything that is duplicated, dead or inconsistent.
> 2. Identify the configs and seeds behind four results:
>     - **the translated-room over-folding result:** room identity decodable just after the doorway and lost with a half-life of about 14.6 steps; the ideal observer never loses it after seeing the junction
>     - **the fourfold-arena result**
>     - **the junction-contrast pilot:** contrasts 5–80 out of 255
>     - **the room-report result:** a 20–24 dimensional room subspace with position R² about 0.997
> 3. Re-run each from a clean checkout with three seeds. Write the numbers into `reports/stage_00.md` next to the originals.
> 4. Turn each reproduction into a regression test, `tests/regression/`, with tolerances set from the seed spread. These tests stay in the suite for the rest of the project.
>
> **Acceptance.**
> - `docs/REPO_MAP.md` exists.
> - All four results reproduce within seed spread, and the regression tests pass.
> - If any result does not reproduce, stop and report before doing anything else.

---

## Stage 1: The shared world interface

> **Goal.** Every world in the project is produced by one interface, so that worlds, senses, policies and oracles can be swapped without touching networks or analyses.
>
> **Read.** `docs/what_a_predictive_map_keeps.md`, section 5.1.
>
> **Build** a `worlds/` package with these abstractions. Keep names close to these unless the repository already has a convention.
>
> - **`Layout`**: geometry and features of one environment instance. It is built by a `LayoutGenerator` from `(family, params, seed)`, and must be fully reconstructable from those three.
> - **`HiddenVariable`** and **`Registry`**: each declared latent has a name, a value set (discrete) or a range (continuous), a prior, and dynamics:
>     - `static` per episode
>     - `changes_at` (event-triggered, e.g. doorway)
>     - `drifts` (with parameters)
>
>     Position and heading are hidden variables like any other. The registry is the only source of truth for what counts as a hidden variable.
> - **`Channel`**: maps the true state to an observation, with a stated, sampleable noise model and a method returning the log-likelihood of an observation given a state. Channels can be switched off or degraded individually. A channel declares its sampling schedule: every step, or on events such as sniffs.
> - **`Policy`**: produces actions from the agent's state, and optionally from the agent's own network or reward. It is stateful and seeded.
> - **`World`**: combines layout, registry, channels, action set and dynamics. `reset(seed)` returns the true state. `step(action)` returns the new true state, the observation dictionary (one entry per channel) and the efference copy.
> - **`Rollout`** format: a trajectory file holding, per step:
>     - the true state, including every registered hidden variable
>     - each channel's observation
>     - the action
>     - the policy's internal mode, if any (progression, stop, scan, home)
>
>     Use one format for every world (for example npz or zarr) and document it in `docs/ROLLOUT_FORMAT.md`.
>
> **Port** the existing environments onto this interface:
> - the open arenas with one-, two- and fourfold symmetry
> - the annulus
> - the translated rooms
> - the rotated rooms
> - the graded-cue sweep
> - the junction-contrast sweep
>
> Head-direction conditions become channel variants:
> - full
> - one-bit (as already defined in the repository)
> - n-fold harmonic: the input is $(\cos n\theta, \sin n\theta)$, so heading is known only modulo $360°/n$; n = 1, 2, 4
> - noisy
> - absent
> - staged: the full signal plus Gaussian noise whose standard deviation falls from $\sigma_0$ to $\sigma_1$ over a set number of training steps, linearly or exponentially by config
>
> **Add** two new layouts:
> - a square arena with a single mirror axis, its cues placed so the only symmetry is one reflection
> - a rectangle run with an uninformative head-direction signal
>
> **Acceptance.**
> - All Stage 0 regression tests still pass, now running through the new interface.
> - A test confirms every ported world is bit-identical to the old one for the same seed: observations, actions and positions over 1,000 steps.
> - A test confirms `LayoutGenerator` reproduces a layout exactly from `(family, params, seed)`.
> - A test confirms every channel's log-likelihood integrates or sums to one over observations, for a sample of states.

---

## Stage 2: The exact oracle and the seven quantities

> **Goal.** For every hidden variable in every gridworld, compute the quantities that the rules use, before any network is trained.
>
> **Read.** `docs/what_a_predictive_map_keeps.md`, sections 3.1 and 5.9.
>
> **Build** `oracle/exact.py`. It runs the forward filter over the discrete product state (position cell × heading × all declared discrete latents). It uses the world's dynamics and channel likelihoods, and is batched over trajectories. For each trajectory and step, store:
> - the posterior marginal over each hidden variable
> - the posterior probability of the true value
> - the one-step predictive distribution over each channel's observation
>
> Then implement the quantities, each as a function of `(world, policy, n_trajectories, seed)`. Cache the results.
>
> 1. **Bound $B_i$.** The mean posterior probability of the true value of $z_i$ over steps. Also store the mutual information between $z_i$ and the history, estimated from the posteriors.
> 2. **Predictive value $V^{pred}_i(k)$**, for $k$ = 1, 2, 4, 8, 16:
>     - Take the expected $k$-step prediction loss of the Bayes predictor when the belief is modified so that $z_i$ is replaced by its prior. Factorise: $b'(\cdot) = b(\cdot \text{ with } z_i \text{ marginalised}) \times p_0(z_i)$, then propagate forward.
>     - Subtract the same loss with the full belief.
>     - Use the same loss as the network: squared error on the observation vector, or log-loss if the network uses it. Report both if unsure.
> 3. **Delay $D_i$.** The full distribution, not just the mean.
>     - An **informative event** for $z_i$ is a step where the KL divergence from the previous to the current posterior marginal on $z_i$ exceeds ε.
>     - A **payoff event** is a step where the one-step predictive distribution conditioned on different values of $z_i$ differs: the maximum pairwise KL exceeds ε.
>     - The delay is the number of steps from the last informative event to the next payoff event.
>     - Expose ε. Use ε = 0.01 nats as the default, and report sensitivity at 0.001 and 0.1.
>     - Report two lag definitions for every variable. The primary lag runs from the last observation that moved the filter on $z_i$ (the KL rule above), because it is defined for weak, graded channels such as texture and odour. The secondary lag runs from the last observation that distinguishes twin states, which is the rule behind the existing 14.6-step half-life. Both are pre-registered; neither is chosen after training.
> 4. **Precision $P_{i,c}$.** For each channel, the d′ of $z_i$ from one observation, averaged over states where the channel is informative about $z_i$. Also store the fraction of steps on which the channel is informative at all.
> 5. **Task value $V^{task}_i$.** Leave as a stub with the signature fixed. It is filled in Stage 9.
> 6. **Epistemic value $V^{epi}_i$.** Leave as a stub with the signature fixed. It is filled in Stage 12.
> 7. **Predictable fraction.** One minus the ratio of the Bayes predictor's expected one-step loss to the loss of predicting the marginal mean. One value per channel and one overall.
>
> **Write** `scripts/compute_oracle.py`. It takes a world config and a policy config, and writes `oracle/<world-hash>/<policy-hash>/quantities.json` plus the per-step posteriors for a held-out set of trajectories.
>
> **Acceptance.**
> - On the translated rooms, once the ideal observer has seen the junction, its posterior on the room stays at 1.0 for the rest of the visit. Before that it does not know the room: report the fraction of room steps on which it is still uncertain (a development run measured 79%). The analysed latent for over-folding is `side` (room, door and corridor arm), because room alone has no predictive payoff inside the rooms.
> - On a fourfold-symmetric arena with no head direction, the bound on position is at most 0.25 of the way from chance to certainty, i.e. four places cannot be distinguished. Write the exact expected value into the test from the group order.
> - On the junction-contrast sweep, the one-step predictive value rises as contrast squared: 256-fold from 5/255 to 80/255. This is the squared-error loss scaling and is a check on the oracle, not a finding. Report predictive value at k = 1, 2, 4, 8 and 16, and at the prediction horizon the networks are trained with. The sweep only counts as a value manipulation if value at the training horizon rises at least tenfold across it, with bound and median delay fixed within one step.
> - Delay distributions in the translated rooms are reported with their mean, median and 90th percentile.
> - Filtering 1,000 trajectories of 500 steps in the translated rooms runs in under 10 minutes on one GPU, or under 60 minutes on the laptop. If not, profile and report.

---

## Stage 3: Natural scenes and scene descriptors

> **Goal.** Wall, floor and distal-cue content follows natural statistics instead of per-cell random colours, and every world reports the descriptors that say how learnable it is.
>
> **Read.** `docs/what_a_predictive_map_keeps.md`, sections 5.2 and 5.3 (vision).
>
> **Build** `worlds/scenes.py`. It generates wall and floor textures from a seeded generator with these properties:
> - a power spectrum falling as $1/f^{\alpha}$, with $\alpha$ defaulting to 2 and settable
> - orientation anisotropy, with extra power at horizontal and vertical orientations and a settable ratio
> - sparse edges and blobs with heavy-tailed contrast, with the kurtosis settable
> - optional dark-contrast bias
>
> Textures are continuous across neighbouring wall cells, not drawn independently per cell. Cue cards and doorway marks are placed on top as separate objects, each with a position and size recorded in the layout. Distal cues sit on a ring outside the arena at effectively infinite distance.
>
> **Build** the gridworld eye in `worlds/channels/vision.py`:
> 1. A panoramic fan of rays, 300 degrees by default with a settable field of view. Each ray returns texture and distance, with blur growing with distance.
> 2. Sample the render finely enough for 1 cycle per degree, then blur to that acuity.
> 3. Pass the result through a fixed, non-learned encoder: centre-surround and oriented filters at three scales, pooled to a few hundred features, with upper and lower visual fields kept separate.
> 4. Provide two colour channels, green-like and UV-like, with luminance-only as an option.
> 5. Keep the existing simple observation as a legacy channel, so old results remain reproducible.
>
> **Build** `analysis/scene_descriptors.py`. For any world, policy and channel, compute:
> 1. **Correlation length along the path.** Autocorrelation of the channel's observation as a function of distance moved and of angle turned.
> 2. **Predictable fraction.** Taken from the Stage 2 oracle.
> 3. **Place discriminability.** The mean distance between the observation distributions at pairs of places, as a function of the places' geodesic distance.
> 4. **Contrast statistics.** Kurtosis of local contrast, and the fraction of dark versus light contrast.
> 5. **Stability.** The fraction of observation variance due to layout features that are fixed across episodes.
>
> Write the descriptors next to the oracle quantities.
>
> **Run** one small comparison and report it. Train the existing network for a short schedule in the translated rooms with three kinds of wall: per-cell random colours, frozen uncorrelated textures, and natural textures. Report the scene descriptors and the network's prediction loss and position decoding.
>
> **Acceptance.**
> - The generated textures' measured spectral slope is within 0.1 of the set α.
> - The descriptors run on every rung-one world.
> - The comparison shows whether natural textures improve learning over random ones. Report it whichever way it comes out.

---

## Stage 4: Rodent-like trajectories, generated online

> **Goal.** Replace uniform random walks with movement that has rat statistics at three timescales, generated batch by batch during training.
>
> **Read.** `docs/what_a_predictive_map_keeps.md`, section 5.4.
>
> **Build** `worlds/policies/rodent.py`, a hierarchical policy with three levels:
>
> 1. **Home-base level.** A state machine with the states at-home, outward tour and return. The probability of ending a tour and returning rises with the number of stops already made on the tour. Return trips are faster and straighter than outward trips. The home location is a layout parameter; by default, a corner.
> 2. **Progression and stop level.** An alternating renewal process. Stops include head scans: rotations in place with no translation, with settable rate and amplitude.
> 3. **Moment-to-moment level.** Speed and rotational velocity as Ornstein–Uhlenbeck processes. Defaults follow RatInABox:
>     - Rayleigh speed scale 0.08 m/s
>     - speed coherence time 0.7 s
>     - rotational-velocity coherence time 0.08 s
>     - rotational-velocity standard deviation 120 degrees per second
>     - wall repulsion with a thigmotaxis parameter of 0.5
>
> For gridworlds, generate the continuous trajectory and discretise it into the action set: a move when the agent crosses a cell boundary, a turn when its heading crosses a quantisation boundary, a stay otherwise. Document the scale mapping, i.e. how many metres one cell represents.
>
> **Add** a turning-bias variant, which adds a constant to the rotational drift.
>
> **Online generation.** The training loop requests fresh trajectories per batch from the policy instead of reading a fixed file. A fixed file remains an option for exact reproduction of old runs.
>
> **Build** `analysis/movement_descriptors.py`. It computes:
> - speed and turning distributions
> - fraction of time within one cell (or 10 cm) of walls
> - stop rate, stop duration and scan rate
> - home-base strength: occupancy at home, and stop probability at home
> - coverage over time
>
> **Acceptance.**
> - In a 1 m continuous square, the generated speed histogram is fitted by a Rayleigh distribution with scale within 10% of 0.08 m/s, and the speed autocorrelation has a time constant within 20% of 0.7 s.
> - Wall occupancy is higher than under a uniform random walk.
> - Report the oracle's delay distribution for room identity in the translated rooms under the random walk and under the rodent policy. This is a prediction file, saved before any training under the new policy.

---

## Stage 5: The deciding run

> **Goal.** Decide whether over-folding tracks predictive value at fixed delay (economy), or is a limit of training or delay.
>
> **Read.** `docs/what_a_predictive_map_keeps.md`, sections 3.2 (R2, R3) and 6 (R2).
>
> **Write predictions first.** For each world below, save the oracle quantities to `predictions/deciding_run.json` before training: bound, predictive value at each k, delay distribution, precision.
>
> **Worlds.**
> - the translated rooms, analysing `side`
> - the fourfold arena under each head-direction condition
> - the junction-contrast sweep at 5, 10, 20, 40 and 80 out of 255, on the corrected geometry (equal structure on both sides of each junction; see the Stage 1–2 decisions)
> - a payoff-length sweep: the side-dependent views after the exit continue for 1, 2, 4 or 8 steps, at fixed contrast, bound and first-payoff delay. This changes multi-step predictive value without changing amplitude, so value is varied in a way that is not just a reweighting of the loss
> - a cue-lag sweep: one cue, one modality, calibrated to the same information, seen L = 2, 4, 8, 16 or 32 steps before the payoff and out of view at the payoff. This varies delay with information, modality and bound fixed
>
> The random walk is enough for a first pass of this stage. Add the rodent policy once Stage 4 exists.
>
> **Training.** Use the existing network and loss.
> - Train each world four times longer than the original schedule.
> - Save checkpoints on a log-spaced schedule, at least 40 checkpoints from step 0 to the end.
> - Run 5 seeds per condition.
> - Run both the random walk and the rodent policy, so the existing results stay comparable.
>
> **Analyses**, in `analysis/retention.py`, computed at every checkpoint:
> 1. **Retention $R_i(t)$.** Decode each hidden variable from the hidden state with a cross-validated linear probe, trained on one set of trajectories and tested on another, as a function of steps since the last informative event (from the oracle).
> 2. **Aliasing gap** $G_i = B_i - R_i$, using matched trajectories.
> 3. **Half-life $\tau_i$.** Fit an exponential to retention against steps since the last informative event. Report the fit with confidence intervals and the residuals.
> 4. **Split time $T_i$.** The first checkpoint where retention exceeds chance plus three standard errors, sustained for three checkpoints.
> 5. **Gradient signal.** The ratio of the gradient magnitude carried by the room-identity direction to that carried by position, measured as in the existing pilot. Report it per checkpoint.
> 6. **Loss steps.** Detect plateaus and drops in the loss curve and align them with the split times.
>
> **Robustness variants**, on the translated rooms and the contrast sweep only, 3 seeds each:
> - network size 250, 500 and 1,000 units
> - a GRU of matched size
> - the backpropagation-through-time window at 0.5×, 1× and 2×
>
> **Acceptance and report.**
> - Plot retention and half-life against predictive value for the contrast sweep at fixed delay and bound.
> - Plot half-life against training step for the translated rooms.
> - State plainly, with numbers:
>     1. Does half-life rise with predictive value at fixed delay?
>     2. Does half-life keep rising with training, or plateau?
>     3. Do split times follow the predicted order?
> - Do not interpret beyond these three answers.

---

## Stage 6: The minimal model

> **Goal.** An analytical or exact numerical account of when a linear recurrent predictor keeps a hidden binary variable whose predictive payoff is delayed.
>
> **Read.** `docs/what_a_predictive_map_keeps.md`, section 6 (R3). Proca et al. (ICML 2025), *Learning dynamics in linear recurrent neural networks*. Fokam et al. (2026), *How temporal correlations shape memory in linear recurrent neural networks*, arXiv 2609.00420.
>
> **Build** `theory/minimal/`:
> 1. A generative process. A one-dimensional position variable is driven by known actions. A binary hidden variable $z$ is revealed by one observation with precision $d'$ at time $t_0$. After a delay $D$, $z$ changes the observation with effect size $v$, so that predictive value scales with $v^2$. Everything else is noise of variance $\sigma^2$.
> 2. A linear RNN trained by gradient descent on next-step squared error, from small random initialisation.
> 3. Simulations sweeping $v$, $D$, $d'$ and $\sigma$ on a grid, recording the time at which the network's memory of $z$ (decodable from the hidden state at payoff time) first exceeds a threshold.
> 4. An implementation of the per-mode learning equations of Proca et al. adapted to this process, following Fokam et al.'s treatment of memory. Check the simulated split times against them.
>
> **Report.**
> - The phase diagram of split time over $(v, D)$ at fixed $d'$ and $\sigma$.
> - Whether split time depends on $v$ and $D$ separately or only through a combination. If a combination, which one.
> - Where the equations and simulations disagree.
> - Derivations go in `theory/minimal/NOTES.md`, step by step, with every assumption named.
>
> **Acceptance.** Simulations reproduce the trivial limits: no memory when $v = 0$, and no delay effect when $D = 0$. The equations agree with simulation within 10% in the regime they claim to cover.

---

## Stage 7: Touch, smell, self-motion and the matched-information test

> **Goal.** Add the remaining senses with rodent parameters, then test whether retention follows timing or total information.
>
> **Read.** `docs/what_a_predictive_map_keeps.md`, sections 4.2 and 5.3.
>
> **Build** these channels in `worlds/channels/`:
> - **Touch.** A small contact array, left and right, front and back. Per contact it reports distance to a surface within reach (one cell in the gridworld), surface orientation, roughness and slope. Reach is shorter in front than to the sides. It is informative only on contact.
> - **Smell.** A concentration field with diffusion and decay, sampled at sniff events. Sniffs occur at a rate set by the policy's mode: higher during exploration, lower at rest. The channel includes receptor adaptation and a trace that persists after the source is left, with a settable time constant. Sources:
>     - room marks: a uniform room-specific odour
>     - point sources
>     - an optional self-deposited trail
> - **Self-motion.** Linear and angular velocity with multiplicative noise and slow bias. Head scans give angular signal without translation.
> - **Interoception.** Hunger, thirst and fatigue as slowly drifting internal variables, reset by consuming resources. They are declared in the registry.
>
> **Build** `analysis/calibrate.py`. Given a world, a hidden variable, a channel, a target end-of-visit posterior and a policy, it binary-searches the channel's noise until the ideal observer's mean posterior on the true value at the end of a typical visit equals the target. Use 0.9 as the default target.
>
> **Build** the matched-information worlds. Start from the two-room world and remove the junction cue. The door leads to a randomly chosen room with probability one half (a randomised destination), so that every visit starts with room identity unknown; this is equivalent to experimenters placing an animal into a randomly chosen compartment, and is stated as such in methods. Episodes start on the link between the rooms. Room identity then reaches the agent through exactly one route per condition:
> 1. a doorway visual mark seen only on entry
> 2. a lagged cue: the same mark seen L steps before the payoff and out of view at the payoff (for example on the inner face of a wall segment that hides it once the agent reaches the door), with L = 2, 4, 8 and 16
> 3. a room-specific floor texture felt through touch
> 4. a room odour sampled at sniffs, lingering after the room is left
> 5. path integration only, from a known start on the link
>
> Calibrate each condition to the same target. Cue channels are inputs only, not prediction targets, so that the payoff is the same event in every route. As a secondary run, repeat with cue channels included as targets and report it separately. The order of delays across routes is whatever the oracle computes; it is written to the prediction file and not assumed.
>
> **Build** the terrain world: a floor of parallel ridges felt through the slope channel and partly blocking the view, with a control floor whose texture has the same statistics and no relief.
>
> **Write predictions first.** Save each condition's delay distribution and precision to `predictions/matched_information.json` before training.
>
> **Train** the existing network in all five conditions and the two terrain conditions, under the rodent policy, with 5 seeds and the checkpoint schedule of Stage 5.
>
> **Report.** For each condition:
> - the achieved calibration posterior
> - the oracle's delay distribution
> - retention, half-life and split time
>
> Then answer with numbers: does retention follow the delay ordering written in the prediction file, or is it equal across conditions?
>
> **Acceptance.** Calibration reaches the target within 0.02 in every condition. A test confirms that removing the one informative channel in each condition drops the ideal observer to chance.

---

## Stage 8: Gridworld twins of the animal experiments

> **Goal.** Simulated versions of the animal experiments, at the gridworld rungs where the bound is exact, each producing the same quantity as the recordings.
>
> **Read.** `docs/what_a_predictive_map_keeps.md`, sections 2 and 5.7, and the table in 5.7.
>
> **Build** each twin as a layout family plus a policy configuration, with its declared hidden variables and the measurement it produces.
>
> 1. **Stretched and doubled boxes** (O'Keefe and Burgess 1996). A rectangle trained, then tested stretched along each axis, and with a barrier inserted. Measure field elongation, and second fields after the barrier.
> 2. **Four rooms joined by doors** (Duvelle et al. 2021). Four identical boxes in a square with doors between neighbours, run in two versions: with distal cues visible over the walls, and without. Measure compartment decoding against time since entry, and cross-box rate-map correlation.
> 3. **Parallel and radial compartments** (Spiers 2015; Grieves 2016; Pecirno and Keinath). Four identical compartments off a corridor or around a central chamber. Run with full and with degraded head direction (Harland 2017). Measure a repetition index, and representational similarity compared with each agent's transition matrix.
> 4. **Cue-delay track** (Sun et al. 2025). A linear track with near and far trial types identical except for an indicator cue near the start. Measure trial-type decodability along the shared segment at each checkpoint.
> 5. **Morph track** (Plitt and Giocomo 2021). A linear track whose features blend between two environments by a morph value. Run with rare and frequent priors over morph values. Measure remapping as a function of morph value, compared with the ideal posterior.
> 6. **Reward track** (Gauthier and Tank 2018). A linear track with a reward zone that moves between contexts. Measure raw and occupancy-matched field density, and whether units active near reward keep that identity across contexts.
> 7. **Two-goal arena** (Duvelle et al. 2019). Two goals of different value. Measure goal over-representation with and without value modulation.
> 8. **Two-resource world** (Kennedy and Shapiro 2009). Food and water in different places, with hunger and thirst as interoceptive hidden variables. Two task conditions:
>     - foraging, where both resources are plentiful everywhere
>     - retrieval, where the same choice point leads to food on one route and water on the other
>
>     Measure the difference between the hungry and thirsty maps in each condition.
>
> Twins 4–8 need a task demand to be complete. In this stage, build them and train prediction-only networks under the rodent policy. Their two-module versions come in Stage 9.
>
> **Build** `analysis/fields.py`, with:
> - rate maps
> - field detection
> - field elongation
> - a repetition index across compartments
> - occupancy-matched density $\tilde\rho(x)$, i.e. density divided by density expected from occupancy alone
> - cross-environment rate-map correlation
> - representational similarity against a supplied model matrix
>
> **Write predictions first** for every twin, from the oracle.
>
> **Acceptance.**
> - Each twin runs end to end and produces its measurement.
> - A test checks the field detector on synthetic Gaussian fields of known position and size.
> - Report each twin's measurement next to the oracle prediction.
> - Do not compare with animal data in this stage. That is Stage 13.

---

## Stage 9: The two-module system

> **Goal.** A prefrontal network trained by reward, connected to the hippocampal network by a narrow channel, with the controls that make the circuit claim testable.
>
> **Read.** `docs/what_a_predictive_map_keeps.md`, sections 3.2 (R4, R5) and 5.8.
>
> **Build** `models/two_module.py`:
> - **Hippocampal module.** The existing predictive network, unchanged. Its input gains an additive term from the channel.
> - **Prefrontal module.** A recurrent network of 128–256 units, trained by actor-critic reinforcement learning (PPO or A2C; choose and justify). It receives a linear projection of the hippocampal state and, where the world has it, interoception. It outputs action logits, a value estimate and the channel signal.
> - **Channel.** Width k = 2, 4, 8 or 16 by config. It is linear, optionally passed through a nonlinearity. Its output is added to the hippocampal module's input layer.
> - **Three training regimes:**
>     1. **Frozen map.** The hippocampal module is pretrained by prediction and frozen.
>     2. **Separate objectives.** Both modules learn. Hippocampal weights receive gradients only from the prediction loss, and the reward gradient is stopped at the channel.
>     3. **One network.** A single network of matched total parameter count, trained on prediction plus reward, with the loss weight set by config.
> - **Optional threat module.** A third small network receiving threat-relevant input, connected to the hippocampal module through its own channel. Used in Stage 11.
>
> **Fill in task value** in the oracle (Stage 2 stub). $V^{task}_i$ is the expected return of the best policy that can condition on $z_i$ minus that of the best policy that cannot. In small worlds, compute it by value iteration on the belief MDP with and without $z_i$. Elsewhere, approximate it by training two privileged agents.
>
> **Build** `analysis/routing.py`:
> - decoding of every hidden variable from the channel signal and from the hippocampal state, each with the channel intact and with the channel cut (zeroed at test time)
> - the ranking of hidden variables by decodability in the channel, compared with the ranking by $V^{task}_i - V^{pred}_i$ from the oracle
> - subspace analysis: the angle between the subspace carrying a routed variable and the position subspace in the hippocampal state
>
> **Run** the two-module versions of twins 4–8 from Stage 8, plus a continuous-alternation T-maze for splitter coding. Use all three regimes, k = 4 and 16, and 5 seeds.
>
> **Write predictions first.** Save the ranking by $V^{task}_i - V^{pred}_i$ for each world before training.
>
> **Report.**
> - Whether the channel carries the variables predicted, in the predicted order.
> - Whether cutting the channel removes delayed-payoff distinctions and spares immediate ones.
> - Whether the single-network control routes as well as the two modules.
> - For the reward track and two-goal arena: raw and occupancy-matched density in the prediction-only network, the yoked network (see Stage 12) and the two-module system.
> - For the two-resource world: the hungry-versus-thirsty map difference in foraging and in retrieval.
>
> **Acceptance.**
> - The reinforcement-learning agent solves each task above a stated performance threshold. Report the learning curves.
> - The channel-cut test is implemented as a test-time intervention and leaves weights unchanged.

---

## Stage 10: The continuous arena

> **Goal.** Continuous space and continuous time with rodent senses, a particle-filter oracle and a continuous-time network, plus the twins that need continuous geometry.
>
> **Read.** `docs/what_a_predictive_map_keeps.md`, sections 5.3, 5.5 and 5.6 (rung three).
>
> **Build** `worlds/continuous/` on RatInABox, using it for environments (polygon walls, holes, objects) and for movement. Wrap it in the Stage 1 interface. Port the Stage 4 hierarchical policy so that RatInABox's motion is the moment-to-moment level.
>
> Add the senses:
> - **Vision.** A 2.5D ray-cast at rat eye height, with walls having height, occlusion and parallax, blur to 1 cycle per degree, and the Stage 3 encoder.
> - **Whiskers.** Short contact rays.
> - **Smell.** A continuous odour field.
> - **Self-motion and head direction.** As in Stage 7. Head direction can optionally integrate self-motion and correct itself from landmarks.
>
> Each channel samples on its own schedule:
> - vision every simulation step
> - touch in whisk cycles at 4–12 Hz during exploration
> - smell at sniffs, at 4–12 Hz during exploration and 1–3 Hz at rest
>
> Between samples a channel holds its value or reports nothing, set by config.
>
> **Build** `oracle/particle.py`, a particle filter with the known models. Report every quantity with Monte Carlo error. Port only what the twins need to a faster implementation if RatInABox is the bottleneck.
>
> **Build** a continuous-time network, `models/ctrnn.py`:
> - a leaky rate network with time constant τ, integrated with step dt much smaller than τ
> - prediction of the senses Δ ahead, with Δ in seconds
> - backpropagation-through-time truncated at a fixed duration
>
> **Twins** at this rung:
> - Duvelle's four rooms
> - parallel and radial compartments
> - Lee et al.'s 3×3 partition shapes: reproduce the published set of shapes
> - figure-8 and W-track alternation mazes for the two-module system
> - stretched and doubled boxes
>
> **Acceptance.**
> - **Step-size convergence.** Halving dt changes the trained network's position decoding and room retention by less than seed spread.
> - **Matching to the discrete network.** A continuous-time network matched to the discrete one on (τ, Δ) reproduces the translated-room over-folding result within seed spread, or the difference is reported with numbers.
> - The particle filter's bound converges as particles increase. Report the curve.

---

## Stage 11: The foraging world

> **Goal.** A world with needs, resources, a threat and other agents, where the rules are applied without refitting.
>
> **Read.** `docs/what_a_predictive_map_keeps.md`, sections 4.3, 4.4 and 5.6 (rung four).
>
> **First, decide and report.** Read the ForageWorld code and licence (Simmons-Edler, Badman, Rajan et al., NeurIPS 2025, built on Craftax). Report:
> - whether its observation model can be replaced with the project's channels
> - whether its internal-state code can be reused
> - whether the licence allows modification
>
> Recommend either forking it or building a smaller JAX foraging world with the same features. Wait for the researcher's decision before building.
>
> **Then build**, whichever route is chosen:
> - Food patches that deplete, and water.
> - Hunger, thirst, fatigue and health as interoceptive hidden variables, with homeostatic reward: reward is the reduction in distance of internal state from its setpoint.
> - A home burrow.
> - The project's rodent-like channels replacing any symbolic view.
> - Every latent declared in the registry: patch states, water location, predator presence and position, home location, region identity, other agents' positions.
>
> Demands are separate configs, added one at a time:
> 1. **Shifting water.** Water moves between visually identical regions.
> 2. **Threat.** A predator appears near food and pursues in line of sight. The threat module from Stage 9 is enabled.
> 3. **Demonstrator.** A second agent whose choice predicts where reward is, plus a control mover of identical appearance with no link to reward.
>
> **Build** the empirical-ceiling oracle. A large sequence model receives the full history and ground-truth labels and is trained to decode each latent; its accuracy is the ceiling. Predictive value comes from held-out loss differences between predictors given and not given the latent. Task value comes from return differences between privileged and unprivileged agents. Label every rung-four result as relative to a ceiling, not a bound.
>
> **Acceptance.**
> - Agents survive and forage above a stated threshold in each demand configuration.
> - The ceiling decoder recovers each latent above chance where the latent is in principle observable.

---

## Stage 12: Analyses for drift and intrinsic value

> **Goal.** The measurements for rules R6 (drift) and R7 (intrinsic value), including the yoked design.
>
> **Read.** `docs/what_a_predictive_map_keeps.md`, sections 3.2 (R6, R7) and 4.5.
>
> **Drift.** `analysis/drift.py`. After a network's loss plateaus:
> 1. Continue training with a small learning rate on fresh trajectories for a long period.
> 2. Measure each unit's tuning change per unit time: rate-map correlation, and change in decoding weights.
> 3. Regress drift rate on the predictive and task value carried by the unit's tuning. Each unit's contribution to decoding a variable times that variable's value gives the value carried.
>
> Run on the reward track and the two-resource world, in both prediction-only and two-module versions.
>
> **Curiosity policy.** `worlds/policies/curiosity.py`. The intrinsic reward is the agent's own prediction error, or disagreement across a small ensemble of predictors; implement both. The policy is trained by reinforcement learning on this reward.
>
> **Epistemic value.** Fill in the oracle stub: $V^{epi}_i$ is the expected reduction in ensemble disagreement, or in posterior entropy over environment parameters, from resolving $z_i$.
>
> **The yoked design.** For every curiosity-driven network, record its exact trajectory stream. Train a prediction-only network of the same architecture on that same stream, from a different initialisation seed. Do the same for homeostatic agents in the two-resource world. Compare the pair's retention, split order and occupancy-matched density.
>
> **Report.**
> - The drift regression, with coefficients and confidence intervals.
> - For each yoked pair, the differences, and whether they exceed the spread between two prediction-only networks trained on the same stream with different seeds.
>
> **Acceptance.** A test confirms the yoked network receives a byte-identical stream to its partner.

---

## Stage 13: Comparisons with neural data

> **Goal.** Load the public datasets, compute the same quantities as the twins, and compare.
>
> **Read.** The Combined plan tab, section "Neural data for comparisons", and `what_a_predictive_map_keeps.md`, section 5.7.
>
> **Build** a loader for each dataset in `data/`. Each loader:
> - downloads to a local cache
> - documents the source, licence and version
> - converts to a common format: spikes or event rates per cell, position, head direction where present, time, session metadata
>
> Datasets, in order of priority:
> 1. Duvelle et al. 2021, EBRAINS doi 10.25493/7NJQ-ANH
> 2. Lee et al. 2025, Zenodo record 14867736, with code at github.com/jquinnlee/georepca1
> 3. Sun et al. 2025, Janelia figshare doi 10.25378/janelia.27273552 (start with the processed files, not the 1.56 TB raw data)
> 4. Plitt and Giocomo 2021, DANDI 000054
> 5. Jadhav lab CA1 and prefrontal recordings, DANDI 000447 (download early; the page notes NIH review)
> 6. Kong et al. 2021, Dryad doi 10.5061/dryad.2z34tmpn0
> 7. Kinsky et al. 2020, Mendeley 10.17632/2twf9f834v.1
> 8. Fischler-Ruiz et al. 2021, Mendeley 10.17632/62zmrvt6jy.1
> 9. Bjerknes et al. 2018, NIRD doi 10.11582/2018.00003
>
> **For each dataset:**
> 1. Compute the twin's quantity with the same code path used on the networks (`analysis/fields.py`, `analysis/retention.py`, `analysis/routing.py`).
> 2. Fit the movement model of Stage 4 to the dataset's tracking, and rerun the twin with those parameters.
> 3. Produce a comparison figure: network against animal, with seed spread and animal spread.
> 4. Where the dataset is the benchmark for a competing model, compute that model's prediction too:
>     - boundary-vector-cell models and the successor representation on Lee et al.
>     - the successor representation on the compartment data
>
> **Report** each comparison with numbers. Note where the animal data are too sparse for the quantity. Duvelle's sessions have about 15–30 cells, so pool sessions or use population-vector correlation per time bin.
>
> **Acceptance.** Each loader has a test on a small cached sample. The common format is documented in `docs/DATA_FORMAT.md`.

---

## After the stages

When stages 5, 7 and 9 have reported, the researcher decides which rules held and which did not, using the refutation criteria in section 3.2 of `what_a_predictive_map_keeps.md`. Stages 10–13 then proceed with the rules that survived. The agent does not make that call.