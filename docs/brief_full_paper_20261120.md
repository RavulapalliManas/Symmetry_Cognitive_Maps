# What a predictive map keeps: the full paper

Brief for the agents, 20 November 2026 (from the owner). It sits alongside the master spec and takes priority over
it for everything except L4. Read it whole before starting. Ledger: EXPERIMENT_LEDGER.md section 30.

## How to work

Speed and strength matter more than ceremony. The heavy pre-registration machinery (amendments, scorability
rules, budget guards) stays on L4 and nowhere else. For everything here the rule is light: before an experiment
trains, write one short prediction file (predictions/<ID>.json): the direction of the main effect, one primary
measure, and how many seeds. Write it, then train. If a design turns out to be wrong, fix it, say so in the report,
and move on.

Default setup: the original network (500 units, the fold paper's architecture); about 80,000 updates, so every new
result compares directly with the fold paper; 5 seeds; both the random walk and the rodent-like policy wherever the
policy is not itself the manipulation. Train 320,000 updates only where an experiment asks how something changes
with training time.

Compute: run in parallel across every machine given. At L4's measured speed, 25 networks for 80,000 updates take
about 50 minutes on a 4090. Batch conditions with the same input shape into one ensemble; queue everything so no
GPU sits idle.

Show work as it is built: for each world family send a picture (layout, sample frames from each sense, a sample
trajectory) to project7_retention/reports/figures/worlds/<family>.png; for each experiment, its first result plot to
project7_retention/reports/figures/early/<ID>.png. Do not wait for full write-ups.

Dates: 22 November worlds built; 26 November experiments finished; 26-30 November writing; 1 December posted to
bioRxiv. Whatever is not ready by 26 November goes into version 2 of the same preprint, not into a rushed figure.

## The theory through all five parts

A predictive learner builds its map from the stream of observations and actions it experiences, so the map can
tell two situations apart only if their futures differ, given what the animal senses and how it moves. Two
situations are predictively equivalent if, under the animal's policy, every future observation stream is
distributed the same way from both; predictive distance is how different those futures are. Three levels decide
what the map keeps: what can be told apart (senses and policy; predictively equivalent situations must be merged:
the quotient law, the zero point); what is worth telling apart (value: how much a distinction improves prediction);
what learning manages to tell apart (delay: how long after the evidence the distinction pays; L5 found value and
delay combine as a shift, delay raises the value needed). Headline: a predictive map is a quotient of the world by
what the animal cannot tell apart, made coarser by what it cannot afford to learn.

Status, 22 November 2026 (parent, EXPERIMENT_LEDGER.md section 38): the value and delay levels are not supported. Figure 3's split order is untestable at the instrument floor; value is unresolved (0.54 [-0.48, 1.56]); the delay effect on timing does not survive the floor and end-state controls. Current exploratory reading: place codes merge wherever future observations are the same, and an available distinction rides in a small separate code (A2, A3, test 3).

## Part 1. Symmetry, in its kinds and across the senses

Theory: undetectable symmetries give invariance; detectable relabelings (mirror: swaps left and right turns, flips
head-direction sign) give equivariance (codes at mirrored places related by one fixed linear transform);
head-direction harmonics (cos n theta, sin n theta) give the exact quotient by 360/n rotation intersected with the
arena's symmetry (derive in theory/symmetry/); across senses the symmetry that counts is the intersection of the
senses whose breaking evidence arrives within the learner's effective horizon (delay-weighted intersection; the
senses differ in timing, not kind); approximate symmetry is a soft quotient (derive the rate-distortion boundary in
theory/symmetry/: the cue strength, as a function of delay, at which the map switches from merged to separate).

- Y1 Harmonic head direction: C1, C2, C4, C6 arenas x head-direction input n = 1, 2, 4, 6, plus full, absent, noisy.
  Prediction: quotient by 360/n intersected with the arena's symmetry. Measures: PAA, RA, SCI, sRSA; position
  decoding modulo each group.
- Y2 Invariance against equivariance: mirror arena (one axis) and the rectangle with uninformative head direction;
  rotation as comparison. Fit a linear map from codes at places to codes at partners on half the pairs, test on the
  other half, against identity and random pairings; report the map's eigenvalues (one near -1 for a reflection).
- Y3 (central experiment of part 1) Symmetry carried by one sense but not another: vision symmetric (C4 or mirror)
  and one other sense breaks it: a single odour source sampled at sniffs with a lingering trace; a wall texture felt
  only on contact; a floor texture felt continuously; a slow self-motion bias (path integration alone carries the
  break). Also the reverse (vision breaks, touch and smell symmetric). Two noise levels and two sampling rates per
  breaking sense. Prediction: retention of the break lines up on one curve against the ideal observer's delay, not
  against total information. One plot pooling every sense.
- Y4 Approximate symmetry: graded-cue sweep rebuilt with equal structure on both sides, cue strength from zero to
  fully distinct in at least six steps, at two delays; aliasing gap against cue strength with bound and theory curve.
- Y5 Symmetry broken by movement alone: mirror arena with a turning-bias policy at four strengths; C4 arena with the
  rodent home-base policy, home in one corner.
- Y6 Symmetry in time: a loop track traversed both ways with mirrored out and back views, and a linear track run back
  and forth. Measures: direction decoding, outbound-inbound rate-map correlation.
- Y7 Unfolding after a symmetry breaks: train symmetric for 10,000, 40,000, 160,000 updates, then break with a cue
  that pays immediately. Measure time to separate against prior training time.

## Part 2. Geometry

Theory: map geometry follows predictive distance, not physical distance (derive in theory/geometry/ how predictive
distance is computed from the ideal observer for any layout, and its limits for slowly changing views and long
horizons). Competitors: boundary-vector-cell models (distances to walls); successor representation (transitions
only).

- G1 Stretched and doubled boxes (O'Keefe and Burgess 1996; Lever et al. 2009): base square; stretched along one and
  both axes; barrier inserted. Field elongation ratios; fraction of units with second fields.
- G2 Shapes: the Lee et al. 3x3 partition shapes as gridworlds. Rank correlation of predictive-distance, BVC and SR
  similarity matrices with the networks'.
- G3 Predictive against physical distance across every layout family: predictive, Euclidean, geodesic and plain
  visual similarity; partial correlations; prediction on held-out families.
- G4 Size and time: 1x, 2x, 4x arenas and compartments; fixed training time and time scaled to area. Field size
  follows the scenes' correlation length along the path.
- G5 Complex geometries: at least 20 generated layouts; the law predicts which places merge with no geometric terms.
- G6 Terrain: ridged floor against its texture control, touch carrying the slope; field shape relative to ridges.
- G7 Is geometry useful: linear readout of goal direction, goal distance and next shortest-path action from every
  map in parts 1 and 2, and transfer to new arenas, against distance from predictive distance.

## Part 3. The cost of delay, its mechanism, and replay

- L3 and L4 continue as they are. L3's finding goes in the paper: retention is timed from the last view that tells
  look-alike places apart (half-life about 16 steps; about double if counted from any belief update).
- M1 Reach of the learning signal: translated rooms and cue-lag worlds, backpropagation window 0.25x, 0.5x, 1x, 2x,
  4x the original. Retention of delayed distinctions rises with the window; immediate ones do not change.
- M2 Replay-augmented training: interleave online training with offline training on the network's own experience
  compressed in time (skip ratios 2, 4, 8); control: same amount of uncompressed offline training.
- M3 Signal injection: small auxiliary loss predicting the delayed payoff directly from the current state;
  retention against auxiliary weight (learning problem, not capacity).
- M4 Finite data: this is L4d (registered; runs as registered).
- M5 Is what is kept used: translated rooms and matched-information worlds; project the distinction subspace out at
  test time, and patch in the other room's code; loss change at the payoff, position decoding, switch rate, against
  random subspaces of the same size.
- M6 Matched information across senses (S1): doorway cue, lagged visual cue, floor texture, odour, path integration,
  calibrated to equal certainty. Retention follows each route's delay, not the sense.
- M7 Capacity (L6): report-trained against prediction-only networks at 250, 500, 1,000 units.
- P1 Replay between merged places: offline rollouts in the C4 arena, parallel compartments, four-room world; jump rate
  against the aliasing gap, against a null of random targets.
- P2 Replay and horizon: the checkpoint at which replay appears against the one at which the fold appears, across
  every world in parts 1 and 3.
- P3 Replay after a change of state: in the foraging world, switch the internal state and record rollouts (Carey,
  Tanaka and van der Meer 2019).

## Part 4. The naturalistic rung

Build: natural scenes (worlds/scenes.py: 1/f^alpha, alpha = 2; horizontal and vertical orientation excess; sparse
edges and blobs with heavy-tailed contrast; green-like and UV-like channels with upper and lower fields separate;
placed objects, distal cues, stable against variable features; Qiu et al. 2021 statistics where the licence allows,
else published values; report correlation length along the path, predictable fraction, place discriminability
against distance). Rodent movement (policies/rodent.py: home-base state machine with outward tours and faster,
straighter returns; stops with head scans; smooth speed and rotation processes with RatInABox defaults; wall
running; 0.1 m per cell; report speed and turning distributions, time near walls, stop and scan rates, coverage over
time). A compact foraging world (worlds/forage.py, NOT a ForageWorld fork): depleting and regrowing food patches,
water, a home, optional predator near food, interoception (hunger, thirst, fatigue) drifting and reset by
consumption; a scripted homeostatic forager (goes to what it needs most with rodent-like movement, returns home to
rest, flees home from a predator); all senses as in the gridworlds; every hidden variable declared.

- N1 Natural against random scenes (translated rooms and C4 arena; random colours, frozen uncorrelated textures,
  natural textures matched in mean and variance).
- N2 Movement policies (C4 arena, translated rooms, compartments; random walk, rodent-like, without home base,
  without wall running).
- N3 The core results repeated on the naturalistic rung: Y1, Y2, Y3, G1 and the cue-lag delay sweep with natural
  scenes and rodent movement.
- N4 Foraging: home and resources, with yoked prediction-only networks; density against occupancy-matched density.
- N5 Internal state through movement: with and without thirst-driven movement; networks given the state input
  against yoked networks without it.
- N6 Threat (Kim et al. 2015; Kong et al. 2021): remapping by place against the predator's predictive value.
- N7 Shifting water between identical-looking regions; decoding of the current water location against the delay
  between evidence and payoff.

## Part 5. The two regimes seen in animals

Bayesian remapping when the payoff is immediate (Plitt and Giocomo morph track); repeating fields when delayed
(Spiers and Grieves parallel compartments). Our law: repetition depends on delay; the morph result depends on
immediacy; degrading head direction increases repetition (Harland et al.); a cue that makes compartment identity pay
at once should abolish repetition (a proposed animal experiment). Each twin is a gridworld rebuild analysed by the
paper's own statistic.

- A1 Morph track (Plitt and Giocomo 2021): rare and frequent priors; Bayesian model and SR on the same worlds;
  DANDI data on the same axes if the loader is ready.
- A2 Parallel and radial compartments (Spiers et al. 2015; Grieves et al. 2016; Harland et al. 2017): full and
  degraded head direction; plus the proposed experiment: each compartment gets an odour that predicts something
  within it.
- A3 Cue-delay track (Sun et al. 2025): trial-type decoding along the shared segment as it lengthens.
- A4 Four connected rooms (Duvelle et al. 2021): with and without distal cues; decoding against time since entry.
- A5 One network, both regimes: A1 and A2 on one axis, the ideal observer's delay for the distinction at stake.

## Unit types and population structure (every trained network)

Existing classifiers with shuffle thresholds: place, head-direction, boundary and grid-like units; dimensionality,
persistent homology and the room subspace.

## Order of work

21-22 November: build natural scenes, rodent policy, foraging world, and the families for Y3, Y6, G1-G5, A1-A4; send
pictures. In parallel on free GPUs start everything needing no new world: Y1, Y2, Y4, Y5 (random walk), Y7; M1, M3,
M4 (L4d), M5; P1, P2; G1, G3. 23-25 November: Y3, Y6, G2, G4-G7, M2, M6, M7, N1-N7, A1-A5, N3. 26 November: all runs
finish; each part gets a short results summary with key plots, written as findings. 26-30 November: writing; every
number through paper/ macros. 1 December: posted; code, worlds, trained networks and analysis released.

## What each part delivers

A theory paragraph (derivations in theory/); a main figure with three or four panels that test the theory;
extended-data panels; a short methods section. When a part's runs are done, hand over those four in draft.

## Priority update, 20 November 2026, evening (owner)

The paper's story: maps start as the quotient of what the senses deliver (identical inputs give identical states, so
look-alike places are merged before any training), and learning splits that quotient in order of value and delay. The
first half is the zero point; the second half is the contribution.

Status, 22 November 2026: "learning splits that quotient in order of value and delay" is withdrawn (see the note in the summary above). The untrained map is not exactly the quotient: heading-distinguished places start only partly merged (0.02-0.62, ledger section 33), and the step-0 code is current-input decodability.

Six main figures, no more:
1. The quotient as the starting point: the map at initialisation, then learning splitting it; Y1 across symmetry
   kinds and Y2 for invariance against equivariance.
2. What is kept is used, and when: M5's causal tests with L3's clock.
3. The law and its mechanism: L4 with the extended cue-lag sweep, L5 theory overlaid, then M1, M3 and M4 (L4d).
4. Across the senses: Y3 and Y3b.
5. Geometry where views and predictive distance diverge: G3 in rooms, with G1 and G4.
6. The two animal regimes: A1, A2 and both on one delay axis.
Extended data: N1-N3 (robustness), and everything else that is clean. Version 2: foraging (N4-N7, unless its training
route runs by 23 November with clean results), replay (P1-P3), development, routing. Unit types: modest claims only (few
head-direction and almost no grid units in the hidden layer; no claim about cell-type emergence).

For each main figure deliver: the effect size with a 95% confidence interval over seeds; the control that rules out
the main alternative; one sentence stating the outcome that would have falsified the claim. Weak and negative results
go briefly into one limitations paragraph.

Added now: a cue-lag sweep at L = 6, 8, 12, 16, 24, 32 (5 seeds), all scorable, so the delay test does not rest on
three lags.
Checks before any result is called a failure: (1) G3 in open arenas: the correlation between predictive distance and
view similarity; if collinear, report "cannot distinguish", not "failed"; (2) P1's wrong sign: a bug, or a real
avoidance of merged places?

## Priority update, 21 November 2026 (owner)

No cut-off date. Strength over speed: more Vast compute is allowed where it makes a main claim hold up, each launch
still quoted first. Items parked for "version 2" only because of time are reconsidered on scientific grounds: an item
returns if it resolves an objection to a main claim, not to add breadth.

## Status, 23 November 2026 (agent draft for owner review; ledger lines 4099 to 4501)

Paper sections 03, 04, 05, 07 and 08 carry the results below as DRAFT. Every number in them comes from a macro written by
project7_retention/analysis/retention_paper_numbers.py (inputs and sha256 in reports/data/retention_inputs/MANIFEST.json).
This note states no result number; read the numbers in the paper. Section 02 is the owner's prose and was not edited.

What the paper now says. The retention story is a causal measure, the ideal-referenced ratio of the prediction switch,
read within each world. It is ordinal: the registered calibration of the switch failed. Planted finite holds in five worlds make it monotone in the
planted half-life within each world (Q1 passes) and not comparable across worlds (Q2a fails), so the paper makes no comparison
of the ratio across worlds, uses no class bars or labels, and does not group worlds by ratio. The ratio's numerator and
denominator use different anchors. The three loss-arm contrasts pass on matched anchors (odour 8 of 9, seed 28 reverses); this is
robustness on the same networks, not replication. The odour ratios of the published tables are low (the original median reads
about twice as high on matched anchors). The horizon and vision results and the per-world tables use the mismatched denominator. On matched anchors
the registered readings of extended training are unchanged (the wall rise from 160,000 to 320,000 updates is small, not a trend), and
the gated cell is above the original in every pair (values only, no significance claim).
The value account (loss weight and training time as interventions) is exploratory, on two worlds of one geometry with a few
networks per cell. It gives no threshold, and it does not say that value sets retention in general.

Reported together, never one without the other:
- Test 3: the registered primary passes by its letter and the step-0 input carries it (the registration attaches "the hold cost explains the M6 merge" to a pass; we do not draw it). The maps still repeat at the yoked level. Decode-but-repeat was read after scoring (ledger); step-0 r 0.584 (integrator) and 0.542 (yoked), yoked step-0 decoding 0.573 against 0.577. We do not conclude that the merge comes from the prediction objective.
- GRU: the registered S* primary failed; the exploratory ratio rises in the wall and odour worlds while S* barely changes. The two
  measures disagree in two worlds. No claim that gating raises use of the cue.
- Loss arms: the registered threshold rule failed (arm L rose below its threshold, arm E fell); the ratio rise under arm L and
  the fall under arm E sit beside it. The registered decoder-based test reads "shrinks". Three registered tests on fresh seeds
  pass; this is not an independent replication (odour originals bimodal, anchor subsets of numerator and denominator differ).
- Horizon: the registered primary failed (lag-confounded); the fixed-lag secondary, written after the horizon-1 scores, is marginal.
- Extended training: the wall ratio rises (plateau true, floor false); the odour curve is not monotone.
- Colgin twin: the registered primary of setting B failed; setting A was not run.
- Continual learning (registered verdicts by letter): H1 supported; H2 and H3 contradicted; H4 not supported; H5 no predictor
  supported; H6 supported and saturated; H7 supported; the write-versus-hold contrast not separated.
- Figure 3 sweeps, cohort A (registered, run once): the value claim is NOT supported (contrast rises, payoff inconclusive); no
  split-order test passes except contrast A5, which rests on one contrast level and carries the registered salience confound;
  the contrast mixed-model interval is unreliable; the split instrument has a lag-dependent floor and a high false-split rate.
  Post hoc, against a general value account: the highest-contrast world has lower V5 than the payoff world with most views and
  splits more often. The outcome table was bound to tests on 21 Nov (after the original-seed verdicts, before the cohort ones); its 'untestable' row
  (fewer than 4 of 5 networks split in the strongest condition) was added after the original-seed scores and makes cohort cue-lag and
  payoff untestable and contrast testable; it does not cover the value claim. Value pilot: exploratory and descriptive, criterion not
  met (0 of 2 at each level; registered worlds could not be trained). Original-seed contrast stage scored: the same contrast result (A1 rise with the Hessian warning, value claim false, A5 match) and the pooled
  test matches on the original seeds and does not on the cohort (fails to replicate; the 'untestable' row applies to both). Post hoc, the
  contrast result is one level (c144): without it A1 is not a rise and A5 does not match. It is confounded with salience and is not
  evidence for a graded value effect.
- Cohort timing (run once, all networks): validation passes; D no claim; co-primary not claimed (Wald holds 0, Firth excludes it);
  Y3 and Y3b2 secondary meets its rule but delay is confounded with cue type; long-hold inconclusive; Cox secondary meets its rule
  but conditions on S*; no claim that delay slows learning; inheritance not informative; A5 and A6 confirmed by rule over seeds of
  the same worlds (per-world constant predictors). Input-visibility measures, not retention.
- Post hoc and not supported: the cross-world comparison of mean V with the ratio, because the ratio is not comparable across worlds.
- Review corrections of 24 November 2026 (independent review, accepted): untrained ratios are per network (n = 3 per world), and trained and untrained ranges overlap in the Y3 odour, Y3b2 odour and vision worlds; "each hold is learned" is removed. The decoder-based loss-arm test does not agree with the causal result. The junction world has no mean V (not scored). Hold headings now say causal ratio, and the section 04 title says decoder retention. Figure 2: the cohort reverses the exploratory position control and the clock band; online seeds 25-27 share initial weights with exploratory networks, and online 28-29 with store-arm 28-29. The horizon fixed-lag secondary reads "value account supported" (p 0.0496), marginal and post hoc in its lags.
- Cohort figures 2, 4 and 6 (scored once, 23 November, seeds 25-29; numbers are macros \RtHTwo, \RtHFour, \RtHSix, tab:cohort246 in
  section 8). Figure 2: figure claim and late lag confirmed in the store arm (which decides) and the online arm; the position control
  FAILS in both arms (intervals include 0); the log ratio of causal to decoding half-life has an upper end above ln 1.5 in both arms,
  so "same clock" is not supported (the registered same-clock rule needs 6 networks, each arm has 5, so it gives no verdict); the test
  file test_retention_l4.py (registered 892fd762) was not found and was not run. Figure 4: the registered falsifying outcome is met
  at matched bound (matched slope interval includes 0; concordance positive in 2 of 5 seeds, bar 4), so the claim of a delay effect on
  the claim of a delay effect on the decoder score fails there; S2 alone (post hoc, from the cohort table) has a POSITIVE slope, +0.122 [0.088, 0.156], 0 of 5 seeds negative; E3 residual variance met on the cohort, failed on the original seeds; E1 pooled confirmed; sense terms p 0.41 (met on the cohort, failed on the original seeds, p 0.0422); the
  untrained file gives q of untrained networks, not dq. Figure 6: E1, E2, E3, E4, E7 confirmed; E5 FAILED (90% upper end above the margin
  0.0537); E6 not confirmed; same on the original seeds; E7 passes by the seed bootstrap only, the permutation over 6 worlds is p 0.183
  and task family is confounded with delay. Figure 6 has no section in the draft; its verdicts are in the section 8 table only. The
  \texttt{collect} step of Figure 6 imports two modules that its registration does not hash (pomdp/lagged.py, pomdp/matched.py).

Withdrawn, and not results anywhere in the paper: learning splits the quotient in order of value and delay; delay slows
learning; retention-not-acquisition in S2; inheritance of the step-0 code; a latch at acquisition, or any single latch or
attractor mechanism; tracking failure; latent dwell time; readout alignment as a signature; rate remapping; "networks merge
where animals separate" as a blanket claim. S*, the decoder classes and in-range status measure codes visible in the current
input, not retention. The Y3 reading "retention lines up on one curve against the ideal observer's delay" is not shown by the
ratio table: the ratio does not order the worlds by required lag.

Not done: Colgin setting A and the learning-order secondary; the faithful Carpenter twin (the registered T_carpenter_twin on M6 was run and FAILED, 1 of 5 pairs, p 0.969); the registered Figure 5 O1 failed on both seed sets and L4d is unscored; the continual-learning interference
curve; the extended-training extrapolation; intervention 8 (closed, not measurable with three designs). Nothing is PENDING for Figure 3 or for the cohort figures 2, 4 and 6.

Animal comparisons use only CITATION_PROVENANCE.md rows 61 to 66 with the row 63 correction. The Colgin value on the owner's list is
unverified and is not used.

## Writing reference (owner, 21 November 2026)

Model the paper's form on Clark, Martin and Mahowald, "Why is AI-generated language so hard to understand?",
arXiv:2610.29162v1 (read in full on 21 November 2026). Adopt:
- Results headings are claim sentences ("Look-alike places start merged before any training"), not topics or questions.
- The introduction has about four paragraphs:
  1. a concrete instance of the phenomenon (for us, an animal observation);
  2. the gap, posed as a question, then "Here, we ..." in the same paragraph;
  3. the hypothesis and its mechanism;
  4. the numbered hypotheses (H1, H2, ...) in prose.
  No bulleted contribution list.
- Related work comes before the results, as its own section, and ends by stating the gap.
- Each experiment opens with "The purpose of Experiment N is to test Hk".
- Each manipulation or measure subsection ends with one prediction sentence ("We therefore predict ...").
- In a result sentence the claim comes first, then the count or interval, then the figure reference in parentheses.
- Captions run 1-4 sentences: a title sentence, then panel letters, and every symbol and interval type defined.
- Main text uses "we" and present tense, with no displayed equations except where the theory needs them; full methods and
  derivations go to appendices; Limitations is its own short section.
Do not adopt, because our standards are stricter:
- uncorrected multiple comparisons (we use the registered corrections);
- "we speculate" as a default hedge (label speculation once, where it is needed);
- captions without n (n goes in every caption);
- sentences regularly over 30 words.
