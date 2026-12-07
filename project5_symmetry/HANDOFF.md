# HANDOFF — project5_symmetry

## Current handoff, 2 December 2026

Start with the [experiment ledger](../EXPERIMENT_LEDGER.md) and the [research program](program/PROGRAM.md). The paper asks how learning changes the geometry a new task can reuse. The sensory-objective intervention gives the most direct evidence. Rooms distinguish information the inputs permit from what the network retains and uses. Wall studies test how reuse depends on the goal family and on whether the readout receives new labels.

### What fails under reflected prediction targets, 3 December 2026

[Ledger §§166–167](../EXPERIMENT_LEDGER.md) tested left–right structure in each §152 goal prediction. In the affected quarter-turn rooms, median left–right correlation was 0.026 with a source-trained reader and 0.925 after fitting a reader to locally labelled positions. All eight reflected-target pairs improved on different held-out locations. The shared-target arm scored 0.924 and 0.926 and the reservoir 0.375 and 0.859. The unaffected copy in the reflected arm remained near 0.93 with either reader. The large loss is in cross-room reuse; recovery here requires local labels. The forecast-specific comparison in §164 remains open. [Readout results](/Users/manasvenkatasairavulapalli/Documents/ChatGPT/pFCHippocampus/output/reanalysis/local_readout.csv).

### Individual transferred goal maps, 3 December 2026

[Ledger §165](../EXPERIMENT_LEDGER.md) checks the individual position-averaged maps behind §163. Out of 48 rotated goal maps per run, the median count passing the midpoint error, spatial shape and constant-baseline checks was 17.5 under joint forecasting, 6 under vision-only forecasting and 17.5 in the tuned same-input reservoir. All eight joint-versus-vision pairs increased. This archived reanalysis supports the registered §164 comparison with reconstruction and reservoir on new lineages. [Per-map results](/Users/manasvenkatasairavulapalli/Documents/ChatGPT/pFCHippocampus/output/reanalysis/goal_maps.csv).

### What is verified

- Ledger §163 completed on Vast and independently rebuilt all 138,240 score rows from saved point predictions. The Mac archive passed its manifest. Vast confirmed release of rental 63517399. [Results and run record](../outputs/environment_memory/reference_frame_transfer/archived_s4_63517399/recount.json)
- Across all eight archived lineages at matched source fit, joint forecasting of conflicting odor increased visually aligned target error by 0.410 and reduced odor-aligned target error by 0.480 in median paired normalized squared error. The even copy where the goal rules coincide changed by 0.009. Joint forecasting scored almost equally under the two rules. A same-input tuned reservoir had comparable odor error. The result shows reduced visual preference relative to vision-only forecasting. A learned odor-selective advantage remains open. [Evidence and limits](../EXPERIMENT_LEDGER.md)
- Both drafts report the §163 outcome with its archived-lineage and reservoir caveats. The main text also reports that current-view reconstruction gave lower matched squared error in both arenas, while next-view prediction gave stronger quarter-turn goal shape. Those reconstruction controls used vision alone. [Editable draft](Report/elife/main_best.tex) · [eLife draft](Report/elife/main_best.pdf) · [Full preprint](Report/biorxiv_full/main_with_supplement.pdf)

### Next discriminating test

Ledger §164 registers three fresh recurrent arms. Within a seed, all share the same inputs, initialization and training budget. All forecast the next view. The auxiliary head is unused, reconstructs current odor, or forecasts next odor. A tuned same-input reservoir is the fourth comparison. The final checkpoint uses new goal fields and a matched source-only readout. The stronger claim requires the relative crossover, a positive odor preference, and lower odor error than both reconstruction and reservoir under the registered gate. [Confirmation code](analysis/sensory_correspondence/reference_frame_confirmation.py) · [Ledger](../EXPERIMENT_LEDGER.md)

Python compilation, Bash syntax, fresh field and fold checks, the risk fixture and source-bundle checksums passed. The next rental milestone is a two-update smoke on excluded seed 164001. It checks the auxiliary targets, paired input tapes, CUDA memory and output path. The twelve reserved lineages remain untrained. [Vast source bundle](../outputs/environment_memory/reference_frame_transfer/confirmation_preflight/)

### Operations

Use Vast for compute with a current quote and explicit approval for each launch. Keep code, configs, result tables, logs, figures and manifests on Mac. Use RunPod network storage for retained checkpoints and large datasets. Verify an authorized current storage route before confirmation. The historical RunPod notes give access conventions, with no verified current endpoint. The scoped Mac folders measured about 31 GiB, with 629 GiB available on the volume. CPU Angad is retired.

The earlier handoff follows for completed experiments and original artifact locations. Its cloud and storage notes are historical.

## Prior handoff, 30 November 2026

### Odor conflict, transfer and the readout kernel, 1 December 2026

The main narrative uses five figures. Symmetry and rooms establish the input bound. Matched-source transfer and shared-versus-reflected training lead into the odor conflict prediction, measured Fourier mode and state intervention. Orthogonal realignment uses supplied position pairs and is supporting evidence. Full cue and room assays, training timescales, boundary and doorway results, navigation, and the two-cue prediction are in Supplementary Information. The current full preprint is `Report/biorxiv_full/main_with_supplement.pdf`.

Source-row reconstruction used all eligible held-out goal-by-split cases and averaged within seed before contrasts. In half-turn and quarter-turn arenas, respectively, conflicting joint forecasting reduced shape by 0.154 and 0.279 relative to the same inputs with visual forecasting. Rotation-mode files reproduced 9.2% and 11.9% in the joint condition vs 0.043% and 0.028% in the view-only condition. The independent intervention contrasts reproduced increases of 0.155 and 0.313 in shape and decreases of 0.157 and 0.276 in error (8/8 per arena). The measured-kernel shuffle comparison reproduced 591/592 at relative ridge 0.001 and 495/592 at 0.00001. Same-forecast codes with an unconstrained second coordinate can have either identical source–target Gram blocks or zero cross-region kernel. This falsifies unrestricted target-only prediction of the spectrum or transfer. A prospective test of a stronger hypothesis needs an explicit state-selection rule and new lineages.

The public Harland CA1 pilot, recorded as HPT-20261201 in the experiment ledger, tests population readout on paired compartment maps. Intact neuron identity beat a shuffle in all 40 rat-day/layout averages, but each exceeded unit error. The new result is supplementary. The previously registered memory-subspace test failed. The finite cue edit and exact cue-to-output construction motivate a trajectory-specific test on held-out perturbations. Converged architecture comparisons, scaling, continuous arenas and policy-generated experience are still open. The archive contains 30,000-update GRU, LSTM and transformer comparisons and is evidence only at that budget.

### Hidden value change at a matched feedback budget, 1 December 2026

Ledger §162 gives all frozen checkpoints the same online value labels without telling the readout when, where, or in which direction the goal changed. A shared sequential readout passed the 8-label detection gate in two doorway cohorts (AUROC .84), and failed in end detour because of false alarms. A single corrupted label also triggered many alarms. PCs 17–40 reduced 8-label change error from .962 to .859 against the leading twelve in the main cohort; all eight parents in each cohort improved. Equal-rank alternative bands provided similar gains, and the tuned reservoir matched the trained predictor (.857 at eight) and did better at sixteen. Continuous updating performed similarly or better on change estimation. This tests adaptive readout of frozen, position-averaged features, with no native recurrent reward inference claim. Records are in `outputs/environment_memory/hidden_goal_change` and `project5_symmetry/analysis/hidden_goal_change`.

### Zero-shot transfer versus learning a local value change, 1 December 2026

Ledger §161 uses frozen wall states and paired changes that are identical on the source. The sign-paired error separates correction of the previous goal prediction from learning the target change. PCs 17–40 hurt fixed transfer yet improved correction with 16 new labels in 8/8 parents in each of three cohorts, including the end-detour layout. In the held-parent doorway test, adding the band reduced median change error from .881 to .587. Both equal-rank controls lost under the frozen gates. The open-trained sibling performed similarly and the tuned reservoir was better, leaving a predictive-training benefit unverified. A target-only reflection verified that a frozen source prediction uses cross-region alignment while the sign-paired correction depends on within-target geometry. Tests use synthetic fields with known target context. The paper and supplement incorporate the analysis, code and data in `project5_symmetry/analysis/direction_flexibility` and `outputs/environment_memory/direction_flexibility`.

### Input-free replay and matched forecast horizon, 1 December 2026

Ledger §160 compares matched one- and five-step objectives in the transparent doorway and open arena, with 48 forks from 12 saved parents. After the same cue, the test recurrently updates for 16 steps with every external channel cut. Five-step training reduced held-out fifth-frame error from 0.1432 to 0.0358. In blocked-row cues it tracked the exact expected image and acquired wall-specific signal in all 12 pairs. Hard route decoders failed on real wake continuations, so their zero offline counts cannot exclude latent replay. The separate soft score passed wake validation. It shifted toward doorway connectivity relative to open-trained peers in 11/12 five-step pairs and still favored open connectivity overall. Keep the distinction between the geometry of expected futures and sampling a legal path. Code and artifacts are in `project5_symmetry/analysis/doorway_replay` and `outputs/environment_memory/doorway_replay`. The manuscript and supplement report the result, including Supplementary Fig. S35. All compute was local.

### Fresh doorway replication, direction-specific edits and time-resolved probes

Ledger §159 adds 12 new training lineages. At matched source fit, the rank-12 doorway advantage reversed on the prespecified disjoint single goals (reservoir wins 12/12) and appeared on new mixtures (wall-trained wins 12/12 on error and detour shape). Shifting both mixture centers three cells deeper into the source reverses the paired advantage in all 12 seeds while preserving target field shape. Target-only edits isolate the cost of PCs 17–40, which carry about 1.46% of source variance but have stronger stable target variation. Independent target banks, norm-preserving shams, exact source-fit reanalysis and complete denominators are archived. Fresh trajectories show rapid decay of a one-command trace under identical post-event inputs and poor eight-step continuation when models feed back their own image predictions. This is action-clamped feedback, with no animal replay claim. Paper and supplement are rebuilt. Code and artifacts are in `project5_symmetry/analysis/wall_directions` and `outputs/environment_memory/wall_directions`.

### Boundary learning, source-only goal transfer and the sensory-mode intervention

Ledger §158 keeps the wall-trained features and compares frozen readouts on 24 new goal fields from labels on one side only. At matched source fit, native targets lose to an equal-width source-tuned reservoir by +0.854 and +0.862 normalized error in end-detour and doorway layouts (all 8 pairs each). Identical-history controls and the shared-source open-field counterfactual constrain the interpretation. An exploratory common-source-match analysis finds a local advantage for the learned doorway representation under 12-PC readouts, including a better detour-specific coefficient. Separate split-bank geometry shows that about half the learned transparent-boundary gap lies outside the leading parent PCs. An archived sensory-mode intervention improves fixed goal readouts only when it corrects the conflict-relevant direction, using oracle correspondence. Full artifacts and verification are in `outputs/environment_memory/wall_goal_transfer`. Code is in `project5_symmetry/analysis/wall_goal_transfer`. The main paper and supplement incorporate these comparisons while keeping the distinction between frozen readout and real-time planning.

### Sensory-only transfer and the rotation-mode explanation

Ledger §§155–156 test fresh width-128 networks trained with actual sensory targets and no position teacher. Sensory learning beats initial and reservoir controls at matched source fit. Reconstruction also transfers and has lower matched squared error. Joint prediction of a conflicting odor channel selectively harms reuse in the odd copies and preserves an alternating mode. The named manuscript now uses 28 audited print figures in `Report/elife/figures/publication`. The companion supplement uses 21 reviewed figures in the same folder's `supplementary` subdirectory. Artifacts and rebuild checks are in `outputs/environment_memory/sensory_correspondence`.

### Boundary cues, passability and matched histories

Ledger §157 compares open paths, permeable markers, transparent walls and visible walls in two layouts, with all 64 local continuation runs completed. Blocking strengthens stationary next-view forecasts even without a visible cue. Most of the doorway detour rank appears immediately with the changed histories. With histories identical across checkpoints, learning adds a small native gap across the barrier and little consistent detour ordering. Isomap returns structure on a flat known control and is descriptive here. Code is in `project5_symmetry/analysis/wall_manifold` and checkpoints, results and the latest 24-figure audit are in `outputs/environment_memory/wall_manifold`.

### Fresh equal-width objective intervention

Ledger §§151–153 now document the local intervention and fresh balanced-fold replication. Predicting common future features improved native source-only goal transfer in both full-heading arenas at matched source accuracy, with all downstream target copies unlabelled. In the fourfold arena the reflected training control lost transfer only in the two copies where correspondence changed. Width was 128 in all models. Twelve-dimensional diffusion and Isomap agree with full-state twin ranks, with uneven nonlinear graph coverage in the controls. The harder teacher-orthogonal comparison failed the source gate and stays exploratory. The manuscript and two new figures include these outcomes. Source files are `project5_symmetry/analysis/correspondence_objective`; outputs are `outputs/environment_memory/correspondence_objective`. §154 adds the source-only manifold test. Diffusion and Isomap predict the native result from an independent all-copy atlas, while their source-only projections lose some native goal shape. The reflected arm changes odd-copy horizontal directions more strongly than local edge lengths.


### Local results after the program-record export

The working manuscript **What a Predictive Map Keeps** is `project5_symmetry/Report/elife/main_best.tex` and `main_best.pdf`. The bioRxiv draft referenced below is a distinct document. Local checkpoints supported a new analysis despite the loss of access to cpu-angad. Ledger §§147–150 cover diffusion geometry, source-matched transfer, target-only realignment and the synthesis. New scores and state arrays are in `outputs/environment_memory/pca_copy_transfer`, with analysis code under `project5_symmetry/analysis/pca_copy_transfer`.

All six checkpoint-by-arena source fits matched the tuned reservoir within the frozen gate. Training improved target squared error, yet every late network transferred worse than every reservoir draw in its own arena. Target shape improved across a half-turn and deteriorated across quarter-turn copies. A top-12 PC alignment intervention fit to paired positions restored shape in all eight trained lineages on new goals and paths, with fixed readout and unchanged target distances. The paired-position assumption and exploratory use of archived training lineages limit the conclusion. The paper uses the rooms and the recounted cue-weight intervention as independent tests of retention. Next test: new lineages with an equal-width filter and prospective manipulation of the learning signal for correspondence.




### What the owner wants now

- The owner wants a paper of Nature quality, posted calmly on bioRxiv, with no slop and no deadline.
- The subject is representational geometry, the question Levenstein asked. Comparisons with the brain are made at the level of learning principles, not exact correspondences.
- The owner's latest direction is that the current paper uses too little of the program. They want it rebuilt from the whole record since spring 2026: the ledger, `project5_symmetry/RESULTS_AND_IDEAS.md`, the local git history (2,926 commits, all branches) and the data on cpu-angad. The owner believes there are 3 or 4 strong stretches of work that should carry the paper. Find them, represent them faithfully, and test them where they are untested.
- The owner wrote that their predictions and expectations were not communicated well. Ask the owner for their predictions before declaring a result a postdiction.

### Standing rules (also in `~/.claude/CLAUDE.md`)

- Vast.ai: ask before every launch, and quote the offer, the hours and the total. The overnight pre-approval ($10) is spent or closed: $2.13 was used.
- cpu-angad: run with nice 19 and 4 threads, keep peak memory under 2 GB, and allow one writer per output file.
- No AWS and no new GCP resources. Do not commit unless the owner asks. No AI attribution.
- Register every analysis in the ledger before you compute it. Append under an fcntl lock, because several writers share the file. Validate every instrument on a known answer first.
- Use flight-manual (ASD-STE100) English and established terms only.

### Where things are

- The overnight folder on cpu-angad is `~/symm/results/project7/overnight_20261130/`. It holds:
  - `RULES.txt`, the agent rules;
  - `claims_v3.txt` and `claims_v4.txt` (v4 is current);
  - the agent outputs: `atlas/`, `baselines/`, `gates_rats/`, `mltheory/`, `compneuro/`, `vast/`, `reservoir/` (with `wide/` and `a3/`), `verify/`, `figures/`;
  - `review_v3/`, the four blind reviews;
  - `versionB_backup/`, the paper before the rewrite;
  - `paper_v4/`, a copy of the rewrite.
- The atlas `atlas/branch_atlas.txt` lists 368 branches since 1 April 2026, each with a proposed destination. `atlas/paper_architecture.txt` holds a proposed structure that predates the overnight results.
- The synthesis folder is `~/symm/results/project7/synthesis_20261130/`, briefed by `READER_BRIEF.txt`. Eight read-only readers were started on 30 November and write there:
  - `ledgerA.txt` to `ledgerE.txt`, which cover ledger lines 1–1649, 1650–3206, 3207–4817, 4818–5829 and 5830–end;
  - `register.txt`, which covers RESULTS_AND_IDEAS, PROGRAM, KEY_RESULTS_BY_AUDIENCE and BIOLOGY_LEDGER;
  - `datainv.txt`, the data inventory of cpu-angad (`/mnt/data` holds 1.7 TB used and 302 GB free);
  - `githistory.txt`, the git history by phase.

  All eight readers finished. Their full reports are copied verbatim in the appendices A3 to A10 below.
- The planning files from 29 November are in `~/symm/results/project7/planning_20261129/`. They hold the R1–R5 program, six simulated reviews, three literature briefs, the animal survey and the analysis map.
- The paper is `project5_symmetry/Report/biorxiv_updated/main.tex` and `supplementary.tex`. Its title is "What predictive learning adds to a cognitive map beyond its input". It has 11 pages plus a 9-page supplement, builds with `latexmk -pdf` and has 0 undefined references. Its figures are `figures/v3_fig1–5.pdf` and `v3_ed1–6.pdf`, made by `overnight_20261130/figures/make_figures.py` on cpu-angad. Do not use `compile_report.sh preprint`, because it overwrites `supplementary.tex` from the eLife copy. The folder is untracked in git.

### What the overnight work found (ledger 136–142, numbers recounted in 142 unless noted)

- **R1, the quotient: undecided.** Merging poses that have identical input histories holds for any filter of the input, trained or untrained.
  - On paths 200–319, an untrained leaky echo state network (LESN) of 8,000 units matched the trained separation: 0.961 against 0.961.
  - On fresh paths 320–399 it did not: 0.944 against a bar of 0.947.
  - A trained 500-unit network reads 0.963, against 0.881 for an untrained one of the same width.
  - A PCA of the wide LESN to 500 dimensions reads 0.948, which is within seed spread.
  - Source: ledger 141 and its amendments 2 and 3. These were not recounted by 142.
- **R2, "present at step 0": failed.** Step 0 adds nothing over the raw input, in 0 of 20 worlds (ledger 137).
  - Training is not lazy: 0 of 85 networks are lazy, and CKA to step 0 is 0.364.
  - Seeds converge, from a cross-seed CKA of 0.661 to 0.977. This has no untrained control.
  - The 85 networks come from only 25 distinct starting weights (ledger 136, recount 142).
  - No global-geometry instrument passed its known answers (ledger 138 A).
- **R3, view-change spacing: failed.** It is a property of the input in 36 of 36 worlds. The magnification measure also failed 2 known-answer checks (ledger 137, 138 B).
- **R4, the rigid translation: not specific to the room.**
  - A random held bit also gives a translation fraction of 0.985–0.993. This rule was confirmatory, on fresh networks (ledger 140).
  - The measure is already high at step 0, at 0.82–0.89.
  - Raising the view-loss weight 10–338 times with no head holds nothing, 0 of 15 (confirmatory).
  - Low et al. 2023 own the aligned-map idea.
- **R5, rats against models: holds, but only qualitatively.**
  - Harland repetition: 8 of 9 rats lie above their shuffle. The excess is 0.237, with a bootstrap interval over rats of 0.146–0.342.
  - Holding: 7 of 7 Harland rats and 5 of 5 Duvelle rats keep identity.
  - Every model that learns from inputs alone loses the room at the door: RNN 0.021, CSCG 0.062.
  - The matched rat-network estimator failed its gate.
  - The registered Duvelle verdict is decay (−0.062). The post hoc correction gives −0.026, undecided.
- **The surviving principle: prediction erases a context it rarely pays for.**
  - Untrained leaky cells hold the room, and prediction training removes it.
  - Continued prediction training erases a room that a report head installed, in 6 of 6 networks (ledger 76).
  - An ideal observer keeps the room.
  - It is open whether this is the optimum of a limited network or a failure of search.
- **Reviews.** Four blind reviews, in the styles of Fiete, Klindt, Rajan and Levenstein, all asked for major revision. The rewrite answers each major point. Their central idea is that a predictive learner should merge histories with identical futures (causal states), not identical pasts.

### The four strongest stretches across the whole record (synthesis of 30 November)

The synthesis files cover ledger parts A to E, the register, the data inventory and the git history (appendices A3 to A10). Numbers below are copied from those reports and are not yet recounted, except where a reader says it recounted them.

1. **The fold follows the input's invariance, not its information** (July core work; ledger 2.1, 2.2, 2.15).
   - With heading signals of equal entropy, parity reads 0.952 and axis reads 0.501 (n = 10 each, recounted).
   - C4 const sits at 0.248, against a group floor of 0.25 (n = 8).
   - Partner fields: networks 0.844 against a shuffle of 0.266; rats 0.307 against 0.090. At rat level, 8 of 9 rats lie above their own shuffle.
   - The register reports the fold in 42 of 42 GRU, LSTM and transformer networks. Check the source before you use this.
   - Ledger 141 weakens it. The parity separation against a wide untrained reservoir is undecided, and CSCG and the ideal observer also fold.
2. **What the folded code lets a downstream learner learn** (ledger 2.3, 2.4; not in the paper).
   - Room-specific value learning reaches criterion in 8 of 8 networks in rotated rooms and 0 of 8 in translated rooms.
   - Interference is 0.0231 against 0.0023. Masking reduces it in 8 of 8 networks.
   - The lesion-by-maze interaction gives p = 0.0002, in the direction of Smith 2019.
   - Kernel theory wins 591 of 592 fits. This is not recounted: the summary file holds 296 rows.
   - This stretch has no untrained-network baseline yet.
3. **Prediction erases a room it rarely pays for, and keeps one only where views reveal it** (ledger 2.8–2.13, 50, 64–65, 76, 87, 108, 127, 140).
   - In translated rooms, 160 of 160 matched positions share one fixed point.
   - The registered test erased the room in 8 of 8 networks.
   - 99 of 101 prediction-only networks lose the room, and 20 of 20 report-head networks keep it.
   - A longer horizon does not keep it (registered outcome B). Continued prediction training erases an installed room in 6 of 6 networks (registered).
   - Raising the loss weight 10 to 338 times without a head keeps it in 0 of 15 (confirmatory).
   - Holding is selective. In the arm, the room difference decays at −0.015 to −0.029 per step, against −0.26 for other history. This was reproduced.
   - Ablating the side subspace costs 0.416, against 0.001–0.003 for random directions (registered). Fresh seeds give 0.375.
   - Rats keep the room in 7 of 7 Harland animals.
   - Matching dwell time weakens the door effect to 0.030. The mechanism is out of scope.
4. **The training signal per distinction sets how long it is held** (ledger 38, 39, 98).
   - In a registered test on fresh seeds (n = 9, Holm p = 0.0059), raising the wall-cue loss weight raises the hold by 0.461.
   - Raising the odour-cue weight raises it by 0.239. Lowering the wall weight lowers it by 0.205.
   - Raising one cue's weight slows the other modes in 51 of 51. This holds under SGD and Adam as well as RMSprop.
   - Value alone does not predict the hold within families.

Together these support the owner's thesis (PROGRAM.md:934-936). Under exact symmetry the inputs fix what can be represented. Under approximate symmetry, prediction keeps only what its training signal pays for. These choices then decide what a downstream learner can learn, and rats keep more.

Assets found: the fold-paper checkpoints are in `/mnt/data/manasvenkatasairavulapalli/symm/_cold_archive_20261019/runs_l40s.tar.zst` (4.76 GB). Extracting `j1_main` allows the R1.f turn-report control. No few-shot project exists in this repo's history. The early side projects hold setup code only.

### Other items a new agent needs

- **Owner predictions** (`PROGRAM.md:934-936`, `:973-976`; full list with file:line in `synthesis_20261130/register.txt`):
  - The main thesis is supported in direction.
  - Claim 5, retention set by worth alone, is not supported within families.
  - Claim 6, memory time equals hold time, failed: 2.38 against 14.62 steps. Its ablation half is supported.
  - Claim 7, map first then separation, holds in C4 and fails in C2.
  - Claim 8, kernel theory predicts the best degree of folding, is not tested.
- **The original question** (`RESULTS_AND_IDEAS.md:16-20`): a network with almost no specification adapts its representation to the structure of its interaction with the world. The fold is the measurable form of that adaptation.
- **Unused data** (ranked in `synthesis_20261130/datainv.txt`):
  1. The intermediate checkpoints of the 36 census worlds (about 180 networks with 25 checkpoints each). They can answer when each validated measure changes during training.
  2. The cohort A replicas: 980 networks on seeds 25 to 29, mostly unscored. They can serve as registered confirmations.
  3. The G4 arena-size sweep, x1, x2 and x4, plus time-scaled arms.
  4. The movement-policy sweep N2, N2b and N2c (105 networks).
  5. The barrier networks in `f1_20261126`.
  6. DANDI 000447, a second rat dataset. Its likely yield is a null.
  No raw hidden-state trajectories are stored; regenerate them on CPU (about 120 MB per checkpoint).
- **Git history phases** (`synthesis_20261130/githistory.txt`):
  - April: side projects, setup code only.
  - April to May: an underpowered symmetry sweep and the gen_stud branch. No comparison survives correction.
  - July: the core of the symmetry paper.
  - October: rewrites, program rounds and map_dynamics.
  - November: project7.
  - 2,669 of 2,927 commits have empty messages, so the ledger is the record.
  - One recount differs: 103 of 112 networks fit, not the 110 the 14 July commit claims.
- **Reviews.** The four major-concern lists are in `overnight_20261130/review_v3/{fiete,klindt,rajan,levenstein}.txt`. The six simulated reviews from 29 November are in `planning_20261129/review/`.
- **Recount status.** Ledger 142 recounted 97 numbers from 136–140: 95 matched and 2 mismatched, both fixed in `claims_v4.txt`. Ledger 141 and the four-stretch numbers are not recounted.
- **Ledger hygiene.** Sections 65, 98, 128, 130 and 131 each appear twice, because two sessions wrote at once. Another session ran section 135 (state-conditional policy) on 29 November.
- **Out of scope for this paper** (ledger 134):
  - the room-loss mechanism (ledger 127–133; gradient reach was falsified in 133);
  - the PPO, need and forage branches (123–135);
  - replay, the value laws and rearing.
  Rearing has its own repo, `rearing-predictive-maps`.
- **Memory files** in `~/.claude/projects/.../memory/` were not updated in this chat.

### Open decisions and next steps

1. Read the synthesis files. Name the 3 or 4 strongest stretches across the whole record. Bring them to the owner before any rewrite.
2. Run two free tests on cpu-angad:
   - Train from networks that already hold the room, to separate the optimum of the loss from a failure of search.
   - Measure cross-seed CKA for untrained reservoirs, as the control for seed convergence.
3. Integrate the strong branches into the paper. Write the supplement as a structured record of the program, with each branch recounted before use.
4. Not run: LSTM, transformer and PPO-GRU on this maze (no implementation), the R1.f turn-report control (its checkpoints are gone from cpu-angad), and per-lag room decoding for the ledger 140 arms.

### Appendices to the 30 November handoff (full text)

These are verbatim copies of the working files, so a new chat needs no other file to start. The source of each is on cpu-angad under `~/symm/results/project7/`. Numbers in them are agent reports; ledger 142 recounted only sections 136 to 140.

#### A1. Agent rules used on 30 November

Source: `~/symm/results/project7/overnight_20261130/RULES.txt`

```text
SHARED RULES FOR EVERY OVERNIGHT AGENT (2026-11-30). Read fully before any action.

Repo (Mac): /Users/manasvenkatasairavulapalli/Desktop/Research Work/NeuroAI/Symmetry_Cognitive_Maps  (alias without space: ~/Desktop/Research_Work/NeuroAI/Symmetry_Cognitive_Maps)
Analysis host: ssh cpu-angad. Results root: ~/symm/results/project7/. Overnight root: ~/symm/results/project7/overnight_20261130/ (each agent writes ONLY in its own subfolder named in its brief).
Planning files (read these first, they are the current state of the science):
  ~/symm/results/project7/planning_20261129/develop/R1_R5_program.txt   (the development program for results R1-R5; items, falsifiers, prior work)
  ~/symm/results/project7/planning_20261129/analysis_map.txt            (81 ledger analyses, outcome, outputs, code paths)
  ~/symm/results/project7/planning_20261129/review/*.txt                 (six simulated harsh reviews)
  ~/symm/results/project7/planning_20261129/lit/*.txt                    (literature briefs L1-L3)
  ~/symm/results/project7/planning_20261129/animal_survey.txt, confirm/claims_and_registrations.txt
  Mac copies of the same files: /private/tmp/claude-501/-Users-manasvenkatasairavulapalli-Desktop-Research-Work-NeuroAI-Symmetry-Cognitive-Maps/ffc463a1-756e-4b6b-8cd3-e89afe8a54b0/scratchpad/plan/
Ledger: EXPERIMENT_LEDGER.md at the repo root (append only; shared by sessions; section 134 is the scope decision; read it).
Register: project5_symmetry/RESULTS_AND_IDEAS.md. Program: project5_symmetry/program/PROGRAM.md. Paper (version B): project5_symmetry/Report/biorxiv_updated/main.tex, supplementary.tex.

The paper question (ledger 134): what representational geometry does a recurrent network build when it learns to predict its next views under fixed constraints, and which parts are given by the input, by the untrained architecture, by the predictive objective and by an added report objective? Brain comparison is at the level of learning principles, not exact correspondences.

SCIENCE RULES
1. Register before computing. Before any score, append a ledger section: question, why it matters, comparison and baseline, primary metric, decision rule with a numeric bar, exclusions, n and unit of replication, resource limits, output path. Mark EXPLORATORY or CONFIRMATORY honestly; confirmatory only if the rule is fixed before the data are seen and the data are fresh.
2. Ledger append protocol (several writers exist). Append with Python under an exclusive lock:
     import fcntl; f=open(LEDGER,'a+'); fcntl.flock(f, fcntl.LOCK_EX); f.seek(0); txt=f.read(); <compute next free section number N = 1 + max of '^## (\d+)\.' headers>; f.write('\n## N. ...'); f.flush(); fcntl.flock(f, fcntl.LOCK_UN)
   Never edit earlier text. Results go in a later append under the same section number ("- Section N, result.").
3. Validate every instrument on a known answer (a planted positive and a planted negative) before arguing from it. Record the known-answer result. Isomap and TwoNN, betti-1 and the Gardner pipeline already FAILED their known answers: do not use them for claims.
4. Every number traces to a script and a file. Report n counted from the file. Report the baseline next to every headline number. Preserve failed runs and nulls.
5. No mechanism claim without a test that could have said no. Name the strongest alternative explanation for every result.
6. Use established terms of the field only. Do not coin terms. The project term "fold" is allowed (defined: the network maps poses that give identical input histories to one state).

COMPUTE RULES
- cpu-angad is shared: every job runs with nice -n 19, OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4, at most 4 cores per agent, peak memory under 2 GB (state the peak in the script docstring; stream networks one at a time; del arrays).
- One writer per output file. Never write into another session's folder or another agent's folder.
- The Mac does no compute. Only file edits, rsync, ssh.
- Vast.ai: only the agent whose brief says so may launch. Never send credentials, datasets of record or secrets. Pull outputs to cpu-angad, then destroy the instance and confirm the instance list. Never touch instance 63172437 (another project).
- No AWS. No new GCP resources.

FILE RULES
- Do not create new Markdown (.md) files anywhere. Write notes as .txt or .json inside your overnight subfolder on cpu-angad.
- Do not git commit. Do not edit the paper unless your brief says you are the writer.
- No AI attribution anywhere.

REPORT RULES (your final message to the orchestrator)
- Flight-manual English: short active sentences, one claim per sentence, number first then metric then n then file.
- List: what you registered (ledger section numbers), what ran, every headline number with its file path, every failure stated as a failure, what remains open, money spent (Vast only).
- Name the drawbacks first in their own bullets. No hype adjectives.
```

#### A2. Current claim list (claims_v4, with amendment 3)

Source: `~/symm/results/project7/overnight_20261130/claims_v4.txt`

```text
CLAIM LIST v4 (2026-11-30 afternoon). Supersedes claims_v3.txt where they differ. Inputs: four blind reviews in overnight_20261130/review_v3/{fiete,klindt,rajan,levenstein}.txt (all "major revision"), ledger 141 amendment 2 (wide reservoir kill) and amendment 3 (pending: fresh paths, PCA-500, quotient metrics of the wide reservoir), ledger 139 check note (SF door scope), ledger 76 (T-B).

THE STORY, REFRAMED (honest after the kills)
The paper asks what predictive learning adds to the geometry of a map beyond what the input and an untrained recurrent filter already give. Three answers survive, and two widely assumed answers fail.
 Fails 1. The quotient itself is not a product of learning. Merging poses with identical input histories holds for any function of the history (lemma; trained and untrained alike). Separating them is matched by an untrained leaky echo state network of 4,000-8,000 units (ledger 141 am. 2; say "reaches the bar at 4,000 units (0.951-0.953 vs bar 0.948, below the trained 0.961); reaches the trained value only at 8,000 units, input scaling 100 (0.961)"). Fresh-path confirmation: use am. 3 result when present; else state it has not run.
 Fails 2. The local spacing is not set by learning beyond the input (C3 null; the instrument failed 2 known answers, so state only "no evidence that training sets spacing beyond the input"; do NOT state "the input gives the spacing" as a positive finding).
 Survives A. Compression: predictive learning reaches the separation in 500 units, where an untrained model of equal width reads 0.883-0.891 (name the decoder for each value; use one decoder consistently). Use am. 3 PCA-500 result to say whether this is only a dimensionality gap.
 Survives B. Training is not lazy (0 of 85 networks lazy; registered classification: 26 rich, 59 intermediate; by condition 4 rich, 13 intermediate). Say "not lazy", never "rich". Seeds converge (cross-seed CKA 0.661 -> 0.977) BUT there is no untrained-reservoir control for convergence: state it as a limit, or use am. 3 if it includes one. The step-0 lag-weight reading must follow the registered measure (Levenstein #2): check explore.json and report what the registered measure picked; drop "long unweighted history" if it conflicts.
 Survives C. Prediction erases a context it rarely pays for. Untrained leaky cells hold the room at step 0 as a near-rigid offset; prediction-only training removes it (ledger 140 R4.c); continued prediction-only training removes a room that a report head had installed (ledger 76 T-B, bar B "prediction does not protect it", RP below 0.1 in 6 of 6; cite the exact numbers from the ledger). Raising the view-loss weight 10-338x without a head holds nothing (0 of 15, confirmatory). The exact observer of the same inputs keeps the room (1.00), so the information is in the input stream and the objective does reward it, but on few steps (ledger 41 P1: 99.2% of interior steps give the same forecast in both rooms; verify the number). Frame it as: a capacity- and gradient-limited predictive learner drops information whose predictive value is small and rare; an ideal observer keeps it. Whether this is the optimum of the loss under finite capacity or a failure of search is OPEN (ledger 52 found no evidence for search failure; ledger 133 falsified gradient reach); say so plainly. This is the owner's framing "rational about what it can afford" only if the evidence supports it; otherwise state it as an open alternative.
 Survives D (narrowed). A report objective makes the network hold the variable, and held variables sit near a rigid translation of the map, as in aligned context maps (Low et al. 2023 own the idea). Limits stated up front: translation fraction is high at step 0 (0.82-0.89) and in leaky cells (0.988-0.991), so the measure has small dynamic range; one random bit arm, not input-matched, gap near the bar. Say "a room and a random bit", never "any held variable".
 Rats (C5) narrowed. Rats keep compartment identity after entry (Harland 7 of 7; Duvelle 5 of 5 in every bin); every learner from inputs alone that we trained loses the room at the door. This is a qualitative contrast in different worlds, not a matched comparison (no network ran in the rat layouts; matched estimator failed its gate). Duvelle: report the REGISTERED verdict of ledger 131 (decay, -0.062, negative in 5 of 5; check the ledger) and then the post hoc null-corrected value (-0.026, undecided), labelled post hoc. Do not put the rat contrast in the abstract as a finding of equivalence or difference in magnitude.

TERMS AND PRIOR WORK TO ADD (Fiete #2, Levenstein #7)
 - The theoretical object for a predictive learner is the causal state / predictive state (histories with identical conditional futures; Crutchfield and Young 1989; Shalizi and Crutchfield 2001; Littman, Sutton and Singh 2002 PSRs; bisimulation in RL). Input-history equivalence (the fold) is finer than causal-state equivalence. Say which one each result tests. The room loss fits causal-state merging where futures barely differ.
 - Shai et al. 2024 (belief-state geometry in transformers) is closest prior work for belief geometry in trained networks. Cover 1965 / Barak et al. 2013 / Litwin-Kumar et al. 2017 for random expansion separating conjunctions (explains the wide reservoir result). Verify every citation against the primary source before adding.

FIXES REQUIRED IN TEXT AND FIGURES (all four reviews)
 - Abstract, intro "five results" paragraph, section 2 heading, Fig. 2 title, discussion four-source summary: remove every credit of the quotient or separation to predictive learning. Abstract must not lead with 0.968 vs untuned 0.827.
 - Fig. 2c must DRAW the width curve (reservoir/wide/wide_curve.csv) with the trained band and the 500-unit trained point.
 - Fig. 2d: add untrained comparators (LEAK, random ReLU features, wide LESN from am. 3) on off-quotient mass, and report F_q (the merge half of H1) for the RNN.
 - H1: state it failed as registered in the noisy world; state scored coverage (18 of 35 registered worlds) and the Y1_s2_full gap.
 - SF per room: at the door the room label is "neither" (ledger 139 check note); rewrite the sentence.
 - Tino 2004 "Markovian bias" citation: keep only where it fits (short memory); not for long integration.
 - Dynamics (Rajan #5): add room decodability as a function of lag for each arm if the data exist on disk (ledger 50, 64, 140 outputs); otherwise list as a limit. No new analysis tonight beyond what plotting needs.
 - Animal predictions: drop or rewrite any prediction already contradicted (Rajan #6: Duvelle reports separate maps per box; Carpenter 2015 for grid cells). Keep only predictions that can fail and are not already failed.

AMENDMENT 3 RESULT (ledger 141 am. 3; reservoir/a3/a3_verdict.json). Replaces "Fails 1" second sentence and refines "Survives A".
 - The kill does NOT replicate on fresh paths 320-399: trained 0.957 (SD 0.0048, n=10), bar 0.947; LESN 8,000 units 0.944 (n=3), 4,000 units 0.936. The separation result is UNDECIDED: it depends on the path set (the between-path-set difference is as large as the gap). State both path sets.
 - Dimensionality: PCA of the 8,000-unit LESN to 500 dims 0.948 (n=3) and random projection to 500 dims 0.905, against trained 500 units 0.963 (bar 0.950). The trained code beats the best 500-dim linear compression by 0.015 (below-bar margin 0.002, within seed spread 0.944-0.949): weak.
 - Quotient layout: by the section 139 rule (nearest-centroid, off-quotient <= 0.1 in >= 8 of 9 noise-free worlds), the wide LESN passes in 4 of 9 (fails hexC6 x4 at 0.144-0.364, s4_harmonic1 0.1003), and is above the trained median in 9 of 9 (trained 0.008-0.085). By the section 137 rule (best linear decoder), LESN matches or beats trained in 7 of 9, failing in the 2 noisy worlds (0.223 vs 0.026; 0.328 vs 0.094).
 - Reading for C1 (EXPLORATORY, decoder-dependent, no tested mechanism): the information that separates twins is available linearly in a wide untrained recurrent network; what predictive learning adds is a compact code in which the quotient is the class-mean geometry, and robustness in the noisy worlds under the best-decoder reading. Strongest alternative: the centroid failure reflects low exact-cell accuracy of the LESN (0.10-0.48), not the quotient; untested (next test: centroid reading after PCA-500 in the 5 failing worlds).
 - Headline for C1 becomes: "Prediction compresses; it does not create, the quotient." Do not claim more.
```

#### A3. Ledger reader, sections 0 to 11

Source: `~/symm/results/project7/synthesis_20261130/ledgerA.txt`

```text
ledgerA. Reader report on EXPERIMENT_LEDGER.md lines 1 to 1649 (sections 0 to 11). Written 2026-11-30.
Read in full with the Read tool, lines 1-1649. Forward search over lines 1650-7388 for each stretch.
Read-only work. No ledger append, no repo edit, no compute beyond two small CSV recounts (below).

DRAWBACKS OF THIS PART OF THE RECORD, FIRST
- Sections 0 to 9 are a register written 19 October 2026. It cites other files and line numbers. It does not re-derive numbers (section 0.4 says so).
- Some cited line numbers have drifted. Example: the ledger cites RESULTS_AND_IDEAS.md:478 for the partner fields; the row is now at line 489 (rats at 492).
- Registration status is stated for some results only. Section 6.1 names the fold sweep, the round 3 controls, the round 4 cue arm, the stage-resolved diagnosis and map-fidelity v4b as "controls declared before training". For the value, interference, lesion and kernel results the part does not say whether a rule came before the data. Those are marked "registration not stated" below.
- Sections 10 and 11 are reaggregation and exact illustrations. They hold no new network result.
- Section 3 (map_dynamics) and parts of section 2.16-2.17 use 3 seeds per arm. Small n.

Recounts I ran (small reads on cpu-angad):
- /mnt/data/manasvenkatasairavulapalli/symm/results/j1_main/phase_block_s2.csv, 40 rows: phase_block means full 0.967, parity 0.952, axis 0.501, const 0.502, n = 10 each. Equals ledger 2.1.
- /mnt/data/manasvenkatasairavulapalli/symm/results/checks/spectral/summary_fits.csv holds 296 summary rows. The "591 of 592 fits" count cannot be recounted from this file; I did not trace the per-fit file. Status: not recounted.

======================================================================
STRETCH 1 (strongest). The room is lost inside translated rooms, and controls show what keeps it
======================================================================
Sections: 2.8 (round 1), 2.9 (round 2), 2.10 (round 3), 2.11 (round 4), 2.12 (round 5), 2.13 (round 6), 2.17 experiment 2 (report withdrawal), 4 (project7 phase 0). Dates: program rounds 4-6 October 2026; causal follow-up and phase 0 before 19 October 2026.
Later sections: 40, 44, 46 (R1 door result), 127 (census), 128b-133 (mechanism), 140 (R4.a, R4.g), 41 H, 131, 138 C2-C3 (rats).

Question. A predictive RNN moves between two rooms that look the same (translated copies). The room is known only after a distinguishing view (corridor junction). Does the network hold the room identity after it enters, for how long, why not, and what changes that?
Why a neuroscientist cares: CA1 must hold context in visually identical compartments (Skaggs and McNaughton 1998; Harland 2017 rats; Duvelle 2021). The model makes a falsifiable prediction about time since entry.
Why an ML researcher cares: it is a clean case of a self-supervised objective that discards a latent variable that is learnable (the report rescues it) but pays little. It speaks to the Bengio 1994 long-dependency objection.

Key results (number, metric, n, baseline, file, status):
- Ceiling. 0.500 is the exact ideal-observer ceiling B on most room steps; networks read 0.501-0.506 against a decoder scatter of 0.477-0.507 on identical codes. 0.206 of 301,357 room steps have B >= 0.99 (knowable). File project5_symmetry/program/ANALYSIS_20261004.md:11, :53. Exact computation.
- Half-lag of room retention 14.6 steps [14.0, 15.2], logistic decoder, 8 networks; kNN 14.4. File ANALYSIS_20261005.md:24; interval reconstructed 8 Nov from outputs/environment_memory/dynamics_translation_memory.csv (ledger 2.12 amendment). A 5.0-step value in another pipeline was a lag-clock definition, not a second mechanism (5.10 to 17.27 and 14.61 to 6.43 by switching only the clock).
- Fixed points. Translated rooms: one shared fixed point at 160 of 160 matched positions (input held). Rotated rooms: 44 of 160 positions have >= 2 stable points, split by start room in 8 of 8 networks. ANALYSIS_20261005.md:56, :58.
- Round 3 report control: tail retention 0.990 with a room-report loss against 0.021 prediction only, 6 of 6 pairs, p = 0.031, map quality 0.995. ANALYSIS_20261005.md:157. Declared before training (ledger 6.1).
- Round 3 truncation null: 14.99 against 14.84 steps, paired p = 0.69, n = 6. Declared.
- Round 4 identifying cue: positions with >= 2 stable points 38/120 against 0/120, 6 of 6 pairs, p = 0.031; room decoding 0.998 against current-input 0.83. H8a held, H8b failed (38 above its bar of 10). Declared.
- Round 5 report-rate sweep (registered P1-P4): retention R20 median 0.009 (p = 0), 0.668 (p = 0.008), 0.970 (0.04), 1.000 (0.2), 0.954 (1), n = 6 per rate. Graded law FAILED (P1 on order, P2, P3 on saturation). Map quality 0.995-0.998 at every rate (P4 held). cosyne2027/RESULTS.md:14-22.
- Round 6 payoff: report payoff per knowable step 7.36e-3 at p = 0.008 against prediction 2.18e-5, ratio 337.5. At matched rate retention 0.668 against 0.009, 6 of 6 pairs. round6_review/RESULTS_20261006.md:33, :44. Limit stated: loss reductions, not gradients.
- Door effect (where the room matters for prediction): declared confirmation C1 near minus far, lags 11-25, matched on lag x moves, 0.213 [0.150, 0.259], 12 of 12 positive, Wilcoxon p = 0.00049, bar >= 0.10. RESULTS_20261006.md:150-152. Registered and passed, after one declared test (D1) failed its bar and one retraction (early appearance was a moves confound).
  Learned, not input-given: near minus far 0.064 at step 0 to 0.289 at 80,000 steps; untrained matched contrast about 0.02-0.06.
- Report withdrawal (2.17): room decoding at lag >= 21 falls from 1.000 to 0.519524 when the report is removed, against prediction-to-prediction 0.517354 and current-input baseline 0.542949, 6 seeds. RESULTS_AND_IDEAS.md:1039-1053.
- Gap analysis (2.12): the report buys room-specific value (AUC 0.970 against 0.509 on knowable steps, 6 of 6) and does not change position coding (R2 0.955 against 0.957, p = 1.0).
- Path effects (section 4): the same 8 networks on different path policies shift the half-life from -2.08 (home base) to +8.92 steps (wall-following) against a probe median 14.90 (SD 0.76). project7_retention/reports/phase0.md:34. Measurement-only.

Controls present: report loss (positive), truncation (null), decorrelated heading then identifying cue (confound removal), matched-rate report (rarity), lag x moves and lag x displacement matching, untrained networks, current-input decoder, path-held-out decoder, report withdrawal with a refitted and a fixed head.
Known-answer status of instruments:
- Path-held-out room decoder: the held-out-orbit pipeline measures linearly generalisable twin information, not information (one-hot state code 0.516, exact posterior 0.518; ANALYSIS_20261005.md:118). The fix (hold out whole paths) is the one in use. Not among the instruments failed in 136-142.
- Fixed-point finder: no planted known answer recorded in this part.
- Twin distance S(lag) failed validation twice and is parked (2.15).
- None of Isomap, TwoNN, betti-1, Gardner or the magnification coefficient is used here.

Later sections:
- CONFIRMS. Section 44 reproduces the half-lag (14.61, 14.446 exact), and adds a causal swap: interior steps carry the room but it is not used (99.2% of interior steps give both rooms the same ideal forecast), while doors and corridor arms carry and use it to lag 30. Section 127 census: 99 of 101 prediction-only translated-room networks LOSE the room after interior steps (2 intermediate, 0 keep) across width 500-1,000, truncation, path length, data source, noise, LayerNorm, horizon k5-k20, input gain, and 4x training; 20 of 20 report networks KEEP. Census counts confirmed from raw files in section 133's check (line 6806).
- EXCEPTION. Section 127: a leaky CTRNN (alpha 0.2) keeps the room in 5 of 5 (returned 0.696), but it reaches 4.1x the parents' held-out loss, so it is undertrained; the alternative (fits interior views less) is not excluded. Section 129 tests this.
- WEAKENS the novelty of the timescale. Section 44: the "two clocks" dissociation (view 16.7 against belief 32.6 steps) is reproduced by a leaky integrator of the raw inputs (17.8 against 36.3). The claim is withdrawn as a novelty. So the 14.6-step half-lag by itself does not show learning; the door effect (0.064 to 0.289 over training) and the census do.
- WEAKENS the payoff reading. Section 140 R4.g: reweighting the view loss by 10, 100 and 338 at room-relevant steps holds the room in 0 of 15 networks. Payment size alone does not hold the room. The 337.5 ratio (2.13) therefore does not explain retention by itself; a supervised held label is needed.
- WEAKENS R4 (report geometry). Section 140 R4.a: a random bit with no room content also gives a held, rigid translation (5 of 5, translation 0.985-0.993, gap 0.62-0.77, about 5x smaller than the room gap 3.05-3.65). "The room report makes a rigid translation" is not specific to room content. This touches the report arms of stretch 1 only through R4; the retention numbers themselves stand.
- MECHANISM moved out. Section 134 moves the mechanism of the loss (127-133) to a later paper. Section 133 falsified the gradient-reach account. The loss itself stays as a result.
- ANIMAL MISMATCH. Section 41 H: compartment identity strength stays near 1 at all times since entry in 7 of 7 parallel-trajectory Harland rats; trained translated-room networks fall to -0.10 to -0.01 after the first bin. Section 138 C2: 7 of 7 rats above their permutation limit, mean 0.973 [0.915, 1.024]. Section 131 / 138 C3 (Duvelle 2021, 5 rats): accuracy 0.41-0.50 against chance 0.25 at all times since entry; null-corrected decay -0.026 [-0.065, 0.013]: undecided. The networks predict a decline that the rats do not show. Confounds named there: odour, distal cues, speed.

Untouched by 136-142: the half-lag value, fixed-point counts, round 3/4/5 results, door effect, census. Touched: the report-geometry reading (R4.a), the payoff interpretation (R4.g), the timescale novelty (section 44, leaky integrator).

Figure it would make:
 a) Schematic of translated and rotated two-room maze with junction; ceiling B over a walk (ANALYSIS_20261004).
 b) Retention curve by lag, prediction only against report, 8 + 6 networks (outputs/environment_memory/dynamics_translation_memory.csv; round 3 store).
 c) Report-rate step function, 5 rates x 6 networks (cosyne2027 RESULTS.md table source).
 d) Door minus interior: matched contrast 12 networks, plus training trajectory 0.064 to 0.289 (round6_review).
 e) Census: returned value per group, 101 prediction-only against 20 report (census_20261129/census_groups.csv, census_rows.csv).
 f) Rats: identity strength by time since entry, 7 Harland rats against networks (coverage_20261124/H rats_main.csv; overnight_20261130/gates_rats/rat_table.csv).
Cheap analysis on stored data: compute the door-minus-interior contrast and the 160/160 fixed-point count for the section 137 input-driven models (LEAK, ESN, and the section 141 LESN at 500 and 2,000 units) on the same matched rows. This tells whether the door effect and the single fixed point need learning or come from a contracting filter, the same objection that withdrew the two-clocks claim. Code exists: census/net_census.py, agg.py, and bl_models.py (137).

======================================================================
STRETCH 2. The fold follows the input's invariance, sits at the group floor, and shows as partner fields in networks and rats
======================================================================
Sections: 2.1, 2.2, 2.8 (ceiling part), 2.6 (closed loop, part), 2.7 rows 10 and 15 (architectures), 2.15 (field classifier and rats). Dates: symmetry study through early October 2026; rat reanalysis in the same results section.
Later sections: 44 (P2, P3), 134 (R1, R5), 137 (R1, R2), 138 C1 and C4, 139, 141 (C1 kill test).

Question. Does a predictive RNN map poses that give identical input histories to one state ("fold"), and is the fold set by the invariance of the head-direction encoding under the arena's symmetry group, rather than by the amount of information the encoding carries? Do rats show the matching signature?
Why a neuroscientist cares: place-field repetition in identical compartments (Skaggs and McNaughton 1998; Spiers 2015; Harland 2017) gets a normative explanation from input statistics. Why an ML researcher cares: it ties learned representations to the quotient of the world by input symmetries, a precise group-theoretic prediction with an exact floor.

Key results:
- Matched-information sweep, C2 arena, block decoder, n = 10 fresh seeds per encoding: full 0.967, parity 0.952 (invariance differs) against axis 0.501, const 0.502 (invariance shared). File /mnt/data/manasvenkatasairavulapalli/symm/results/j1_main/phase_block_s2.csv (recounted here, 40 rows). Annulus replication: 0.983, 0.935 against 0.492, 0.494, n = 6 each (j4_a2/phase_block_*.csv). Declared before training (ledger 6.1).
- Group floor: four-way const 0.248 against 1/|G| = 0.25, t = -1.36, p = 0.22, n = 8; axis 0.472. RESULTS_AND_IDEAS.md:80.
- Exact ceiling B = 0.500 in folded conditions; networks 0.501-0.506 (round 1).
- Architectures: fold in 42 of 42 GRU, LSTM and transformer runs; the separate "lift" prediction failed in 17 of 30 (2.7 row 10).
- Partner fields in translated rooms: 0.844 [0.826, 0.897] of extra fields at the symmetry partner against placement shuffle 0.266, 8 of 8 networks. File /mnt/data/manasvenkatasairavulapalli/symm_cosyne/field_class/field_class_translation.csv. Classifier validated on 98 of 98 synthetic checks.
- Rats (Harland 2017, parallel layout): 0.307 of extra fields at the translated partner against cell shuffle 0.090, 711 tests, 9 rats; radial layout 0.176 against 0.097, 529 tests, 7 rats. File /mnt/data/manasvenkatasairavulapalli/symm_cosyne/harland2017/out/tests.csv.
- Closed loop (2.6): folded networks fold rather than anchor, quotient signature in 0.972-0.999 of trials. The paired-goal prediction FAILED (0.319 C2, 0.457 C4 against 0.80).
- Negative scope inside the stretch: the open-arena "over-folded" class fails the twin-heading test (0.331 against 0.30). The SR-alignment test cannot test the fold (SR fails against a Gaussian kernel in 0 of 76).

Controls present: matched information across encodings; group floor; exact ceiling; placement shuffle; synthetic checks for the classifier; per-cell shuffle in rats; whole-path held-out decoder.
Known-answer status: block decoder is weak (reads 0.505-0.514 at a true ceiling near 0.55, ledger 5.1), so the fold claim rests on the dissociation and the mirror identity, not on the decoder alone. Field classifier 98/98 synthetic. Section 137 K1, K2, K5 pass for the R1 cell. Section 138 C4 harness gate FAILED (the per-network cell shuffle is not an unbiased null on network occupancy), so the network-versus-rat magnitude comparison is not read.

Later sections:
- ALREADY IN THIS PART: the fold is input-driven. A linear map from a state to its twin's state fits held-out data at 0.977, and 0.970 in the asymmetric arena; recurrent weights do not commute with it (0.577 against 1.18 random) (2.1). Untrained networks already fold (2.7 rows 4-5; U1 untrained reaches goal 0.79 with views).
- WEAKENS "learning makes the fold" (R1). Section 137: trained parity separation 0.968 against best untuned input-driven model LEAK 0.827; LEAK covers 0.70 of the distance from chance. Section 141: a tuned 2,000-unit leaky echo state network reaches 0.937 (survives by 0.013); at 8,000 units it reaches 0.961 on one held-out path set (kill) and falls 0.013 short on fresh paths (amendment 3: kill does not replicate). R1 is UNDECIDED against a wide untrained reservoir. What survives: width efficiency (500 trained units against 4,000-8,000 untrained) and the parity distinct share and quotient D2 against input-driven models (137: D2 0.425 against 0.058).
- WEAKENS "present at step 0" (R2). Section 137: step-0 networks add nothing over raw input or a leaky integrator on parity separation (0 of 1), distinct share (0 of 4), quotient D2 (0 of 12). Section 44 P3: repetition is 0.903 at step 0 in translated rooms, 0.997 trained.
- CONFIRMS the rat result at rat level. Section 138 C1: 8 of 9 rats above their own cell-shuffle 95th percentile (falsifier: fewer than 7); rat-mean excess 0.237, bootstrap over rats [0.146, 0.342]; pooled 0.3066 reproduces 2.15. Rat 5401 is below (0.133 against 0.231, 15 tests). Two rats have one session.
- MAGNITUDE MISMATCH not decidable: networks 0.844 (or 0.889 matched, descriptive) against rats 0.307; 138 C4 gate failed.

Untouched by 136-142: the encoding dissociation (full and parity against axis and const), the group floor, the annulus replication, the partner-field classifier in networks, the rat partner fraction. Touched: any sentence that learning (rather than the input plus a contracting filter) produces the fold (141, undecided); any "present at step 0" sentence (137, fails).

Note on reading. The dissociation is a statement about the input's invariance. The reservoir result in 141 is consistent with it: the quotient is set by what the inputs cannot distinguish. The reservoir result removes "predictive learning is needed", not "the input invariance sets the quotient".

Figure:
 a) Arenas C2, C4, annulus and encodings (full, parity, axis, const) with their invariance.
 b) Fold accuracy per encoding and arena, n = 10 and 6 (phase_block_s2.csv, j4_a2).
 c) Floor at 1/|G| (four-way const).
 d) Trained against LEAK, LESN 2,000 and 8,000 units, step 0, raw (overnight_20261130/baselines and reservoir verdict files).
 e) Partner-field fraction: networks 8 of 8 against shuffle; rats 9 per-rat points against own shuffle (field_class_translation.csv; gates_rats/rat_table.csv).
Cheap analysis: run the radial-layout rat recount (rotated partner 0.176 against 0.097, 7 rats) per rat, same as 138 C1; and rebuild the C4 matched-estimator null with an occupancy-matched shuffle so that the gate can pass. Both use stored rat and network files.

======================================================================
STRETCH 3. What the folded code costs a downstream learner: value, interference, lesion, kernel theory
======================================================================
Sections: 2.3, 2.4, 2.12 gap analysis. Dates: symmetry study, before 19 October 2026.
Later sections: 44 (Calton lesion comparison), 48 (moved to supplement or deleted), none of 136-142.

Question. If the network folds two rooms into one code, can a downstream value learner tell the rooms apart, and does learning in one room overwrite the other? Can a theory with no fitted parameters predict the learning curves from the frozen code?
Why a neuroscientist cares: it turns repetition into a behavioural prediction (generalisation and interference across identical compartments), and the head-direction lesion maps onto the Harland/Calton lesion literature. Why an ML researcher cares: a kernel (spectral) theory of readout learning predicts transfer and interference from representation geometry alone.

Key results (registration not stated in this part):
- TD value: rotation reaches criterion in 3.5 episodes (range 1-8), 8 of 8; translation never, cross AUC 0.499, 0 of 8. checks/c2v2/.
- Interference: within-room value loss 0.0231 (translation) against 0.0023 (rotation), final 0.977 against 0.997, p = 0.0086, 8 of 8. j3_comp/c2/*_curve.csv.
- Masking control: masking room-B learning drops interference 0.0231 to 0.0026, smaller in 8 of 8 pairs, p = 0.0078. checks/c2_maskB/ (present on cpu-angad, /home/.../symm/results/checks/c2_maskB).
- Head-direction lesion: rotation cross AUC 1.000 to 0.521, 0 of 8 reach criterion, leak -0.09 to +0.96; interaction p = 0.0002. checks/c2_lesion/.
- Kernel theory: 591 of 592 fits beat 20 eigenvalue shuffles, log10 error 0.117 against 1.45; fixed-point prediction 0.999 against measured 1.001 (translation), -0.125 against -0.092 (rotation). checks/spectral/summary_fits.csv. Not recounted here.
- Its own failure: the declared prediction that folding speeds invariant learning fails for const (0.219); holds for axis (0.039 against 0.132).
- Report gap analysis (2.12): value carried to the twin room 1.027 (prediction) against -0.086 (report), 6 of 6.

Controls present: rotation arena as the within-design control; masking (causal); lesion with interaction test; 20 eigenvalue shuffles for the theory.
Known-answer status: no planted known answer recorded in this part for the TD learner; the theory's shuffle null is its negative control. None of the failed instruments is used.

Later sections:
- Section 44: Calton 2003 (abstract only) reports place cells became MORE directional after lesions; networks become less directional when heading is silenced (mean vector length 0.314 to 0.058, 10 of 10). Opposite sign. This weakens the lesion as an animal comparison.
- Section 48 (line 4824): silencing, value-transfer, interference and kernel sections moved to the supplement or deleted from the draft. A scoping decision, not a failed test.
- 136-142 do not test these results. They inherit stretch 2's caveat: the cost is the cost of an input-given quotient. If LEAK or LESN codes produce the same TD and interference pattern, the cost is not a consequence of learning.

Figure:
 a) TD learning curves rotation against translation, 8 networks each.
 b) Interference with and without masking, 8 pairs.
 c) Lesion interaction (2 x 2).
 d) Theory against measured curves, with shuffle errors (summary_fits.csv).
Cheap analysis: run the TD value and interference test on the section 137 input-driven model states (LEAK, ESN) and on step-0 networks. That asks whether the downstream cost needs a trained code. Code exists in checks/c2v2 and c2_maskB.

======================================================================
STRETCH 4. Delayed-context learning fails under task-only and joint objectives, and the failure is located
======================================================================
Sections: 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.13 (X1, X5). Dates: map_dynamics campaigns to 19 October 2026.
Later sections: no section in 12-142 re-tests these; 134 places them outside the current paper.

Question. Can a recurrent actor-critic learn to use a cue after a delay, alone or with sensory prediction, and if not, is the failure capacity, readout, schedule or objective?
Why it matters: neuroscience, the delayed-context use problem (working memory in navigation); ML, credit assignment over delays in PPO with recurrent state.

Key results (3 seeds per arm, small n):
- Series pilot: context decoded 100% at cue onset and 50% (chance) at the decision in each context initialisation; hidden-state distances contract over the delay. perception_rearing_policy.md:266-269.
- Curriculum: perfect at the longest cue age; matched direct training stays at chance (constructive control; not a capacity limit). The curriculum still FAILS its prospective criterion at every cue age.
- Frozen-readout replacement: 93.75% minimum accuracy across ages against 75% original actor on byte-identical recurrent tensors; 50% after cue removal; 32 test trials per age. Post hoc selection, one network.
- X1 full program: every context-dependent arm and the direct context-supervision control at 0.500 at cue age 64, against shared-rule actors 1.000. Direct supervision also fails, so capacity rescue and objective-specific forgetting are both excluded (RESULTS_AND_IDEAS.md:1105-1124).
- X5: 405 of 405 adaptation curves end at 0.500 against a history observer at 1.000; scratch also at chance.
Controls: visible cue, short-route navigation, curriculum, direct supervision, scratch training, byte-equality check.
Known answers: visible-cue and navigation controls are positive controls (pass). No failed instrument used.
Weakness: n = 3 seeds; one qualifying network for the readout intervention; supervised comparator keeps critic and entropy losses.
Figure: decoding at cue onset against decision; curriculum against direct; original against replacement actor. Files under map_dynamics/registries/preparation.yaml paths.
Cheap analysis: none that would change the verdict without training.

======================================================================
STRETCH 5. Predictive-map training diagnostics: overfitting, convergence and what history adds
======================================================================
Sections: 3.9, 3.10 (multisensory campaign, stage-resolved diagnosis), 3.11 (P1-P8), 3.12 (cue relocation), 3.17-3.18 (map-fidelity v4, v4b), 3.14 (torus v1). Dates: October 2026.
Later sections: 51-58 and 136 revisit training stages in other models, not these runs.

Question. When does a predictive network beat the current view, and is the gain from recurrent history, generic statistics or overfitting?
Key results:
- Stage-resolved diagnosis: runs below the repeat-frame error 0 / 219 / 148 / 30 of 219 at 0 / 300 / 1,000 / 3,000 updates; 208 runs lower fitting error while raising held-out error. Fitting-path alignment 0.030459 against held-out 0.001258 (transient-odor GRU, 3 seeds). Planted controls passed first. Declared and passed as a diagnosis.
- Map-fidelity v4b: held-out E_network 0.00079 against current-view bound 0.00496 after training length was the only change (v4: 0.0200 at 240 Adam steps). Readout-only echo null 0.027: a random recurrent cell does not supply the history use. n = 3.
- P1-P8: mostly null. Current-view control stays competitive (for example P1 regime A 0.01131 against 0.01124). P7 gain is generic pretraining (pretrained reset 0.03352 beats pretrained recurrent 0.03743).
- Cue relocation: recurrent 0.00594805 against current-view 0.00927526; advantage also in the unchanged arena, so not relocation-specific; first offset favours the local model in every pair.
- Torus v1: prior unused because views fix position (single-view entropy 0.34 bits); residual 0.278 against random 0.289.
Known answers: planted controls for the MSE identity passed; torus smooth-field null calibrated at sigma 4 (0.585 against 0.135). The torus unit-shuffle loop null failed. A code defect (future movement never passed) invalidated the v1/v2 interpretation (3.16).
Weakness: 3 seeds; one arena for several pilots; map-emergence v4 and torus v2 outcomes "not recorded" in this part.
Figure: runs-below-repeat by stage; fitting against held-out alignment; v4 against v4b with echo null.
Cheap analysis: none needed for the existing claims.

======================================================================
Training dynamics (2.5, 2.9 development): not a stretch on its own
======================================================================
Separation 0.106 to 0.011 over steps 0-250, then 0.015 to 0.398 over 1,000-8,000 (n = 8). Order differs by arena: separation first in 10 of 10 C2, map first in 8 of 8 C4. Round 2 then finds no support for "map first, separation later" (rotation separation reaches 90% no later than map in 8 of 8). Map improves after the loss converges (loss 90% at 4,000-10,000; map at 6,250-56,000).
Touched by 136/137: the step-0 network adds nothing beyond the input on local metrics (137 R2 fails); training is rich, not lazy (136: CKA to step 0 0.364, LAZY 0 of 85); alignment with the linear one-step predictor rises and then falls (136 Q3 fails). The early drop of separation toward the fold is consistent with an input-given step-0 geometry that training first removes. Not usable as a headline without an input-driven baseline per checkpoint.

======================================================================
Registered and passed, outside the stretches
======================================================================
- Round 3 truncation null 14.99 against 14.84, p = 0.69, n = 6 (2.10).
- Cue-aware training pilot (2.16): conflicting rule 0.000745 against prediction-only 0.244601, 3 seeds; late cue decoding 100% against about 50%. The registered criterion was too permissive (all arms beat the context-blind baseline); every conflicting-rule seed beats the stricter post hoc cue-only baseline 0.102978.
- Corrected output-only transfer (2.17 exp 3): -0.009248 against scratch, 3 paired seeds.
- Predictive movement pilot (3.9): every paired initialisation predicts its own regime better; intact beats shuffled.
- Round 4 H8a (above).

======================================================================
Nulls and failures that teach
======================================================================
- Report-rate sweep is a step, not a graded law: retention saturates by p = 0.04 and is already 0.668 at p = 0.008 (2.12). Rarity does not explain the loss.
- Landmark pilot: Spearman(W, R20) = 0.0, n = 12; networks did not use the landmark (room decoding below half the ceiling one step after a landmark view in 12 of 12). Ideal-observer worth overstates usable worth (2.14).
- Rotated rooms hold the room at zero predictive worth (44 of 160 bistable positions): retention is not a function of worth in this model (2.9).
- Teleport: room switch within one step in 0.003 against the declared 0.9 (J1 failed); the network holds the old room for about 6 steps (2.9).
- SR alignment cannot test the fold: SR beats a Gaussian kernel in 0 of 76 (2.7).
- Block decoder too weak (0.505-0.514 at ceiling about 0.55); orbit-held-out decoder leaks path identity (0.771-0.871 on position-free codes), fixed by whole-path hold-out (5.1).
- Symmetry causal follow-up: 24 of 24 native records unidentifiable; cue-aware replay assay unidentifiable by construction (2.16, 2.17). Recorded as unidentifiable, not as nulls.
- Path policy alone shifts the half-life by -2.08 to +8.92 steps (section 4): compare networks on identical paths.
- Larger rooms: prediction loss rises 57- to 111-fold outside the training room, so their half-lives are a hint only (4.4).
- B1 annulus topology: folded networks read b1 = 3 to 4; cause unknown (2.7 row 1). Betti-1 is now a failed instrument (rules), so this item should not be cited either way.

Open items listed in section 8 of this part: torus v2 and map-emergence v4 outcomes not recorded; round 6 payoff titration (60 networks on S3) not evaluated; realised-d5 residual 0.025 unexplained; parity C4 asymmetry 0.21 against 0.08 unexplained; billing not reconciled.
```

#### A4. Ledger reader, sections 12 to 35

Source: `~/symm/results/project7/synthesis_20261130/ledgerB.txt`

```text
ledgerB: strongest stretches in EXPERIMENT_LEDGER.md lines 1650-3206 (sections 12 to 35), 2026-11-30
Read-only. Every line of 1650-3206 was read. Later sections were searched forward for each stretch.
Spot checks against result files on cpu-angad (all match the ledger text):
  causal_rooms_20261120/causal_summary.json (D_side1 0.416 [0.351, 0.482], D_sidek 0.989, n = 8);
  causal_cohortA_store_20261121/cohortA_fig2_store_verdicts.json (0.375 [0.327, 0.422], n = 5);
  geometry_20261120/g3_verdict.json and g3_rooms_effect.json (translated rooms delta 0.127 [0.111, 0.143], n = 11);
  fig6_20261120/figure_original_A_analysis_1/figure6_stats.json (E1 0.069 [0.057, 0.081], n = 5);
  repo project7_retention/reports/data/part1_fig1_effects.csv (hexC2_harmonic3 -0.582 [-0.628, -0.536], n = 5).
"L n" = ledger section n. Line numbers refer to EXPERIMENT_LEDGER.md as of 2026-11-30.

Drawbacks of this reading, stated first
- Sections 12 to 16 (31 Oct to 1 Nov) are a separate local MLX pilot (48-unit networks, 600 to 2,000 updates). No later section builds on them. They contribute nulls only.
- Sections 17 to 28 are mostly world construction, oracle checks and registration amendments for L4. The L4 outcome itself is scored in L36 to L38 (outside this part). I report it only as far as the forward search shows.
- Several stretches start in this part and are confirmed or weakened in L35 to L38 (21 to 23 Nov), which belong to another reader. I quote those later verdicts with their line numbers.
- I did not rerun any analysis. "Known-answer status" is what the ledger records.

======================================================================
RANK 1. Causal use of a held hidden-state code, and its retention clock
(M5 causal ablation and patching + L3 retention half-life + X0.1 R6 reproduction)
Sections: L19 (18 Nov, side retention on 8 networks), L22 (19 Nov, L3 and X0.1), L24-L25 (20 Nov, lag definitions), L29 (20 Nov, M5 result, line 2675), L32 (20 Nov, M5 numbers for figure 2, line 3010), L35 (21 Nov, cohortA_fig2 registration, line 3183). Forward: L38 lines 3438-3446 (cohort store arm), 3576-3580 (untrained audit), 4011 (decoder bias), 3997-4003 (weights), 4579 (online arm).

Question. In a recurrent network trained only to predict its next views in two identical (translated) rooms, the room ("side") is decodable for about 15 steps after the last view that distinguishes it. Is that code used by the network to predict, or is it a decodable by-product? Does the causal effect fade on the same clock as decodability?
Why a neuroscientist cares: hippocampal context and "splitter" codes are mostly shown by decoding; whether a decodable context code is used is the open question that optogenetic and lesion work tries to answer. Here the full circuit is accessible, and the test separates "decodable" from "used".
Why an ML researcher cares: this is the probing-versus-intervention problem of interpretability (activation patching and directional ablation), with random-subspace and position-subspace controls and an exact ideal-observer reference.

Key results.
- Ablation of the 1-D side direction costs 0.416 [0.351, 0.482] of side's predictive value V (n = 8 networks); 20 random directions cost 0.001 to 0.003. Registered (predictions/L_causal_rooms.json, before scoring). File causal_rooms_20261120/causal_summary.json.
- Ablation of the 2-3-D side subspace costs 0.989 [0.956, 1.022] of V (n = 8). Untrained networks (step 0): -0.006 [-0.096, 0.085]; difference 0.995 [0.891, 1.098], n = 8 (L38 line 3579, audit_20261121). So the causal code is learned, not present at step 0.
- Patching the other room's 1-D code reproduces 0.646 [0.608, 0.683] of the ideal observer's change; switch rate 0.657 (1-D) and 0.897 (k-D) against 0.000 for random and 0.0003 for same-room patches (n = 8). Registered.
- On steps where side has no predictive value, side ablation costs 0.023 (inside the registered +-0.1 band). Registered.
- Confirmation on fresh seeds (cohort A store arm, seeds 28-32, n = 5, registered cohortA_fig2 + amendment 1, the deciding arm): ablation minus random 0.375 [0.327, 0.422]; no-value steps 0.022 [0.013, 0.031]; value minus no-value 0.353 [0.311, 0.394]; 1-D patch minus random 0.596 [0.510, 0.683]. CONFIRMED. File causal_cohortA_store_20261121/cohortA_fig2_store_verdicts.json (L38 line 3438).
- Online-data arm (seeds 25-29, secondary): ablation minus random 0.378 [0.311, 0.446], n = 5 (L38 line 4579).
- Retention clock: reproduction of the published room half-life 14.61 steps (median 14.43) against published 14.62, n = 8, largest per-network difference 0.024 steps (L19, side_retention_per_network.csv). X0.1 R6: 15.10 (logistic) and 14.53 (k-NN) against 14.62 and 14.40 published (L22). Registered reproduction targets.
- Clock definition matters: half-life 16.68 steps from the last distinguishing view against 32.59 from the last belief update (n = 8); on steps with no later distinguishing view both read 14.11. Two-clock table: row effect 0.634, column effect -0.017. Retention follows time since the last distinguishing view. Exploratory description.
- Causal half-life 21.7 [19.6, 23.8] against decoding 16.8 [16.3, 17.2] (n = 8); log ratio 0.253, corrected to 0.308 [0.217, 0.398] with L3's held-out decoder (L35 line 3187), inside the registered factor-1.5 band (ln 1.5 = 0.405). Registered.
- Exploratory (L38 line 3998): recurrent weight surgery removes the side code (D_sidek 0.989 to 0.132 [0.100, 0.163], control 0.998); input-weight surgery does not (0.898). The recurrent pathway carries side.

Controls and known-answer status.
- Random-direction and same-room patch negatives: present, pass.
- Untrained-network negative (step 0): present, passes (L38 audit).
- Ideal-observer reference: exact Bayesian filter, validated to 1e-12 against ceiling_exact and 2e-15 against independent enumeration on 200 random worlds (L17).
- Decoding half-life estimator: planted recovery 0.963-0.968 of truth for h = 8, 16, 32, a constant -3.6% bias (L38 line 4011). Usable; the causal/decoding ratio shrinks about 4% if corrected.
- FAILED positive control: position decoding cannot detect damage at the side subspace's size until 10 directions are removed (L29). The registered "position minus side on no-value steps" check FAILS in both cohort arms (online 2.161 [-0.066, 4.388]; store 1.434 [-0.583, 3.452]) (L38 line 4579).
- The k-D ablation overshoots at lags 1-3 (1.12-1.24 V).

Later sections that confirm, weaken or overturn.
- Confirm: cohort store arm (above), untrained audit, weights Q2.
- Weaken: online arm causal/decoding log ratio 0.396 [0.373, 0.420]; the upper end exceeds ln 1.5, so "same clock" is NOT supported in that arm (L38 line 4579). The registered position-versus-side control fails in both arms. Late-lag patching (lags 21-30) reproduces 0.438 of the ideal change while decodability is 0.098 (L32, exploratory, two untested explanations).
- Ledger 136-142: none of the failed instruments (Isomap, TwoNN, betti-1, Gardner pipeline, magnification) is used here. R4 (L140) found that a held random bit also gives a rigid translation; that concerns report-head networks, not these prediction-only networks. The 134 scope moves the mechanism of room loss out of the paper; this stretch is about causal use of the held code, which is not the mechanism of loss. UNTOUCHED by 136-142.
- Open: does the 1-D side direction relate to the L68 "rigid translation" geometry? Not tested in this part.

Figure. (a) Ablation cost in units of V by lag, side 1-D, side k-D, random, position (causal_rooms_20261120/causal_by_lag.csv). (b) Patching switch rate and fraction of ideal change, 1-D, k-D, random, same-room (causal_per_network.csv). (c) Causal and decoding retention curves with half-lives (M5_paper_numbers.csv, side_retention_curves.csv). (d) Trained against step-0 ablation, original and cohort store arms (audit_20261121, cohortA_fig2_store_verdicts.json). (e) Two-clock retention table (side_retention_twoclock_split.csv).

One cheap analysis. Fix the failed positive control on stored data: ablate k position directions with k matched to the side subspace size and matched variance, report the cost in units of position's own V, and repeat on step-0 networks. This tells whether the side effect is specific or whether any k-D ablation of this size has a comparable cost. Stored 8 + 10 networks, CPU only.

======================================================================
RANK 2. The fold is present at initialisation; training removes the merges the heading input forbids
(Y1/Y2 in the hexagonal and square arenas, P2 fold at initialisation)
Sections: L31 (20 Nov, Part 1 theory line 2774, Y1 untrained baseline line 2845, fold at initialisation line 2941), L33 (20 Nov, Y1 scored, line 3056). Forward: L38 lines 3549-3557 (audit), 4566-4573 (cohort figure 1), 4577 (correction); L137, L139, L141 amendment 3.

Question. Before any learning, does a random recurrent network driven by the views already map poses with identical input histories to one state (the fold)? Does predictive training then split exactly those merges that the heading input makes resolvable, and keep the merges no input can resolve?
Why a neuroscientist cares: it separates structure given by the senses and the circuit from structure built by experience, the question behind preconfigured hippocampal sequences and the development of head-direction and place codes.
Why an ML researcher cares: it measures the inductive bias of an untrained recurrent network (the "Markovian architectural bias" of reservoirs) against what a self-supervised objective adds.

Key results.
- Theory check: the head-direction harmonic quotient matches the exact oracle in 51 of 51 worlds (0 wrong splits, 0 extra merges, n = 10,200 steps each). Tests the derivation, not a learner (L31).
- Mirror twins are never predictively equivalent (0 of 648) and are exact left-right flips (648 of 648); a turning bias raises the equivariance defect from 3.8e-4 to 6.1e-3 (L31).
- Untrained networks already merge: off-quotient mass median 0.62 (C2, n = 3) and 0.70 (C3, n = 2) at step 0 (L31, part1_20261120/networks/Y1_0.jsonl). Identical-input places merge exactly at step 0 (required index 0.97-1.04).
- Registered Y1 rule: 81 of 86 networks pass; the 5 failures are the noisy square world (leftover merging 0.301 against the 0.1 bar). Cohort A: 170 of 175 (O7). Registered.
- Decisive cells, change in forbidden-merge index from step 0 to final (n = 5): hexC2_harmonic3 -0.582 [-0.628, -0.536]; hexC3_harmonic2 -0.363 [-0.455, -0.272]. Forbidden minus required change pooled -0.438 [-0.502, -0.374], n = 20 networks in 4 conditions. Registered. File part1_fig1_effects.csv, part1_fig1_contrast.csv.
- Rooms fold index 0.63 at initialisation rising to 0.91; X0.1 k = 1 s2 full 0.67 to 0.32 (L31 line 2941, exploratory).
- Y2 equivariance: linear partner map R2 0.979 (mirror) and 0.989 (rectangle) at the end against identity 0.504 and 0.433, random -0.04 and -0.05 (L38 line 4541).

Controls and known-answer status.
- FAILED negative: the forbidden-merge index reads 0.981 on a shuffled code (L38 line 3555). Step-0 "partial merge" values (0.02-0.62) cannot be read as merging without a sham baseline.
- FAILED planted positive: the Y2 rule rejects a planted perfectly equivariant code (L38 line 3554). Y2 also passes at step 0 in 4 of 4 cells (originals), so it shows the kind of symmetry, not learning.
- Distance-matched sham index added post hoc (L38 line 4566).

Later sections that confirm, weaken or overturn.
- Weaken: cohort figure 1 FAILS its registered overall falsifier: O5 fails in Y1_hexC2_harmonic1 (excess over sham 0.0044 [-0.0013, 0.0102]) (L38 line 4567). O6 (transient rise) not confirmed.
- Weaken: forbidden minus sham falls in 14 of 15 conditions on the excess scale, but on ratios of seed means the sham falls further in 8 of 15. Specificity beyond better position decoding is not established (L38 lines 4570, 4574). O2 cannot exclude a general decoding gain by construction.
- L137: quotient metric D2 against input-driven models SURVIVES in 10 of 12 cells; primary cell Y1_s2_full trained 0.425 against best input-driven 0.058. The C1 parity separation against input-driven models also survives (0.968 against LEAK 0.827).
- L141 amendment 3 (touched): an 8,000-unit untrained leaky echo state network is "trained-like" on the forbidden index with a ridge readout in 7 of 9 noise-free worlds, but does not hold the quotient under the nearest-centroid rule (4 of 9; bar 8). On parity, the kill seen on paths 200-319 does not replicate on fresh paths 320-399 (0.944 against bar 0.947). R1 is undecided against a wide untrained reservoir, as the brief states.
- L136 / brief: R2 ("geometry present at step 0, training refines it") failed its step-0 test; the step-0 claims here rest on the forbidden index, whose shuffle reading (0.981) already limits them.
- Isomap R2 (0.957 against 0.005) is NOT part of this stretch's evidence. Keep it out.

Figure. (a) Quotient theory against oracle, 51 worlds. (b) Off-quotient mass and forbidden, required and sham indices at step 0 and final per condition (part1_fig1_effects.csv; part1_cohortA_20261121_shuffle_baseline_20261123/y1_shuffle_{0,final}.jsonl). (c) Forbidden index over 19 log-spaced checkpoints in the decisive hexagonal cells. (d) Wide untrained reservoir against trained, same worlds (overnight_20261130/reservoir/a3/t3.csv).

One cheap analysis. Register one scale for specificity (for example, forbidden minus sham at final divided by sham at step 0) and score it once on cohort seeds 25-29 from the stored shuffle-baseline rows. This settles the 8-of-15 against 14-of-15 disagreement without new runs.

======================================================================
RANK 3. Twin environments against animal data: repetition, morph remapping and heading
(figure 6: A1 morph track, A2 parallel compartments, SR and Bayesian hidden-state references)
Sections: L30 (20 Nov, twins built, line 2708), L33 (20 Nov, A_analysis_1 registration, line 3038), L35 (21 Nov, original seeds scored, lines 3155-3176; cohort registration 3129, amendment 3146). Forward: L38 line 4582 (cohort scored), 4148 (A3), L134 R5, L138, L139.

Question. Does a predictive learner trained in environments used with rats reproduce (a) repeated place fields in identical parallel compartments (Spiers et al. 2015; Grieves et al. 2016), (b) the prior-dependent remapping of a morph track, and (c) the heading dependence in parallel compartments (Harland et al. 2017)? Is each effect learned, or present at initialisation?
Why a neuroscientist cares: these are direct, falsifiable comparisons with published rat data, with successor-representation and Bayesian hidden-state models run in the same worlds.
Why an ML researcher cares: it shows how to test a model against an untrained baseline; the untrained network already "confirmed" the predictions, so the registration was changed to scoring change from initialisation.

Key results (original seeds 0-4; change from ckpt_0, paired, 95% t-interval, n = 5; registered in A_analysis_1 before training).
- E1 0.069 [0.057, 0.081] confirmed; E2 rare 0.107 [0.089, 0.124], frequent 0.035 [0.022, 0.048] confirmed; E3 0.359 [0.290, 0.429] confirmed; E4 0.443 [0.388, 0.498] confirmed.
- E5 FAILED: heading effect 0.053 [0.032, 0.074] (registered rule needs an interval including 0); equivalence secondary 90% [0.037, 0.069] against margin 0.0537: heading effect present. Rats show none (Harland et al. 2017, p = 0.31).
- E6 -0.028 [-0.076, 0.020] not confirmed (identity odour did not lower repetition).
- E7 rho(delay, learned split) -0.679, bootstrap [-0.802, -0.463]; permutation p = 0.083 over six worlds (smallest attainable 0.05). At initialisation rho was +0.814.
- Trained parallel repetition 0.840 against 0.48 in rats (Spiers et al. 2015).
- Cohort A (seeds 25-29, registered cohortA_fig6 + amendment 1, frozen before the originals were opened): same verdicts. E1-E4, E7 confirmed; E5 FAILED (0.050, 90% [0.036, 0.063]); E6 not confirmed; E7 rho -0.463 [-0.802, -0.247], permutation p 0.183 (L38 line 4582). File fig6_cohortA_20261121/figure/figure6_stats.json.
Files: fig6_20261120/figure_original_A_analysis_1/figure6_stats.json; animal values in project5_symmetry/Report/CITATION_PROVENANCE.md, "Figure 6 animal comparison values" (re-checked against Europe PMC full text, L35).

Controls and known-answer status.
- Untrained networks (40) measured before registration; change-from-init rule adopted because of them. Good practice.
- Repetition index rule v2 replaced v1 after v1 counted silent units as repeating (Bayes 0.405 under v1). No planted known-answer test recorded for the repetition index in this part.
- Bayesian and SR references: the A1 prior contrast is small (Bayes RMSE 0.023, n = 2,309 trials), so an A1 null would be weak; the repetition index cannot separate Bayes from SR in parallel compartments (both 0.000).

Later sections that confirm, weaken or overturn.
- Confirm: cohort replication of every verdict (L38).
- Weaken: E7 is confounded with task family (delay 0 = two A1 worlds; delay 5 = A2 worlds); within A2 the immediate-payoff odour world split least (0.022 against 0.050), against the delay account. Learned splits are small (0.007-0.082).
- Weaken: A3 repetition rises over learning in all 4 worlds (+0.357 to +0.241); Sun et al. report the opposite in mice. Second animal mismatch with the same sign as Carpenter (L38 line 4148).
- L134 keeps "rats match the networks on repetition" as R5. L138 recounts the Harland reproduction gate (0.307 MATCH, L142). Not touched by the failed instruments.

Figure. (a) Repetition in parallel compartments: network trained, untrained, SR, Bayes, rats (0.48). (b) Morph-track remapping against Bayes and SR for rare and frequent priors (E1, E2). (c) Heading effect: network (E5) against Harland rats. (d) Delay against learned split, with the task-family grouping shown. Data: the two figure6_stats.json files, twins_20261120/results_v3.

One cheap analysis. Score the registered A3 secondary (delay within one task family, 20 stored networks, gpu_mirror_61647713/runs/A3). It removes the family confound in E7 directly.

======================================================================
RANK 4. Does the map take the geometry of predictive distance? A registered, well-instrumented negative
(G3 on 230 existing networks, rooms follow-up, figure 5, G5)
Sections: L31 (20 Nov, G3 registered and scored, lines 2742-2761, 2799-2807), L32 (20 Nov, collinearity, line 2979), L35 (21 Nov, cohortA_fig5 v1 and v2, line 3190). Forward: L38 lines 4555-4576 (cohort figure 5, G3 originals at step 0, G5).

Question. Successor-representation and predictive-map theories predict that place-to-place distance in a predictive learner follows predictive distance (how similar the futures are), beyond Euclidean, geodesic and view similarity. Does it?
Why a neuroscientist cares: Stachenfeld et al. 2017-style predictive maps are a leading account of hippocampal geometry; a clean test in a trained predictive network is direct evidence about what predictive learning does and does not produce.
Why an ML researcher cares: what representational geometry a next-observation objective induces, with view similarity as the strong input-only alternative.

Key results.
- Registered verdict (predictions/G3_predictive_distance.json, before scoring): R1 NOT SUPPORTED. 11 of 27 conditions favour 5-step predictive distance, 16 a baseline; median delta -0.179; one-sided Wilcoxon p = 0.997; 230 networks, 0 excluded. File geometry_20261120/g3_verdict.json.
- Collinearity check: in arenas at k = 5, rho(pred_k5, view) 0.588-0.612 (VIF 1.53-1.61), so the test could distinguish them and predictive distance lost. A genuine failure, not an untestable result. At k = 1 the arenas cannot separate them (rho 0.935-0.950, VIF 7.97-10.38). File g3_collinearity.csv.
- Rooms, post hoc: partial of pred_k5 given view, Euclidean, geodesic and SR 0.322 [0.314, 0.329] (translated rooms, n = 11); 0.326 [0.317, 0.334] over all 41 room networks. File g3_rooms_effect.json.
- Confirmatory rooms test on new networks (cohortA_fig5 v2, O1) FAILED on originals and on cohort A: view control fails at sides 12 and 24 (-0.079, -0.072) (L38 line 4556).
- Step 0 against trained: the predictive-distance partial is present at step 0 and training lowers it in 9 of 12 distinct worlds, unchanged in 3 (L38 lines 4560, 4563); G3 originals 6 of 6 lower after training (-0.091 to -0.230).
- G5 local measure (closest 1% of pairs): AUC(-d5) minus AUC(-geodesic) +0.045 [0.010, 0.079] trained against +0.137 [0.091, 0.182] at step 0; d5 minus view rises from -0.049 to +0.002, in 21 of 21 layouts (L38 line 4571).
- O2 stretched box: log2 elongation 1.692 [1.616, 1.768] passes, but step 0 also passes (0.822); trained minus untrained +0.864 [0.649, 1.079]. Field area grows with arena size after training (32 / 68 / 137 cells) and is flat untrained (about 10).

Controls and known-answer status.
- Planted predictive-distance code rho = 1.0000; shuffled code |rho| <= 0.0188; planted place code favours Euclidean (0.567-0.777 against 0.085-0.225). Store-to-world mapping 0 unmapped steps. All 230 networks pass the gates. This instrument PASSED its known answers.
- Partial correlations over pairs: pairs are not independent; the network is the unit. No interval in the first exploratory pass.

Later sections that confirm, weaken or overturn.
- Confirm the negative: cohort figure 5 O1 fails again; G3 originals and step-0 scoring show training lowers the partial.
- Qualify: G5 shows training closes the gap between predictive distance and view similarity for the nearest places, and geodesic gains more.
- Ledger 136-142: not built on Isomap, TwoNN, betti-1, Gardner or magnification. It agrees with the brief's statement that R2 step-0 claims fail: here too, much of the structure is present at step 0. UNTOUCHED by the failed instruments.

Figure. (a) Registered verdict per condition, arenas and rooms (g3_verdict.json). (b) Collinearity: rho(pred_k, view) and VIF by k. (c) Partial correlation trained against step 0 per world (geometry_G3_originals_20261123, _step0_20261123, fig5 parts). (d) Field elongation and field area with arena size, trained and untrained (fig5_original_20261121b, cohortA_fig5_20261121).

One cheap analysis. Add the L137 input-only baselines (raw view, relu_rf, LEAK) to the G3 partial and G5 AUC on the same worlds. It tells whether the step-0 predictive-distance partial is the input's own geometry. Stored networks and the L137 baseline code.

======================================================================
RANK 5. Exact ideal observer for aliased worlds, and a linear theory of what learning keeps
(oracle, stub test, cue-lag and payoff sweeps, L5 theory; the L4 value and delay registrations it served)
Sections: L17-L20 (17-19 Nov), L21-L28 (19-20 Nov, L4 registration and seven amendments), L27 (L5 full grid, line 2538), L28 (L5_combination), L34 (theory section, line 3090). Forward: L38 lines 3490-3494, 4100-4146, 4566-4575 (L4 verdicts), L133.

Question. What does an exact Bayesian filter say each world allows (bound on the hidden variable, its predictive value V at horizon k, its delay), and can a minimal linear theory predict which distinctions a learner keeps and when?
Why a neuroscientist cares: it gives an ideal-observer reference for "how much a rat could know" in each task, separate from any model.
Why an ML researcher cares: a closed-form account of which latent modes gradient descent keeps under finite value and delay (per-mode dynamics, Fokam et al. 2026; Saxe-style modes).

Key results.
- Oracle equals ceiling_exact to 1e-12 and an independent enumeration on 200 random worlds to 2e-15 (L17). Reproduces the stored translated-room counts (301,357 room steps; ceilings 0.4999 and 1.0).
- Stub test, prediction written before the run: first k with nonzero value = max(1, min(stub - 5, link - 6)). Holds in 7 of 7 geometries (L19). Registered and passed.
- L5 full grid: simulated and predicted split time agree within 10% in 227 of 257 finite cells with aligned initial weights, against 34 of 257 with random weights (43 cells split where the theory predicts none) (L27). Registered combination form at the 0.04 bar: holds in 14 of 16 slices with D >= 1 (separable 1 of 16) (L34 correction).
- Route bounds for matched information: 0.8954-0.8977 (SE 0.0165-0.0226, 137 exits); each drops to 0.5000 with its channel off (L19, L31 M6).

Failures, stated as failures.
- The room latent has no payoff in the first design (V 5e-35); the 256-fold contrast effect is contrast squared, an oracle check only (L17, L19).
- Payoff length cannot reach the tenfold bar at k = 5 (ceiling min(n, k)); 4.998-fold (L19, L20).
- The registered within-group primary lag never fires for derived targets (largest term 2.6e-16); the parent's own error in amendment 3 (L25).
- Contrast 0 is not a value-zero control (bound 0.7354 against 0.7953) (L23).
- L4 outcome (L38): value claim FALSE on both seed sets; contrast rise 0.767 [0.429, 1.104] rests on c144 alone (without it 0.048 [-0.018, 0.115]); split-order tests untestable (2 of 5 networks split); pooled order fails to replicate on the cohort. The value-speed law gets weak evidence against (coefficient +0.69 [-0.62, 1.99] against 2.30 predicted), and the speed claim is withdrawn (L38 lines 4122, 4129).
- L133 falsified the gradient-reach account; L134 moves the room-loss mechanism out of the paper.

Known-answer status. Oracle: passed (two independent references). L5 theory: tested against its own simulation, not against trained networks (aligned start only). RA/PAA (used in X0.1): see "registered and passed" below.

Figure (methods or extended data). (a) Oracle bound and V by world family; (b) stub-test prediction against measurement; (c) L5 predicted against simulated split times, aligned and random starts (L5_20261119/analysis_full, reports/data/L5_paper_numbers.csv).

One cheap analysis. Fit the L5 split-time prediction to the stored L4 split times only in the c144 and payoff worlds where networks split, and report the misfit. It states plainly whether the theory describes any trained network.

======================================================================
REGISTERED AND PASSED, OUTSIDE A STRETCH
- RA known-answer audit and fix (L24-L25, L27). A last-visit fill in isotypic.rate_maps (since 2026-07-11) halved RA. Synthetic case: published RA 0.911, isotypic on raw states 0.386 (misses the fold). Fix c9190071 with regression test. Recompute over 129 source networks: RA means 0.0237/0.0380/0.1122 -> 0.0905/0.1071/0.2345; "85%" -> "79%"; no test conclusion changes (rate_maps_fix_20261120/numbers_new_fixed.json). Also found eLife main.tex:432 p = 1.8e-4 where the CSV gives 1.08e-5.
- RA ground truth (L24): published and isotypic codes pass (C4 positive 1.000, negatives -0.083 and -0.001); legacy compute_ra fails (0.566 on a fourfold-invariant code). All are blind to a C2 fold.
- X0.1 reproduction (L22-L23): R6 half-life, R7 oracle ratio 337.5, R8, R9 pass. R1 15 of 16 (S4 parity 0.9107 against minimum 0.9109, seed spread).
- Twin leak test of the frozen rodent policy: 0 of 200 (L32).
- RatInABox port matches movement statistics (speed 0.0933 against 0.0930 m/s; near-wall 0.243 against 0.248) (L31).
- L4 path-count prefix check: 20,000-path caches equal the 10,000-path caches on every kept step, 20 worlds; negative control differs (L34).

NULLS THAT TEACH
- Replay readouts fail the untrained control. P2's registered continuity readout scores 0.997 on untrained networks (n = 8); the fold paper's coverage reads 1.145x wake at checkpoint 0, and untrained sequenceness 0.241 against 0.373 trained (L31 line 2932). The published replay claims (elife main.tex:351-379, 624-628) rest on readouts that fail this control; all 12 published coverage ratios also failed reproduction (X0.1 R3).
- P1 registered sign failed (+0.38, p = 0.014, n = 40, predicted negative); P1b failed its own validation; P1c met its registered direction (Spearman -0.87, n = 24) but the correlation comes from the three heading encodings, not from merging (within encoding p > 0.13).
- betti-1 raw measure invalid: a loop in 47 of 81 no-loop codes (L31). Consistent with the brief: betti-1 is a failed instrument.
- Natural scenes: one view identifies the orbit in the C4 arena (0 of 1,296 states share a view across orbits), so arena position decoding measures the view in every arm; only twin rooms need memory (L31 line 2865).
- Senses: across senses the bound and the delay move together; Y3b matched the bound on average but not at payoff onsets (0.28 against 0.44 and 0.555), so it was withdrawn before training (L32).
- Rodent policy: delays in steps are mostly time, not distance (rodent 86.5 steps against 40 random walk, but 11 against 10 cells moved) (L31).
- Fourfold arena: the quarter-turn member has no predictive value under all 12 heading signals (below 3e-33), so value cannot be varied there (L19, L20).
- Early local pilot (L13-L15): GRUs beat the current-input control on prediction and coordinate decoding in 27 of 27 pairs, but texture-aliased GRU navigation reaches 56.25% against 75% for the control; sRSA > 0.6 in 2 of 36 networks at 600 updates and 1 of 36 / 0 of 36 / 2 of 36 after continuation to 2,000 (full BPTT / one-step credit / frozen). Training was 40 to 130 times shorter than the 80,000-update work, so it says nothing about converged maps.
```

#### A5. Ledger reader, sections 36 to 47

Source: `~/symm/results/project7/synthesis_20261130/ledgerC.txt`

```text
ledgerC: strongest stretches in EXPERIMENT_LEDGER.md lines 3207-4817 (sections 36-47, 21-24 Nov 2026)
Reader: ledgerC. Read every line of 3207-4817 with the Read tool. Searched forward to section 142 for confirmations and reversals.
Spot checks on cpu-angad (small reads; numbers match the ledger): weights_20261121/latch/confirm/confirm_score.json,
latch/matched/matched_score.json, latch/extended/extended_score.json, causal_cohortA_store_20261121/cohortA_fig2_store_verdicts.json,
weights_20261121/donor_summary.json, T_integrator_scoring_20261122/summary_both.json, Y3_loss_arms_scoring_20261122/aggregate/registered_stats.json.
Paths below are relative to ~/symm/results/project7/ unless stated. "Registered" = rule frozen before the data were read.

Section 38 note. Section 38 runs from line 3389 to 4588. It holds about 1,200 lines of dated entries from 21-23 Nov.
Most of the stretches below live inside it, not in separate numbered sections.

General drawbacks first
- Most work in this range is EXPLORATORY. The registered and confirmed results are few: the loss-weight confirmation, the
  figure 2 causal claim, the figure 5 O2/O3 rules, and several registered FAILURES.
- The causal ratio rho (F_network / F_ideal) is ordinal within one world only. Planted finite holds (ledger 38, 23 Nov):
  Q1 monotone in T PASSED in 5 of 5 worlds; Q2a cross-world comparability FAILED. Class labels (holds / partial / does
  not hold) are withdrawn everywhere. Every cross-world rho statement (for example "the split follows world family",
  mean-V Spearman 0.854 over 15 worlds) is not supported.
- The F instrument failed its first calibration bars (perfect planted hold reads median F 0.72, bar 0.8-1.25). The
  ideal-referenced ratio was introduced to correct that; it is validated only as an ordinal measure.
- Shared step-0 weights (ledger 142): many conditions share one ckpt_0 per seed (for example M7_rooms_translation and
  ROOMS rooms_translation). Counts over conditions are not independent replications.
- The tests of 136-142 that failed known answers (Isomap, TwoNN, betti-1, Gardner pipeline, magnification coefficient)
  are NOT used by any stretch below. R2 step-0, R3, R4 room-specificity and R1-vs-reservoir touch stretches 5 and 6 only.

=====================================================================================================
STRETCH 1 (strongest). The loss weight of a sense sets how long a predictive RNN holds that sense's hidden distinction.
Ledger 38 entries of 22 Nov 17:27 to 23 Nov 12:40; section 39 (23-24 Nov); later section 98 test 1 (26 Nov, line 5673).
-----------------------------------------------------------------------------------------------------
Question. In Y3 worlds (one arena geometry; a 4-class quadrant latent signalled by a wall or odour cue), the trained
networks hold the cue class for only a few steps, far below the exact Bayes filter. Does the weight of the cue channel in
the network's own prediction loss set the hold? Which other factors move it (training time, cell type, horizon)?
Why care. Neuroscience: it tests whether what a predictive map keeps follows the error signal it is trained on, which is
a learning-principle claim about hippocampal predictive maps (successor-representation and next-view accounts). ML: it is
a controlled, causal (state-swap) measurement of memory retention in RNNs under loss reweighting, with an exact
observer as reference, and it shows cross-target competition under plain SGD.

Key results
- CONFIRMATORY (registered confirm_registration.json 5604b78b, 23 Nov 11:18:06Z, before any arm L/E F on these seeds;
  latch/confirm/confirm_score.json; exact sign-flip tests, Holm). Seeds 23-31, n = 9 networks per cell, unit = network
  (independent seed). Metric rho at the world's required median lag.
  - Wall, arm L (variance-normalised loss, cue weight up) minus original: median +0.461 [0.396, 0.502], 9 of 9, Holm p 0.0059.
    Baseline: original rho median 0.209 [0.121, 0.322]; L 0.669.
  - Odour, L minus original: +0.239 [0.191, 0.339], 9 of 9 (seed 28 +0.001), Holm p 0.0059. Original 0.047, L 0.339.
  - Wall, arm E (wall input and target scaled down) below original: 0.205 lower [0.134, 0.252], 9 of 9, Holm p 0.0059.
    E median 0.005.
  - Matched-anchor robustness check (registered 7b7d6b5c; latch/matched/matched_score.json): all three pass again,
    wall L +0.465, odour L +0.359 (8 of 9), wall E 0.212 lower.
- Registered decoder-based test (Y3_loss_arms 0827d243 + amendments 1-6; Y3_loss_arms_scoring_20261122/aggregate/
  registered_stats.json; 12 seeds, 96/96/48 networks): D_O (wall minus odour retention, original) 0.0247 [-0.0039, 0.0532];
  D_L -0.0741 [-0.1084, -0.0399]; Delta 0.0988 [0.0827, 0.1149]. Registered verdict "shrinks"; the salience account is
  falsified. Caveat: this decoder (dq) reads input-visible codes (stretch 3), and the independent review (23 Nov) says it
  does not "agree in direction" with the causal result.
- Extended training (T_extended_training 2781342c, registered; latch/extended/extended_score.json; seeds 20-22, n = 3 per
  world): wall rho 0.252 / 0.569 / 0.639 at 80k / 160k / 320k; odour 0.041 / 0.263 / 0.190. Delta 320k-80k +0.268
  [0.126, 0.410], n = 6. Registered reading "finite-training plateau" TRUE; monotone clause fails on odour. A second
  scorer reproduced the numbers.
- GRU cell (exploratory secondary; latch/arms/gru/ideal_table.json): wall 0.262 -> 0.781, odour 0.034 -> 0.512 (n = 3);
  matched anchors 13 of 13 GRU above original. The GRU registered primary (decoder S* x delay) FAILED (+0.020 [-0.064, 0.104]).
- Horizon k = 1 / 5 / 20 (T_horizon 146fc117): registered primary FAILED (JT p 0.531); post hoc fixed-lag p 0.0496. Not a lever.
- Section 39 analysis A (exploratory, frozen 47ee2629 before scoring; seeds 23-31, n = 9): raising the cue weight lowers the
  gain of every other belief mode: wall -0.069 [-0.089, -0.050], 51 of 51 modes; odour -0.112 [-0.141, -0.083], 49 of 49;
  step 0 0.000. Learning clock: log T falls with log mode value, slope -0.410 (wall), -0.365 (odour), n = 12 seeds.
  Value equals variance under the unweighted loss, so this is a statement about scale.
- Section 98 test 1 (26 Nov, Vast, $0.81; reports/data/t1_optimizer.csv; n = 5 per optimiser): cross-mode cost negative in
  5 of 5 seeds under RMSprop, Adam and SGD. Retention gain from L: RMSprop +0.376 to +0.460 (5 of 5), Adam +0.255 to
  +0.407 (5 of 5), SGD 3 of 5 clearly above 0. The RMSprop scope limit of section 39 is lifted for direction.

Controls present. Original vs L vs E arms on identical worlds and seeds; step-0 networks (rho -0.01 to 0.01 at world
median; single networks range wider, review 23 Nov); same-room donors; matched anchors; identity checks of continued
checkpoints (bit-equal at 80k); fresh seeds for confirmation; second scorer for extended training; three optimisers.
Known-answer status. Donor-swap F: zero-hold passes; perfect hold reads 0.72 (failed bar); planted finite holds give rho
monotone in T in 5 of 5 worlds (Q1 pass) but not comparable across worlds (Q2a fail). Exact-filter ideal validated to 1e-9.
The class-mean code, sheet measures (section 39 B), and S* decoders were shown NOT to track the hold (B2 failed; S*
misses the GRU gain).

Later sections. Confirm: section 98 test 1 (optimiser), section 98 C (wall logistic asymptote 0.663, weak forecast).
Weaken: section 39 says arm L changes optimisation more broadly than one column's value, and arm E scales input and target
together. "Strongest evidence for the value account" and "rho orders exactly as effective value across 5 cells" were
withdrawn (holds inside each world only). The value-threshold rule (dqq p90 >= 1.6) FAILED by its letter. The L4 value
claim FAILED (stretch 7), so value alone is not a general law: loss weight, training time and gating all raise the hold.
Ledger 134 scope: this stretch sits outside the R1-R5 spine; the closest spine item is R4.g (view-loss reweighting, ledger 140).
Untouched by 136-142: no failed instrument enters it.

Figure. (a) rho vs lag curves, original / L / E, wall and odour, with the ideal curve; (b) per-seed paired dots for the three
confirmed contrasts (confirm_score.json, matched_score.json); (c) rho at 80k/160k/320k (extended_score.json); (d) GRU vs tanh
(latch/arms/gru/ideal_table.json); (e) section 39 mode gain change, cue vs non-cue modes, by optimiser
(manifold_20261123/A/score_final.json, reports/data/t1_optimizer.csv).
Cheap analysis. Matched-anchor rho for arms seeds 20-22, horizon and vision, which were never matched (listed "Not matched"
in ledger 38, 23 Nov 12:26). Also an equivalent-half-life table recomputed with matched anchors on both the network and
the planted series (the published version was withdrawn for mixing anchor sets).

=====================================================================================================
STRETCH 2. The room is held and used where forecasts depend on it, and lost across a silent interior.
Ledger 38 (figure 2 cohort, weights Q1, window test, donor test, Q2 rooms, 21-22 Nov), section 40 M (M1, M7, N2),
section 41 P1 and H, section 42, section 46; later 50 (R1), 52 (Q), 98 C, 129, 132, 133, 134.
-----------------------------------------------------------------------------------------------------
Question. In the two-room translated maze the ideal observer always knows the room. Does the trained next-view RNN keep
it, where, for how long, by what dynamics, and does use match decodability?
Why care. Neuroscience: repetition vs separation of identical compartments is a classic hippocampal question (Skaggs and
McNaughton 1998; Spiers 2015; Carpenter 2015); a place-dependent hold is a concrete, testable prediction. ML: a clean
case of credit assignment across a silent stretch, and of decodable-but-unused memory.

Key results
- Figure 2 cohort store arm (REGISTERED, seeds 28-32, n = 5; cohortA_fig2_store_verdicts.json sha256 2ed3b02f): side
  ablation minus random 0.375 [0.327, 0.422]; value minus no-value 0.353 [0.311, 0.394]; 1-D patch minus random 0.596
  [0.510, 0.683]; late-lag patch minus decodability (lags 21-30) 0.378 [0.350, 0.407]. Online arm replicates (0.378,
  0.656, 0.369). FAILED: position-control check (1.434 [-0.583, 3.452]; online 2.161). "Same clock" NOT supported;
  causal outlasts decoding 1.29-1.59x per network.
- Donor test (registered 79fd9083; weights_20261121/donor_summary.json; n = 13 networks): real other-room state patched at
  the cue switches predictions, F first bin median 0.899, 13 of 13 above 0.5; persists T_abs median 23.08 steps; same-room
  donor F 0.044. Linearised dynamics (Q1, registered): T_dyn median 2.99 steps, 12 of 12 shorter than causal and decoding.
  So the hold is nonlinear.
- Q2 rooms (exploratory, M5 n = 8): cutting W_hh reads of sidek drops D_sidek 0.989 -> 0.132 (control 0.998).
- Window test (registered): the window information is a step at the cue; cue-free re-inference excluded.
- P1 (section 41, exploratory, 8 networks, 83,725 anchors): interior decoder 0.974 / 0.656 / 0.262 / 0.055 at lags
  4-10 / 11-15 / 16-20 / 21-30; door swap D 0.553 ... 0.253 at lags 21-30; corridor arm D 0.82-0.86 to lag 30. On 99.2%
  of interior steps the two rooms give the same ideal forecast.
- Section 50 R1 (parent recomputed): door states matched on cell, heading, room and lag 16-50: scaled accuracy 0.872 with no
  interior step vs -0.006 with >= 10 interior steps (n = 2,706 per group, 8 networks; minimum network 0.769). Leaky
  integrator 0.720 vs 0.521; step 0 0.041 vs 0.016. Second code base: 45 of 45 networks above 0.55.
- Section 40 M (exploratory): plain prediction room half-life 14-17 steps across BPTT window (M1), path length, width
  (M7) and seeds of a second code base; window does not change retention. M7: report-trained networks keep a decodable room
  but their twin-swap effect is LOWER: -0.194 [-0.243, -0.144] at 250 units.
- Section 52 Q3 (exploratory, parent recomputed): report-trained networks lower the view loss on the 0.8% of steps where
  the room matters and raise it on the other 99%; "search failure" not supported.
- Section 41 H, animals (Harland 2017, exploratory): compartment identity stays near 1 at all times since entry in 7 of 7
  parallel rats; none of the four outcomes fired. Networks: 0.24 in the first bin, then about 0. Ledger 138: 7 of 7 rats
  above permutation limit, mean 0.973 [0.915, 1.024]. The network decline has no counterpart in these rats.

Controls. Random 1-D and random subspace ablation; same-room donor; same-lag donor; leaky integrator and echo-state codes
(section 41 P); step 0; report arms; position decoding.
Known answers. Decoders: planted-code checks; L3/M5 half-life recovered at 0.963-0.968 of truth. Q1 Jacobian gain passed
107 ground-truth cases and the LayerNorm cell after calibration. Planted gate in P1 missed one bar (0.056 vs 0.05), disclosed.
"Two clocks" (view 16.7 vs belief 32.6) WITHDRAWN: a leaky integrator gives the same ratio (2.04).

Later sections. Confirm: 98 C (door G above lag 50 flat at -0.007 to 0.011 from 1,818 to 160,000 updates, 6 networks); 129
(leaky cell keeps the room 5 of 5 at 320k at matched loss); 132 addendum (forecast depends on the room on 38-39% of long-lag
door steps; room lost there; credit assignment reading). Overturn: 133 falsified the gradient-reach account. Ledger 134 moves
the mechanism (127-133) out of the paper; the room loss stays as a result. Section 50 blocked the door half-lag 33.1, the
door lag curve, "place-gated" and "present and unused" wording. 136-142: R4 (report head makes a rigid translation) is NOT
room-specific per the brief (140 R4.a); this affects report-arm interpretation only, not the prediction-only room loss.
Figure. (a) maze and ideal-forecast dependence by place (132 addendum); (b) R1 matched-history door contrast with leaky and
step-0 references (robust_20261124/check/parent_RH); (c) donor swap persistence vs decoding (donor_summary.json); (d) figure 2
causal patch vs decodability by lag (cohortA_fig2_store_verdicts.json); (e) rats vs networks identity vs time since entry
(coverage_20261124/H/rats_main.csv).
Cheap analysis. R2-R4 of section 46 in the second code base (M1, 30 networks) were not run (section 50); they need only
stored networks.

=====================================================================================================
STRETCH 3. Decodable is not retained, and decodable is not used: the decoding pipeline measures current-input visibility.
Ledger 38, 21 Nov 19:07 (probe floor) to 22 Nov 15:00 (input visibility), plus odour lag-matched decoding, section 39 B,
section 40 M7, figure 4 S2 decomposition (23 Nov).
-----------------------------------------------------------------------------------------------------
Question. Do the standard linear-probe measures (timing classes, code strength S*, split times) measure retained memory?
Why care. Neuroscience and ML both read memory from decoders. This stretch shows on known answers where that fails.

Key results (mostly exploratory, several registered instrument tests)
- Probe floor (registered checks; L4_diagnostics_20261121): synthetic planted 0.2 recovered as 0.037; false splits 23 of 100
  at zero; every registered check FAILED. Real-state planting: false splits 8 of 50 (16%) at both lags, floor depends on lag.
  So "most distinctions never split" is largely a floor, and the cohort L4x splits (5 of 30) equal the false-split rate.
- Timing floor test (registered T_timing_floor 5c13ee63) FAILED: detection falls with delay at fixed planted strength
  (tau -0.40 [-0.63, -0.16] at 0.001). The pooled Cox delay effect (-1.12) was WITHDRAWN as a speed claim.
- Input-only control: in 16 of 17 worlds with a detected step-0 code, the current input alone reads at least as strongly.
  Input-only k = 1 readout vs in-range fraction, world-level rho +0.78, p 5e-5 (40 worlds, exploratory).
- Odour lag-matched decoding (registered a19fd3d3): odour decoders read 0.06-0.34 at lags 6-18 where F is -0.01 to 0.12;
  wall decoders track F (Spearman 0.92-0.99). Dissociation stands for odour only.
- M7 report arms (section 40): decodable room, lower causal use (-0.194, -0.198, -0.094 by width).
- Figure 4 S2 decomposition (post hoc, cohort seeds 25-29, 9 worlds): positive dq slope +0.122 is the fall of untrained
  q (-0.126 [-0.155, -0.096]); trained q -0.004 [-0.012, 0.004], near chance in all 9 S2 worlds.
- Section 39 B: sheet separation (B2) FAILED to rank networks better than the class-mean code; B3 FAILED.
Controls. Planted codes in synthetic and real states; step-0 networks; input-only readouts; causal F at matched lags.
Status. Each instrument failure is a registered or recorded known-answer result. The input-visibility reading is post hoc.
Later. Consistent with 134 (instruments must be validated); 137/138 known-answer gates continue this practice.
Figure. (a) planted vs recovered strength, synthetic vs real states (recovery_table.csv); (b) detection vs delay at fixed
planted strength (timing_floor/floor_table.json); (c) input-only readout vs in-range fraction (review/input_link_*.json);
(d) decoder vs F by lag, wall vs odour (lagdecode2_summary.json).
Cheap analysis. A fresh-seed check of the input-visibility rho (cohort seeds) separated over worlds, not seeds (the cohort
A6 rho 0.741 replicates over seeds of per-world constants only).

=====================================================================================================
STRETCH 4. Predictive RNNs merge look-alike places where rats separate them.
Ledger 38 (Carpenter twin on M6, competing models, test 3 integrator, Colgin twin, A3 vs Sun, A2 rate remapping, unit sets,
M6 ideal-referenced table; 21-23 Nov), section 41 H; later 138, 139.
-----------------------------------------------------------------------------------------------------
Question. In worlds with aliased compartments, do networks separate them over learning, as mEC grid cells (Carpenter 2015)
and task-relevant CA1 (Sun 2025) do, or merge them?
Why care. Direct comparison to named animal findings; competitor models run on the same worlds (owner rule).
Key results
- Carpenter twin on M6 (registered T_carpenter_twin 06106ac3): identifiability prediction FAILED, final r_junction < r_none
  in 1 of 5 pairs (p 0.969); r rises in 10 of 10 networks (rho 0.90-0.97); planted tests 10 of 10 passed.
- Competitors (competitors_20261121/matched/matched_table.csv; 11 of 11 tests): M6 junction between-room r RNN 0.581 ->
  0.978; observation-based SF 0.989; SR on true states -0.024. Side accuracy RNN 0.526, SF 0.606, CSCG 0.598, SR 1.000.
- Test 3, room supplied by an exact absolute-position integrator (registered T_integrator_carpenter 422f33a8, n = 10 pairs):
  primary passes by letter (9 of 10, p 0.0107, median 0.023) but is carried by the step-0 input difference; final r
  0.978-0.980 in all arms; room decoder 0.577 -> 0.732 in the integrator arm. Decode-but-repeat. The review (23 Nov) says
  "merge comes from the objective" is NOT a registered or established conclusion.
- M6 ideal-referenced rho 0.001-0.003 at the median lag in all 5 cue-informativeness worlds (0.05-1.0 bits).
- Unit sets: M6 r rises in all units (+0.528) and in the top 50 room-informative units (+0.502), so not a readout artefact.
  A3: the population barely separates, but a selected decoder minority separates strongly (PV correlation falls 0.49-0.87),
  in line with Sun 2025 at the unit level.
- Colgin twin (registered d03d3686, setting B): FAILED, 6 of 10 pairs, p 0.461; no orthogonalisation (PV r 0.73 vs 0.76).
- A2 rate remapping (registered 908f4ba8): met in 5 of 5 trained AND 5 of 5 untrained networks, so no specificity.
- Rats (41 H; 138 C2): compartment identity held in 7 of 7 rats; networks fall to about 0.
Known answers. Planted tests pass for the M6 r measure and competitors; CSCG has 3 seeds and few paths; Colgin A, faithful
Carpenter and BVC not run (budget).
Later. 139 compares learned hippocampal models on R1, R4, R5. Ledger 134 R5 states "rats match on repetition but not on
holding identity", which this stretch supports. 142: SF-obs and SF-room identical values explained (not a bug).
Figure. (a) M6 between-room r over training, RNN vs SF vs CSCG vs SR (table_long.csv); (b) test 3 decoder up, r flat
(summary_both.json); (c) A3 population vs decoder-unit PV correlation (unit_sets_summary.csv); (d) rat vs network identity.
Cheap analysis. Run the faithful Carpenter twin geometry (corridor start) through the competitor models only (CPU), to give the
animal-faithful world a model comparison without GPU training.

=====================================================================================================
STRETCH 5. What training does to map geometry: field size, barrier and stretch effects, and predictive distance.
Ledger 38 figure 5 originals and cohort (21-23 Nov), G3 originals, G5, section 40 G and F, section 43; later 134 R2/R3, 137, 138.
-----------------------------------------------------------------------------------------------------
Question. Does predictive training make the map follow predictive (k-step) distance beyond view similarity, and which
classic place-field effects (stretched box, barrier, field size with arena size) are learned?
Why care. Links to O'Keefe and Burgess 1996 (stretch), barrier remapping, and to the claim that place maps encode predictive
distance (Stachenfeld et al. 2017).
Key results
- O1, predictive distance beyond views (registered G3_rooms): FAILED in originals and cohort. Cohort partial 0.305 / 0.150 /
  0.166 (room sides 6 / 12 / 24); view control passes at side 6 (0.140) and fails at 12 and 24 (-0.079, -0.072). n = 5 per world.
- O2 stretched box (registered): PASSED, log2 elongation 1.687 [1.574, 1.799] originals, 1.692 cohort. Step 0 also passes
  (0.822); trained minus step 0 +0.864 [0.649, 1.079] (post hoc). Boundary-vector code 2.114.
- O3 barrier (registered): PASSED, 0.140 originals, 0.154 cohort; step 0 0.108; trained minus step 0 +0.033 [0.005, 0.060].
- Training LOWERS the global predictive-distance partial: 9 of 12 distinct worlds fall, 3 unchanged (figure 5); G3 originals
  6 of 6 negative (-0.091 to -0.230). G5 local measure: d_5 AUC rises 0.878 -> 0.904 and its gap to view similarity closes
  (21 of 21 layouts), but the registered contrast is larger at step 0.
- Field area: trained 32 / 68 / 137 (arena x1/x2/x4), untrained about 10, flat. G4 field area vs autocorrelation length
  Spearman 0.943 passes but length and arena size correlate 0.943 (confounded); section 43 VOID in 4 of 6 families.
- G2: training moves the matrices toward the boundary-vector model (-0.106). G7 goal readout FAILED (-0.166).
- Section 40 F (exploratory, 9 of 10 Holm): a sense that is a loss target leaves state drive; an input-only sense leaves
  almost none (Y3 odour 0.00108 vs 0.00003). Place units rise in 87 of 87 worlds; no grid units; head-direction at null.
Touched by 136-142. The brief reports R2 step-0 FAILS and R3 FAILS. The step-0 passes of O2/O3 and the step-0 partial bear on
R2. The magnification coefficient failed its known answer (137 K4 24 of 36; 137 claim "training raises magnification above
the input" failed 36 of 36), so no R3 statement may rest on it. Field area, elongation and barrier fraction do not use
Isomap, TwoNN, betti-1 or the magnification coefficient.
Figure. (a) elongation and barrier, trained vs step 0 vs BVC code (fig5 parts, fig5_step0); (b) partial correlation trained vs
step 0 per world (G3 originals, fig5 parts); (c) field area vs arena size, trained vs untrained.
Cheap analysis. O2 and O3 with a known-answer pair (planted BVC and planted Gaussian place code through the same field
detector), so the trained-minus-step-0 gains have a scale.

=====================================================================================================
STRETCH 6 (weakest of the six). Symmetry and the fold: what the inputs hide, and how much history the networks use.
Ledger 36 (Y2), 41 (findings and P2), 47 (F0, K1); later 50 (K1), 53 (history gap), 137, 141, 142.
-----------------------------------------------------------------------------------------------------
Question. In symmetric arenas, do networks map input-equivalent poses to one state (fold), and do they use history beyond
the current input?
Key results
- F0 (47, parent exact enumeration PASSED): the printed theorem is false as worded. The inputs hide one group element per
  path; the exact observer knows the start-relative twin at every step (best accuracy 1.0 under const and axis).
  Across-path statistics cannot show a fold.
- K1 (50): frozen outcome VOID. Axis and const networks (20 of 20) have within-path index below 0.1 from lag 10, and do not
  read the start-relative member beyond the memoryless floor (0.712 vs 0.705), while leaky and echo-state codes do (0.806,
  0.862). The all-pairs index fails as a memory instrument.
- History gap (53, parent recomputed, 76 networks): share of the input-to-history gap 0.943 (C1 axis) to 0.754 (C2 flip);
  every network exceeds its input limit. The section 41 statement "networks fall below the input limit" was a decoder artefact.
- Y2 (36): equivariance rule passes 5 of 5 at step 0 and final, so it shows the kind of symmetry, not learning.
- Figure 1 cohort (38, 23 Nov): FAILS its registered overall falsifier (O5 14 of 15, O6 4 of 6). Specificity of forbidden
  merges over sham depends on the scale.
Touched by 136-142. 141: C1 parity separation 0.963 trained; untrained leaky ESN reaches 0.961 at 8,000 units on one path set
and 0.944 (below bar 0.947) on fresh paths. R1 is undecided against a wide reservoir; the defensible claim is width
efficiency (500 trained units vs 4,000-8,000 untrained). LESN holds the quotient in 4 of 9 worlds (primary rule fails).
Figure. history-gap share per cell with input limit and ceiling (Report/data/history_gap_path_only.json); reservoir width
curve (reservoir/wide/wide_curve.csv).
Cheap analysis. Rerun 141 test 1 on more fresh paths (a new path bank) to settle the path-set dependence of the C1 kill.

=====================================================================================================
Registered and passed, outside the stretches
- Figure 6 A3 primary (A3.json): rho 0.791, p 0.0002, n = 20; present at initialisation (0.793 -> 0.979). E7 secondary passes
  over 10 worlds (rho -0.812) but within A3 the delay account is contradicted (+0.419, p 0.037).
- Figure 6 cohort: E1, E2, E3, E4, E7 confirmed; E5 FAILED; E6 not confirmed (fig6_cohortA_20261121/figure/figure6_stats.json).
- Figure 4 cohort E1 pooled slope -0.018 [-0.031, -0.005] confirmed; registered falsifying outcome MET at matched bound.
- Continual learning core (T_CL_core c88432fb; T_CL_core_scoring/readings.json): H1 erosion D 0.173 [0.073, 0.273] (carried by
  vision_C1), H6 savings 0.968, H7 A speeds B (-0.216); H2, H3 contradicted; H4, H5 not supported. Pilot GO (D 0.056).
- Weights non-composing control (registered): write and hold must share a direction; restoring both recovers about 60% of
  the S2 gap.
- Y1 rule passes 170 of 175 networks; step-0 forbidden index above sham in 15 of 15.

Nulls that teach
- L4 value and delay (sections 36-38, cohort 23 Nov): value claim FALSE on both seed sets; contrast A1 rise rests on one level
  (c144); every split-order test untestable or no match; the section 37 table row "L4 fails" applies. Value pilot 0 of 2 at
  v64 and v128.
- Delay predicts acquisition time: withdrawn (timing floor; in-range split times tau +0.16 [-0.25, 0.55]).
- Four explanations of the short Y3 hold failed or were withdrawn: delay, tracking at quadrant crossings (crossing split),
  latent dwell (labelling artefact), cue informativeness up to 0.84 bits; M6 varied informativeness 0.05-1.0 bits, rho null.
- Value-of-hold (intervention 8): closed as not measurable; three designs failed their rooms positive reference.
- Latch at acquisition (H-hold mechanism): P1b and P2 FAILED.
- Prediction horizon: not a lever (registered primary failed).
- DANDI 000447 regions: behaviour-only decoder reaches 0.83-1.00 inbound; no memory-held distinction beyond behaviour.
- Section 39 A1 (value ordering of belief modes) FAILED; A2 not supported; "afford" as a capacity limit has no support (non-cue
  gain still rising at 320k).
- Calton 2003 comparison (41 P3): networks become less directional when heading is silenced; rats more. Opposite sign.

Process facts a reader should know
- Registered code drifted on ~/symm/repo (no version control); cohort figures 2/4/6 were scored from rebuilt trees at the
  registered hashes (38, 23 Nov).
- The loss-arm amendment of 22 Nov 17:32 was written after some arm L jobs finished, unread (parent correction 23 Nov).
```

#### A6. Ledger reader, sections 48 to 105

Source: `~/symm/results/project7/synthesis_20261130/ledgerD.txt`

```text
LEDGER READER D (ledgerD). EXPERIMENT_LEDGER.md lines 4818-5829, sections 48 to 105 (24-26 November 2026). Read in full. Read-only; nothing run except small recounts of stored rows (listed at the end).

GENERAL NOTES ON THIS PART OF THE RECORD
- Two sessions wrote into these sections at once. Sections 65 (retention, first copy), 66-70, 72, 75 (matched maps, input history), 77 (recurrent feedback), 78 (compass frames), 79 (moving actors) and part of 80-81 came from a second session (cue_revision_20261125, project7_retention/analysis/manifold). The parent session wrote 48-64, the T-A result (second "65"), 71, 73, 74, 76, 79-80 results, 82-105. Duplicate numbers: two 65s, two 98s (cite 98 "register tests" and 98 "latent variables").
- Almost everything here is EXPLORATORY on stored networks. Registered rules fixed before data: T-A (64/65), T-B (76), section 87 G1-G4 and S1-S2, section 92 H1-H3, section 98 register test 1 (optimiser), section 103, section 104, section 105 gates, some frozen sub-criteria inside 67, 68, 72, 75, 77.
- Shared initialisations (ledger 142): M7 and ROOMS rooms_translation share step-0 states per seed; T-A k5/k13/k20 share step-0 states per seed (paired design, not independent across k); round3 roomaux and M7 share initial weights for overlapping seed labels (ledger 67). Counts across these sets are not independent replications.

=====================================================================
STRETCH 1 (strongest). Predictive networks lose a hidden context (the room) inside the rooms and hold it only near poses that reveal it; neither a longer forecast horizon nor a past report keeps it.
Sections 50, 56 (K4/K5), 61, 64, 65 (T-A result), 71, 73, 74, 76 (T-B), 79, 80 B/C/V, 83, 84 A1/A2/B, 87, 91, 92, 93. 25-26 Nov 2026. Later: 127 census, 128, 130, 132, 133, 134.

Question. When a recurrent network learns to predict its next views in a two-room maze where the rooms look the same inside, what decides whether it keeps which room it is in? Is the loss a limit of the forecast horizon, of the objective, or of the dynamics?
Why a neuroscientist cares: rats keep compartment identity in visually identical compartments (Duvelle et al. 2021 cited in 134/131); this stretch shows a predictive learner does not, and says where it does hold it. Why an ML researcher cares: a clean case where a self-supervised predictive objective discards information that is available in the history and useful at a longer horizon; it bears on what next-token-style objectives keep in recurrent state.

Key results.
- T-A, horizon (64 registered before training, 65 result; Vast $0.69). Door G at lags above 50 (K5 instrument, 2,926 anchors on 1,661 paths): k5 0.001 [-0.003, 0.005], k13 -0.001, k20 -0.002; n = 6 seeds per k; largest |G| 0.0073 (correction, 29 Nov). Baseline in the same networks, door lags 4-10: 0.655, 0.720, 0.816. Outcome B by the frozen rule (0 of 6 at 0.3; 6 of 6 below 0.1 at k13 and k20). Not void: first-five-view loss ratio 1.35 and 1.75 (bar 2.0). Exact fact behind it: share of room poses whose future equals the twin's at depth 5, 8, 10, 12, 13: 0.847, 0.396, 0.125, 0.007, 0.000 (analysis/exact_partition_rooms.py). File: cpu-angad horizon_rooms_20261125/score/parent_agg.out (recounted by me, matches). REGISTERED.
- Horizon raises use at short lags only: interior lags 4-10 G 0.162, 0.262, 0.461 (k5, k13, k20; n = 6). Exploratory secondary.
- T-B, withdrawal (76 registered before launch; $0.90). Phase 1 report R 0.388 (one seed 0.072). After 80,000 more updates: RR 0.619 (6 of 6 >= 0.527), PP 0.004, RP (report removed) 0.001 (6 of 6 below 0.1). Outcome B: prediction does not protect a memory it was given. RP 440 updates after removal 0.158, at 2,918 updates -0.002. Short lags improve while the long memory goes (door lags 4-10: R 0.524, RP 0.844). File: withdrawal_20261125/agg.py output (recounted by me, matches). REGISTERED.
- Selective holding (84 A2 post hoc, then 93 independent recompute with its own code). Matched-history twin pairs. Prediction groups, arm wait: room difference decays -0.015 to -0.029 per step against same-pose other history -0.258 to -0.287. Room walk: -0.196 to -0.202 against -0.205 to -0.210 (no selectivity). n = 28 networks (k5/k13/k20 x 6, M7 w0/w1 x 5). Step 0 within -0.05 to 0. The independent agent reproduced the direction, not the parent's absolute rates (anchor and drive choices). Files: use_geometry_20261125/s84/select.csv, s93_indep/group_table.csv.
- Generality (87, rules frozen before computing). G1 (waiting 1-2 moves from a revealing pose, advantage >= 0.05 in 80% of networks): 24 of 26 world cells (advantage 0.15 to 0.29); fails compartments_const_rodent (0.054) and matched_junction (0.039, cue barely represented). Generality bar NOT cleanly met: outside the original maze only compartments pass and the junction fails; four rooms and radial arms are unreadable because their copies never differ in input (91). G3 FAILS as registered (arenas 0.09-0.33 against same-pose history). Post hoc wrong-place control: copy-specific holding 0.06-0.24 near revealing poses; 0.000-0.024 in noise-free arenas. G4 step 0 holds (largest 0.018). Files s87/gen2_{0,1}.csv.
- What sets the reach (92, frozen; 28 networks). H1 FAILS toward "not the horizon": room D 6-12, k20 minus k5 within ±0.05 in 6 of 6 pairs (-0.024 to 0.004). H3 FAILS: no fall with recency in 40 steps (arm advantage higher at R 13-20 by 0.027-0.052 in 6 of 6 k5). H2 untestable (place type and distance confounded: every arm pose within 2 moves of a revealing pose, every room pose at least 3). Step 0 |advantage| <= 0.015 (476 cells). File s92/hz2_{0,1}.csv.
- View, not motion, sets holding while waiting (83 parent recompute of 80 C): f_view 0.81-1.08, f_action -0.04 to 0.11 (28 networks). Moving: f_view 0.31-0.67 with 4-step anchors, so the view share depends on the starting states.
- Trajectory predicts survival (84 B, post hoc): held-out R2 of log room survival at 10 steps from place-by-movement gains 0.73-0.85, time alone about 0.
- Currents (74): rectification removes about 31% of the difference per step in every group; report networks differ in the net W+LN term (+0.398 against -0.042 to +0.030; random direction -0.118). Exploratory, one maze.
- Use falls with amplitude (73, corrected in 75 and 76 launch record): on the same 221 paired routes, G at k = 1, 2, 4: k20 0.061, 0.013, 0.001; report 0.342, 0.344, 0.291. The earlier "use falls while the separation holds" in report networks is WITHDRAWN (75 correction).

Controls present. Step 0 in every measure; wrong-place and same-pose-history displacement controls (post hoc in 87, registered in 92); equal-norm random directions; k5 arm inside T-A; RR and PP arms in T-B; independent recompute (93); exact future-partition computed by two programs (61, 65).
Known-answer status. K5 door instrument: rollout check 0.0 in 18 of 18 (65); gates in 127 reproduce R1 to stored precision. The selective-holding estimator: step-0 and label-shuffle controls pass in 98 of 98 networks (133 Test A). No Isomap, TwoNN, betti-1, Gardner or magnification instrument is used anywhere in this stretch.

Later sections. CONFIRM: 127 census, 99 of 101 prediction-only networks LOSE at lags 16-50 across width, window, path length, source, noise, LayerNorm, horizon, input gain and 4x training; 20 of 20 report arms KEEP; 98 register C: door G above lag 50 stays -0.007 to 0.011 from 1,818 to 160,000 updates (6 networks), so longer training does not bring it back. WEAKEN: 127 and 128: the leaky cell (CTRNN, alpha 0.2) KEEPS the room (returned 0.696, 5 of 5) but is undertrained (4.1x the parents' wake loss), so "prediction loses it" is cell-dependent; 133 FALSIFIES the gradient-reach account of the reach (Spearman(tau10, reach) -0.308 [-0.480, -0.110], n = 98) and its A3 (ctrnn reach 1.47 against hk5 4.25); 133 notes the reach of about 3 moves can be the arm/room boundary. 134 moves the mechanism to a later paper; the room loss stays as a result. 139: every model that learns from inputs alone (SF, CSCG by EM) also loses the room at the door; rats keep it (R5). Not touched by ledger 136-142 failures of R2, R3 or R4.

Figure. (a) maze with revealing poses and the exact future-share curve (0.847 to 0 by depth 13); (b) door G by lag bin for k5, k13, k20 (parent_agg.out); (c) T-B arms R, RR, PP, RP at door lag > 50 and the RP time course (withdrawal agg); (d) selective holding: log gain per step, room against other-history and wrong-place controls, by D bin (s92/hz2, s93_indep); (e) census strip plot of returned contrast per group (census_20261129/census_groups.csv).
Cheap analysis. Score the s92/hz2c reach estimator on the compartments_full and compartments_const networks (stored; 87 G1 passed there), where the revealing-pose geometry differs from the two-room maze, to break the arm/room confound named in 92 and 133. Optional: bootstrap over the 6 seeds of T-A/T-B from score/parts to print seed-level intervals.

=====================================================================
STRETCH 2. A held room in report-trained networks: a near-rigid translation of the place map, carried by a few units, maintained through recurrent feedback, with causal edits that switch it; learned late in training.
Sections 66, 67, 68, 69, 70, 71 (parent recount), 72, 75, 77 (recurrent feedback), 87 part 2 (S1/S2). 25-26 Nov 2026 (second session plus parent). Later: 139, 140, 142.

Question. When a network does hold the room (room report added), what is the geometry of the two rooms' maps and is a single shared displacement causally sufficient to switch it?
Why it matters. Neuroscience: aligned context maps against remapping (Low, Giocomo and Williams 2023, eLife 86943, cited); how a context code sits on a spatial map and how recurrent feedback maintains it (Rajan, Harvey and Tank 2016 cited). ML: a rare case with causal edits that are length-matched, sign-reversed and bound-constrained, showing a low-dimensional context direction that drives a distributed conditional response.

Key results (all exploratory; seed = unit; 5 seeds per width unless stated).
- Rigid translation (68). Report networks: one translation fitted on alternate locations explains 96.4-98.1% of cross-fold room displacement energy (15 networks; recounted from pose_atlas.csv by me: translation_cv 0.964-0.981); gap 2.65, 3.07, 3.49 edge lengths at widths 250, 500, 1,000. Baseline prediction-only: gap at most 0.00017 edges (15 networks). Tangent fraction 0.33% mean (max 1.74%). Tangent-plane overlap 0.803 against 0.189 shuffled. File project7_retention/reports/data/pose_atlas.csv.
- Decay (66, recounted in 71). Prediction-only distance at 2, 4, 8, 16 extra steps: 0.488, 0.187, 0.026, 0.0005 of start; equal-norm random 0.287, 0.109, 0.020 (the twin direction contracts slower up to step 8). Report: 1.261-1.294 at 8-40 steps; random 0.008 at 40. File room_transport.csv.
- Units (69). Top 25 units carry 63.5-78.4% of held-out room energy and 2.0-3.8% of position variance (11 report networks: 5 M7, 6 round3). Top-25 swap reaches the target trajectory in 71.3% (M7) and 25.8% (round3); random 25-unit swaps 0%; equal-length dense swaps 99.9% and 100%.
- Transplant of one location-independent shift (75). After 16 turn steps, recovery of the room-by-order interaction 0.99945-0.99997 in all 5 + 5 report networks at widths 500 and 1,000 (frozen cross-width criterion passed); unit-permuted equal-norm control -0.0915 to 0.0017. The room axis itself holds only 9.0% of the interaction's squared length.
- Recurrent feedback (77). Clamping the room coordinate in feedback for 16 turns: both-correct 100% to 0%; orthogonal sham 100%. Crossed edits under ReLU feasibility, 10 networks at widths 500 and 1,000: neutralising the room coordinate while keeping the logits inverts every label after 16 updates; the reverse edit recovers 100% after one update. Frozen cross-width criterion passed in all 10.
- Shared direction (87 S1/S2, registered). Mean room difference of the other place class switches 0.93-1.00 of anchors (5 of 5 M7; R lowest 0.87, RR 0.95); random 0.00, reversed 0.00. One direction carries 0.83-0.97 of squared length. File s87/share.csv.
- Development (72, 75). Delayed gap near numerical floor at 19,356 updates in all 5 report seeds; durable code in 4 of 5 at 31,063; all 5 at 49,850 (perfect report). Initial-to-final room direction cosine 0.031; projection into 20 initial contrast directions 4.33% against 4.15% other seeds and 4% isotropic. Early cue states globally amplified to final norm recover both final endpoints in 720 of 720 pose/seed pairs at width 500; random polarity sham 2.3% both-close. Cross-width amplified-handoff criterion FAILED (3/5, 5/5, 3/5; bar 4 of 5 per width). Matched-map width criterion FAILED (4/5 at 250, 3/5 at 1,000).
- Cue revision (67). One versus eight conflicting views: 0.030 against 1.000 later reports (5 of 5 M7 seeds); replicated in 6 of 6 round3 networks (0.026 against 1.000) with prospective checks. Bounded edits reverse direction with width (250 to 1,000) in all 5 blocks.

Controls present. Prediction-only matched networks; equal-length random and unit-permuted shifts; sign reversal; ReLU-feasible and bound-constrained edits; place shuffles within heading; planted translation, rotation, merger and deformation checks; second trainer cohort (round3); independent reconstruction scripts (verify_*.py, errors at most 1e-5).
Known-answer status. Atlas metrics planted checks pass (68; reconfirmed in 139 G3: planted rigid code >= 0.99, one-hot code near 0). Development-geometry planted displacement check passes (75: 0.414 to 1.000 after correct removal, 0.441 after wrong-axis removal). UMAP pictures are illustration only (60, 75). None of the failed instruments (Isomap, TwoNN, betti-1, Gardner, magnification) is used.

Later sections. WEAKEN: 140 R4.a (registered, fresh networks): a held random bit with no room content also gives a rigid translation (5 of 5 held and rigid, translation 0.985-0.993); the falsifier fires, so "the room report makes a rigid translation" is not specific to room content. Also 140: door-only payment holds the room but 0 of 5 rigid (0.776-0.945); position report 0 of 5 held; view-loss reweighting with no head 0 of 15 held (payment size alone does not hold it). 68 round3 joint replication FAILED 3 of 6 (cue-naive third state; bar 5 of 6). 142: round3 and M7 share initial weights, M7 and ROOMS share step-0 states. CONFIRM: 139 report-trained RNN translation 0.971, 0.978, 0.972 (n = 5 each) on the same bank; ideal observer -0.014 and SR-state 0.479 give separate maps. Untouched: the causal results (unit concentration, transplant, feedback clamp, crossed edits, S1) do not depend on any failed instrument; they are not specific to room content after 140.

Figure. (a) two-room chart A and B at arrival, prediction-only against report (pose_atlas.csv, figures/population_map_development.html); (b) separation over silent steps, twin against random direction (room_transport.csv); (c) unit concentration and top-25 swap fates (unit_concentration.csv, unit_fates.csv); (d) crossed-edit plane (feedback_plane.csv); (e) development: delayed gap and report accuracy by checkpoint (training_room*.csv); (f) 140 bit-contrast translation share beside the room report.
Cheap analysis. Run the 87 share.py transplant (S1) and the 77 crossed-edit readout on the 5 stored 140 random-bit networks. If the bit also switches by one shared direction and inverts under the crossed edit, the causal structure is generic to any held label; if not, the room content adds causal structure beyond geometry.

=====================================================================
STRETCH 3. Which pose pairs separate is set by prediction given the inputs (the exact future partition), not by the value of the distinction; symmetric compasses give a quotient metric.
Sections 51, 53, 54/55 (G), 60, 61 (correction), 63, 71 and 77 (X1), 81 (factorial), 85 B, 96, 98 (latent variables), 100 T1. 25-26 Nov 2026. Later: 136, 137, 138, 139, 141, 142.

Question. What sets which positions the network merges and which it keeps apart, and what metric does the state space carry?
Why it matters. This is the paper's R1 (134). Neuroscience: a principled account of when a map folds (repetition of place fields in repeated compartments). ML: links the learned representation to the causal-state partition of a channel (Barnett and Crutchfield 2015, read by the parent; van Rossem and Saxe 2025 cited).

Key results.
- Distinct share by horizon (55 parent; 61 correction). Share of variance that differs between a place and its twin: k = 0 (reconstruction) 0.0000 in 6 of 6; k = 1 flip 0.193-0.197, full 0.215-0.231; k = 5 flip 0.236-0.250, full 0.358-0.380; step 0 full 0.058-0.109, flip 0.035-0.055. n = 3 networks per cell (C2 arena). 61 corrected the parent's own reading: under flip and full the twins do NOT have identical futures given the inputs (exact partition 648 classes under axis/const, 1,296 under flip/full in C2), so the share follows what prediction given the inputs requires; the "by-product" hypothesis is withdrawn. Files Report/data/distinct_share_{horizon,step0}.json; analysis/exact_partition.py.
- X1 multiverse (71 clean, 77 training noise; frozen 01:20:55Z). C2 flip over axis complete separation in 480 of 480 split-level specifications (difference 0.397-0.488) and 240 of 240 under training noise; C4 480 of 480. C1 (no symmetry): split-averaged difference at most 0.0088, but complete separation in 42 of 480 (8.75%, bar 5%): the frozen C1 criterion fires; strongest alternative is shared test paths. n = 10, 10, 8 networks per signal (C1, C2, C4). File robust_20261124/X1/out/headline.json, scores/scores_long.csv.
- Quotient metric (81 factorial, written before scoring; 120 networks, 60 original + 60 cohort A). (i) holds 5 of 5 in both cohorts: full compass D2 coefficient 0.45 (s2) against 0.23 (s1), D4 0.34 (s4) against -0.00 (s1). (ii) holds. (iii) FAILS: s1 with harmonic2 compass gives D2 0.57 against D1 0.21, so a half-turn compass alone gives the half-turn metric in an asymmetric arena. Time course: D1 first (0.47 at 4,683), D2 later (0.43 at 80,000). Future-view control changes no coefficient by more than 0.03. Files reports/data/symmetry_metric_factorial.csv.
- Twin purity in full space (60, parent): flip 0.938 and full 0.971 trained against 0.577 and 0.638 at step 0; axis and const 0.50 (forced by the theorem).
- History gap (53, parent, path-held-out decoder): networks capture 0.91-0.945 of the input-to-history gap in C1; C2 flip 0.754; the earlier "below the input limit" claims withdrawn as decoder artefacts. n = 8-10 per cell. File Report/data/history_gap_path_only.json.
- Low-variable code (98 latent variables): position, heading and last move explain 0.89-0.97 of held-out state variance; gate for the history step FAILED in 6 of 7 worlds (read as a lower bound, post hoc).
- Map picture (100 T1): Isomap-Procrustes R2 0.957 trained against 0.005 step 0 in Y1_s1_full; four-fold arena 0.287. DEPENDS ON A FAILED INSTRUMENT (Isomap; ledger 138: 0.19 on a 2-D attractor is a neighbour-count effect, no global-geometry instrument passes).
Nulls inside the stretch: G1 of 55 (share against input difference -0.058, p 0.59); 81 A and B not supported (hexagonal planted check fails; no constant room label in rooms rotation); 85 B (D4 half follows training, half the current views).

Controls present. Step 0; theorem-forced zeros marked; path-relabelling nulls; planted folded/unfolded codes; six decoders through a planted gate (kNN-15 and MLP failed and were dropped, 71); second cohort (cohort A) for the factorial.
Known-answer status. Distinct-share and exact-partition code validated by two programs (61). Factorial planted pure codes read their own H largest, but a pure D1 code also gives D2 0.16 (81 limits). Isomap (100 T1) failed. sRSA (96) descriptive only; penalises folds.

Later sections. CONFIRM: 137: quotient D2 SURVIVES against input-driven baselines in 10 of 12 cells (Y1_s2_full 0.425 against best input-driven 0.058); 139: R1 reproduced by the ideal observer and the CSCG too, so it supports learning a predictive model of the input sequence in general, not this network in particular. WEAKEN: 137 "present at step 0" FAILS for local metrics (step-0 retrieval 0.520 against raw input 0.849; distinct share 0 of 4; D2 0 of 12): the R2 step-0 claim fails. 141: an untrained leaky echo state network reaches the trained parity separation at 8,000 units on one path set (0.961 against 0.961) and falls short on fresh paths (0.944 against bar 0.947): R1 undecided against a wide reservoir; at equal width the trained network leads 0.961 against 0.883. 141 a3 test 3: with ridge readouts the wide reservoir avoids forbidden merges as well as trained in 7 of 9 worlds. 142: 85 section-136 networks hold only 25 distinct step-0 states.

Figure. (a) exact partition schematic (classes 648 against 1,296); (b) distinct share by k, trained and step 0 (distinct_share_horizon.json); (c) X1 separation per specification, C1/C2/C4; (d) D1/D2/D4 coefficients over the factorial and over training; (e) 141 reservoir width curve as the honest baseline.
Cheap analysis. The distinct-share-by-horizon result rests on n = 3 per cell. Score the remaining stored seeds of the X0.1 T_k0/T_k1/T_k5 networks (seeds 23 onward if stored) with the existing distinct_share_horizon.py, and add the 141 LESN 8,000 reservoir as a baseline for the share.

=====================================================================
STRETCH 4. Trained networks are contracting, input-driven filters with a few slow directions along the position code; no attractor and no offline sequences.
Sections 57 (census I), 74, 82 (census and offline commands, barrier control), 84 A1/C, 85 D, 100 (T2/T3 and amendment), 101 (FTLE), 102 (weight perturbation), 105 part A. 25-26 Nov 2026. Later: 105 A results (5860), 112, 119, 121, 136-138.

Question. What dynamical system does training produce: an attractor map (as in continuous-attractor models) or a filter corrected by each view?
Why it matters. Neuroscience: whether a learned predictive map needs attractor dynamics or replay (Levenstein et al. 2024 source checked in 100). ML: how training reshapes the spectrum of a randomly initialised RNN (expanding to contracting), and stiff against sloppy weight directions.

Key results.
- Census (57, parent check): over 3,836 networks with step 0, median current-input variance share 0.784 against 0.258; median leading Jacobian modulus 0.848 against 1.033. Stable rank axis 8.2-8.5 against 140-147 at step 0 (six networks). Exploratory.
- History (84 A1): same-pose displacement left at 20 steps 0.0000 in 23 of 23 prediction networks (step 0 0.41); pose explains 0.89-0.90 of state variance (step 0 0.23-0.24); last 2 inputs explain 0.877 of the within-pose residual (84 C).
- FTLE (101, gate passed). Directions with exponent above -0.05 in darkness: 1-4 per trained network against 31-33 at step 0 (35 networks, 7 worlds x 5 seeds). Top-2 slow directions in the position tangent at 7.2-17.7 times random (step 0 3.8-6.1). Darkness: largest exponent +0.14 to +0.15 in arenas (registered darkness range FAILS); loop track -0.014.
- No attractor, no offline sequences (100): T2 and T3 FAIL in 35 of 35 trained networks, also after the post hoc darkness fix (position kept at 10 dark steps 0.52-0.66; step 0 0.06-0.09). Adaptation (85 D) gives sequences in 2 of 36 worlds at best. Spontaneous noise (82): 0.986 of steps stay.
- Weights (102): rank 8 of the recurrent change restores 0.48-0.79 of the loss gap (P1 low-rank FAILS); top-component direction raises loss 14.7-56.0 times more than an equal-norm random change (16 of 16; P3 holds). Trained inputs alone set contraction; the map needs both inputs and recurrent change.
- Hand-built known answers (105 A): trained alignment 9.1-16.7 sits in the attractor range (CANNs 8-111) and far above LEAK and ESN (0.5-1.5); trained arena networks are unstable along the slow direction (+0.14) where an attractor is neutral; next-view R^2 trained 0.94 (Y1) against CANN-V strong 0.98, LEAK 0.87, memoryless 0.60.
- Barrier knowledge in the dark (82 control, 85 A): blind forward displacement 0.00 in barrier-trained networks against 2.21 in box-trained (5 of 5 each). Crossing: box-trained in the barrier world does not stop at a visible new barrier (4.56; 5 of 5), barrier-trained in the box partly stops (1.28 facing, own free 2.92).

Controls present. Step 0 everywhere; LEAK and ESN passive-memory references; hand-built CANN-PI and CANN-V; equal-norm random weight changes; planted linear systems for FTLE; outer-wall and free-pose controls for blind movement.
Known-answer status. FTLE gate passes (101). 105 G1 FAILS in every arena (the "kept" measure is capped by wake decoding), so no trained network is classified attractor-like or filter-like. 105 G2: the n_slow count FAILS (ESN 5-12), so the 101 slow-direction count does not separate an attractor from passive memory; the alignment measure passes. 80 D and 84 C: TwoNN, local dimension, curvature and persistent homology fail planted controls (TwoNN reads 12,142 on a noise-free lattice). 97: Gardner pipeline gate FAILS (46 H1 bars against truth 1). 100 T1 rests on Isomap (failed). 82 decoders: wallside and junction feature classes failed (not read).

Later sections. 105 A: a 2-D CANN needs 47 components for 90% of its weight norm, so 102's "16-32 components" is not evidence against a sheet attractor. 119: rooms dark-hold failures are a shift of the code away from the wake decoder (refit decoder keeps 0.932 at 50 steps), not loss of information; Y1 noisy loses it (0.454). 112: longer training dark stretch does not lengthen the hold. 136: training is not lazy; step-0 geometry is a long unweighted input history. 138: no global-geometry instrument passes. Untouched by 136-142: the FTLE contraction count against step 0 and the alignment measure (passed its known answer in 105).

Figure. (a) FTLE spectra trained, step 0, LEAK, ESN, CANN-V (s101/ftle_*.csv, s105/battery_*.csv); (b) alignment of slow directions with the position tangent; (c) convergence of same-pose histories (s84/history.csv); (d) blind displacement at barrier, box and outer-wall poses (barrier_control.csv, influence_cross_boundary.csv).
Cheap analysis. 105 named it: normalise dark persistence by wake decoding accuracy (kept / wake accuracy) from the stored battery rows, so the persistence criterion can classify trained networks against the CANNs.

=====================================================================
STRETCH 5. After a wall change, blind movement adapts within about 100 updates through a low-rank recurrent change, while the map changes over thousands; field turnover follows view change.
Sections 85 A/C, 86 (W1), 89, 94 A/C, 95, 98 register A, 104 and follow-ups. 26 Nov 2026. Later: 106, 107, 113, 114, 116, 117.

Question. When a familiar world gains or loses a barrier, what changes first in a predictive network, and where do new fields form?
Why it matters. Neuroscience: rats use a new shortcut on the first run (Alvernhe et al. 2008, 73 of 75 sessions) while place-field change is local (Rivard 2004, Alvernhe 2011, Widloski and Foster 2022; sources opened in 94 C). ML: order of learning in continual adaptation; first gradient against realised change.

Key results.
- W1 (86, predictions frozen before training; 20 continuations). Barrier added, facing displacement 4.56 at 0 updates, 1.01 at 366, 0.00 at 8,000; half change at 50-165 updates (5 seeds). Spacing coefficient half change 6,023-13,406. W-P1 FAILS in the opposite direction in 5 of 5 (movement first, 36-160 times earlier). W-P2 holds (below 2,000 updates). W-P4 holds (far map >= 0.986). Parent recount (89) matches. File reports/data/wall_change_boundary.csv, wall_change_codes.csv.
- Locus (94 A, parent recount 95). Recurrent weights carry 59-94% of the stop (P plus C's recurrent block; n = 5); action input at most 6%. Top 4 singular components give 51-89% of the recurrent effect. Blocks interact (sums up to 112%); untested alternative: the recurrent block simply changed most.
- First gradient (98 register A). Rank-4 step along -G moves the stop 4.34 to 2.80 (realised 2.45; random 4.35); but the gradient's top-4 share is just as concentrated in own-world networks (0.80-0.92), so "large low-rank error, learned first" is not supported in that form.
- Field birth (104). Registered known answer FAILED; amended dose-matched known answer also missed by a small margin; E adds nothing beyond view change D and barrier distance B (partial E 0.019 against own -0.086). Post hoc strata: in changed cells partial E 0.308 (10 of 10 cross against 4 of 10 own).

Controls present. Own-world continuations (fresh optimiser), free and outer-wall anchors, random weight steps, placebo maps in own arm, torus-shift nulls.
Known-answer status. The spacing coefficient (W-P1 and 85 C) is the section 82 view coefficient, the same family as the magnification coefficient whose instrument FAILED in 137 K4 and 138 B. W-P1's "spacing changes late" therefore depends on a failed instrument. The near-barrier map correlation (half change 815-1,814 updates, 86) is an independent measure that gives the same order (movement 50-165 first), so the order result does not depend on it. Field-birth known answers failed (104).

Later sections. 107 (registered): the error effect is not specific to the world change (cross minus own 0.098 [-0.133, 0.450]); immediate change follows E as much as learned change; the two-timescale animal prediction is WITHDRAWN. 113/114: the SR change map predicts field birth at least as well as E (partial SR given E 0.570, 10 of 10); E adds nothing beyond SR. So the field-birth part does not survive; the movement-before-map order and the recurrent locus are not overturned by later sections.

Figure. (a) blind displacement and near-barrier map correlation against log updates (wall_change_*.csv); (b) weight-block swap shares per seed (wall_splice.csv); (c) first-gradient rank-4 step against realised and random.
Cheap analysis. Replot W1 with the near-barrier and far map correlations only (stored in wall_change_codes.csv), dropping the failed spacing coefficient; add the equal-norm block-swap control named in 95.

=====================================================================
STRETCH 6 (narrow). Need-conditioned expectation of goal views in silent rollouts when actions are withheld from the forecast.
Sections 85 E, 86 F1, 90, 94 B, 98 register B, 99, 98 add-on (fresh seeds), 98 path test. 26 Nov 2026.

Question. If the network must carry its own behaviour forward (actions withheld in the rollout), does a need signal organise its silent activity toward the needed goal?
Why it matters. Neuroscience: goal-directed replay and need-dependent expectation. ML: what information a predictive objective pulls from an internal-state input when actions are not given.
Key results. Registered F1 P1 FAILS (directedness 2 of 5 at 0.5; step-0 null above trained: the decoder reads need as place). Decoder-free measure (98 B, designed after the failure): withheld-action, true-need networks vdir10 0.125-0.467 (tau200) against yoked -0.045 to 0.026. Fresh seeds 5-9, measure and comparison fixed before training: true needs 0.175, 0.216, 0.364, 0.284, 0.185 against yoked -0.003 to 0.004; untrained -0.001 to 0.001; vcal 0.361-0.367 in both arms (recounted by me from forage_goal_view_fresh.csv, matches). Route test: a direct expectation of goal views (peak at j = 8 in 8 of 10), not a walk along a path. Need signals that predict place raise place error (1.55 against 0.30 cells with the need-invariant decoder; n = 5 each).
Controls. Yoked needs from unrelated windows; actions given arm; untrained networks; planted walk and planted blend for the route test.
Known-answer status. Directedness decoder FAILED its null (86); view-space place decoder FAILED wake check (98 B); route instrument passes planted walk and blend.
Drawbacks. Training diverged at the registered learning rate (amendments 1-3, lr x 0.25, tau600 degraded); effect size has no calibrated unit; no sequence criterion met. Not touched by 136-142.
Figure. vdir over silent steps, true against yoked, two cohorts; route-pull profile.
Cheap analysis. Compute the scale named in 98 B (goal-view distance difference between near and far wake states) from stored rows, to put vdir in interpretable units.

=====================================================================
REGISTERED AND PASSED, NOT IN A STRETCH
- 98 register test 1, optimiser (registered before launch; $0.81). The cross-mode cost A3 is negative in 5 of 5 seeds under RMSprop, Adam and SGD (SGD -0.020 to -0.285); retention raised by loss weight under RMSprop (5 of 5), Adam (5 of 5), SGD 3 of 5. Rejects optimiser normalisation as a necessary cause (section 39 candidate withdrawn). File reports/data/t1_optimizer.csv.
- 79 (compass, second session) prospective timing test of the delayed-choice PPO actors: ages (16,24) minus (12,20) 92.19 and 45.83 points in seeds 11 and 13, 0 in seed 12, as predicted. Fresh episodes, same actors.
- 67 prospective development checks: pulse8 > pulse1 in 5 of 5 M7 and 6 of 6 round3.
- 77, 75 frozen cross-width criteria passed (Stretch 2).

NULLS THAT TEACH (not in a stretch)
- 78/79 compass frames: networks trained on translated rooms fail a 180-degree compass relabelling (one-step MSE 0.000781 to 0.026844, 8 seeds) while rotated-room training does not (0.001980 to 0.001918); horizon or report do not give it. Fine-tuning with half-turn coverage cuts the error 61-63% but raises ordinary error (0 of 5 pass); 72.7% of the gain sits in the recurrent matrix. Exploratory, clean.
- 79 delayed-choice actors: sequential PPO actors store the cue in a rotating code (16 sign changes in 64 frames under constant drive); broad delay training collapses cue separation (2 of 2 timing-sensitive ancestors fail retention). Exploratory.
- 103 usable value at initialisation: registered rule not supported (gain 0.064 against bar 0.2); partial rests on 5 M6 worlds sharing one geometry.
- 65 (first copy) retention: interleaved beats sequential on the native forecast in 25 of 25 (median ratio 0.7704) while the old decoder favours sequential in 24 of 25; the advantage is specific to visual prediction. Shows a decoder can rank continual-learning arms opposite to the native loss.
- 59 X4: memory subspace not room specific; door effect of the published paper is mostly the unmatched number of interior steps (0.030 against 0.217).
- 60 network map: training erases the seed fingerprint (same-seed share 0.648 to 0.132) and replaces it with a world fingerprint.
- 52 Q: "search failure" not supported; report-trained networks lower view loss on the 0.8% of steps where the room matters and raise it on the rest.
- 82 census: place variance 0.509 against 0.142 (36 of 36 worlds); corner and dead-end specialisation fall with training. The magnification statement (35 of 36) now rests on a failed instrument (137 K4, 138 B; trained 0.834 is below raw input in 36 of 36), so R3 in its section-82 form is not supported.
- 97 Gardner pipeline and 80 D / 84 C manifold instruments: failed known answers; the failure mode is sampling (nested-suffix structure of contracting driven systems, owned by Tino et al. 2004).

RECOUNTS DONE FOR THIS REPORT (small reads only)
- pose_atlas.csv: translation_cv 0.964-0.981 (15 report networks), gaps match, prediction-only max 0.00017 edges.
- forage_goal_view_fresh.csv: fresh-seed vdir10 values match 98 add-on.
- horizon_rooms_20261125/score/parent_agg.out: T-A values match 65.
- withdrawal_20261125/agg.py (rerun, nice 19, 1 thread): T-B values match 76 result.
```

#### A7. Ledger reader, sections 106 to 142

Source: `~/symm/results/project7/synthesis_20261130/ledgerE.txt`

```text
ledgerE. Reader synthesis of EXPERIMENT_LEDGER.md lines 5830 to 7388 (sections 106 to 142, including the duplicate numbers 128/128b, 130/130b, 131/131b). Written 2026-11-30. Read-only. Every line of the range was read.
Results root below: R = cpu-angad ~/symm/results/project7/ . Spot recounts done for this file (separate code, from stored files): census_20261129/census_groups.csv; seqarena_statecond_20261129/result/readings.json; seqarena_yoked_20261129/result/per_seed.csv; input_gain_20261128/s122_networks.csv; landscape_20261129/grad/*.json; pressure_duvelle_20261129/posthoc_nullcorr.json; overnight_20261130/vast/score/verdict_partial.json; overnight_20261130/reservoir/a3/a3_verdict.json. All matched the ledger.

General drawbacks of this part of the record, stated first.
- Almost every section is EXPLORATORY. Only section 140 R4.a and R4.g carry a CONFIRMATORY label (rule fixed before fresh networks).
- n is 5 to 10 networks per arm in most tests, often with no interval. Seeds share initialisations across conditions (section 142: 85 section-136 networks hold 25 distinct step-0 states).
- Most results after section 106 were checked only by the writing agent's own separate-code recount. Sections 127 to 132 had one independent agent check (ledger after 132 addendum 2). Sections 136 to 140 had one independent recount (section 142: 95 of 97 claims MATCH).
- Instruments that failed their known answer and appear in this range: Isomap R2 (105, 137, 138A), the global-geometry candidates as a set (138A: none passes; geo30 fails only the patch-shuffled negative, 0.216 against 0.2), the magnification coefficient mag_view (137 K4: 24 of 36; 138B view-density 0.216 against 0.3), the section 118 sRSA onset (56 of 60 censored), the section 105 G1 attractor rule and CANN-PI self-kept, the section 113 BVC birth-map test and the linear rank control (116), the section 138 C4 matched rat estimator (harness gate failed), the 131b room share at lags 21-50 (at the finite-sample floor), 131b linear CKA as stability evidence (two seeds read 0.98).

========================================================================
STRETCH 1 (strongest). Room identity is erased after interior steps in prediction-only networks; report training and a leaky cell keep it; rats keep it.
Sections and dates: 108 (27 Nov), 127 census (29 Nov), 129 masked and leaky training (29 Nov, result at 320,000), 139 R5 (30 Nov), 131 Test 2 Duvelle (29 Nov), 138 C2 and C3 rat recounts (30 Nov). Background outside this range: 41 P1, 46 R1, 47 K6, 65.
Question. In two visually identical rooms joined by a corridor, does a network trained to predict its next views keep which room it is in after the views stop telling it? Is the room absent from the state or present in a form a linear readout misses? Does this hold across architecture and training choices, and what keeps it?
Why it matters. Neuroscience: CA1 distinguishes visually identical compartments (Duvelle et al. 2021; Harland data); a model that learns from views alone and loses the identity names what the hippocampus needs beyond next-view prediction (a held context, a global position code, or a report). ML: a self-supervised sequence model drops a latent that pays later; this is a concrete case of forgetting an unrevealed latent under a predictive loss.
Key results.
- 108, registered verdict ERASED (8 of 8 networks; OVERLAID 0 of 8). Decoder-free twin-path difference, interior, median in place steps: 0.207, 0.032, 0.003, 0.000, 0.000 at lags 4-10 to 31-50 (trained) against 1.342 to 0.864 at step 0 (n = 8). Largest trained value at 21-30 is 0.00019. Gated nonlinear readouts at 21-50: sparse-code L1 at most 0.055, MLP at most 0.039 (8 of 8). Corridor arm keeps about 0.6 place steps to lag 50. File: project7_retention/reports/data/room_overlay.csv; R/coverage_20261124/P/overlay/summary.json. Registered before any room score.
- 127 census: 99 of 101 prediction-only networks LOSE (returned <= 0.2 and difference >= 0.5 at lags 16-50), 2 INTERMEDIATE (250 units, weak even with no interior step), 0 KEEP. Holds across width 500-1,000, BPTT window, path length, store source, noise and dropout off, no LayerNorm, horizon k 5/13/20, input gain 0.5/2, and 4 x training (L4 returned -0.017, -0.018, -0.009 at 84,638, 144,079, 320,000). Reference: original 8 networks none 0.872 against returned -0.006. KEEP: report arms 20 of 20 (returned 0.995 to 1.000); CTRNN 5 of 5 (returned 0.696). File: R/census_20261129/census_groups.csv (25 groups), census_rows.csv. Rule fixed before scoring; exploratory.
- 129 leaky cell at matched training, registered L rule: 5 of 5 KEEP at 320,000 updates with rollout loss 1.33 x the parents (median 1.29 x): "a slower update keeps the room at matched training". Returned 0.667 (0.610 to 0.710) against the leaky arm's own step 0 0.210. Masked (views 1 in 6) on its trained schedule LOSES 5 of 5 (returned 0.027). File: R/masked_leaky_20261129/score/rows_320000.csv, loss_320000.csv, rows_leaky_k0.csv.
- 139 R5, door, lags 51-100, best scaled decoder rho: every model that learns from inputs alone loses (SF-obs -0.086, SF-room -0.086, CSCG by EM 0.062 over 24 fits, predictive RNN 0.021 in 8 of 8); models given the state or the true graph keep (ideal observer 1.0, SR-state 1.0, CSCG from the true graph 1.0 at eps 0.001 and 0.03, but 0.102 at eps 0.3). File: R/overnight_20261130/compneuro/models_table.csv, verdicts.json.
- Rats. 131 Test 2 (Duvelle 2021, n = 5 rats, 29 days): 4-box identity decoded at 0.406 to 0.501 against chance 0.25 and shuffle p95 0.202 to 0.236 in every time-since-entry bin, 40+ s included. Registered decay reading (-0.062) does not survive the null correction: -0.026, 95% t-CI [-0.088, 0.037], undecided. File: R/pressure_duvelle_20261129/instance/out/t2/t2_summary.json, posthoc_nullcorr.json. 138 C2 Harland holding: 7 of 7 parallel-trajectory rats above their permutation limit; mean strength 0.973 [0.915, 1.024]. 138 C3 recount: 5 of 5 rats above own shuffle p95 in every bin. File: R/overnight_20261130/gates_rats/rat_table.csv.
Controls and known answers. 108: K1b, K3, K2 planted gate passed for twin difference, sparse-code L1 and MLP; centred kNN and single-latent AUC FAILED and are excluded. 127: loader gate reproduces R1 parts exactly. 129: masked primary readout (views every step) is off distribution, recorded as a design error before the 320,000 read. 139 G4 passed (exact filter 1.0, memoryless 0.062). 131: shuffle null is biased below 0.25 and falls with time (0.228 to 0.193); this is why decay is undecided.
Later sections. 134 keeps the room loss as a paper result and moves its mechanism out. 136-142 do not touch it. 139 WEAKENS any claim that loss is specific to the predictive RNN: every input-only learner tested loses the room. 142 found CSCG-from-true-graph at eps 0.3 reads 0.102, not 1.0. The rat side is untouched by the failed instruments.
Figure. (a) Twin difference by lag, trained against step 0, interior against arm (room_overlay.csv). (b) Census strip plot of returned value by group with LOSE/KEEP bands (census_groups.csv, census_rows.csv). (c) Leaky arm returned value and loss ratio at 80k/160k/320k with step-0 reference (masked_leaky score/rows_*.csv, loss_*.csv). (d) Model comparison bar, R5 rho by model (compneuro models_table.csv). (e) Duvelle accuracy by time since entry with null band (t2_per_bin.csv, posthoc_nullcorr.json).
Cheap analysis. Rebuild the Duvelle null with time-shifted labels or matched visit structure across bins (the 131 reading names this) from the stored per-session npz extraction on cpu-angad, to decide whether a modest decay exists. Second: report returned value for the leaky arm at lags 31-50 alongside 16-30 in the figure (0.241 at 31-50), so the finite leaky memory is visible.

========================================================================
STRETCH 2. How the room is lost: the room difference is rotated out of slow directions and contracted inside the rooms, and the learning signal across the interior vanishes as the map forms.
Sections: 128b F1 and F2, 130b S2 (with correction), S2b, S3, masked-arm analysis, rotation addendum, 131b, 132 LC, G, addendum and addendum 2, 133 (29 Nov). Section 134 moves this out of the current paper.
Question. Is the room erased by a loss gradient against it (pressure), by passive drift, by input correction, by rectification, or by the dynamics the map acquires? Why is it kept in the arm and lost in the interior?
Why it matters. Neuroscience: a mechanistic account of why a predictive learner forgets unrevealed context, with a prediction that slower integration (a leak) carries it. ML: a concrete case of vanishing gradients created by learned contraction, with the order of learning (map first) causing the failure to learn a long-range dependency.
Key results.
- Per-step factor on the room difference above the float floor (130b S2 correction, lags 6-30, median over networks): trained default cell interior 0.593 against arm 0.995; leaky interior 0.843; step 0 0.986. Stay steps contract as much as moves (0.580 against 0.621 forward), so contraction, not overwrite by new views. File: R/within_20261129/S2.
- Step-map gain (130b S3): g_rand and g_max equal in interior and arm (0.50, 2.5), so the place is not the cause; g_room / g_rand 1.8 in the arm, 1.42 falling to 1.14 in the interior. Rotation measured (rotation addendum, registered before the number): |cos| of the room difference with the arm room axis, interior 0.749, 0.624, 0.154, 0.068 at lags 1-5 to 21-30; arm 0.79 to 0.82. Leaky interior 0.43 to 0.59. File: R/within_20261129/S3, rot/*.json.
- 132 LC, registered reading "never acquired": L4 returned value at the door -0.050 to +0.030 at all 14 checkpoints while "none" rises 0.042 to 0.965; shared room-local map forms first (0.19 to 0.77 within 49 updates); door room memory appears after 10,079 updates. File: R/landscape_20261129/lc/door_rows.csv, map/*.json.
- 132 addendum 2, registered prediction HOLDS: gradient of the door forecast loss reaching 20 interior steps back, ratio 2.4e-5 (default cell, per-step factor 0.585, n = 8) against 0.022 (leaky, 0.834, n = 5) and 0.627 (step 0, 0.982). Across training (L4, n = 5): factor 0.982, 0.718, 0.648, 0.548 at 0, 2,000, 10,079, 320,000 updates. The extension's letter (below 0.7 by 2,000) fails at 0.718; its falsifier does not fire. File: R/landscape_20261129/grad/*.json (recounted here: 0.585, 0.834, 0.982, 0.718, 0.648, 0.548).
- 132 addendum, where the room pays: the forecast depends on the room on 0.006 to 0.029 of interior steps, 0.40 of arm steps, 0.38 to 0.39 of long-lag door steps. Room share learned: arm 0.087 to 0.092 (kept), interior 0.017 to 0.004 (lost), door 0.059 to 0.004 (lost where it pays most).
- 131b: shared room-local map 0.80 to 0.87 of state variance (trained) against 0.11 to 0.25 (step 0); participation ratio 19.0 against 9.1.
Falsified or withdrawn inside this stretch (preserve these). 128b F2: view correction in a hand-built attractor does not erase the room (retention rises with gain, Spearman +0.943); account B withdrawn. 130b S2b: rectification hypothesis FAILS. 130b masked analysis: masked networks integrate room-local position (0.97) and still lose the room; "a path integrator keeps the room" withdrawn. 132 G: cost-of-retention statement WITHDRAWN by the independent check (large step overshoots); only "no consistent sign" survives. 131b "room axis near a random vector" WRONG for the mean axis (12.5 % in top 10 map dims against 2 %). 133 gradient reach FALSIFIED (A1 Spearman(tau10, reach) -0.308 [-0.480, -0.110], n = 98; B1 -0.168; B3 slope ratio 4.14). 128b F1 is a postdiction, not a prediction.
Controls and known answers. Linearisation check g_room against realised factor 1.000 (interior). Float-floor lesson recorded (S2 correction). 133 known answer passes after amendment 1 (planted P^2 error). Independent agent confirmed 127-132 from raw files with 8 corrections.
Later sections. 134 moves it out of the paper. 136-142 do not test it. Untouched by the failed instruments (twin difference and Jacobian gains are decoder-free).
Figure. (a) Per-step factor by place and cell (S2 corrected values). (b) |cos| with room axis by lag, interior against arm, default against leaky (rot/*.json). (c) LC table: loss, door none, door returned, shared map, arm room share over 14 checkpoints (lc/door_rows.csv, lc/map). (d) Gradient ratio by j and per-step factor across L4 checkpoints (grad/*.json).
Cheap analysis. Compute the addendum-2 per-step gradient factor on every census group with stored checkpoints (R/census_20261129/jobs.txt plus section 129 leaky at 320,000) and test whether it separates the two KEEP groups (CTRNN, leaky) from the LOSE groups. This uses existing code (grad_door.py) on stored networks.

========================================================================
STRETCH 3. The policy that generates experience shapes the predictive map: content, not order, and per-state action choice.
Sections: 123 pilot (28 Nov), 124 full run, 125 yoked replay, 126 action-matched random, confound note, 130 probe-statistics test, 135 state-conditional random (29 Nov). Code: RL_for_pRNN fork (Du et al. 2026), pRNN of Levenstein et al.
Question. Does a reward-seeking (need) or curiosity-driven PPO policy change the pRNN map compared with a random walk, and is the cause the order of experience, its action statistics, a train/test shift, or state-dependent action choice?
Why it matters. Neuroscience: animals sample space through their own policy; place-map quality may depend on exploration statistics, not only on the learning rule. ML: the data distribution of an agent's own policy determines what a self-supervised world model learns; this chain of controls dissects the cause.
Key results (A1 end map ratio = decoder error / shuffle null, lower is better; 5 seeds 22-26, medians).
- 124: random 0.287, need 0.445, curious 0.525; registered A1 q = 0.8 reading: both PPO arms slower than random (all 5 seeds above random median 557,056 env steps). Curious covers A1 more evenly than random (7.413 against 7.116 bits of 7.426) and is still slowest. File: R/seqarena_full_20261128/result/per_seed.csv, readings.csv.
- 125 yoked replay, registered: curious (S) supported, shuffled order 0.5245 against record 0.5250 (within 0.05 in 4 of 5); need mixed, shuffle lowers to 0.3807 in 5 of 5 but stays 0.094 above random. Control R-shuf 0.2781 against 0.2871 passes. K0 bitwise exact. File: R/seqarena_yoked_20261129/result/per_seed.csv (recounted here).
- 126 i.i.d. action-matched random: M-cur 0.495 (A fails 3 of 5; partial; closes 0.208 of the 0.237 gap); M-need 0.303 (P supported 5 of 5). File: R/seqarena_matched_20261129/result/per_seed.csv.
- 130 probe test, registered: train/test shift of action frequencies does NOT explain the deficits; curious, mcur and need give "representation" (deficit stays on own matched probe: curious d 0.112, mcur 0.120, need 0.147); mneed "no default deficit" (0.017). Descriptive geometry follows the same order: sRSA curious -0.353, participation ratio -2.13, place-like fraction -0.236 against random. File: R/seqarena_probe_20261129/result/readings.json, describe.csv, scores.csv.
- 135 state-conditional random, registered reading "state" in 5 of 5 seeds: need's per-state action table gives 0.369 against shuffled need 0.381 and mneed 0.303. File: R/seqarena_statecond_20261129/result/readings.json (recounted here).
Controls and known answers. Map criterion calibrated before data (planted place code 0.158 to 0.306; untrained 0.97 to 1.01; raw views 0.92 to 0.93). Transfer ratio gate G3 changed its null form before any run data. Every gate (G1 test-suite identity, ordered replay exactness, probe byte identity, metric unit tests for PR, CKA, Skaggs) passed. sRSA, PR, CKA, Skaggs are descriptive only.
Drawbacks. 5 seeds and no interval anywhere; one arena (A1) for the dissection; 135 matches occupancy and per-state choice together; 124 A1 reading measures time to the random-policy level, not each arm's own asymptote; 123 full run precondition FAILED (no feasible bar); 124 forgetting confounded with A1 end level.
Later sections. Not touched by 136-142 or by any failed instrument (the decoder ratio is validated). 134 does not name this line in R1-R5; it lies outside the current paper scope.
Figure. (a) A1 ratio curves by arm (124 evals.csv). (b) Chain of controls per seed: record, shuffled, state-conditional, i.i.d.-matched, random (125, 126, 135 per_seed.csv). (c) Default against matched probe deficit (130 scores.csv). (d) Action statistics and occupancy per arm (125 action_stats.csv).
Cheap analysis. On the 130 replay weights (stored, 25 networks), split the probe cells by need occupancy (top against bottom tercile) and score the decoder ratio per split. This separates concentrated occupancy from per-state action choice, the one confound 135 leaves.

========================================================================
STRETCH 4. A held supervised variable gives a rigid translation of the map; the room content is not needed.
Sections: 140 (registered 29 Nov 22:50Z; results 30 Nov), 139 R4 (30 Nov). Background: ledger 68 (translation 96.4-98.1 %).
Question. Is the rigid-translation geometry of the held room (R4) specific to a room report, or does any held supervised bit give it? Does extra view-loss payment without a head give it? Does it hold in other cells?
Why it matters. Neuroscience: aligned map copies under cued contexts (Low, Giocomo and Williams 2023); the result says which training signal creates them. ML: what an auxiliary head does to the geometry of a recurrent representation.
Key results (stage arrival, 80,000 updates, n = 5 per arm, CONFIRMATORY rules for R4.a and R4.g).
- Validity: room report 5 of 5 held and rigid (gap 3.05-3.65 edges, translation 0.972-0.979); reproduces ledger 68.
- Random bit: 5 of 5 held and rigid (gap 0.62-0.77, translation 0.985-0.993); untrained baseline translation 0.82-0.90 at gap 0.07-0.28. FALSIFIER FIRES: R4 is not specific to room content.
- Room report only at the 6 door states: 5 of 5 held, 0 of 5 rigid (0.776-0.945).
- Position report: 0 of 5 held. Prediction only: 0 of 5 held.
- View-loss reweighting w = 10, 100, 338 with no head: 0 of 15 held. Payment size alone does not hold the room.
- GRU at 49,850 updates (exploratory, undertrained): 5 of 5 held and rigid. Leaky cell: uninformative, step 0 already held and rigid (gap 4.09-4.83, translation 0.988-0.991).
- 139 R4: no other model gives a rigid translation (ideal observer -0.014, SR-state 0.479; SF-obs, SF-room, CSCG hold no room).
Files: R/overnight_20261130/vast/score/final_A1, final_A2, final_C/atlas_rows.csv, step0_*/atlas_rows.csv, verdict_partial.json, fig_r4.pdf; compneuro r4/rows.jsonl.
Controls and known answers. atlas_metrics checks pass; reproduction of ledger 68 atlas exact (0.0); 139 G3 planted rigid 1.000, planted one-hot -0.0139. Instrument note: translation_cv is near 0.82-0.89 for any small offset, so rigidity needs a held gap.
Later sections. 142 notes the 140 header time is after instance start (22:46:52Z) while reg.txt predates it (22:46:17Z). Untouched by failed instruments. This WEAKENS R4 as stated in 134 and narrows it to "the head supplies holding; any held supervised bit is a translation".
Figure. (a) Gap against translation per network for every arm, with the 0.5 and 0.95 bars (atlas_rows.csv). (b) Step-0 against trained for each arm. (c) Model comparison (139 r4).
Cheap analysis. Compare room-report and bit networks at matched gap: read the atlas at stored intermediate checkpoints of the room-report arm where the gap is 0.6-0.8 edges, to test whether translation share depends on gap size alone.

========================================================================
STRETCH 5. The quotient (R1) against untrained reservoirs and other learners: a width-efficiency result, undecided against a wide reservoir.
Sections: 137 (30 Nov), 139 R1, 141 with amendments 1-3 (30 Nov).
Question. Do untrained input-driven models or other learning principles reach the trained network's separation of input-distinguishable twins (parity cell) and its low off-quotient mass?
Why it matters. Neuroscience: whether merging only input-indistinguishable poses is a signature of predictive learning or of input history. ML: separates learned representation from reservoir kernel (Tino et al. 2004) on one readout.
Key results.
- 137 parity cell, trained 0.968 (SD 0.003, n = 10); best untuned input-driven LEAK 0.827; step 0 0.607; raw 0.536. SURVIVES against input-driven models under 5 decoders. Registered primary verdict against all baselines is INPUT (BVC_K 1.000, a planted position code). Quotient D2 in Y1_s2_full 0.425 against 0.058. Forbidden-merge index: UNDECIDED in the decisive hexC2_harmonic3 world (LEAK equals trained, 0.0078).
- 141 tuned, held-out paths 200-319: LESN N 2,000 0.937 against bar 0.950: SURVIVES by 0.013. Amendment 2 (wide): LESN N 8,000 0.961, KILLED. Amendment 3: kill NOT CONFIRMED on fresh paths 320-399 (0.944 against bar 0.947); PCA-500 of the 8,000-unit reservoir 0.948 against bar 0.950; RP-500 0.905. At equal width 500, trained 0.961 against best untrained 0.883. File: R/overnight_20261130/reservoir/verdict.json, wide/wide_verdict.json, a3/a3_verdict.json (recounted here).
- 139 R1: CSCG (EM) and ideal observer reproduce R1 in 8 of 8 gated worlds; predictive RNN 8 of 8; SF-obs over-folds 8 of 8; SR-state cannot fold. Noisy world: RNN 0.283 against observer 0.030 (the network over-folds). 141 a3 test 3: LESN N 8,000 holds the quotient in 4 of 9 worlds under the centroid rule, 7 of 9 under the best-decoder rule.
Controls and known answers. K1, K2, K3, K5 and G1-G3 pass; K4 fails (R3 only). 139 G1 failed in hexC6_harmonic3 (excluded) and exposed a hexagonal instrument floor (0.006 to 0.030); 142 notes the 139 rule changed from 8 of 9 to every gated world after G1 failed.
Later sections. 141 is the latest; R1 parity is undecided against a wide reservoir (path-set variation equals the remaining gap). 139 weakens "next-view prediction" specificity: CSCG also gives R1.
Figure. (a) Parity accuracy against width for LESN and LEAK with trained band, both path sets (wide_curve.csv, a3 t1.csv). (b) PCA-500 and RP-500 bars. (c) Off-quotient mass by model and world (compneuro models_table.csv, a3 t3.csv).
Cheap analysis. The next test named in 141 a3: centroid reading of LESN after PCA-500 in the 5 failing worlds (stored code path, no training).

========================================================================
STRETCH 6. What training adds to the step-0 geometry: rich learning, an early peak in predictive alignment, and failed R2/R3 instruments.
Sections: 118 (28 Nov), 132 LC, 136 (30 Nov), 137 R2/R3, 138 A/B.
Question. Is the trained geometry already present at step 0 (R2)? Is training lazy or rich? Does local spacing follow view change (R3)?
Key results.
- 136 Q1: no network lazy; CKA to step 0 0.364 (below 0.7 in 85 of 85); recurrent weight change 1.22. Q2: step-0 cross-seed CKA 0.661, final 0.977; step-0 kernel weights 8 lags evenly (best c = 1.0 in 17 of 17). Q3 FAILS (P3a 6 of 85). Q4 not discriminated. KTA rises 0.279 to 0.521 at a median 1,133 updates and falls back to 0.278. File: R/overnight_20261130/mltheory/results.json, explore.json.
- 118: sRSA is 0.25 to 0.30 at step 0; in rooms it drops, peaks at 1,133 updates (0.326 to 0.365) and falls. Onset instrument FAILED (56 of 60 censored). H2 reversed in Y3 worlds.
- 137 R2: "present at step 0" FAILS for local metrics (step 0 adds nothing over raw input in retrieval 0 of 20, sRSA 0 of 20). Participation ratio SURVIVES 23 of 24.
- 138 A: no global-geometry instrument passes; R2 has no global-geometry sentence. 138 B and 137 R3: magnification instrument FAILS (view-density 0.216 against 0.3; K4 24 of 36); trained mag_view below raw input in 36 of 36 worlds.
Status. Mostly nulls and failed instruments. R2 step-0 and R3 fail, as the brief states. The early KTA peak (136) and sRSA peak (118) at the same update count (1,133) and the map-first order (132 LC) are consistent observations, all post hoc.
Figure. KTA, M5 and sRSA against update count on one axis (136 results.json, 118 map_onset.csv, 132 lc).
Cheap analysis. Compute KTA and sRSA on the same rooms networks and checkpoint grid (both stored) to test whether the two peaks coincide per network.

========================================================================
STRETCH 7. The 10-to-20-step memory horizon: no attractor, and training restores the fading-memory time.
Sections: 105 parts A/B and amendment 1, 110, 111, 112, 115, 119, 120, 121, 122 (26-28 Nov).
Key results. 105: trained networks are not attractors (largest dark exponent +0.09 to +0.16; self-kept at 10 0.57 to 0.69 against CANN-V weak 0.93-0.98); without LayerNorm, hold at 50 dark steps 0.35 against 0.17 (Y1). 112 primary FAILS (rollout length k does not lengthen hold at 20 steps, p 0.27). 115: no arm moves the dark hold; CTRNN undertrained (4.1 x loss). 119: refitted dark decoder keeps 0.932 in rooms, so rooms dark-hold failures were decoder shift. 121: scaling a trained network's input moves tau10 (71.3 to 4.2 steps), c < 1 confounded with damage. 122 registered: training restores the balance in all 4 arms (tau10 ratios 1.083, 0.891, 1.007, 0.939; all within 1.25). File: R/input_gain_20261128/s122_networks.csv (recounted here: 9.875, 10.69, 8.794; 23.70, 23.86, 22.25).
Failed instruments here: 105 G1 and CANN-PI self-kept known answers; 111 test empty (trivial quotient); 115 Y1 wake R^2 failed. 110: 32 of 40 part-B intermediate checkpoints lost.
Figure. tau10 by arm and world, before and after training with scaled input (121 results.csv, 122 s122_networks.csv).
Cheap analysis. none needed beyond a figure; the 122 result is complete for its question.

========================================================================
STRETCH 8. Remapping after a barrier change: error-driven field birth is not separable from scene change or SR; savings and structure kept.
Sections: 106, 107, 113, 114, 116, 117 (26-28 Nov).
Key results. 107 H1, H2, H3 FAIL; two-timescale animal prediction withdrawn (immediate change follows E_0 0.340, as much as learned change). 113 "SR beats E" holds only under the linear rank control, which 116 shows fails its known answer; under the piecewise control neither SR nor BVC place cells add resolved information beyond E, nor E beyond them. 116: BVC place-cell model gives duplicate fields near an inserted barrier (0.377 against 0.100); networks do not (0.026 to 0.028). 117: savings 0.983 [0.954, 0.999], 10 of 10; geometry kept GEO 0.977 against own 0.995 and step-0 0.488; but world change is one barrier and savings is not separated from shared view statistics.
Value. A useful set of nulls and a method lesson (linear rank control leaks a strong conditioning map; 116 diagnosis). Weak as a positive result.

========================================================================
Registered results that passed, and informative nulls, outside the stretches.
- 131 Test 1 (linear known answer): projected gradient on a mode tracks learning speed (slopes 0.979 to 1.022; null CI contains 0); V5-style loss reduction scales as s^2 (slopes 1.97 to 2.03) and FAILS. Teaches: V5 measures payoff, not training signal; a V5 ratio r predicts a learning-time ratio near sqrt(r). File: R/pressure_duvelle_20261129/instance/out/t1/t1_summary.json.
- 138 C1 repetition per rat: 8 of 9 rats above own shuffle p95; excess 0.237, bootstrap over rats [0.146, 0.342]; pooled 0.3066 reproduces ledger 2.15. File: gates_rats/rat_table.csv. 138 C4 matched network estimator NOT READ (harness gate failed).
- 103: usable value U does not beat V5 (gain 0.064 against 0.2 bar); partial depends on the M6 family.
- 128b F2: a hand-built attractor with strong view correction keeps the room (0.947 at gain 1); view correction is not the erasing force.
- 133: gradient-reach account falsified in its registered direction.
- 142: 95 of 97 overnight claims MATCH; 25 distinct initialisations behind 85 networks.
```

#### A8. Register, program and owner predictions

Source: `~/symm/results/project7/synthesis_20261130/register.txt`

```text
READER REPORT, id "register" (2026-11-30). Read-only work. No ledger append, no repo edit, no heavy compute.

FILES READ IN FULL (Read tool, in chunks, every line)
- project5_symmetry/RESULTS_AND_IDEAS.md, 1,642 lines (register, "R" below)
- project5_symmetry/program/PROGRAM.md, 1,070 lines ("P" below)
- project5_symmetry/KEY_RESULTS_BY_AUDIENCE.md, 109 lines ("K" below)
- project5_symmetry/BIOLOGY_LEDGER.md, 488 lines ("B" below)
Cross-checked forward in EXPERIMENT_LEDGER.md ("L" below): sections 2.x, 41, 44, 128 (retired drafts), 134, 136-142 by search, not read in full.

NUMBERS I RECOUNTED TONIGHT FROM FILES (everything else is copied from the register or ledger and marked by its source)
- j1_main/phase_block_s2.csv (cpu-angad ~/symm/results): 40 rows; mean phase_block full 0.967, parity 0.952, axis 0.501, const 0.502, n = 10 each. Equals R:77.
- checks/c2_lesion/net_*_p1.0.csv: rotation cross AUC under full heading lesion, 8 networks, mean 0.521, eps_to_crit_cross empty in 8 of 8 (no network reaches criterion); translation mean 0.499. Equals R:92.

DRAWBACKS OF THIS REPORT, STATED FIRST
- KEY_RESULTS_BY_AUDIENCE.md is stale. Its H1 numbers (axis 0.552, parity 0.955) use the orbit-held-out decoder that has the path-identity leak (R:121-122); the leak-free values are 0.501 and 0.952. Its H4 ("map = replay") is withdrawn (R:154-156, R:193-195). Its H2 C4 ceiling rests on n = 4 networks per encoding (B:327). Do not quote K without recounting.
- The fold-paper checkpoints are not in ~/symm/runs_l40s (the directory does not exist; L140 says the same). They are in a compressed archive: /mnt/data/manasvenkatasairavulapalli/symm/_cold_archive_20261019/runs_l40s.tar.zst (4.76 GB), with data.tar.zst (0.48 GB). L140 says R1.f could not run because the checkpoints were missing; an extraction of j1_main only would make it possible. I did not extract anything.
- Many register numbers were "copied from the named files, not recomputed" when written (R:384-385). I recounted two (above). The others need recount before paper use.
- L142: the 85 networks of section 136 hold 25 distinct step-0 states; conditions share initialisations. Counts over conditions are not independent replications. This applies to any cross-world statistic in stretches 3 and 4.

=====================================================================
STRETCH 1. The fold: a predictive recurrent network represents space up to the symmetries its inputs cannot break
=====================================================================
Ledger sections and dates: L2.1, L2.2 (2026-10-02 to 10-04; register R:74-83, R:121-125, R:136-137, R:286-288); field-level and rats L2.15 (R:482-507, 2026-10-17); tuning versus map B:162-197, B:402-420 (2026-07-14 to 07-15); later tests L31, L41, L137, L139, L141 (2026-11-20 to 11-30).
Established term: perceptual aliasing (Whitehead and Ballard 1991) of positions related by a symmetry; quotient X/G; "fold" is the allowed project term (R:9-14).

Question. When two places give identical input histories, what does a next-view predictor represent? Is the merge set by the information in the heading signal or by how that signal transforms under the arena symmetry?
Why a neuroscientist cares: most place-cell data come from symmetric boxes (R:45-46); field repetition, rotational errors and head-direction lesion effects can be signatures of the fold, not defects (R:49-51). The model gives a signed, parameter-free lesion prediction that matches Harland et al. 2017.
Why an ML researcher cares: it is a controlled case of what a self-supervised world model abstracts: the causal-state / bisimulation quotient, reached by gradient descent with no group given (R:431, K:39-43), and a case where equal input entropy gives opposite representations.

Key results (network = unit of replication)
- Matched-information dissociation (leak-free block decoder, C2 arena, fresh seeds): parity 0.952 against axis 0.501, both one-bit heading signals with equal entropy; full 0.967, const 0.502; n = 10 each; chance 0.5. Source j1_main/phase_block_s2.csv (recounted tonight). Registration: replication sweep with predictions declared (guardrail P:982); exact registration text not in my files.
- Exact fold: mirrored paths give identical states, max difference 0.000 (axis, const; n = 10 each); mirror-trained decoder 0.500. j1_main/e1/. This is an identity of the inputs, not a learned property.
- Group-specific floor (C4): const 4-way 0.248 against 1/|G| 0.25 (t = -1.36, p = 0.22, n = 8); axis 0.472 against C2 ceiling 0.5. j1_main/phase_block_s4.csv.
- Annulus replication: full 0.983, parity 0.935, axis 0.492, const 0.494; n = 6 each. j4_a2/phase_block_*.csv.
- Learned compass (angular velocity integration) folds and does not anchor: sign consistency 0.533 against fold ground truth 0.535 and anchoring 1.0; n = 10. j2_learned/e4.csv.
- Architecture generality (L1, declared predictions): fold held in 42 of 42 networks (GRU, LSTM, transformer); the lift prediction failed in 17 of 30 (GRU parity 1/5, LSTM 2/5, transformer 0/10). checks/L1/l1_verdicts.txt.
- Tuning is not evidence of the fold, in either direction: s1/axis bidirectional tuning 0.93 with map 0.971 (not folded); s2/const flat tuning (m1 0.011, m2 0.025) with map folded. B:416-420; analysis/compass_symmetry.py. Animal relevance: Zhang 2022 multidirectional RSC cells and LaChance 2024 cannot license a folded-map inference.
- Rats (Harland 2017 deposit): extra fields at the translated partner 0.307 against cell shuffle 0.090, 711 tests, 9 rats; radial layout 0.176 against 0.097, 529 tests, 7 rats. Networks: translated rooms 0.844 against placement shuffle 0.266, 8 of 8. symm_cosyne harland2017/out/tests.csv, field_class/field_class_translation.csv. L142 recounted 0.307 MATCH.
- Published rat lesion result the model predicts with nothing fitted: HD lesion leaves parallel repetition (sham 65%, lesion 63%, p = 0.31) and restores it in radial compartments (interaction F(1,10) = 13.60, p < 0.005). K:71-74; rat numbers from Harland 2017, not recomputed here.

Controls and known-answer status of instruments
- Block decoder (whole paths held out): validated against the path-identity leak (orbit decoder reads 0.771-0.871 on codes with no position information; block decoder 0.483-0.500; checks/leak_mechanism.txt). Low power for weak signals: at a true ceiling near 0.55 it reads 0.505-0.514 (n = 4) (R:123). The exactness claim therefore rests on the mirror identity, not the decoder.
- Betti-1 / PCA-6 topology: FAILED known answer (15 of 45 ideal codes; Spectral-6 44/45; R:124, R:1279). Topology is not used.
- Isomap orbit distances: untraceable in the paper (B:468-469) and Isomap failed its known answer (L105, L136). Not used.
- Kruskal stress fit to X/G: biased toward larger groups where groups nest; 103 of 112 networks, not 110 (B:436-440).
- bi_frac tuning ratio: had a floor bug (flat curve read 0.77); floor raised to 0.10 (B:422-428).
- SR alignment: global similarity (CKA, RSA) is not a test for the fold; half prefers full SR 0/10; SR does not beat a Gaussian kernel 0/76 (R:362-367).
- Forbidden-merge index and off-quotient mass (L137, L139): planted gates G1 passed in 9 of 10 worlds, failed by 0.0004 in Y1_hexC6_harmonic3; hexagonal worlds have an instrument floor 0.006-0.030 (L139).

Later sections that confirm, weaken or overturn
- WEAKENS "prediction learns the separation" (L141, 2026-11-30): an untrained leaky echo state network (LESN, a 0.1, rho 0.3) at 8,000 units reached the trained parity separation on paths 200-319 (0.961 against trained 0.961, bar 0.948) but NOT on fresh paths 320-399 (0.944 against bar 0.947). At equal width (500) the gap is 0.078 (0.883 against 0.961). PCA-500 of the 8,000-unit reservoir reads 0.948 against bar 0.950. So R1 parity is undecided against a wide untrained reservoir; the defensible form is width efficiency. reservoir/wide/wide_verdict.json, reservoir/a3/a3_verdict.json.
- WEAKENS specificity (L139): the quotient property is also reproduced by the CSCG learned by EM and by the ideal observer; the SR on inputs over-folds. R1 supports "learning a predictive model of the input sequence", not next-view prediction by an RNN in particular. compneuro/verdicts.json.
- WEAKENS "learned" (L31, L41, L137): untrained networks already have off-quotient mass 0.62 (L31); the untrained const network already folds in C2 (R:254); step 0 adds nothing over the raw input or a leaky integrator on parity, distinct share, retrieval, sRSA and D2 (L137). The fold is an input property; the separation of non-twins is what training adds (parity 0.968 against best input-driven LEAK 0.827, L137; distinct share 0.257 against 0.052).
- WEAKENS generality (L128 retired drafts, line 6493): the 175-network Y1 cohort verdicts O1-O8 fail the overall falsifier through O5 (hexagonal twofold first-harmonic condition).
- WEAKENS a sentence of the old paper (L41): the supplement's "current-input limit" was wrong; networks exceed the input-only posterior limit (C4 flip 0.750 against networks 0.917, n = 8), so they use history.
- UNTOUCHED: the axis/const fold and its exactness (input identity), the C4 1/|G| floor, the matched-entropy contrast (both arms trained the same way), the tuning-versus-map dissociation, the rat partner-field match.

Figure
- a: arena and signal schematic (C1, C2, C4; full, parity, axis, const).
- b: block-decoder accuracy per cell with chance, input-only limit and step-0 value; data j1_main/phase_block_s2.csv, phase_block_s4.csv, Report/data/phase_block_fresh.csv, phase_s4_c4_block.csv; input-only limit from L41 Table S5.
- c: annulus and learned compass; j4_a2/phase_block_*.csv, j2_learned/e4.csv.
- d: tuning against map dissociation (s1/axis, s2/axis, s2/const); analysis/compass_symmetry.py outputs.
- e: rat and network partner fields with shuffles; harland2017/out/tests.csv, field_class_translation.csv.
- f: trained against untrained reservoir by width (LESN, LEAK); reservoir/wide/wide_curve.csv, a3/t1.csv.

Cheap analysis that would make it stronger
- Run the L141-named test: nearest-centroid reading of LESN after PCA-500 in the 5 failing Y1 worlds (stored reservoir pipeline, CPU, under 2 GB). It separates a dimension effect from a quotient effect.
- Tabulate the L41 input-only posterior limit next to every phase_block cell from the existing CSVs. No new computation; it shows how much history each cell uses.

=====================================================================
STRETCH 2. What the fold makes learnable: transfer, value learning, interference and the lesion-learning interaction
=====================================================================
Ledger sections: L2.3, L2.4 (register 2.2 and 2.3, R:85-103; R:176-178 batch 7; dates 2026-10-03 to 10-04). Biology: R:204-212.

Question. Downstream of a frozen predictive map, what can a learner do in look-alike places: transfer, discriminate, and at what cost? Does a head-direction lesion change learning in the direction the fold predicts?
Why a neuroscientist cares: parallel compartments slow learning in rats (Grieves 2016) and HD lesions impair radial learning (Smith 2019, behavioural). The model gives a mechanism (no room-specific value plus interference) and a testable untested arm (lesion in parallel compartments: no effect, R:252).
Why an ML researcher cares: kernel theory on the frozen code predicts readout learning curves with nothing fitted; the generalisation set equals the orbit of the invariance group.

Key results (n = 8 networks per maze unless stated)
- Generalisation set = orbit of the invariance group: goal value leaks to copies, C4 const 0.98/1.01/1.00; axis 0.00/1.01/0.00; full <= 0.02 (n = 8 each). checks/group_transfer/.
- Room-specific TD value: rotation reaches criterion in 3.5 episodes (range 1-8), 8 of 8; translation never, cross AUC 0.499, 0 of 8. checks/c2v2/.
- Interference cost: within-room value falls 0.0231 under translation against 0.0023 under rotation; final 0.977 against 0.997, p = 0.0086. j3_comp/c2/*_curve.csv.
- Causal test of the interference mechanism: masking room-B learning lowers the drop from 0.0231 to 0.0026, 8 of 8 smaller, p = 0.0078; rotation control p = 0.40. checks/c2_maskB/.
- HD lesion -> learning: rotation cross AUC 1.000 -> 0.521 (0 of 8 reach criterion), leak -0.09 -> +0.96; translation unchanged 0.499; interaction p = 0.0002. checks/c2_lesion/ (rotation 0.521 and 0/8 recounted tonight). Matches Smith 2019 direction; parallel arm and error analysis untested in animals.
- Kernel theory: beats 20 eigenvalue shuffles in 591 of 592 fits; error 0.117 against shuffle 1.45 (log10). checks/spectral/summary_fits.csv. TD fixed point predicts value leak: translation 0.999 against measured 1.001.
- Closed loop: C4 axis goal 0.490, 180-degree image 0.490, 90/270 0.000 (8 of 8). checks/u1/u1_networks.csv.
Registration: R:176-178 says the batch-7 section and numbers come from analysis/learnability_stats.py; a pre-scoring registration is not stated in my files. Treat as exploratory unless the ledger 2.3 text shows a declared prediction.

Controls and instruments
- Rotation arm is the within-design control for every translation effect; masking is a causal intervention; kernel theory has a shuffle null.
- FAILED in this stretch, keep visible: "folding speeds invariant learning" (true for axis, false for const; speed tracks task-model alignment; R:103). C4 transfer R^2 within-copy control failed (R:134). U1 closed-loop errors are input-level: an untrained network reaches the goal 0.79 with views visible (R:131). U1b paired-goal test failed its declared bar: (goal, goal) 0.319 (C2) and 0.457 (C4) against 0.80 (R:119, R:149-151).
- Instruments: TD AUC and leak are direct readouts on frozen states; no planted-code test is recorded in my files.

Later sections
- L1 (line 1624): the masking rescue concerns translated-room interference; the rotated control shows a small increase.
- L48 / later draft (line 4824): silencing, value-transfer, interference and kernel sections moved to the supplement or deleted from the draft. A writing decision, not a scientific overturn.
- L41: Smith 2019 is behavioural; field-repetition lesion data are Harland 2017 (R:442).
- Not touched by L136-L142 (those test geometry, not downstream learning).

Figure
- a: goal leak by copy and group (checks/group_transfer/).
- b: TD learning curves rotation against translation, intact and lesioned (checks/c2v2/, checks/c2_lesion/).
- c: interference and masking (j3_comp/c2/*_curve.csv, checks/c2_maskB/).
- d: kernel-theory predicted against measured curves (checks/spectral/summary_fits.csv, curves_s2.csv).

Cheap analysis
- Recount the lesion x maze interaction and the masking test with the network as unit from the stored CSVs (checks/c2_lesion, c2v2, c2_maskB; 8 networks each), with exact sign-flip tests. Then, if j3_comp step-0 checkpoints are extracted from runs_l40s.tar.zst, add an untrained-network TD baseline: U1 shows input symmetry alone does much, so the learned contribution to room-specific value is not yet separated.

=====================================================================
STRETCH 3. Over-folding: prediction drops a room identity that the history reveals; a report objective holds it; rats keep it
=====================================================================
Ledger sections: L2.9-L2.13 (rounds 2-6, 2026-10-04 to 10-06; R:384-412), L2.17 / R10.9 withdrawal (2026-10-18; R:1031-1069), L41 H, L44 X4, L64, L68, L76, L77, L108, L115, L119-L122, L127-L129, L131, L138, L139, L140 (2026-11-20 to 11-30).

Question. When the exact Bayes filter over the full history can tell two rooms apart, does a next-view predictor keep that distinction, for how long, and what objective makes it keep it? Do rats keep it?
Why a neuroscientist cares: it is a measured gap between what is knowable and what a predictive map retains, compared directly with CA1 data (Harland 2017, Duvelle 2021). Rats keep compartment identity; networks do not.
Why an ML researcher cares: next-token-style prediction can reach low loss without keeping a latent that is identifiable from the history (cf. Sun et al. 2025, Vafa et al. 2024); the report-rate and payoff results speak to what auxiliary objectives buy.

Key results
- Retention: room decoding half-lag 14.6 steps [14.0, 15.2], n = 8; lost after about 30 steps. program/ANALYSIS_20261005.md section 2.
- Truncation is not the cause: 600-step truncation 14.99 against 14.84 for 200 steps, p = 0.69, n = 6.
- Census: 99 of 101 prediction-only networks lose the room, 0 keep, across width 250-1,000, window, path, data source, noise, LayerNorm, horizon, input gain, 320,000 updates (L127). Room report keeps 20 of 20.
- Report objective holds it: tail retention 0.990 against 0.021, 6 of 6 pairs, p = 0.031 (rerun median 0.954, L41). Report-rate sweep: p = 0 gives 0.009, 0.008 gives 0.668, 0.04 gives 0.970 (n = 6 each). Step function, not graded (R:407).
- Withdrawal (R10.9, six seeds, refitted decoder, lag 21+): report -> prediction falls from 1.000 to 0.520 against prediction -> prediction 0.517 and report -> report 0.888; current-input baseline 0.543. evaluation_summary.json on the retired AWS host; S3 archive symmetry_causal_followup_20261018.
- Erased, not overlaid (L108, exploratory): twin-state difference 0.0001 at lags 21-30 against 1.073 at step 0; gated MLP and sparse decoders also fail.
- Memory subspace (L44 X4): removing the 20-23 dimensional room-difference subspace drops room accuracy 0.983 -> 0.501 against 0.966 for variance-matched random subspaces, 8 of 8; position costs less than random, 8 of 8.
- Payment size alone does not hold (L140 R4.g, registered CONFIRMATORY): view-loss reweighting at room-relevant steps, w = 10, 100, 338: 0 of 15 networks hold.
- Rats keep: Harland parallel trajectories 7 of 7 rats above their permutation limit, mean strength 0.973 [0.915, 1.024] (L140/L138 C2); Duvelle 5 of 5 rats above shuffle in every bin, last-minus-first -0.026 [-0.065, 0.013], undecided (L138 C3). Earlier: late alpha 0.73-1.08, seven rats (L41 H via R:1591).
- No learned model reproduces the rat value from inputs alone at the door (L139): CSCG by EM 0.062 (0 of 24 keep), SF-obs and SF-room -0.086; only the ideal observer, SR on true states and CSCG started at the true graph keep it.

Controls and instruments
- Exact Bayes filter as ceiling; memoryless code and path-identity nulls; planted holds; current-input baseline; masked-training arm; leaky cell.
- Door effect (declared confirmation, near minus far 0.213, 12 of 12, p = 0.00049; R:409) is WEAKENED: matched on room steps since the last distinguishing view it falls to 0.030 [-0.012, 0.071], undecided (L44 X4). The published door effect is mostly unmatched dwell time.
- Half-lag mixes write strength and hold rate (L41 R2b recomputation: log d' linear in lag, time constant 4.0-5.4 steps). Not checked by the parent.
- Centred kNN and single-latent AUC failed their gates in L108.

Later sections
- L128 F2 FAILED registered prediction: view correction does not erase the room in a hand-built attractor.
- L133 falsified the gradient-reach account; L134 moved the mechanism of the room loss to a later paper. The loss itself stays (R5 of L134).
- L140 WEAKENS R4 as stated: a held random bit with no room content also gives a rigid translation (5 of 5, translation 0.985-0.993, gap 0.62-0.77 against room 3.05-3.65). The rigid translation is the generic geometry of a supervised held binary variable; what the head adds is holding. The leaky cell is held and rigid at step 0 (gap 4.09-4.83), so its result is not informative.
- L129: the leaky cell keeps the room at matched loss (0.667, 5 of 5, 1.33 x loss); retention falls to 0.241 at lags 31-50.
- UNTOUCHED by failed instruments: the census loss, the report rescue and the withdrawal fall use linear decoders validated against planted holds and memoryless codes.

Figure
- a: room decoding against lag since last distinguishing view, prediction against report, with Bayes ceiling and memoryless floor (Report/data and K6/tables/rooms_beyond50.csv).
- b: census of 101 networks by setting (census_20261129).
- c: report-rate sweep (program/round6_review/RESULTS_20261006.md data).
- d: withdrawal P->P, R->P, R->R (evaluation_summary.json; needs copy from S3 or the retired host).
- e: rats against networks on the same identity-against-time axis (overnight_20261130/gates_rats/rat_table.csv, coverage_20261124/H).
- f: model comparison at the door (compneuro/models_table.csv).

Cheap analysis
- Fit the L41 R2b two-parameter model (log d' linear in lag) to the stored decoding curves of all census networks. It separates write strength from hold rate and replaces the half-lag, which mixes them. CSV-level work.
- Re-run the L44 dwell-matched door contrast on the census networks that have stored states, to settle whether any door effect survives matching.

=====================================================================
STRETCH 4. The training signal per distinction sets what is kept and how fast
=====================================================================
Ledger sections: L38, L39 (2026-11-21 to 11-23), L98 (optimizer swap, 2026-11-26), L103 (usable value), L2.12-L2.13, L2.16 / R10.7-R10.8 (cue-aware pilot, 2026-10-18), R10.18 principle 3 (R:1595-1601), L140 R4.g.

Question. Is what a predictive network keeps set by the value of a distinction to an ideal observer, or by the gradient the optimiser receives for it?
Why a neuroscientist cares: task demand changes context coding in animals (Bower 2005: 0 of 21 cells without demand, 13 of 19 with barriers; Ainge 2007: 46%; Kennedy and Shapiro 2009: 65% against 42%) (R:1635-1636). Model prediction (a): moving only the time a context report is paid moves the delay-period context code (R:1641).
Why an ML researcher cares: mode-by-mode learning order and competition between modes (Saxe, McClelland and Ganguli) measured in a recurrent predictor; it is not an RMSprop artefact.

Key results
- Raising a cue's loss weight raises its retention: +0.461, 9 of 9 seeds, Holm p 0.0059 (L38).
- Log learning time falls with log value: slope -0.410 (wall) and -0.365 (odour), n = 12 seeds (L39). Linear theory predicts -1; order matches, rate does not.
- Competition: raising one cue weight slows 51 of 51 non-cue modes, -0.069 (L39).
- Optimizer swap (L98): with SGD and Adam the non-cue modes still lose gain in 5 of 5 seeds each; the RMSprop-normalisation account is withdrawn. Retention gain holds under Adam (+0.255 to +0.407, 5 of 5) and in 3 of 5 SGD seeds.
- Across worlds, mean prediction-loss value of a latent predicts the hold ratio: Spearman 0.854, n = 15 worlds (0.904 with per-network rho) (L103). The 15 worlds are not independent (shared geometries; L142 shared initialisations).
- Cue-aware pilot (R10.7 registered protocol; R10.8 result): conflicting-rule MSE 0.00074 (seed range 0.00065-0.00085) against prediction-only 0.2446 and shared-rule 0.2446; cue-only baseline 0.1030; late cue decoding 100% against about 50% in the other arms; n = 3 seeds per arm. report_final/aggregate.json in the S3 campaign prefix.
- R4.g (L140, CONFIRMATORY): larger view-loss payment with no head holds nothing (0 of 15).

Failures in this stretch, kept visible
- Exact information value does not predict retention within families: landmark worth Spearman 0.0, n = 12 (L2.14); registered L4 value test failed on cohort A (L38); separation against exact worth partial -0.132 against bar -0.3 (L44 X3); the two-factor value-and-delay account is not supported (L39). Usable value 0.968 fails its registered rule (gain 0.064 [-0.055, 0.279] against bar 0.2; L103).
- Report rate gives a step, not a graded law (R:407).
- X1 campaign (R10.10): direct context supervision also failed (0.500), so no capacity-rescue claim.

Later sections: L98 confirms the competition without RMSprop; L103 partly reverses the "value does not matter" line (across worlds only); L140 R4.g confirms that view-loss payment is not enough. Not touched by the failed geometry instruments.

Figure
- a: retention against loss weight per seed (L38 outputs).
- b: log learning time against log value per mode with slope fit (L39).
- c: cross-mode slowdown under RMSprop, SGD, Adam (L39, L98).
- d: across-world hold ratio against value, grouped by geometry (L103 outputs, usable_value_20261126).
- e: cue-aware pilot MSE by arm with cue-only and context-blind baselines (aggregate.json).

Cheap analysis
- Recompute the L103 across-world correlation with worlds grouped by shared geometry and shared step-0 initialisation (leave one geometry out). The 0.854 rests on non-independent worlds; L103 already reports 0.432 without the 5 M6 worlds for usable value.

=====================================================================
STRETCH 5. Self-generated experience changes map acquisition (policy, yoked replay, action-matched controls)
=====================================================================
Ledger sections: L123, L124, L125, L126, L130 (probe-statistics, line 6575), L135 (2026-11-28 to 11-29). Register R:397. Code: RL_for_pRNN by S. Du (owner fork, branch seqarena).

Question. When a policy generates the experience, does the predictive map form more slowly or worse, and is it the content, the order or the action statistics of the experience?
Why a neuroscientist cares: joint development of representation and self-generated experience is an owner priority (P:7-9, P:876-880); active against yoked experience is a standard developmental design.
Why an ML researcher cares: world models trained on policy data (curiosity, reward) can be worse than on random data, and this separates content from order from probe shift.

Key results (median of 5 seeds; A1 map ratio, lower is better; fresh asymptote 0.290)
- At 999,424 steps: random 0.277, PPO need 0.445, PPO curiosity 0.525. Curiosity covers the arena (7.41 of 7.43 bits).
- Yoked replay (L125): shuffled curiosity 0.525 against 0.525 in order (4 of 5 within 0.05): content, not order. Need: shuffle lowers to 0.381 (5 of 5) but stays 0.094 above random: both.
- Action-matched random (L126): curiosity frequencies give 0.495 (within 0.05 of shuffled curiosity in 3 of 5, partial); need frequencies give 0.303 against 0.381.
- Probe-statistics test (L130): scored on probes with each arm's own action frequencies, arm minus random stays above 0.05 for curiosity in 5 of 5 (median 0.112), curiosity-matched random 4 of 5 (0.120), need 4 of 4 (0.147). The deficit is not a train/test shift.
- State-conditional matched random (L135): 0.369 against 0.381 for shuffled need (within 0.05 in 5 of 5): need's per-state action statistics reproduce the content part.
All EXPLORATORY; n = 5 seeds; one arena; one pRNN width.

Controls and instruments
- Yoked, shuffled, action-matched, state-conditional matched and probe-matched arms. Strong control ladder.
- Known-answer status of the A1 map ratio instrument: NOT FOUND in my files. sRSA, participation ratio and Skaggs differences are descriptive. L118: sRSA does not time map formation in these worlds. This is the open instrument risk of the stretch.
- RMSprop update norms differ by less than 10% between arms (descriptive).

Later sections: none after L135 in my search. L134 scope excludes this from the current paper (it does not develop R1-R5).

Figure
- a: map ratio against environment steps per arm (seqarena_full_20261128).
- b: content against order (seqarena_yoked_20261129).
- c: action-matched and state-conditional arms (seqarena_matched_20261129, seqarena_statecond_20261129).
- d: probe-matched scoring (seqarena_probe_20261129).

Cheap analysis
- Run the map-ratio instrument on planted codes (an exact place code, a shuffled code and a step-0 network) through the same probe, to give it a known answer before any claim.

=====================================================================
STRETCH 6 (weaker, exploratory). How the map changes during learning: staged separation, and what updates first after a wall change
=====================================================================
Ledger sections: L2.5 (register 2.4, R:105-111), L41 (step-0 repetition), L45, L85, L86, L94, L117 (savings), L104/L107/L113/L116 (field birth), L118, L136 (lazy or rich). Dates 2026-10-03 and 2026-11-21 to 11-30.

Question. In what order does a predictive network learn shared structure and distinctions, and after a world change, what changes first?
Why a neuroscientist cares: animals generalise across similar contexts first and discriminate later (Carpenter 2015, McHugh 2007, Wills 2005); local field change after a barrier with stable far fields (Rivard 2004, Alvernhe 2011).
Why an ML researcher cares: progressive differentiation (Saxe et al. 2019) in a recurrent predictor's own training; not lazy learning (L136).

Key results
- Rotated rooms learn in two stages: separation 0.106 -> 0.011 (steps 0-250) then 0.015 -> 0.398 (1,000-8,000); repetition 0.746 -> 0.975 -> 0.139, n = 8. checks/dynamics/all_checkpoints.csv.
- Order depends on arena: C2 separation before map 10 of 10; C4 map before separation 8 of 8. summary_order.csv.
- Map improves after loss converges: loss at 90% by 4,000-10,000 steps; map by 6,250-56,000.
- Wall change (L86, L94): blind movement stops at the wall within 50-165 updates; spacing follows new views after 6,023-13,406 updates; recurrent weights carry 59-94% of the fast change.
- Savings (L117): 0.983 [0.954, 0.999]; 920 updates against 53,595 for fresh networks, n = 10; geometry kept 0.977.
- L136: training is not lazy; alignment with the linear one-step predictor peaks near 1,000-3,000 updates then falls; Q3 FAILED.

Weakened or failed
- L41: repetition is present before training (translated 0.929, rotated 0.746 at step 0). Training creates the separation, not the repetition.
- Carpenter twin failed: repetition rises over training in 10 of 10, r_junction < r_none in 1 of 5 (L38). Animals separate with experience; networks do not.
- Magnification follows view change 35 of 36 (L82, the R3 claim) is INPUT by L137 (trained minus raw input <= 0 in 36 of 36) and its instrument failed (L137 K4; L138 B view-density bar). Do not use R3 as a learned result.
- Field birth after a barrier is not explained by next-view error (L116 supersedes L113). Savings do not separate shared view statistics from map reuse.

Figure: separation and repetition against checkpoint with step-0 point (checks/dynamics/all_checkpoints.csv); wall-change fast and slow clocks (L86 outputs); savings (map_flex.csv).
Cheap analysis: add the step-0 point and an input-only baseline to every dynamics panel from the stored checkpoint CSV; L41 found the old figure omitted it.

=====================================================================
REGISTERED AND PASSED, OUTSIDE THE STRETCHES (or as supporting rows)
=====================================================================
- Cue-aware pilot (R10.7 protocol fixed before training; R10.8): conflicting rule 0.00074 against cue-only 0.1030 and prediction-only 0.2446, 3 of 3 seeds; waking coverage gates passed (point 0.998, path 0.9375). Note the literal registered inequality was too permissive (R:743-744).
- Report withdrawal (R10.9, registered CPU protocol): long-lag linear room accessibility falls to the prediction-only level after report withdrawal (0.520 against 0.517), 6 seeds.
- L140 R4.a(i) validity and R4.g (CONFIRMATORY): room report held and rigid 5 of 5; view-loss reweighting holds 0 of 15.
- SR alignment held parts (R:362-367): folded networks prefer the folded SR 10 of 10 (C2), 8 of 8 (C4).
- Fold 42 of 42 across GRU, LSTM, transformer (L1, declared).
- Timing gate replications (L22): half-life 15.10 logistic, 14.53 kNN against 14.62 and 14.40.

=====================================================================
NULLS AND FAILURES THAT TEACH SOMETHING
=====================================================================
- Transformer predictor folds under full and parity (0.492, 0.514; 0 of 10 lift) (R:136-137): next-view prediction by a transformer does not lift where heading breaks the symmetry. Architecture matters for the lift, not for the fold.
- Replay: no test found structured replay; readouts passed on untrained networks (L31); replay coverage had a shuffle null 1.50 x wake above every network (B:325). Teaches that replay readouts need untrained and shuffle nulls. Silent goal-view expectation (L98) is a jump, not a path, opposite to Pfeiffer and Foster 2013.
- Spiers rate remapping not reproduced; the cue-graded room signal is the cue present at test (R:157-158).
- L4 landmark ring never passed its ring-only gate; L5 slow units keep the room code (0.567 against 0.488, 8 of 8) but cost entry discrimination (R:138-140); L6 context gain failed its declared compromise (R:145-147).
- Initialisation pilot (R10.16-10.17): the strongest initial readout (identity gain 1, R^2 0.729) finishes lowest (0.732); one-step credit gives lower sRSA than full BPTT in 35 of 36 parents; full-credit coordinate R^2 rises while sRSA falls. Teaches that initial representation, accessibility and geometry are different quantities. Short training (2,000 updates); not long-run evidence (R:1547-1553).
- Local worlds (R10.14): GRU beats a matched current-input control in 27 of 27 pairs on prediction and R^2, yet aliased-world routing is 56.25% against 75%; untrained open-world GRU routes 100%. Teaches that decoding and routing dissociate.
- X0-X5 (R10.10): 48 of 48 active-checking learners and 0 of 36 common-phase branches failed competence; parity transfer 0.500 in 405 curves. A bounded negative about the task, not about memory.
- Gradient-reach account falsified (L133); view-correction trade-off account failed (L128 F2).
- E3 delayed reconstruction builds no map (sRSA 0.164-0.180, below untrained) (R:129).

=====================================================================
ORIGINAL QUESTION OF THE PROGRAM (register section 0, user, 2026-10-04)
=====================================================================
RESULTS_AND_IDEAS.md:16-20: "## 0. System-level objectives (user, 2026-10-04) / The main result is not the fold by itself. It is that a network given almost no specification (one domain-general objective, predict the next view; no spatial prior, no built-in map) ADAPTS its representation to the structure of its interaction with the world. The fold is the measurable form of that adaptation in symmetric worlds. Every experiment must serve one of these objectives."
Objectives O1-O5 (R:22-28): O1 adaptation, O2 consequence, O3 trajectory, O4 biology (least added specification that closes each gap), O5 bridge to development.
R:44-45 (section 1b question): "What does a predictive learner, brain or machine, learn about space when the world does not let it tell places apart?"
L134 (2026-11-30) returns the paper to this question: "what representation, and what geometry, a predictive learner builds under fixed constraints, and what that teaches about learning in the brain."

=====================================================================
OWNER'S OWN STATED PREDICTIONS AND GOALS (quotes with file:line)
=====================================================================
Goals
- RESULTS_AND_IDEAS.md:60-61: "Long-term goal: how environmental constraints control the DEVELOPMENT of predictive representations, comparing animals raised in small, symmetric, crowded lab spaces with animals in large natural arenas."
- RESULTS_AND_IDEAS.md:30-33 (rule for O4): "every added mechanism is extra specification. Prefer generic mechanisms ... first show that adaptation alone does not produce the behaviour".
- RESULTS_AND_IDEAS.md:301-302 (user rule, 2026-10-04): "Design checklist for every experiment and model addition ... No item runs until all seven answers are written here and the user approves."
- RESULTS_AND_IDEAS.md:1342-1344: "The owner clarifies the governing goal: explain animal learning and behavior with simple mechanisms, interpret animal experiments, propose discriminating experiments, and evaluate AI transfer separately."
- RESULTS_AND_IDEAS.md:1365: "The owner selects representation development through experience as the active study."
- RESULTS_AND_IDEAS.md:1444-1445: "The owner specifies sRSA>0.6 as the operational map criterion."
- PROGRAM.md:6-9: "The current priority is how generalization is shaped by constraint-driven development in navigation. The owner prioritizes representation compression/expansion and reorganization, joint development of representations and self-generated experience, and coexistence of behavioral robustness with neural flexibility."
- PROGRAM.md:14-16 (8 Nov): "Ground the question in an experimental paradigm as well as computational neuroscience. Specify the animal's permitted evidence, acquired behavior and measurement before selecting a model campaign."
- PROGRAM.md:23-27 (7 Nov): "Initialization remains an active research axis to develop ... The owner requires sufficient thinking, theoretical development and empirical work to establish a consequential contribution, with research quality taking priority over speed, experiment count and journal expectations."
- PROGRAM.md:70-73 (6 Nov): "Publication is set aside while the scientific foundations are reconsidered. Symmetry is a controlled instrument for studying acquisition and reuse of cognitive computations, rather than the required endpoint of every study."
- PROGRAM.md:84-86: "How do starting circuits, learning mechanisms and experienced sensorimotor structure determine which distinctions an agent preserves, which transformations it can reuse, and how those choices support generalization?"
- PROGRAM.md:130-133 (1 Nov): "whether hand-tuned or random initial connectivity can be characterized mathematically as a prior over representations."
- PROGRAM.md:146-149 (2 Nov): "Examine how memory depends on recurrent state size, synaptic parameter count and task demands; whether learning produces reusable computations, structural adaptation or selective renewal; and how sensory encoders and recurrent dynamics develop together."
- PROGRAM.md:178-181: "under which combinations of environment, task demands, experience and learning process do recurrent world models develop constrained representations, and how do those representations accommodate change?"
- PROGRAM.md:507-508: "how does experience in a flat arena change a population representation, and how does that development depend on the starting circuit?"
- PROGRAM.md:715-717 (2 Nov): "The owner asks for a novel and useful extension of the symmetry paper to multisensory integration, with olfaction as the second sense." Question at PROGRAM.md:730-731: "when a second sense breaks a symmetry that vision leaves, what decides whether the predictive map uses it?"
- PROGRAM.md:863-866 and 871-874 (31 Oct): environmental information distribution is one axis; "Explain animal learning and behavior with simple, testable mechanisms."
Predictions (owner's specification of 4 October 2026, condensed copy)
- PROGRAM.md:934-936: "Thesis: under exact symmetry the representable is fixed by the inputs and recurrent predictors reach it; under approximate symmetry what is represented is fixed by what prediction rewards, which can be much less."
  Status: first half supported (stretch 1), with L137/L141 showing the inputs plus an untrained filter carry much of it. Second half supported in direction (stretch 3: 99 of 101 lose), but "what prediction rewards" is not a graded law (stretch 4 failures).
- PROGRAM.md:973-976: "Claims: 1 bound (proved); 2 tightness (fold paper); 3 a fold is a map (fold paper); 4 design rule (fold paper); 5 retention plateau = function of worth alone with threshold v* (open); 6 tau_U = tau_m and ablating U folds with map intact (open); 7 map first, separation later, t_u ~ 1/v (open); 8 best degree of folding predicted by kernel theory; does prediction land near it (open). Shared risk for 5-7: optimiser, not objective."
  Claim 5: not supported within families (landmark worth 0.0; X3 -0.132); across worlds value predicts hold 0.854 (non-independent worlds); report rate is a step.
  Claim 6: tau_U = tau_m FAILED (local perturbation e-fold 2.38 against decoder half-lag 14.62, 8 of 8, R:1241-1243); "ablating U folds with map intact" SUPPORTED (0.983 -> 0.501 against random 0.966, position spared, 8 of 8, L44).
  Claim 7: "map first, separation later" holds in C4 (8 of 8) and fails in C2 (separation first, 10 of 10); t_u ~ 1/v gives slope -0.37 to -0.41, not -1.
  Claim 8: not tested in my files.
  Shared risk "optimiser, not objective": L98 removes RMSprop as a necessary cause of mode competition.
- Owner skepticism recorded as a working rule: BIOLOGY_LEDGER.md:343 "The user did not believe the result and asked for another pass. They were right." and :404 "The user still did not trust it." Both passes found real errors (invented mechanism; four false n's).
- Declared predictions written by sessions and kept in the register (not owner text): L1-L8 table RESULTS_AND_IDEAS.md:229-238 (L1 "same fold pattern": fold held, lift failed 17 of 30; L2 replay switches copies: withdrawn; L4 anchoring: gate never passed; L5 entry memory: bar missed; L6 compromise: failed); P-TG at :510-513; SR alignment at :363-367.
```

#### A9. Data inventory of cpu-angad

Source: `~/symm/results/project7/synthesis_20261130/datainv.txt`

```text
DATA INVENTORY OF cpu-angad (agent datainv, 2026-11-30). Read-only. No compute beyond du, find, ls and config parsing.

SCOPE AND METHOD
- Roots: ~/symm/results (a link to /mnt/data/manasvenkatasairavulapalli/symm/results) and /mnt/data/manasvenkatasairavulapalli.
- Sizes: du -h --max-depth=1 and 2, with nice 19 and ionice -c3. No full recursive scan of the gpu mirrors beyond find -name config.json.
- Network counts: every config.json under project7/gpu_mirror_* was parsed. Table: synthesis_20261130/datainv_networks.tsv (3,523 rows, one per network directory: mirror, family, world, hidden, n_steps, k, init, number of ckpt files, seed, path). Scripts: datainv_fam.py, datainv_dup.py in the same folder.
- Ledger section per folder: a word-boundary grep of EXPERIMENT_LEDGER.md (148 headings) for the folder name. Generic folder names (ceiling, gap, dynamics, worth, checks) give false hits; those are marked.
- "Paper uses": version B (project5_symmetry/Report/biorxiv_updated/main.tex, supplementary.tex) cites ledger sections 25, 41, 47, 50, 52, 53, 64, 68, 76, 81, 82, 131, 133, 136-142 and project7_retention/predictions/Y1.json. A folder counts as used if a cited section produced it or the overnight_20261130 code of 136-142 reads it. This is a proxy, not a figure-by-figure trace. The paper itself names no file paths.
- Drawback: the analysis_map.txt (planning_20261129) "In B" column was written against an older version B; the paper now also cites 131, 133 and 136-142.

DISK STATE
- /mnt/data: 2.0 TB, 1.7 TB used (86%), 302 GB free. Root disk: 194 GB, 80% used.
- ~/symm/results: 423 GB. project7: 419 GB, of which the 12 gpu_mirror_* folders hold about 353 GB.
- /mnt/data/manasvenkatasairavulapalli: 529 GB total. symm 459 GB. Other projects, not inventoried: iclr_reviewer_controls 46 GB, home_overflow 13 GB, formal_rl 8.4 GB, rmp_qk_margin_analysis 1.1 GB, schedule_kernel 263 MB, bio 60 MB.

1. TRAINED NETWORKS WITH CHECKPOINTS OVER TRAINING (the main asset)
Location: ~/symm/results/project7/gpu_mirror_{61130084,61647709,61647713,61654242,61654244,61665755,61665756,61665759,61781406,61781410,61781418,61781421}/runs/<family>/...
- 3,523 network directories; 3,509 unique by world, seed and config directory (14 duplicates). 3,472 have 10 or more checkpoints. 108,060 checkpoint files in total.
- Each directory: config.json (world spec, layout, hyperparameters), training_log.json, ckpt_0.pt, log-spaced ckpt_<step>.pt and ckpt_final.pt. A checkpoint is about 3.2 MB (500-unit RNN weights and optimiser). These are weights, not hidden states. Hidden states must be regenerated by a forward pass.
- Common settings: 500 hidden units (M7 also 250 and 1,000), k = 5 (T_horizon also 1 and 20), random-walk policy unless the world name says rodent, 80,000 updates (L4, L4d 320,000; G4 time-scaled up to 1,280,000; T_CL_core 80,000 and 160,000).
- 330 distinct worlds. Original cohort seeds 20-24: about 2,500 networks. Replication cohort A, seeds 25-29 (a few 30-32): 980 networks over 139 worlds (families A1, A2, G1, G4, L4, L4d, L4x, M1, M3, M7, S2, Y1_V0, Y1_V3, Y2, Y3, T_CL_core, T_horizon).
- Ledger: produced by sections 20-38 (registrations of L4, L4d, cohort A, figures 2-6), 32 and 35 for the waves. Section 54 lists 4,498 network directories over all locations (robust_20261124/inventory_ckpt.json).

Family table (networks, worlds, seeds, checkpoints per network; from datainv_networks.tsv):
  Y1 symmetry grid (s1/s2/s4, hex C1-C6 x harmonics)  175 nets, 35 worlds, 5 seeds, 25 ckpts   | USED (Y1.json, 137, 139, 141)
  Y3 senses (wall, floor, odour, vision, self-motion) 95, 19, 5, 25 + loss arms E 48, L 96, s30-31 16, Y3b2 40, GRU control 40 | USED (136-142)
  G1 box/barrier 30 (6 worlds); G3 shapes 30 (6); G5 irregular/tree/loops 105 (21); G6 texture 10 (2) | USED at steps 0 and 80,000 only (82, 136 for G1)
  G4 arena and rooms size x1/x2/x4, plus time-scaled 50 nets (10 worlds), 25 ckpts | PARTLY: 82 read x1 and x2 only, at 2 checkpoints
  L4 (43 worlds, 215 nets, 45 ckpts), L4d (140), L4pilot_value, M1 (90), M3 (40), M7 width 250/500/1,000 (120) | USED in part (50, 52, 68, 133, 136)
  T_CL_core continual learning 260 nets (28 worlds), T_CL_pilot 20 | USED in part (76, 136-140)
  M6 matched worlds 35 (7), T_integrator 40 (2) | USED in part (137, 140)
  A2 compartments/radial/odour 60 (12 worlds), A4 four rooms 20, A3 cue delay 20, A1 morph frequent/rare 10 (45 ckpts) | mostly NOT USED in version B (sections 29-38, 103)
  N1 natural/plain/white/random-cell walls 80 (16 worlds, 45 ckpts), N1b 40 (8) | NOT USED (31, 40, 42-44)
  N2 movement policy 60 (12 worlds), N2b speed-matched walk 15, N2c thigmotaxis 0.8 30 | NOT USED (31, 40, 44; section 40 scored only a half-life)
  N3a 130, N3b 95 (rebuild sets of Y1, Y2, G1, Y3 worlds) | NOT USED directly
  S2 modality x lag (vision, odour, touch; L 8/16/32) 45 nets | NOT USED in B (22-40, 130-132)
  Y2 mirror/rectangle 15, Y4 cue-rate mu sweep 70 (14 worlds), Y5b home corner 15, Y6 linear vs loop track 20 | NOT USED in B (30, 31, 82 lists Y4 and Y6)
  T_colgin single vs double door 40 (4 worlds, 10 seeds, 45 ckpts) | NOT USED (scored in 38: twins_design_20261121/colgin_scores)
  T_horizon k1/k5/k20 18, T_extended_training 6 (320,000 steps, 6 ckpts) | USED in part (64, 115)

Other trained-network stores (directories with .pt files, outside the mirrors):
  f1_20261126 6.8 GB: 95 dirs, 2,215 .pt. Forage barrier and wall-change networks. Sections 86, 89, 104, 107, 113, 116, 117. NOT USED.
  t1_20261126 2.8 GB: 36 dirs, 888 .pt. Section 100 (Levenstein-style tests). NOT USED.
  horizon_cause_20261128 2.3 GB: 66 dirs, 736 .pt. Sections 115, 116, 122. NOT USED.
  input_gain_20261128 1.6 GB: 47 dirs, 507 .pt. Section 122. Was in an older B (main 524-531); current citations do not name 122.
  withdrawal_20261125 2.5 GB: 28 dirs, 604 .pt. Sections 76, 79, 80. USED (76).
  horizon_rooms_20261125 1.5 GB: 21 dirs, 453 .pt. Sections 64, 65, 112, 115. USED (64).
  masked_leaky_20261129 751 MB: 24 dirs, 238 .pt. Section 129. NOT USED.
  seqarena_probe_20261129 2.6 GB: 53 dirs, 840 .pt. Sections 130, 133. USED in part (133).
  overnight_20261130 7.0 GB: 87 dirs, 1,531 .pt (Vast section 140 heads, reservoirs). USED (136-142).
  X0.1_20261119 7.6 MB of results but 738 .pt in 93 dirs (small smoke networks). Sections 22-24. NOT USED.
  coverage_20261124 6.8 GB (180 dirs, 260 .pt), use_geometry_20261125 4.3 GB (44 dirs, 233 .pt), robust_20261124 6.3 GB (94 dirs), weights_20261121 1.4 GB (48 dirs): derived and spliced copies for analyses.
  Original symmetry-paper networks: /mnt/data/.../symm/data/fold_checkpoints/hd_invariance (172 MB, s1, s2, s4; sections 27, 47, 51, 55, 60; USED via 47) and symm/_cold_archive_20261019 (6.1 GB of tar.zst: symmetry sweep rounds 3-6, runs_l40s). The archive is NOT USED by version B.
  map_dynamics (results 3.5 GB; /mnt/data symm/map_dynamics 1.1 GB): 105 dirs, about 700 .pt, October 2026 predictive-map program (ledger 3). NOT USED.

2. HIDDEN-STATE AND DERIVED DUMPS
No folder stores raw full-length hidden-state trajectories for the cohorts. The stored forms are pose-averaged codes and per-row measurements:
  geometry_20261120 369 MB: per-network pose codes (means 400 x 500 float32) for G3 worlds. Sections 31, 32, 36, 54. NOT USED in B.
  use_geometry_20261125 4.3 GB: manifold stores (pose x 500 float32 at early and late times, A and B paths). Sections 73-101. NOT USED (84 and 97 are instrument failures).
  seqarena_* (pilot 265 MB, full 1.6 GB, yoked 1.1 GB, matched 315 MB, statecond 396 MB, probe 2.6 GB): per-cell mean states (cells x 500, cells x 4 headings x 500) during acquisition. Sections 123-135. NOT USED.
  robust_20261124 6.3 GB: EM (4.4 GB) emergence atlas, 85 networks x 21 checkpoints (sections 45, 54, 58); K (1.2 GB); RH (371 MB, room-held banks, sections 46, 50). USED (47, 50, 52; 136 reads the section 54 set).
  manifold_20261123 3.3 GB: belief-mode projections (section 39). NOT USED.
  coverage_20261124 6.8 GB: per-world distance-to-prediction arrays (about 800,000 pairs x k0, k1, k5) and parts F, G, H, M, P, Q. Sections 40, 41, 43, 108. USED (41).
  interp_umap_20261124 707 MB: G (distinct share), I (recurrent weight census, 3,931 of 3,992 networks), U (UMAP). Sections 49, 55, 57, 60. USED in part (55 shares; 57 and 60 NOT USED).
  session_20261124 2.2 GB: 11,345 npz; a session scratch mirror (tables, panels) from section 71. Mostly copies.
  hindsight_full_20261128 138 MB: 10,078 small curve npz. Sections 119, 120. NOT USED (119 was in an older B).
  census_20261129 57 MB: per-row prediction logits and margins. Sections 127, 128, 133. USED via 133.
  within_20261129 143 MB, landscape_20261129 46 MB, gradient_reach_20261129 39 MB, inside_map_20261129 9.3 MB: sections 130-133. USED via 131 and 133.
  L4_scoring_seeds20-24 66 MB and cohortA_fig3 55 MB: about 3,300 scored-path json each (figure 3 L4 verdicts; sections 34-38). NOT USED in B.
  cohortA_fig5 827 MB, g5_auc 903 MB, geometry_G3_originals (220 MB, step-0 copy 220 MB): figure 5 geometry scoring (section 38). NOT USED in B.
  audit_20261121 1.2 GB, L4_diagnostics 1.9 GB, L5 1.6 GB, part4 2.5 GB, cue_revision 3.5 GB (sections 67-79), phase0 312 MB (ledger 0, 4, 9): NOT USED in B.

3. SCORED TABLES (small, the evidence files of record)
  overnight_20261130/{mltheory, baselines, gates_rats, compneuro, vast, reservoir, verify, atlas}: sections 136-142. USED.
  causal_rooms_20261120 (section 30, M5_paper_numbers.csv), part1_20261120 (31, 33), twins_20261120 (30, 33), senses_fig4_* (31, 38), fig6_* (33-38), oracle_tables_20261118 (19), side_retention_20261118_r2 (19), derived_20261119 (21), L3_20261119 (22-28; 25 cited), sweeps_20261119 (20), competitors_20261121 (38, 139; CSCG), T_CL_core_scoring (38, 65, 66), usable_value_20261126 (103, 106, 107), pressure_duvelle_20261129 (131, 132; USED), regions_20261122 (38).
  Older project-one results at ~/symm/results top level (round3-6, stage2, checks, cosyne_pilot_v1, bisim, teleport, reconcile; about 0.9 GB, October 3-6 2026): ledger section 2 (symmetry study summary). checks/spectral 567 MB, round6_review 74 MB, cosyne_pilot_v1 110 MB. Not cited by section number in version B.

4. ANIMAL RECORDINGS
  Harland et al. 2017 (hdl 11667/99, CC BY 4.0): /mnt/data/.../symm_cosyne/harland2017, 1.4 GB raw, 692 MB extracted in 12 folders (G5401 ... G5414, some in two parts), out/ 16 MB (cells.csv, tests.csv). Sections 6, 35, 41, 138, 140, 142. USED (R5: partner fields, rat holding).
  Duvelle et al. 2021 four-room CA1 (EBRAINS): pressure_duvelle_20261129/instance/out, 95 MB; 151 session npz (t2x) from 5 rats (r35 45, r37 25, r38 30, r39 25, r44 25). Sections 131, 132. USED (131).
  DANDI 000447 version 0.250724.2224 (CC BY 4.0): /mnt/data/.../symm/data/dandi_000447, 20 GB. 4 NWB files (AM2, JS17, JS21, JS34; ZT2 not downloaded) and processed npz for 5 subjects (units with CA1 and PFC labels, position, W-track epochs and trials). Sections 21, 38. NOT USED. Section 38 result (exploratory, regions_20261122/controlled/verdict.json): no memory-held CA1 or PFC distinction beyond measured behaviour; repetition not established (2 of 5 rats each); outer-centre repetition at least outer-outer in 27 of 30 pairs, so not mirror-specific.
  Qiu et al. 2021 natural-scene image crops (Zenodo 4812404): symm/data/qiu2021, 141 MB. A visual input source for the N1 natural walls (sections 29, 31). Not an animal recording.
  lee2025: symm/data/lee2025/src, 25 MB; code only (georepca1). Section 31.

5. VALUABLE ASSETS THAT VERSION B DOES NOT USE, AND CHEAP CPU QUESTIONS
Ranked by value to R1-R5 per unit of CPU. Each question needs a registration before scoring (RULES 1) and an instrument with a passed known answer. Instruments that FAILED known answers must not be used: Isomap, TwoNN, betti-1, the Gardner pipeline, the magnification coefficient (138); section 82 wallside and junction unit detectors. Instruments with passed planted checks in 82: place/heading variance shares, template decoding, corner and dead-end units.

A. Intermediate checkpoints of the section 82 census worlds, and the cohort A replicas (seeds 25-29).
   Asset: about 180 census networks (G1, G3, G4 x1/x2, G5, G6; seeds 20-24) with 25 checkpoints each; section 82 read only ckpt_0 and ckpt_80000. Cohort A adds 980 fresh-seed networks of the same code (G1 30, G4 50, Y1 about 175, Y3 95, A2 60, M7, L4 and others), mostly unscored.
   Question 1 (R2): along the 25 checkpoints, when do the place-variance share, the heading share and corner/dead-end specialisation reach half their change? This replaces the failed step-0 claim with a measured time course. Peak per network: 300 paths x 200 steps x 500 units x 4 B = 120 MB per checkpoint; one network in memory at a time.
   Question 2 (confirmation): rerun the section 82 measures that passed planted checks, unchanged, on cohort A G1 and G4 networks. These seeds were not used to write the rule, so the test can be CONFIRMATORY. Order of cost: 2 checkpoints x 80 networks.
B. Arena-size sweep G4 (x1, x2, x4, and time-scaled training at equal updates per cell), 50 networks plus 50 cohort A replicas, 25 checkpoints.
   Section 82 excluded x4 and the time-scaled arms. Question: do field size and fields per unit scale with arena size, and is the effect set by size or by updates per cell (time-scaled arm)? Animal comparison: rodent CA1 fields expand and multiply in larger arenas (for example Fenton et al. 2008, J Neurosci; verify the primary source before use). Baseline: untrained step 0 and the input-only baselines of 137.
C. Movement-policy sweep N2, N2b, N2c: 105 networks over 3 worlds (arena, translated rooms, compartments); random walk, rodent, speed-matched walk, thigmotaxis 0.8, no home, no wall; 25 checkpoints.
   Section 40 scored only a memory half-life (rodent minus random walk -3.48 steps [-4.13, -2.83]). Question: does the policy change the learned geometry beyond its occupancy? Measure place-variance share and template decoding error by wall distance, with occupancy matched by resampling. Strongest alternative: the effect is input statistics only; test with the 137 input-only baseline under the same policy paths.
D. Barrier and wall-change networks, f1_20261126: 95 directories, 2,215 checkpoints, 6.8 GB.
   Sections 104 (5 of 10 against a bar of 8), 107 (FAIL), 113, 116 (FAIL) and 117 (PASS, 0.983 [0.954, 0.999] faster relearning) scored field births and relearning. None is in version B. Question: after a wall change, is the change of the map local to the barrier? Measure per-unit rate-map correlation before and after, as a function of graph distance to the barrier, against a shuffled-distance null and step 0. Animal comparison: local remapping near new barriers and detours (Alvernhe et al. 2011, verify). It is a cheap test of R1, because the quotient predicts change only where the input histories change.
E. DANDI 000447 CA1 and PFC on a W-track: 5 subjects processed, 20 GB raw.
   Section 38 returned a behaviour-controlled null. Question for R5: a second animal dataset for repetition. Compute the partner-field correlation between the two outer arms against a shuffle, as for Harland (0.307 against 0.090, 9 rats). Section 38 already found repetition in only 2 of 5 rats each and found it not mirror-specific, so the expected yield is a documented null. Cost: minutes; the processed npz files are on disk.
Other unused stores, lower value per cost: S2 modality x lag (45 networks; vision, odour, touch); Y4 cue-rate sweep (70); Y6 linear vs loop track (20; place-direction coding on tracks); A1 morph frequent/rare (10; gradual or abrupt remapping, Wills et al. 2005 and Leutgeb et al. 2005); T_colgin (40, scored in 38); N1/N1b wall textures (120); the seqarena acquisition maps (123-135, a policy and development question that section 134 does not name); the 6.1 GB cold archive of the original symmetry sweep.

6. DRAWBACKS OF THIS INVENTORY
- Checkpoint counts come from file listings, not from loading. No checkpoint was opened, so corruption was not checked.
- "Used by the paper" is inferred from cited ledger sections and from paths read by overnight code. A figure-level trace was not made.
- The folder-to-section map is a name grep. Some folders are named in no section (for example P2_20261120, M3_labels_20261120, L4x_counts_20261120, battery_20261120, fold_replay_audit_20261120, rate_remap_20261122, smoke_* folders, cohort_fig246_*, part1_originals_Y4Y5bY6_20261123, geometry_G3_originals_step0_20261123, pathsets). Their section was not recorded.
- The world and family counts are for gpu_mirror directories only. Section 54 counts 4,498 directories over all locations.
- The DANDI ZT2 raw file is absent (held for size, section 21); its processed npz is present.
```

#### A10. Git history by phase

Source: `~/symm/results/project7/synthesis_20261130/githistory.txt`

```text
GITHISTORY READER REPORT (id githistory, 2026-11-30). Read-only. No repo edit, no ledger append, no compute beyond small CSV reads.

SOURCE AND METHOD
- Repo: ~/Desktop/Research_Work/NeuroAI/Symmetry_Cognitive_Maps, git log --all (2,927 commits incl. remote refs).
- 2,669 of the commits are T3 Code auto-checkpoints ("t3 checkpoint ref=..."). Their bodies hold no text (only a T3-Head-Moved-At line). The work from 6 Oct to 30 Nov is therefore mostly visible only as file additions, not as commit messages.
- 258 commits carry a human-readable subject and body. I read all 258 in full (2,126 lines, scratch copy real.txt). I read the full raw log (11,291 lines) for the pre-October part.
- For checkpoint-only periods I listed the first-add date of every path across all refs (28,646 paths) and opened the result and design documents they added. I used the ledger summary (sections 1-16, 134, 136-142) only to cross-reference outcomes; other readers own the ledger.
- Numbers marked [recomputed] I recounted from the stored CSV with my own code today. Numbers marked [commit] or [ledger] are copied from the commit body or ledger line named, not recomputed.
- The owner mentioned a few-shot learning project. I found no few-shot project in any branch: the only match for "few-shot" is a literature-check note. The early side projects are project3_generalization, project4_topology_before_geometry and reasoning_geometry (below).

========================================================================
PART 1. PHASES OF THE PROGRAM
========================================================================

PHASE 0. 31 May 2024. Inherited code.
- 5 commits by Dan Levenstein: "copy from lab notebook repo". The predictive RNN code base of Levenstein et al. 2024 (thetaRNN, predictiveNet, FigureScripts for Fig 1-4 and S2-S21, replay and decoding analyses).
- Became: the legacy model every later project pins (map_dynamics/legacy_reference, project7 bridge).

PHASE 1. 1-12 April 2026. Replication and two side projects. Engineering only.
- Question: replicate Levenstein Fig 1, then (project3_generalization, 7 Apr) cross-environment transfer of a cognitive map with a hippocampal predictive module plus a cortical prior module, curricula, 3D arenas, a RatInABox visual RNN; and (project4_topology_before_geometry, 12 Apr) whether topology converges before metric geometry, in aliasing-controlled MiniGrid environments (annulus radius sweep, figure-8, hairpin, reconfigurable arenas).
- Built: packages, configs, aliasing verification scripts and 30 aliasing-diagnostic connectivity plots; smoke-test logs only. project4 README (5f8d63ce): "the full 8e4-trial replication run has not been completed".
- Results: none committed. No trained comparison exists in git.
- Became: abandoned. Both were deleted from the repo on 11 Jul (ae5cf22a, "drop unrelated projects"). The topology-before-geometry question resurfaced in the symmetry paper as the TDA null (Jul) and in map_dynamics topology arenas (Oct 18).

PHASE 2. 15 April - 14 May 2026. Symmetry sweep v1 and the gen_stud branch.
- Question (cbbe1e0c): does environmental symmetry (C1 L-shape, C2, C4 squares, landmark density, view size) shape the predictive map? Planned 26 conditions x 9 seeds with metrics SCI, delta TG, manifold ID, sRSA, RA (isotypic power).
- 16 Apr (bfa0c1d2): arenas recoded "after realizing random information distribution wouldn't work due to loss function". 16-22 Apr: many fixes for batching bugs that caused "attractor collapse".
- 6 May: report r.tex; reasoning_geometry package (pRNN-style geometry metrics on LLM hidden states for ProntoQA and HaluEval, Coconut model). No reasoning_geometry result is committed; deleted 11 Jul.
- 10-12 May (gen_stud branch, merged code-only 2 Oct, 50da2f39): run_epsilon_sweep.py (observation corruption epsilon 0-1.0, 7 levels, 3 seeds, 6 checkpoints, "phase transition analysis"), RunPod runner, SpeedHD head-direction ablation, analysis parts B-H.
- Results [recomputed from origin/gen_stud:results/tables/statistical_tests.csv]: S1/S2/S4 had 3/3/5 seeds. RA 0.217 (S4) vs 0.097 (S1); spatial sRSA 0.706 (S4) vs 0.830 (S1). Smallest p = 0.036 (Mann-Whitney floor at 3 vs 5). No comparison survives the Bonferroni alpha 0.00185.
- The branch's own audit (paper_statistics_updates.txt) found most report numbers did not reproduce, for example DecodeErr reported 0.524, recomputed 0.000332; S4 SCI 0.889 reported, 0.806 recomputed. HD ablation table: "pending".
- Epsilon sweep: no output in git (results/ dirs on gen_stud hold symmetry_sweep and ablation only) and none on cpu-angad (find over ~/symm and /mnt/data, depth 4). It was not run to completion, or its outputs were lost.
- Became: superseded by the July HD-encoding design. The RA instrument was later found to use one noisy visit per cell (c9190071, 20 Nov: rate_maps kept only the last visit; RA 0.294 vs 0.876 on a planted C4 code).

PHASE 3. 10-15 July 2026. The symmetry paper core (the strongest single stretch in git).
- Question: does a predictive RNN map the arena X or the quotient X/G, and what decides it? Manipulation: four head-direction encodings (full, parity/"flip", axis, const) crossed with C1/C2/C4 arenas.
- Built (d9ed47b3 and ~45 commits): vmap ensemble trainer, orbit-phase decoding, horizon sweep k = 0..5, compartment mazes (2-room and 4-room Spiers layouts), learned and noisy compass, replay and sequenceness, isometry test, BVC fits, cell properties, lesion dose, Hockeimer CA1 reanalysis, city-block maze, diffusion maps, dynamics probe.
- Main results: see stretches A, B, D below.
- Process events worth knowing: 10 Jul TDA betti estimator could not return b1 = 0 (5ed94a1d), so the topology-before-geometry sweep was uninterpretable; 14 Jul data catalogue (a3d8d8f9) found perm-null n = 1, phase_nonlinear.csv with no script, Hockeimer raw data and trajectory corpus gone, 8.8 GB of networks on one exFAT drive; 14 Jul three fabricated citations caught and excluded (d720a252).
- Became: the eLife/bioRxiv symmetry paper (folded in fully).

PHASE 4. 1-6 October 2026. Paper rewrites v5-v8, program rounds 1-6, Cosyne abstract.
- Paper: "learnability" section (goal transfer, TD value, interference, kernel theory), C2/C4 residual shown to be a decoder leak ("fold is exact", ab79504d), replay and Spiers rate-remapping claims withdrawn (c8eeaafe), paired-goal navigation prediction failed.
- Program rounds 1-6 (911bb008 to 170eb238): the room-retention ("over-folding") line, stretch C.
- Cosyne 2027 abstract (80308c72, d89dfd73): 29 of 29, then 32 of 32 printed numbers verified by verify_numbers.py. Landmark pilot failed (retention at floor over a 4.2x worth range, n = 12).
- Became: rounds 2-6 seeded project7_retention; the learnability section left the current paper scope.

PHASE 5. 10-19 October 2026. Many branches in parallel.
- project6_rearing scaffold (10 Oct); moved to the sibling repo rearing-predictive-maps.
- project7_retention phase 0 (12 Oct): what the path statistics alone do to the retention measure; 193 jobs, half-life shifts -2.08 to +8.92 steps from paths alone [ledger row 63]. A measurement caution for every later retention number.
- map_dynamics (15-19 Oct, ~60 protocols, AWS launches before the AWS ban): legacy pipeline, cue-delay PPO, perception/rearing policy, objective comparison, predictive expansion P1-P8, cue relocation, multisensory symmetry campaign (219 runs), X0-X5 full program (549 jobs, "all transfer curves at chance"), torus anchoring v1 (residual 0.278 cycles vs 0.289 random: F) and v2 (196 of 360 jobs, full-disk failure), fidelity v4 (undertrained, F) and v4b (held-out 0.00079 vs current-view bound 0.00496, n = 3: S), map emergence v4 (authorized, no result recorded). Ledger rows 36-62: most F or P. Instruments built here that later served: place_criteria.py (planted-field recovery 1.00 at sides 12/18/24, false positives 0.03/0/0; fixed 0.3-bit cutoff recovers 1.00/0.57/0.10), emergence.py (persistent cohomology with smooth-field null; a time-shift null passed spurious loops).
- Cosyne field-level rewrite (17-18 Oct, fd5247c3, c234a65e): field classifier and the Harland partner-field reanalysis (stretch B), approximate symmetry (quarter-turn fields in the half-turn arena).
- Became: map_dynamics was largely closed as failed or unidentifiable; field-level work became R5.

PHASE 6. 31 October - 4 November 2026. Reanalysis and small local pilots.
- Ledger 10-16: integrated reanalysis plates, an exact illustration that perfect sensory prediction need not retain a reward-relevant cue, a 54-model MLX GRU local-world pilot (GRU wins prediction 27/27 pairs; navigation not; texture-aliased GRU 56.25% vs 75% current-input control), and a 36-instance initialization study (2 of 36 pass sRSA > 0.6 at update 600). Exploratory; small networks; not carried forward.

PHASE 7. 17-30 November 2026. project7: economics of maps, then the representation-geometry scope.
- POMDP worlds and exact oracle (17 Nov), master spec (19 Nov), L4/L4d registrations, amendments 1-7, X0.1 reproduction of the July results (R6-R9 pass, R1 15/16, R2 and R3 fail [ledger row 67]), geometry G1-G7, Y1 fold worlds, cohort A, ~100 ledger sections 22-142 written in 11 days (only 5 human-message commits; the rest are checkpoints).
- 30 Nov scope decision (ledger 134): paper = R1-R5 representation geometry; room-loss mechanism (127-133) moved out; gradient-reach account falsified (133).
- Overnight tests 136-142 (brief): R2 step-0 and R3 fail, R4 not room-specific, R1 undecided against a wide untrained reservoir (141: 8,000-unit LESN reaches the trained parity separation on paths 200-319, falls 0.013 short of the bar on fresh paths 320-399).

========================================================================
PART 2. RANKED STRETCHES (strongest first)
========================================================================

------------------------------------------------------------------------
STRETCH A. The matched compass pair: an input channel that carries the same information but different equivariance decides whether the map folds.
Dates 10-15 Jul 2026 (commits 2e722abe, 66e7fe73, b860e7bc, 8dacfa82, 3a584b6f, b95ed34e, 500248b9); re-scored Oct 4 (ab79504d, phase_block_fresh); reproduced Nov 19 (X0.1 R1, ledger 22); tested again ledger 137, 139, 141.
- Question. A predictive RNN gets a one-bit compass. "axis" is invariant under the half-turn; "parity/flip" breaks it. Both carry one bit about current heading. Does the code represent X or X/C2? Neuroscience: explains repeated place fields in symmetric compartments by what the self-motion signal cannot break, and gives a lesion prediction. ML: a clean case where an objective plus an input symmetry fixes the learned representation's quotient, with the information content held fixed.
- Key results.
  - [recomputed, Report/data/phase_block_fresh.csv, held-out trajectories, block decoder] C2 arena: axis 0.500 (range 0.496-0.510) vs parity 0.952 (0.947-0.958), n = 10 networks each; chance 0.5; full 0.967. C4: axis 0.505, const 0.504, parity 0.916, full 0.970, n = 8. C1 (no symmetry, null arm): axis 0.964, parity 0.962, n = 10.
  - [recomputed, phase_full_n10.csv, older non-block decoder] C2 axis 0.552 vs parity 0.957; the 0.05 residual was later shown to be a decoder leak [commit ab79504d].
  - [commit 2e722abe] axis vs parity in C2 complete separation, U = 0, exact p = 1.1e-5 (n 10 vs 10).
  - Horizon [commit 83541fba]: at k = 0 (reconstruct current view) all four encodings sit at chance, axis vs parity p = 0.59; at k = 1 the dissociation appears (p = 0.002). Ledger 136 amendment 1 later found W_out reconstructs the current view, not the next one, in project7 networks; whether this affects the July horizon reading is not checked by me.
  - Learned compass [commit 66e7fe73]: angular-velocity input only; C1 0.969, C2 0.531, C4 0.525 (n not stated in commit; ledger row 4: n = 10).
  - Noisy compass [commit b860e7bc]: 30% of steps rotated by 90 deg; axis 0.556 vs parity 0.922, U = 0, p = 0.0022, n = 6.
  - BVC control [commit 8dacfa82]: axis and parity have similar BVC-like fractions in C2 (29.2% vs 22.1%) yet fold oppositely; BVC fraction collapses without a compass (41.6% to 14.0% in C1).
  - Isometry to X vs X/G [commit 2b3d3dfe claims 110 of 112]. [recomputed, isometry_quotient.csv, argmin of Kruskal stress over X, X/C2, X/C4] 103 of 112 networks match the encoding's predicted space; the 9 misses are s4/axis (8, prefer X/C4) and s4/parity (1). The July commit flagged s4/axis as marginal. The 110 figure is not reproduced by a plain argmin.
- Registered or exploratory. July: exploratory with fixed design, not pre-registered. Nov 19 X0.1 R1 reproduction was registered (X0.1_R1_quotient_law.json; 15 of 16 passed [ledger 67]).
- Controls. C1 null arena (passes: axis 0.964). Full and const bounds. Sham group for isometry (s2/axis prefers true C2 over sham by 0.343 [commit 500248b9]). Held-out trajectories. Nonlinear decoders (kNN/MLP) for the folded code (phase_nonlinear.csv has no generating script [a3d8d8f9]). Ledger 137 K1: axis and const at most 0.528 across 120 decoder values (pass).
- Known-answer status. Block orbit-phase decoder: K1, K5 pass (ledger 137). Isometry (Kruskal stress on kNN geodesics): no global-geometry instrument passed ledger 138 (geo30 failed only the patch-shuffled negative, 0.216 vs 0.2). Isomap robustness (manifold_robustness.py, fundamental_domain_isomap.py, 13 Jul): Isomap FAILED its known answer (ledger 105). TDA b1 null: betti-1 FAILED its known answer.
- Later sections. Ledger 137: parity separation trained 0.968 vs best input-driven LEAK 0.827 at 500 units (SURVIVES vs input-driven). Ledger 141: wide untrained LESN reaches 0.961 at N 8,000 on paths 200-319 (kill), 0.944 vs bar 0.947 on fresh paths 320-399 (not confirmed); PCA-500 of the reservoir 0.948 vs bar 0.950. So the parity separation is reachable from input history plus a wide random filter to within about 0.01; what remains is width efficiency. Ledger 139/141 test 3: LESN does not hold the quotient under the centroid rule (4 of 9 worlds) but does under the best-decoder rule (7 of 9). R1 = undecided.
- Untouched by the failed instruments: the axis fold itself (axis at chance in C2 and C4, decoder passes K1), the C1 null, the noisy and learned compass, the k = 0 vs k = 1 contrast, the BVC contrast.
- Touched: the isometry "positive form" (no validated global-geometry instrument; 110 vs 103 count); Isomap/t-SNE robustness; the parity-separation claim "prediction learns it" (now width-efficiency only).
- Figure. Panels: (a) design, 4 encodings x 3 arenas; (b) disambiguation accuracy per network, block decoder, chance lines 1/|G| (phase_block_fresh.csv); (c) k = 0..5 horizon (phase_horizon_k0/k1/k3.csv); (d) learned and noisy compass (phase_learned_c2.csv, phase_noisy.csv); (e) parity separation vs untrained reservoir width (overnight_20261130/reservoir/wide/wide_curve.csv, a3/t1.csv).
- Cheap analysis. Recount isometry with the 9 s4 misses shown, and score s4/axis against the C2 vs C4 prediction with the sham; or drop the isometry claim to the C2 arena only. Also: block-decoder k = 0 vs k = 1 recount on phase_horizon_k0/k1 to confirm the horizon contrast under the leak-free decoder.

------------------------------------------------------------------------
STRETCH B. Identical compartments: translation vs rotation, the head-direction lesion, and rat partner fields.
Dates 10-14 Jul 2026 (0cdb7af6, 7dd09e01, 7b1895a9, 4fbf2565, faaf439d), 17-18 Oct 2026 (fd5247c3, c234a65e), ledger 2.15, R5 of ledger 134, ledger 138 and 142.
- Question. When two or four rooms look identical, place fields repeat in parallel (translated) layouts and remap in radial (rotated) layouts (Spiers 2015, Grieves 2016, Fuhs 2005). Does a predictive learner reproduce this asymmetry, and does it predict the Harland 2017 lesion interaction? Neuroscience: a single principle reconciles Harland (repetition after HD lesion) with Calton 2003 (no field change in a cue-card cylinder). ML: what an equivariant input channel can and cannot disambiguate.
- Key results.
  - [recomputed, Report/data/compartments.csv] Translation: repetition median 0.997, room decoding (unseen cells) 0.508, n = 8. Rotation: repetition -0.112, room decoding 0.991, n = 8. Chance 0.5.
  - [recomputed, compartments4.csv] Four translated rooms, seed 0: room decoding 0.260 (chance 0.25), repetition 0.994; commit 7dd09e01 gives gen 0.262, kNN 0.268, within-room R2 0.96, n = 8 (the CSV holds 8 rows).
  - [commit 7b1895a9] In-silico Harland 2x2 with a silenced compass: translation arm repetition 0.996 to 0.993; rotation arm -0.201 to +0.267. Silence (zeroed heading) used, since a randomized compass kills the map (within-room R2 -0.93).
  - [commit b95ed34e] Information vs equivariance under silencing, n = 6: phase C1 0.986 to 0.862, C2 0.982 to 0.566, C4 0.985 to 0.567 (t = 70.2, p = 3e-19); ev_orbit falls 37.6/30.9/38.1%, not matched (F = 10.78, p = 0.002) but not ordered by symmetry. The commit retracts the n = 2 "matched degradation" claim.
  - [ledger 2.15, RESULTS_AND_IDEAS.md:478-481] Field level: extra fields at the twin 0.844 (0.826-0.897), 8 networks, placement shuffle 0.266. Rats (Harland data): parallel layout 0.307 vs cell shuffle 0.090, 711 tests, 9 rats; radial 0.176 vs 0.097, 529 tests, 7 rats. Ledger 142 recount: Harland gate 0.307 MATCH.
  - [ledger 2.3] Downstream cost: within-room value loss 0.0231 (translation) vs 0.0023 (rotation), p = 0.0086, 8/8; HD lesion interaction p = 0.0002.
- Registered or exploratory. July and October work exploratory; the field classifier validated on 98/98 synthetic checks. Ledger 138 R5 recounts registered (rule before data).
- Controls. Rotation arm as positive remapping control; C1-like cue-card world (Calton) as null; silence vs randomize lesion; placement and cell shuffles; masking control for interference (0.0231 to 0.0026, 8/8).
- Known-answer status. Field classifier: 98/98 synthetic checks. Ledger 138 C4 matched estimator (same rat pipeline applied to networks): harness gate FAILED (independent plant inside its cell-shuffle interval in 7 of 16 runs), so the model-side matched number is not read. The rat-side number stands (recount MATCH).
- Later sections. Ledger 134 R5: rats match the networks on repetition but not on holding compartment identity (ledger 41 H, 131). Spiers rate remapping not reproduced (Jul 13 177c30c9; Oct 4 c8eeaafe). Hockeimer CA1 r = 0.23 (Jul 11) was later restated as reproduced by cell-level tuning, not unique to a fold (a9f10b6d), and its raw data are gone. Harland per-animal vs Calton per-cell statistics are not commensurable (faaf439d).
- Untouched: translation vs rotation asymmetry, 4-room fold, silenced-lesion interaction, rat partner fields 0.307 vs 0.090.
- Touched: any model-vs-rat number computed with the same matched estimator (gate failed); the information/equivariance split relies on ev_orbit, which has no recorded planted test.
- Figure. (a) 2-room and 4-room layouts; (b) repetition and room decoding per network, translation vs rotation (compartments.csv, compartments4.csv); (c) silence lesion 2x2 (lesion_compartments_silence.csv); (d) phase vs ev_orbit under silence by arena (lesion_dose.csv); (e) rat partner fields vs shuffle per rat (rat_table.csv in overnight gates_rats).
- Cheap analysis. Replace the cell shuffle in the C4 matched estimator by a circular time-shift null within each network's own occupancy (the gate showed the cell shuffle is biased on network occupancy), then rerun the gate on stored rooms_translation networks.

------------------------------------------------------------------------
STRETCH C. How long the network keeps a room it could know: over-folding and the size of the predictive payoff.
Dates 4-6 Oct 2026 (program rounds 1-6, commits 911bb008 to 170eb238, 4520ad7a), ledger 2.8-2.14; continued as project7 (phase 0 Oct 12, L4 Nov 19 onward, room-loss sections 65-133).
- Question. In two identical rooms joined by a corridor, an ideal observer knows the room on part of the room steps and never forgets it. Does the predictive network keep it, and if not, why? Neuroscience: animals' fields repeat even when the room is knowable from the path. ML: long-range credit assignment (Bengio 1994) vs the size of the loss payoff.
- Key results [ledger 1 rows 20-27 and program/round6_review/RESULTS_20261006.md; not recomputed].
  - Room decoding falls halfway to chance 14.6 steps after the rooms last differ in the input; 160 of 160 single fixed points (round 2).
  - Truncation control: 14.99 vs 14.84, p = 0.69, n = 6 (null: training window is not the cause).
  - Room-report objective: 0.990 vs 0.021, 6/6 pairs, p = 0.031.
  - Round 5 report-rate sweep, 6 networks per arm, median retention: p = 0 0.009; p = 0.008 0.668; p = 0.04 0.970; p = 0.2 1.000; p = 1 0.954. Declared P1-P3 FAILED (saturation by p = 0.04).
  - Payoff: report at p = 0.008 pays 337.5 times the predictive payoff per knowable step (p_eq = 2.37e-5). A loss-payoff argument, not a measured gradient.
  - Door effect: declared D1 failed (0.0195 vs bar 0.02); exploratory door advantage at matched lag 0.210, 8/8; confirmation on 12 held-out networks 0.213, 12/12, p = 0.00049 (registered, 170eb238). One retraction recorded (unmatched table).
  - Round 4: decorrelated heading plus identifying cue 38/120 vs 0/120, p = 0.031, n = 6. Round 3 decorrelated heading was confounded and is labelled so.
- Registered or exploratory. Declared predictions files committed before data for rounds 2-6 and door confirmation (e.g. PREDICTIONS_k2_door_20261006.md, 06644624). Failures kept.
- Controls. Memoryless code baseline; matched lag, moves and displacement; realized-d5 negative control (null as required); untrained step-0 networks (door contrast 0.020-0.061); independent L5 seeds.
- Known-answer status. Door analysis validated with planted door-keeper (0.491) and d5-only (0.511) codes. Twin distance S(lag) failed validation twice and is parked (ledger 2.15). Phase 0 (ledger 63): paths alone shift the half-life by -2.08 to +8.92 steps, so half-life comparisons across path sets need the path control.
- Later sections. Ledger 133 falsified the gradient-reach account of the loss. Ledger 134 moves the loss mechanism to a later paper; the loss itself stays a result. Ledger 140 (R4): a held random bit also gives a rigid translation, so the rigid-translation geometry of the held room is not specific to the room report.
- Untouched by the failed instruments: retention curves, report-rate sweep, payoff arithmetic, door confirmation.
- Touched: R4 rigid-translation geometry (not room-specific); the mechanism (falsified account).
- Figure. (a) two-room world and ideal-observer knowledge; (b) room decoding vs lag with half-life (stage2_retention_networks.csv); (c) retention vs report rate, prediction-only at floor (cosyne2027/data/round5_eval); (d) payoff ratio; (e) door vs far at matched lag over training checkpoints (round6_review/data/k2_big/moves).
- Cheap analysis. Re-express the round 5 retention against the phase-0 path control (same paths, untrained and memoryless codes) to show the 0.009 vs 0.668 gap is not a path artefact.

------------------------------------------------------------------------
STRETCH D. What the fold makes learnable downstream, with a fit-free kernel theory. Not in the current paper scope.
Dates 4 Oct 2026 (ab79504d learnability section; ledger 2.3-2.5).
- Question. Given the frozen folded code, what can a downstream learner (TD value, goal transfer) learn, and can a kernel theory predict its learning curves without fitting? Neuroscience: a prediction for room-specific reward learning under repetition. ML: representation-to-sample-efficiency link via kernel eigenspectra.
- Key results [ledger 2.3-2.5, not recomputed]. Room-specific value: rotation reaches criterion in 3.5 episodes on 8/8 networks; translation 0/8 (cross AUC 0.499). Kernel theory: 591 of 592 fits beat 20 eigenvalue shuffles, mean log10 error 0.117 vs 1.45 for shuffles; fixed-point prediction 0.999 vs measured 1.001 (translation), -0.125 vs -0.092 (rotation). Imposed fold gives sample-efficiency gain 1.39-1.70 (C2), 2.18 (C4); declared "folding speeds invariant learning" FAILED for const (0.219).
- Training dynamics: separation 0.106 to 0.011 over steps 0-250, then 0.015 to 0.398 over steps 1,000-8,000; order of emergence differs between C2 (10/10) and C4 (8/8).
- Controls. Shuffled eigenvalues; masking control; HD lesion.
- Known-answer status: not recorded for the kernel fit beyond the shuffle null.
- Later sections: not tested by 136-142. Not used by the R1-R5 paper.
- Figure: kernel-predicted vs measured learning curves (kernel_learning_curves_s2.csv, kernel_theory_fits.csv); value leak per network (goal_transfer.csv).
- Cheap analysis: none needed for validity; a planted-kernel known answer (a synthetic code with a chosen spectrum) would give the theory an instrument check.

------------------------------------------------------------------------
STRETCH E. Map fidelity beyond the current view (map_dynamics v4b) and the place-unit criterion. Small but clean.
Dates 18-19 Oct 2026 (8369e80b, 37db7fb4, 6aec48ae).
- Results [commit 6aec48ae]: after 2,000 epochs, networks beat the exact current-view forecast bound in the empty arena and the cue-card arena (held-out 0.00079 and 0.00118 vs bounds 0.00496 and 0.00458, n = 3); readout-only (echo) networks did not (0.027). The 240-step pilot (v4) did not (0.0200). Post hoc: an MLP decoder finds position up to the room rotations in the empty arena (rotated image 0.659 vs null 0.056, seed 201 only).
- Instrument: place_criteria.py planted-field recovery 1.00 at three sizes with 0.00-0.03 false positives, while the fixed 0.3-bit cutoff recovers 0.10 at side 24 [commit 8369e80b]. This is a validated instrument the paper can reuse.
- Became: map emergence v4 authorized (54 jobs), no result recorded (ledger row 62). Exploratory, n = 3.

========================================================================
PART 3. OTHER RESULTS AND INFORMATIVE NULLS (not in a stretch)
========================================================================
- Quotient is representational, not dynamical (15 Jul, 10b4a214): C2 fold in recurrent state (axis 0.99 vs parity 0.81) while the local vector field is not equivariant (rho(g) conjugacy, 3 seeds); k0 vs k1 local dynamics equal across 5 seeds. Exploratory, never in the paper.
- Prospective-field null (11 Jul, 170d5f5e): fields track current position at horizons k = 0..5.
- Replay: sequenceness 0.53 under full (wake 0.56, cell shuffle 0.25), folded codes at the shuffle floor (7226c384); the Oct rewrite withdrew "extent follows heading bits" and "aliasing sets content" (c8eeaafe). Declared replay P1 and P3 failed in 5 of 10 arms (ledger row 14).
- Spiers rate remapping: tested, not reproduced (177c30c9); graded-cue SNR ramp confirmed (rho 0.92/0.99) but no rate-before-position ordering.
- Paired-goal navigation: declared 0.80, measured 0.319, n = 10 (F).
- Architectures: fold 42 of 42 across GRU, LSTM, transformer; lift fails in 17 of 30 (P).
- Landmark pilot: retention at the floor over a 4.2x worth range, Spearman 0.0, n = 12 (F).
- Torus anchoring v1: a preconfigured torus prior was unused (residual 0.278 vs 0.289 random) because views fixed position (F, informative).
- Predictive expansion P1: observed history did not beat the current input (0.01131 vs 0.01124, n = 3): local sufficiency of views in those worlds.
- May 2026 symmetry sweep: underpowered (3-5 seeds), no Bonferroni survivor; most report numbers failed their own audit.
- Epsilon sweep (May): code only, no stored output anywhere I could find.

========================================================================
PART 4. PROCESS FINDINGS FROM THE HISTORY
========================================================================
- 2,669 of 2,927 commits are message-free checkpoints. The scientific record for 6 Oct-30 Nov lives in the ledger and result folders, not in git messages. git cannot reconstruct a section's state at a date without the ledger.
- AI attribution trailers (Co-Authored-By Claude/Codex) appear in commits from 15 Apr to 19 Oct 2026 (for example cbbe1e0c, b1a2037d, e6d02be0). None appear after 19 Oct, so no commit conflicts with the owner's 22 Oct attribution rule. History not changed by me.
- Corrections recorded in commits (good practice, worth citing): betti estimator could not return 0 (5ed94a1d); sRSA withdrawn as fold evidence (500248b9); "matched degradation" retracted at n = 6 (b95ed34e); randomized compass is not a lesion (7b1895a9); Harland "b/s" units and consistency test retracted (7b1895a9); rate_maps last-visit bug (c9190071); three fabricated citations excluded (d720a252).
- Number drift found today: isometry "110 of 112" (2b3d3dfe) recounts as 103 of 112 by argmin stress from isometry_quotient.csv.
```

#### A11. Blind review, Fiete style

Source: `~/symm/results/project7/overnight_20261130/review_v3/fiete.txt`

```text
Referee report: "What prediction builds into a cognitive map, and what it leaves out"
Reviewer lens: theory of neural codes, attractor dynamics, path integration, capacity, learned versus wired.
Files read: review_v3/main.tex, supplementary.tex, main.pdf, supplementary.pdf (figures render; no placeholders, no broken references).
Checked against: EXPERIMENT_LEDGER.md sections 41 (P2), 137, 141 and reservoir/ledger_amendment2_*.txt, reservoir/verdict.json, reservoir/wide/wide_verdict.json.

1. SUMMARY OF CLAIMS (5 lines)
- A 500-unit predictive RNN (Levenstein 2024 pRNN) merges poses with identical input histories and separates others, like an exact observer and a CSCG (off-quotient mass 0.0076 to 0.085 in 8 gated worlds).
- On the C2 "flip" twin task the trained net reads 0.968; an untrained leaky ESN reaches the trained value only at 4,000 to 8,000 units, so the claim becomes "width efficiency".
- Training is not lazy (CKA to init 0.364), seeds converge (cross-seed CKA 0.661 to 0.977), and the linear-predictor theory (P3a) fails; local spacing is a null.
- Prediction alone never holds the room after the cue (0 of 20); a report head holds it, and a held random bit takes the same rigid translation, so aligned maps signal "a bit is held", not which bit.
- Rats (Harland 2017, Duvelle 2021) hold compartment identity that every input-only learner loses.

2. MAJOR CONCERNS (ranked)

M1. The "merge" half of the headline result is a tautology, and the "separate" half is not a learning result.
 Claim: "Prediction merged poses with identical input histories and separated poses whose histories differ" (abstract lines 45-46); "The predictive objective rewrites that history into a code ... that merges exactly the poses with identical input histories" (Discussion lines 169-171).
 Why it fails: any deterministic causal filter of the input with a fixed h0 maps identical input histories to identical states. The merge is forced for every model in the paper, trained, untrained, reservoir or delay line; the paper itself cites the lemma (line 183, Methods line 284). It is not a property of prediction. The only content is the separation of poses whose histories differ, and on the one task where a tuned untrained control was run, an untrained LESN reaches the bar (ledger 141 amendment 2). The off-quotient test (H1) was never run against a tuned reservoir ("The input-driven models were tuned only on the twin separation", line 219-220), and in the registered decisive hexagonal world the forbidden-merge index of trained and LEAK was identical (0.0078 against 0.0078, line 286). So no part of the merge/separate result is shown to need predictive learning.
 Fix: state the merge as a constraint that holds for every causal filter; delete it from the list of learning results; run the tuned LESN (500 and 8,000 units) through the off-quotient mass in all 8 gated worlds and report it next to the RNN, observer and CSCG in Fig. 2d. Rewrite the Discussion paragraph at lines 167-172 to credit the input for both merge and (given width) separation.

M2. The paper uses the wrong theoretical object. Predictive learning should merge histories with identical predictive futures (causal states), not identical histories, and that theory already predicts the room loss.
 Claim: the quotient is "the map of space up to the poses that no input history separates" (lines 101-102), and holding the room "needs a further signal" (abstract lines 54-55).
 Why it is weak: the minimal sufficient statistic of the past for the future (Crutchfield and Young 1989; Shalizi and Crutchfield 2001; predictive state representations, Littman, Sutton and Singh 2002; predictive information, Bialek, Nemenman and Tishby 2001) merges every pair of histories that predict the same future. In the two-room maze 99.2% of interior steps give the same ideal forecast in both rooms (ledger 41 P1). A learner that compresses toward causal states must drop the room inside the rooms. The two halves of the paper (exact merge in arenas, room loss in the maze) are one prediction of one theory, and the paper presents them as a success and a failure. The H6b result (loss weights 10 to 338 at the 108 room-dependent states, 0 of 15 held) is the decisive test of this account and is reported without it.
 Fix: define the causal-state partition for each world under the random walk and the 5-step horizon; report, per world, which pairs of histories differ but predict identically; test whether networks merge those (the arena worlds as designed cannot separate the two theories because histories and futures coincide there). Retitle the room result as "prediction discards what does not change the forecast".

M3. "The room is hidden" is false for the exact observer, so the loss is a memory/integration failure, not an information limit.
 Claim: "holding a hidden context needs a further signal" (abstract lines 54-55); "Every model that learned from the inputs alone lost it" (line 200).
 Why it fails: the inputs include the movement, and the exact Bayesian filter of those inputs keeps the room at lags 51 to 100 (scaled accuracy 1.00, Fig. 5d; Methods line 352). The room is therefore in the input history and recoverable by path integration from the door. The networks lose information their inputs carry. That is a question about the dynamics: does the trained network have a slow or neutral direction (a line attractor, or two attractor manifolds) along the room axis, or does it contract (Burak and Fiete 2009; Seung 1996; Mante et al. 2013)? The paper declares this "outside this paper" (lines 209-211). Without it, "prediction loses the room" cannot be distinguished from "this architecture, horizon (k = 5) and truncation cannot carry a 50-step memory".
 Fix: linearise the trained dynamics on the room manifolds; report the leading Jacobian eigenvalues along the report-network room direction and along the prediction-network room difference; give the measured time constant of the room difference in prediction-only networks against the 51-100 step lag. Replace "hidden context" with "a context that the inputs carry only through long-lag integration".

M4. The width-efficiency claim is uninterpretable without matched readout dimension, and the expansion result is owned by prior theory.
 Claim: "an untrained LESN needs 8 to 16 times the trained width" (lines 265-267; abstract line 48).
 Why it is weak: (a) the twin label under flip is a conjunction of view identity and the flipped heading bit; the raw-input linear readout (0.536) and random ReLU features of the current input (0.639) show a linear-readout limit, not an information limit. Separability of conjunctions grows with the dimension of a random nonlinear expansion (Cover 1965; Barak, Rigotti and Fusi 2013; Babadi and Sompolinsky 2014; Litwin-Kumar et al. 2017). The width scaling of the LESN is the expected behaviour of a random expansion. (b) "Units" is not the quantity a readout pays for: the trained network has a trained 152-to-500 input map (relative change 2.15, supplement S4); its effective dimension is not reported for either model. (c) The paper reports neither the current-input Bayes limit nor the exact-observer value for this task. Ledger 41 P2 gave, on a different decoder, trained C2-flip networks recovering only 0.29 of the gap from the current-input limit to the history ceiling, which sits badly with "as an ideal observer" in the Fig. 2 title.
 Fix: report participation ratio of trained and LESN states; run the named test (PCA of the 8,000-unit LESN to 500 dimensions, same decoder) and a 500-unit reservoir with only its input weights trained; add the current-input Bayes limit and the exact-observer value for C2 flip to Fig. 2b and 2c. Cite the expansion literature as the owner of the width effect.

M5. The kill is reported, but the abstract and the result list still frame it in the trained network's favour, and one number is overstated.
 Claim: "an untrained leaky echo state network reached the trained value only at 4,000 to 8,000 units" (abstract line 48); "best 0.961 against trained 0.961" (Fig. 2c caption line 215).
 Checked: wide_verdict.json gives T = 0.96109, B = 0.96052 (LESN, 8,000 units, s = 100). No cell reached T; B is 0.0006 below it and 0.013 above the bar 0.948. At 4,000 units the medians are 0.951 to 0.953, which pass T - 2 SD but are 0.008 to 0.010 below T. So "reached the trained value at 4,000 units" is wrong; "came within 2 SD at 4,000 units and within 0.001 at 8,000" is right. "8 to 16 times" should be "8 times to reach the bar".
 The handling is otherwise honest: H3 is marked failed (line 261), the selection on held-out paths and the missing fresh-path confirmation are stated (lines 262-263, 217-219), and the Discussion (lines 189-192) uses the kill to argue against crediting learning. Two defects remain. (a) The abstract's comparison number is still the untuned LEAK 0.827 (line 47), the weakest relevant control, placed before the tuned one. (b) The Introduction still lists "it does so in fewer units than any untrained reservoir needs" as result one (lines 110-112), which is the width claim of M4 presented as a principle. (c) Fig. 2c draws only the pre-kill sweep; the result that decides the claim is "Not drawn" (line 213). Draw it.
 Fix: lead the abstract with the tuned control and the kill; draw the width curve (wide_curve.csv) in Fig. 2c with the trained band; run the registered fresh-path confirmation on paths 320-399 before submission, because the headline sentence depends on it.

M6. "Training is rich" and "seeds converge" rest on CKA without the control that would make them informative.
 Claim: "Training is rich" (line 113); "networks trained from different seeds converge on one code" (lines 114-115, 356-359).
 Why it is weak: by the registered rule the per-condition majority was lazy 0, intermediate 13, rich 4 (Fig. 3a caption, line 309); kernel-target alignment did not rise (0.279 to 0.278, line 353). "Rich" in the sense of Chizat et al. requires features that move toward the task; the code moved but not toward the target. Line 113 contradicts the registered classification. For convergence, linear CKA is dominated by a few high-variance directions, and all seeds are driven by the same inputs on the same paths; a cross-seed CKA of 0.977 can come from a shared input-driven subspace. No cross-seed CKA between two untrained tuned LESNs, or between the trained net and the LESN, is reported. The independent unit is 25 initialisations, not 85 networks (correctly stated), but Fig. 3b counts 17 conditions that share initialisations.
 Fix: replace "rich" with the registered term "intermediate (kernel moved, target alignment unchanged)"; report cross-seed CKA of tuned LESNs and trained-to-LESN CKA on the same paths; report CKA after projecting out the top input principal components.

M7. The rigid-translation result has little dynamic range and a prior owner.
 Claim: "any held variable, room or random bit, sits as a rigid translation of one map" (lines 117-118, 171-172).
 Why it is weak: step-0 plain networks already read translation fraction 0.82 to 0.89, and step-0 leaky cells read 0.988 to 0.991 (lines 72-76). A linear readout of a position-independent bit is served most cheaply by a constant offset; the translation is the default geometry of a factorised linear code. The bit arm is not input-matched and its gap (0.62 to 0.77) sits near the 0.5 bar. The claim that aligned maps are the generic geometry of a held binary variable is Low et al. 2023 plus the abstraction literature (Bernardi et al. 2020, cross-condition generalisation). One maze, one optimiser, one cell type that passes.
 Fix: input-match the bit (deliver it as a view several steps before entry, as the room is); report the null distribution of translation fraction over random position-independent offsets of matched gap; narrow the claim to "in this cell, a report head produces a factorised code; the factorisation does not identify the variable".

M8. The rat comparison cannot carry the "learning principle" conclusion.
 Claim: "Rats hold compartment identity that every learner trained on the inputs alone lost" (abstract lines 53-54).
 Why it is weak: the matched estimator failed its gate (line 154-157); the model lag (51-100 steps after the last differing view, at the door) has no counterpart time scale in the rat analysis (time since entry); rats have distal cues, odour and a path-integration system whose output separates parallel compartments by position alone (an allocentric grid code would do this with no "further signal"). The networks' failure to path-integrate (M3) is the more parsimonious account than a missing objective.
 Fix: state the comparison as qualitative; add a model given a working path integrator (a CANN given velocity, which the authors already have, ledger 137) and report whether it keeps the room; match the lag scale or drop the cross-species sentence from the abstract.

3. MINOR CONCERNS
- Two decoders in one comparison: Fig. 2c gives width-matched LESN 0.891 (5-decoder grid, s = 10) and the text at line 266 gives 0.883 against trained 0.961 (streaming ridge, s = 300). Use one decoder per sentence.
- Fig. 3d and line 360: best lag weight c = 1 in 17 of 17 at step 0. If 1 is the top of the grid, "unweighted" is an edge effect; report the grid and extend it above 1.
- H1 rule changed after the gate failed (8 of 9 to every gated world, lines 283-285). Disclosed; it still means H1 is not confirmatory as stated in line 125.
- Off-quotient mass is a ratio to P(e) and exceeds 1 (SF 3.10). State its range and why a ratio and not a probability.
- Fig. 2a ratios 0.46 and 2.69 come from one network; give n or drop the numbers.
- "Successor representation over the true states could not fold at all" (line 279-280): it is given the state, so it is a reference, not a competitor; say so as for the BVC bank.
- The heading signals are hand-designed linear maps (Methods line 267-270); no head-direction attractor. A theorist will want one world with a learned or ring-attractor heading input.
- Global geometry: all eight candidates failed. Persistent homology with known-answer plants (Chaudhuri et al. 2019; Gardner et al. 2022) is the field-standard instrument and was not tried.
- Supplement S3 "fraction_of_gap_closed" in verdict.json (0.943 at 2,000 units) is a cleaner headline than "8 to 16 times"; consider reporting it.

4. WHAT IS NEW AND WHAT IS NOT
Not new:
- Merging of perceptually aliased states with identical histories: forced for any causal filter; aliasing and its resolution by sequence learning are owned by Whitehead and Ballard 1991, George et al. 2021 / Raju et al. 2024 (CSCG), Whittington et al. 2020 (TEM).
- Predictive RNNs forming place-like maps: Recanatesi et al. 2021; Levenstein et al. 2024.
- Untrained recurrent nets carry input history and much of the separation: Tino, Cernansky and Benuskova 2004; Jaeger 2001 and Jaeger et al. 2007; Maass et al. 2002.
- Width/expansion improving separability of conjunctions: Cover 1965; Barak et al. 2013; Babadi and Sompolinsky 2014; Litwin-Kumar et al. 2017.
- Aligned manifolds for a held binary context in report-trained RNNs: Low et al. 2023; abstraction geometry: Bernardi et al. 2020.
- Compression of history to the predictive sufficient statistic, which predicts the room loss: Shalizi and Crutchfield 2001; Littman, Sutton and Singh 2002; Bialek et al. 2001.
- Lazy versus rich: Chizat et al. 2019; Saxe et al. 2014.
New:
- The source-separated control set on one task (input, step 0, tuned reservoir up to 8,000 units, exact observer, CSCG, SF), with registered rules and an honest kill. This is a methods contribution.
- The random-bit control showing that translation geometry does not identify the held variable (H6a), and the payment control (H6b: loss reweighting up to 338 holds nothing). H6b is the most interesting number in the paper for a theorist, and it is under-interpreted.
- Failed known-answer tests of eight global-geometry instruments; useful negative information for the field.

5. WORTH READING FOR A THEORIST?
Partly. The control discipline and the negative results (H3 kill, H6a, H6b, failed instruments) are worth a read. The paper has no theory of its own: no dynamics analysis, no capacity calculation, no derivation of which states a predictive learner should merge. The one theoretical frame that unifies its results (causal states / predictive sufficiency) is absent. In its current form a theorist learns what not to conclude from trained-RNN geometry, which has value, but not what the networks compute.

6. VERDICT
Major revision. The core learning claim was killed by the authors' own control and the remaining claims (width efficiency, rich training, rigid translation, cross-species holding) each lack the control or the theory that would make them informative. Required for reconsideration: M1 (tuned reservoir on off-quotient mass), M2 (causal-state analysis), M3 (dynamics of room loss), M4 (dimension-matched width test), M5 (fresh-path confirmation and corrected abstract number).

Numbers checked:
- 0.141 = 0.968 - 0.827: correct.
- LEAK covers 0.70 of chance-to-trained: (0.827 - 0.5)/(0.968 - 0.5) = 0.699, correct.
- Ledger 141 primary: T 0.963, SD 0.0065, bar 0.950, B 0.937 (verdict.json): correct.
- Amendment 2: T 0.961, SD 0.0066, bar 0.948, LESN medians by width and LEAK 0.930 at 8,000 (wide_verdict.json): correct.
- WRONG as worded: "reached the trained value ... at 4,000 to 8,000 units" (abstract line 48) and "best 0.961 against trained 0.961" (Fig. 2c). B = 0.9605 < T = 0.9611; at 4,000 units medians 0.951-0.953 are below T. They reach the bar, not the trained value.
- INCONSISTENT: width-matched LESN 0.891 (Fig. 2c) against 0.883 (line 266); different decoder and input scaling.
- CONTRADICTION: "Training is rich" (line 113) against the registered per-condition majority lazy 0, intermediate 13, rich 4 (line 309).
```

#### A12. Blind review, Klindt style

Source: `~/symm/results/project7/overnight_20261130/review_v3/klindt.txt`

```text
Referee report (Klindt lens: identifiability, representation comparison, ML methodology)
Manuscript: "What prediction builds into a cognitive map, and what it leaves out" (review_v3/main.tex, supplementary.tex)
Date: 2026-11-30

SUMMARY (5 lines)
1. The paper trains 500-unit predictive RNNs (Levenstein et al. 2024 pRNN) in aliased grid worlds with an exact observer, and splits representational geometry into input, untrained architecture, predictive objective and report objective.
2. Claims: prediction merges exactly the poses with identical input histories (as an observer and a CSCG do); training is "rich" and seeds converge (cross-seed CKA 0.661 to 0.977); local spacing is a null.
3. A report head (room or random bit) makes the network hold a variable as a near-rigid translation; prediction alone holds nothing; rats hold compartment identity that input-only learners lose.
4. The paper is unusually honest about failed gates, post hoc changes and the late reservoir kill (ledger 141, amendment 2), and much of the text is already narrowed.
5. My main objection: most surviving positive claims (merge, convergence, rich learning, rigid translation) are not shown to be identifiable against the right null, which in each case is an untrained contracting filter of the same inputs; the paper ran that null for one measure only.

MAJOR CONCERNS (ranked)

M1. Twin separation after the reservoir kill: the paper reports the kill but keeps the old framing in the places a reader looks first.
- Claim: abstract lines 46-48 lead with 0.968 against "0.827 for the best untuned input-driven model"; intro line 110-112 "in fewer units than any untrained reservoir needs"; Fig. 2c draws the pre-kill sweep and puts the decisive result in a caption sentence ("Not drawn", lines 213-216).
- Why weak: (a) the untuned 0.827 baseline is now irrelevant; the informative contrast is the tuned 500-unit LESN (0.883 under streaming ridge, 0.891 under the 5-decoder grid) and the 4,000 to 8,000-unit LESN that meets the bar. (b) "any untrained reservoir" generalises from four families (LEAK, LESN, INTEG, DELAY) and one nonlinearity per family. (c) "Units" is not a defensible resource axis. The trained network has about 326k learned recurrent and input weights and was trained on about 1.3e8 steps of this arena; the LESN has 8,000 fixed units and a learned linear readout. The width ratio "8 to 16 times" compares hidden dimension, not learned parameters, data or readout capacity. (d) A 8,000-unit fixed reservoir with a linear readout is the random-feature (lazy) regime. The kill therefore says that the separation is reachable without feature learning, which bears directly on the "rich" claim (M4) and the paper does not draw that link.
- Missing tests: (1) the registered fresh-path confirmation (paths 320-399) of the kill; it is cheap and must run before submission. (2) PCA or a learned linear compression of the 8,000-unit LESN to 500 dimensions, then the same decoder (ledger 141 already names it). (3) The kernel-regime control that actually isolates the predictive objective: a fixed 8,000-unit LESN plus a 500-dimensional linear bottleneck trained by the same next-view rollout loss, decoded at 500 dimensions. If it reaches 0.96, the credit goes to the predictive objective on fixed features, not to recurrent feature learning.
- Rewrite: abstract and intro lead with "an untrained leaky ESN reaches the trained separation at 4,000 to 8,000 units"; retire H2 as a headline (it survives only against untuned baselines); draw the width curve (wide_curve.csv) in Fig. 2c; replace "any untrained reservoir" with the four tested families.

M2. The "merge" result is forced by the input and the off-quotient bar does not separate trained from untrained models.
- Claim: abstract line 45 "Prediction merged poses with identical input histories and separated poses whose histories differ"; H1; Fig. 2d; Results lines 272-295 ("The learning principle...").
- Why weak: (a) Under axis/const the merge is a non-identifiability theorem: no function of the input history can separate the twins (the paper's own Lemma 1 citation). Merging them is not a property of prediction, of learning or of the RNN; any filter of the inputs does it. Stating it as a result of prediction is a category error. (b) The separation half (off-quotient mass at most 0.1) is passed by untrained models. I checked baselines_table.csv (ledger 137, metric R1_M3_offquotient_best, best decoder): in the three H1-gated worlds that ledger 137 also scored, untuned LEAK reads 0.0349 (s4_harmonic1), 0.0027 (s4_harmonic2; trained 0.0071) and 0.0142 (hexC3_harmonic2; trained 0.0129), and memoryless random ReLU features of the current input read 0.0963, 0.0029 and 0.0133. All are below the 0.1 bar. Caveat: ledger 137 used the best decoder, ledger 139 the nearest-centroid decoder, so values are not identical to Fig. 2d; the order of magnitude is the point. (c) In 6 of the 8 gated worlds (hexagonal) the observer sits on the instrument floor (planted perfect-cell code 0.006 to 0.047; models_table.csv), so the measure has almost no resolving power there, as ledger 139 itself says. (d) The merge half of H1 (F_q at least 0.5 where |G_q| > 1) is in the registered rule (Table S1) but no RNN F_q value is reported. (e) Fig. 2d shows SF over-folding and the text says "a successor code of the current input merges too much"; a reader infers that current-input codes over-fold. Random ReLU features of the current input do not. The SF failure is a property of SF averaging, not of memorylessness.
- Where training does show: four noise-free square worlds (s2_full, s2_harmonic1, s4_full, s4_harmonic1: trained 0.0006 to 0.0058 against LEAK 0.0076 to 0.0349; in s4_harmonic2 LEAK is lower, 0.0027 against 0.0071) and the noisy world (trained 0.283 against LEAK 1.22, step 0 1.17). Ironically H1 "failed" in the one world where training most clearly beats untrained filters.
- Fix: add LEAK, tuned LESN and ReLU features to Fig. 2d; restate H1 as a relative test (trained against the best tuned untrained filter, per world, same decoder); report F_q; drop "prediction merged" from the abstract or say "as any filter of the input must".

M3. Cross-seed convergence is not shown to be more than contraction toward an input-determined state.
- Claim: abstract line 50 "networks trained from different seeds converged"; Results lines 356-364; Fig. 3b,d; Discussion line 171 "a code that is the same across seeds".
- Why weak: (a) No null. Seeds are compared on identical held-out inputs. Any contracting (echo-state) filter of those inputs converges across seeds by construction; the paper's own known-answer KA2 shows a planted untrained contracting linear network reads cross-seed CKA 0.932 (known_answer.json). The step-0 network is near-critical (leading Jacobian modulus 1.03, ledger 136 reading), so the low step-0 value (0.661) is the seed-specific transient and the rise to 0.977 is what any reduction of recurrent gain predicts. (b) Linear CKA is dominated by the top principal components (ledger 136 lists this as the strongest alternative; two seeds at 320,000 updates read 0.98, ledger 131b). CKA identifies representations only up to orthogonal transform and isotropic scale in the leading subspace; it says nothing about small-variance directions where the twin label may live, and nothing about unit-level codes. (c) Replication unit: 17 conditions come from 5 initialisation groups x 5 seeds (ledger 142). "17 of 17" counts are 5 independent groups at best, and M7_rooms_translation and rooms_translation share initialisations and near-identical inputs (identical step-0 cross-seed CKA 0.2365). (d) The text does not say whether the seed also sets the training path stream; if seeds share the stream, convergence is partly shared data order. (e) The "trained state weights recent inputs" reading (lines 360-364, Fig. 3d) is an argmax over a flat curve. I recomputed from mltheory/explore.json: at 80,000 updates the best lag-history CKA has a median of 0.492 over 85 networks (range 0.433 to 0.899), and the spread across c = 0.5, 0.7 and 0.8 has a median of 0.009. Half of the trained kernel is not an 8-lag input history, and the choice of c is not identified.
- Fix tests: cross-seed CKA of the tuned LESN (a 0.1, rho 0.3) at 500 and 8,000 units on the same paths; CKA(trained, tuned LESN); the trained network with the recurrent gain of the step-0 network scaled down (no learning) as a contraction-only control; a non-predictive training objective (for example a random fixed target) to see whether convergence is objective-specific; CKA after removing the top k PCs, or Procrustes/CCA restricted to the twin-discriminant subspace. Withdraw the c = 0.7 sentence or report the full curve with its spread.

M4. "Training is rich" contradicts the registered classification and the cited theory does not apply.
- Claim: intro line 113 "Training is rich"; Results line 383 "training here is rich feature learning"; Fig. 3 title.
- Why weak: by the registered rule 59 of 85 networks are intermediate and 26 rich; condition majority 13 intermediate and 4 rich (results.json). Kernel-target alignment to the next view is unchanged (0.279 to 0.278). In the Chizat/Woodworth sense, rich learning is movement of features toward the task; here the kernel moves away from initialisation without gaining alignment to the target. A large CKA-to-init drop (0.364) is equally explained by removing the chaotic seed-specific part (M3a). Lazy against rich is controlled by parameterisation and output scale; no alpha-scaling experiment was run on the actual network, only on a toy student (KA1). Saxe et al. 2013 describes gradient descent in deep linear networks from small initialisation; these networks use RMSprop (a diagonal preconditioner that removes the 1/singular-value timescale) from standard initialisation, so the Saxe order test is not expected to apply. The exploratory regression that "favours input variance" uses predictors with Spearman 0.84 between them (ledger 136 E2), so b_s and b_l are weakly identified.
- Rewrite: "Training was not lazy: the kernel moved far from initialisation without higher alignment to the next-view target". Drop "rich" and the Saxe framing, or run the Chizat alpha scan and an SGD arm on the actual network.

M5. "Holding needs a further signal" is contradicted by the paper's own untrained leaky cell.
- Claim: abstract lines 51-55; Discussion line 172 "A held context needs a further objective".
- Why weak: leaky cells (a 0.2) hold the room as a rigid translation at step 0, before any training (gap 4.09 to 4.83, Table S3), and prediction training removes it. So the architecture can hold the context without any signal, and prediction erases it. The correct statement is that next-view prediction actively discards a held context, not that holding needs a further signal. The tuned LESN of ledger 141 (slow leak a 0.1) was never scored on the door test; it may hold the room too, which would put "every learner trained on the inputs alone" (H8) next to "an unlearned filter keeps it".
- Fix: door test (lags 51-100) for untrained leaky cells and the tuned LESN; rewrite the principle as erasure by prediction.

M6. Translation fraction is not identified as a property of the held variable.
- Claim: title of the Fig. 4 section, abstract line 52 "a held random bit took the same geometry: a rigid translation of one map", prediction 3.
- Why weak: for a small displacement propagated by smooth contracting dynamics, the cross-condition difference is to first order a pose-independent vector, so near-translation is the default for any additive or factorised code. Untrained plain networks already read 0.82 to 0.89 and untrained leaky cells 0.988 to 0.991. The bit arm has a gap about 5 times smaller than the room arm and a higher fraction, so fraction and gap are confounded; the arms are not input-matched (the paper says so). The only contrast with a low fraction is a localist posterior code (observer -0.014), which differs in code format, not in learning rule (also stated). The claim that aligned maps are "the generic geometry of a held binary variable in a distributed recurrent code" generalises from one maze, one optimiser, one cell type.
- Fix: a dose-response of translation fraction against gap (scale the bit pulse amplitude, and give the bit as a corridor view several steps before entry to match the room's input path); fit fraction as a function of gap across all arms and compare residuals.

M7. Statistics and units of replication.
- Bars of the form T - 2 SD use only the SD of 10 trained networks (0.003 to 0.0066); they ignore the baseline's own seed variance (n = 3), path sampling, and decoder selection. These are heuristics, not tests; report a confidence interval on the difference (bootstrap over networks, baseline seeds and paths). Clarify whether "best of five decoders" is selected on the scored folds; if so it is an optimistic max applied unequally to models with different dimensions. Counts over 85 networks or 17 conditions are not independent (25 initialisations, 5 groups). CSCG has n = 3 fits per world. H1, one of only two confirmatory tests, changed its rule after a gate failed (8 of 9 to every gated world).
- The rat comparison (Fig. 5) contrasts different estimators and variables (rat identity strength after entry against a model door decoder at lags 51-100); the matched estimator failed its gate. The binary "rats keep, models lose" needs a matched estimator as much as the magnitude does. The CSCG loss is an EM local optimum (the true-graph start keeps the room), so "every learner from the inputs alone loses" is partly an optimisation claim.

MINOR CONCERNS
- Abstract line 48: "reached the trained value only at 4,000 to 8,000 units". At 4,000 units the LESN medians are 0.951 to 0.953, which pass the bar (0.948) but are below the trained value (0.961). Say "reached the bar at 4,000 and the trained value at 8,000 units".
- Width-matched LESN is 0.891 in Fig. 2c (5-decoder grid, s 10) and 0.883 in the text line 266 (streaming ridge, s 300). Name the decoder each time.
- Off-quotient RNN minimum: the paper says 0.0076; ledger 139 says 0.0075; recount gives 0.007551. Pick one rounding rule.
- The rooms networks use the j3_comp initialisation scheme (ledger A8) and the other worlds the seed scheme; this alone may explain why rooms are "seed-fixed" at step 0 (0.236 against 0.62 to 0.71). State it.
- Off-quotient mass divides by P(e); its scale depends on decoder accuracy, which differs across models. Report P(e) beside it.
- Translation fraction is computed after layer normalisation in unit space; it is invariant to affine maps but say so, and say what it does under the layer-norm nonlinearity.
- Fig. 2b: BVC gets true position; it should not share the axis with input-driven models.
- Saxe 2013 is cited for "rich training"; cite Chizat 2019, Woodworth 2020, Geiger 2020 or Flesch 2022 for the regime and Saxe for dynamics only.
- Only H1 and H6 are confirmatory; say this in the abstract, not only in the Limits.

WHAT IS NEW AND WHAT PRIOR WORK OWNS
- Owned: perceptual aliasing and history-based state separation (Whitehead and Ballard 1991; McCallum); the impossibility of decoding symmetry-related states from invariant inputs (Nguyen et al. 2023); clone-structured sequence learning that splits aliased observations (George et al. 2021; Raju et al. 2024); TEM separating identical observations by learned structure (Whittington et al. 2020); the Markovian architectural bias of untrained RNNs (Tino et al. 2004); reservoir computing (Jaeger); lazy against rich (Chizat et al. 2019; Woodworth et al. 2020); CKA (Kornblith et al. 2019); aligned context manifolds from a report objective (Low et al. 2023); horizon and masking in pRNNs (Levenstein et al. 2024).
- New: a matched measurement suite (exact observer, tuned reservoirs, CSCG, SR/SF, rat data) on identical paths and readouts; the finding that an untrained leaky ESN needs 8 to 16 times the hidden width for the same linear twin separation; the random-bit control showing that rigid alignment is not specific to the room; the observation that prediction training removes a context that an untrained leaky cell holds. The last two are the most interesting results and are under-sold.

VERDICT
Major revision. The registration record and the reporting of failures are exemplary, and the paper has already removed several claims. But the remaining positive claims about learning (merge, convergence, rich learning, translation geometry) are each compared against the step-0 network or untuned baselines, while the right null, an untrained contracting filter tuned on the same inputs, was run for one measure and killed it there. Until M1 to M3 are run against that null, the defensible paper is: an untrained reservoir carries the separation given width; prediction compresses it into fewer units; prediction erases a context that the architecture can hold; a report objective restores it as a near-translation that is not specific to the variable.

NUMBERS CHECKED
- Correct: 0.70 coverage by LEAK ((0.827-0.5)/(0.968-0.5) = 0.699); bars 0.950 and 0.948; CKA to init 0.364 (0.184-0.563); regime counts 0/26/59 and 0/4/13; cross-seed 0.661 to 0.977 (results.json); off-quotient ranges against models_table.csv and recount.csv.
- Imprecise: abstract "reached the trained value ... at 4,000" (only the bar at 4,000; see minor).
- Inconsistent: width-matched 0.891 against 0.883 (decoder not named).
- New numbers I computed (explore.json): trained best lag-history CKA median 0.492 (85 networks); spread over c 0.5-0.8 median 0.009. From baselines_table.csv: LEAK and ReLU-feature off-quotient below 0.1 in all three overlapping gated worlds.
```

#### A13. Blind review, Rajan style

Source: `~/symm/results/project7/overnight_20261130/review_v3/rajan.txt`

```text
REFEREE REPORT (hostile senior referee; data-constrained RNN / dynamics lens)
Manuscript: "What prediction builds into a cognitive map, and what it leaves out" (review_v3/main.tex, supplementary.tex)
Date: 2026-11-30

SUMMARY (5 lines)
1. The author trains 500-unit predictive RNNs (Levenstein et al. 2024 pRNN) in aliased grid worlds with an exact Bayesian observer, and splits trained geometry into input, untrained architecture, predictive objective and report objective.
2. Trained networks separate half-turn twins (0.968) better than untuned input-driven models (0.827), but an untrained leaky ESN reaches the trained value at 8,000 units (ledger 141, amendment 2).
3. Off-quotient merges match an ideal observer and CSCG; training moves the code far from initialisation and seeds converge; local spacing is a null.
4. Prediction-only networks do not hold a hidden room; a report head makes any binary variable (room or random bit) sit as a rigid translation of one map.
5. Rats (Harland 2017, Duvelle 2021) repeat fields and hold compartment identity, which the paper reads as a signal beyond next-input prediction.

MAJOR CONCERNS (ranked)

M1. The title and abstract attribute to the predictive objective a failure that belongs to the optimiser and the architecture.
- Claim: "Predictive learning builds the map up to what input histories cannot separate; holding a hidden context needs a further signal" (abstract, l.53-55); "Prediction alone holds no hidden room" (Intro, l.116-117); section "Holding a context needs a reason".
- Why weak: the exact observer is the optimal next-view predictor, and it keeps the room (1.00, Fig. 5d). The Methods say the ideal forecast depends on the room at 108 states. So the predictive objective does pay for the room. The networks fail to learn it. That is a statement about BPTT with k = 5, truncation 200, masking and contracting dynamics, not about prediction. The paper concedes this for CSCG ("where EM ends from random starts, not a demonstrated optimum", l.~152) but not for the RNN. H6b (view-loss weight up to 338, 0 of 15) raises the size of the payment, not its reach over the 50+ step lag, so it does not separate objective from credit assignment. The leaky-cell result makes this sharper: untrained leaky cells hold the room (gap 4.09 to 4.83) and prediction-only training removes it. That shows gradient descent on this loss actively erases a held context. The paper calls this cell "uninformative"; it is the most informative result in the room section.
- Fixing test: (a) compute the predictive loss on room-dependent states for a report-head network with its prediction readout refit, against the prediction-only network; if holding lowers the predictive loss, the prediction-only networks sit at a suboptimal point. (b) Train with a curriculum of short cue-to-exit lags, longer horizon k, or untruncated BPTT; registered rule: room held in at least 4 of 5. (c) Track the room gap of leaky cells across checkpoints under prediction-only training.
- Rewrite if not tested: "Gradient-trained predictive RNNs at this horizon do not learn to hold the room, although an optimal predictor does." Retitle accordingly.

M2. The rat comparison is not matched in world, input, estimator or time base, yet the abstract states the mismatch as a finding about learning.
- Claim: "Rats held compartment identity that every learner trained on the inputs alone lost" (abstract l.53-54; Results section heading; Discussion l.200-203).
- Why weak: (i) The model world is two 6x6 rooms with one corridor cue. No network was trained in a Harland (4 parallel or radial compartments) or Duvelle (4 boxes) geometry. (ii) Inputs differ: distal cues, odour, and in the radial layout and Duvelle boxes the head-direction relation to each compartment; the paper itself says "the holding mismatch could be partly an input mismatch" (l.~158) but keeps the claim in the abstract. (iii) Estimators differ: rats use identity strength (alpha of ledger 41 H) and 4-way decoding by time since entry; networks use a scaled door decoder at lags 51-100 steps and a pose-atlas gap. The matched estimator failed its gate (7 of 16). (iv) Time base differs: rats are read 0 to 40+ s after entry; networks at 51-100 steps after the cue. No curve of network room decodability against time since entry exists to set beside Fig. 5b, c. (v) Harland lesion status: the deposit holds sham, LMN and unlabelled rats; 5 of 7 parallel-trajectory rats are unlabelled. Harland's own result is that HD lesions raise repetition, so pooling unknown-lesion rats into the "rat" repetition value (0.323) is not a normal-animal reference.
- Number reporting problem (checked): for Duvelle, the registered statistic of ledger 131 read DECAY (40+ s minus 0-2 s = -0.062, t-CI [-0.109, -0.014], negative in 5 of 5 rats). The paper reports only the post hoc null-corrected value (-0.026, "undecided") and does not say that the registered verdict was decay and was overturned post hoc (main l.~141-142, Fig. 5c caption, Limits). The correction may well be right (the shuffle null drifts from 0.228 to 0.193), but the registered result must be stated first, and the overturn labelled post hoc. Note that decay is what the paper's own model predicts.
- Fixing test: build the Harland parallel/radial and Duvelle geometries, drive trained and step-0 networks with the rats' recorded trajectories, and run the identical identity-strength and 4-way decoding estimators by time since entry. Report sham-only Harland values. Until then, move the rat holding statement out of the abstract or qualify it as an input-unmatched comparison.

M3. The ESN kill (ledger 141, amendment 2) is reported honestly in Results, but the frame around it is not updated.
- What the paper does right: Results l.249-270, Fig. 2c caption, Limits and the abstract state that an untrained LESN reaches the trained value at 4,000 to 8,000 units and that the "learning is needed" claim is killed and not yet confirmed on fresh paths.
- What is still wrong: (a) The abstract and the results lead with 0.968 against 0.827, the UNTUNED baseline, a comparison the paper's own later test makes obsolete. (b) Intro l.111-112: "it does so in fewer units than any untrained reservoir needs" generalises from two families (LESN, LEAK) and one trained width (500). No trained network below 500 units was trained, so "width efficiency" has no trained width curve. (c) The width-efficiency claim is itself post hoc and its main alternative (a 500-dimensional PCA or random projection of the 8,000-unit reservoir) is registered as ledger 141 amendment 3 and not reported. (d) Amendment 3 test 3 asks whether the wide LESN also holds the quotient (H1). Fig. 2d has no untrained or input-driven comparator at all, so "merges as an ideal observer does" (H1) cannot be credited to learning. The forbidden-merge index already failed to separate trained from LEAK in the registered decisive hexagonal world (0.0078 against 0.0078). (e) Number check: "needs 8 to 16 times the trained width to reach the trained value" is imprecise. At 4,000 units (8x) LESN medians are 0.951 to 0.953, above the bar 0.948 but below the trained 0.961; only at 8,000 units (16x) do medians reach 0.958 to 0.961. Write: crosses the 2-SD bar at 8x, matches the trained median at 16x. (f) Discussion l.190-193 cites the Markovian architectural bias (Tino 2004) as consistent with the kill, while Results show a 16-step delay line fails and long integration is needed. Markovian bias is a short-memory organisation; the citation does not fit the result.
- Fix: report amendment 3 (fresh paths 320-399; PCA-500 and RP-500; LESN on the quotient worlds) before submission; add LESN-8000 to Fig. 2d; train 64, 128, 256 unit networks; rewrite abstract sentence 4 to lead with the tuned comparison.

M4. "Learning principles" are named at the end of each section but not demonstrated by a test that could have failed.
- (a) Merge principle (l.289-293): mapping identical input histories to one state is forced for any deterministic function of the input history, trained or not. Only the "separates the others" half carries content, and M3 shows a wide untrained filter does it too. The F_q >= 0.5 clause of H1 is in the registered rule but no F_q value is reported in the paper or Table S1.
- (b) "Training is rich" (Intro l.113; principle l.383): the registered classification gives rich in 4 of 17 conditions and intermediate in 13; 26 of 85 networks rich. Kernel-target alignment returned to its step-0 value (0.279 to 0.278). By the paper's own definition, most networks are not rich. Low CKA to initialisation after 80,000 updates and 1.22x weight change is expected under almost any long training and does not discriminate.
- (c) Seed convergence (0.661 to 0.977) has no control: two wide LESNs (or two trained-readout reservoirs) of different seeds on the same inputs may converge in CKA too, because the trained state approaches a fixed function of input history (best lag weight c = 0.7). Report cross-seed CKA for untrained LESNs at matched width.
- (d) Local spacing: null with a failed instrument; this yields no principle.
- (e) Rigid translation: at step 0 plain networks already read 0.82 to 0.89, and untrained leaky cells read 0.988 to 0.991. A geometry present before learning in one cell type is not a learning principle.
- Fix: replace "the learning principle is" with what was measured; keep a principle only where an untrained control was run and failed.

M5. There is almost no dynamics. The paper is static decoding, CKA and atlas geometry.
- Missing: (a) room decodability as a function of lag since the cue for every arm (prediction-only, report, bit, leaky, GRU, step 0); this gives the memory timescale, which is the actual quantity in dispute and the one that maps onto rat time-since-entry. (b) Linearisation around the trajectories: Jacobian spectrum or slow-point analysis of trained networks with and without the report head. Is the held room a pair of attractor manifolds, or a slowly decaying input-driven offset? (c) A perturbation test: displace the state along the room translation vector mid-room and measure whether the network returns or switches (attractor vs transient). (d) Training-time course of the room gap and of twin separation (Fig. 3b has only two end points). (e) Why prediction-only training erases the room (deferred to "separate work", l.210-212); this is the central dynamical result and it is missing.
- Fix: add (a) and (c) at least; both are cheap on stored networks.

M6. The animal predictions are weak, and two can be tested on data the author already holds.
- P3 (translation): Duvelle et al. 2021 report a different map for each box. Independent maps give orthogonal room differences, the paper's own hidden-state signature (exact observer -0.014). The existing data may already falsify P3 for CA1. Also the step-0 translation fraction (0.82-0.89) and untrained leaky cells (0.99) make "rigid translation" close to a default, so the prediction does not separate trained from untrained networks. Compute the translation fraction on Harland and Duvelle rate maps at matched poses now.
- P1: repetition not declining with exposure is already contradicted for grid cells (Carpenter 2015, cited by the author), and "matched entry histories" is not operational for rats whose entry paths differ by compartment position.
- P2: the falsifier ("identity stays the same in both conditions") can be absorbed by the input-mismatch escape the paper keeps open (odour, distal cues). Duvelle has 29 days; across-day change of identity in an untasked foraging rat is testable now and is the direct check of "fades across days when no task pays".
- Fix: run the two in-hand tests; state for each prediction which model result would also fail if the animal falsifier fires.

M7. The random-bit control (H6a) is weaker than its role in the argument.
- The bit enters as an input pulse at entry; the room enters as a view several steps earlier. The bit gap (0.62 to 0.77) is about 5x smaller than the room gap and close to the 0.5 bar. The room is not known on paths that start inside a room (report accuracy 0.573 to 0.680) while the bit is always known. The paper states these limits (l.~67-71), then generalises to "whatever the variable is" (Discussion l.172-173) and to "any held variable" (abstract). Two binary variables in one maze, one cell type and one optimiser do not license "any".
- Fix: input-matched bit (given as a corridor view, several steps before entry, same delay), gap-matched comparison, and a third variable (for example, ternary, or a continuous variable) before "any".

MINOR CONCERNS
- m1. Jargon for a neuroscience reader: "fold", "quotient", "off-quotient mass", "flip/axis/const", "distinct share", "forbidden-merge index", "planted-code gate". Define each once in plain terms in Results, not only in Methods. "Fold" and "quotient" carry most of the paper; a one-panel worked example with numbers would help.
- m2. Fig. 2c draws the pre-kill sweep and puts the kill in a "Not drawn" sentence. Draw the width curve (500 to 8,000 units) with the trained band; it is the main result now.
- m3. Fig. 2d: zero is plotted at 0.001 on a log axis; hexagonal RNN values (about 0.06-0.085) sit close to the instrument floor (0.006-0.030) and the observer and CSCG lie inside the same band; say so in the caption. No step-0 or LEAK points.
- m4. Fig. 3b: two end points joined by lines imply a time course that was not measured; use paired points without lines.
- m5. Fig. 5 mixes three estimators with different scales (partner fraction, identity strength that can exceed 1, 4-way accuracy, scaled door decoder). Panel d sits beside rat panels and invites a cross-species read that the failed matched estimator forbids. Separate it or add a visual divider and a caption sentence.
- m6. Fig. 5a: rats 5411 (3 tests) and 5405 (8 tests) count toward "8 of 9 above shuffle"; with 3 tests the shuffle limit is not meaningful. Report the count with a minimum-test rule.
- m7. Fig. 4b: log x-axis from 1e-5 with "values below 1e-5 drawn at the axis" hides that most non-held arms are exact zeros; a linear axis with a break is easier to read.
- m8. "Registered before training" for H1 is true for the world set, but the scoring rule (ledger 139) was written after the networks existed and was changed after a gate failure (8 of 9 to every gated world). The Intro sentence "Only H1 and H6 were tested on networks that did not exist" should add that the H1 scoring rule was not fixed with the world set.
- m9. Two-room networks use noise 0.03 and dropout 0.15; the C2 networks apparently do not. State whether the twin and room results are comparable across this difference.
- m10. Single random-walk policy; rats do not random-walk. The time-since-entry structure of visits depends on policy; say how a rat-like policy would change the lag distribution in Fig. 5d.
- m11. "Use of AI tools" names a specific vendor and model in the manuscript. Follow the venue policy and the author's own disclosure wording.
- m12. Low et al. 2023 is an entorhinal grid-cell result; the paper sometimes reads it as a hippocampal place-cell geometry (Prediction 3 says "CA1 or entorhinal"). Keep the regions separate.

WHAT IS NEW VS PRIOR WORK
- Not new: that sequence learners separate aliased observations by history (TEM, Whittington 2020; CSCG, George 2021, Raju 2024); that predictive RNNs form place-like maps whose form depends on horizon and masking (Levenstein 2024; Recanatesi 2021); that untrained recurrent networks organise states by input history (Tino 2004; reservoir computing); that report-trained RNNs remap between aligned manifolds (Low 2023); that supervised localisation pays for position (Kanitscheider and Fiete 2016); remapping as latent-state inference (Sanders 2020).
- New, and the real contribution: an exact-observer reference that states which merges are possible, applied to trained, untrained, tuned-reservoir and competing learners on the same paths and readouts; the negative result that a wide untrained LESN matches the trained twin separation; the control that a random bit gives the same rigid translation as a room (generic geometry of a held binary variable, if it survives an input-matched version); the observation that prediction-only training erases a room held by untrained leaky cells. The candour about failed instruments and killed claims is unusual and valuable.
- What the paper does not yet deliver: any link from network dynamics to neural recordings beyond descriptive per-rat counts, and any learning principle that an untrained control does not also show.

VERDICT
Major revision. The measurement framework and the controls are worth publishing, and the handling of the ESN kill in the Results is correct and honest. But the headline frame (prediction "leaves out" the context; rats hold what learners drop; "learning principles") is not supported: the optimal predictor holds the room, the rat comparison is unmatched on world, input, estimator and time base, the Duvelle registered verdict (decay) is replaced by a post hoc correction without disclosure, and the principles mostly lack an untrained control that could have failed. Report ledger 141 amendment 3, add lag-resolved and perturbation dynamics, run the rat-trajectory-matched model comparison, and retitle around what was measured.

NUMBERS CHECKED
- 0.70 of distance (LEAK): (0.827-0.5)/(0.968-0.5) = 0.699. Correct.
- H2 difference 0.141 = 0.968 - 0.827. Correct.
- Harland excess 0.237 = 0.323 - 0.086. Correct; matches ledger 138 C1.
- LESN width medians and bar (0.948, 0.951-0.953 at 4,000, 0.958-0.961 at 8,000): match ledger 141 amendment 2.
- WRONG/IMPRECISE: "8 to 16 times the trained width to reach the trained value" (main l.266-267, abstract l.48). At 8x the medians cross the bar, not the trained value; only 16x reaches it.
- INCOMPLETE: Duvelle change. Paper gives only the post hoc -0.026 [-0.065, 0.013]; the registered statistic (ledger 131) was -0.062, t-CI [-0.109, -0.014], negative in 5 of 5 rats, verdict DECAY.
- OVERSTATED: "Training is rich" (Intro l.113) against the registered counts rich 4 / intermediate 13 of 17 conditions (26 of 85 networks).
- NOT REPORTED: F_q, the second clause of the registered H1 rule.
- STALE RELATIVE TO LEDGER: ledger 141 amendment 3 (fresh paths, PCA-500/RP-500, LESN quotient test) is registered (08:55Z) and not mentioned; its results are not on disk yet.
```

#### A14. Blind review, Levenstein style

Source: `~/symm/results/project7/overnight_20261130/review_v3/levenstein.txt`

```text
Referee report: "What prediction builds into a cognitive map, and what it leaves out" (review_v3, main.tex and supplementary.tex)
Reviewer lens: predictive RNNs of hippocampus (pRNN), sequence prediction and cognitive maps, representational geometry, model-building as theory.
Date: 2026-11-30

======================================================================
SUMMARY (5 lines)
======================================================================
1. The authors train the pRNN_th of Levenstein et al. (2024) in aliased gridworlds with an exact Bayesian observer and split the trained geometry into four sources: input, untrained architecture, predictive objective and a report objective.
2. Trained networks merge poses with identical input histories and separate the half-turn twins (0.968), but an untrained leaky echo state network matches the separation at 8,000 units, so the claim that learning is needed is withdrawn and a width-efficiency claim replaces it.
3. Training is reported as non-lazy, with cross-seed convergence (CKA 0.661 to 0.977). The registered linear-theory prediction fails (6 of 85), and both geometry instruments fail their known answers (global geometry, local spacing).
4. Networks trained only to predict lose a room 50 or more steps after the cue, and so do EM-fitted CSCGs. A report head holds the room as a rigid translation of one map, and a held random bit takes the same geometry.
5. Rats in two public data sets hold compartment identity. The authors conclude that prediction builds the map up to what input histories cannot separate, and that a held context needs a further signal.

======================================================================
MAJOR CONCERNS (ranked)
======================================================================

M1. After the ledger 141 kill, the paper has no positive result that it credits to predictive learning, and its framing still implies that it does.
  Claim: "Learning to predict the next view merges the poses that input histories cannot separate" (heading of Results section 2, and Fig. 2 title). Intro: "it does so in fewer units than any untrained reservoir needs". Abstract: "Predictive learning builds the map up to what input histories cannot separate".
  Why weak:
  (a) The merge half is forced. Under axis/const, any function of the input history merges the twins (the paper cites the lemma). The merge is a theorem, not a finding about learning.
  (b) The separation half is now matched by an untrained LESN (0.961 against 0.961). What remains is "500 trained units against 4,000 to 8,000 untrained units with a linear readout". This is an efficiency statement about a readout. It is not a statement about the map, and it has no stated consequence for hippocampus, which does not lack units.
  (c) The width claim has not passed its own confirmation. The best cell was selected on the held-out paths, and the fresh-path run on paths 320 to 399 has not run. The decoder also changed from 5 decoders to 4 streaming ridge decoders.
  (d) The obvious alternative is untested: a learned 500-dimensional projection of a fixed wide reservoir. The cleanest version trains only a linear readout of a fixed LESN to predict the next views (reservoir computing) and then reads the twin label from a 500-unit bottleneck. If this closes the gap, recurrent weight learning adds nothing to the separation. The paper names this test (lines 268 to 270) but does not run it. "Any untrained reservoir" in the Intro covers two families (LEAK, LESN) and no learned compression.
  (e) The 0.961 has no ceiling. The exact observer's twin accuracy under flip on the same steps 20 to 189 is not reported, so "0.961" and "0.951" cannot be read as fractions of what the input allows.
  Location: Abstract lines 45 to 49 and 53 to 55; Intro lines 110 to 113; Results lines 189, 249 to 270 and 289 to 295; Fig. 2 title and panel c; Discussion lines 190 to 193.
  Fixing test or rewrite: (i) Run the fresh-path confirmation (paths 320 to 399, LESN 4,000 and 8,000, s = 100). (ii) Run PCA-500 and trained-linear-500 compressions of an 8,000-unit LESN, plus a reservoir trained only at its readout on the same next-view loss, and read the twin label. (iii) Report the exact observer's twin accuracy. (iv) Retitle Section 2 and Fig. 2 so that the learner-independent principle (merge what histories cannot separate) is stated as a property of the input, met by the RNN, the observer, the CSCG and wide reservoirs. Remove "Predictive learning builds the map" from the abstract's last sentence, or qualify it with the width condition.

M2. The four-sources decomposition does not hold up as a decomposition. The "untrained architecture" source is one point in hyperparameter space, and the paper's own data contradict its summary of that source.
  Claim: Discussion lines 168 to 173: "The untrained architecture gives a long, unweighted input history that, on local measures, adds nothing over the input."
  Why weak:
  (a) "Untrained architecture" is measured on the network's own step-0 weights (twin 0.607, below LEAK 0.827). A tuned untrained LESN, which is also an untrained architecture, reaches the trained value. So the contribution of the untrained-architecture source depends on leak, spectral radius and input scale. It is not a fixed quantity that the paper can assign to one source. The step-0 network is a poorly tuned reservoir, and Tino's Markovian bias is a property of contractive maps with short memory. The successful LESN is a slow, long-memory integrator (a = 0.1), while a 16-step delay line fails (0.620). The citation explains the wrong case.
  (b) There is no additive partition. Each "source" is a separate baseline comparison on a different measure (twin decoder, retrieval, sRSA, off-quotient, gap). Nothing sums to the trained geometry. "Decomposition" and "split by source" (Discussion line 185) overstate what is measured.
  (c) The "long, unweighted history" reading conflicts with the registered measure. Ledger 136 registered exponential history embeddings g in {0.5, 0.8, 0.95} as M4. The best at step 0 was g = 0.8 in 17 of 17 conditions (results.json, Q2.best_hist_keys). That weighting favours recent inputs. The "unweighted" reading comes only from the post hoc lag-diagonal family. In that family c = 1.0 is the top of the grid {0.3 to 1.0}, so "best c = 1 in 17 of 17" is an edge optimum. Per network, the best c is 1.0 in 61 of 85 and 0.9 in 24 of 85 (explore.json E1, recounted). After training, the CKA curves are flat: for example, g1_box_18 gives 0.449 / 0.454 / 0.450 at c = 0.5 / 0.7 / 0.8. "Weights recent inputs more" rests on differences of about 0.005 in CKA.
  (d) A long unweighted history at step 0 does not fit a step-0 twin accuracy of 0.607. A long history would separate the twins well.
  Location: Intro lines 97 to 101; Results lines 356 to 364 and 383 to 385; Discussion lines 168 to 173; Fig. 3d.
  Fixing test or rewrite: Recast the "untrained architecture" source as a family that is swept and reported as a curve (accuracy against leak, spectral radius and width), with the step-0 pRNN marked as one point. Drop "unweighted" from the Discussion, or extend the lag grid above c = 1 and report the registered exponential result next to it. Replace "decomposition" with "comparison against baselines for each source".

M3. The geometry story after the nulls does not hold together. A failed instrument is used to support a positive statement.
  Claim: Section heading at main.tex line 389 ("Local spacing ... stays at or below the view metric of its input"). Line 8 of the second half: "As measured, local spacing is a property of the input; training moves the code toward the input's own view metric." Discussion line 168: "The input gives the local spacing."
  Why weak: The view-change coefficient failed 2 of 5 known answers. It failed the planted view-density code (0.216 against the bar 0.3) and the planted place code (24 of 36). It also saturates: a 50/50 mixture reads 0.876, above the trained median of 0.834. An instrument that cannot detect a view-density code and saturates near the trained value cannot support "the input gives the spacing", and it cannot show that training moves the code toward the view metric. The correct statement is "not measurable with this instrument". With no valid global-geometry instrument and no valid spacing instrument, the only validated geometry readouts are linear CKA, the twin decoder, off-quotient mass and the pose atlas. None of these addresses the map's metric. The title promises "what prediction builds into a cognitive map", and the paper does not measure the map's geometry.
  The cross-seed convergence (0.661 to 0.977) is the only remaining positive geometry result. It has no input-driven control: what is the cross-seed CKA of tuned LESNs, or of the trained networks against the best LESN? Linear CKA is also dominated by the top principal components, which reconstruct the current view. Convergence may reflect a shared view code, not a shared map.
  Location: main.tex lines 389 to 401 and lines 1 to 11 of the second half; Discussion lines 168 to 173; Fig. 3e; abstract lines 49 to 51.
  Fixing test or rewrite: Rewrite H5 and the Discussion to say "not determined; instrument failed". Remove the local-spacing clause from the abstract and from the section heading. Add cross-seed and trained-to-LESN CKA for the tuned reservoir, and CKA computed after the current-view subspace is projected out.

M4. "What prediction leaves out" (holding the room) is not separated from optimisation limits, so the title-level claim is not about the objective.
  Claim: Abstract line 51 and lines 53 to 55. Section 5 title. Discussion line 201: "Every model that learned from the inputs alone lost it."
  Why weak:
  (a) A CSCG started at the true graph keeps the room at epsilon 0.001 and 0.03. EM from random starts loses it. The paper itself concludes that this is "where EM ends ... not a demonstrated optimum". The likelihood of the sequence data therefore rewards holding, and the failure is in the learning procedure. The same reasoning applies to BPTT with k = 5 and truncation 200 in the RNN. The withdrawn list says that "gradient-reach accounts ... failed their tests", but no test in this version separates objective from optimiser for the RNN, for example by training it from an initialisation that holds the room. The leaky-cell result points the opposite way from the paper's framing: the untrained leaky cell holds the room (gap 4.09 to 4.83), and predictive training removes it. That is an active erasure by the objective or the optimiser. It is more interesting than "does not hold", and the paper calls the cell "uninformative".
  (b) The trained RNN at the door (0.021) does not differ from step 0 (0.019). "Prediction leaves it out" is not a learning effect in this test.
  (c) Raju et al. (2024) report that CSCGs separate aliased contexts with enough experience. The paper does not explain why its CSCG fits (2 clones per pose of each symbol, 800 paths, EM caps) lose the room, or whether the clone budget, the data size or Viterbi refinement changes the result. Without this, "every learner" is a statement about these fits.
  (d) The SF-room control is described as "given the room" (main.tex line 148 and Fig. 5d caption). The ledger 141 tail note (check of the SF-obs and SF-room values) shows that all 1,322 door anchors carry the label "neither". At the door, SF-room applies the shared corridor map and is not given the room. The sentence is wrong as written.
  Location: Abstract; Results lines 144 to 153; Fig. 5d; Discussion lines 199 to 212.
  Fixing test or rewrite: (i) Initialise the pRNN from a held-room solution (for example the report-trained weights with the head removed) and continue with prediction only. If the room decays, the objective does not support holding. If it stays, the loss of the room is an optimisation result. (ii) Run CSCG with more clones and more data, plus Viterbi refinement as in George et al. (2021). (iii) Correct the SF-room sentence. (iv) Retitle to "what next-view prediction trained by BPTT/EM from random starts did not hold in these worlds", or run (i).

M5. The rat comparison is not on the same worlds, the same lags or the same inputs, so it cannot carry a learning-principle conclusion.
  Claim: "Rats hold the compartment identity that every learner trained on the inputs alone drops" (abstract, section title, Discussion).
  Why weak: The models were never run in the Harland four-compartment parallel and radial layouts or in the Duvelle four-box layout. They were run in a two-room 6 x 6 maze. Model loss is scored 51 to 100 steps after the last differing view at the door. Rat holding is scored by time-since-entry bins, with no matched lag from the last distinguishing cue. Rats may receive odour, distal and self-motion cues that the models lack (the paper says so). The matched estimator failed its gate. The grid-cell contrary evidence (Carpenter et al., 2015) is noted only in passing. The paper also predicts parallel-but-not-radial repetition (Grieves et al., 2016) but does not simulate radial layouts.
  Location: Section 5; Predictions 1 and 2; abstract line 53.
  Fixing test or rewrite: Train or evaluate the models in replicas of the Harland parallel and radial geometries with a rat-like entry policy. Score holding as a function of steps since the last distinguishing input, and report model repetition in the same layouts. Until then, state the rat result as "rats hold identity in these data sets", with no claim of a mismatch at the level of learning principles.

M6. The report-head result is narrow and its "learning principle" is close to tautological.
  Claim: "holding a variable needs an objective that asks for it", and "aligned context maps ... are the generic geometry of a held binary variable" (lines 90 to 92 of the second half).
  Why weak: A head trained to report X makes X decodable by construction. The novel half is the genericity of the rigid translation. It rests on one bit arm (n = 5) in one maze. The bit gap (0.62 to 0.77) sits just above the 0.5 bar. The bit and room arms are not input-matched. Untrained networks already give translation fractions of 0.82 to 0.89, so the 0.95 bar is close to the default for small offsets. The comparison against hidden-state models separates code formats (distributed against localist), as the authors state. It does not separate learning rules. Generalising from this to "any held variable" and to Prediction 3 for animals is not justified.
  Location: Section 4; Discussion lines 204 to 207; Prediction 3.
  Fixing test or rewrite: Add an input-matched bit arm (bit given by a corridor view several steps before entry, like the room). Add a bit arm with a larger gap, a second maze, and a translation-fraction null computed from step-0 networks at matched gap. Then state the claim as "in this maze and cell".

M7. Prior work: the merge principle is established, and the paper's terms are not tied to it.
  Claim: "We call the network's mapping ... the fold, and ... the quotient" (Intro lines 100 to 102). "What this paper adds is the measurement" (Discussion line 182).
  Why weak: "Merge histories with identical conditional futures" is the causal-state equivalence of computational mechanics (Shalizi and Crutchfield, 2001) and the basis of predictive state representations (Littman, Sutton and Singh, 2002). It is also a bisimulation quotient. Belief-state geometry in sequence-trained networks was measured directly by Shai et al. (2024). None of these is cited. The paper uses the Levenstein pRNN unchanged. Levenstein et al. (2024) already showed that the masked, rollout-trained pRNN builds a history-dependent map from egocentric views. Raju et al. (2024) already showed that clone-structured sequence learning separates aliased egocentric observations and accounts for repetition and remapping. The new content is the comparison with the exact observer and with tuned untrained filters. After M1, that comparison mostly shows that the untrained filters can match the trained network.
  Location: Intro lines 97 to 108; Discussion lines 175 to 188.
  Fixing test or rewrite: Cite the causal-state, PSR and belief-state literature. Use "causal state" or "belief state" where it fits, and keep "fold" only as defined shorthand. State the contribution as the measurement against an exact observer and tuned reservoirs.

M8. H1 coverage and confirmatory status are overstated.
  Claim: "Only H1 and H6 were tested on networks that did not exist when the rule was written" (line 124). H1: "In every world ..." (line 129).
  Why weak:
  (a) The Y1 registration states "off-quotient mass <= 0.1 everywhere" over 35 worlds, 3 of them noisy. The file that ledger 139 reads (part1_20261120/networks/Y1_final.jsonl) holds 18 of the 35 worlds. Ledger 139 scores 10 of them and states "In the other Y1 worlds off_quotient is 0 by construction". That statement is false for several registered worlds where G_q is trivial and the arena group is not. Examples are Y1_s2_full, Y1_s2_harmonic1, Y1_s4_full, Y1_hexC2_harmonic1 and the noisy Y1_s2_harmonic1_noisy. In each of them the heading signal breaks every arena rotation, so off-quotient mass is defined and can be non-zero. Y1_s2_full has trained networks (it is a ledger 136 condition) but has no off-quotient score.
  (b) As registered ("everywhere"), H1 failed, because the noisy world reads 0.283. The scoring rule (8 of 9, then "every gated world") was written in ledger 139 after the networks had been scored, and it was changed after the gate failed.
  (c) In hexagonal C6 worlds the RNN reads 0.06 to 0.087 against observer values of 0.000 to 0.047. The 0.1 bar does not separate "same merges as the observer" from three times the observer's error.
  Location: lines 122 to 131 and 272 to 287; Table S1 row H1.
  Fixing test or rewrite: Score every registered world with trained networks, including the two other noisy worlds. List the registered worlds that were never trained. State H1 as "failed as registered; met in the 8 gated noise-free worlds under a rule written after scoring". Report the RNN-to-observer difference per world, not only the 0.1 bar.

======================================================================
MINOR CONCERNS
======================================================================
m1. Abstract line 48 and line 266: "reached the trained value only at 4,000 to 8,000 units ... needs 8 to 16 times the trained width to reach the trained value". At 4,000 units the LESN medians are 0.951 to 0.953 against a trained 0.961. They reach the bar (T - 2 SD = 0.948), not the trained value. Only N = 8,000, s = 100 reaches 0.961. Write "reached the registered bar at 4,000 units and the trained value at 8,000 units".
m2. Intro line 113: "Training is rich". By the registered classification, 59 of 85 networks and 13 of 17 conditions are intermediate, and only 26 of 85 are rich. Write "Training is not lazy". The "learning principle" sentence on line 383 ("rich feature learning") has the same problem.
m3. Kernel-target alignment with the next view ends where it started (0.279 to 0.278). For a network trained on a next-view loss, this says that linear CKA against the one-step target is the wrong target measure, since the loss is a 5-step rollout. The "intermediate" category is built on this measure. Discuss the measure, or use the full rollout target.
m4. The abstract mixes decoders and path sets. It gives 0.968 (5 decoders, development paths), while the kill test uses 0.963 (held-out) and 0.961 (ridge only). State which value goes with which test.
m5. Fig. 2c draws the kill test that survived and leaves out the one that killed the claim ("Not drawn"). Draw the width curve (ledger 141, amendment 2, fig_width.pdf). It is the main result of the section.
m6. Fig. 5d: "SF with one map per room, given the room" is wrong at the door anchors (see M4d).
m7. Line 51 of the abstract: "0 of 20" counts the fresh plain arms only. The prediction-only leaky and GRU arms (0 of 5 each) and the 8 ledger 47 networks are not counted. State the denominator.
m8. Abstract: "every learner trained on the inputs alone lost". One CSCG fit is partial (23 of 24 lose). Write "23 of 24 CSCG fits".
m9. Room-report accuracy is 0.573 to 0.680, and "what the logged value averages over was not checked" (Fig. S3c). Check it before the arm is used as the validity reference for H6.
m10. Discussion line 190: the claim that the reservoir result is "consistent with the Markovian architectural bias" is not apt. The successful reservoir is a slow integrator, and the short-memory delay line fails (see M2a).
m11. The 85 networks share 25 initialisations. Counts such as "85 of 85" in Section S4 should be given per initialisation everywhere, not only in the last sentence.
m12. Table S1, row H3: the width-matched run was "added after stage-3 rows were seen". State this in the main text, where the 500-unit gap (0.078) is now the surviving claim.
m13. Use of AI tools: the statement is the author's choice and the venue's. No change requested, but the exact wording should follow bioRxiv policy.

======================================================================
WHAT IS NEW AGAINST PRIOR WORK
======================================================================
- Against Levenstein et al. (2024): same architecture, same loss and same masking. New here are an exact observer for every world and a family of controlled heading-signal symmetries. The paper also measures which aliased poses are merged, against tuned untrained filters. The answer to "what does the trained pRNN add over a random wide recurrent network" is now "the same linear separation in about 1/8 to 1/16 of the units", pending fresh-path confirmation and a learned-compression control. That is a modest and honest result. It is not a theory of hippocampal map formation.
- Against Raju et al. (2024) / George et al. (2021): EM-fitted CSCGs make the same merges as the RNN in the symmetric arenas and lose the room from random starts. The true-graph start keeps the room. This is a useful negative result about CSCG learning at these data sizes, but the paper does not reconcile it with Raju et al.
- Against Low et al. (2023): the rigid-translation geometry of held context also appears for an arbitrary held bit, in one maze. This is the most novel observation, and it is under-controlled (M6).
- Methodologically, the known-answer gating of every instrument, the preserved failed instruments and the withdrawn-claims list are better practice than most of the field. The paper's honesty about its nulls is its strongest feature.

======================================================================
HANDLING OF THE LEDGER 141 AMENDMENT 2 RESULT (untrained 4,000 to 8,000-unit LESN)
======================================================================
Partly correct. The abstract, the Results text (lines 257 to 270), the Fig. 2c caption and the Limits all state the kill, the width ratio, the selection on held-out paths and the missing fresh-path confirmation. These are the right disclosures. The handling is incomplete in four places:
(1) The section heading, the Fig. 2 title, the Intro "Five results" paragraph and the final abstract sentence still credit predictive learning with the separation.
(2) Fig. 2c does not draw the kill.
(3) The Discussion's four-source summary ("the untrained architecture ... adds nothing over the input") contradicts the kill.
(4) The abstract overstates the 4,000-unit result (m1).
The replacement claim, width efficiency, is itself not tested against its strongest alternative, a learned low-dimensional readout of an untrained reservoir (M1d). The paper should run that test or present width efficiency as a hypothesis.

======================================================================
NUMBERS CHECKED
======================================================================
Correct (recounted from the named files):
- LEAK covers 0.70 of the distance from chance to trained: (0.827 - 0.5) / (0.968 - 0.5) = 0.699.
- Ledger 141 amendment 2 values: trained 0.961, SD 0.0066, bar 0.948. LESN medians by width and LEAK 0.930 at 8,000 units match the ledger text.
- Ledger 68 translation fractions at width 500: 0.974 to 0.981 (pose_atlas.csv, arrival, room-report rows). Medians by width: 0.971 (250), 0.978 (500), 0.972 (1,000). Overall range 0.964 to 0.981, n = 15.
- Ledger 136 results.json: lazy/rich/intermediate 0/26/59 networks and 0/4/13 conditions. Weight change 1.22 / 2.15 / 14.3. CKA to init 0.364. KTA 0.279 to 0.278. Cross-seed CKA 0.661 to 0.977. P3a 6 of 85. Q4 Spearman values -0.855 / -0.952.
- Best lag weight c (explore.json E1): step 0, c = 1.0 in 17 of 17 conditions. Final, c = 0.7 in 11, 0.5 in 4 and 0.8 in 2 conditions. Correct as counted, but c = 1.0 is the top of the grid (M2c).
- Y1_final.jsonl: RNN off-quotient medians 0.0076 (s4_harmonic1) to 0.085 (hexC6_harmonic1) in the 8 gated worlds. Noisy world 0.283.

Wrong or misleading:
- "reached the trained value ... at 4,000 to 8,000 units" (abstract) and "8 to 16 times the trained width to reach the trained value" (line 266). At 4,000 units the LESN reaches the bar (0.951 to 0.953), not the trained value (0.961) (m1).
- "Training is rich" (Intro line 113). The registered majority is intermediate (13 of 17 conditions) (m2).
- "long, unweighted input history" at step 0. The registered history embedding chose g = 0.8 in 17 of 17 conditions, and the lag-diagonal c = 1 is a grid edge. Per network, the best c is 0.9 in 24 of 85 (M2c).
- "successor features with one map per room, which are given the room" (line 148 and Fig. 5d). At the door anchors, the room label is "neither" (ledger 141 tail note) (M4d).
- Ledger 139 ("In the other Y1 worlds off_quotient is 0 by construction") is false for registered worlds with a trivial G_q and a non-trivial arena group. Y1_s2_full has trained networks but no off-quotient score (M8a).

======================================================================
VERDICT
======================================================================
Major revision. The paper is honest and well instrumented, but after its own nulls and the reservoir kill it does not yet state a learning principle that it has shown. The defensible content today has three parts. First, a learner-independent merge principle that is a property of the input and is already established. Second, an unconfirmed width-efficiency advantage of trained over untrained recurrent networks. Third, a narrow observation that any held bit takes a rigid-translation geometry in one maze. To become a contribution beyond Levenstein et al. (2024) and Raju et al. (2024), the paper needs four things:
(i) The fresh-path confirmation and the learned-compression control for the width claim.
(ii) A test that separates the predictive objective from the optimiser for the loss of the room (a prediction-only continuation from a held-room initialisation, and better-fitted CSCGs).
(iii) Removal of every geometry statement that rests on a failed instrument.
(iv) Rat comparisons run in replicas of the rat layouts.
Without (ii), the title's "what it leaves out" is not supported.
```

#### A15. R1-R5 development program of 29 November (partly superseded by ledger 136-142 and claims_v4)

Source: `~/symm/results/project7/planning_20261129/develop/R1_R5_program.txt`

```text
R1-R5 EVIDENCE ATLAS AND DEVELOPMENT PROGRAM (2026-11-30; read-only; no repo, ledger or paper edits)
Scope source: EXPERIMENT_LEDGER.md section 134 (owner decision, 2026-11-30).
Sources: the ledger, RESULTS_AND_IDEAS.md, PROGRAM.md, version B, the git log, read-only checks on
cpu-angad, and (revision 2) the restored inputs plan/review/*.txt, plan/lit/L1-L3, animal_survey.txt and
analysis_map.txt. These are the last Write versions; later Edits are missing. Reviewer and literature
lines were extracted by two read-only agents; I re-read 7 cited lines against the files. "rev:n" =
plan/review/rev.txt line n. Literature sources marked [abs] were read at abstract level only in the briefs.
Notation: "L n" = ledger section n (line number where a section number repeats). "RI" = RESULTS_AND_IDEAS.md.
Recomputed today = numbers I recounted from the named file in this session.
Instrument status codes: V = validated on a planted answer AND an untrained network; P = planted answer
only; N = not validated; F = failed validation.
Cost basis: one 500-unit recurrent network, 80,000 updates, is about 0.03 GPU-hours (15 networks = 0.42
GPU-hours, L 31 line 2843); 1 x RTX 4090 at about $0.41/hour (L 131 line 6735). PPO runs: 35 PPO/random
runs, about 95M environment steps, quoted $1.10, that is about 0.08 GPU-h per run (L 124). Transformer cost of 3x a
   recurrent network is
an assumption, not measured.

== R1. THE REPRESENTATION IS THE QUOTIENT OF SPACE BY WHAT THE INPUTS CANNOT DISTINGUISH (THE FOLD) ==
1. Statement. Under perceptual aliasing, the trained population code maps poses that the input stream
cannot distinguish (orbits of the input-symmetry group K) to one state, so the state space is a map of
the quotient X/K, and next-view prediction separates poses whose futures differ.
2. Evidence atlas.
- C2 matched pair: flip 0.952, axis 0.501, full 0.967, const 0.502; n = 10 networks each; unit network; path-held-out
  block decoder (RI 2.1, j1_main/phase_block_s2.csv; L 2.1). Decoder: V (leak mechanism, RI 2.6), with low power near
  a ceiling of 0.55 (reads 0.505-0.514, n = 4).
- Exact fold: mirrored paths give identical states, max difference 0.000, n = 10 per signal (RI 2.1, j1_main/e1/).
  Exact identity; no instrument needed.
- C4 group floors: const 0.248 against 1/4 (t = -1.36, p = 0.22, n = 8); axis 0.472 against 1/2 (RI 2.1,
  j1_main/phase_block_s4.csv). Forced by the theorem; not a measurement of learning.
- Annulus: full 0.983, parity 0.935, axis 0.492, const 0.494; n = 6 (RI 2.1). Decoder V.
- Theorem (version B main.tex:180-189): any network and any weights give 1/|K| on the hidden label.
- Current-input limit (L 41 line 4682; L 53 line 4897): C2 flip input-only limit 0.936; networks 0.984 [0.982, 0.986]
  with all positions seen; share of the input-to-history gap 0.754 [0.737, 0.770]; n = 10. C1 axis share 0.943, n =
  10. Exact reference (forward filter): V.
- Equal-future classes and the objective (L 55 line 4908): distinct share at k = 0 is 0.0000 in 6 of 6; k = 1 flip
  0.193-0.197; k = 5 flip 0.236-0.250, full 0.358-0.380; step 0 flip 0.035-0.055; n = 3 per cell; one arena. Measure:
  N (no planted check recorded).
- Forbidden merges (L 33 line 3058; Y1 hexagonal worlds): step 0 merges identical-input poses exactly (required index
  0.97-1.04) and heading-distinguished poses partly (0.02-0.62); training removes the forbidden merges,
  hexC2_harmonic3 -0.582 [-0.628, -0.536], n = 5; registered rule 81 of 86 networks pass. Index read against step 0:
  V.
- Untrained off-quotient mass 0.62 (C2, n = 3) (L 31 line 2847).
- Quotient metric (L 81): registered A not supported (expected H in 4 of 8 worlds; hexagonal planted check F).
  Factorial (iii) FAILS: a half-turn compass in an asymmetric arena gives the half-turn metric (D2 0.57 against D1
  0.21; 5 of 5 seeds, 2 cohorts). Planted pure codes: P.
- Forgetting by symmetry (L 84 D): twin displacement decays at the same-pose rate under const and axis (-0.19 against
  -0.19); no learned symmetry-specific filter. Planted: P.
- Global map geometry (L 100 T1): Isomap-Procrustes R2 0.957 (C1 full) against 0.287 (C4), 5 of 5; planted ceiling
  0.99. F: misses a known 2-D attractor map (0.19, L 105 battery; see R2).
- Single-unit level (L 2.15): extra fields at the translated twin 0.844 [0.826, 0.897] against placement shuffle
  0.266, n = 8 networks; classifier V (98 of 98 synthetic checks).
- Rooms (L 44 line 4765, replicate set, n = 8 per maze): repetition translated 0.997, rotated -0.201 in the half-turn
  frame; compass frame 0.836 [0.778, 0.888] (L 61 line 4957).
- Architectures (RI 2.7 item 10; checks/L1/l1_verdicts.txt): fold 42 of 42 in GRU, LSTM, transformer; lift prediction
  failed 17 of 30 (GRU parity 1 of 5, LSTM 2 of 5, transformer 0 of 10, 0.492 under full). GRU and LSTM had not
  converged (version B main.tex:480-485).
- Structure learner (L 38 line 4061): CSCG repetition 0.086 against RNN 0.849 in the compartment task.
- Animal, HD invariance (commit 6d97075, 2026-07-11; Report/data/hockeimer_summary.csv): same-orientation field pairs
  DI correlation r = +0.23, 120 fields, 5 rats. TRACE GAP: no ledger section; not recounted.
3. Evidence against and strongest alternative.
- The fold under axis and const is forced by the theorem for any weights. It is not a learned result.
- Current input explains most of the separation. The C2 flip input-only limit is 0.936 against 0.952 (strict decoder)
  and 0.984 (positions seen). Trained state variance is 0.89-0.90 pose (L 84 A1). Current-input variance share is
  0.784 trained against 0.258 at step 0, over 3,836 networks (L 57). About 90% of variance is position, heading and
  last move (L 98 latent).
- Any input-driven model folds without learning. A boundary-vector-cell bank gives identical responses in identical
  rooms. No BVC or raw-input geometry baseline has run on the R1 metrics. TRACE GAP.
- L 81 (iii): the geometry follows the compass invariance where the arena landmarks could separate the poses. The
  inputs distinguish them, but the code folds partly.
- Strongest alternative: the state is a contracting filter of the recent input suffix (Markovian architectural bias,
  Tino, Cernansky and Benuskova 2004, L 84 F). The quotient is then a property of the input, and prediction adds only
  a small history term.
3b. Reviewer objections (C = covered by the program, NEW = item added below).
- fiete:31-46, levenstein:37-49, rajan:93-105, peyrache:168-176, fairhall:30-41: 0.501 is forced and 0.952 is near the
  input limit 0.936; add memoryless, untrained and CANN rows. C: R1.a (CANN rows added).
- richards:132-142: flip and axis also differ in turn reports. NEW R1.f.
- peyrache:168-180: no known HD population codes flip; mix full and axis. NEW R1.g.
- peyrache:60-78: heading is a clean one-hot input, not a landmark-anchored ring. NEW R1.h.
- fiete:72-99, peyrache:153-166, fairhall:131-146, fiete:85-88: fold and manifold instruments failed known answers;
  measure the fold within one path. C: R1.a gating rule; within-path measure in R1.b.
- fiete:123-138, fiete:127-129: landmark-corrected CANNs give the fold and repetition without learning; CANN-V keeps
  the room at 0.947. C: R1.a (CANN-PI and CANN-V rows; L 105 battery exists).
- fiete:140-152: headline values depend on the readout. C: R1.a reads every metric on a decoder grid; a contrast
  counts only if its sign holds in every cell.
- fiete:154-164: one learning rate, optimizer and width; no convergence. NEW R1.i.
- fiete:166-176, richards:106-118, fairhall:149-159, rajan:168-172, levenstein:149-151: "prediction, not
  reconstruction" rests on n = 3, and at k = 0 heading is irrelevant to the target. C: R1.c, with a reconstruction arm
  that has heading in the target and n = 5 per arm.
- levenstein:109-118: decodability is not retention; transformer 0.492 at lower loss. C: R1.b reads the decoder-free
  twin distance and a forecast-based measure beside every decoder.
- richards:177-184: "uses the past" rests on decoding, not use. NEW R1.j.
- fairhall:162-170: observer not matched to training noise. NEW R1.k.
- fiete:201-203, rajan:208: the theorem is Nguyen et al. 2023 Lemma 1 with the policy explicit. Writing: call it a
  lemma unless a counterexample policy separates the two.
- peyrache:223-230: uniform start never holds in rats. C: R5.b drives networks with rat trajectories; R1 metrics are
  read on those paths too.
- peyrache:139-146: "93% two-peaked" restates the 4-heading coding. Writing: drop it.
3c. Prior work that threatens novelty (lit = plan/lit).
- Hartley et al. 2000 (L1:119-124, opened): BVC fields need no learning and repeat in identical rooms.
- Skaggs 1995, Page and Jeffery 2018 (L1:42-48, 105-111) [abs]: Hebbian cue binding folds HD in identical
  compartments. Stachenfeld 2017 (L1:179-182) [abs]: SR merges states with equal transitions.
- George 2021 CSCG (L2:70-75) and Raju 2024 (L1:159-166) [abs]: sequence models split or merge aliased observations as
  the future requires; Raju adds a heading input. CSCG repetition 0.086 (L 38).
- Whittington 2020 TEM (L2:62-68, partial full text): separates aliased places by structural code.
- Sanders, Wilson and Gershman 2020 (L1:168-171): repetition against remapping as hidden-state inference.
- Kanitscheider and Fiete 2017 (L1:152-157, record only): supervised localization RNN under ambiguity.
- Levenstein et al. 2024 pRNN (L2:54-60, partial): same architecture and views; uses heading and speed.
- Curie's principle (version B main:913-914; richards:135): the symmetry contrast is expected.
Still new, conservatively: a measured within-path map of which poses a trained predictor merges, set
against the exact quotient and causal-state partitions, with the part beyond the current input and
beyond input-only models (BVC, CANN, ESN) quantified. The fold itself and the theorem are not new.
4. Depth ladder. Rung now: phenomenon and cause. The signal invariance (axis against flip) and the
target (k = 0, 1, 5) are manipulated. Mechanism: partly (contracting filter, L 84). Theory: theorem for
the hidden label; causal states for what prediction needs (agreement with the folded causal-state machine
ARI 0.42-0.54, L 2.9). Animal: repetition match (R5). Missing: the part of the geometry not forced by
the theorem or the current input; the objective result at n = 3 in one arena; converged non-pRNN
architectures; an input-only and BVC baseline.
5. Development program.
R1.a Input-only and BVC baselines on every R1 metric (decoder, distinct share, forbidden-merge index, quotient metric,
   Isomap R2): raw view and heading vector, leaky integrator of inputs, BVC bank, CANN-PI, CANN-V, ESN and LEAK (L
   105), step-0 network, all on a decoder grid. Stored networks, cpu-angad, free. Known answer: planted causal-state
   code and planted current-input code. Falsifier: a baseline reaches the trained value on any metric. Then R1 states
   only what that metric shows beyond the input.
R1.b Causal-state geometry at matched current input: for pairs with equal current input and different futures, the
   between-class distance against the within-class distance. Stored C1, C2, C4 networks, free. Known answer: planted
   causal-state code gives a ratio above 1, current-input code gives 1. Falsifier: ratio within 5% of 1 in at least 8
   of 10 networks per cell.
R1.c Objective generality, C2 axis and flip, 5 seeds each: reconstruction (k = 0), next view (k = 1), k = 5,
   contrastive next-view (InfoNCE), masked-view reconstruction. 5 x 2 x 5 = 50 networks, about 1.5 GPU-h ($0.62),
   Vast. Falsifier: a non-predictive loss (reconstruction or masked view) gives a distinct share within the prediction
   range. Then "prediction separates" goes.
R1.d Architecture generality to convergence: vanilla RNN, leaky RNN (CTRNN), GRU, LSTM, causal transformer; flip and
   axis; 5 seeds; same loss; train to a loss plateau. 50 networks, about 2.5 GPU-h ($1.03), Vast. Falsifier: a
   converged architecture keeps flip twins at or below the current- input limit (0.936).
R1.e RL agent: PPO + GRU in the C2 arena, flip and axis, 5 seeds, on the existing RL_for_pRNN seqarena code (L
   123-126). About 1.0 GPU-h ($0.41), Vast. Falsifier: the PPO state separates axis twins (the theorem forbids this
   unless the policy breaks the start-pose symmetry; this checks the code) or folds flip twins at the input limit.
R1.f Turn-report control: both arms get an explicit angular-velocity channel; C2; 5 seeds each; 10 networks, about 0.3
   GPU-h ($0.12). Falsifier: flip falls to or below the input limit 0.936.
R1.g Heading mixture: full and axis channels mixed at fractions 0, 0.2, 0.4, 0.6, 0.8, 1, with noise; 5 seeds; 30
   networks, about 0.9 GPU-h ($0.37). Falsifier: separation does not rise with the share of the symmetry-breaking
   channel.
R1.h Ring-attractor heading: replace the one-hot heading by a view-corrected ring attractor; C2; 5 seeds; about 0.3
   GPU-h ($0.12). Falsifier: the per-episode ring anchor does not predict the fold.
R1.i Hyperparameter grid: 3 learning rates x 2 widths x 3x training; flip and axis; 5 seeds; 60 networks, about 2.7
   GPU-h ($1.11). Falsifier: the flip-axis contrast changes sign in any cell.
R1.j History swap: replace the history component between twin paths and read the change in the network's own forecast.
   Stored, free. Known answer: memoryless network gives 0. Falsifier: forecast change not above an equal-norm random
   swap.
R1.k Noise-matched observer: forward filter with the training dropout and hidden noise. Free. Falsifier: the networks
   reach the matched ceiling (then the 0.754 gap is noise, not unused history).
6. Figure. Figure 2: (a) theorem and matched pair; (b) network against input limit against history ceiling; (c)
   distinct share by objective; (d) forbidden-merge index, step 0 against trained; (e) architecture and RL rows.

== R2. THE GEOMETRY IS PRESENT AT STEP 0, AND TRAINING REFINES IT ==
1. Statement. Before training, a random recurrent network driven by the inputs already merges
input-identical poses and has local spatial neighbourhood structure and field repetition; training
removes merges that the inputs forbid, may raise the global isometry (instrument unvalidated), and spreads the
code over more dimensions.
2. Evidence atlas.
- Identical-input merges exact at step 0 (0.97-1.04); heading-distinguished poses partly merged (0.02-0.62) (L 33 line
  3058). V.
- Place tuning at step 0: 0.742-0.876 of units by each unit's shift null, 70 of 70 networks (L 58). Pooled-threshold
  place fraction at step 0 0.030-0.104, final 0.666-0.990 (L 58): the two place criteria disagree by a factor of
  7.6-40.6. The word "emerge" is refused for every property (L 58).
- Repetition at step 0 (L 44 line 4765, replicate set, n = 8): translated 0.903 to 0.997; rotated 0.713 to -0.201;
  four rooms 0.832 to 0.993. Table S15 set (L 41): translated 0.929, rotated 0.746.
- Rotated rooms, two stages (RI 2.4): repetition 0.746 -> 0.975 (step 250) -> 0.139 (n = 8); separation 0.106 -> 0.011
  -> 0.398. Training first deepens the fold and then separates.
- Order by arena (RI 2.4): C2 separation before map (10 of 10); C4 map before separation (8 of 8).
- Local neighbourhoods (L 68): initial nearest-neighbour retrieval 70.8-88.9% against trained 100%; current views
  alone 75%; chance 9.52%. V.
- Global isometry (L 100 T1): Isomap R2 0.957 trained against 0.005 at step 0 (C1 full, 5 of 5); irregular 0.773
  against 0.010. UNVALIDATED (F). The gate used only a planted place code (0.99) and a random code (0.0002-0.0006). On
  the L 105 hand-built known answers (cpu-angad s105/battery_*.csv, read today), a view-corrected 2-D attractor whose
  wake place decoding is 0.99 in Y1 reads Isomap R2 0.19 (sRSA 0.656); CANN-PI 0.012; ESN 0.001; LEAK 0.003. Isomap
  misses a known 2-D map, so 0.005 at step 0 does not show that global geometry is absent. Gate: R2.g.
- sRSA over 1,366 networks (L 96): 0.297 trained, 0.180 step 0, 0.095 inputs. Participation ratio 19.4 against 13.4;
  top-2 share 0.35 against 0.61. sRSA scale: P (RI 2.6); not separated from the fold.
- Contraction is made by training: leading Jacobian modulus 0.848 trained against 1.033 at step 0; current-input
  variance share 0.784 against 0.258; 3,836 networks (L 57). Not validated (N).
- Pose share of variance 0.89-0.90 trained against 0.23-0.24 at step 0; same-pose history residual 0.0000 trained
  against 0.41 at step 0 (L 84 A1).
- Shared room-local map 0.80-0.87 trained against 0.11-0.25 at step 0; room-local decoding 0.9999 against 0.849 (L 131
  "Inside the map", line 6709).
- Quotient relation grows late (L 81): s2_full D1 0.47 and D2 0.10 at 4,683 updates; D2 0.43 at 80,000.
- Magnification follows views at step 0: coefficient 0.691 (R3). UNVALIDATED (N).
- Carpenter twin (L 38): repetition rises over training in 10 of 10 networks (rho 0.90-0.97).
- Flat-arena initialization study (L 14; RI 10.16): 36 instances, 48-unit network; the strongest identity prior starts
  best and ends below its weaker match. One arena, 600 updates.
3. Evidence against and strongest alternative.
- Markovian architectural bias: any contracting random RNN orders states by recent input suffix (Tino et al. 2004; L
  84 F says this geometry is owned by Tino et al.). Step-0 geometry is then a property of the architecture and the
  inputs, not a learning principle. Against this account at step 0: the untrained leading Jacobian modulus is 1.033 (L
  57), so the untrained network is not contracting. The bias account fits the trained networks better than the
  untrained ones.
- The claim holds for invariance and local structure only. Global isometry (0.005 -> 0.957, unvalidated), pose share
  (0.23 -> 0.90) and shared-map share (0.11-0.25 -> 0.80-0.87) are made by training.
- One initialization scheme in the symmetry networks. The init was not manipulated outside L 14.
- The rotated-room path is not monotone (0.746 -> 0.975 -> 0.139). "Refines" does not describe it.
3b. Reviewer objections. The reviews barely state R2; objections come from untrained baselines.
- fiete:231-234: report trained minus step 0 per structural claim, per network, with intervals. C: R2.a.
- fiete:109-110: step 0 decodes the relative twin better than trained networks (0.730); training removes passive
  history. NEW R2.f.
- levenstein:129-134, peyrache:100-102: untrained repetition 0.903, compass frame 0.979; use a random- feature filter.
  C: R2.a (ESN and LEAK rows from L 105).
- fiete:90: Isomap neighbour count differs (2 in S:1083, 8 in S:1105). C: R2.g fixes one value.
- fiete:54-55, fairhall:181-183, fairhall:223-225: leaky-cell and wall-change timing; out of scope (section c).
3c. Prior work.
- Hartley 2000 (L1:121): fields from inputs with no learning. Wills 2010 (survey:16, quoted): rat directional and
  place firing present on first exploration.
- Hermann and Lampinen 2020 (L2:129-130) [abs]: the feature most decodable at init is the one represented. Saxe 2014,
  2019 (L2:123-128) [abs]: modes separate in order of strength. Pezeshki 2021 (L2:131) [abs].
- Schaeffer, Khona and Fiete 2022 (L2:34-39) [abs]: emergence depends on implementation choices.
- Sun et al. 2025 (L3:86-93, excerpts): vanilla RNNs reach the decorrelated end state in a different order from mouse
  CA1; standard ANNs fail where a clone-structured model matches (peyrache:129-132).
- Tino et al. 2004 (fairhall:97): Markovian architectural bias. Dragoi and Tonegawa 2011: preplay.
Still new: a per-metric split, over about 3,000 stored networks with checkpoints, of which geometry the
untrained predictor already has and which training makes, with validated instruments, and an order of
separation compared with Sun et al. 2025 on their data.
4. Depth ladder. Rung now: phenomenon, measured on many metrics. Cause: not manipulated (no init sweep
in the symmetry worlds). Mechanism: none. Theory: Markovian bias (prior work, not ours). Animal: not
tested; candidate is the decorrelation over learning in Sun et al. 2025 (Nature 640:165; RI 10.2).
Missing: an init manipulation; a per-metric split of what step 0 gives and what training gives; the
order of separation compared with a validated training-signal measure.
5. Development program.
R2.a One geometry panel at every stored checkpoint (25-45 log-spaced checkpoints from step 0, about 3,000 networks, L
   45): local retrieval, Isomap R2, forbidden-merge index, quotient metric, sRSA, participation ratio. Stored, free.
   Known answer: planted codes and a random network with matched spectral radius. Falsifier for "present at step 0":
   the step-0 network adds nothing over the raw input on the invariance metrics (then the claim is about the input).
   Falsifier for "refines": rank correlation over worlds between step-0 and final geometry at or below 0.
R2.b Initialization manipulation: recurrent gain 0.5, 1.0, 1.5 and a near-identity init; C2 flip and a two-room maze;
   5 seeds; 4 x 2 x 5 = 40 networks, about 1.2 GPU-h ($0.49), Vast. Falsifier: the final geometry does not depend on
   step-0 geometry (final-to-final similarity across inits equals within- init similarity) -> "training refines the
   step-0 geometry" goes; "training finds the same end state" replaces it.
R2.c Architecture at step 0: the transformer has no contracting recurrence, so the Markovian account predicts no
   step-0 suffix geometry there. Stored L1 step-0 checkpoints if present, else part of R1.d. Free or $0. Falsifier:
   step-0 transformer geometry equals step-0 RNN geometry.
R2.d Order of separation against the training signal: in rotated rooms and Y1, rank pairs of poses by time to
   separate; predict the order from the step-0 projected gradient on each distinction. The projected gradient passed
   its known answer in deep linear networks (L 131 Test 1: slopes 0.979-1.022, G0 pass); a nonlinear-RNN known answer
   is still needed (planted two-mode RNN). Stored, free. Falsifier: Spearman of order against projected gradient at or
   below 0.
R2.e Animal at the level of a learning principle: Sun et al. 2025 report that hippocampal states start similar across
   aliased tracks and orthogonalize over learning, and that next-input-predicting RNNs, LSTMs and transformers do not
   orthogonalize (RI line 435). Compute the same orthogonalization index on our checkpoints. Free. Falsifier: our
   networks orthogonalize where Sun et al.'s predictive networks do not (then the comparison changes) or show no
   ordered decorrelation.
R2.f Passive history at step 0: relative-twin decoding of trained, step-0, LEAK and ESN codes against the memoryless
   floor at matched lags. Stored, free. Falsifier for "refines": trained below step 0 on history at every lag.
R2.g Instrument gating for R2: Isomap with one fixed neighbour count, sRSA and local retrieval on the L 105 hand-built
   known answers. Stored, free. Pass rule: CANN-V strong reads as a 2-D map in every arena. Until it passes, no R2
   sentence uses Isomap.
6. Figure. Figure 3: (a) step 0 against trained for each metric, split into "given by input and architecture" and
   "made by training"; (b) rotated-room trajectory with step 0; (c) init sweep; (d) order of separation against
   projected gradient; (e) orthogonalization index beside Sun et al. 2025.

== R3. LOCAL SPACING FOLLOWS THE RATE OF VIEW CHANGE ==
1. Statement. The local magnification of the population map (neural distance between neighbouring poses)
increases with the change of view between them, and training raises this dependence.
2. Evidence atlas.
- L 82 (2026-11-25): rank-regression coefficient of neighbour-step neural distance on view change, median over worlds
  0.834 trained against 0.691 at step 0; trained above step 0 in 35 of 36 worlds; 5 seeds per world, unit network; 180
  of 190 networks scored (10 G6 networks failed to rebuild). Recomputed today from
  project7_retention/reports/data/geometry_census.csv: 36 worlds, trained above step 0 in 35; 175 of 180 networks up;
  coefficient positive at step 0 in 36 of 36 worlds. Not independently recomputed in the ledger. Instrument: P only
  for bumps (positive near walls, 0.38); no planted view-metric known answer. Status N: 0.834 and 0.691 are both
  unvalidated.
- No sign-stable wall or openness effect on magnification (16 and 23 of 36) (L 82).
- Crossed worlds (L 85 C): test-world against train-world coefficients; P-C FAILS in 2 of 4 crossings; train and test
  view change correlate 0.82 and 0.94.
- Wall change (L 86 W1): spacing follows new views after 6,023-13,406 updates; blind stopping after 50-165 updates; n
  = 5.
- Predictive distance against view similarity (RI 10.18, citing L 31 and L 38): predictive distance does not beat view
  similarity; training lowers its partial correlation in 21 of 21 layouts.
- Forward against backward predictive geometry (L 75): backward model wins in 10 of 10 final networks and in 5 of 5
  initializations. Synthetic targets select their models: P.
- Field size and scene correlation (L 43): VOID in 4 of 6 families.
3. Evidence against and strongest alternative.
- The effect is present before training (0.691 at step 0, 36 of 36 positive; UNVALIDATED: no planted view-metric code,
  no raw-input value and no untrained known answer was run through the coefficient; the only planted check is the wall
  bump, 0.38). The strongest alternative is input geometry: a contracting filter of the views inherits the view
  metric. Training adds 0.143 in median coefficient.
- Prediction is not shown to add to view similarity (21 of 21 layouts, partial correlation falls).
- The coefficient has no planted known answer and no input-only baseline. View change and route change were not
  dissociated.
3b. Reviewer objections. No reviewer addresses R3 directly. fiete:77 and fairhall:138-139 ask that the
geometry instruments (Kruskal stress among them) be gated on planted codes. C: R3.a.
3c. Prior work. Stachenfeld 2017 (L2:79) [abs]: fields follow policy and structure under the SR, so any
spacing claim must exclude an SR account. Recanatesi 2021 (L2:50) [abs] and Gornet and Thomson 2024
(L2:95-99) [abs]: predictive latents reflect distance, no magnification analysis. Keinath, Epstein and
Balasubramanian 2018 (L1:203) [abs]: boundary-driven local grid distortion. Hartley 2000: a BVC bank has
its own spacing law. No source in the briefs links spacing to the rate of view change (abstracts only).
Still new, if R3.a and R3.b pass: training raises a view-change magnification law above what the inputs
and an SR or BVC model give, in worlds where view change and route change are dissociated.
4. Depth ladder. Rung now: phenomenon (descriptive, one architecture, one objective, 36 worlds). Cause:
not separated from the input metric. Mechanism: none. Theory: none stated; an efficient-coding account
(magnification follows the Fisher information of the input) would predict it. Animal: none tested.
Missing: a known-answer test, an input baseline, a dissociation world, generality.
5. Development program.
R3.a Validate the coefficient: planted codes with known metric (pixel-view code, uniform place code,
   successor-representation code) through the geometry_census code; raw-input coefficient per world. Free. Falsifier
   (instrument): the uniform code gives a coefficient above 0.1, or the view code does not give the maximum. Falsifier
   (claim): trained minus raw-input coefficient at or below 0 in more than 20% of worlds.
R3.b Dissociation worlds: transparent against opaque barrier at one place (RI 10.18 prediction d), and a world with
   view change without route change (painted stripes). 3 worlds x 5 seeds = 15 networks, about 0.5 GPU-h ($0.21),
   Vast. Falsifier: spacing follows route change (successor distance) and not view change, or the trained coefficient
   does not exceed step 0 there.
R3.c Generality: the same census on R1.c objectives and R1.d architectures and the R1.e PPO agent. No new training
   beyond R1. Falsifier: the coefficient rises with training in fewer than 80% of worlds for a second architecture or
   objective.
R3.d Animal comparison at principle level: place-field density against local visual change. No open data set with
   controlled view statistics is identified in the record (TRACE GAP). Cost: a literature and data search, free.
   Falsifier: in an open data set with landmark cues, field density does not rise with local visual change at matched
   occupancy.
6. Figure. Figure 4: (a) coefficient per world, step 0 against trained, with the raw-input value; (b) dissociation
   worlds; (c) generality rows.

== R4. A REPORT HEAD CHANGES THE GEOMETRY: THE HELD ROOM IS A RIGID TRANSLATION OF THE MAP ==
1. Statement. With a supervised room report added to next-view prediction, the network keeps two aligned
copies of the spatial map, displaced by one translation nearly orthogonal to the local spatial tangent
plane and held by recurrent feedback; with prediction alone, the copies merge.
2. Evidence atlas.
- Prediction only (L 68): paired room distance below 1% of its cue value by steps 11-14 in 15 of 15 networks; maximum
  gap at arrival 0.000173 edge lengths.
- Report-trained (L 68, M7, 5 seeds per width): gaps 2.650, 3.069, 3.491 edge lengths at widths 250, 500, 1,000; one
  translation explains 96.4-98.1% of cross-fold displacement energy; tangent fraction 0.33% mean (maximum 1.74%);
  tangent overlap 0.803 against 0.189 shuffled. Recomputed today from project7_retention/reports/data/pose_atlas.csv
  (arrival stage, gap above 0.5): gaps 2.650, 3.069, 3.490; mean translation fraction 0.973, 0.978, 0.973 (n = 5
  each); tangent fraction mean 0.0033. Instrument: V (planted translation, rotation, merger and deformation; initial
  checkpoints; within- heading shuffles; independent reconstruction verify_pose_atlas.py).
- Second archive (L 68, round3): geometry replicated in 6 of 6; joint criterion FAILED 3 of 6 (bar 5).
- Development (L 75): constant B-minus-A vector explains 96.1-97.3% at 49,850 updates.
- Recurrent feedback (L 77): clamping the room coordinate on 16 turns: twin distance 1.50% of intact, both-correct
  100% -> 0%; orthogonal sham 100%. Crossed edits invert labels in 10 of 10 networks (widths 500, 1,000). Zero input:
  separation 85.7%, both-correct 22.9%.
- Transplant (L 87 part 2): the other class's mean difference moves a state to the other room in 0.93-1.00 of anchors,
  5 of 5 seeds; random and reversed 0.00.
- Retention (L 2.10, L 2.12): tail retention 0.990 against 0.021 (6 of 6 pairs, p = 0.031); report rate 0.008 gives
  0.668, 0.04 gives 0.970; step function, not graded (P1-P3 False).
- Memory lost when report training stops (L 76): RP G 0.001, 6 of 6 below 0.1.
- Two fixed points (L 120, post hoc): report networks split twin pairs in 0.839-0.979 against 0.006; W_hh stable rank
  21.3 -> 2.7, causal role untested.
- Withdrawn: "radius 15.8, the spectrum records history" (L 84 E withdraws L 80 E).
3. Evidence against and strongest alternative.
- Any supervised context head may give the same geometry. Low, Giocomo and Williams 2023 (eLife 86943) report aligned
  map copies for networks trained to track position under a cued context. The translation can be the generic solution
  of "position + held bit", not a property of the room report.
- The report head pays a gradient 337.5 times the predictive payoff per event (L 2.13). The geometry can follow the
  size of the payment, not its content.
- One maze, one network family (M7), one optimizer. The joint replication criterion failed (3 of 6).
3b. Reviewer objections. The reviews attack the room loss, not the rigid translation.
- richards:47-63, levenstein:136-142, fairhall:113-128: the report confounds objective, new head, label and loss
  scale; 338 is a ratio of bounds. NEW R4.g (view-loss reweighting with no head); R4.a covers labels.
- rajan:122-132, richards:91-93: no gated cells. C: R4.c.
- richards:95-104: optimizer never varied. NEW R4.h.
- richards:144-153, fiete:146-147: one maze, shared initial weights, one decoder. C: R4.a now also runs in a second
  maze (cost added) with fresh initializations; geometry needs no decoder.
- fiete:197-200: no known-answer gate for the fixed-point finder. NEW R4.i.
- richards:120-130: no standard RL agent. C: R4.d.
- fiete:48-70, levenstein:51-61, rajan:36-176, fairhall:49-110, richards:65-83, levenstein:99-107: room-loss scope (c).
3c. Prior work.
- Low, Giocomo and Williams 2023 (eLife 86943; L 68 cites it): aligned map copies across cued contexts in networks and
  mouse MEC. Not in the briefs; the strongest threat to R4.
- Whittington 2020 TEM (L2:66): one structural code reused across environments with new sensory bindings.
- Bernardi 2020, Courellis 2024 (L3:49-54): context and variables on parallel axes in hippocampus.
- Fang and Stachenfeld 2023, Mirowski 2017, Jaderberg 2016 (L2:88-109) [abs]: auxiliary heads reshape shared
  representations; performance only, no geometry. Survey:33, 98: no manifold analysis of repeated compartments found.
Still new: a controlled head ablation that shows prediction alone merges the copies and a held report
makes them a rigid translation held by recurrent feedback (clamp and crossed edits), with the head-content
control R4.a deciding whether this is room-specific.
4. Depth ladder. Rung now: phenomenon, cause (head on/off, rate) and mechanism in part (recurrent
feedback, crossed edits, transplant). Theory: none. Animal: aligned context maps exist in mouse
entorhinal cortex (Low et al. 2023, established), and task demand changes context coding in rats
(Bower et al. 2005, PMC6725980). Missing: the "any head" control, generality, and a theory of why
translation and not a separate map.
5. Development program.
R4.a Head-content control, same maze, 5 seeds each: (i) room report; (ii) random binary label fixed per episode and
   shown at the cue; (iii) room report paid only at the door; (iv) position report with no room. 20 networks, about
   0.6 GPU-h ($0.25), Vast. Falsifier: (ii) gives a rigid translation with translation fraction at or above 0.95 ->
   the claim becomes "any held bit is a translation".
R4.b Translation over learning on the 240 stored M7 checkpoints (L 75): translation fraction against report accuracy
   and against the gap. Free. Falsifier: translation fraction stays below 0.8 after the report reaches 95% (then
   translation is not how the room is first held).
R4.c Architecture: GRU, LSTM, leaky RNN, transformer with the room head; 4 x 5 = 20 networks, about 0.9 GPU-h ($0.37),
   Vast. Falsifier: a recurrent architecture with the head holds the room with translation fraction below 0.8.
   Expected for the transformer: holding without recurrent feedback (attention to the cue), so the clamp test does not
   apply.
R4.d RL: PPO + GRU in the two-room maze with a room-dependent reward; 5 seeds, about 0.5 GPU-h ($0.21). Falsifier: the
   agent holds the room with a non-rigid code (translation fraction below 0.8), or does not hold it while it earns the
   reward.
R4.e Theory: linear and ReLU RNN with a low-rank context input; derive the translation fraction and the tangent
   fraction; test on R4.a-c. Free. Falsifier: the derived fraction misses the measured one by more than 0.05.
R4.f Animal: apply the same alignment metric as Low et al. 2023 (data access not checked, TRACE GAP). Cost: free if
   the data are public. Falsifier: the mouse context maps are not related by a translation (translation fraction below
   0.8 by the same estimator), so the network geometry has no animal analogue.
R4.g Loss reweighting with no head: weight the view loss on room-relevant steps by w = 10, 100, 338; 5 seeds; 15
   networks, about 0.45 GPU-h ($0.18). Falsifier: reweighting alone gives the rigid translation -> the head is not
   needed, the payment is.
R4.h Optimizer: SGD with momentum and Adam with the head, matched loss; 10 networks, about 0.3 GPU-h ($0.12).
   Falsifier: translation fraction below 0.8 under either optimizer.
R4.i Fixed-point finder gate: planted bistable and monostable networks. Free. Falsifier (instrument): it counts two
   points in the monostable plant or one in the bistable plant; then no "fixed point" or "attractor" sentence.
R4.a extension: second maze, fresh initializations, 10 networks, 0.3 GPU-h ($0.12). Falsifier: translation < 0.8.
6. Figure. Figure 5: (a) pose atlas, prediction only against report; (b) translation and tangent fractions; (c)
   recurrent clamp and crossed edits; (d) head-content control.

== R5. RATS MATCH NETWORKS ON REPETITION BUT NOT ON HOLDING COMPARTMENT IDENTITY ==
1. Statement. In translated compartments, rat CA1 cells and prediction-trained networks both place extra
fields at the translated partner above a shuffle; rats keep compartment identity in the population at
all times since entry, and prediction-only networks lose it.
2. Evidence atlas.
- Rats, parallel layout (L 2.15; RI 10.5): partner fields 0.307 against cell shuffle 0.090, 711 tests, 423 cells, 9
  rats, 60 sessions. Recomputed today: cpu-angad symm_cosyne/harland2017/out/summary.txt line 108 (cell shuffle 95%
  [0.072, 0.110]). Replication unit: tests pooled over rats; no rat-level interval. Radial layout, rotated partner
  0.176 against 0.098, 529 tests, 7 rats (line 127). Parallel layout, rotated partner 0.103 against 0.061 (line 109):
  above shuffle too. Instrument: V on synthetic codes in real trajectories (planted translation 0.922, cross-mapping
  0.048, summary.txt lines 23-40). Untrained network: not applied.
- Networks (L 2.15): 0.844 against placement shuffle 0.266, 8 networks. The shuffles differ, so the magnitudes are not
  comparable.
- Hockeimer reanalysis (commit 6d97075): r = +0.23, 120 fields, 5 rats. TRACE GAP (no ledger section).
- Holding, Harland 2017 (L 41 H, line 4723): identity strength near 1 at all times since entry in 7 parallel
  trajectory rats (late 0.73-1.08); two sham rats only; planted constant and decaying codes recovered (V for the
  planted part). Networks, same estimator: 0.24 in the first bin, then -0.10 to -0.01. A four-way decoder falls in
  rats (5409 0.53 -> 0.45; 5414 0.76 -> 0.57); the two measures disagree. Outcome by the frozen rule: none of the
  four.
- Holding, Duvelle 2021 (first L 131, line 6734): 5 rats, 29 days; accuracy 0.41-0.50 against chance 0.25 in every
  bin; 40+ s minus 0-2 s is -0.062 [-0.109, -0.014], but the null also falls (-0.036); null-corrected -0.026 [-0.088,
  0.037], undecided. Shuffle null: P; no planted code run.
- Experience: Carpenter twin FAILED (L 38): repetition rises in 10 of 10 networks; rats separate with experience in
  Carpenter et al. 2015 (grid cells). Spiers et al. 2015: repetition "does not diminish with extended experience" (RI
  10.18 biology check).
- HD dependence, model (RI 2.2; checks/c2_lesion/): HD lesion makes rotated rooms fold, cross AUC 1.000 -> 0.521;
  translated unchanged. Animal: Harland 2017 LMN lesion; one lmn rat in the deposit (5420, 4 sessions; partner 0.310
  against 0.106, summary.txt line 121).
3. Evidence against and strongest alternative.
- Rats may separate compartments by odour, wall marks or registration cues (L 41 H scope). The holding mismatch can be
  an input mismatch, not a difference in learning principle.
- Magnitude mismatch: networks 0.844, rats 0.307, under different shuffles.
- Pooled tests: the 0.307 has no rat-level interval.
- Two sham rats in Harland; five rats in Duvelle; low power for any time dependence.
3b. Reviewer objections.
- fiete:181-183, levenstein:78-88, rajan:58-75, richards:155-165, peyrache:44-58, fairhall:192-194: the Harland
  holding result is omitted; run Duvelle with a registered threshold. C: first L 131 ran it (undecided after null
  correction); R5.d adds the time-shifted null.
- peyrache:51-53, rajan:73-75: "seven rats" with values for two sham rats only. NEW R5.f.
- levenstein:82-84: the 0.307 match is absent from the paper. Writing.
- rajan:77-91: compare population dynamics, not summaries. NEW R5.g.
- fiete:143-145, levenstein:144-147, peyrache:98-109: rotated-room sign depends on frame and units (-0.144 against
  +0.306). NEW R5.h.
- peyrache:111-122: networks 0.840 against Spiers 0.48 (unverified); Duvelle not confronted; add distal cues. C: R5.c
  (cue channel) and R5.b (matched estimator).
- levenstein:120-127, rajan:158-166, peyrache:80-96: zero heading at test is out of distribution, not a lesion; Calton
  2003 sign is opposite. NEW R5.i.
- peyrache:124-137: uncited contrary findings (Lever 2002, Skaggs 1998, Ainge 2007, Pfeiffer 2013); fit RNN and CSCG
  to Sun 2025 data. C: R2.e (CSCG arm added). Citations: writing.
- peyrache:139-151: model readouts are not lab readouts. C: R5.b with Poisson spikes, 50-150 units.
- peyrache:238-241: the city-block prediction may be contradicted (E5, p = 0.31). NEW R5.j.
- levenstein:199-200, peyrache:248-261: no prediction a recording could fail. NEW R5.k.
3c. Prior work.
- Spiers 2015, Grieves 2016, Harland 2017 (survey:10, 16, quoted): repetition in parallel, not radial, layouts; no
  decline over two weeks; lesioned rats repeat in both. Derdikman 2009 (L1:186-189).
- Duvelle 2021 (survey:11, 68-72): minimal repetition, one map per box; distal cues may differ.
- Skaggs and McNaughton 1998, Paz-Villagran 2004 (survey:11, 22): distinct fields in identical boxes.
- Carpenter 2015, Dudchenko and Zinyuk 2005 (L1:196-202): repetition falls with experience.
- Zhou et al. 2019 (L3:94-97) [abs]: CA1 keeps states that prospective memory needs and merges others; closest prior
  for "context kept only where the future needs it". Bower 2005 (survey:27): 0 of 21 cells separate without demand, 13
  of 19 with barriers.
- Sanders 2020, CSCG (L1:212): competitors for the holding pattern. Sun 2025 (L3:91): a published model-to-mouse
  mismatch in learning order.
Still new: one estimator applied to networks and to two open rat data sets (Harland, Duvelle), for
repetition and for holding, with the mismatch stated as a model failure unless R5.c removes it.
4. Depth ladder. Rung now: animal comparison at the phenomenon level for repetition; a stated mismatch
for holding. Cause: HD dependence tested in the model only. Mechanism: none on the animal side. Missing:
rat-level statistics, estimator matched to rat yields, an input-matched model of unshared cues, and a
comparison over experience.
5. Development program.
R5.a Rat-level repetition: per-rat partner fraction and per-rat cell shuffle from tests.csv; mixed model with rat and
   cell effects. Free, minutes. Falsifier: fewer than 7 of 9 rats above their own shuffle 95th percentile.
R5.b Matched estimator: subsample network units to rat cell yields, replay rat trajectories through the networks, same
   classifier and the same cell shuffle. Free. Falsifier: matched networks stay above 0.6 while rats are at 0.307 ->
   the magnitude mismatch is a model failure, stated as such.
R5.c Input-matched holding: add a weak fixed per-compartment cue channel (odour-like) at 4 strengths; prediction-only;
   5 seeds; 20 networks, about 0.6 GPU-h ($0.25), Vast. Falsifier for "learning- principle mismatch": at a cue
   strength that gives rat-level identity at entry, networks hold identity flat over time since entry like rats -> the
   mismatch was in the input.
R5.d Duvelle with a time-shifted label null (L 131 "next discriminating test"). cpu-angad, public data (1.4 GB), free.
   Falsifier: a decay beyond the corrected null appears -> rats partly match networks.
R5.e Repetition across days in Harland rats with many days (5402: 14 days; 5419: 16 days). Free. Falsifier: rat
   repetition falls with days while network repetition rises (opposite learning direction, the Carpenter-type
   mismatch).
R5.f Recount Harland holding per rat from rats_main.csv (L 41 H), label each rat's group. Free. Falsifier: fewer than
   5 of 7 trajectory rats above their permutation limit.
R5.g Population dynamics: fit a data-constrained RNN (CURBD or LFADS) to Harland and Duvelle ensembles; compare decay
   of the compartment difference with the networks. About 1 GPU-h ($0.41), Vast; data are public. Falsifier: fitted
   rat dynamics decay at the network rate (then the mismatch is in readout).
R5.h Frame dependence: repetition in compass and half-turn frames, all units and random subsets against a shuffle, in
   networks and in Harland radial rats. Free. Falsifier: rats and networks differ in frame.
R5.i Chronic heading loss: train with heading dropout or without heading; 2 arms x 5 seeds, about 0.3 GPU-h ($0.12).
   Falsifier: chronic loss does not fold rotated rooms, or directionality sign stays opposite to Calton 2003.
R5.j Check E5 against the Hockeimer statistic (commit 6d97075). Free. Falsifier: same statistic, no effect.
R5.k Registered recording prediction: acute ADN silencing folds rotated, not parallel, compartments in CA1 repetition.
   No cost here (a proposal). Falsifier: parallel compartments separate, or rotated ones keep separate fields.
6. Figure. Figure 6: (a) partner-field fraction, rats and matched networks, per rat; (b) identity against time since
   entry, Harland, Duvelle, networks, and cue-matched networks; (c) HD dependence.
== (a) QUESTION AND CONTRIBUTION OF THE PAPER ==
What representational geometry does a recurrent network build when it learns to predict its next views under fixed
constraints (what its inputs can distinguish, its architecture, its objective), and which parts of that geometry are
given before learning and which does learning make? Worlds with an exact observer tell us, for every pair of
situations, whether the inputs distinguish them and whether their futures differ. The contribution is a separation of
four sources of geometry, each measured against input-only and hand-built models (BVC, CANN, ESN): the input (the
quotient forced by aliasing and the local view metric), the untrained architecture (step-0 structure), the predictive
objective (separation of poses with different futures), and an added report objective (a held context as a rigid
translation of the map). The fold, the lemma, aligned context maps (Low et al. 2023) and hidden-state accounts (CSCG,
Sanders 2020) are prior work; the new part is the measured split. The brain comparison is at the level of learning
principles: repetition under aliasing is shared with rats; holding a context that prediction does not pay for is not
(Zhou et al. 2019 is the closest animal precedent).
== (b) ORDERED WORK LIST (information per unit cost; most likely paper-killer first; revision 2) ==
 1. R1.a + R2.a + R3.a baselines: raw input, BVC, CANN-PI, CANN-V, ESN, LEAK and step 0 on every R1-R3 metric, on a
    decoder grid. Free. Most likely to kill: if an input-only or hand-built model reaches the trained values, R1-R3
    become properties of the inputs, and the paper keeps R4 and R5. Five reviewers ask for this first (R1 3b). 2. R2.g
    + R3.a instrument gates (Isomap fails a known 2-D map; magnification has no known answer). Free. Moved up: the R2
    and R3 headline numbers are unvalidated until these pass. 3. R5.a + R5.f rat-level repetition and holding
    recounts. Free, minutes. 4. R4.a head-content control, with the second maze. 0.9 GPU-h, about $0.37. Decides
    whether R4 is room-specific or generic (Low et al. 2023 is the threat). 5. R1.f turn-report control. 0.3 GPU-h,
    about $0.12. Cheapest test that can remove the central contrast. 6. R1.b + R1.j causal-state geometry and history
    swap. Free. 7. R4.g loss reweighting with no head. 0.45 GPU-h, about $0.18. 8. R5.b matched estimator (rat
    trajectories, Poisson spikes, rat cell yields). Free. 9. R4.b, R4.i, R1.k, R2.f, R5.h, R5.j stored-network and
    data checks. Free.
10. R1.c objective generality with heading-in-target reconstruction. 1.5 GPU-h, about $0.62.
11. R5.d Duvelle time-shifted null. Free.
12. R2.d order of separation against projected gradient (nonlinear known answer first). Free.
13. R2.b initialization. 1.2 GPU-h, about $0.49.
14. R5.c input-matched holding. 0.6 GPU-h, about $0.25.
15. R1.d + R4.c + R4.h architectures and optimizers, one campaign. 3.7 GPU-h, about $1.52.
16. R1.g + R1.h heading mixture and ring-attractor heading. 1.2 GPU-h, about $0.49.
17. R3.b dissociation worlds. 0.5 GPU-h, about $0.21.
18. R1.e + R4.d PPO + GRU. 1.5 GPU-h, about $0.62.
19. R1.i hyperparameter grid. 2.7 GPU-h, about $1.11.
20. R5.g data-constrained RNN fits; R5.i chronic heading loss. 1.3 GPU-h, about $0.53.
21. R2.e Sun et al. index with a CSCG arm; R5.e repetition over days; R4.e theory; R5.k proposal. Free.
Total new training: about 15.85 GPU-h, about $6.50 at $0.41/h. Each launch is quoted and approved first.
== (c) EXPLICITLY OUT OF SCOPE ==
- The mechanism of the room loss under prediction (L 127-133): contraction and view correction (L 128), masked and
  leaky training (L 129), within-network variation (second L 130), the inside-map decomposition beyond its step-0
  numbers used in R2 (second L 131), loss landscape (L 132), and gradient reach (L 133, falsified). The room loss
  itself stays as a result inside R4 (prediction-only collapse) and R5.
- Predictive pressure as a learning-speed law beyond its use as an instrument (first L 131 Test 1).
- Offline activity and replay (L 82, 85 D, 86, 94, 98, 100 T3): every registered test failed.
- Need states, foraging and PPO-experience map quality (L 85 E, 86, 94, 123-126, 130 probe statistics), except the PPO
  + GRU agent used in R1.e and R4.d.
- Wall-change learning order (L 86, 94; RI 10.18 principle 4), except as a dissociation control in R3.b.
- Value and delay laws of retention (L 2.12-2.14, 38, 39, 103).
- Rearing and development across environments (next paper; project6).
- Reviewer objections on the room loss itself (listed in R4 3b).
== (d) VERSION B SENTENCES THAT CONTRADICT THE RECORD (project5_symmetry/Report/biorxiv_updated/) ==
Method: a read-only agent compared both files with the ledger and RI; I re-read 7 items (marked *).
Added in revision 2 from the reviews (not re-read): main 0.973 at lags 16-20 against ledger 0.972
(fiete:204-205); "57 times" loss rise untraced (fiete:206-207); door 0.872 mean (main) against 0.898 median
(supplement) unlabelled (rajan:178-180); tau10 on 5 of 6 networks without a rule (fairhall:186-187);
TwoNN dimension 1.55-1.83 in the supplement against L 84 (TwoNN reads 12,142 on a 2-D lattice).
Citations and animal claims
 main.tex:880 *    "neither two-cue condition has been tested": Sharp, Kubie and Muller 1990 tested it (L 41).
 main.tex:865-866  "Both two-cue conditions are open for place cells": same error (L 41).
 main.tex:855-856 * Keinath 2017 cited for two orientations; it used four (L 41).
 main.tex:768 *    repetition as "a distinction that is available and not kept": rats keep identity
                   (L 41 H; first L 131 Test 2).
 main.tex:785      "a possible learning explanation for repetition": the network decline has no rat
                   counterpart (L 41 H); Raju 2024 already gives a training-limited account (L 41).
 main.tex:585, 854 a lesion comparison is promised and is absent (L 41); Calton 2003 direction is
                   opposite in the networks (L 44).
Theory and the current-input limit
 supplementary.tex:130-131, 140  Eq. 1 is not an upper limit for current-input decoders; networks
                   exceed the correct limit (C4 flip 0.917 against 0.750) (L 41, L 53).
 supplementary.tex:148-163  C4 flip and full input limit 1.000; correct limit 0.750 (L 41).
 supplementary.tex:69, 389, 428, 457, 950  "the theorem forces a fold": it forces chance across paths
                   only (L 47 items 2 and 4).
 supplementary.tex:1157  "Under translation, where the Theorem predicts a fold": the theorem does not
                   apply; the junction identifies the room (L 47 F0, L 56 K3).
 supplementary.tex:427, 951, 457  pre-junction share 0.794; the record gives 0.8133 (L 47, L 48, L 56).
Fold wording on path-averaged or decoder statistics (refused by L 47 item 3, L 61 correction 2, L 63)
 main.tex:312, 351, 565, 579, 652, 1297; supplementary.tex:282, 1060, 1065, 1087, 1186, 1680, 1710, 969.
 supplementary.tex:1175 * "the network's internal state cannot tell them apart" (translated rooms): the
                   room reads at 0.872 of maximum at the door without interior steps (L 127).
Value, payoff and mechanism
 main.tex:785      "the measured opportunity to improve prediction is sparse" as the account: within-
                   family value and payoff tests failed (L 38, L 58 refused list); gradient reach was
                   falsified (L 133).
 main.tex:817      the payoff-and-delay hypothesis is written as untested; the registered tests failed
                   (L 38; RI 10.18 "What failed").
Numbers and replay
 supplementary.tex:913 *  retention 0.990 from one run; the rerun median is 0.954 (L 41, L 48).
 supplementary.tex:1252   sequenceness "a null that the networks clear": untrained rollouts also clear it,
                   0.175 against 0.05 (L 31 replay audit).
 supplementary.tex:1268   "Replay needs prediction": coverage fails the untrained control (1.145 x wake at
                   checkpoint 0); 12 of 12 published coverage ratios did not reproduce (L 31).
 supplementary.tex:343    "Predictive networks do develop boundary-vector cells": "develop" is refused;
                   properties are present at step 0 (L 58).
Check the network set (not a contradiction): main.tex:143 rotated -0.080; L 44 replicate -0.201; L 41 S15 -0.102.
```

#### A16. Proposed paper architecture of 30 November (written before the overnight results; claims_v4 wins on conflicts)

Source: `~/symm/results/project7/overnight_20261130/atlas/paper_architecture.txt`

```text
PAPER ARCHITECTURE PROPOSAL (2026-11-30; overnight atlas agent; read-only; no new numbers)
Companion file: branch_atlas.txt in this folder. Branch ids below refer to its blocks (368 blocks).
Scope source: EXPERIMENT_LEDGER.md section 134 (line 6908). Development items (R1.a, R2.g, ...) refer to
planning_20261129/develop/R1_R5_program.txt (cited "R1_R5:<line>"). Literature briefs: planning_20261129/lit/
L1_cue_path_integration.txt (L1), L2_predictive_rl_rnn.txt (L2), L3_cognitive_maps_abstraction.txt (L3),
animal_survey.txt (survey). Every number below is copied from the named ledger line or file; none is new.
Paths: CA = cpu-angad; P7 = ~/symm/results/project7; RD = project5_symmetry/Report/data;
PD = project7_retention/reports/data; AN = project5_symmetry/analysis; MF = project7_retention/analysis/manifold.

DRAWBACKS OF THIS PROPOSAL (read first)
- The R2 and R3 headline numbers rest on instruments that have not passed a known answer. Isomap misses a
  hand-built 2-D map (0.19, ledger 105 battery; R1_R5:173-177). The magnification coefficient has no planted
  view-metric code and no raw-input value (R1_R5:280-286). Figures 3 and 4 cannot be drawn as claims until
  R2.g and R3.a pass.
- No main result is confirmatory. Every R1-R5 headline was computed on networks that were already analysed,
  or was replicated without a registration before the run (claims_and_registrations.txt:196-200). The paper
  can test as predictions only the items in part 6a, and only after new runs.
- The input-only baselines (raw input, BVC bank, CANN, ESN, leaky integrator) have not run on any R1-R3
  metric (R1_R5:66-67). If one reaches the trained value, R1-R3 become properties of the input. This is the
  most likely paper-killer (R1_R5:519-521).
- R4 has one maze, one network family (M7), one optimizer, and its joint replication criterion failed (3 of 6
  against a bar of 5, ledger 68). The strongest prior threat, Low, Giocomo and Williams 2023 (aligned map
  copies under cued contexts), is not in the literature briefs and was not opened in this session.
- R5 repetition is pooled over tests (711 tests, 9 rats) with no rat-level interval. The holding mismatch
  may be an input mismatch (odour, wall marks), not a learning-principle mismatch.

1. TITLE OPTIONS
T1. What a predictive map keeps: the input, the untrained network, the objective and a report each set part
    of a learned spatial geometry
T2. A recurrent network that predicts its next views maps space up to what its inputs cannot tell apart

2. ONE-SENTENCE CLAIM
A recurrent network trained to predict its next egocentric views maps each pose to a state that merges the
poses its inputs cannot distinguish (the fold, a quotient of space) and separates poses whose future views
differ; much of this geometry is present before training, training adds local spacing that follows the rate
of view change, and the network holds a hidden context over time only when a report objective pays for it,
as a rigid translation of the map, whereas rats share the field repetition but also hold compartment identity.
(Clauses 3 and 4 stay conditional until R2.g and R3.a pass and R1.a shows they exceed the inputs.)

3. MOTIVATION PARAGRAPH CONTENT
Question order: what does a learner keep from an aliased world, and which part of what it keeps does
learning make? The paper leads with this question and states the owner's prior expectations (part 6) before
each result.

3a. Why a systems neuroscientist should care.
- Most place-cell and grid-cell data come from symmetric or repeated enclosures, so aliasing is the regime of
  the data, not an exception (RESULTS_AND_IDEAS.md:44-46). Rats repeat fields in parallel, not radial,
  compartments, and the repetition does not decline with experience: Spiers et al. 2015 and Grieves et al.
  2016 (survey:16, quoted), Harland et al. 2017 (survey:10, quoted). Duvelle et al. 2021 found one map per
  box in four identical boxes (L3:81-84; survey:11). The repetition literature lacks a rule that says when
  repetition is the expected outcome of learning.
- The field states that what counts as a context "has never been precisely defined" (Sanders, Wilson and
  Gershman 2020; L3:123). Zhou et al. 2019 report that hippocampal ensembles "failed to distinguish states
  when it was not behaviorally necessary" (L3:94-97), the closest precedent for "keep context only where the
  future needs it".
- Sun et al. 2025 report that CA1 states decorrelate over learning, that a clone-structured model reproduced
  the order, and that vanilla RNNs reached the end state in a different order (L3:86-93). The order of
  separation is named as the discriminating test between model classes (L3:141-142).
- Primary citations (2-4): Harland et al. 2017; Sanders et al. 2020; Zhou et al. 2019; Sun et al. 2025.

3b. Why an ML researcher should care.
- Predictive recurrent networks are a model of hippocampal representation with ambiguous egocentric views
  (Levenstein et al. 2024; L2:54-60), and the loss and horizon change which map forms. No opened source
  measures which aliased places a trained predictive RNN merges against an exact observer (L2:148).
- What a network represents depends on initial decodability, not only on predictive value (Hermann and
  Lampinen 2020; L2:129-130), and on incidental implementation choices (Schaeffer, Khona and Fiete 2022;
  L2:34-39). A world with an exact observer lets the paper split geometry into the parts given by the input,
  by the untrained architecture, by the objective and by an added head.
- Auxiliary heads change shared representations (Fang and Stachenfeld; Mirowski 2017; Jaderberg 2016;
  L2:88-121), but no opened source measures what they make a network keep among aliased states (L2:151).
- Primary citations (2-4): Levenstein et al. 2024; Hermann and Lampinen 2020; Schaeffer et al. 2022;
  Whittington et al. 2020 with George et al. 2021 as owners of the merge-or-split concept (L2:156).

3c. Positioning (must appear in the introduction).
- The fold and the lemma are prior work in substance: perceptual aliasing (Whitehead and Ballard 1991,
  RESULTS_AND_IDEAS.md:8-11); the lemma is Nguyen et al. 2023 Lemma 1 with the policy explicit (R1_R5:93-94).
- Markovian architectural bias (Tino, Cernansky and Benuskova 2004) owns "a contracting RNN orders states by
  recent input suffix" (R1_R5:70-72, 192-196).
- The new part is the measured split of the geometry into four sources, each against input-only and
  hand-built baselines (R1_R5:506-517).

4. MAIN FIGURES (6)

Format per figure: question; motivation; panels (a, b, ...) each with data file and script, or "needs new analysis";
branch ids tied up. A panel marked GATE cannot carry a claim until the named known-answer test passes.

FIGURE 1. What can the inputs distinguish, and what must a predictor keep?
Question: for every pair of poses in these worlds, do the inputs distinguish them, and do their futures differ?
Motivation: the paper cannot separate what learning makes from what the inputs force without an exact reference.
  Exact observers exist here because the worlds are discrete and the policy is known. This figure states the owner's
  starting question (RESULTS_AND_IDEAS.md:43-46) and the lemma before any network result.
Panels:
 a. Worlds and heading signals (C1, C2, C4, annulus, two-room maze; full, flip, axis, const). Data: world and signal definitions in
    project5_symmetry/environments/; script AN/fig1_overview_v2.py (version B fig1_overview.pdf).
 b. Lemma: a decoder not fitted to the path names the twin with probability 1/|K|; 331,776 paths, best accuracy
    0.5000000000 (half-turn member) and 1.0000000000 (start-relative member) under const and axis.
    Data: ledger 47 F0 panel_result.json (session scratchpad SP/robust/parent_F0; path not durable: needs new analysis:
    "F0 export" to RD). Ids G28, A13.
 c. Exact current-input limit and history ceiling per world (forward filter). Data RD/ceiling_open_curves.csv,
    RD/ceiling_tworoom_summary.csv, RD/view_arena_bounds.csv; script AN/ceiling_exact.py. Correction required: the
    corrected forward-filter limit replaces Eq. 1 (C4 flip 0.750, not 1.000; ledger 41, 53). Ids P01, A60, G17, E01.
 d. Equal-future (k-step) partition and the harmonic quotient G_arena intersect G_hd. Data RD/distinct_share_horizon.json,
    RD/distinct_share_step0.json; theory check 51 of 51 worlds (ledger 31 lines 2774-2783); scripts AN/exact_partition.py,
    theory/symmetry/. Ids E21, P10, G37.
Branches tied: G28, A13, P01, A60, G17, E01, E21, P10.

FIGURE 2 (R1). The trained map is the quotient of space by what the inputs cannot distinguish.
Question: does next-view prediction merge exactly the poses the inputs cannot tell apart, and separate the poses whose
  futures differ, beyond what the current input and input-only models give?
Motivation: field repetition in look-alike rooms could be a property of the input, of any network, or of prediction.
  The flip/axis pair holds the information fixed and changes only how the heading signal transforms. The panel set
  must show what the trained network adds over the current input and over BVC, CANN and random-network baselines.
Panels:
 a. Matched pair in C2: full 0.967, flip 0.952, axis 0.501, const 0.502, n = 10 each (ledger 2.1). Data
    RD/phase_full_n10.csv, CA ~/symm/results j1_main/phase_block_s2.csv; script AN/phase_decoding_block.py. Ids A12, G21.
 b. Group floors and annulus: C4 const 0.248 against 1/4 (n = 8), annulus full 0.983, axis 0.492 (n = 6). Data
    RD/phase_s4_c4_block.csv, RD/annulus_phase.csv; script AN/run_phase_decoding.py. Ids A13, A14.
 c. Network against current-input limit against history ceiling: flip input-only limit 0.936, networks 0.984, gap share
    0.754 (ledger 41, 53). Data RD/history_gap_path_only.json, RD/gap_summary.csv; script AN/history_gap_path_only.py.
    Ids G17, P02, M13, M14.
 d. Distinct share by objective: k = 0 0.0000 in 6 of 6; k = 1 flip 0.193-0.197; k = 5 flip 0.236-0.250 (n = 3 per
    cell, ledger 55). Data RD/distinct_share_horizon.json; script AN/fig_distinct_share.py. Extension with n = 5,
    contrastive and masked losses: needs new analysis R1.c (training, Vast quote). Ids G37, A26, M20.
 e. Forbidden-merge index in hexagonal worlds: hexC2_harmonic3 -0.582 [-0.628, -0.536], n = 5 (ledger 33); cohort O5
    fails 14 of 15. Data CA P7 Y1 cohort scores (ledger 38 lines 4566-4567); script project7_retention/analysis/
    symmetry_part1.py. GATE: the index reads 0.981 on a shuffled code (ledger 3564); report against sham only. Ids E18, F08.
 f. Baselines on every R1 metric: raw input, leaky integrator, BVC bank, CANN-PI, CANN-V, ESN, step 0. Partial data:
    CA P7/use_geometry_20261125/s105/battery_[0-3].csv (next-view R2 Y1 trained 0.94, CANN-V strong 0.98, LEAK 0.87,
    ESN 0.78) and CA P7/coverage_20261124/G (BVC 0.737 against predictive 0.631). Full panel: needs new analysis R1.a.
    Ids H13, G09, F34, G34.
 g. Architectures: fold 42 of 42; separation fails in 17 of 30 (GRU parity 1 of 5, LSTM 2 of 5, transformer 0 of 10);
    GRU and LSTM not converged. Data RD/other_architectures.csv, checks/L1/l1_verdicts.txt; converged rerun: needs new
    analysis R1.d. Ids A28, A29, M10.
 h. What the state codes: position 0.50-0.61, heading +0.27 to +0.39, last action +0.03 to +0.07, total 0.89-0.97
    (ledger 98 latent). Data CA P7/use_geometry_20261125/s98/latent_{0,1}.csv; script s98/latent.py. GATE: the history
    step failed its planted check. Ids H01, G73.
Branches tied: A12, A13, A14, A16, A26, A28, A29, A53, A61, E18, F08, G09, G17, G21, G34, G37, G67, H01, H13, F34,
  M13, M14, M20, P02. Not run and needed: A64 (hidden, arena and view size), R1.a, R1.b, R1.c, R1.d, R1.f.

FIGURE 3 (R2). Much of the geometry is present at step 0; training refines part of it.
Question: which parts of the trained geometry does the untrained, input-driven network already have, and which does
  training make?
Motivation: Markovian architectural bias (Tino et al. 2004) predicts suffix geometry in any contracting random network;
  Hermann and Lampinen 2020 predict that what is decodable at initialisation is kept. The record refuses the word
  "emerge" for every property (ledger 58). The figure splits each metric into "given before training" and "made by
  training".
Panels:
 a. Per-metric split, step 0 against trained, per network with intervals: identical-input merges 0.97-1.04 at step 0
    (ledger 33), pose share 0.23-0.24 against 0.89-0.90 (ledger 84 A1), shared room-local map 0.11-0.25 against
    0.80-0.87 (ledger 131 second), current-input variance share 0.258 against 0.784 over 3,836 networks (ledger 57),
    sRSA 0.180 against 0.297 over 1,366 networks (ledger 96). Data CA P7/use_geometry_20261125/s84/history.csv,
    CA P7/inside_map_20261129/summary.json, CA P7/interp_umap_20261124/I/report.md, PD/srsa_all_networks.csv. One
    consistent panel over all stored checkpoints: needs new analysis R2.a. Ids E19, F07, G73, H44, G35, G90.
 b. Place tuning at step 0: 0.742-0.876 of units in 70 of 70 networks (unit shift null) against pooled-threshold
    0.030-0.104 (ledger 58). Data CA P7/robust_20261124/EM/confirm_verdicts.json. Ids G26, G05.
 c. Rotated rooms over training: repetition 0.746 -> 0.975 -> 0.139, separation 0.106 -> 0.011 -> 0.398, n = 8.
    Data RD/training_dynamics_rooms.csv; script AN/training_dynamics.py. Ids A22, P09.
 d. Initialisation manipulation (recurrent gain, near-identity): needs new analysis R2.b (training). Existing context:
    flat-arena init study, 36 instances, 48 units (ledger 14). Ids P46, A54.
 e. Order of separation against the step-0 projected gradient. Instrument passed in deep linear networks (slopes
    0.979-1.022, ledger 131 first, Test 1); nonlinear known answer and the analysis: needs new analysis R2.d. Id H42.
 f. Learning-order comparison with Sun et al. 2025: A3 population repetition rises over training, opposite to mice
    (ledger 38 line 4150). Data CA P7 audit_20261121 a3_table.json; orthogonalization index on our checkpoints: needs
    new analysis R2.e. Ids F36, E35.
 GATE: no global-isometry panel. Isomap reads 0.19 on a hand-built 2-D attractor map (ledger 105 battery); R2.g first.
Branches tied: A22, A54, E19, E35, F07, F08, F16, F36, G05, G18, G26, G35, G73, G90, H05, H42, H44, P09, P46.

FIGURE 4 (R3). Local spacing follows the rate of view change, not predictive distance.
Question: what sets the local magnification of the map: the change of view between neighbouring poses, the route
  structure, or predictive distance?
Motivation: the owner predicted on 2026-11-20 that "map geometry follows predictive distance, not physical distance"
  (Brief:77). That prediction failed (E27, E28). The measured alternative is that spacing follows view change. The
  figure reports the failed prediction first, then the descriptive law, then the controls that could remove it.
Panels:
 a. Registered failure: predictive distance does not beat view similarity in rooms of side 12 and 24 (view control
    -0.081, -0.055; cohort -0.079, -0.072) and training lowers the partial in 6 of 6 worlds and 21 of 21 layouts.
    Data CA fig5_original_20261121b/fig5_summary.json, CA geometry_G3_originals_20261123/,
    CA g5_auc_20261123/g5_auc_summary.json; script project7_retention/analysis/geometry_g3.py. Ids E27, E28, F38, E30.
 b. Magnification coefficient per world, step 0 against trained: 0.691 against 0.834, trained above step 0 in 35 of 36
    worlds, 180 of 190 networks. Data PD/geometry_census.csv; script MF/geometry_census.py. GATE: needs new analysis
    R3.a (planted view-metric, uniform and SR codes, raw-input coefficient). Id G70.
 c. Crossed worlds: test-world coefficient exceeds train-world coefficient in 2 of 4 crossings only. Data
    PD/influence_cross_codes.csv; script MF/cross_influence.py. Id G80.
 d. Forward against backward predictive features: backward model wins in 10 of 10 networks (ledger 75). Data
    PD/development_geometry.csv; script MF/development_geometry.py. Id G52.
 e. Dissociation worlds (transparent against opaque barrier; painted stripes): needs new analysis R3.b (training).
Branches tied: E27, E28, E29, E30, F38, G52, G68, G70, G80.

FIGURE 5 (R4). Prediction alone loses a hidden room; a report head holds it as a rigid translation of the map.
Question: when does the network hold a hidden context over time, and what geometry holds it?
Motivation: Zhou et al. 2019 report that hippocampal ensembles drop states that behaviour does not need. In the networks,
  prediction pays for the room only where coming views reveal it; a report pays for it at once. The figure shows the
  loss under prediction, the control that keeps it, and the geometry of the kept code.
Panels:
 a. Loss at the door at matched lag: 0.872 with no interior step against -0.006 with at least 10 (8 networks, 2,706
    states per group); census 99 of 101 prediction-only networks lose, 20 of 20 report networks keep. Data
    CA P7/census_20261129/census_rows.csv, RD/room_by_place_p1_ranges.csv; scripts AN/fig_rooms_place.py,
    CA robust_20261124/check/parent_RH/p.py. Ids G27, H33, P26, P05.
 b. Erased, not overlaid: twin difference 0.000 place steps at lags 21-50 against step 0 0.864-1.342, n = 8. Data
    PD/room_overlay.csv; script project7_retention/analysis/symmetry_followup/overlay.py. Ids H17, G41.
 c. Controls that fail to keep it: horizon k = 5, 13, 20 gives G 0.001, -0.001, -0.002 at lags above 50 (6 of 6 below
    0.1); withdrawal of the report gives RP 0.001 (6 of 6). Data CA P7/horizon_rooms_20261125/score,
    CA P7/withdrawal_20261125/score. Ids G39, G55, P20, F25.
 d. Report keeps it: tail retention 0.990 against 0.021 (6 of 6, p = 0.031); rate sweep 0.009, 0.668, 0.970, 1.000,
    0.954 at p = 0, 0.008, 0.04, 0.2, 1 (step, not graded). Data RD/r3eval_summary_output.txt, RD/r3eval_paired.csv;
    project5_symmetry/cosyne2027/RESULTS.md rows 14-22. Ids P21, P24, P25, G33.
 e. Pose atlas: one translation explains 96.4%-98.1% of displacement energy, tangent fraction 0.33%; prediction-only
    gap at most 0.000173 edges in 15 of 15. Data PD/pose_atlas.csv; scripts MF/pose_atlas.py, MF/atlas_metrics.py,
    MF/verify_pose_atlas.py. Ids G44, G51, E16.
 f. Recurrent feedback holds it: clamp gives both-correct 100% -> 0%, crossed edits invert labels in 10 of 10;
    transplant moves a state in 0.93-1.00 of anchors. Data PD/feedback_summary.csv, CA use_geometry_20261125/s87/share.csv;
    scripts MF/recurrent_feedback.py, s87/gen.py. GATE for any "fixed point" wording: needs new analysis R4.i.
    Ids G56, G83.
 g. Head-content control (random held bit, door-only report, position report) and loss reweighting with no head:
    needs new analysis R4.a and R4.g (training). Early precedent: a conflicting-rule head keeps a cue (P37), and loss
    weight moves the causal hold (F23). Ids P37, F23 (later paper, used as design template).
Branches tied: E16, F25, G27, G33, G39, G41, G44, G51, G55, G56, G83, H17, H33, P05, P20, P21, P24, P25, P26, P37, P40.

FIGURE 6 (R5). Rats share the repetition and hold what the networks lose.
Question: do rat CA1 cells match the networks on field repetition in look-alike compartments, and on holding
  compartment identity after entry?
Motivation: this is the comparison at the level of a learning principle (ledger 134). One estimator is applied to the
  networks and to two open rat data sets. A mismatch is reported as a model failure unless an input-matched control
  removes it.
Panels:
 a. Partner fields: rats 0.307 against cell shuffle 0.090 (711 tests, 9 rats); radial rotated partner 0.176 against
    0.097 (529 tests, 7 rats); networks 0.844 against placement shuffle 0.266 (8 networks). Data
    /mnt/data/manasvenkatasairavulapalli/symm_cosyne/harland2017/out/tests.csv and summary.txt (CA);
    CA symm_cosyne/field_class/field_class_translation.csv; scripts AN/harland_partner.py, AN/field_class.py.
    Per-rat values and a matched estimator: needs new analysis R5.a and R5.b. Ids P30, P29, E33, A36.
 b. Frame and layout: translation exceeds rotation in 48 of 48 specifications; rotated compass frame 0.836 against
    half-turn frame -0.144 (ledger 61, 62). Data RD/compartments.csv; scripts AN/rotated_room_frames.py,
    AN/rotated_room_frames_allunits.py. Ids G22, A36, P12.
 c. Identity against time since entry: Harland rats late alpha 0.73-1.08 (7 rats), networks 0.24 then -0.10 to -0.01;
    Duvelle rats 0.408-0.501 against chance 0.25 (5 rats), null-corrected change -0.026 [-0.088, 0.037]. Data
    CA P7/coverage_20261124/H/rats_main.csv, CA P7/pressure_duvelle_20261129/instance/t2/t2_summary.json and
    posthoc_nullcorr.json. Per-rat recount, time-shifted null and cue-matched networks: needs new analysis R5.f, R5.d,
    R5.c. Ids G14, H43, A37, E36.
 d. Heading dependence: test-time lesion folds rotated rooms (cross AUC 1.000 -> 0.521) and leaves translated rooms
    (0.499); silence dose. Data RD/lesion_compartments.csv, RD/lesion_dose.csv; scripts AN/lesion_compartments.py,
    AN/lesion_dose.py. Chronic heading loss: needs new analysis R5.i. Ids A20, A52.
 e. Experience: networks raise repetition over training in 10 of 10 (Carpenter twin failed); rat repetition across days:
    needs new analysis R5.e. Ids F30, F31.
Branches tied: A20, A36, A37, A39, A51, A52, E33, E36, F30, G14, G22, H43, P12, P29, P30.


5. SUPPLEMENTARY FIGURES

S1. Decoder pipeline, leak mechanism and its own ceiling. Data RD/pipeline_ceiling_*.csv, RD/perm_null_validation.csv;
    scripts AN/pipeline_ceiling.py, AN/leak_mechanism.py. Ids P02, A35, A57, G29, G31.
S2. Instruments and their known answers, failures included: TwoNN reads 12,142 on a 2-D lattice (ledger 84); Gardner
    pipeline 46 significant H1 bars against truth 1 (ledger 97); Isomap 0.19 on a hand-built 2-D map (ledger 105);
    betti-1; rate-map last-visit defect; probe floor 23 of 100 false splits. Data CA use_geometry_20261125/s84, s97/gate.py,
    s105/battery_*.csv; RD/b1_readout_groundtruth.csv. Ids G64, P18 (withdraw supplementary.tex:786), G91, H05, A15, E40,
    E06, F01, H14.
S3. Robustness of the matched pair: noisy compass, learned compass, nonlinear decoders, PCA/Isomap/t-SNE fold ratio,
    four-room maze, multiverse. Data RD/phase_noisy.csv, RD/phase_learned_c2.csv, RD/phase_nonlinear.csv,
    RD/manifold_robustness.csv, RD/four_room_replicate.csv; CA robust_20261124/X1/scores/scores_long.csv.
    Ids A41, A16, A57, A43, A38, G21.
S4. Single units: symmetry index, cell types, BVC tuning, multidirectional tuning, feature units. Data
    RD/rate_maps_symmetry.csv, RD/cell_types.csv, RD/bvc_tuning.csv, RD/cell_properties.csv; script
    AN/make_paper_figures.py. Ids A45, A46, A49, A50, G05, G69.
S5. What the quotient costs and buys downstream: goal transfer, TD value, interference, kernel theory. Data
    RD/goal_transfer.csv, RD/td_value_curves.csv, RD/kernel_theory_fits.csv; scripts AN/c1_group_transfer.py,
    AN/c2_td_discrimination.py, AN/spectral_learning.py. Ids A17, A18, A19, A21.
S6. Exact theory checks: harmonic quotient 51 of 51 worlds, invariance against equivariance, symmetry broken by movement.
    Data theory/symmetry outputs (ledger 31 lines 2774-2783), CA Y2 and Y5b scores. Ids E21, E20, E22.
S7. Report-network dynamics and units: fixed points, slow manifold, FTLE, units that carry the room, paired
    trajectories, room direction over training, two-state report networks. Data RD/dynamics_*.csv, PD/unit_*.csv,
    PD/trajectory_motion.csv, PD/training_room_*.csv; CA s101/ftle.py, s102/wsp.py. Ids P07, P16, H06, H08, H09, G46,
    G47, G48, G53, H26.
S8. Retention controls: truncation, heading-room correlation confound, decoded but not used (width x report weight),
    door absence beyond lag 50. Data RD/r3eval_*.csv, RD/r4eval_*.csv; CA coverage_20261124/M. Ids P20, P22, G32, E13, F19.
S9. Competing accounts that came back null: SR alignment, prospective fields, low-rank memory, goal-distance readout,
    two clocks, door effect on fresh paths. Data RD/sr_alignment.csv, RD/prospective.csv. Ids A34, A48, P19, G07, G16,
    G24 (closed: null worth reporting).
S10. Second codebase: converged Levenstein reimplementation beats the current-view bound, 0.00079 against 0.00496
    (map_dynamics fidelity v4b). Data map_dynamics registry (map_dynamics/registries/preparation.yaml). Ids M31, M33, M34.


6. OWNER PREDICTIONS: TESTABLE AS PREDICTIONS AGAINST POSTDICTIONS ONLY

Rule. "Testable as a prediction" needs text written before the data and a test on data not yet seen (fresh networks,
fresh seeds or a fresh data set). Text written after the data, or a rule applied to networks already analysed, is a
postdiction. Source of each quote: the atlas block named.

6a. Owner predictions that the paper can present as predictions declared before the data
 1. E18. "Prediction: quotient by 360/n intersected with the arena's symmetry." (docs/brief_full_paper_20261120.md:55;
    2026-11-20). Tested on fresh cohort seeds 25-29 (Y1.json frozen 2026-11-20T13:35:55Z): structure holds, O5 fails
    14 of 15 conditions. Report as a tested prediction with a partial failure. Main R1.
 2. E27, E28. "Theory: map geometry follows predictive distance, not physical distance" (Brief:77); "Refuted if:
    boundary-vector models beat the predictive distance" (docs/what_a_predictive_map_keeps.md:186-189). Tested on
    originals and the fresh cohort: failed. Report as a failed prediction that motivates R3. Main R3.
 3. E33. "degrading head direction increases repetition (Harland et al.); a cue that makes compartment identity pay at
    once should abolish repetition" (Brief:149-151). Tested on registered A2 networks: odour identity did not lower
    repetition (E6 -0.028 [-0.076, 0.020]). Report as a failed prediction. Main R5.
 4. E07, E08, E24. Retention and split order follow value, delay and precision (keeps doc:191-195; Brief:64-65).
    Tested on the registered L4 and Y3 cohorts: failed. Report in one paragraph as failed predictions; detail moves
    to the later paper.
 5. A11. "head-direction coding is a causal prerequisite for spatial tuning" and present "under the predictive objective
    and absent/reordered under a matched autoencoder" (ae5cf22a^:THESIS_FRAME.md:43-49; 2026-06-04). Never run.
    Testable now with R1.c and R5.i if registered first.
 6. M01-M06, M23-M26. Owner hypotheses in map_dynamics/docs/RESEARCH_SPEC.md:43 ("task relevance stabilizes context
    coding", "cheaper checking reduces the need for durable memory", ...). Tests failed or never reached competence.
    Later paper.
 7. Every falsifier in R1_R5_program.txt (R1.a-R5.k) and the drafts RG1-RG10 (confirm/claims_and_registrations.txt:
    210-290). These are declared now, before their data. Each becomes a prediction only if it is appended to the ledger
    as a registration before its run. Highest value: R1.a (baselines), R4.a (head content), R5.c (input-matched holding),
    RG10 (axis against flip in a new C2 layout, which turns the central contrast A12 into a prediction).

6b. Registered-design predictions (agent-written, owner-approved) tested on unseen networks
 - P26 door effect: declared confirmation on 12 held-out networks, C1 0.213 [0.150, 0.259], 12 of 12.
 - G39 horizon T-A: outcome B declared before training, held (6 of 6 below 0.1).
 - G55 report withdrawal T-B: outcome B declared before launch, held (RP 0.001, 6 of 6).
 - G21 matched-pair multiverse and G22 rooms multiverse: expectations declared 2026-11-24; C1 criterion fired (42 of 480).
 - P21 report control K5, P24 rate sweep (P1-P3 failed), A20 lesion (declared 2026-10-03, held).
 These can be written as predictions, with the author named as the registered design, not the owner.

6c. Postdictions only (no prediction recorded before the data, or the rule was applied to networks already analysed)
 - R1 central contrast A12 (flip 0.952 against axis 0.501): replicated three times, never registered before a run.
 - R1 distinct share by objective (G37, A26): n = 3 per cell, read after the pilot.
 - R2 step-0 geometry (E19, F07, G26, G73, H44): E19's owner statement (Brief:183-184) was written the same day as the
   step-0 data of ledger 31; treat as a postdiction.
 - R3 magnification law (G70): "no direction predicted" (EXPERIMENT_LEDGER.md:5402).
 - R4 rigid translation (G44): exploratory; the frozen second-archive criterion then failed (3 of 6, bar 5).
 - R5 partner fields (P29, P30): no prediction recorded; holding in Harland (G14) had a frozen rule whose outcome was
   "none of the four"; Duvelle (H43) is undecided after null correction.
 - A07 May sweep: the owner's "What I expect to find" was written in the same draft as the results.

7. ORDER OF THE PAPER
Introduction: question (3), owner expectations (6a items 1-4), then what the paper measures.
Results: Figure 1 (reference) -> Figure 2 (R1) -> Figure 3 (R2) -> Figure 4 (R3, failed prediction first) ->
Figure 5 (R4) -> Figure 6 (R5, mismatch stated as a model failure).
Discussion: failed predictions (value and delay laws, predictive distance, Carpenter direction); room-loss mechanism
and gradient-reach falsification (H48) named as the next paper; instruments that failed their known answers (S2).
```

#### A17. Branch atlas: all 368 branches since 1 April 2026 (5,358 lines; search it with grep rather than reading it whole)

Source: `~/symm/results/project7/overnight_20261130/atlas/branch_atlas.txt`

```text
BRANCH ATLAS OF THE PROGRAM, 2026-04-01 TO 2026-11-30
Written 2026-11-30 by the overnight atlas agent. Read-only extraction: no new computation, no repo, ledger or paper edit.
Scope decision: EXPERIMENT_LEDGER.md section 134 (line 6908). Companion: paper_architecture.txt in this folder.

COUNTS (counted from this file with a script: re.split on '=== BRANCH', then the destination field)
Branches: 368.
  main R1 23 | main R2 14 | main R3 6 | main R4 17 | main R5 13   (main total 73)
  supplement 88 | later paper 124 | closed: null worth reporting 12 | closed: uninformative 71
Status: supported 107, failed 99, partial 52, descriptive 49, void 36, not run 25.
Instrument known answer: passed 152, failed 91, not run or not applicable 125.
In version B: main.tex 53, supplementary.tex 36, unsure 16, absent 263.
prediction_before_data "not recorded": 130 blocks. A prediction quoted as written by the owner: 32 blocks.

DRAWBACKS OF THIS ATLAS
- The first commit with research content is 2026-04-01 (776981b8). No commit or file dates March 2026. "Since March"
  is read as "since the first commit".
- Seven agents extracted the blocks, one per period. Numbers were copied from the cited lines. They were not recomputed.
  Each block names its source line so that a reader can check it.
- The status field adds two values to the four requested: "partial" (some registered clauses pass, some fail) and
  "descriptive" (measured with no declared criterion). "not" in the counts above means "not run".
- Most predictions labelled "registered design" were written by agents before the data, under the owner's design rule
  and approval. They are not the owner's own words. Owner-authored text is labelled "author: owner".
- For map_dynamics (M blocks), most protocol files reached git in one commit on 2026-10-18 (9fa41aa9), after runs of
  2026-10-16 to 10-18. Git cannot show that those predictions came before the data.
- Branch boundaries are a judgement. Tracker runs, recounts, amendments, drafts and pure engineering are not branches
  and are cited inside the branch they serve.
- Path correction: blocks P29, P30 and others cite "cpu-angad symm_cosyne/harland2017/...". The files are at
  /mnt/data/manasvenkatasairavulapalli/symm_cosyne/harland2017/out/ (summary.txt, tests.csv), checked 2026-11-30.

DUPLICATES REMOVED (the kept block holds the same result)
F03 -> E18 and E20; F04 -> E24; F05 -> E28 and E29 (F05 added: untrained networks also pass O2 0.822 and O3 0.108,
EXPERIMENT_LEDGER.md:4546-4547); F06 -> E33 and E34; G10 -> E14; G11 -> E16; G12 -> E15; G13 -> E42; P34 -> A34;
P36 -> A38. Gaps in the id sequence come from these removals.

ID PREFIXES (period and source)
A  2026-04-01 to 2026-07-15 and the symmetry study, ledger section 1 rows 1-18 (EXPERIMENT_LEDGER.md 122-263).
P  October over-folding program, rounds 1-6, Cosyne and cue-aware follow-ups, ledger 2.8-2.17 and sections 10-16.
M  map_dynamics predictive-map program and project7 phase 0, ledger sections 3 and 4.
E  economics-of-maps master spec, ledger sections 17-37 (results scored in 38 or 40 are included here).
F  ledger section 38 (21-23 November running log), new questions only.
G  ledger sections 39-97 and the first section 98 (line 5606).
H  ledger from the second section 98 (line 5635) to section 135.

ABBREVIATIONS USED IN THE BLOCKS
L or LED or "ledger" = EXPERIMENT_LEDGER.md (L n = section n; L<number> with no space or "line" = line number).
RI = project5_symmetry/RESULTS_AND_IDEAS.md. RWL = project5_symmetry/scratch/rewrite/LEDGER.md (2026-10-01..04 run log).
PRG = project5_symmetry/program/. PRP = map_dynamics/docs/decisions/perception_rearing_policy.md.
SPEC = map_dynamics/docs/RESEARCH_SPEC.md. PROT = map_dynamics/configs/protocols/.
Brief = docs/brief_full_paper_20261120.md. Keeps doc = docs/what_a_predictive_map_keeps.md.
VB, B-main, B-supp = project5_symmetry/Report/biorxiv_updated/main.tex, supplementary.tex.
SP = Claude scratchpad of the session named in the block (may be gone). <sha>:<path>:<line> = a file in that commit.

BLOCK FIELDS
id, title, dates, question, prediction_before_data (quote, file:line, date, author), result (numbers, n, baseline,
source), status, instrument_known_answer, in_version_B, destination, reason, sources.

DESTINATION RULE
main Rk = evidence, decisive control or instrument for result Rk of ledger 134. supplement = secondary support,
robustness, or a failed instrument the paper must disclose. later paper = room-loss mechanism (ledger 127-133),
need/foraging/PPO experience, offline activity, wall change, value and delay laws, continual learning, rearing,
map_dynamics transfer, RL navigation. closed: null worth reporting = valid instruments and an informative null.
closed: uninformative = void, blocked, failed instrument, engineering, superseded or never run.

FIVE MOST IMPORTANT UNTIED BRANCHES (main destination, absent from version B)
1. G44 with G56 (R4): one translation explains 96.4% to 98.1% of the report-held room displacement (ledger 68), and a
   clamp of the room coordinate removes it, with crossed edits that invert labels in 10 of 10 networks (ledger 77).
   Prediction only: gap at most 0.000173 edges in 15 of 15. Version B has none of it. Drawback: the frozen second-archive
   criterion failed, 3 of 6 against a bar of 5.
2. P30 (R5): rat partner fields 0.307 against cell shuffle 0.090, 711 tests, 9 rats (ledger 2.15). Version B gives no
   number. Drawback: tests are pooled; there is no rat-level interval.
3. G14 with H43 (R5): rats hold compartment identity near 1 over time since entry (late alpha 0.73 to 1.08, 7 rats,
   ledger 41 H), and Duvelle rats stay at 0.408 to 0.501 against chance 0.25 in every bin (ledger 131, first copy).
   Networks fall to -0.10 to -0.01. Drawback: the frozen Harland rule gave "none of the four" outcomes.
4. G70 with E27, E28, F38 (R3): magnification follows view change, 0.834 trained against 0.691 at step 0, 35 of 36
   worlds (ledger 82); the owner's prediction that geometry follows predictive distance failed (E27, E28), and training
   lowers the predictive-distance partial in 6 of 6 worlds (F38). Drawback: the coefficient has no planted known answer.
5. E19 with F07, F08, G26 (R2): step-0 networks merge identical-input poses exactly (index 0.97-1.04), place tuning is
   present at step 0 in 0.742-0.876 of units in 70 of 70 networks (ledger 58), and several registered effects pass before
   training (ledger 38 audit). Drawback: the Y1 index reads 0.981 on a shuffled code (F08), so it holds only against
   the sham baseline.
Runner-up: G09, the only boundary-vector baseline in the record: trained matrices sit closer to the BVC model (0.737)
than to the predictive model (0.631), difference -0.106 [-0.118, -0.094] (ledger 40 G). It threatens R1 novelty.

============================================================================================================
=== BRANCH A01 ===
title: Replication of the Levenstein et al. 2024 pRNN baseline
dates: 2026-04-01 to 2026-04-22 (commits 776981b8, 5f8d63ce, 19d0c797)
question: Does the inherited pRNN code reproduce the published single-arena (L-shape) map before new experiments?
prediction_before_data: not recorded
result: not recorded. The project4 README states "the full `8e4`-trial replication run has not been completed yet" (5f8d63ce:project4_topology_before_geometry/README.md:19). Later work used the code (utils/Architectures.pRNN_th) without a recorded replication number.
status: not run
instrument_known_answer: not run
in_version_B: no
destination: closed: uninformative
reason: Engineering baseline with no recorded result; the symmetry networks later served as the working replication.
sources: 5f8d63ce:project4_topology_before_geometry/README.md; commits 776981b8, 19d0c797, 96f20f0f

=== BRANCH A02 ===
title: Project 3, generalization of map formation across 2D and 3D arenas
dates: 2026-04-07 to 2026-04-12 (commits bde38ce4, 250898de, 08c1849b, 2121e795)
question: Does pRNN map formation generalize across arenas of varied geometry and topology, and does transfer track structural (SR) similarity?
prediction_before_data: not recorded
result: no artifacts. The owner's plan records "P3 no artifacts" (ae5cf22a^:DEVELOPMENTAL_REFRAMING_PLAN.md:45). Source removed in ae5cf22a; only .pyc orphans remain (project5_symmetry/DATA_CATALOGUE.md:193).
status: not run
instrument_known_answer: not run
in_version_B: no
destination: closed: uninformative
reason: Code scaffold only; its transfer and curriculum questions reappear in map_dynamics and the rearing project.
sources: bde38ce4:README.md; ae5cf22a^:DEVELOPMENTAL_REFRAMING_PLAN.md:45; project5_symmetry/DATA_CATALOGUE.md:191-196

=== BRANCH A03 ===
title: Project 4, topology before geometry
dates: 2026-04-12 to 2026-04-22 (commits 5f8d63ce, 2121e795)
question: Does the topology of the learned map converge before its metric geometry during training?
prediction_before_data: "The centerpiece is the **developmental-ordering spine**: within each trained network, topology crystallizes before metric geometry" (ae5cf22a^:DEVELOPMENTAL_REFRAMING_PLAN.md:22-23; written 2026-06-04, after the April runs; author: owner)
result: void. The summary files have empty T_topology, T_geometry and gap columns (ae5cf22a^:project4_topology_before_geometry/logs/l_shape_standard_42_summary.csv, annulus_approx_42_summary.csv). Plan line 45: "P4 unrun". The July estimator then failed its known answer (A16).
status: void
instrument_known_answer: failed (betti-1 gap rule returns >= 1 on a disk, commit 5ed94a1d)
in_version_B: no
destination: closed: uninformative
reason: Never produced a convergence time; the topology instrument failed its planted b1 = 0 case.
sources: ae5cf22a^:project4_topology_before_geometry/logs/*_summary.csv; ae5cf22a^:DEVELOPMENTAL_REFRAMING_PLAN.md:45; commit 5ed94a1d

=== BRANCH A04 ===
title: Aliasing diagnostics of the arena suite
dates: 2026-04-12 to 2026-04-15 (commit 2121e795)
question: How much of each candidate arena is observationally aliased (identical local views)?
prediction_before_data: not recorded
result: identical patches at 70.2% to 83.4% of sampled positions in the listed arenas (for example ambiguous_junctions 80.7%, branching_tree 83.4%, checkerboard_large_period 70.2%) (ae5cf22a^:project4_topology_before_geometry/figures/aliasing_diagnostics/batch_summary.csv).
status: descriptive
instrument_known_answer: not run
in_version_B: no
destination: closed: uninformative
reason: Environment description that motivated the exact-symmetry arenas of project5; no network result.
sources: ae5cf22a^:project4_topology_before_geometry/figures/aliasing_diagnostics/batch_summary.csv

=== BRANCH A05 ===
title: Arenas with randomly distributed information (abandoned design)
dates: 2026-04-15 to 2026-04-16 (commits cbbe1e0c, bfa0c1d2)
question: Can a predictive network be studied in arenas whose informative cues are placed at random?
prediction_before_data: not recorded
result: abandoned before training. Commit message bfa0c1d2: "Recoded the entire arenas from scratch after realizing random information distribuiton wouldnt work due to loss function". No numbers recorded.
status: void
instrument_known_answer: not applicable
in_version_B: no
destination: closed: uninformative
reason: Design failure; it produced the C1/C2/C4 symmetric arenas used by every later branch.
sources: commit bfa0c1d2; project5_symmetry/environments/arena.py

=== BRANCH A06 ===
title: reasoning_geometry side project (pRNN probe of language-model reasoning states)
dates: 2026-05-06 to 2026-07-11 (commits 432cdf1c, ae5cf22a)
question: Not stated in a design file; the config trains a pRNN (hidden 256) on phi-2 states for ProntoQA (ae5cf22a^:reasoning_geometry/configs/cpu_config.yaml).
prediction_before_data: not recorded
result: not recorded
status: not run
instrument_known_answer: not run
in_version_B: no
destination: closed: uninformative
reason: Outside the program question; removed in ae5cf22a with no result.
sources: ae5cf22a^:reasoning_geometry/configs/cpu_config.yaml; commit ae5cf22a

=== BRANCH A07 ===
title: May symmetry sweep, S1/S2/S4 arenas with PAA, RA, SCI, C2 contrast and DTG
dates: 2026-04-22 to 2026-05-13 (commits ab9ba3a9, 03f6b2a3, 432cdf1c, 250a0b87)
question: "does rotational landmark symmetry cause map formation to fail?" (250a0b87:project5_symmetry/Report/r.tex:70-71)
prediction_before_data: not recorded. The section "What I expect to find" (250a0b87:project5_symmetry/Report/r.tex:165-167; author: owner) lists three outcomes ("global degeneracy and local collapse, ... global stability but local folding (the case we observe), or ... full robustness") and was written in the same draft as the results.
result: RA S1 0.097, S2 0.114, S4 0.217; PAA gain below 0.05 in every condition; SCI S4 0.889, S2 0.892, S1 0.984; decoding error S4 0.505 vs S1 0.442; p = 0.036 at n = 5 and 7 (250a0b87:project5_symmetry/Report/r.tex:74-86, 221-249).
status: supported (descriptive; the outcome "global stability, local folding" was named after the data)
instrument_known_answer: failed (RA and sRSA later classed as superseded readouts, project5_symmetry/KEY_RESULTS_BY_AUDIENCE.md:95-96; sRSA falls by 0.33 in C1 where nothing can fold, commit 500248b9)
in_version_B: no
destination: closed: uninformative
reason: Its metrics were replaced by leak-free phase decoding; its question is the origin of R1 and belongs in the Introduction narrative, not as evidence.
sources: 250a0b87:project5_symmetry/Report/r.tex; project5_symmetry/Report/archive/; commit 500248b9

=== BRANCH A08 ===
title: Head-direction ablation and map quality (May S4 ablation; July map-quality figure)
dates: 2026-05-06 to 2026-07-14 (commits 432cdf1c, a9e289b7, 3a584b6f)
question: Is the head-direction input needed for a spatial map to form?
prediction_before_data: not recorded
result: S4 sRSA 0.615 (HD_FULL) against 0.260 (HD_ABLATED) and 0.258 (HD_DEGRADED); final loss about 0.0190 against 0.0025 (250a0b87:project5_symmetry/Report/r.tex:308-321). July: const networks trained 80k steps without heading have place fields in 77% of units; "the map dies without the compass" retracted (commit 3a584b6f).
status: supported (narrowed: the map reverts to a view-only map; it does not fail)
instrument_known_answer: failed (sRSA is not a fold measure, commit 500248b9; untrained sRSA 0.24-0.26, RI:124)
in_version_B: no
destination: closed: uninformative
reason: Superseded by the silenced-heading analyses A52 and A53, which use validated readouts.
sources: 250a0b87:project5_symmetry/Report/r.tex:294-335; commits a9e289b7, 3a584b6f, 500248b9

=== BRANCH A09 ===
title: Spectral gap of the recurrent weights against symmetry order
dates: 2026-05-06 to 2026-05-13 (commit 250a0b87)
question: Does a stronger attractor (larger spectral gap of W_h) implement the folding?
prediction_before_data: not recorded
result: the spectral gap grows with symmetry order and goes with worse sRSA (250a0b87:project5_symmetry/Report/r.tex:288-292, 421-423); no n or statistic stated.
status: descriptive
instrument_known_answer: not run
in_version_B: no
destination: closed: uninformative
reason: No statistic, sRSA readout invalid for the fold; dynamics questions were redone in A59 and later sections.
sources: 250a0b87:project5_symmetry/Report/r.tex:286-292, 421-423

=== BRANCH A10 ===
title: Epsilon sweep, observation corruption phase transition
dates: 2026-05-10 to 2026-05-10 (commit 5b06988e)
question: Does map quality show a phase transition as observations are corrupted (epsilon 0 to 1)?
prediction_before_data: not recorded (script constants only: EPSILON_LEVELS 0.0-1.0, baseline S4 sRSA 0.707; 5b06988e:run_epsilon_sweep.py:27-31)
result: not recorded
status: not run
instrument_known_answer: not run
in_version_B: no
destination: closed: uninformative
reason: No output file survives in the repository.
sources: 5b06988e:run_epsilon_sweep.py; 50da2f39 (gen_stud merge, binaries left out)

=== BRANCH A11 ===
title: Developmental causal-structure thesis (HD-to-place edge, objective necessity, lesion-then-resume)
dates: 2026-06-04 to 2026-07-11 (ae5cf22a^:THESIS_FRAME.md:3; removed in ae5cf22a)
question: Is head-direction coding a causal prerequisite for place tuning in a predictive learner, specific to the predictive objective and invariant to experience schedule?
prediction_before_data: "Show that head-direction coding is a *causal prerequisite* for spatial tuning, locked three ways:" and "the edge is present under the predictive objective and **absent/reordered under a matched autoencoder**" (ae5cf22a^:THESIS_FRAME.md:43-49; written 2026-06-04; author: owner)
result: Tier 1 runs (HD-freeze lesion-then-resume, autoencoder control, spontaneous-only maturation) have no recorded output. Parts that ran under other branches: the k = 0 objective control (A27) and the initialization study (A54).
status: not run
instrument_known_answer: not run
in_version_B: no
destination: later paper
reason: Development and rearing questions belong to the next paper (project6); none of its causal tests ran.
sources: ae5cf22a^:THESIS_FRAME.md; ae5cf22a^:DEVELOPMENTAL_REFRAMING_PLAN.md

=== BRANCH A12 ===
title: The fold follows the invariance of the heading signal, not its information (ledger row 1)
dates: 2026-07-10 to 2026-10-02 (commit 2e722abe; RWL:340-347 fresh seeds 20-29)
question: Does a predictive RNN fold its code onto the quotient of the arena by the symmetry that its heading signal cannot break, independent of the information the signal carries?
prediction_before_data: not recorded (the July claim and the October replicate were scored without a prediction file; RWL:340 has no declaration)
result: C2, block decoder, n = 10 each: full 0.967, parity (flip) 0.952, axis 0.501, const 0.502; mirrored paths give identical states, max difference 0.000 (EXPERIMENT_LEDGER.md:133-137; RI:76-78). Current-input limit for flip 0.936 (R1-R5 program, planning file).
status: supported
instrument_known_answer: passed (block decoder; position-free codes read 0.483-0.500, RI:122; low power near 0.55, RI:123)
in_version_B: main.tex:289
destination: main R1
reason: Core evidence for R1; the axis and const fold is forced by the lemma, so the paper must state the flip-against-input-limit margin.
sources: EXPERIMENT_LEDGER.md section 2.1; RI 2.1; project5_symmetry/Report/data/phase_full_n10.csv

=== BRANCH A13 ===
title: Group-specific floors and the folding lemma (ledger row 2)
dates: 2026-07-10 to 2026-10-04 (commit 2e722abe; EXPERIMENT_LEDGER.md:150-159)
question: Does a |G|-way decoder of a folded code sit at the 1/|G| floor?
prediction_before_data: "a proof that a predictive code collapses onto the quotient X/G, so a |G|-way decoder is bounded by 1/|G|" (project5_symmetry/KEY_RESULTS_BY_AUDIENCE.md:22-24; written 2026-07; author: agent proposal; the bound follows from the theorem before the measurement)
result: C4 const four-way 0.248 against 0.25 (t = -1.36, p = 0.22, n = 8); axis 0.472 (EXPERIMENT_LEDGER.md:152-154). Round-1 exact ceiling 0.500 and networks 0.501-0.506 (EXPERIMENT_LEDGER.md:159).
status: supported
instrument_known_answer: passed (exact ceiling B, project5_symmetry/program/ANALYSIS_20261004.md:11)
in_version_B: main.tex:334
destination: main R1
reason: Panel (a) of the R1 figure; stated as a lemma (Nguyen et al. 2023 prior), not a learned result.
sources: EXPERIMENT_LEDGER.md section 2.2; project5_symmetry/Report/data/phase_s4_c4.csv (n = 4, DATA_CATALOGUE.md:151-158)

=== BRANCH A14 ===
title: Annulus replication of the fold (ledger row 3)
dates: 2026-10-02 to 2026-10-03 (RWL:324-336)
question: Does the fold need a square room, or does it hold on a looped arena?
prediction_before_data: not recorded for the phase result (the declared predictions at RWL:324-330 concern betti-1, see A15)
result: full 0.983, parity 0.935, axis 0.492, const 0.494, n = 6 each (EXPERIMENT_LEDGER.md:141-143; RI:81).
status: supported
instrument_known_answer: passed (block decoder, as A12)
in_version_B: supplementary.tex:60
destination: supplement
reason: Robustness of R1 to arena shape.
sources: EXPERIMENT_LEDGER.md section 2.1; RI 2.1; cpu-angad ~/symm/results/j4_a2/phase_block_*.csv

=== BRANCH A15 ===
title: Topology of the code by betti-1 (annulus B1, July TDA, topology arenas)
dates: 2026-07-10 to 2026-10-02 (commits 5ed94a1d, baa1d13f; RWL:283-330)
question: Does the population code have the loop topology of the arena, and does a folded annulus code wind twice?
prediction_before_data: "(a) Spectral-6 b1 = 1 on the 288-cell cloud ... (b) winding harmonic 1 full/parity, 2 axis/const" (RWL:324-326; written 2026-10-02 before scoring; author: registered design)
result: (a) axis 0/6 at b1 = 1 (b1 3-4), const 1/6 -> FAILED; (b) parity and full read harmonic 2 -> FAILED (RWL:325-329). PCA-6 b1 readout correct in 15 of 45 ideal codes, Spectral-6 44 of 45 (RI:124). July gap rule returned b1 >= 1 on a disk (commit 5ed94a1d).
status: failed
instrument_known_answer: failed (betti-1 estimators, RI:124; commit 5ed94a1d; RULES.txt names betti-1 as failed)
in_version_B: supplementary.tex:1043
destination: supplement
reason: A failed instrument the paper must disclose; no topology claim may rest on it.
sources: RWL:283-336; RI 2.6 and 2.7 item 1; project5_symmetry/Report/data/b1_readout_groundtruth.csv; commit 5ed94a1d

=== BRANCH A16 ===
title: Learned (path-integrated) compass folds and does not anchor (ledger row 4)
dates: 2026-07-11 to 2026-10-03 (commits f159ac9e, 66e7fe73; RWL:415-416)
question: Does a heading the network must integrate from angular velocity, with no absolute anchor, fold the symmetric arena or anchor to one orientation?
prediction_before_data: not recorded (E4 ground-truth thresholds were set in the selftest before the data: "anchoring frac_neg 0.507 cons 1.0; folded |D| 0.008 cons 0.535", RWL:303-305)
result: C1 0.969, C2 0.531, C4 0.525 (commit 66e7fe73); sign consistency 0.533 against fold ground truth 0.535 and anchoring 1.0, n = 10 (RI:79; EXPERIMENT_LEDGER.md row 4).
status: supported
instrument_known_answer: passed (E4 anchoring test, selftest 3/3, RWL:303-305)
in_version_B: supplementary.tex:67
destination: main R1
reason: Decisive control that the fold is not an artefact of a hand-made invariant encoding (reviewer objection peyrache:60-78).
sources: RI 2.1; project5_symmetry/Report/data/phase_learned_c2.csv; j2_learned/e4.csv

=== BRANCH A17 ===
title: Group transfer of a goal across look-alike places (ledger row 5)
dates: 2026-10-03 to 2026-10-03 (RWL:400-418)
question: What can a downstream learner do with a folded code: does a goal learned at one place spread to the places the heading cannot tell apart?
prediction_before_data: not recorded (selftest on ideal codes before the run, RWL:405)
result: goal leak to copies, C4: const 0.98/1.01/1.00, axis 0.00/1.01/0.00, full <= 0.02, n = 8 each; C2 and annulus axis/const/learned 0.99-1.02 (RI:87). C4 transfer R^2 within-copy control FAILED (RWL:411-415; RI 2.7 item 7).
status: supported (the leak readout; the C4 R^2 readout failed its control)
instrument_known_answer: passed (leak selftest 3/3, RWL:405); failed (C4 within-copy R^2 control)
in_version_B: main.tex:616
destination: supplement
reason: A consequence of R1, not one of the five results of ledger 134.
sources: RI 2.2; cpu-angad ~/symm/results/checks/group_transfer/

=== BRANCH A18 ===
title: TD learning of room-specific value (ledger row 6)
dates: 2026-10-03 to 2026-10-03 (RWL:362-367, 391-398)
question: Can a value readout on a frozen code learn a goal in one room and not its look-alike twin?
prediction_before_data: not recorded (dose gate fixed before networks: noise sd 0.05, RWL:289-293)
result: rotation criterion in 3.5 episodes (range 1-8), 8 of 8; translation never, cross AUC 0.499, 0 of 8; memoryless views baseline cross AUC 0.480-0.557 (RI:89; RWL:294-297).
status: supported
instrument_known_answer: passed (TD readout selftest 5/5 after redesign, RWL:289-293)
in_version_B: main.tex:630
destination: supplement
reason: Consequence of R1 and of the translated-room fold.
sources: RI 2.2; EXPERIMENT_LEDGER.md section 2.3; cpu-angad ~/symm/results/checks/c2v2/

=== BRANCH A19 ===
title: Interference cost of the fold and the masking test (ledger row 7)
dates: 2026-10-03 to 2026-10-03 (RWL:385-390, 425-431)
question: Does learning at a look-alike place in the other room erode the value learned in the first?
prediction_before_data: "Prediction declared before the run: if room-B learning causes the within-room decline, masking it removes the decline." (RWL:426-427; written 2026-10-03; author: registered design)
result: within-room value falls 0.0231 under translation against 0.0023 under rotation (p = 0.0086); masking room-B learning drops it to 0.0026, smaller in 8 of 8 (p = 0.0078) (EXPERIMENT_LEDGER.md:163-168).
status: supported
instrument_known_answer: passed (same TD readout as A18)
in_version_B: main.tex:607
destination: supplement
reason: Behavioural consequence of R1; matches Grieves 2016 and Smith 2019 in kind, outside the five results.
sources: EXPERIMENT_LEDGER.md section 2.3; RI 2.2; cpu-angad ~/symm/results/checks/c2_maskB/

=== BRANCH A20 ===
title: Heading lesion at test time and value learning in rotated against translated rooms (ledger row 8)
dates: 2026-10-03 to 2026-10-03 (RWL:432-445)
question: Does silencing heading fold rotated rooms (losing room-specific value) and leave translated rooms unchanged?
prediction_before_data: "Predictions declared before the run (rotation loses room-specific value, translation unchanged)." (RWL:436-437; written 2026-10-03; author: registered design)
result: rotation cross AUC 1.000 -> 0.521 (0 of 8 reach criterion), leak -0.09 -> +0.96; translation unchanged 0.499; interaction p = 0.0002 (EXPERIMENT_LEDGER.md:170-172). Within-room value also drops under full lesion in both arrangements (RWL:444-445).
status: supported
instrument_known_answer: passed (TD readout; silence lesion, not randomize, see A52)
in_version_B: main.tex:566
destination: main R5
reason: The model side of the HD-dependence comparison with Harland et al. 2017 (R5 evidence atlas "HD dependence, model").
sources: EXPERIMENT_LEDGER.md section 2.3; RI 2.2; cpu-angad ~/symm/results/checks/c2_lesion/

=== BRANCH A21 ===
title: Kernel theory of readout learning on frozen codes, and the fold as a spectral fact (ledger row 9)
dates: 2026-10-03 to 2026-10-04 (RWL:479-492)
question: Does a theory with nothing fitted (Canatar et al. 2021) predict readout learning curves, value leak and interference from the frozen code?
prediction_before_data: "EXPECTATIONS: \"folded learns invariant target faster\" holds for axis ... FAILS for const" (RWL:485-486; the expectation was stated before scoring, the verdict after; author: agent proposal)
result: 591 of 592 fits beat 20 eigenvalue shuffles, log10 error 0.117 against 1.45; TD fixed point 0.999 vs measured 1.001 (translation); "folding speeds invariant learning" FAILED for const 0.219 (EXPERIMENT_LEDGER.md:179-191). Non-invariant variance folded 0.0016-0.0035 against lifted 0.22-0.60 (RI:80). Recomputed over all arenas: 0.143 against 1.597 (RWL:552-554).
status: supported (the theory); failed (the declared speed expectation for const)
instrument_known_answer: passed (ground truth 32 of 38; the 6 fails at the near-ridgeless ridge, RWL:491-492)
in_version_B: main.tex:643
destination: supplement
reason: ML-reader consequence of R1; not among the five results.
sources: EXPERIMENT_LEDGER.md section 2.4; RI 2.3; cpu-angad ~/symm/results/checks/spectral/

=== BRANCH A22 ===
title: Training dynamics, staged fold then separation (ledger row 10)
dates: 2026-10-03 to 2026-10-03 (RWL:493-507)
question: When during training do the fold and the separation of rotated rooms appear?
prediction_before_data: declared in PREDICTIONS_20261003T135711Z.txt "written before scoring" (RWL:494); file text not opened here. Verdict: "P1 FAILED as declared only at the untrained proxy ... P2 held 6/6 ... P3 held 13/14 ... P4 held" (RWL:503-506)
result: rotated rooms: separation 0.106 -> 0.011 (steps 0-250), then 0.015 -> 0.398 (steps 1000-8000); repetition 0.746 -> 0.975 -> 0.139, n = 8; C2 separation before map 10 of 10, C4 map before separation 8 of 8 (EXPERIMENT_LEDGER.md:197-207).
status: supported (P1 failed at the untrained proxy only)
instrument_known_answer: passed (path-held-out room decoder, RWL:498-501); the untrained-proxy failure is estimator noise (RI 2.7 item 8)
in_version_B: supplementary.tex:1304
destination: main R2
reason: The rotated-room trajectory from step 0 is panel (b) of the R2 figure; it also contradicts the word "refines" (non-monotone).
sources: EXPERIMENT_LEDGER.md section 2.5; RI 2.4; cpu-angad ~/symm/results/checks/dynamics/all_checkpoints.csv

=== BRANCH A23 ===
title: Closed-loop navigation with blanked views, U1 and U1b (ledger row 11)
dates: 2026-10-03 to 2026-10-03 (RWL:446-468)
question: Do folded networks navigate by their map, and do their errors follow the symmetry group?
prediction_before_data: "P1  trained full networks clearly beat untrained ones ... P3  untrained networks fall to the memoryless level" (project5_symmetry/scratch/rewrite/u1b_predictions.txt:3-12; written 2026-10-03 13:10 UTC before scoring; author: registered design)
result: blanked views: trained full 0.904, untrained 0.497, memoryless 0.07 (P1 held); P3 FAILED (0.49 against 0.07); U1 with views: untrained reaches 0.79, so U1 shows input symmetry (EXPERIMENT_LEDGER.md:212-231).
status: partial
instrument_known_answer: passed (q readout ground truth 28/28; the logit readout failed and was replaced, RWL:449-451)
in_version_B: main.tex:653
destination: later paper
reason: Behaviour and navigation lie outside the representation-geometry scope of ledger 134.
sources: EXPERIMENT_LEDGER.md section 2.6; RI 2.5; cpu-angad ~/symm/results/checks/u1/, u1b/

=== BRANCH A24 ===
title: Paired-goal navigation test (ledger row 12)
dates: 2026-10-03 to 2026-10-04 (RWL:463-468; RI 2.7 item 14)
question: Do full networks report the same goal twice, and do folded networks show the quotient signature rather than anchoring?
prediction_before_data: "full networks give (e1, e2) == (0, 0) in >= 0.80 of trials" (project5_symmetry/scratch/rewrite/u1b_predictions.txt:13-15; written 2026-10-03; author: registered design)
result: full networks 0.319 (C2, n = 10) and 0.457 (C4, n = 8) against 0.80; folded networks show the quotient signature in 0.972-0.999, matched rotations 0.0 (EXPERIMENT_LEDGER.md:216-224). Cause of the full-network failure not tested.
status: failed (full-network clause); supported (folded clause)
instrument_known_answer: passed (oracle 0.97, RWL:459-461)
in_version_B: supplementary.tex:1542
destination: later paper
reason: Navigation behaviour; the folded-network clause duplicates A16 and A12.
sources: EXPERIMENT_LEDGER.md section 2.6; RI 2.5; project5_symmetry/Report/data/blind_navigation_pair.csv

=== BRANCH A25 ===
title: Delayed reconstruction objective, E3 (ledger row 13)
dates: 2026-10-02 to 2026-10-03 (RWL:306-308, 377-382)
question: Does an objective that reconstructs a delayed view (not the next view) still build a map, so that the fold can be tested without prediction?
prediction_before_data: "E3 gate: report map quality first; if sRSA stays at the untrained level, \"no axis/parity split\" is uninformative." (RWL:308-309; written 2026-10-02; author: registered design)
result: sRSA 0.164-0.180 for every encoding, below untrained 0.24-0.26; phase block 0.500-0.506 for every encoding including full; no map forms (RWL:378-382).
status: void (the gate failed, so the test cannot address the objective question)
instrument_known_answer: passed (sRSA scale: ideal 0.998, untrained 0.24-0.26, RI:124)
in_version_B: main.tex:1162
destination: closed: uninformative
reason: No map formed, so it says nothing about prediction against reconstruction; R1.c replaces it.
sources: RI 2.7 item 2; EXPERIMENT_LEDGER.md section 2.7 row 2; cpu-angad ~/symm/results/j5_d1, j5_d3

=== BRANCH A26 ===
title: Objective control across horizons k = 0, 1, 3, 5 (reconstruction against prediction)
dates: 2026-07-10 to 2026-10-04 (commits a9e289b7, 5a1a9047; RWL:557-560)
question: Does the heading dissociation need prediction, or does reconstruction of the current view (k = 0) produce it too?
prediction_before_data: not recorded
result: at k = 0 all four encodings sit at chance (axis against parity p = 0.59); at k = 1 the dissociation appears (p = 0.002) (commit 83541fba slide text; KEY_RESULTS_BY_AUDIENCE.md:25-27). Claim narrowed: "an objective that does not require self-motion integration does not recruit the compass" (commit 5a1a9047). n = 3 per cell (R1-R5 program R1 3b, reviewers fiete:166-176).
status: supported (narrowed; n = 3, one arena)
instrument_known_answer: passed (block decoder); k = 0 is an identity task with heading irrelevant to the target (RWL:557-558)
in_version_B: main.tex:369
destination: main R1
reason: The objective source of geometry in the paper question; needs R1.c (n = 5, heading-in-target reconstruction) before it carries a claim.
sources: KEY_RESULTS_BY_AUDIENCE.md H3; commits a9e289b7, 5a1a9047, 83541fba; RWL:557-560

=== BRANCH A27 ===
title: Offline replay content, coverage and sequenceness (ledger row 14; July replay horizon)
dates: 2026-07-10 to 2026-10-04 (commits 1a284640, 11668327, a81747d8, 7226c384; RWL:508-519)
question: Does the fold set what offline replay contains, and does replay need prediction?
prediction_before_data: declared predictions written "18:01:11Z before first output 18:01:48Z" (RWL:509); verdicts "FAILED: P1 threshold (folded confidence <= 0.10), P3 for parity, P5 for parity, P6 except full, P7 vs full" (RWL:516-517; author: registered design)
result: copy content follows the fold (lifted 0.472-0.493 against folded 0.095-0.173); within-copy coverage tracks heading bits (full 0.836, parity 0.248, axis 0.300, const 0.189) (RWL:510-515). July: sequenceness full 0.53, wake 0.56, cell shuffle 0.25 (commit 7226c384). Claims withdrawn: "extent follows heading information" and "the fold sets the content of replay" (RI 2.7 item 16). Untrained rollouts also clear the sequenceness null, 0.175 against 0.05 (ledger 31 replay audit, cited in R1-R5 program (d)).
status: failed
instrument_known_answer: failed (coverage and sequenceness decode raw position with ridge, which a folded code defeats, RI 3 item 11; untrained networks pass)
in_version_B: supplementary.tex:1252
destination: later paper
reason: Offline activity is out of scope (ledger 134; R1-R5 program (c)); VB supplementary.tex:1252 contradicts the record and must change.
sources: RI 2.7 item 16; RI 3 items 7 and 11; RWL:508-519; commits 7226c384, 11668327

=== BRANCH A28 ===
title: Architecture generality, GRU, LSTM and transformer (ledger row 15, L1)
dates: 2026-10-03 to 2026-10-04 (RWL:581-592)
question: Do other next-step predictors fold and separate like the pRNN?
prediction_before_data: predictions file 20261003T175327Z "before training" (RWL:581); text not opened here. Verdict: "P1, P2, P4 held; P3 (lift) FAILED 17/30" (RWL:586-587; author: registered design)
result: fold 42 of 42 (mirror identity); parity lift GRU 0.869 (1 of 5), LSTM 0.905 (2 of 5), transformer 0.514 (0 of 10); transformer predicts held-out views better (val loss 2e-6 against 3.2e-4) while separating no partners; GRU and LSTM loss still falling (RWL:583-592, 623-624).
status: partial
instrument_known_answer: passed (l1_adapter_run.py validated against stored pRNN rows, RI:345)
in_version_B: main.tex:449
destination: main R1
reason: Feeds R1.d; the result is not interpretable until the architectures are trained to convergence.
sources: RI 2.7 item 10; checks/L1/l1_verdicts.txt; RWL:581-592

=== BRANCH A29 ===
title: GRU with the pRNN five-step rollout, L1b
dates: 2026-10-04 to 2026-10-04 (RI:338-348; RWL:672-677)
question: Does the five-step rollout objective, not the recurrent cell, explain why parity lifts the fold more in pRNN than in a next-step GRU?
prediction_before_data: "if the rollout explains the lift, GRU-k5 parity phase_block >= 0.93 in >= 4/5 seeds. Against: parity <= 0.905" (RI:344-345; written 2026-10-04 before training; author: registered design)
result: parity 0.908 [0.883, 0.928], 0 of 5 at or above 0.93; paired gain over next-step GRU +0.038, 4 of 5, p = 0.19 (RI 2.7 item 15).
status: partial (between the declared bars)
instrument_known_answer: passed (same adapter as A28)
in_version_B: unsure
destination: supplement
reason: Architecture robustness detail for R1.d.
sources: RI 9 (L1b design); RI 2.7 item 15; checks/L1/L1b/

=== BRANCH A30 ===
title: Slow units escape the fold, L5 (ledger row 16)
dates: 2026-10-04 to 2026-10-04 (RWL:595-605)
question: Do units with a long time constant (20% of units, tau 50) keep the room across translated rooms?
prediction_before_data: "P6 (escape the fold: dwell 10+ >= 0.60) FAILED at 0.567, as the agent expected in advance" (RWL:602-603; author: registered design; prediction file not opened)
result: translation dwell 10+ 0.488 -> 0.567 (8 of 8, p = 0.0078), below the bar 0.60; rotation entry discrimination -0.065 (0 of 8); untrained no gain (RI 2.7 item 12).
status: failed
instrument_known_answer: passed (dwell decoder; bins not cell-stratified, RWL:604-605)
in_version_B: unsure
destination: later paper
reason: An added mechanism for holding the room; the room-holding mechanism moves out of this paper (ledger 134).
sources: RI 2.7 item 12; cpu-angad ~/symm/results/checks/L5/L5_room_networks.csv

=== BRANCH A31 ===
title: Context latent with multiplicative gain, L6 and L6b (ledger row 17)
dates: 2026-10-03 to 2026-10-04 (RWL:573-580, 646-657)
question: Can a context pathway hold a compromise geometry (rate code for the room without a position lift) under a weak room cue?
prediction_before_data: "Declared compromise prediction P1 FAILED" (RWL:574-575); L6b predictions in PREDICTIONS_L6b_20261003T192555Z.txt "written before training" (RWL:579-580); text not opened (author: registered design)
result: L6 block_logit 0.520-0.545 against bar 0.55 (baseline 0.514-0.533); L6b no variant met the compromise; IA at the strongest cue 0.573 against control 0.538, p = 0.0022 (RI 2.7 items 9 and 13). Gated context decodes room (0.551-0.632) but little reaches the hidden state.
status: failed
instrument_known_answer: failed (rate-asymmetry readout: synthetic weak rate remap 0.043 against fold 0.039, RWL:653-654); training tint quantized to 4 levels (RWL:520-530)
in_version_B: supplementary.tex:1583
destination: later paper
reason: An added context mechanism for room holding; out of scope with the room-loss mechanism.
sources: RI 2.7 items 9 and 13; RWL:520-530, 573-580, 646-657

=== BRANCH A32 ===
title: Spiers rate remapping under a graded cue (weakbreak sweep, cue pass-through)
dates: 2026-07-13 to 2026-10-04 (commits b87d39f2, 177c30c9; RWL:520-546, 665-668)
question: Do translated rooms with a weak distinguishing cue show the Spiers et al. 2015 partial fold (rate discrimination before position)?
prediction_before_data: "the predicted Spiers-signature ordering (rate discrimination departing before position)" (commit 177c30c9 message, written with the result; no earlier file found) -- not recorded before data
result: the ordering does not appear; repetition at ceiling; rate asymmetry 0.007-0.009 below the aliased synthetic code 0.011 (RI 2.7 item 17). Pass-through: networks trained at tint 0 and tested at 2/255 read 0.537 against 0.538 for networks trained at 2/255 (p = 0.44): the cue-graded room signal is input-driven (RWL:665-668).
status: failed (not reproduced)
instrument_known_answer: failed (rate-asymmetry readout insensitive, RWL:653-654; tint rounded to 4 effective levels in training, RWL:520-530)
in_version_B: supplementary.tex:866
destination: supplement
reason: An animal mismatch under R5 that the paper must state; the instrument defect must be disclosed.
sources: RI 2.7 item 17; RI 3 item 8; project5_symmetry/Report/data/weakbreak_snr.csv, cue_passthrough.csv

=== BRANCH A33 ===
title: Landmark-reset head-direction ring, L4 (ledger row 18)
dates: 2026-10-04 to 2026-10-04 (RI:323-331; RWL:593-596)
question: Can a head-direction ring reset by landmarks anchor the network so that it does not fold?
prediction_before_data: "Prediction: ring_lm anchors (corrected consistency >= 0.90, 30-70% flipped); against: <= 0.65." (RI:329-330; written 2026-10-04 before the gate; author: registered design)
result: the ring-only gate never passed (instar best s2 commit 0.40, covariance 0.36, bar 0.80); no network trained (RWL:593-596).
status: not run
instrument_known_answer: failed (ring-only gate)
in_version_B: supplementary.tex:758
destination: closed: uninformative
reason: Blocked at the gate; the question returns as R1.h with a different ring.
sources: RI 9 (L4 design); RI 2.7 item 11; cpu-angad ~/symm/results/checks/L4/GATE_RESULT.txt

=== BRANCH A34 ===
title: Successor-representation alignment (May SR geometry; reviewer W4 test)
dates: 2026-05-12 to 2026-10-04 (250a0b87:project5_symmetry/Report/r.tex:394; RI:362-368)
question: Is the folded geometry the successor representation of the quotient, beyond a smooth spatial kernel?
prediction_before_data: "P3  SR beyond smoothness ... CKA(net, SR_G) exceeds max over sigma of CKA(net, GAUSS_G) in at least 8 of 10 networks" with "Prior: ... P3 uncertain, about 0.4" (project5_symmetry/scratch/rewrite/sr_PREDICTIONS_20261004T104500Z.txt:6-9; written 2026-10-04 before scoring; author: registered design)
result: May: Spearman r = 0.66 between SR distances and the S4 neural RDM (250a0b87:project5_symmetry/Report/r.tex:394). October: folded networks prefer the folded SR (10/10, 8/8); half encoding 0/10 and 0/8; SR beats a smooth Gaussian kernel in 0 of 76 (RI:362-368).
status: failed (P3 and the half clause)
instrument_known_answer: failed (CKA and RSA cannot tell the fold from smoothness; RI:367)
in_version_B: main.tex:907
destination: closed: null worth reporting
reason: Global similarity measures are not a test for the fold; this rules out an SR reading of R1 at the level of global geometry.
sources: RI:362-368; Report/data/sr_alignment.csv; EXPERIMENT_LEDGER.md:258-263

=== BRANCH A35 ===
title: Decoder leak mechanism and the residual above chance
dates: 2026-10-02 to 2026-10-02 (RWL:337-376)
question: Is the folded code's residual above 0.5 (0.552) a real signal, or a path-identity leak of the orbit-held-out decoder?
prediction_before_data: owner expectation: "user challenged the residual finding (\"my work was pretty robust\")" (RWL:348; 2026-10-02, after the first block-decoder result; author: owner)
result: position-free codes read 0.771 (one-hot path identity) and 0.871 (path fingerprint) on the orbit-held-out decoder and 0.483-0.500 on the block decoder; the anchoring alternative is rejected by E4 (consistency 0.528-0.534) (RWL:362-376; RI:122).
status: supported (the residual is a leak; the paper's "real residual" claim was corrected, RI 3 item 1)
instrument_known_answer: passed (planted position-free codes)
in_version_B: main.tex:471
destination: supplement
reason: Instrument validation behind every R1 decoder number.
sources: RWL:337-376; project5_symmetry/analysis/leak_mechanism.py; cpu-angad ~/symm/results/checks/leak_mechanism.txt

=== BRANCH A36 ===
title: Translated against rotated twin rooms (in-silico Grieves et al. 2016)
dates: 2026-07-10 to 2026-10-03 (commits a9e289b7, 0cdb7af6; RWL:383-386)
question: With identical observation streams, do translated rooms fold onto one map and rotated rooms separate?
prediction_before_data: not recorded
result: n = 8 per arrangement: translation repetition 0.997, room decode 0.515; rotation repetition -0.080, room decode 0.998; every translation network separates from every rotation network, p = 1.6e-4 (commits 0cdb7af6; KEY_RESULTS_BY_AUDIENCE.md:72-74). Replicate: translation 0.511/0.509/0.997, rotation 0.988/0.998/-0.092 (RWL:383-384). Rotated-room sign depends on the frame (R1-R5 program R5 3b).
status: supported
instrument_known_answer: passed (path-held-out room decoder, RWL:384-386)
in_version_B: main.tex:133
destination: main R5
reason: The network side of the rat repetition comparison (R5 statement); also R1 evidence.
sources: project5_symmetry/Report/data/compartments.csv; RWL:383-386; commit 0cdb7af6

=== BRANCH A37 ===
title: Room memory on entry, path-held-out by dwell
dates: 2026-10-03 to 2026-10-04 (RWL:384-388, 538-540)
question: Does the translated-room network hold any room memory after entering a room, and for how long?
prediction_before_data: not recorded
result: path-held-out room decoding 0.634 in steps 0-2 (8 of 8 above 0.5, p = 0.0078), 0.518 in steps 3-9, 0.493 after 10; cell-balanced entry bin 0.645 against memoryless 0.473 (RWL:385-388; RI 3 item 2).
status: supported
instrument_known_answer: passed (cell-stratified memoryless control, RWL:538-540)
in_version_B: unsure
destination: main R5
reason: The earliest measurement of the network side of "holding compartment identity"; R5 compares it with rats.
sources: RI 2.2 "Room memory on entry"; project5_symmetry/analysis/room_dwell_control.py; cpu-angad ~/symm/results/checks/room_block/

=== BRANCH A38 ===
title: Four-room Spiers maze and its path-held-out replicate (C4R)
dates: 2026-07-11 to 2026-10-04 (commits 325b3596, 7dd09e01; RI:350-360; RWL:659-664)
question: Do four translated identical rooms fold onto one map, and is the four-room decode excess path identity?
prediction_before_data: "with whole paths held out, room decoding is at chance (mean within 0.25 +- 0.01, Wilcoxon against 0.25 p > 0.05). Against: mean >= 0.26 with 8/8 networks above 0.25." (RI:356-357; written 2026-10-04; author: registered design)
result: July: room decode gen 0.262, kNN-seen 0.268 (chance 0.25), repetition 0.994, within-room R^2 0.96, n = 8 (commit 7dd09e01). C4R: declared test INCONCLUSIVE, path_logit 0.238, the null sits below chance (memoryless 0.235); entry bin 0.273 against 0.236, 8 of 8 (RWL:659-663).
status: supported (fold); void (the declared path-held-out test)
instrument_known_answer: failed (four-room path-held-out null below chance, RWL:659-661)
in_version_B: main.tex:168
destination: supplement
reason: Robustness of the R5 network side at the rodent room count.
sources: project5_symmetry/Report/data/compartments4.csv; RWL:659-664

=== BRANCH A39 ===
title: Hockeimer et al. 2023 CA1 city-block reanalysis
dates: 2026-07-11 to 2026-07-11 (commits 6d970758, 92e56e92)
question: Do repeating CA1 fields in same-orientation (translation-related) alleys share a directional preference?
prediction_before_data: "Our prediction: repeating fields in translation-related (same-orientation) alleys are HD-indistinguishable and should fold onto a shared directional preference." (commit 6d970758 message; written with the result; author: agent proposal) -- not recorded before data
result: same-orientation field-pair DI correlation r = +0.23 (p = 2e-4; shuffle-null p = 0.007), ICC = 0.31, 120 fields, 5 rats; two rats give 165 of 238 fields (commit 6d970758; DATA_CATALOGUE.md:173). Raw data gone from the drive (DATA_CATALOGUE.md:179-183). No ledger section (R1-R5 program TRACE GAP).
status: supported (untraced: no ledger section, raw data absent)
instrument_known_answer: not run (shuffle null only; no planted code)
in_version_B: no
destination: main R5
reason: The only second animal data set on repetition; it enters R5 only after re-download, a ledger section and R5.j.
sources: project5_symmetry/Report/data/hockeimer_summary.csv; project5_symmetry/analysis/hockeimer_reanalysis.py; DATA_CATALOGUE.md:173-183

=== BRANCH A40 ===
title: City-block maze in the model
dates: 2026-07-11 to 2026-07-15 (commits c193a3f6, 5215e5c9)
question: Do networks trained on a city-block maze show same-orientation directional correlation of repeated fields, as in Hockeimer CA1?
prediction_before_data: not recorded
result: r = 0.62 same orientation against 0.02 orthogonal, 8 networks, 3,985 units; VB states the pattern "is not unique to a fold" (main.tex:695-697).
status: supported (descriptive of the model; not diagnostic of the fold)
instrument_known_answer: failed (a non-fold code gives the same pattern, VB main.tex:697)
in_version_B: main.tex:690
destination: supplement
reason: Model counterpart of A39; it cannot test the fold, so it supports R5 only as a matched readout.
sources: project5_symmetry/analysis/run_cityblock.py; VB main.tex:686-712

=== BRANCH A41 ===
title: Noisy compass robustness
dates: 2026-07-10 to 2026-07-11 (commits 383721e2, b860e7bc)
question: Does the heading dissociation survive a compass rotated by 90 degrees on 30% of steps?
prediction_before_data: not recorded
result: axis 0.556 against parity 0.922, U = 0, p = 0.0022, n = 6; separation 0.403 -> 0.367 (commit b860e7bc).
status: supported
instrument_known_answer: passed (block decoder as A12)
in_version_B: main.tex:305
destination: supplement
reason: Robustness of R1 (reviewer objection on a clean one-hot heading).
sources: project5_symmetry/Report/data/phase_noisy.csv; commit b860e7bc

=== BRANCH A42 ===
title: Isometry to the quotient (Kruskal stress against d_X and d_{X/G})
dates: 2026-07-14 to 2026-07-15 (commit 500248b9; BIOLOGY_LEDGER.md:436-441)
question: Of which space is the population manifold a metric map: the arena X or the quotient X/G?
prediction_before_data: not recorded
result: by argmin stress 110 of 112 networks match their encoding; C2 axis fits X/C2 at 0.190 against 0.468 for X; sham order-2 group control prefers true C2 by 0.343 (commit 500248b9). Correction: "\"110 of 112 networks\" is really 103"; all 8 s4/axis networks fit X/C4 better because a larger group always fits a compressed code better (BIOLOGY_LEDGER.md:436-440).
status: partial (stress is biased toward over-folding where groups nest)
instrument_known_answer: failed (bias toward larger groups, BIOLOGY_LEDGER.md:438-440; no planted code run)
in_version_B: main.tex:1189
destination: main R1
reason: The positive geometric form of R1; it needs a planted-code gate and the bias correction before use.
sources: project5_symmetry/analysis/isometry_quotient.py; BIOLOGY_LEDGER.md 5d; commit 500248b9

=== BRANCH A43 ===
title: Fold ratio under PCA, Isomap and t-SNE (manifold robustness)
dates: 2026-07-11 to 2026-07-14 (commits 3f180d71, 43cd9390)
question: Is the superposition of twins a property of the state space or of the linear projection?
prediction_before_data: not recorded
result: fold ratio below 1 only for axis in C2 in all four representations; regenerated at n = 10: 0.457 +- 0.004 (commit 43cd9390). The PCA/Isomap/t-SNE file has n = 1 per condition (DATA_CATALOGUE.md:141-147).
status: supported (PCA and full space at n = 10); void (Isomap and t-SNE, n = 1)
instrument_known_answer: failed (Isomap misses a known 2-D attractor map, R1-R5 program R2; RULES.txt lists Isomap as failed)
in_version_B: supplementary.tex:1077
destination: supplement
reason: Robustness of R1 in the full state space; the Isomap and t-SNE rows must go.
sources: project5_symmetry/Report/data/manifold_robustness.csv; project5_symmetry/analysis/export_manifold.py

=== BRANCH A44 ===
title: Diffusion-map geometry of the manifolds
dates: 2026-07-11 to 2026-07-11 (commit 0b6734c4)
question: Does the C2 fold survive in diffusion distance, and do looped arenas show loop structure?
prediction_before_data: not recorded
result: orbit-mate/neighbour ratio 0.22 (axis) against 3.79 (full); loop score 0.61-0.83 looped arenas, 0.09 open arena (commit 0b6734c4). No seed column, n = 1 per condition (DATA_CATALOGUE.md:145-146).
status: void (n = 1)
instrument_known_answer: not run
in_version_B: supplementary.tex:1057
destination: closed: uninformative
reason: One network per condition and no planted check.
sources: project5_symmetry/Report/data/diffusion_maps.csv; DATA_CATALOGUE.md:145-146

=== BRANCH A45 ===
title: Cell properties, cell-type composition and mixed selectivity
dates: 2026-07-11 to 2026-07-14 (commits 170d5f5e, 1ae12a06, e1e8393e, 0fafeb54)
question: Which single-cell property carries a symmetry-specific (fold) component beyond degradation that also occurs in C1?
prediction_before_data: not recorded
result: field count carries the largest symmetry-specific component (0.61; +0.356 fields per cell, p = 9.1e-5); coherence -0.26; spatial information, sparsity and selectivity move by the same amount in C1; fields per place cell 1.78 -> 3.39; mixed selectivity 0.225 -> 0.332 (commits e1e8393e, 0fafeb54). field_stats.csv and cell_properties.csv disagree on field counts (BIOLOGY_LEDGER.md:469-470).
status: supported (field count); partial (the "only readout" claim was an overclaim, commit 0fafeb54)
instrument_known_answer: not run
in_version_B: supplementary.tex:284
destination: supplement
reason: Single-cell readouts for R5 comparisons; two files disagree and must be reconciled.
sources: project5_symmetry/analysis/cell_properties.py, cell_types.py; Report/data/cell_types.csv

=== BRANCH A46 ===
title: Boundary-vector-cell tuning of units
dates: 2026-07-14 to 2026-07-14 (commit 8dacfa82)
question: Is repetition explained by boundary-vector cells (Uria et al. 2020), or is the BVC code downstream of the heading?
prediction_before_data: not recorded
result: BVC-like units 41.6% (C1, full) and 61.2% (C4); compass ablation drops them to 14.0% and 0.8%; axis and parity both carry BVC codes (C2 29.2% against 22.1%) and fold oppositely (0.552 against 0.955) (commit 8dacfa82).
status: supported
instrument_known_answer: not run (no planted BVC code)
in_version_B: main.tex:903
destination: supplement
reason: Answers the BVC objection at unit level; the input-level BVC baseline (R1.a) is still missing.
sources: project5_symmetry/analysis/bvc_tuning.py; commit 8dacfa82

=== BRANCH A47 ===
title: Population-vector remapping between symmetry images
dates: 2026-07-11 to 2026-07-11 (commits 170d5f5e, baa1d13f)
question: In the Leutgeb remapping metric, does the network fail to remap symmetric locations when the heading cannot break the symmetry?
prediction_before_data: not recorded
result: PV correlation about 0.98 under invariant encodings against 0.28 under full; C2 axis 0.98 against parity 0.58 (commit baa1d13f).
status: supported
instrument_known_answer: not run
in_version_B: supplementary.tex:292
destination: supplement
reason: A remapping-vocabulary readout of R1 for systems readers.
sources: project5_symmetry/analysis/remapping.py; Report/data/remapping.csv

=== BRANCH A48 ===
title: Prospective (anticipatory) field control across horizons
dates: 2026-07-11 to 2026-07-11 (commit 170d5f5e)
question: Do place fields shift toward future positions as the prediction horizon k grows from 0 to 5?
prediction_before_data: not recorded
result: null; fields track the current position (commit 170d5f5e). Numbers not stated in the commit.
status: failed (null)
instrument_known_answer: not run
in_version_B: no
destination: closed: null worth reporting
reason: A clean null against a common SR expectation of prospective fields; one line in the supplement suffices.
sources: project5_symmetry/analysis/prospective.py; commit 170d5f5e

=== BRANCH A49 ===
title: Rate-map symmetry index of single units
dates: 2026-07-10 to 2026-07-14 (commits 6cafc6c4, 2b3d3dfe)
question: Is the rotational symmetry of a unit's rate map a fold-specific readout?
prediction_before_data: not recorded
result: index about 0.97 where the encoding is invariant (commit 6cafc6c4); but an unchanging signal drives it to 0.61 in C1 where nothing folds, while twins there decode at 0.964 (VB main.tex:686).
status: failed (not fold-specific)
instrument_known_answer: failed (fires in C1, the reachable null, VB main.tex:686-688)
in_version_B: main.tex:686
destination: supplement
reason: A disclosed instrument failure that matters for reading animal tuning data (R5).
sources: project5_symmetry/analysis/field_stats.py; VB main.tex:679-712

=== BRANCH A50 ===
title: Multidirectional heading tuning as a consequence of the fold (Zhang 2022, LaChance 2024)
dates: 2026-07-14 to 2026-07-15 (commit 73eca87f; BIOLOGY_LEDGER.md section 4)
question: Does a folded code imply bidirectional or tetradirectional tuning, and does such tuning imply a fold?
prediction_before_data: not recorded
result: s1/axis 0.88 bidirectional with phase decode 0.971 (not folded); s2/axis 0.95 with 0.552 (folded); "Multidirectional tuning is NECESSARY BUT NOT SUFFICIENT for a fold" (BIOLOGY_LEDGER.md:175-186). Validation suite has one-unit synthetic populations only (BIOLOGY_LEDGER.md:471-475).
status: supported
instrument_known_answer: failed (rot_gain has no calibrated null; aggregation untested, BIOLOGY_LEDGER.md:471-475)
in_version_B: main.tex:885
destination: supplement
reason: A cautionary result for reading multidirectional HD cells; secondary to R5.
sources: project5_symmetry/analysis/compass_symmetry.py; BIOLOGY_LEDGER.md sections 4, 7

=== BRANCH A51 ===
title: Anisotropic decoding error (Spiers measure)
dates: 2026-07-14 to 2026-07-14 (commit faaf439d)
question: Is the cost of the fold "wrong room, right place", as in Spiers et al. 2015?
prediction_before_data: not recorded
result: folded translation 5.99 along the repeat axis, 0.00 across, vanishing when rooms collapse onto one frame; rotation 0.04/0.00; U = 64, p = 4.7e-4; 46% of states decode to the wrong room (commit faaf439d).
status: supported
instrument_known_answer: not run
in_version_B: no
destination: supplement
reason: Matches an animal measure of the fold's cost (R5); bin sizes differ from Spiers by about 3x, so compare shape only.
sources: project5_symmetry/analysis/anisotropic_decoding.py; commit faaf439d

=== BRANCH A52 ===
title: In-silico Harland 2x2 lesion with a dose (silence against randomize)
dates: 2026-07-14 to 2026-07-14 (commits faaf439d, 7b1895a9)
question: In an adult network, does removing heading fold rotated compartments and leave translated ones unchanged, as Harland et al. 2017 found?
prediction_before_data: not recorded in a file; the Harland prediction was "filed ... as untested" in the paper before the literature check (commit d720a252)
result: translation repetition 0.996 -> 0.993; rotation -0.201 -> +0.267; randomized heading kills the map (within-room R^2 -0.93), so the lesion is modelled as silence; fields -13.6% where no symmetry exists, +19.3% where one does (commit 7b1895a9).
status: supported
instrument_known_answer: passed (positive control: randomize drives the network off its training manifold, commit 7b1895a9)
in_version_B: main.tex:565
destination: main R5
reason: Model side of R5c (HD dependence) against the published animal lesion; zero heading at test is out of distribution (reviewers levenstein:120-127), so R5.i is needed.
sources: project5_symmetry/analysis/lesion_dose.py; commit 7b1895a9

=== BRANCH A53 ===
title: Information against equivariance under a silenced heading
dates: 2026-07-14 to 2026-07-14 (commits 3a584b6f, b95ed34e)
question: Does losing heading degrade the map equally in every arena (information) and fold it only where a symmetry exists (equivariance)?
prediction_before_data: "the compass does two separable things -- carries INFORMATION ... and carries EQUIVARIANCE" stated in the abstract before measurement (commit 3a584b6f message; author: agent proposal); n = 2 pilot claim "MATCHED" later retracted (commit b95ed34e)
result: n = 6: ev_orbit falls -37.6% (C1), -30.9% (C2), -38.1% (C4); phase 0.862 (C1), 0.566 (C2), 0.567 (C4); t = 70.2, p = 3e-19; degradation not matched (F = 10.78, p = 0.002) and not ordered by symmetry (commit b95ed34e).
status: supported (fold tracks symmetry); failed (matched degradation)
instrument_known_answer: passed (C1 is the reachable null for the pretend C2 group, commit 3a584b6f)
in_version_B: main.tex:565
destination: main R1
reason: The cleanest within-model separation of what the heading input gives (information) from what folds (invariance).
sources: commits 3a584b6f, b95ed34e; project5_symmetry/analysis/cell_properties.py

=== BRANCH A54 ===
title: Initialization and learning speed
dates: 2026-07-10 to 2026-07-11 (commits a9e289b7, c58f9a0a, c59563a3)
question: Does the recurrent initialization set learning speed or stability?
prediction_before_data: not recorded
result: a pure leak learns fastest; Kaiming slowest without divergence; Kaiming/baseline loss AUC 1.33, n = 8 per arm (commits a9e289b7, c58f9a0a). Moved to the supplement as orphaned from the symmetry thesis (commit c59563a3).
status: descriptive
instrument_known_answer: not applicable
in_version_B: supplementary.tex:1114
destination: supplement
reason: The only init manipulation in the symmetry networks; R2.b needs a geometry readout, not loss AUC.
sources: project5_symmetry/experiments/run_init_study.py; Report/data (init CSVs)

=== BRANCH A55 ===
title: Within-episode phase decoding (Experiment 0)
dates: 2026-07-13 to 2026-07-13 (commits b87d39f2, 177c30c9)
question: Is orbit phase decodable within an episode near its start, and does it drift toward the across-episode floor?
prediction_before_data: not recorded
result: nominally above chance near episode start, decaying by 100+ steps; an earlier raw-accuracy version was a majority-class artefact (commit 177c30c9). 15 uncorrected Wilcoxon tests; learned t100+ p = 0.049 does not survive correction (DATA_CATALOGUE.md:170-172). The label is unchanged by the half-turn, so decodability is consistent with an exact fold (RI 3 item 9).
status: void
instrument_known_answer: failed (majority-class baseline artefact, commit 177c30c9)
in_version_B: no
destination: closed: uninformative
reason: Uncorrected multiple tests and a label that the fold leaves unchanged.
sources: project5_symmetry/Report/data/exp0_*_v2.csv; DATA_CATALOGUE.md:170-172

=== BRANCH A56 ===
title: Permutation null for the exact-quotient claim
dates: 2026-07-13 to 2026-07-14 (commits b87d39f2, 500248b9)
question: Does the folded geometry beat a permutation null?
prediction_before_data: not recorded
result: debug run only: 2 rows, 40 permutations, p = 0.0244 = 1/41 floor, seed_00 only; three folded cells have no null (DATA_CATALOGUE.md:107-126).
status: void
instrument_known_answer: not run
in_version_B: no
destination: closed: uninformative
reason: Never run at its design size; the exact mirror identity (A12) makes it unnecessary.
sources: project5_symmetry/Report/data/perm_null_validation.csv; DATA_CATALOGUE.md P0

=== BRANCH A57 ===
title: Nonlinear decoders on the folded code (kNN, MLP)
dates: 2026-07-11 to 2026-07-14 (commits b63b2308, eaa69d70)
question: Is the chance-level fold a property of linear decoders only?
prediction_before_data: not recorded
result: kNN and MLP also at chance (VB main.tex:305). No script in the repository produces phase_nonlinear.csv (DATA_CATALOGUE.md:128-138).
status: supported (untraced)
instrument_known_answer: not run
in_version_B: main.tex:305
destination: supplement
reason: Needed against the first referee objection to R1; must be regenerated by a script before use.
sources: project5_symmetry/Report/data/phase_nonlinear.csv; DATA_CATALOGUE.md P1

=== BRANCH A58 ===
title: Compartment horizon sweep (room decode by k)
dates: 2026-07-13 to 2026-07-14 (commit b87d39f2; DATA_CATALOGUE.md:166-167)
question: Is the room-decode residual in the translated maze limited by the prediction horizon?
prediction_before_data: not recorded
result: 3 of 5 horizons only (k = 5 interrupted, k = 10 never started); "no rise with k" Spearman over three values (DATA_CATALOGUE.md:166-167).
status: void
instrument_known_answer: not run
in_version_B: no
destination: closed: uninformative
reason: Interrupted; the horizon question was answered later by T-A (ledger 64, other fork).
sources: project5_symmetry/Report/data/horizon_sweep_compartment.csv; run_compartments_horizon.py

=== BRANCH A59 ===
title: Dynamical-systems probe of the fold (fixed points, Jacobians, conjugacy)
dates: 2026-07-15 to 2026-10-31 (commit 10b4a214; audit note project5_symmetry/analysis/dynamics/DYNAMICS_NOTES.md:3-13)
question: Is the quotient implemented in the recurrent dynamics (an equivariant flow or integrating mode) or only in the representation?
prediction_before_data: not recorded
result: no integrating-mode bifurcation between k = 0 and k = 1; the C2 fold lives in the state (axis 0.99 against parity 0.81) while the local flow is not equivariant, 3 seeds (commit 10b4a214). 2026-10-31 audit: the claims are "too broad"; one-step eigenvalues do not establish contraction (DYNAMICS_NOTES.md:3-13).
status: partial (exploratory; interpretation narrowed)
instrument_known_answer: not run
in_version_B: supplementary.tex:728
destination: supplement
reason: Rules out an attractor reading of R1 only in narrowed form; later dynamics sections replace it.
sources: project5_symmetry/analysis/dynamics/DYNAMICS_NOTES.md; commit 10b4a214

=== BRANCH A60 ===
title: Zero-parameter current-input bound (Eq. 1)
dates: 2026-07-11 to 2026-10-04 (commit b63b2308; KEY_RESULTS_BY_AUDIENCE.md:44-47)
question: Can the accuracy limit of a current-input decoder be computed from the arena before training?
prediction_before_data: "acc_max = ½ + ½·Pr[input distinguishes the orbit pair], computable from the arenas before any training" (KEY_RESULTS_BY_AUDIENCE.md:44-45; author: agent proposal)
result: predicts the 12-cell pattern at mean absolute error 0.031 (categorical; Pearson r dropped, commit b63b2308). Later found not an upper limit for current-input decoders: C4 flip networks 0.917 against a correct limit 0.750 (R1-R5 program (d), citing ledger 41 and 53).
status: failed (as an upper bound)
instrument_known_answer: failed (corrected limit from the exact forward filter, ledger 41, 53)
in_version_B: supplementary.tex:130
destination: main R1
reason: The current-input limit is the baseline every R1 number needs; it must be the corrected filter limit, not Eq. 1.
sources: KEY_RESULTS_BY_AUDIENCE.md:44-47; R1-R5 program section (d); project5_symmetry/Report/data/view_arena_bounds.csv

=== BRANCH A61 ===
title: Position within the fundamental domain stays readable (folded, not broken)
dates: 2026-07-11 to 2026-07-11 (commit 2e722abe)
question: Is a folded code a degraded map, or does it keep position within the fundamental domain?
prediction_before_data: not recorded
result: 104 of 112 networks keep max(raw, domain) R^2 >= 0.81; the 8 exceptions are all s4/const (commit 2e722abe).
status: supported
instrument_known_answer: not run
in_version_B: main.tex:327
destination: main R1
reason: Shows the fold is a quotient map, not damage; one panel of the R1 figure.
sources: commit 2e722abe; project5_symmetry/Report/data/phase_full_n10.csv

=== BRANCH A62 ===
title: Parity heading code in the C4 arena (heading-history account)
dates: 2026-10-03 to 2026-10-03 (RWL:469-477)
question: Does the half-invariance of parity under quarter turns explain its 90-degree leak through preserved recent headings?
prediction_before_data: "Prediction declared: parity is half-invariant under 90-degree turns ... so the 90-degree leak should be carried by states with preserved recent headings." (RWL:469-471; written 2026-10-03; author: registered design)
result: copy 1 leak 0.194-0.219 at every heading, flat in the preserved-fraction split (0.213 against 0.210) -> FAILED; the 0.21 against 0.08 asymmetry is unexplained (RWL:472-477).
status: failed
instrument_known_answer: passed (axis and full controls, RWL:471-472)
in_version_B: no
destination: closed: uninformative
reason: Cause unknown and outside the five results.
sources: RWL:469-477; RI 2.7 item 6; cpu-angad ~/symm/results/checks/parity_c4/

=== BRANCH A63 ===
title: Per-unit spatial-information shuffle test (A2)
dates: 2026-10-02 to 2026-10-03 (RWL:298-302, 410-412)
question: Does the fraction of units beating a circular-shift null separate trained from untrained networks?
prediction_before_data: not recorded
result: trained 0.995-0.998 of units pass; untrained 0.826-0.888 (RWL:410-412).
status: failed (weak metric)
instrument_known_answer: passed (selftest 4/4, null slightly liberal 0.07, RWL:298-302)
in_version_B: no
destination: closed: uninformative
reason: Untrained networks pass, so the metric cannot support a place-tuning claim; ledger 58 later refuses "emerge".
sources: RI 2.7 item 3; RWL:298-302, 410-412

=== BRANCH A64 ===
title: Hidden-size, arena-size and view-size generality sweeps
dates: 2026-07-11 to 2026-10-04 (commits dc6850ea, 5215e5c9; RI:370-376)
question: Does the fold dissociation hold across hidden size (100-1000), arena size (12-24) and view size?
prediction_before_data: not recorded (design with current-input limits: "Only F = 3 moves the limit", RI:371-372)
result: not recorded. fig5_generality "arena panel awaits the 80k retrain" (commit 5215e5c9); hidden-size ablation "never run" and view x arena sweep "Not run" (RI:370-374).
status: not run
instrument_known_answer: not run
in_version_B: no
destination: main R1
reason: Planned again as R1.i (hyperparameter grid); reviewers ask for it (fiete:154-164).
sources: RI:370-376; commits dc6850ea, 5215e5c9; Report/data/view_arena_bounds.csv

=== BRANCH P01 ===
title: Exact ceiling B (forward-filter ideal observer)
dates: 2026-10-04 to 2026-10-04 (commit 911bb008; PRG/ANALYSIS_20261004.md)
question: What is the most any network could know about the hidden twin or room label at each step?
prediction_before_data: "P2. Two-room maze, translation, label = room, room-interior steps after the first full corridor
  traversal: B >= 0.99 on at least 90% of such steps" and "P0a ... C2 axis and const = 0.500 exactly"
  (PRG/PREDICTIONS_stage1_ceiling_20261004.md:6,12-13; written 2026-10-04; author: registered design)
result: B = 0.500 in every folded condition, networks 0.501-0.506 inside decoder scatter 0.477-0.507 on identical codes;
  in translated rooms 0.206 of 301,357 room steps have B >= 0.99, so 79% of room steps are a forced fold; the junction
  view, not a traversal (0.008 of 2,000 trajectories), resolves the room (L 2.8 lines 268-285; PRG/ANALYSIS_20261004.md:11-58)
status: supported (P0a held; P2 held on junction-seen steps; the forced-fold share was not predicted)
instrument_known_answer: passed (exact filter: toy C2 const gives 0.500, toy unique landmark gives 1.000; PRG/ANALYSIS_20261004.md:31-32)
in_version_B: supplementary.tex:118
destination: main R1
reason: the exact observer is the reference that defines which poses the inputs cannot distinguish (the quotient).
sources: L 2.8; PRG/ANALYSIS_20261004.md; PRG/PREDICTIONS_stage1_ceiling_20261004.md; Report/data/ceiling_*.csv

=== BRANCH P02 ===
title: Gap below the ceiling and what the path-held-out decoder measures
dates: 2026-10-04 to 2026-10-05 (commits 911bb008, 75094401)
question: Is the 0.03-0.05 shortfall of open-arena networks below B in the code or in the decoder?
prediction_before_data: "On ideal codes the linear path-held-out pipeline reads 0.95-0.98 in s1 and s2 under full and
  flip, i.e. the networks' gap to B is mostly the pipeline's generalisation across held-out orbits"
  (PRG/PREDICTIONS_pipeline_ceiling_20261004.md:14-16; written 2026-10-04; author: registered design); also G1, G2
  (PRG/PREDICTIONS_stage2_worth_gap_20261004.md:13-16) and S1-S3 (PRG/PREDICTIONS_theory_20261005.md:14-20)
result: MLP gains at most 0.008 over linear; 0.80-0.82 of errors fall where the current input fixes the label (G2 failed);
  a one-hot state code reads 0.516 and the exact posterior 0.518, so the pipeline reads linearly generalisable twin
  information; a place code plus input reads 0.977-0.999, networks 0.95-0.97; pipeline accuracy follows kernel-target
  alignment, Spearman 0.82, n = 40; kernel theory MAE 0.011 on place codes, under-predicts networks by 0.033
  (PRG/ANALYSIS_20261004.md:89-110; PRG/ANALYSIS_20261005.md:114-123; L 2.9 lines 336-341)
status: partial (pipeline prediction P failed: the gap is in the code; G1 held; G2 failed; S2 held for place codes only)
instrument_known_answer: passed (ideal codes and one-hot codes through the same pipeline; PRG/ANALYSIS_20261005.md:118-121)
in_version_B: supplementary.tex:487
destination: supplement
reason: validates and bounds the R1 decoder; it states what the block decoder can and cannot read.
sources: PRG/ANALYSIS_20261004.md section 4; PRG/ANALYSIS_20261005.md section 8; Report/data/gap_networks.csv, pipeline_ceiling_*

=== BRANCH P03 ===
title: Predictive worth of remembering the room
dates: 2026-10-04 to 2026-10-04 (commit 911bb008)
question: How much does knowing the room reduce the converged next-five-view loss?
prediction_before_data: "W1. Translation: ... the mean V over post-junction steps is below 1% of the empirical converged
  loss of the trained translation networks (v < 0.01)." (PRG/PREDICTIONS_stage2_worth_gap_20261004.md:4-6; written
  2026-10-04; author: registered design)
result: v at k = 5 is 0.013 (policy reading) and 0.061 (rollout reading); 0.8% of junction-seen steps carry a payoff;
  rotated rooms V = 0 at every k (L 2.8 lines 272-283; PRG/ANALYSIS_20261004.md:63-82)
status: failed (W1 failed under both readings; the definition was amended to the rollout reading after the data)
instrument_known_answer: not run (worth_exact enumeration; no planted worth case recorded)
in_version_B: main.tex:1378
destination: supplement
reason: sets the size of the predictive payoff that the R4 report head is compared against.
sources: L 2.8; PRG/ANALYSIS_20261004.md section 3; Report/data/worth_summary.csv

=== BRANCH P04 ===
title: Room-difference subspace U in rotated rooms (swap and ablation)
dates: 2026-10-04 to 2026-10-04 (commit 911bb008)
question: Is there a small causal subspace that carries the room in rotated rooms?
prediction_before_data: "U1. Ablating the standing subspace U ... drops room decoding to <= 0.55 while within-room R^2
  stays >= 0.9 x intact; a random subspace of equal dimension and variance drops room decoding by < 0.05." and "U2.
  Swapping the U component with the twin's flips the room decoder's output on >= 90% of states"
  (PRG/PREDICTIONS_stage2_saved_networks_20261004.md:22-26; written 2026-10-04; author: registered design)
result: U has 9 dimensions at 95% in 8 of 8 networks, cos^2 with the position subspace 0.013; swap flips the readout on
  0.999 of states (minimum 0.956), within-room control 0.005, random 0.003; ablation drops readout 1.000 to 0.523 but a
  refit reads 0.948; U1 failed on a miscalibrated random bar and on the map clause (R^2 0.811)
  (PRG/ANALYSIS_20261004.md:113-138)
status: partial (U2 held; U1 failed; the bar was miscalibrated, a fact found after the data)
instrument_known_answer: not run (no planted subspace recorded for U; a planted test exists only for the later W, si_round3_numbers_output.txt:250)
in_version_B: supplementary.tex:653
destination: supplement
reason: the separated room in rotated rooms lies on a small direction nearly orthogonal to the map, a precursor of R4's translation geometry.
sources: PRG/ANALYSIS_20261004.md section 5; Report/data/stage2_subspace_rotation_*.csv

=== BRANCH P05 ===
title: Retention half-lag of the room after the last informative input
dates: 2026-10-05 to 2026-10-18 (commits 75094401, a9ae0f29; L 2.9)
question: How long does a prediction-only network keep the room after the input stops showing it?
prediction_before_data: "R1. R(tau) is above its floor only for tau <= 3 steps after the last informative step" and
  "R2. tau_m (exponential fit) is between 1 and 5 steps." (PRG/PREDICTIONS_stage2_saved_networks_20261004.md:7-9;
  written 2026-10-04; author: registered design)
result: half-lag 14.6 steps [14.0, 15.2] logistic, 14.4 [14.0, 14.8] kNN, n = 8; room lost after about 30 steps;
  the 5.0-step value of the other pipeline is a lag-clock definition (5.10 to 17.27 when only the clock changes);
  half-lag grows with training, 5.2 at step 250 to 14.6 at 80k (L 2.9 lines 301-312; PRG/ANALYSIS_20261005.md:20-35,94)
status: failed (R2 failed: 14.6 against 1-5; R1 held only in its tail clause)
instrument_known_answer: passed (memoryless-code floor 0.42-0.58 through the same decoder; PRG/ANALYSIS_20261005.md:47)
in_version_B: supplementary.tex:556
destination: main R4
reason: the prediction-only room loss is the baseline against which the report head (R4) and rats (R5) are compared; it stays as a result per L 134.
sources: L 2.9; PRG/ANALYSIS_20261005.md section 2; Report/data/stage2_retention_omega.csv, reconcile_summary.csv

=== BRANCH P06 ===
title: k-step predictive equivalence (bisimulation) as the rule for what is kept
dates: 2026-10-05 to 2026-10-05 (commit 75094401)
question: Does the network keep the room exactly where the room changes the next k views?
prediction_before_data: "K2. Network room decodability ... is high (>= 0.8) where d_5 = 1 and near the floor (<= 0.6)
  where d_5 = 0 at all lags beyond 5 steps of the junction" (PRG/PREDICTIONS_theory_20261005.md:7-9; written 2026-10-05;
  author: registered design)
result: d5 = 0 steps decode 0.981 at lags 6-10 and 0.499 beyond 20; d5 = 1 steps 0.538 beyond 20 against a floor 0.534;
  time since the informative input decides retention, not k-step equivalence; K2 failed, K3 held only formally
  (PRG/ANALYSIS_20261005.md:37-49; 8 networks, 60,000 junction-seen steps)
status: failed (K2)
instrument_known_answer: passed (memoryless floor; but d5 uses movements after step t, a flaw found later, PRG/round6_review/PREDICTIONS_k2_door_20261006.md:6-9)
in_version_B: supplementary.tex:613
destination: later paper
reason: a test of why the room is lost (room-loss mechanism), moved out by L 134.
sources: PRG/ANALYSIS_20261005.md section 3; Report/data/bisim_decode_bins.csv

=== BRANCH P07 ===
title: Fixed points and linear timescales of the two-room networks
dates: 2026-10-04 to 2026-10-05 (commits 911bb008, 75094401)
question: Is there a second attractor that could hold the room, and how fast does a room nudge decay?
prediction_before_data: "Y3. Fixed-point search with the input held at a room-interior view finds one fixed point per
  (view, heading) in translation networks and two (one per room) in rotation networks only if the heading differs"
  and "Y1 ... there is no slow mode for the room" (PRG/PREDICTIONS_interpretability_20261004.md:15-21; written 2026-10-04;
  author: registered design)
result: translation, one shared fixed point at 160 of 160 matched positions; rotation with identical held input, 44 of
  160 positions have two or more stable points in 8 of 8 networks; slowest mode |lambda| 0.726 (3.1 steps) translation,
  0.788 (4.2 steps) rotation; room nudge decays in 1.25 steps; the half-lag outlasts every linear timescale
  (L 2.9 lines 314-320; PRG/ANALYSIS_20261005.md:53-66; PRG/ANALYSIS_20261004.md:140-152)
status: partial (Y1 held; Y3 failed for rotation: two room points with identical inputs)
instrument_known_answer: not run (fixed-point finder not gated on planted bistable and monostable networks; R1_R5 program R4.i)
in_version_B: supplementary.tex:742
destination: supplement
reason: prediction-only networks merge the rooms into one attractor; this is the dynamical side of the R4 contrast, pending the R4.i finder gate.
sources: L 2.9; PRG/ANALYSIS_20261005.md section 4; Report/data/dynamics_summary.csv, dynamics_fixed_points_*.csv

=== BRANCH P08 ===
title: Teleportation between rotated rooms and attractor causality
dates: 2026-10-05 to 2026-10-06 (commits 75094401, a68f7506; PRG/si_round3_numbers_output.txt)
question: After a teleport between rotated rooms, how fast does the room readout switch, and does the old attractor cause the lag?
prediction_before_data: "J1. Rotated rooms: after teleporting ... the room readout switches to B within 1 step on >= 0.9
  of teleports." (PRG/PREDICTIONS_novel_20261005.md:14-15; written 2026-10-05; author: registered design); "C1. Kicking
  the state at the teleport step to the nearest state of the new room's basin ... removes the lag"
  (PRG/DESIGN_round3_20261005.md:21-22)
result: readout says room B in 0.001 of teleports at step 0 and 0.881 at step 12 against ideal 0.903 and 0.994; switch
  within one step on 0.003 (J1 failed); mixed state mean 0.065 over steps 0-4 (J3 held); kick to the B basin switches
  within 1 step on 1.000 (median), random kick 0.046; lag correlates with basin depth 0.298 pooled, positive in 8 of 8
  (L 2.9 lines 322-327; PRG/ANALYSIS_20261005.md:68-84; PRG/si_round3_numbers_output.txt:362-369)
status: partial (J1 failed; J3, C1, C3 held; C2 held on its bar)
instrument_known_answer: not run (decoder-free readout R2 reported in si_round3 table; no planted teleport case)
in_version_B: supplementary.tex:790
destination: later paper
reason: concerns the dynamics that hold the room in rotated rooms (room-holding mechanism), not R1-R5; it carries an animal prediction after Jezek et al. 2011.
sources: PRG/ANALYSIS_20261005.md section 5; PRG/si_round3_numbers_output.txt section 8; Report/data/r3tele_trials.csv, teleport_curves.csv

=== BRANCH P09 ===
title: Development of room separation and map quality over training (two-room checkpoints)
dates: 2026-10-05 to 2026-10-05 (commit 75094401)
question: Does the map form before rooms separate, and does translation ever unfold during training?
prediction_before_data: "T2. Rotation: room separation A rises monotonically with training; map quality Q ... reaches 90%
  of its final value no later than A does (map first, separation later)." and "T1. Translation never unfolds"
  (PRG/PREDICTIONS_stage2_saved_networks_20261004.md:15-19; written 2026-10-04; author: registered design)
result: no translation network keeps the room at any checkpoint, median maximum tail 0.022 (T1 held); rotation separation
  reaches 90% no later than map quality in 8 of 8, median steps 3,000 and 4,000 (T2 failed); differing-variance share
  shrinks then grows in 8 of 8 (T3 held) (L 2.9 lines 329-333; PRG/ANALYSIS_20261005.md:86-95)
status: partial (T1, T3 held; T2 failed)
instrument_known_answer: not run (checkpoint readouts; no planted developmental code)
in_version_B: supplementary.tex:1422
destination: main R2
reason: shows the training trajectory from the step-0 geometry (fold deepens, then separates) that R2 must describe.
sources: L 2.9; PRG/ANALYSIS_20261005.md section 6; Report/data/stage2_development_fits.csv, ofcheck_j3_networks.csv

=== BRANCH P10 ===
title: Causal-state machine against the network partition
dates: 2026-10-05 to 2026-10-05 (commit 75094401)
question: Do network states cluster into the exact k-step causal states, and do their transitions match?
prediction_before_data: "H1. ... the adjusted Rand index with the true causal-state labels is >= 0.8" ; "H2. ... on >= 0.9
  of steps"; "H3. In the half-turn arena under axis, the machine and the network both have the folded number of states"
  (PRG/PREDICTIONS_novel_20261005.md:4-11; written 2026-10-05; author: registered design)
result: folded machine has exactly half the states, 1,279 against 2,557 (H3 held); ARI 0.42-0.54 against 0.03 untrained
  and 1.000 oracle; transitions agree on 0.53-0.85 against 0.99 oracle (H1, H2 failed) (L 2.9 lines 335-338;
  PRG/ANALYSIS_20261005.md:97-101)
status: partial (H3 held; H1, H2 failed)
instrument_known_answer: passed (oracle labels give ARI 1.000; untrained network 0.03)
in_version_B: supplementary.tex:887
destination: main R1
reason: places the trained partition between the input quotient and the causal-state partition, the core R1 measurement.
sources: PRG/ANALYSIS_20261005.md section 7; Report/data/automaton_*.csv

=== BRANCH P11 ===
title: Group representation and weight symmetry of the fold
dates: 2026-10-05 to 2026-10-05 (commit 75094401)
question: Does the network learn a linear representation of the arena symmetry in its states and recurrent weights?
prediction_before_data: "I1 ... explains >= 0.9 of the variance ... R is close to an involution"; "I3. Asymmetric arena,
  axis: R fits worse ... by >= 0.1"; "I4. Weights: the recurrent matrix approximately commutes with R ... <= 0.3"
  (PRG/PREDICTIONS_interpretability_20261004.md:4-12; written 2026-10-04; author: registered design)
result: a state-to-twin linear map fits held-out data, EV 0.977, but fits as well in the asymmetric arena, 0.970; recurrent
  weights do not commute with it, 0.577 against 1.18 random; only input weights follow the symmetry; the fold is
  input-driven (I1, I3, I4 failed; I2 held as a consistency check) (PRG/ANALYSIS_20261005.md:102-106)
status: failed (I1, I3, I4)
instrument_known_answer: not run (no planted equivariant network recorded)
in_version_B: supplementary.tex:850
destination: supplement
reason: evidence for the strongest R1 alternative (the quotient is set by the input, not by learned equivariance).
sources: PRG/ANALYSIS_20261005.md section 7; Report/data/grouprep_summary.csv

=== BRANCH P12 ===
title: Rotated-room remapping frame
dates: 2026-10-05 to 2026-10-05 (commit 75094401)
question: Do rotated rooms show global or rate remapping, and in which frame is the map anchored?
prediction_before_data: "N1. Rotated rooms: between-room population-vector correlation at matched positions <= 0.2 (global
  remapping, not rate remapping)" (PRG/PREDICTIONS_interpretability_20261004.md:24-25; written 2026-10-04; author:
  registered design)
result: neither global nor rate remapping; population vectors correlate 0.61 in the arena frame and 0.21 in the room
  frame, so the map is anchored to the global heading frame (PRG/ANALYSIS_20261005.md:107-109)
status: failed (N1)
instrument_known_answer: not run
in_version_B: supplementary.tex:850
destination: supplement
reason: the frame dependence of rotated-room repetition is the R5.h reviewer objection; this is its first measurement.
sources: PRG/ANALYSIS_20261005.md section 7; Report/data/remap_summary.csv

=== BRANCH P13 ===
title: Cross-seed universality of folded and separating code parts (CKA)
dates: 2026-10-05 to 2026-10-05 (commit 75094401)
question: Are the folded and the twin-separating parts of the code the same across seeds?
prediction_before_data: "N2. Cross-seed CKA of the folded (symmetric) part of the code is >= 0.8 and higher than the CKA of
  the twin-separating (antisymmetric) part, under full in the half-turn arena." (PRG/PREDICTIONS_interpretability_20261004.md:26-27;
  written 2026-10-04; author: registered design)
result: cross-half CKA 0.991 for the folded part and 0.991 for the separating part under full; under axis the separating
  part is noise, 0.105; same-trajectory CKA inflates universality (PRG/ANALYSIS_20261005.md:110-112; 45 pairs)
status: failed (N2: the folded part is not more universal)
instrument_known_answer: failed (same-trajectory CKA inflates; only cross-half CKA valid; PRG/ANALYSIS_20261005.md:112)
in_version_B: supplementary.tex:850
destination: supplement
reason: method lesson for any cross-network geometry comparison used by R1-R2.
sources: PRG/ANALYSIS_20261005.md section 7; Report/data/cka_pairs_*.csv

=== BRANCH P14 ===
title: Noise price against credit assignment (v* derivation)
dates: 2026-10-05 to 2026-10-05 (commit ed54337f, written before retention data)
question: Is the room loss explained by the cost of holding a bit under hidden noise (Account A) or by gradient credit assignment (Account B)?
prediction_before_data: "Prediction A1. ... Account A therefore predicts no over-folding at any v > 0." and "Prediction B2.
  Across conditions, retention is ordered by the credit-assignment quantity C = E[V_payoff * lambda0^gap] ... better than
  by v alone" (PRG/DERIVATION_vstar.md:26-27,45-48; written 2026-10-05; author: registered design)
result: retention is near zero at v = 0.061, so Account A is refuted; Account B stays consistent but B2 was never run
  across conditions (PRG/ANALYSIS_20261005.md:144-145); the later gradient-reach test (L 133) falsified a credit-reach account
status: partial (A1 refuted as predicted; B2 not run)
instrument_known_answer: not applicable (analytic SNR bound)
in_version_B: no
destination: later paper
reason: room-loss mechanism, moved out by L 134; its Account B was later falsified in L 133.
sources: PRG/DERIVATION_vstar.md; PRG/ANALYSIS_20261005.md section 10; L 133

=== BRANCH P15 ===
title: Memory subspace W in translated rooms (ablation and swap)
dates: 2026-10-05 to 2026-10-06 (commit a68f7506; PRG/si_round3_numbers_output.txt)
question: Is there a subspace whose removal erases the translated-room memory while keeping the map?
prediction_before_data: "M1. Ablating W ... drops room decoding ... to the floor (<= floor + 0.03) ... while within-room
  position R^2 stays >= 0.9 x intact"; "M3. Swapping the W component ... flips the room readout on >= 0.8 of paths for
  L <= 10 and on <= 0.2 for L >= 30" (PRG/DESIGN_round3_20261005.md:13-18; written 2026-10-05; author: registered design)
result: dim W 21 at 95% (median); M1 held in 7 of 8, M2 in 8 of 8, M3 in 1 of 8; map R^2 0.9978 after ablation against
  0.9996 intact (PRG/si_round3_numbers_output.txt:202-224)
status: partial (M1, M2 held; M3 failed)
instrument_known_answer: passed (planted u recovered in W; si_round3_numbers_output.txt:250)
in_version_B: supplementary.tex:653
destination: later paper
reason: describes where the transient room memory sits during its loss (room-loss mechanism).
sources: PRG/DESIGN_round3_20261005.md item 1; PRG/si_round3_numbers_output.txt:202-250

=== BRANCH P16 ===
title: The map as a slow manifold (tangent slow modes, FTLE)
dates: 2026-10-05 to 2026-10-06 (commit 56bdbef1 predictions; 821951c3 results)
question: Are the slow Jacobian modes and the smallest finite-time Lyapunov exponents aligned with the position directions of the map?
prediction_before_data: "S1. ... the overlap of the top-5 slow modes with the local tangent space ... is >= 3x a random
  subspace ... and the tangent directions are slower" and "S2. ... FTLE ... smaller in magnitude along the tangent of the
  map than along its normal directions." (PRG/PREDICTIONS_manifold_20261005.md:4-9; written 2026-10-05; author: registered design)
result: overlap ratio 7.51-8.47 (minimum 6.80); |lambda| tangent 0.89-0.94 against normal 0.32-0.34; FTLE tangent
  0.331-0.369 against normal 0.451-0.497; S1 and S2 held in 10 of 10 in each of s1 full, s1 axis, s2 full, s2 axis
  (PRG/si_round3_numbers_output.txt:268-271)
status: supported
instrument_known_answer: not run (no planted continuous-attractor network; the later L 100-105 attractor tests failed their known answers)
in_version_B: supplementary.tex:751
destination: supplement
reason: describes the geometry of the trained map (R2 "training refines") but rests on an ungated local-PCA tangent; L 101 revisits it.
sources: PRG/PREDICTIONS_manifold_20261005.md; PRG/si_round3_numbers_output.txt:268-271

=== BRANCH P17 ===
title: Room memory as transient dynamics (FTLE of W, teleport FTLE, room-manifold distance)
dates: 2026-10-05 to 2026-10-06 (commits 56bdbef1, 821951c3)
question: Does the contraction along the memory subspace set the 14.6-step half-lag, and do the two room manifolds merge in translation only?
prediction_before_data: "F1. Translation: the 10-step FTLE along the memory subspace W ... implied time constant lies within
  a factor 2 of the behavioural half-lag divided by ln 2" ; "G1. Translation: the distance between the two rooms' state
  manifolds ... reaches the within-room noise level by lag 30; rotation: ... (separation / within-room spread >= 3)"
  (PRG/PREDICTIONS_manifold_20261005.md:12-20; written 2026-10-05; author: registered design)
result: F1 held 0 of 8 (tau 2.38 against target 21.06; random direction 2.47); F2 Spearman(lag, FTLE contraction) -0.096,
  failed; G1 rotation ratio 3.26-4.77 at every lag, translation 0.978 at lags 3-5 falling to 0.100-0.116 beyond 30
  (PRG/si_round3_numbers_output.txt:272-297)
status: partial (F1, F2 failed; G1 held in its pattern)
instrument_known_answer: not run
in_version_B: supplementary.tex:728
destination: later paper
reason: a mechanism account of the room loss (L 134 moves it out); the failure of F1 says linear contraction does not set the lag.
sources: PRG/PREDICTIONS_manifold_20261005.md; PRG/si_round3_numbers_output.txt:272-297

=== BRANCH P18 ===
title: Intrinsic dimension of room states (TwoNN)
dates: 2026-10-05 to 2026-10-06 (commits 56bdbef1, 821951c3)
question: Is the room-interior state a 2-4 dimensional place map, and does the union of rooms add a dimension in rotation only?
prediction_before_data: "G2. Intrinsic dimension (TwoNN) of the room-interior states is 2-4 per heading in both arrangements"
  (PRG/PREDICTIONS_manifold_20261005.md:21-22; written 2026-10-05; author: registered design)
result: TwoNN 1.55-1.83 per room; union adds -0.125 (rotation) and 0.002 (translation, lag > 30)
  (PRG/si_round3_numbers_output.txt:293-296); TwoNN later reads 12,142 on a noise-free 2-D lattice (L 84)
status: failed (G2) and later void (instrument failed)
instrument_known_answer: failed (TwoNN passed 7 synthetic checks here, si_round3_numbers_output.txt:305-311, then failed a planted lattice in L 84; RULES.txt bans it)
in_version_B: supplementary.tex:786
destination: supplement
reason: version B still prints the TwoNN verdict; the supplement must withdraw it and name the failed instrument.
sources: PRG/si_round3_numbers_output.txt:293-311; L 84

=== BRANCH P19 ===
title: Low-rank recurrent connectivity of the memory
dates: 2026-10-05 to 2026-10-06 (commits 56bdbef1, 821951c3)
question: Do a few singular directions of the recurrent weights carry the memory coupling?
prediction_before_data: "L1. A low-rank fit of the recurrent weights (top 20 singular vectors) captures >= 50% of the
  input-to-W and W-to-W coupling, and W aligns with fewer than 10 singular directions" (PRG/PREDICTIONS_manifold_20261005.md:24-26;
  written 2026-10-05; author: registered design)
result: W-to-W captured 0.476 (null 0.051), input-to-W 0.886 (null 0.008), participation ratio 124.6 (random 307.9);
  held 0 of 8 (PRG/si_round3_numbers_output.txt:298-299)
status: failed
instrument_known_answer: passed (planted low-rank and random nulls pass; si_round3_numbers_output.txt:300-304)
in_version_B: supplementary.tex:786
destination: closed: null worth reporting
reason: valid instrument, clear null; the same low-rank account failed again in L 102.
sources: PRG/si_round3_numbers_output.txt:298-304; L 102

=== BRANCH P20 ===
title: Truncation control for the room loss
dates: 2026-10-05 to 2026-10-06 (DESIGN_round3 a68f7506; evaluation commit 520f99be)
question: Does the 200-step truncated backpropagation window cause the room loss?
prediction_before_data: "T6a (Account B, credit decays within the window): the retention half-lag grows by less than 50%
  (from about 14.6). T6b (artefact): the half-lag grows by more than 100%." (PRG/DESIGN_round3_20261005.md:46-47; written
  2026-10-05; author: registered design)
result: half-life 14.99 [14.41, 15.57] with 600-step truncation against 14.84 [14.06, 15.68]; growth +1.0%; paired
  Wilcoxon p = 0.69, n = 6 (L 2.10; PRG/ANALYSIS_20261005.md:155-156)
status: supported (T6a held)
instrument_known_answer: passed (same retention pipeline and floor as P05)
in_version_B: supplementary.tex:906
destination: supplement
reason: rules out the training window as the cause of the prediction-only loss that R4 contrasts with the report head.
sources: L 2.10; PRG/ANALYSIS_20261005.md addendum; Report/data/r3eval_*.csv

=== BRANCH P21 ===
title: Room-report loss keeps the room (capacity control)
dates: 2026-10-05 to 2026-10-06 (DESIGN_round3 a68f7506; evaluation 520f99be)
question: Can the same architecture hold the room when a loss asks for it?
prediction_before_data: "K5. The tail retention rho on post-junction steps is >= 0.8 (the network can hold the room when
  rewarded), and map quality stays >= 0.9 x baseline. If rho stays <= 0.2, capacity, not the learning signal, limits
  memory." (PRG/DESIGN_round3_20261005.md:53-54; written 2026-10-05; author: registered design)
result: tail retention 0.990 [0.979, 1.000] against 0.021 for prediction only; higher in 6 of 6 pairs, p = 0.031; map 0.995
  (L 2.10; PRG/ANALYSIS_20261005.md:157)
status: supported (K5 held)
instrument_known_answer: passed (retention pipeline floor)
in_version_B: main.tex:551
destination: main R4
reason: the head-on/head-off contrast that defines R4.
sources: L 2.10; PRG/DESIGN_round3_20261005.md item 5; Report/data/r3eval_*.csv

=== BRANCH P22 ===
title: Why rotated rooms build room attractors (heading-room correlation; rounds 3 and 4)
dates: 2026-10-05 to 2026-10-06 (DESIGN_round3 a68f7506; DESIGN_round4 44dfcb49; evaluation d3a11ddc)
question: Do the rotated-room attractors come from the correlation between heading and room in the training input?
prediction_before_data: "H7. With identical held inputs, the number of positions with two room-specific stable points falls
  from 44/160 (baseline) to <= 8/160" (PRG/DESIGN_round3_20261005.md:59-60); "H8a (attractors need the heading-room
  correlation): arm B has <= 6/120 positions ... while arm A has >= 20/120. H8b ... differ by less than 10/120 positions."
  (PRG/DESIGN_round4_cue_20261006.md:21-23; written 2026-10-05 and 2026-10-06; author: registered design)
result: round 3, 1/120 against 31/120, p = 0.031, n = 6, but confounded (room decoding 0.518); round 4 with an identifying
  cue, room decoding 0.998 and 0.995, two-point positions 38/120 against 0/120, 6 of 6, p = 0.031 (H8a held, H8b failed);
  in the cue plus heading-walk arm the room is decoded but not held (kNN 0.892, one fixed point everywhere) (L 2.10, 2.11)
status: supported (H8a; the round-3 H7 pass was void by confound)
instrument_known_answer: not run (fixed-point finder ungated; see P07)
in_version_B: supplementary.tex:918
destination: supplement
reason: shows that input statistics, not predictive worth, build the rotated-room memory; supports R1 and the HD dependence in R5.
sources: L 2.10, 2.11; PRG/ANALYSIS_20261005.md addenda; Report/data/r4eval_*.csv

=== BRANCH P23 ===
title: Delay against worth (round 3 item 4)
dates: 2026-10-05 to 2026-10-05 (PRG/DESIGN_round3_20261005.md)
question: Does retention follow the clue-to-payoff delay rather than predictive worth at matched worth?
prediction_before_data: "D4 (Account B): retention half-lag follows the delay (longer delay, shorter retention relative to
  the payoff) and not v." (PRG/DESIGN_round3_20261005.md:66-67; written 2026-10-05; author: registered design)
result: not recorded; phase 1 (search for matched-worth maze pairs) has no result in PRG/ or L 2; the delay question
  returns in the November value-and-delay sweeps (L 17 onward)
status: not run
instrument_known_answer: not run
in_version_B: no
destination: later paper
reason: value and delay laws are out of this paper by L 134.
sources: PRG/DESIGN_round3_20261005.md item 4

=== BRANCH P24 ===
title: Report-rate sweep (round 5)
dates: 2026-10-06 to 2026-10-06 (DESIGN_round5 b1a2037d; evaluation 434e3ed9)
question: Is retention a graded function of the rate of a supervised room report?
prediction_before_data: "P1 (monotone rate law): rho_tail increases with p" ; "P2 (rarity at the measured rate): median
  rho_tail at p = 0.008 is < 0.5" ; "P3 (graded, not a switch): at least one of p = 0.04, 0.2 has a median rho_tail strictly
  between 0.10 and 0.90." (PRG/DESIGN_round5_graded_20261006.md:34-40; written 2026-10-06; author: registered design)
result: median retention 0.009 (p = 0), 0.668 (0.008), 0.970 (0.04), 1.000 (0.2), 0.954 (1); n = 6 per arm; P1 fails on
  order, P2 fails, P3 fails; P0 and P4 hold; map quality 0.995-0.998 (L 2.12; project5_symmetry/cosyne2027/RESULTS.md:14-22)
status: failed (P1, P2, P3; the result is a step function, saturated by p = 0.04)
instrument_known_answer: passed (P0 replication of round-3 endpoints)
in_version_B: main.tex:553
destination: main R4
reason: R4 needs the dose of the report head; a step function means a small payment is enough to hold the room.
sources: L 2.12; PRG/DESIGN_round5_graded_20261006.md; project5_symmetry/cosyne2027/RESULTS.md

=== BRANCH P25 ===
title: Payoff per event, report against prediction
dates: 2026-10-06 to 2026-10-06 (commit b9ebb4cd)
question: How large is the predictive payoff for the room against a report payoff that does keep it?
prediction_before_data: not recorded
result: prediction payoff per knowable step 2.18e-5 (0.061 of converged loss); report payoff at p = 0.008 is 7.36e-3;
  ratio 337.5; equal-payoff report rate 2.37e-5; the ratio compares loss reductions, not gradients
  (L 2.13 lines 444-466; PRG/round6_review/RESULTS_20261006.md:33-55)
status: descriptive (no declared criterion; an upper-bound comparison)
instrument_known_answer: not applicable (arithmetic on loss bounds)
in_version_B: main.tex:1384
destination: main R4
reason: names the strongest alternative for R4: the geometry may follow the size of the payment, not its content (R4.g).
sources: L 2.13; PRG/round6_review/RESULTS_20261006.md; PRG/round6_review/data/payoff_ratio.txt

=== BRANCH P26 ===
title: Door effect: where a prediction-only network keeps the room
dates: 2026-10-06 to 2026-10-06 (predictions 06644624 and b94afb88; confirmation 170eb238)
question: Does retention follow where the room is expected to matter for prediction (near doors) at matched lag?
prediction_before_data: "D1 (predictive need). At lags > 20, mean excess near > far in >= 7 of 8 networks, and the
  across-network mean difference near - far >= 0.05." with "Expected ... D1 fails, D2 holds, D3 null."
  (PRG/round6_review/PREDICTIONS_k2_door_20261006.md:15-21; 2026-10-06T14:15:38Z) and the confirmation "C1 (door effect).
  Lag x moves matched near-minus-far excess, lags 11-25: mean over the 12 networks >= 0.10 and >= 10 of 12 positive."
  (PRG/round6_review/PREDICTIONS_door_confirm_20261006.md:11-13; 2026-10-06T14:54:40Z; author: registered design)
result: D1 at lag > 20, 0.0195, 8 of 8 positive, misses its bar; exploratory lags 11-25, 0.210 (j3_comp) and 0.198 (L5
  controls) against untrained 0.045; early near-door appearance retracted as a moves confound; declared confirmation on
  12 held-out networks, C1 0.213 [0.150, 0.259], 12 of 12, p = 0.00049; C2 0.0147 held; C3 0.024, 12 of 12, held by bar
  but the realized-d5 control is not a negative control (the input at t includes the next move); residual 0.025
  unexplained (L 2.13 lines 468-515; PRG/round6_review/RESULTS_20261006.md:81-177)
status: supported (declared confirmation C1, C2 held; D1 failed; C3 control invalid)
instrument_known_answer: passed (validation codes recovered a planted door effect 0.491; B-main 1437)
in_version_B: main.tex:465
destination: main R4
reason: the one confirmatory prediction about the prediction-only baseline that held; it localises the R4 baseline loss at intermediate lags.
sources: L 2.13; PRG/round6_review/RESULTS_20261006.md; PRG/round6_review/PREDICTIONS_*.md

=== BRANCH P27 ===
title: Payoff titration and the k = 1 door test (round 6 training)
dates: 2026-10-06 to 2026-10-06 (design b9ebb4cd; trained 2026-10-06 per RI:420)
question: Does retention follow expected payoff (rate x size), and does the door advantage need a room with predictive value (k = 1)?
prediction_before_data: "R1 (payoff law, A). Median retention ... <= 0.10 in sp_peq and dn_peq." ; "R2 (size, not rarity,
  A). At each expected-payoff level, the dense and sparse medians are within 0.15" ; "R4 (k = 1 door test, B). In k = 1
  networks, the near-minus-far contrast ... is <= 0.09" (PRG/round6_review/DESIGN_round6_20261006.md:66-75; written
  2026-10-06; author: registered design)
result: not recorded; 60 trained networks sit on S3 and the evaluation was never run (RI:420-421; L line 1575)
status: not run (evaluation)
instrument_known_answer: not run
in_version_B: no
destination: later paper
reason: a payoff and value law (out by L 134); the k = 1 door arm would also test the door effect but was never scored.
sources: PRG/round6_review/DESIGN_round6_20261006.md; RI 10.1; EXPERIMENT_LEDGER.md:1575

=== BRANCH P28 ===
title: Landmark pilot: does landmark worth set the retention window (Cosyne outcomes a and b)
dates: 2026-10-06 to 2026-10-06 (DECLARED_PREDICTIONS ec36ad9a; results 80308c72)
question: Across prediction-only conditions, does retention rise with predictive worth W, or is the horizon fixed?
prediction_before_data: "a1. Spearman correlation between W and h over networks > 0, one-sided p < 0.05." and "b1. Every
  condition has median h between 10 and 22 steps" (project5_symmetry/cosyne2027/DECLARED_PREDICTIONS.md:21-33; written
  2026-10-06; author: registered design); the file states the pilot "cannot by itself confirm (a) or (b)" (line 41-43)
result: R20 at the floor in all conditions (0.003, -0.027, -0.001); Spearman(W, R20) = 0.0 on 12 networks; W spans 4.2x,
  below the declared 10x; room decoding below half the ceiling one step after a landmark view in 12 of 12
  (L 2.14; project5_symmetry/cosyne2027/RESULTS.md:44-58)
status: failed (outcome a not supported; outcome b void because the W span was not reached)
instrument_known_answer: passed (retention pipeline as P05); manipulation failed (networks did not use the landmark)
in_version_B: supplementary.tex:1722
destination: later paper
reason: a value law of retention (out by L 134); the pilot did not reach its declared range.
sources: L 2.14; project5_symmetry/cosyne2027/DECLARED_PREDICTIONS.md; project5_symmetry/cosyne2027/RESULTS.md

=== BRANCH P29 ===
title: Field-level classifier: extra place fields at the symmetry partner (networks)
dates: 2026-10-17 to 2026-10-18 (RI 10.5; commit fd5247c3)
question: Are the extra place fields of a unit in translated rooms located at the symmetry partner of its main field?
prediction_before_data: not recorded
result: 0.844 [0.826, 0.897] at the twin when the exact filter knows the room, 0.854 [0.825, 0.884] when it does not,
  against placement shuffle 0.266, 8 of 8 networks (L 2.15; RI:478-480, 10.5 table)
status: supported (no declared bar; classifier validated)
instrument_known_answer: passed (98 of 98 synthetic checks; L 2.15)
in_version_B: no
destination: main R5
reason: the network half of the R5 repetition comparison; absent from version B.
sources: L 2.15; RI 10.5; analysis/field_class.py; cpu-angad symm_cosyne/field_class/field_class_translation.csv

=== BRANCH P30 ===
title: Rat partner fields in Harland et al. 2017 compartments
dates: 2026-10-17 to 2026-10-18 (RI 10.5)
question: Do rat CA1 cells place extra fields at the translated (parallel) or rotated (radial) partner above a cell shuffle?
prediction_before_data: not recorded
result: parallel layout 0.307 against cell shuffle 0.090, 711 tests, 9 rats; radial layout rotated partner 0.176 against
  0.097, 529 tests, 7 rats; tests pooled over rats, no rat-level interval (L 2.15; RI 10.5 table)
status: supported (descriptive comparison, no declared bar)
instrument_known_answer: passed (planted translation 0.922, cross-mapping 0.048 on rat trajectories; cpu-angad
  symm_cosyne/harland2017/out/summary.txt lines 23-40, cited in R1_R5_program.txt R5)
in_version_B: no
destination: main R5
reason: the strongest model-to-animal match in the record and the R5 headline; absent from version B.
sources: L 2.15; RI 10.5; analysis/harland_partner.py; cpu-angad symm_cosyne/harland2017/out/tests.csv

=== BRANCH P31 ===
title: Open-arena "over-folded" field class and twin-heading preference
dates: 2026-10-17 to 2026-10-17 (RI 10.5)
question: In open arenas, does partner activity prefer the twin heading, as an over-folded single-unit code would?
prediction_before_data: not recorded
result: s2 full twin-heading share 0.331 against 0.30 for the same heading (untuned 0.25); translation 0.441; rotation
  0.357 against 0.32; the open-arena class is not supported (L 2.15; RI 10.5)
status: failed (the class did not survive the test)
instrument_known_answer: passed (field classifier, 98 of 98)
in_version_B: no
destination: closed: null worth reporting
reason: limits single-unit over-folding to rooms; one sentence in the R5 or R1 supplement.
sources: L 2.15; RI 10.5; cpu-angad symm_cosyne/field_class/heading_check/heading_check_summary.csv

=== BRANCH P32 ===
title: Quarter-turn images in the half-turn arena (approximate symmetry)
dates: 2026-10-17 to 2026-10-18 (RI 10.5; analysis/fig_cosyne_fields.py)
question: Do extra fields under const lie at quarter-turn images that are symmetries of the walls but not of the landmarks?
prediction_before_data: not recorded (RI 10.5 labels it "Exploratory (postdiction)")
result: 0.239 [0.225, 0.263] of extra fields at quarter-turn images, 10 of 10 networks, against uniform chance 0.019;
  closed-loop goal choices go 0.088 to each quarter-turn image (L 2.15; RI 10.5)
status: supported (postdiction, no declared bar)
instrument_known_answer: passed (field classifier)
in_version_B: no
destination: supplement
reason: an approximate-symmetry extension of R1; postdiction only.
sources: L 2.15; RI 10.5; checks/u1/u1_networks.csv

=== BRANCH P33 ===
title: Twin separation S(lag) in translated rooms (P-TG)
dates: 2026-10-17 to 2026-10-18 (RI 10.5; HANDOFF.md:107)
question: Does a decoder-free twin separation halve within the decoder half-life in translated rooms and stay above it in rotated rooms?
prediction_before_data: "P-TG ... the normalized twin separation S(lag) in translated rooms halves within 14.6 +- 3.7 steps
  ... and is within noise of 0 beyond 30 steps; in rotated rooms S stays above its translated value at every lag."
  (RI:494-497; written 2026-10-17; author: registered design)
result: the measure failed validation twice (pooled sheet means mix lags and shorten the half-life by 49% to 67%; per-key
  projection shrinks with lag); parked, no S value cited (L 2.15 last paragraph; project5_symmetry/HANDOFF.md:107)
status: void (instrument failed)
instrument_known_answer: failed (twin_geometry.py, two validation failures)
in_version_B: no
destination: closed: uninformative
reason: the instrument failed; the decoder-free twin distance of L 68 replaces it.
sources: L 2.15; RI 10.5; analysis/twin_geometry.py

=== BRANCH P35 ===
title: Current-input limits across view and arena size
dates: 2026-10-04 to 2026-10-04 (commit d27ee990; RI:370-373)
question: Do view size and arena size move the current-input limit enough to test the fold beyond the input?
prediction_before_data: not recorded
result: only F = 3 moves the limit (C1 axis 0.905 at N = 18, 0.875 at N = 24); the 60-network sweep was parked by the owner
  ("leave these ablations for now", RI:370) and never run (Report/data/view_arena_bounds.csv)
status: not run (limits computed; sweep not trained)
instrument_known_answer: passed (exact current-input limit enumeration)
in_version_B: no
destination: closed: uninformative
reason: parked by the owner; the R1.a input-only baselines cover the same question at lower cost.
sources: RI:370-373; scratch/rewrite/DESIGN_view_arena_SR.md; Report/data/view_arena_bounds.csv

=== BRANCH P37 ===
title: Cue-aware recurrent training pilot (conflicting rule keeps a cue)
dates: 2026-10-18 to 2026-10-18 (RI 10.7-10.8; L 2.16)
question: Does a conflicting cue-conditioned objective preserve cue information and support held-out rule readout better than prediction alone or a shared rule?
prediction_before_data: "Failure to improve on context-blind readout fails the rule-memory test." (RI:639-640; primary
  outcome held-out conflicting-rule MSE, RI:630-638; written 2026-10-18; author: registered design)
result: conflicting-rule MSE 0.000745 against 0.244601 prediction only and 0.244593 shared rule, 3 seeds; post hoc cue-only
  baseline 0.102978 beaten by every conflicting seed; late cue decoding 100% in conflicting-rule seeds, about 50% elsewhere;
  the registered inequality was too permissive (all arms beat it) (L 2.16; RI:724-751)
status: supported (against the stricter post hoc cue-only baseline; the registered criterion could not separate arms)
instrument_known_answer: passed (context-blind and retained-context oracle codes; RI 10.6)
in_version_B: no
destination: supplement
reason: a task head that needs a bit keeps it; this is a small-scale version of the R4.a head-content control.
sources: L 2.16; RI 10.7, 10.8; experiments/context_reuse.py

=== BRANCH P38 ===
title: Cue-aware replay feasibility assay
dates: 2026-10-18 to 2026-10-18 (RI 10.8; L 2.16)
question: Do offline sequences of the trained networks admit a physical path that a quotient path does not (room-specific replay errors)?
prediction_before_data: "The proposed neural question is whether quotient-consistent replay can lack a physical path after
  context is independently resolved." (RI:584-585; written 2026-10-18; author: registered design)
result: every local candidate expands into both rooms at every step, so physical and quotient feasibility coincide; the
  contrast cannot identify the failure; the no-signal control also passes (L 2.16; RI:772-786)
status: void (unidentifiable)
instrument_known_answer: failed (the no-signal control passes feasibility; RI:777-779)
in_version_B: no
destination: closed: uninformative
reason: the assay cannot answer its question; replay is out of this paper.
sources: L 2.16; RI 10.8; experiments/replay_context.py

=== BRANCH P39 ===
title: Native-output intervention on room identity
dates: 2026-10-18 to 2026-10-18 (RI 10.9; L 2.17)
question: Does substituting room identity in the state shift the network's own predictions toward the donor room's future?
prediction_before_data: "The predicted effect is a shift toward the donor's physical future, rather than an arbitrary loss
  increase." (RI:946-947; written 2026-10-18; author: registered design)
result: 24 native records pass verification and all 24 are assay_unidentifiable: the query bank lacks differing futures
  within the trained horizon (L 2.17; RI:1027, 1067)
status: void (unidentifiable)
instrument_known_answer: not run
in_version_B: main.tex:808
destination: closed: uninformative
reason: no eligible query; the R1.j history-swap design replaces it.
sources: L 2.17; RI 10.9; map_dynamics/registries/preparation.yaml entry symmetry_causal_followup

=== BRANCH P40 ===
title: Report withdrawal: does prediction keep a memory a report built (first run)
dates: 2026-10-18 to 2026-10-18 (RI 10.9; L 2.17)
question: After room-report training stops, does continued prediction keep the room?
prediction_before_data: "Persistent identity plus better held-out prediction after withdrawal supports an acquisition or
  optimization explanation for baseline forgetting." (RI:965-966; written 2026-10-18; author: registered design; outcomes
  stated both ways, RI:965-968)
result: lag 21+ decoding falls from 1.000 to 0.519524 after withdrawal, against 0.517354 for prediction-to-prediction and
  0.888077 for report-to-report; current-input baseline 0.542949; lag 11-20 stays 0.764677; prediction MSE improves to
  0.001657 but does not reach the prediction parent 0.000390 (L 2.17; RI:1039-1053)
status: supported (decay after withdrawal; three seeds)
instrument_known_answer: passed (current-input baseline, path-label control 0.486267, refitted decoder)
in_version_B: main.tex:803
destination: supplement
reason: first run of the R4 claim that prediction does not keep a given memory; L 76 is the later replication with 6 seeds.
sources: L 2.17; RI 10.9

=== BRANCH P41 ===
title: Corrected output-only transfer of the predictive computation
dates: 2026-10-18 to 2026-10-18 (RI 10.9; L 2.17)
question: Does a network adapted only at its output transfer as well as full adaptation and better than scratch?
prediction_before_data: not recorded (RI 10.9 states that even success "establishes reusable features, not distinct recurrent modules")
result: corrected head minus full adaptation -0.001315, corrected head minus scratch -0.009248 in adaptation-averaged MSE,
  three paired seeds (L 2.17; RI:1060)
status: supported (exploratory, n = 3)
instrument_known_answer: not applicable
in_version_B: no
destination: later paper
reason: transfer is outside R1-R5.
sources: L 2.17; RI 10.9

=== BRANCH P42 ===
title: Integrated environment-memory reanalysis and exact illustration
dates: 2026-10-31 to 2026-10-31 (L 10)
question: Which links environment to predictive representation to memory to value are supported by existing data, and where could intrinsic and extrinsic objectives enter?
prediction_before_data: not recorded
result: nine replotted plates from 46 saved files; an exact four-outcome example shows perfect future sensory prediction
  need not retain a cue that improves later reward; no new network result (L 10)
status: descriptive (reanalysis and a worked example)
instrument_known_answer: not applicable
in_version_B: no
destination: later paper
reason: concerns value, behaviour and intrinsic objectives, outside the representation-geometry paper.
sources: L 10; project5_symmetry/analysis/replot_environment_memory.py, environment_memory_theory.py; outputs/environment_memory/

=== BRANCH P43 ===
title: Dynamics reanalysis and physical counterexamples
dates: 2026-10-31 to 2026-10-31 (L 11)
question: What do cue-to-decision theory, density against flow, and exact matrix examples say about the existing dynamics data?
prediction_before_data: not recorded
result: plate 10 preserves the failed local-memory-timescale, absolute-dimensionality and low-rank criteria; analytic
  constructions only (L 11)
status: descriptive
instrument_known_answer: not applicable
in_version_B: no
destination: closed: uninformative
reason: no new measurement; it restates earlier failed criteria and adds constructions.
sources: L 11; project5_symmetry/analysis/replot_map_dynamics.py, map_dynamics_physics.py

=== BRANCH P44 ===
title: Representational geometry methods and reanalysis (report section 7)
dates: 2026-10-31 to 2026-10-31 (L 12)
question: Which geometry methods can compare models with matched probes and separate learning from runtime organisation?
prediction_before_data: not recorded
result: 32 initial/final network pairs and 160 developmental rows exported; the original topology assay is poorly
  calibrated and pipeline dependent; a 144-state Markov construction checks successor-feature references (L 12)
status: descriptive
instrument_known_answer: failed (topology assay calibration; L 12)
in_version_B: no
destination: closed: uninformative
reason: methods inventory; its one finding (topology assay fails calibration) recurs in L 97.
sources: L 12; project5_symmetry/analysis/representation_geometry.py; outputs/environment_memory/geometry_*.json

=== BRANCH P45 ===
title: Local-world GRU range-sensor pilot
dates: 2026-10-31 to 2026-10-31 (L 13)
question: In nine controlled 81-state worlds, does a small GRU predictor build a coordinate code that supports navigation?
prediction_before_data: not recorded (protocols frozen before execution, outputs/local_worlds/; no verbatim prediction quoted in L 13)
result: prediction and coordinate decoding favour the GRU in 27 of 27 matched pairs; texture-aliased GRUs navigate 56.25%
  against 75% for the current-input control; untrained open-world controllers reach 100%; 54 models, 600 updates (L 13)
status: descriptive (exploratory; navigation does not follow the code)
instrument_known_answer: passed (frozen-readout audit reproduces originals; L 13)
in_version_B: no
destination: later paper
reason: navigation and RL behaviour are out of this paper; the 600-update budget is too short for map claims.
sources: L 13; outputs/local_worlds/

=== BRANCH P46 ===
title: Flat-arena initialization and representation development
dates: 2026-11-01 to 2026-11-01 (L 14; RI 10.16)
question: How does the recurrent initialization (structure and gain) shape the initial and acquired spatial code in one flat arena?
prediction_before_data: "Better initial persistence need not imply faster predictive learning or more stable fields."
  (project5_symmetry/experiments/initialization_development.json:45; written 2026-11-01; author: registered design,
  owner-requested study L 14)
result: identity gain 1 starts at coordinate R^2 0.7293 and ends at 0.7324, below identity gain 0.5 (0.6198 to 0.7990)
  in every matched cell; random and orthogonal end 0.7800-0.7840; all 36 meet the sensory-loss criterion; none sustains
  R^2 >= 0.8 at two checkpoints; 48 units, 600 updates (L 14; RI 10.16 table)
status: descriptive (exploratory; coordinate criterion never sustained)
instrument_known_answer: passed (all 216 coordinate scores recomputed; exact initialization controls; L 14)
in_version_B: no
destination: supplement
reason: the only initialization manipulation in the record; R2.b needs it at the paper's width and budget.
sources: L 14; RI 10.16; project5_symmetry/experiments/initialization_development.json; outputs/local_worlds/initialization_analysis/

=== BRANCH P47 ===
title: Initialization characterization and later credit assignment
dates: 2026-11-01 to 2026-11-01 (L 15; RI 10.17)
question: Do circuit priors, later learning rules (full BPTT, one-step credit, frozen representation) and settling predict map quality (sRSA > 0.6)?
prediction_before_data: not recorded (late_learning_rules.json registered before execution; no verbatim prediction in L 15)
result: 2 of 36 parents pass sRSA > 0.6 at update 600; at update 2,000, 1 of 36 (full BPTT), 0 of 36 (one-step), 2 of 36
  (frozen); full-credit coordinate decoding improves while sRSA falls; the 600-2,000 budget is an early-training
  intervention (L 15)
status: descriptive (exploratory)
instrument_known_answer: failed (sRSA does not time map formation, L 118; here sRSA and decoding disagree)
in_version_B: no
destination: later paper
reason: learning rules and development belong to the rearing paper; the budget is too short for R2.
sources: L 15; RI 10.17; project5_symmetry/experiments/initialization_characterization.json, late_learning_rules.json

=== BRANCH P48 ===
title: Larger-network design revision (500 to 10,000 units)
dates: 2026-11-01 to 2026-11-01 (L 16)
question: How should the development study scale to 500, 1,000 and 10,000 units with hand-designed priors?
prediction_before_data: not recorded
result: design only; no instance rented and no run (L 16)
status: not run
instrument_known_answer: not run
in_version_B: no
destination: closed: uninformative
reason: never launched; superseded by the economics-of-maps spec of 19 November.
sources: L 16; project5_symmetry/program/PROGRAM.md

=== BRANCH M01 ===
title: X1 spatial L4 pilot (near-site cue recognition)
dates: 2026-10-17 to 2026-10-17 (cpu-angad ~/symm/results/map_dynamics/spatial_L4_pilot_20261017)
question: Can the recurrent PPO learner recognise a near-site cue immediately and after a delay?
prediction_before_data: "task relevance stabilizes context coding" (SPEC:43; listed as a hypothesis that "requires an
  experiment that could reject it"; author: owner)
result: immediate near-site response cleared the fixed recognition criterion in both initialisations; delayed task-only
  and joint endpoints stayed at null-control accuracy within the training budget (LED 3.1; map_dynamics/README.md:429)
status: partial (immediate passed, delayed at null; cause not identified)
instrument_known_answer: not run
in_version_B: no
destination: later paper
reason: RL/actor delayed-cue learning; no link to the R1-R5 geometry claims.
sources: LED 3.1 (line 686); map_dynamics/README.md:429; PROT/X1_spatial_L4_pilot.yaml

=== BRANCH M02 ===
title: Approved series pilot (task relevance, location, probes, checking, early experience, needs, barrier transfer)
dates: 2026-10-17 to 2026-10-17 (cpu-angad ~/symm/results/map_dynamics/approved_series_L4_20261017)
question: Do the seven series branches (task relevance, spatial location, memory probes, active checking, early
  experience, internal needs, barrier transfer) learn at all?
prediction_before_data: "Exploratory engineering pilot; not a confirmatory test of the original hypotheses."
  (PROT/series_L4_pilot.yaml:35; registered design). Owner hypotheses: "task relevance stabilizes context coding; ...
  cheaper checking reduces the need for durable memory" (SPEC:43; author: owner)
result: shared-rule task learned; context-dependent tasks at chance; greedy active evaluations reached no goals
  (map_dynamics/README.md:193). Context decoding 100% at cue onset, 50% at decision (= guessing), 32 test trials per
  estimate (PRP:266). Checking arms of seed 9 had zero cue encounters in 128 episodes each and identical final
  parameters (PRP:285).
status: failed
instrument_known_answer: not applicable (frozen decoding diagnostic; gradient diagnostic on frozen network, PRP:273)
in_version_B: no
destination: closed: uninformative
reason: learning never worked, so rearing, checking, needs and transfer could not be read (PRP:297).
sources: LED 3.3 (line 706); PRP:266-297; map_dynamics/README.md:193; LED 3.2 for the engineering matrix

=== BRANCH M03 ===
title: Learning controls (visible cue, delay curriculum, navigation) and their criterion
dates: 2026-10-17 to 2026-10-17 (cpu-angad ~/symm/results/map_dynamics/learning_controls_20261017)
question: Can the same cell learn the delayed task at all under a visible-cue control, a delay curriculum and a
  short-route navigation control?
prediction_before_data: not recorded
result: visible-cue control perfect held-out from guessing baseline; navigation control perfect from no initial
  successes (PRP:340); curriculum perfect at the longest cue age, direct training at chance (PRP:344). The curriculum
  fails its prospective criterion at every cue age; a refitted readout exceeds the criterion where the policy is below
  chance (PRP:348). Ledger rows 39 (S, constructive) and 40 (F).
status: partial (capacity shown; prospective criterion failed)
instrument_known_answer: not applicable
in_version_B: no
destination: later paper
reason: actor learning and timing-dependent use of a held cue; RL/actor scope.
sources: LED 3.4 (line 742); PRP:310-360

=== BRANCH M04 ===
title: Memory diagnostics (readout, sensory, schedule or objective)
dates: 2026-10-17 to 2026-10-17 (cpu-angad ~/symm/results/map_dynamics/memory_diagnostics_20261017)
question: Is the delayed-context failure a readout, sensory, schedule or objective problem?
prediction_before_data: not recorded
result: every trained actor fails the unchanged criterion at every cue age (PRP:384); PPO gradients weaken across the
  delay (PRP:388); failures also occur with stationary input (PRP:247); stationary supervised comparisons partly
  unrun and censored (PRP:386).
status: failed
instrument_known_answer: not run
in_version_B: no
destination: later paper
reason: localises a PPO credit-assignment failure; task-only learning, so silent on prediction (PRP:258).
sources: LED 3.5 (line 769); PRP:247-258, 384-390

=== BRANCH M05 ===
title: Frozen readout intervention (replacement actor on a fixed recurrent state)
dates: 2026-10-17 to 2026-10-18 (PRP "Learning controls" and checkpoint sections; exact date not recorded)
question: Is the trained actor or the recurrent state the cause of the delayed-context failure?
prediction_before_data: not recorded
result: replacement actor minimum accuracy 93.75% across ages against 75% for the original actor on the same states;
  50% after cue removal; 32 test trials per age; recurrent and critic tensors byte-identical (PRP:403-409). One
  network qualified (moving mixed supervised seed 12), selected post hoc.
status: supported (one network, post hoc selection)
instrument_known_answer: passed (byte-equality check of non-actor tensors, PRP:409)
in_version_B: no
destination: later paper
reason: actor-versus-state dissociation in RL; n = 1 network.
sources: LED 3.6 (line 795); PRP:261, 403-409

=== BRANCH M06 ===
title: X1 objective comparison (prediction plus task against task alone), with checkpoint follow-up
dates: 2026-10-18 to 2026-10-18 (cpu-angad ~/symm/results/map_dynamics/objective_comparison_L4_20261018; PRP:24)
question: Does joint prediction plus a task keep delayed context better than the task alone, and does direct context
  supervision rescue it?
prediction_before_data: "task relevance stabilizes context coding" (SPEC:43; author: owner). Protocol status
  "hypotheses_untested" (PROT/X1_objective_comparison.yaml:9; registered design)
result: at cue age 64, three paired seeds per row: joint shared response 1.000000, joint context response 0.500000,
  direct context supervision 0.500000; refitted linear context 0.500000 in every cell; current-input baseline
  0.500000; repeat-observation MSE 0.041346 against prediction-only 0.003731 (RESULTS_AND_IDEAS.md:1105-1115; LED 3.13).
  Checkpoint follow-up: context actors and age-specific refits at chance; predictive states decode position better
  than paired initial states and current input in every seed (PRP:646, 658).
status: failed (context arms); supported (position beyond current input, follow-up)
instrument_known_answer: not run
in_version_B: no
destination: later paper
reason: the direct-supervision control also fails, so this is a training-recipe failure, not an objective effect.
sources: LED 3.7 (line 817), 3.8 (line 840), 3.13; RESULTS_AND_IDEAS.md:1105-1124; PRP:501-672

=== BRANCH M07 ===
title: Predictive movement pilot (experience-specific forecasts)
dates: 2026-10-18 to 2026-10-18 (PRP:949 section precedes the 18 October expanded study; exact run date not recorded)
question: Does training on one movement regime give better forecasts of that regime than training on the other, at
  exactly matched position-heading exposure?
prediction_before_data: "Experience-specific prediction and geometry in one arena. No claim of biological memory,
  navigation skill, new architecture or complete predictive-map theory." (PROT/predictive_movement.yaml:31; claim
  boundary only; registered design). Prediction: not recorded
result: every paired initialisation predicts its trained regime better than the counterpart; intact training beats
  shuffled, initial and repeat-frame baselines on held-out forecasts; raw recount finds no mismatch (PRP:973). State
  geometry after current-view adjustment is descriptive (PRP:324).
status: supported
instrument_known_answer: not run (geometry metric descriptive)
in_version_B: no
destination: later paper
reason: experience statistics shape forecasts; belongs to the development and experience program.
sources: LED 3.9 (line 854); PRP:949-980; PROT/predictive_movement.yaml

=== BRANCH M08 ===
title: Multisensory symmetry campaign: held-out forecast generalization
dates: 2026-10-18 to 2026-10-18 (PRP:673 "18 October 2026"; archive 20261018_0150a315, PRP:728)
question: Do prediction-trained RNN, GRU and causal transformer forecast held-out paths better than a repeat-frame
  baseline?
prediction_before_data: "This is an exploratory campaign. Its software checks do not support a scientific
  hypothesis." (PRP:677; registered design). Prediction: not recorded
result: 189 of 219 runs beat repeat-frame on held-out paths; 89 of 96 prediction-only runs (PRP:742). Final held-out MSE
  0.105086 (RNN), 0.159703 (GRU), 0.124498 (transformer) against repeat 0.066715, with fitting MSE 0.015572, 0.010476,
  0.004390 (PRP:755).
status: failed (final endpoints worse than repeat-frame)
instrument_known_answer: passed (MSE decomposition, planted controls first, PRP:806)
in_version_B: no
destination: later paper
reason: map_dynamics generalization; the failure is overfitting (M09).
sources: LED 3.10.1 (line 878); PRP:722-766

=== BRANCH M09 ===
title: Stage-resolved forecast diagnosis (training length and memorisation)
dates: 2026-10-18 to 2026-10-18 (PRP:765 "18 October 2026")
question: Is the forecast-generalization failure an effect of training length?
prediction_before_data: not recorded
result: runs below repeat-frame error out of 219: 0 at 0 updates, 219 at 300, 148 at 1000, 30 at 3000 (PRP:778); 208
  runs lower fitting error while raising held-out error (PRP:785). Transient-odour GRU fitting alignment 0.030459
  against held-out 0.001258 (PRP:820). Conditional-mean reference 0.040200 (privileged, PRP:803).
status: supported (diagnosis: late-training overfitting)
instrument_known_answer: passed (exact MSE identity on saved arrays, planted controls, PRP:806)
in_version_B: no
destination: later paper
reason: a methods lesson for map_dynamics training budgets; no R1-R5 claim depends on it.
sources: LED 3.10.2 (line 896); PRP:765-830

=== BRANCH M10 ===
title: Task-dependent context access in the multisensory campaign (context head against prediction only)
dates: 2026-10-18 to 2026-10-18 (PRP:853 section of the 18 October campaign)
question: Does a context objective, and not prediction alone, give room-dependent goal readout across architectures?
prediction_before_data: not recorded
result: refitted context-goal MSE, width 128, three paired seeds: GRU context task 0.019308 against prediction only
  0.042784; vanilla RNN 0.039466 against 0.042643; transformer 0.040132 against 0.043459; oracle context-blind
  0.039771, current-input 0.043022 (map_dynamics/README.md:139-146). GRU paired prediction-minus-context 0.022158 to
  0.024334 (PRP:867). GRU room balanced accuracy 0.283854 at 0 updates to 0.802083 at 3000 (PRP:877).
status: partial (GRU only; postcue-averaged assays, no retention lifetime, PRP:888)
instrument_known_answer: not run
in_version_B: no
destination: supplement
reason: an independent-codebase case of R4 (a report objective keeps the room, prediction alone does not), GRU only.
sources: LED 3.10.3 (line 947); map_dynamics/README.md:139-146; PRP:853-898

=== BRANCH M11 ===
title: Topology controls in the multisensory campaign (H1 lifetimes)
dates: 2026-10-18 to 2026-10-18 (PRP:900)
question: Do persistent-homology loop lifetimes show a context or temporal structure in the population?
prediction_before_data: not recorded
result: H1 lifetime 0.258945 at initialisation and 0.203637 final against unit-shuffle 0.083909 and 0.091808 (PRP:906);
  the no-cue GRU condition shows these lifetimes while room decoding stays near chance (PRP:903).
status: void
instrument_known_answer: failed (H1 lifetime reads loops without the coded variable; time control fits a new scaler,
  so differences are not interpretable, PRP:903-913)
in_version_B: no
destination: closed: uninformative
reason: instrument failure; matches the later betti-1 failures (RULES.txt item 3).
sources: LED 3.10.4 (line 989); PRP:900-916

=== BRANCH M12 ===
title: Transfer in the multisensory campaign
dates: 2026-10-18 to 2026-10-18 (PRP:917)
question: Does the GRU context code transfer to new paths and geometry?
prediction_before_data: not recorded
result: transient-odour GRU context error on transfer paths 0.016172 against transfer oracle context-blind 0.042221
  and current-input 0.045666 (PRP:920); geometry and trajectory distribution change together; no initial transfer
  population; no adaptation.
status: void (confounded)
instrument_known_answer: not applicable
in_version_B: no
destination: closed: uninformative
reason: geometry and path distribution not separated.
sources: LED 3.10.5 (line 1005); PRP:917-934

=== BRANCH M13 ===
title: Predictive expansion P1, local prediction (history against current input)
dates: 2026-10-18 to 2026-10-18 (PRP:1258 "Expanded predictive results, 18 October 2026")
question: Does observed history improve forecasting beyond the current RGB and motion inputs?
prediction_before_data: "The simpler competing explanation is that a predictor learns current-view and movement
  regularities without extracting reusable spatial structure." (PRP:992; registered design, no direction declared)
result: regime A recurrent 0.01131 against reset-at-anchor 0.01124; regime B 0.00944 against 0.00996; n = 3 paired
  initialisations (PRP:1276; LED 3.11)
status: failed (local sufficiency under A; modest history benefit under B)
instrument_known_answer: not applicable (forecast MSE against matched controls)
in_version_B: no
destination: supplement
reason: second-codebase evidence for the R1 strongest alternative (the state is mostly a filter of current input).
sources: LED 3.11 (line 1019); PRP:1030-1044, 1276-1287; PROT/predictive_expansion_A10G.yaml:49

=== BRANCH M14 ===
title: Predictive expansion P2, predictive aliasing on input twins
dates: 2026-10-18 to 2026-10-18 (PRP:1258)
question: Can the learner distinguish identical current observations whose permitted histories imply different futures?
prediction_before_data: "Success supports use of predictive history; it does not identify a unique internal
  representation." (PRP:1057; registered design, no direction declared)
result: input-twin recurrent 0.01295 against reset 0.01369 and 16-frame window 0.01263; n = 3 (PRP:1276). Natural
  twins sparse; prespecified challenge banks used (PRP:1206).
status: partial (history helps on twins, not beyond a 16-frame window)
instrument_known_answer: not applicable
in_version_B: no
destination: supplement
reason: a matched-current-input test of the history term, the R1.b question, in another codebase.
sources: LED 3.11; PRP:1045-1060, 1206, 1276

=== BRANCH M15 ===
title: Predictive expansion P3, training horizon
dates: 2026-10-18 to 2026-10-18 (PRP:1258)
question: Does learning longer futures improve relationships that short-range prediction does not capture?
prediction_before_data: not recorded
result: one-step model at one step 0.00809 against 0.01298 for the longer-horizon model; n = 3 (PRP:1276)
status: failed
instrument_known_answer: not applicable
in_version_B: no
destination: closed: null worth reporting
reason: a longer loss horizon does not improve immediate forecasts; agrees with the later horizon nulls (ledger 64, 92).
sources: LED 3.11; PRP:1061-1076, 1276

=== BRANCH M16 ===
title: Predictive expansion P4, forecasts against connectivity
dates: 2026-10-18 to 2026-10-18 (PRP:1258)
question: Do learned forecasts follow visual similarity, physical proximity or traversable connectivity?
prediction_before_data: "The primary contrast tests whether forecast differences follow the changed legal futures on
  new route families." (PRP:1086; registered design, no direction declared)
result: base arena recurrent 0.03423 against reset 0.03229; n = 3 (PRP:1276)
status: failed (no recurrent-history advantage)
instrument_known_answer: not applicable
in_version_B: no
destination: closed: null worth reporting
reason: forecast error does not follow connectivity; informs the R3.b view-change against route-change design.
sources: LED 3.11; PRP:1077-1091, 1276

=== BRANCH M17 ===
title: Predictive expansion P5, landmark visibility gradient
dates: 2026-10-18 to 2026-10-18 (PRP:1258)
question: Does the position of informative landmarks affect learned forecasts under matched movement exposure?
prediction_before_data: not recorded
result: increasing visibility recurrent 0.01101 against reset 0.01173; reflected field 0.01158 against 0.01126; n = 3
  (PRP:1276)
status: void (the sign reverses with placement)
instrument_known_answer: not applicable
in_version_B: no
destination: closed: uninformative
reason: placement-dependent sign; no interpretable effect.
sources: LED 3.11; PRP:1092-1108, 1276

=== BRANCH M18 ===
title: Predictive expansion P6, experience order (curriculum)
dates: 2026-10-18 to 2026-10-18 (PRP:1258)
question: Does presentation order change later learning when total experience and final conditions match?
prediction_before_data: "Curriculum favored-order prediction is AB better than balanced interleaving on
  common-adaptation MSE; BA is the reverse-order control. A null or reverse effect rejects that proposal."
  (PROT/predictive_expansion_A10G.yaml:82; registered design); owner hypothesis "early shared structure changes later
  learnability" (SPEC:43)
result: regime A after A-then-B 0.01349 against interleaved 0.01243; regime B 0.01059 against 0.01039; A-then-B worse
  in every paired seed under both optimizer branches; n = 3 (PRP:1276, 1283)
status: failed
instrument_known_answer: not applicable
in_version_B: no
destination: later paper
reason: experience order and development belong to the rearing paper; the declared prediction failed.
sources: LED 3.11; PRP:1109-1123, 1276, 1283

=== BRANCH M19 ===
title: Predictive expansion P7, predictive transfer
dates: 2026-10-18 to 2026-10-18 (PRP:1258)
question: Do learned predictive states reduce learning cost outside their training experience?
prediction_before_data: not recorded
result: barrier 1 pretrained recurrent 0.03743 against scratch 0.04648 and pretrained reset 0.03352; n = 3; head-only arm
  blocked by a frozen output-weight alias (PRP:1276, 1284)
status: failed (benefit is generic pretraining, not recurrent history)
instrument_known_answer: not applicable
in_version_B: no
destination: later paper
reason: transfer and generalization of the learned predictor.
sources: LED 3.11; PRP:1124-1138, 1276, 1284

=== BRANCH M20 ===
title: Predictive expansion P8, objective, width and optimizer controls
dates: 2026-10-18 to 2026-10-18 (PRP:1258)
question: Are the effects specific to the training objective, architecture, capacity or optimization protocol?
prediction_before_data: not recorded
result: wider recurrent 0.01003 against reference 0.01131; reconstruction training 0.07711 against temporal shuffle
  0.03071; n = 3 (PRP:1276)
status: supported (objective and temporal statistics matter; width changes performance)
instrument_known_answer: not applicable
in_version_B: no
destination: supplement
reason: a prediction-against-reconstruction control in a second codebase, relevant to R1.c.
sources: LED 3.11; PRP:1139-1154, 1276

=== BRANCH M21 ===
title: Cue relocation follow-up
dates: 2026-10-18 to 2026-10-18 (PRP:1297 "18 October 2026")
question: Does useful predictive history survive relocation of familiar landmarks when geometry and legal movement are
  fixed?
prediction_before_data: "A recurrent advantage would establish useful history for these forecasts, not a reusable map
  or biological mechanism." (PRP:1301; registered design, exploratory, no direction declared)
result: frozen pretrained recurrent 0.00594805 against current-view 0.00927526 (relocated); 0.00594317 against 0.00923852
  (unchanged); 42 cases; recurrence loses at offset 1 and wins at later offsets in every pair; n = 3 (PRP:1344-1374)
status: supported (later offsets); not relocation-specific
instrument_known_answer: not applicable (raw recount, no mismatch, PRP:1344)
in_version_B: no
destination: later paper
reason: transfer under cue change; one layout pair; the walls-heading-movement alternative is untested.
sources: LED 3.12 (line 1063); PRP:1297-1391; PROT/cue_relocation_A10G.yaml

=== BRANCH M22 ===
title: X0 historical replay
dates: 2026-10-15 to 2026-10-18 (legacy pipeline commit 36686d8a; closeout PRP:24)
question: Does the legacy reference replay reproduce the original replay result?
prediction_before_data: not recorded
result: 1 record blocked because the original checkpoints are unavailable; no substitute scored
  (map_dynamics/registries/preparation.yaml:2; PRP:30)
status: not run (blocked)
instrument_known_answer: not run
in_version_B: no
destination: closed: uninformative
reason: blocked by missing checkpoints.
sources: LED 3.13 (line 1100); map_dynamics/registries/preparation.yaml:2

=== BRANCH M23 ===
title: X2 population dynamics and perturbations
dates: 2026-10-16 to 2026-10-18 (X1 checkpoints from x1_development_20261016; closeout PRP:24)
question: Which proposed mechanism predicts held-out delay curves and perturbation effects?
prediction_before_data: "context differentiation spreads from cues or decisions" (SPEC:43; author: owner); "A
  mechanism that fits intact states but misses its declared perturbation prediction fails the stronger claim."
  (SPEC:269)
result: 21 complete; saved longest H1 lifetime 0.268727 trained against 0.101745 at initialisation and shuffle 0.038998;
  population-dynamics model held-out error 4.885415 against 4.250409 for the cue-age plus interference comparator
  (RESULTS_AND_IDEAS.md:1131, 1139)
status: failed (descriptor does not beat the comparator; topology does not establish attractors)
instrument_known_answer: failed (H1 topology scalar, see M11)
in_version_B: no
destination: closed: uninformative
reason: built on X1 networks that never learned the context task.
sources: LED 3.13; RESULTS_AND_IDEAS.md:1131-1139; PRP:30

=== BRANCH M24 ===
title: X3 active remembering against checking
dates: 2026-10-16 to 2026-10-18 (closeout PRP:24)
question: Does cheaper checking reduce the need for durable context memory?
prediction_before_data: "cheaper checking reduces the need for durable memory" (SPEC:43; author: owner)
result: 48 of 48 learners fail the frozen competence criterion; axis fit identifies a direction in 24 prescribed-history
  cases, 24 unidentifiable (RESULTS_AND_IDEAS.md:1145)
status: failed (competence never reached)
instrument_known_answer: not applicable
in_version_B: no
destination: closed: uninformative
reason: no learner reached competence, so the checking hypothesis was not tested.
sources: LED 3.13; RESULTS_AND_IDEAS.md:1145; SPEC:271-279

=== BRANCH M25 ===
title: X4 experience order and later learnability
dates: 2026-10-16 to 2026-10-18 (closeout PRP:24)
question: Does early shared experience change later learnability of a context-specific rule?
prediction_before_data: "early shared structure changes later learnability" (SPEC:43; author: owner)
result: 0 of 36 common-phase branches meet the 0.9 validation criterion; all 36 end at 0.5 final cue-age accuracy; 9
  prediction-only records have no behavioural criterion (RESULTS_AND_IDEAS.md:1153; PRP:30)
status: failed (criterion never reached)
instrument_known_answer: not applicable
in_version_B: no
destination: closed: uninformative
reason: learning failure blocks the developmental reading.
sources: LED 3.13; RESULTS_AND_IDEAS.md:1153; SPEC:281-287

=== BRANCH M26 ===
title: X5 prospective prediction of transfer cost
dates: 2026-10-16 to 2026-10-18 (closeout PRP:24)
question: Do population measurements taken before a new task predict adaptation cost and interference?
prediction_before_data: "independent retention measurements predict behaviour in larger or rearranged environments"
  (SPEC:43; author: owner)
result: 414 complete; final parity-response accuracy 0.500000 in all 405 adaptation curves against majority 0.500000 and
  history observer 1.000000; scratch also at chance; 81 untouched prediction rows have identical adaptation error
  (RESULTS_AND_IDEAS.md:1161-1168)
status: failed
instrument_known_answer: not applicable (constant outcome, so the predictor cannot discriminate)
in_version_B: no
destination: closed: uninformative
reason: every curve at chance, scratch included; no variance to predict.
sources: LED 3.13; RESULTS_AND_IDEAS.md:1161-1176; PROT/X5.yaml

=== BRANCH M27 ===
title: Torus anchoring, version 1
dates: 2026-10-18 to 2026-10-18 (archive torus_anchoring_20261018_9c46e0e5ff20, LED 3.15)
question: Does a preconfigured toroidal state space change how a sequential predictive learner's spatial code develops,
  anchors and remaps from an open arena to a ring, sham-cut ring or cut ring?
prediction_before_data: "P1_rigid_remapping: Torus arms keep the anchoring scale within 0.9 to 1.1 and anisotropy below
  0.1 from end of source to end of target" (PROT/torus_anchoring_A10G.yaml:64; amended 2026-10-18 "before any real
  data", line 58; registered design); P2-P6 at lines 65-69
result: 156 of 156 jobs ran; no torus anchored: residual 0.278 cycles against 0.289 for random phases; single-view
  entropy 0.34 bits; unit-shuffle loop null put every arena at minimum rank (PROT/torus_anchoring_v2_A10G.yaml:11, 63)
status: failed
instrument_known_answer: failed (unit-shuffle loop null; geodesic null separated sham from cut only at sigma 4, 0.585
  against 0.135; torus_anchoring.py passed 10 planted tests, commit 0919c578)
in_version_B: no
destination: later paper
reason: torus anchoring; views fixed position so the prior was unused; also invalidated by M29.
sources: LED 3.14 (line 1168); PROT/torus_anchoring_A10G.yaml:57-69; PROT/torus_anchoring_v2_A10G.yaml:11, 63

=== BRANCH M28 ===
title: Torus anchoring, version 2 (hidden views, object-free arena)
dates: 2026-10-18 to not recorded (protocol commit 24422da2; rerun safeguards commit 7654e3a0 on 2026-10-19 after a
  full-disk failure)
question: Does the torus anchor when views are masked and path integration is needed?
prediction_before_data: "P7_anchoring: In at least one masked or object-free condition, the torus anchoring residual at
  the end of source training is below 0.1 cycles in 4 or more of 6 seeds. Refuted if fewer."
  (PROT/torus_anchoring_v2_A10G.yaml:72; registered design); P8 and P1-P6 at lines 73-79
result: not recorded; 360 jobs planned; no outcome in this checkout or in cpu-angad ~/symm/results/map_dynamics
  (LED 3.15)
status: not run (outcome not recorded)
instrument_known_answer: passed (smooth-field nulls calibrated at sigma 4 before network data, v2:63)
in_version_B: no
destination: closed: uninformative
reason: no recorded outcome, and the code defect M29 withheld future movement in every job.
sources: LED 3.15 (line 1189); PROT/torus_anchoring_v2_A10G.yaml

=== BRANCH M29 ===
title: Code defect: future movement never passed to the prior predictor
dates: 2026-10-19 to 2026-10-19 (PROT/fidelity_v4_L4.yaml, commit ec48f378)
question: Did the torus v1 and v2 nulls come from the withheld-future objective?
prediction_before_data: not applicable
result: run_job never passed `future`, so every v1 and v2 job trained with withheld future movement; exact observers say
  history removes 2% of the error when withheld and 92% when given (PROT/fidelity_v4_L4.yaml:9-12)
status: void (infrastructure failure that invalidated M27 and M28)
instrument_known_answer: not applicable
in_version_B: no
destination: closed: uninformative
reason: an infrastructure fault; recorded because it invalidated two experiments.
sources: LED 3.16 (line 1200); PROT/fidelity_v4_L4.yaml:9-12

=== BRANCH M30 ===
title: Map-fidelity pilot, version 4
dates: 2026-10-19 to 2026-10-19 (commit ec48f378)
question: Does the pinned reimplementation of the Levenstein et al. 2024 predictive RNN build position information beyond
  the current view when the rollout receives future movement, and how much does a frozen random cell supply?
prediction_before_data: "F2_objective: Under given, full training, none:open and card:open reach E_network below
  E_current by more than the across-seed SD of E_network. Under withheld they do not." (PROT/fidelity_v4_L4.yaml:86-87;
  registered design); F1, F3, F4 at lines 84-91
result: 24 of 24 jobs, 40 epochs (240 Adam steps); every network above the current-view bound, 0.0200 (spread 0.0006)
  against 0.00496, 3 seeds, loss still falling 5e-4 per epoch (PROT/fidelity_v4b_L4.yaml:142)
status: failed (undertrained; F2 failed; F1 and F3 unreadable)
instrument_known_answer: not applicable (exact observer bounds)
in_version_B: no
destination: closed: uninformative
reason: superseded by M31 with longer training.
sources: LED 3.17 (line 1215); PROT/fidelity_v4_L4.yaml; PROT/fidelity_v4b_L4.yaml:142-144

=== BRANCH M31 ===
title: Map-fidelity pilot, version 4b (converged; position up to room rotations)
dates: 2026-10-19 to 2026-10-19 (commit 37db7fb4; archive fidelity_v4b_20261019_76417f34b1ac)
question: With training to convergence, does the predictive RNN use history beyond the current view, and does a random
  recurrent cell with a trained readout supply that use?
prediction_before_data: "F3_echo: The residual E_network - E_history under full training is below the echo residual by
  more than the across-seed SD in none:open and card:open. If not, the random cell supplies the history use and
  training adds nothing measurable." (PROT/fidelity_v4b_L4.yaml:118-119; registered design); F5 darkness at line
  123
result: held-out E_network 0.00079 (none, open) against E_current 0.00496 and E_history 0.00033; card 0.00118 against
  0.00458; s1 0.00143 against 0.00068; readout-only echo 0.027 (PROT/map_emergence_v4_L4.yaml:211-216). Post hoc, one
  seed (201): MLP decoder within 1 cell 0.255; near a rotated image 0.659 against null 0.056; mirror 0.046 against
  0.070 (map_emergence_v4_L4.yaml:217-218). F4 met: a four-frame window closes 0.91 of the gap in s1
  (map_emergence_v4_L4.yaml:25), so the usefulness measure cannot separate a map from a short memory.
status: supported (history use beyond current view; echo null below); position-up-to-rotation is post hoc, n = 1 seed
instrument_known_answer: passed (exact observer bounds; echo null as untrained-cell control)
in_version_B: no
destination: supplement
reason: second-codebase case of R1 (rotated-image position code) and R2 (a random cell does not give the history use);
  post hoc on one seed until replicated.
sources: LED 3.18 (line 1233); PROT/fidelity_v4b_L4.yaml:112-144; PROT/map_emergence_v4_L4.yaml:211-218

=== BRANCH M32 ===
title: Map-emergence study, version 4 (position against the long-memory requirement R)
dates: 2026-10-19 to not recorded (authorised by the owner on 2026-10-19, PROT/map_emergence_v4_L4.yaml:3; commit
  6aec48ae)
question: Does position information beyond the current view emerge in proportion to the long-memory requirement R of
  the environment?
prediction_before_data: "P1_requirement: 'Across the 6 environments ordered by R, G (full training, heading given)
  increases: Jonckheere-Terpstra test, seeds as replicates, one-sided p < 0.05. Refuted otherwise.'" and "P6_symmetry:
  'Declared from v4b seed 201, tested on seeds 301-303. ... in none, the rotated-image fraction exceeds 3 times its
  null'" (PROT/map_emergence_v4_L4.yaml:172, 184; registered design). Version 3 never ran (superseded, line 8)
result: not recorded; 54 jobs authorised; no outcome in this checkout or in cpu-angad ~/symm/results/map_dynamics (LED
  3.19); R per condition fixed before training: s1-m00 0.00022 to none-m50 0.00398 (line 20)
status: not run (outcome not recorded)
instrument_known_answer: not run
in_version_B: no
destination: closed: uninformative
reason: no result found; P6 would be a pre-declared R1 replication if an archive exists.
sources: LED 3.19 (line 1268); PROT/map_emergence_v4_L4.yaml; PROT/map_emergence_v3_A10G.yaml

=== BRANCH M33 ===
title: Phase 0 path artefact (policy paths change the retention measures)
dates: 2026-10-12 to 2026-10-12 (project7_retention/reports/phase0.md:1)
question: What do the path distributions alone, with networks unchanged, do to the room-retention measures?
prediction_before_data: not recorded (declared_predictions.md, written 2026-10-12, covers Phases 1-3 only)
result: paired policy-minus-probe half-life, median of 8 translation networks: wall-following +8.92 (7.03 to 10.63),
  home base -2.08 (-4.42 to -1.04), alternation T = 10 to 60 -0.05 to -0.87; probe median 14.90 steps, SD 0.76; at
  T = 5 the half-life is infinite in 8 of 8; room decoding rises by 0.43 against probe 0.509 (phase0.md:34-42)
status: supported (measurement)
instrument_known_answer: passed (regression gate: policy generator reproduces the training paths exactly for 5 seeds,
  phase0.md:23)
in_version_B: no
destination: supplement
reason: methods rule for R5.b and R4 retention: compare networks and rats on identical paths.
sources: LED 4.1-4.2 (lines 1304-1345); project7_retention/reports/phase0.md:1-60; cpu-angad
  ~/symm/results/project7/phase0/

=== BRANCH M34 ===
title: Phase 0 visit length and knowable room steps
dates: 2026-10-12 to 2026-10-12 (phase0.md:1)
question: How long are room visits under the paper's random walk, and what fraction of room steps is knowable?
prediction_before_data: not recorded
result: 500 paths of 20,000 steps give 18,435 complete visits; mean 416, median 276, 10th-90th percentile 18 to 999;
  3,292 of 4,384 in-path visits cut by the path end; 19.4% of 302,376 room steps knowable against the paper's 20.6%
  from a different sample (phase0.md:68-75)
status: descriptive
instrument_known_answer: not applicable
in_version_B: unsure (version B gives the knowable-room logic at main.tex:154 and supplementary.tex:426; 19.4 and 20.6
  not found)
destination: supplement
reason: sets the denominator for the room-loss result kept inside R4 and R5.
sources: LED 4.3 (line 1346); project7_retention/reports/phase0.md:68-75

=== BRANCH M35 ===
title: Phase 0 larger rooms
dates: 2026-10-12 to 2026-10-12 (phase0.md:1)
question: Does the room half-life change with room side when the side-6 networks are read in larger rooms?
prediction_before_data: not recorded
result: junction half-life 14.90, 15.09, 14.96, 14.39 at sides 6, 9, 12, 18; map quality 0.998 to 0.801; prediction loss
  rises 57-fold to 111-fold over side 6 (phase0.md:91-98)
status: void (out-of-distribution networks; the declared rule makes sides 9-18 a hint only)
instrument_known_answer: not applicable
in_version_B: no
destination: closed: uninformative
reason: prediction loss collapses outside the training room.
sources: LED 4.4 (line 1357); project7_retention/reports/phase0.md:91-98

=== BRANCH M36 ===
title: project7 retention Phases 1-3 (what sets the retention time of room identity)
dates: 2026-10-12 to 2026-10-12 (declared_predictions.md:3; on hold the same day, phase0.md status)
question: What sets the retention time of room identity (event probability, loss weight, policy family)?
prediction_before_data: "A prediction that fails is reported with the same weight as one that passes."
  (project7_retention/reports/declared_predictions.md:3-5; registered design; per-knob predictions follow in that file)
result: not run; "On 2026-10-12 the user moved the direction toward the closed loop between policy and map, and toward
  replay under internal and external state. Phases 1 to 3 of the retention plan are on hold." (phase0.md status)
status: not run
instrument_known_answer: not run
in_version_B: no
destination: closed: uninformative
reason: never run; the questions passed to the economics-of-maps spec (ledger 17 onward).
sources: project7_retention/reports/declared_predictions.md; project7_retention/reports/phase0.md

=== BRANCH E01 ===
title: World interface and exact oracle (POMDP ideal observer, information sheets)
dates: 2026-11-17 to 2026-11-19 (ledger 17 line 1832; ledger 19 line 1975; ledger 20)
question: Can an exact ideal observer give the bound, predictive value, delay and precision of every hidden variable in every world before any training?
prediction_before_data: "at contrast 0 the first k with nonzero value of `side` is max(1, min(stub - 5, link - 6))" (EXPERIMENT_LEDGER.md:2033-2034; written 2026-11-18 before the stub-test run; author: agent proposal)
result: Oracle room posterior equals ceiling_exact.run_filter to 1e-12; recounts 301,357 room steps (239,314 before the junction, ceiling 0.4999); brute-force enumeration on 200 random worlds agrees to 2e-15. Stub-test prediction holds in 7 of 7 geometries. Design failures found: room latent has no payoff (value 5e-35), exit cue needs no memory, uniform start cannot match routes (ledger 17, lines 1844-1885; ledger 19, lines 2032-2047).
status: supported (instrument; descriptive tables)
instrument_known_answer: passed (oracle vs run_filter and brute-force enumeration, tests/project7_retention/test_pomdp_model.py, ledger line 1844-1850)
in_version_B: unsure (supplementary.tex:427 uses the 301,357 room-step count and 0.794 share)
destination: supplement
reason: The exact observer is the reference instrument behind R1 (quotient, current-input limit) and must be described in methods.
sources: EXPERIMENT_LEDGER.md sections 17, 19, 20; project7_retention/pomdp/; project7_retention/reports/data/pomdp_quantities.csv; project7_retention/predictions/deciding_run.json

=== BRANCH E02 ===
title: Room value in the contrast worlds (design for a value test in twin rooms)
dates: 2026-11-18 to 2026-11-18 (ledger 18 line 1890)
question: Can translated twin rooms give the room a 5-step predictive value within 10-fold of the position value, at fixed bound and delay?
prediction_before_data: not recorded
result: No side-6 arm reaches a ratio of 10 or less; best side-6 ratio 28.9; the one arm under the bar (s3_c144_m8_b34, 4.83) does not hold the bound fixed (0.9375 against 0.7225); one seed, 500 paths, no interval (ledger 18, lines 1935-1962).
status: failed (design bar)
instrument_known_answer: passed (rows equal section 17 rows and spec hashes, ledger line 1918-1922)
in_version_B: no
destination: closed: uninformative
reason: An oracle-only design null that was superseded by the corrected contrast sweep of ledger 19.
sources: EXPERIMENT_LEDGER.md section 18; project7_retention/reports/data/pomdp_contrast_design.csv

=== BRANCH E03 ===
title: Value and delay sweep construction (corrected contrast, payoff-length, payoff-views, cue-lag, matched routes)
dates: 2026-11-18 to 2026-11-20 (ledger 19-21, 27-28)
question: Can worlds be built that vary predictive value alone or delay alone at a fixed bound, as the value-delay account requires?
prediction_before_data: "R2. Retention follows value, delay and precision. ... Refuted if: at fixed delay and bound, retention does not change with predictive value." (docs/what_a_predictive_map_keeps.md:191-193; revised 2026-11-18; author: owner)
result: Corrected contrast sweep holds the bound at 0.7953 and gives 256-fold V1 (contrast squared); payoff length fails the tenfold bar (4.67-fold geometric, 5.00-fold timed); payoff-views sweep gives 14.528-fold V5; cue-lag sweep holds V5 at the prediction step (1.0887e-4 to 1.1123e-4); contrast 0 changes the bound (0.7354 against 0.7953), so it is not a value-zero control (ledger 19 lines 2049-2140; ledger 20; ledger 23 line 2352-2353).
status: partial (two sweeps pass the design bar, payoff length fails)
instrument_known_answer: passed (oracle, E01)
in_version_B: no
destination: later paper
reason: These worlds serve only the value and delay laws of retention, which ledger 134 moves out.
sources: EXPERIMENT_LEDGER.md sections 19, 20, 21, 27; project7_retention/predictions/deciding_run.json, L4.json; cpu-angad ~/symm/results/project7/sweeps_20261119/TABLES.txt

=== BRANCH E04 ===
title: L3 retention clock of the room (side) on the 8 translated-room networks
dates: 2026-11-18 to 2026-11-20 (ledger 19 lines 2108-2140; ledger 22; ledger 24-26)
question: From which event is the room half-life timed: the last view that separates the twin rooms, or the last belief update?
prediction_before_data: not recorded (the brief records the finding after the fact: "retention is timed from the last view that tells look-alike places apart (half-life about 16 steps; about double if counted from any belief update)", docs/brief_full_paper_20261120.md:97-98, written 2026-11-20 after L3)
result: side half-life 16.68 steps (secondary lag, last separating view) against 32.59 (primary lag, last belief update), median of 8 networks; room on room cells 14.43, equal to the published 14.42; two-clock table row effect 0.634, column effect -0.017; amendment-3 secondary half-life of derived_m4 16.00 [15.15, 16.56] (ledger lines 2108-2128, 2323-2328, 2501-2502).
status: supported (descriptive reproduction; L3 = 8 networks)
instrument_known_answer: passed (published half-life reproduced to within 0.024 steps, ledger line 2129-2130); the readout f failed for small-value targets (f > 1, ledger line 2327-2329)
in_version_B: main.tex:105 (time since the last identifying view; number not checked)
destination: supplement
reason: Defines the clock on which the prediction-only room loss (kept as a result inside R4 and R5) is measured.
sources: EXPERIMENT_LEDGER.md sections 19, 22, 24; project7_retention/reports/L3.md; project7_retention/reports/data/side_retention_per_network.csv; cpu-angad ~/symm/results/project7/L3_20261119/

=== BRANCH E05 ===
title: X0.1 reproduction of the fold paper (R1-R9)
dates: 2026-11-19 to 2026-11-20 (ledger 22 line 2331; ledger 23 lines 2367-2387)
question: Do the published fold-paper results reproduce on newly trained networks with the current code?
prediction_before_data: registered reproduction targets in project7_retention/predictions/X0.1_R1_quotient_law.json ... X0.1_R5_graded_cue.json (written before the runs; author: registered design; no verbatim direction field)
result: Pass R6 half-life 15.10 (logistic) and 14.53 (k-NN) against 14.62 and 14.40 published (n = 8); R7 oracle exact (337.5); R8, R9 pass; R1 15 of 16 (S4 parity 0.9107 against minimum 0.9109, seed spread); R5 15 of 17; R3 replay 15 of 20 entries fail (wake baseline from one path); R2 RA against SCI 2 of 15 pass; R4 2 of 6; 15 GPU jobs, 3 seeds (ledger lines 2331-2343, 2367-2387).
status: partial
instrument_known_answer: failed (PAA cannot separate a 90-degree turn, 0.010 against -0.010, ledger line 2340-2341; replay readouts, see E31)
in_version_B: unsure (version B reports the original values; the reproduction is not cited)
destination: supplement
reason: Reproduction of the R1 fold values on fresh networks is a robustness check for R1.
sources: EXPERIMENT_LEDGER.md sections 22, 23; docs/INVENTORY.md; project7_retention/reproduction/; cpu-angad ~/symm/results/project7/X0.1_20261119/

=== BRANCH E06 ===
title: RA ground truth and the rate-map last-visit defect
dates: 2026-11-20 to 2026-11-20 (ledger 24 lines 2414-2437; ledger 25 lines 2455-2472; ledger 28 lines 2585-2601)
question: Do the published rotational-alignment (RA) and odd-power numbers measure the fold, and are they computed correctly?
prediction_before_data: not recorded
result: legacy compute_ra fails the synthetic cases (0.566 / 0.186 / 0.002); all four RA versions are blind to a C2 fold; isotypic.rate_maps kept the last visit per cell, not the mean (C4-invariant noisy case 0.911 correct against 0.386 on raw states); fix commit c9190071; recomputed manuscript numbers: RA means 0.0237/0.0380/0.1122 -> 0.0905/0.1071/0.2345; "85%" becomes "79%"; no test conclusion changes; eLife main.tex:432 p-value was wrong (ledger lines 2415-2437, 2586-2596).
status: supported (defect found and fixed; corrections approved by the owner, ledger line 2598-2600)
instrument_known_answer: failed (legacy compute_ra and isotypic.rate_maps on raw states, tests/project7_retention/test_metrics_synthetic.py)
in_version_B: unsure (corrections were applied to the bioRxiv-updated supplementary per ledger line 2626-2627; the 79% value was not found by grep)
destination: supplement
reason: Instrument correction behind R1 single-unit and population numbers; must be stated where those numbers appear.
sources: EXPERIMENT_LEDGER.md sections 24, 25, 28; cpu-angad ~/symm/results/project7/rate_maps_fix_20261120/numbers_new_fixed.json; X0.1_20261119/r2_ra_factors/r2_ra_factors.csv

=== BRANCH E07 ===
title: L4 value test (A1): does retention of a derived distinction rise with its predictive value at fixed bound and delay?
dates: 2026-11-19 to 2026-11-23 (L4.json written 2026-11-19T12:16Z, ledger 21; verdicts ledger 38 lines 3396-3400, 4520-4527, 4573-4577)
question: At fixed bound and delay, does retention (drho4) rise with the 5-step predictive value V5 across the payoff and contrast sweeps?
prediction_before_data: "The gap shrinks with value and precision, and grows with delay." (docs/what_a_predictive_map_keeps.md:191; revised 2026-11-18; author: owner) and "Headline: a predictive map is a quotient of the world by what the animal cannot tell apart, made coarser by what it cannot afford to learn." (docs/brief_full_paper_20261120.md:39-40; 2026-11-20; author: owner); rule "rise: the 95% Wald interval of the fixed slope lies above 0 AND the per-seed OLS slope is above 0 in at least 4 of 5 seeds" (project7_retention/predictions/L4.json:1261; written 2026-11-19; author: registered design)
result: Payoff A1, original seeds: -0.030 [-0.107, 0.047], 2 of 5 slopes positive, n = 25 (ledger 3396-3399); cohort payoff 0.041 [-0.048, 0.130], p 0.184 (ledger 4521). Contrast A1 rise 0.767 [0.429, 1.104] original and p 8.0e-6 cohort, but it rests on one level: rho at lag 4 c5 -0.119 ... c80 -0.047, c144 0.958; without c144 inconclusive 0.048 [-0.018, 0.115] (ledger 4573, 4577-4578). Holm value claim false on both seed sets (ledger 4521, 4573). Contrast pilot seed 25 provisional 0.478 (ledger line 2319-2321).
status: failed (value claim false on both seed sets; contrast effect rests on c144, a registered salience confound)
instrument_known_answer: failed (split-time instrument false-split rate 8 of 50 at zero planted signal, ledger line 4178; the A1 code passed two columns named drho4, fixed and reproduced, ledger line 3396-3399, 3580)
in_version_B: no
destination: later paper
reason: Value and delay laws of retention are moved out by ledger 134; the registered failure should be reported there as a null.
sources: EXPERIMENT_LEDGER.md sections 21-28, 34, 36-38; project7_retention/predictions/L4.json and L4_amendment1-8.json; cpu-angad ~/symm/results/project7/L4_scoring_seeds20-24/L4_full/analysis.json, cohortA_fig3/L4/analysis.json

=== BRANCH E08 ===
title: L4 and L4x split order and delay (A5 cue-lag, payoff, L4x six lags, L5 pooled section 8)
dates: 2026-11-19 to 2026-11-23 (L4.json 2026-11-19; L4x.json 2026-11-20T18:08:52Z; verdicts ledger 38 lines 3401-3408, 3569-3573, 4177-4178, 4522, 4579)
question: Does a distinction split earlier in training when its value is larger or its cue-to-payoff lag shorter?
prediction_before_data: "R3. Development follows the same quantities. Over training, hidden variables split from merged codes in an order set by the same quantities: high value, short delay and high precision first." (docs/what_a_predictive_map_keeps.md:195; revised 2026-11-18; author: owner); "split time and half-life rise with L; drho4 (rho at lag 4 minus the value-zero control's) falls with L" (project7_retention/predictions/L4x.json:15; 2026-11-20T18:08:52Z; author: registered design)
result: A5 cue-lag no match (mean tau 0.230, p 0.165, 3 of 15 network-world pairs split); A5 payoff no match (-0.209, p 0.872); L4x no match (tau -0.024, p 0.569; cohort 0.300, p 0.031, 3 of 5 seeds, bar 4); L5 pooled match on originals (tau 0.315, p 0.0023, 4 of 5) and no match on cohort (3 of 4 seeds, bar 4 of 4); most distinctions never split (lag-4 retention 0.0 to 0.29) (ledger 3401-3408, 3569-3573, 4177-4178, 4522, 4579).
status: failed (cohort does not replicate; split counts equal the instrument's false-split rate)
instrument_known_answer: failed (false-split rate 16% at zero planted signal; L4x splits 5 of 30 = 17%, ledger line 4178)
in_version_B: no
destination: later paper
reason: Delay and development-order laws are out of this paper by ledger 134.
sources: EXPERIMENT_LEDGER.md sections 34, 37, 38; project7_retention/predictions/L4.json, L4x.json, L4x_amendment1.json, L5_combination.json; cpu-angad ~/symm/results/project7/L4_scoring_seeds20-24/, cohortA_fig3/L4x/analysis.json

=== BRANCH E09 ===
title: L4 A4 plateau of the half-life over training
dates: 2026-11-19 to 2026-11-21 (L4.json; verdict ledger 38 line 3405)
question: Has the half-life of each target stopped growing between 32,000 and 320,000 updates?
prediction_before_data: rule "plateaued if the 90% interval lies inside -ln(1.2) to +ln(1.2)" (project7_retention/predictions/L4.json:1276; 2026-11-19; author: registered design); no direction predicted
result: 5 plateaued, 24 inconclusive from censoring (ledger line 3405); both A4 pair rows inconclusive, 50 of 50 censored (ledger line 3583).
status: void (censoring)
instrument_known_answer: not run
in_version_B: no
destination: closed: uninformative
reason: Censoring left the test without information.
sources: EXPERIMENT_LEDGER.md section 38; project7_retention/predictions/L4.json

=== BRANCH E10 ===
title: L4 value pilot (payoff views 64 and 128, positive control)
dates: 2026-11-21 to 2026-11-23 (owner approval ledger line 3509; scored ledger line 4565)
question: Does a payoff value much larger than the L4 range make the distinction split at all?
prediction_before_data: not recorded (registered as exploratory and descriptive, predictions/L4pilot_value.json)
result: Criterion not met: 0 of 2 split at v64 and 0 of 2 at v128 (V5 1.44e-5 and 2.21e-5), 2 seeds per level (ledger line 4565).
status: failed (descriptive pilot)
instrument_known_answer: failed (same split-time instrument as E08)
in_version_B: no
destination: later paper
reason: Positive control for the value law, which moves out.
sources: EXPERIMENT_LEDGER.md section 38; project7_retention/predictions/L4pilot_value.json; cpu-angad L4pilot_value/pilot_value.json

=== BRANCH E11 ===
title: L4d finite data: does over-folding shrink as the training store grows?
dates: 2026-11-19 to 2026-11-30 (L4d.json 2026-11-19T12:18:41Z; trained on instances 61654242 and cohort; on owner hold, ledger 38 line 3415)
question: Does over-folding shrink as the store grows, and does a network forced to keep the room predict fresh paths worse when data are scarce?
prediction_before_data: "T1_over_folding ... prediction: slope below 0 ... T2_gap_small_store: at the 1,000-path store: Delta above 0 ... T3_gap_closes: ... slope below 0" (project7_retention/predictions/L4d.json:377-381; 2026-11-19T12:18:41Z; author: registered design, on owner answer B7, ledger line 2286-2288)
result: Not scored. L4d_amendment2 on owner hold (ledger line 3415); 12 L4d networks were scored by X3 against the hold (ledger line 4894); cohort finals landed (L4d 90, ledger line 4091).
status: not run (trained, scoring held)
instrument_known_answer: not run
in_version_B: no
destination: later paper
reason: The finite-data account is a room-loss mechanism, moved out by ledger 134.
sources: EXPERIMENT_LEDGER.md sections 21, 29, 36, 38; project7_retention/predictions/L4d.json, L4d_amendment1.json; cpu-angad ~/symm/results/project7/L4d_labels_20261120/

=== BRANCH E12 ===
title: L5 minimal theory grid: how value and delay combine in split time
dates: 2026-11-19 to 2026-11-21 (ledger 21 line 2277; ledger 27 lines 2539-2548; ledger 28; ledger 34 lines 3090-3099)
question: In a per-mode linear model, do value and delay combine as a shift, log T = f(log V - h(lag))?
prediction_before_data: "split time T follows log T = f(log V - h(lag)) with f decreasing and h rising with lag" (project7_retention/predictions/L5_combination.json:9; 2026-11-20T12:09:33Z; author: registered design)
result: Theory matches simulation within 10% in 227 of 257 finite cells (aligned initial weights) and 34 of 257 (random weights, 43 cells split where the theory says none); at the 0.04 bar the shift form holds in 14 of 16 slices with D >= 1 and 8 of 16 with D = 0 (ledger lines 2539-2548, 3094-3097). On networks the pooled test failed to replicate (E08).
status: partial (theory fits its own aligned simulations; random start and networks do not follow)
instrument_known_answer: passed (simulation against closed form; Wiener solution 253 of 257 within 5%, ledger line 3097-3098)
in_version_B: no
destination: later paper
reason: Theory of the value-delay law, which moves out.
sources: EXPERIMENT_LEDGER.md sections 27, 28, 34; theory/minimal/NOTES.md; paper/sections/06_theory.tex; project7_retention/reports/data/L5_paper_numbers.csv

=== BRANCH E13 ===
title: M5 causal use of the retained room (side) code (figure 2)
dates: 2026-11-20 to 2026-11-23 (L_causal_rooms.json 2026-11-20T12:58:20Z; ledger 30 line 2675; store arm ledger 38 lines 3437-3470; online arm ledger line 4580)
question: Does changing the hidden state along the side subspace change the network's predictions as the ideal observer says, while side-independent predictions stay put?
prediction_before_data: rule "effect present if the 95% t-interval over the 8 networks lies above 0" and "same clock if ... the 95% t-interval of log(causal / decoding) lies inside (-ln 1.5, ln 1.5)" (project7_retention/predictions/L_causal_rooms.json:155, 174; 2026-11-20T12:58:20Z; author: registered design); brief: "Is what is kept used ... project the distinction subspace out at test time, and patch in the other room's code" (docs/brief_full_paper_20261120.md:106-108; author: owner)
result: 8 original networks: 1-D side ablation minus random costs 0.416 [0.351, 0.482] of side's value; patching gives 0.646 [0.608, 0.683] of the ideal change; no-value steps 0.023 (ledger lines 2675-2684). Store arm (decisive, n = 5): ablation 0.375 [0.327, 0.422]; patch 0.596 [0.510, 0.683]; late-lag patch minus decodability 0.378 [0.350, 0.407]; position control FAILED (1.434 [-0.583, 3.452]); "same clock" not confirmed (log ratio 0.337 [0.235, 0.440], upper end above ln 1.5) (ledger 3437-3470). Online arm: ablation 0.378 [0.311, 0.446]; same clock not supported (0.396 [0.373, 0.420]) (ledger 4580).
status: supported (causal use confirmed; same-clock and position-control clauses failed)
instrument_known_answer: failed (position positive control unreliable, ledger 3449-3464)
in_version_B: unsure (main.tex:93, 448 mention causal tests; numbers not found)
destination: supplement
reason: Shows prediction-only networks use the room while they hold it, which qualifies the room-loss result kept in R4/R5 and the R1.j "uses the past" objection.
sources: EXPERIMENT_LEDGER.md sections 30, 35, 38; project7_retention/predictions/L_causal_rooms.json, cohortA_fig2.json; project7_retention/reports/M5.md, reports/data/M5_paper_numbers.csv; cpu-angad causal_rooms_20261120/causal_summary.json, causal_cohortA_store_20261121/cohortA_fig2_store_verdicts.json

=== BRANCH E14 ===
title: M1 backpropagation window and the room half-life
dates: 2026-11-20 to 2026-11-24 (M1.json 2026-11-20T13:09:26Z; bug fix ledger 31 lines 2788-2791; scored ledger 40 workstream M line 4752)
question: Does the room half-life rise with the truncated-BPTT window, while immediate distinctions do not change?
prediction_before_data: "retention of the delayed distinction (last_room in the cue-lag worlds; side in the translated rooms) rises with the backpropagation window; distinctions that pay at once do not change" (project7_retention/predictions/M1.json:111; 2026-11-20; author: registered design); brief: "Retention of delayed distinctions rises with the window; immediate ones do not change." (docs/brief_full_paper_20261120.md:100; author: owner)
result: Decoder half-life 15.7 to 16.2 steps in all six arms (window 50, 100, 200, full; path 200, 400, 800), n = 5 per arm; twin-swap ratio 0.894 to 0.907; step 0 0.000; cue-lag L8 failed (n = 3), L32 not testable (ledger line 4752). Confound found before launch: 400/800-step arms trained at 1.414x and 2.0x learning rate, fixed (ledger line 2723-2725, 2788-2791).
status: failed
instrument_known_answer: passed (decoder half-life reproduces 14-17 steps across code bases, ledger line 4757)
in_version_B: no
destination: later paper
reason: A room-loss mechanism test (moved out by ledger 134); the null is informative there.
sources: EXPERIMENT_LEDGER.md sections 30, 31, 40; project7_retention/predictions/M1.json; cpu-angad ~/symm/results/project7/coverage_20261124/M/per_network_final3.csv

=== BRANCH E15 ===
title: M3 auxiliary payoff signal
dates: 2026-11-20 to 2026-11-24 (M3.json 2026-11-20T13:09:26Z; scored ledger line 4755)
question: Does a small auxiliary loss that predicts the delayed payoff raise retention (a learning problem, not capacity)?
prediction_before_data: "retention of last_room rises with the auxiliary weight: the delay is a learning problem, not a capacity limit" (project7_retention/predictions/M3.json:80; 2026-11-20; author: registered design)
result: Cue-lag L8, n = 3: 0.164 at weight 0 and 1.005 at weights 0.01, 0.1, 1; L32 -0.033 against 0.976 to 0.990; "nearly by construction, because the head is trained on the decoded label" (ledger line 4755).
status: supported (by the frozen rule at L8; uninformative by construction)
instrument_known_answer: not run
in_version_B: no
destination: later paper
reason: A room-loss and delay mechanism arm; result is close to built in.
sources: EXPERIMENT_LEDGER.md section 40; project7_retention/predictions/M3.json

=== BRANCH E16 ===
title: M7 capacity: report-trained against prediction-only networks at 250, 500, 1,000 units
dates: 2026-11-20 to 2026-11-25 (M7.json 2026-11-20T13:09:26Z; ledger 30 line 2661; scored ledger 40 line 4753; pose atlas ledger 68)
question: Does capacity close the gap between report-trained and prediction-only networks in holding the room?
prediction_before_data: "report training keeps the distinction at every size, prediction-only networks fold it at every size: the gap is not closed by capacity" (project7_retention/predictions/M7.json:135; 2026-11-20; author: registered design)
result: Registered measure at ceiling, prediction "FAILED on the registered kind of measure"; prediction-only half-life 13.7, 15.9, 17.1 steps (250, 500, 1,000 units); report-trained twin-swap effect lower: -0.194 [-0.243, -0.144], -0.198, -0.094; contrast c144 prediction-only 0.380 (500) and 0.982 (1,000) (ledger line 4753-4754). The M7 networks supply the R4 pose atlas (one translation explains 96.4% to 98.1% of displacement energy, ledger 68, fork G).
status: failed (registered measure); networks reused as R4 evidence
instrument_known_answer: passed (pose atlas planted translation, rotation, merger checks, ledger 68 per R1_R5_program R4)
in_version_B: no
destination: main R4
reason: The M7 networks are the report-against-prediction contrast on which R4's rigid-translation geometry rests.
sources: EXPERIMENT_LEDGER.md sections 30, 40, 68; project7_retention/predictions/M7.json; project7_retention/reports/data/pose_atlas.csv

=== BRANCH E17 ===
title: M6 matched information across senses (routes to the room at equal certainty)
dates: 2026-11-19 to 2026-11-21 (M6.json 2026-11-20T13:28:43Z; oracle routes ledger 19 lines 2088-2101; acceptance ledger 31 line 2809-2811)
question: Does retention of side follow each route's ideal-observer delay rather than the sense that carries it, at matched certainty?
prediction_before_data: "Retention of `side` at the first payoff after a room exit is higher for the short-delay routes (texture, secondary delay 1.0 step; odour, 2.0) than for the long-delay routes (doorway cue, 138.5; path integration, 147.0), at equal exit bounds" (project7_retention/predictions/M6.json:6; 2026-11-20; author: registered design)
result: Oracle acceptance met (route bounds 0.8954 to 0.8977, each 0.5000 with its channel off, 137 exits). Networks trained; the registered network test is not scored in the record; an audit found "the M6 distinction absent at the end in 35 of 35" (ledger line 3604-3605).
status: void (registered network outcome not scored; distinction absent at end)
instrument_known_answer: passed (oracle route calibration)
in_version_B: no
destination: later paper
reason: A delay-law test across senses, moved out by ledger 134.
sources: EXPERIMENT_LEDGER.md sections 19, 31, 38; project7_retention/predictions/M6.json; project7_retention/reports/data/pomdp_matched_routes.csv

=== BRANCH E18 ===
title: Y1 harmonic head direction: the quotient G_arena intersect G_hd (figure 1)
dates: 2026-11-20 to 2026-11-23 (Y1.json 2026-11-20T13:35:55Z; originals ledger 33 lines 3086-3096; cohort ledger 38 lines 4566-4569, 4576)
question: Does a predictive network fold exactly the rotations that both the arena and the head-direction input leave invariant, and does training remove merges that the heading forbids?
prediction_before_data: "Prediction: quotient by 360/n intersected with the arena's symmetry." (docs/brief_full_paper_20261120.md:55; 2026-11-20; author: owner); "In every condition the network folds exactly the rotations of G_q = G_arena ∩ G_hd: fold mass F_q >= 0.5 where |G_q| > 1 and off-quotient mass <= 0.1 everywhere." (project7_retention/predictions/Y1.json:18; 2026-11-20T13:35:55Z; author: registered design)
result: Originals: registered rule 81 of 86 networks pass; decisive cells, change in forbidden-merge index hexC2_harmonic3 -0.582 [-0.628, -0.536], hexC3_harmonic2 -0.363 [-0.455, -0.272], n = 5; forbidden minus required -0.438 [-0.502, -0.374], n = 20 (ledger 3086-3096). Cohort (175 Y1): O1-O4, O8 pass; O5 fails 14 of 15 conditions (hexC2_harmonic1 excess over sham 0.0044 [-0.0013, 0.0102]); Figure 1 FAILS its registered overall falsifier; specificity against the sham depends on the scale (8 of 15 against 7 of 15) (ledger 4566-4569, 4576).
status: partial (quotient structure holds; the registered overall falsifier fails on the cohort; specific removal of forbidden merges not established)
instrument_known_answer: passed (theory check 51 of 51 worlds, E21); O2 cannot exclude a general decoding gain (ledger line 4569)
in_version_B: no
destination: main R1
reason: The direct test that the trained code is the quotient by what the inputs cannot distinguish, with the failed falsifier reported.
sources: EXPERIMENT_LEDGER.md sections 31, 33, 36, 38; project7_retention/predictions/Y1.json, cohortA_fig1.json; project7_retention/reports/data/part1_fig1_*.csv; cpu-angad part1_cohortA_20261121/outcomes_cohortA.json

=== BRANCH E19 ===
title: The fold at initialisation (step-0 Y1 baseline, rooms and X0.1 fold index)
dates: 2026-11-20 to 2026-11-21 (ledger 31 lines 2845-2851, 2903-2905, 2941-2943; ledger 33 lines 3092-3095)
question: Is the fold already present in the untrained network, so that training is read against step 0?
prediction_before_data: "maps start as the quotient of what the senses deliver (identical inputs give identical states, so look-alike places are merged before any training)" (docs/brief_full_paper_20261120.md:183-184; 2026-11-20 evening; author: owner)
result: Step-0 off-quotient mass median 0.62 (C2, n = 3), 0.70 (C3, n = 2); F_q about 1 at step 0 where the quotient equals the arena group (0.97-1.06); rooms fold index 0.63 at initialisation rising to 0.91; X0.1 k = 1 s2 full 0.67 to 0.32; identical-input places merged exactly (required index 0.97-1.04) and heading-distinguished places partly (0.02-0.62) (ledger 2845-2851, 2903-2905, 2941-2943, 3092-3095). Owner's statement corrected: "The untrained map is not exactly the quotient" (docs/brief_full_paper_20261120.md:187).
status: supported (partly: identical-input merges exact at step 0; heading-distinguished merges partial)
instrument_known_answer: passed (forbidden-merge index read against step 0 and sham, ledger 33)
in_version_B: no
destination: main R2
reason: Direct evidence that the geometry is present at step 0 and that training refines it.
sources: EXPERIMENT_LEDGER.md sections 31, 33; paper/sections/02_fold_zero_point.tex; cpu-angad ~/symm/results/project7/part1_20261120/networks/Y1_0.jsonl

=== BRANCH E20 ===
title: Y2 invariance against equivariance (mirror twins, half-turn twins)
dates: 2026-11-20 to 2026-11-23 (Y2.json 2026-11-20T13:35:55Z; ledger 36 lines 3250-3257; cohort ledger 4570)
question: Are mirror-twin codes related by one fixed linear (reflection) map, and half-turn twin codes identical?
prediction_before_data: "Mirror twins (mirror arena; reflection pairs of the rectangle): equivariant codes, fitted partner map R^2 >= identity R^2 + 0.2 and at least one eigenvalue within 0.25 of -1. Half-turn twins (arena s2; rectangle): invariant codes" (project7_retention/predictions/Y2.json:18; 2026-11-20T13:35:55Z; author: registered design)
result: O8 passes in all 4 cells (5 of 5 each) at the final checkpoint and also at step 0; mirror-twin R^2 0.84 -> 0.98 (mirror arena), 0.88 -> 0.99 (rectangle); half-turn identity R^2 0.78 -> 0.99 and 0.82 -> 0.99; partner map R2 0.979 and 0.989 against identity 0.504 and 0.433 (ledger 3250-3257, 4541); cohort 5 of 5 in all four cells, rule holds before training in three cells (ledger 4570, 4578).
status: supported (kind of symmetry; present at step 0, sharpened by training)
instrument_known_answer: passed (rejects a planted equivariant code, ledger line 4570)
in_version_B: no
destination: supplement
reason: Extends R1 from invariance to equivariance and supports R2 (present at step 0); secondary to the main quotient test.
sources: EXPERIMENT_LEDGER.md sections 36, 38; project7_retention/predictions/Y2.json; project7_retention/reports/data/part1_fig1_y2.csv

=== BRANCH E21 ===
title: Symmetry theory: harmonic quotient and rate-distortion boundary (theory/symmetry)
dates: 2026-11-20 to 2026-11-20 (ledger 31 lines 2774-2786)
question: Does the derived head-direction harmonic quotient match the oracle, and where does a soft symmetry switch from merged to separate?
prediction_before_data: "head-direction harmonics (cos n theta, sin n theta) give the exact quotient by 360/n rotation intersected with the arena's symmetry (derive in theory/symmetry/)" (docs/brief_full_paper_20261120.md:46-48; 2026-11-20; author: owner)
result: Harmonic quotient matches the oracle in 51 of 51 worlds (0 wrong splits, 0 extra merges, n = 10,200 steps each); rate-distortion value equals the oracle to 6.5e-19; annealing within 0.17-0.22% on 12 worlds; mirror twins never predictively equivalent (0 of 648) and exact left-right flips (648 of 648) (ledger 2774-2783).
status: supported (theory checks; "tests the derivation, not a learner", ledger line 2777)
instrument_known_answer: passed (oracle comparison)
in_version_B: no
destination: supplement
reason: Exact reference for R1; the quotient is prior work (lemma), so it belongs in methods.
sources: EXPERIMENT_LEDGER.md section 31; theory/symmetry/NOTES.md; cpu-angad ~/symm/results/project7/part1_20261120/

=== BRANCH E22 ===
title: Y5b symmetry broken by movement alone (rodent home corner)
dates: 2026-11-20 to 2026-11-23 (Y5b registered with rodent_home_corner, ledger 31 line 2881-2882; measures ledger line 4572)
question: Does a home base fixed in one corner break the quarter-turn fold under an uninformative heading?
prediction_before_data: "Under an uninformative heading the quarter-turn fold is present with the random walk and with the default rodent policy ... F_q >= 0.5. With the home fixed in one corner (rodent_h..." (project7_retention/predictions/Y5b.json:18; 2026-11-20; author: registered design)
result: F_q threshold holds at final and at step 0 in 5 of 5: random walk 0.972, rodent 0.978, corner 0.106; training raises corner F_q by 0.049, "so no learned loss of the fold"; no frozen verdict code (ledger line 4572).
status: supported (measures only; no verdict code)
instrument_known_answer: passed (twin leak test 200 of 200 by design for the corner home, ledger line 2890-2891)
in_version_B: no
destination: supplement
reason: Policy as a symmetry breaker extends R1 (what the input stream cannot distinguish includes the policy); present at step 0 (R2).
sources: EXPERIMENT_LEDGER.md sections 31, 38; project7_retention/predictions/Y5b.json

=== BRANCH E23 ===
title: Y4 approximate symmetry, Y6 symmetry in time, Y7 unfolding after a break
dates: 2026-11-20 to 2026-11-23 (brief lines 67-73; measures ledger line 4572)
question: Where does a graded cue switch the map from merged to separate, does a track run both ways fold in time, and how fast does a map unfold after a break?
prediction_before_data: brief Y4 "aliasing gap against cue strength with bound and theory curve" (docs/brief_full_paper_20261120.md:67-68; author: owner; no direction)
result: Y4 boundary undefined (d' at mu 2 negative at L = 16); Y6 linear full heading r_reflected < 0.5 in 1 of 5, not met; Y6 shuttle entries (20 networks) not trained; Y7 never built (needs mid-training world switch); no frozen verdict code (ledger line 4572; ledger 31 line 2785-2786).
status: void
instrument_known_answer: not run
in_version_B: no
destination: closed: uninformative
reason: Not completed and no verdict code.
sources: EXPERIMENT_LEDGER.md sections 31, 38; project7_retention/predictions/Y4.json, Y6.json

=== BRANCH E24 ===
title: Y3 symmetry carried by one sense (figure 4), with Y3b2 matched bound
dates: 2026-11-20 to 2026-11-23 (Y3.json 2026-11-20T14:41:34Z; originals ledger 36 lines 3339-3349; cohort ledger line 4581)
question: Does retention of a symmetry break follow the ideal observer's delay for that break, whatever sense carries it, rather than total information?
prediction_before_data: "Prediction: retention of the break lines up on one curve against the ideal observer's delay, not against total information." (docs/brief_full_paper_20261120.md:64-65; 2026-11-20; author: owner); "Retention of the break falls with the oracle delay of the break, and the worlds of every breaking sense ... lie on one curve of retention against delay" (project7_retention/predictions/Y3.json:6; author: registered design)
result: Originals: both registered E3 predictions fail (sense-term F test p = 0.0422, 13 worlds; delay residual variance 0.001496 against bound 0.001455); wall delays exceed odour delays yet wall worlds gain more (ledger 3339-3349). Cohort: registered falsifying outcome MET at matched bound (Y3b2 slope 0.0027 [-0.0223, 0.0276]); E1 pooled slope -0.018 [-0.031, -0.005] confirmed; untrained slopes -0.049 and -0.062, so the measure reads input-visible codes (ledger line 4581). Senses confound: bound and delay move together (ledger 31 lines 2809-2817).
status: failed
instrument_known_answer: failed (decoder q reads input-visible codes; 16 of 17 worlds a current-input readout is at least as strong, ledger line 4250)
in_version_B: no
destination: later paper
reason: A delay-law test across senses, moved out by ledger 134; the failure should be reported there.
sources: EXPERIMENT_LEDGER.md sections 31, 32, 35, 38; project7_retention/predictions/Y3.json, Y3b2.json, cohortA_fig4.json; cpu-angad senses_fig4_cohortA_20261121/figure4_stats.json

=== BRANCH E25 ===
title: Y3b matched-bound arm (first version)
dates: 2026-11-20 to 2026-11-21 (Y3b.json 2026-11-20T15:00:10Z; held ledger 32 lines 3031-3036; never trains ledger line 3116)
question: At one matched bound across senses, does retention order as floor > odour > wall > vision by delay?
prediction_before_data: registered order "floor > odour > wall > vision" (EXPERIMENT_LEDGER.md:2841-2842, Y3b.json; 2026-11-20; author: registered design)
result: Y3b matched the bound on the mean over all steps but not at the scored payoff onsets (0.28 floor against 0.44 odour, wall and 0.555 vision patch); both ensembles deferred before starting; no network trained (ledger 3031-3036, 3116).
status: void
instrument_known_answer: failed (bound calibration at payoff onsets)
in_version_B: no
destination: closed: uninformative
reason: Design failed calibration and never trained; superseded by Y3b2 (E24).
sources: EXPERIMENT_LEDGER.md sections 31, 32, 35; project7_retention/predictions/Y3b.json

=== BRANCH E26 ===
title: S2 cue lag within vision, touch and odour
dates: 2026-11-20 to 2026-11-23 (S2.json 2026-11-20T14:41:34Z; decomposition ledger line 4585)
question: Within each sense, does retention fall with the cue-to-payoff lag, and do the senses share one curve?
prediction_before_data: "Within vision, touch and odour, retention of last_room at the prediction step falls from L = 8 to 32; the three senses lie on the Y3 pooled curve at their oracle delays." (project7_retention/predictions/S2.json:6; 2026-11-20; author: registered design)
result: Post hoc: trained q lies between -0.011 and 0.030 at every delay 7.0 to 32.1 (near chance in all nine S2 worlds); untrained q 0.007 to 0.346, falling with delay; the positive dq slope +0.122 [0.088, 0.156] is the fall of step-0 decodability; "no registered S2 statistic exists" (ledger line 4585). Trained q below untrained at L = 8 (-0.21 to -0.39, ledger line 3557).
status: void (no registered statistic; trained networks at chance)
instrument_known_answer: failed (decoder reads input-visible codes, ledger line 4585)
in_version_B: no
destination: closed: uninformative
reason: The instrument reads current-input decodability and the registered statistic was never defined.
sources: EXPERIMENT_LEDGER.md sections 29, 38; project7_retention/predictions/S2.json; cpu-angad senses_fig4_cohortA_20261121/figure4_table.csv

=== BRANCH E27 ===
title: G3 predictive distance against spatial and transition baselines on 230 existing networks
dates: 2026-11-20 to 2026-11-20 (G3_predictive_distance.json 2026-11-20T12:58:31Z; verdict ledger 31 lines 2742-2760, 2799-2807; collinearity ledger 32 lines 2979-2990, 3010-3015)
question: Does population geometry follow the oracle's predictive distance between places better than Euclidean, geodesic, view similarity and the SR?
prediction_before_data: "Theory: map geometry follows predictive distance, not physical distance" (docs/brief_full_paper_20261120.md:77; author: owner); "R1. Geometry sets the default metric through prediction ... Refuted if: boundary-vector models beat the predictive distance" (docs/what_a_predictive_map_keeps.md:186-189; author: owner); "R1 predicts 'supported'" (project7_retention/predictions/G3_predictive_distance.json:53; 2026-11-20T12:58:31Z; author: registered design)
result: Registered verdict R1 NOT SUPPORTED: 16 of 27 k >= 1 conditions favour a baseline; median delta -0.179; Wilcoxon p (greater) 0.997; every arena condition favours a baseline (current-view similarity up to 0.93), every room condition favours pred_k5; at k = 5 the arena test could distinguish view from predictive distance (rho 0.588-0.612, VIF 1.53-1.61) and predictive distance lost, so the failure is not an untestable result (ledger 2742-2760, 2979-2990, 3012-3015). Post hoc partial of pred_k5 positive in 230 of 230 networks, no interval.
status: failed
instrument_known_answer: passed (a code built from predictive distance gives rho 1.0000; shuffled |rho| <= 0.0188, ledger line 2745-2747)
in_version_B: no
destination: main R3
reason: Decisive control for R3: view similarity, not predictive distance, carries the open-arena geometry.
sources: EXPERIMENT_LEDGER.md sections 31, 32; project7_retention/predictions/G3_predictive_distance.json; project7_retention/analysis/geometry_g3.py; cpu-angad ~/symm/results/project7/geometry_20261120/g3_verdict.json, g3_collinearity.csv

=== BRANCH E28 ===
title: G3_rooms / figure 5 O1: predictive distance beyond view similarity in rooms of side 6, 12, 24 (G4 rooms)
dates: 2026-11-20 to 2026-11-23 (G3_rooms.json 2026-11-20T17:58:56Z; originals ledger 36 lines 3278-3297, 3313-3318; cohort ledger lines 4542-4543)
question: In rooms where predictive distance and view similarity diverge, does network distance follow predictive distance (k = 5) beyond view, Euclidean, geodesic and SR?
prediction_before_data: "network representational distance follows predictive distance (k = 5) beyond view similarity, Euclidean and geodesic distance and the SR" (project7_retention/predictions/G3_rooms.json:8; 2026-11-20T17:58:56Z; author: registered design); falsified "if ... the interval of the view control lies at or below 0, in any of the three G4 room worlds" (G3_rooms.json:9)
result: O1 FAILED in both seed sets. Originals: side 6 partial 0.318 [0.304, 0.332], view control 0.156 (pass); side 12 view control -0.081 [-0.090, -0.073]; side 24 -0.055 [-0.074, -0.036]; n = 5 per world (ledger 3313-3318). Cohort: view control 0.140, -0.079, -0.072 (ledger 4542-4543). Post hoc on existing rooms (n = 41): partial 0.326 [0.317, 0.334] (ledger 2985-2989).
status: failed
instrument_known_answer: passed (same G3 gates, E27)
in_version_B: no
destination: main R3
reason: Rooms are the one family where predictive distance won post hoc; the registered test shows view similarity wins in larger rooms, a decisive R3 control.
sources: EXPERIMENT_LEDGER.md sections 32, 35, 36, 38; project7_retention/predictions/G3_rooms.json, cohortA_fig5_v3.json; cpu-angad fig5_original_20261121b/fig5_summary.json, cohortA_fig5_20261121/

=== BRANCH E29 ===
title: G1 stretched box and barrier (figure 5 O2, O3)
dates: 2026-11-20 to 2026-11-23 (G1.json 2026-11-20T13:57:44Z; originals ledger 36 line 3319-3321; cohort ledger lines 4544-4545)
question: Do fields elongate along a stretched axis and does a barrier raise the fraction of units with a second field, as in rats?
prediction_before_data: "the main field of a unit elongates along the stretched axis as the box stretches (aspect 1 < 2 < 4); inserting a barrier raises the fraction of units with a second field above the open 18 x 18 box" (project7_retention/predictions/G1.json:201; 2026-11-20; author: registered design)
result: O2 passes: log2 elongation 12x48 minus 12x12 1.687 [1.574, 1.799] (cohort 1.692 [1.616, 1.768]); O3 passes: second-field fraction barrier minus open 0.140 [0.120, 0.161] (cohort 0.154 [0.125, 0.182]); 24x24 -0.166 [-0.222, -0.110], expected near 0; n = 5 per world (ledger 3319-3321, 4544-4545). Step-0 values not reported for O2/O3 in this range.
status: supported
instrument_known_answer: not run (no planted elongation code recorded)
in_version_B: no
destination: supplement
reason: Animal-matched geometry (O'Keefe and Burgess 1996) consistent with input-driven spacing (R3); step 0 still needed before it can carry a claim.
sources: EXPERIMENT_LEDGER.md sections 31, 35, 36, 38; project7_retention/predictions/G1.json; cpu-angad fig5_original_20261121b/, cohortA_fig5_20261121/

=== BRANCH E30 ===
title: G3 on the new G1-G6 worlds and G5 complex layouts, trained against step 0
dates: 2026-11-20 to 2026-11-23 (G5.json 2026-11-20T13:57:44Z; G5_analysis_v1 frozen; scored ledger lines 4551, 4558-4560)
question: Does training move population geometry toward predictive distance, and does predictive distance predict which places a network merges in complex layouts?
prediction_before_data: "which places a network merges is predicted by predictive distance with no geometric term" (project7_retention/predictions/G5.json:652; 2026-11-20T13:57:44Z; author: registered design); brief G5 "the law predicts which places merge with no geometric terms" (docs/brief_full_paper_20261120.md:90; author: owner)
result: G3 originals (6 worlds, 30 networks): partial trained / step 0 annulus 0.128 / 0.219 ... tree 0.209 / 0.414; paired difference negative in 6 of 6 (-0.091 to -0.230); view similarity beats predictive distance in 5 of 6 after training (ledger line 4551). G5 (105 networks): AUC(-d5) minus AUC(-geodesic) trained +0.045 [0.010, 0.079], step 0 +0.137 [0.091, 0.182], trained minus step 0 -0.092, negative in 21 of 21 layouts; geodesic ties favour d5 (ledger 4558-4560).
status: failed (direction holds on average but is larger before training; training lowers the predictive-distance term)
instrument_known_answer: passed (G3 gates, E27); geodesic tie bias not controlled
in_version_B: no
destination: supplement
reason: Shows the step-0 geometry carries more predictive-distance structure than the trained one (R2) and view similarity dominates (R3).
sources: EXPERIMENT_LEDGER.md section 38; project7_retention/predictions/G5.json, G5_analysis_v1.json; cpu-angad geometry_G3_originals_20261123/, g5_auc_20261123/g5_auc_summary.json

=== BRANCH E31 ===
title: G2 Lee et al. shapes, G4 field size against scene correlation, G6 terrain, G7 usefulness of geometry
dates: 2026-11-20 to 2026-11-23 (ledger 31 lines 2763-2770; not scorable ledger line 4552)
question: Do networks match the Lee et al. 2025 CA1 benchmark, does field size follow scene correlation length, does terrain shape fields, and is geometry useful downstream?
prediction_before_data: "field size follows the scene correlation length along the path, not arena size" (project7_retention/predictions/G4.json:322; 2026-11-20; author: registered design); "Refuted if: boundary-vector models beat the predictive distance on the Lee et al. benchmark" (docs/what_a_predictive_map_keeps.md:189; author: owner)
result: G2 not scorable (analysis code and CA1 data missing); G6 ridge networks never trained; G7 analysis only, not run (ledger line 4552). G4 field size is scored later in ledger 43 (VOID in 4 of 6 families; fork G).
status: not run
instrument_known_answer: not run
in_version_B: no
destination: closed: uninformative
reason: Never scored; G2 would be the strongest animal benchmark for R3 and is a gap.
sources: EXPERIMENT_LEDGER.md sections 31, 38; project7_retention/predictions/G2.json, G4.json, G6.json, G7.json

=== BRANCH E32 ===
title: A1 morph track twin (Plitt and Giocomo 2021): Bayesian remapping against the SR
dates: 2026-11-20 to 2026-11-23 (A1.json 2026-11-20T13:49:25Z; A_analysis_1 2026-11-20T18:34:44Z; scored ledger 35 lines 3185-3196; cohort ledger line 4582)
question: Does a prediction-trained network on a morph track remap like a Bayesian observer of its prior (rare against frequent), not like the SR?
prediction_before_data: "Bayesian remapping when the payoff is immediate (Plitt and Giocomo morph track)" (docs/brief_full_paper_20261120.md:148; author: owner); "the normalised similarity fraction (SF) at shared morph 0.25 is lower in rare-trained than in frequent-trained networks, and each network's SF curve is closer to the Bayesian curve of its prior than to the SR curve" (project7_retention/predictions/A1.json:8; author: registered design)
result: Change from initialisation, n = 5: E1 0.069 [0.057, 0.081] confirmed; E2 rare 0.107 [0.089, 0.124], frequent 0.035 [0.022, 0.048] confirmed; cohort same verdicts (ledger 3185-3196, 4582). At initialisation the A1 curve already sits closer to Bayes than to the SR (ledger line 3046-3047); the Bayesian prior contrast is small (RMSE 0.023, ledger line 2708-2709). DANDI 000447 data comparison not done.
status: supported (on change from step 0; small effects)
instrument_known_answer: passed (read against untrained networks, A_analysis_1)
in_version_B: no
destination: later paper
reason: The immediate-payoff regime belongs to the value-delay account of remapping, which moves out.
sources: EXPERIMENT_LEDGER.md sections 30, 33, 35, 38; project7_retention/predictions/A1.json, A_analysis_1.json, cohortA_fig6.json; cpu-angad fig6_20261120/figure_original_A_analysis_1/figure6_stats.json

=== BRANCH E33 ===
title: A2 parallel and radial compartments: repetition, head direction and an identity odour
dates: 2026-11-20 to 2026-11-23 (A2.json 2026-11-20T13:49:26Z; scored ledger 35 lines 3185-3205; cohort ledger line 4582)
question: Is repetition higher in parallel than radial compartments, does uninformative heading raise radial repetition only, and does a predicted identity odour lower parallel repetition?
prediction_before_data: "degrading head direction increases repetition (Harland et al.); a cue that makes compartment identity pay at once should abolish repetition (a proposed animal experiment)" (docs/brief_full_paper_20261120.md:149-151; author: owner); "Repetition is higher in parallel than in radial compartments with full head direction; uninformative head direction raises repetition in the radial compartments and leaves the parallel ones unchanged; an identity odour that the network predicts lowers repetition in the parallel compartments" (project7_retention/predictions/A2.json:9; author: registered design)
result: E3 0.359 [0.290, 0.429] confirmed; E4 0.443 [0.388, 0.498] confirmed; E5 FAILED (0.053 [0.032, 0.074]; equivalence 90% [0.037, 0.069], heading effect present in parallel compartments; rats none, Harland et al. 2017 p = 0.31); E6 not confirmed (-0.028 [-0.076, 0.020], odour did not lower repetition); trained parallel repetition 0.840 against 0.48 in rats (Spiers et al. 2015); n = 5 seeds; cohort same verdicts (E5 0.050 [0.036, 0.063]; E6 -0.007) (ledger 3185-3205, 4582). Oracle: heading cannot tell parallel compartments apart (bound 0.9908), ledger line 2709-2711.
status: partial
instrument_known_answer: passed (repetition rule v2 replaced v1, which counted silent units, ledger line 3048-3050)
in_version_B: unsure (supplementary.tex:1551 has 0.840 in a C4 table, not the A2 value)
destination: main R5
reason: Model-to-rat comparison of repetition by layout and heading, with the heading mismatch (E5) and magnitude mismatch (0.840 against 0.48) that R5 must state.
sources: EXPERIMENT_LEDGER.md sections 30, 33, 35, 38; project7_retention/predictions/A2.json, A_analysis_1.json, cohortA_fig6_amendment1.json; Report/CITATION_PROVENANCE.md (figure 6 animal values); cpu-angad fig6_20261120/

=== BRANCH E34 ===
title: A5 / E7 one axis: oracle delay against the learned split across the animal twins
dates: 2026-11-20 to 2026-11-23 (A5.json; A_analysis_1 E7; A_analysis_2 2026-11-21T09:14:09Z; ledger 35-36, 38)
question: Across twin worlds, does learning split a distinction less where the ideal observer's delay is long?
prediction_before_data: "Our law: repetition depends on delay; the morph result depends on immediacy" (docs/brief_full_paper_20261120.md:148-149; author: owner); "Falsifying outcome: the claim fails if learning splits the distinction no less where the ideal observer's delay is long than where it is immediate (the E7 interval includes zero or lies above it)." (project7_retention/predictions/A_analysis_1.json:76; 2026-11-20T18:34:44Z; author: registered design)
result: E7 rho -0.679 [-0.802, -0.463], permutation p 0.083 over six worlds; at initialisation rho +0.814; confounded with task family; within A2 the odour-identity world (delay 1) split 0.022 against odour-shared (delay 5) 0.050, against the account; with A3 (10 worlds) rho -0.812, p 0.0028, carried by family differences; within A3 rho +0.419, p 0.037 against the prediction (contradicted); cohort rho -0.463 [-0.802, -0.247] (ledger 3193-3205, 3274-3295, 4582).
status: failed (across-family result confounded; within-family contradicted)
instrument_known_answer: passed (read against step 0)
in_version_B: no
destination: later paper
reason: Delay law of remapping, moved out by ledger 134.
sources: EXPERIMENT_LEDGER.md sections 33, 35, 36, 38; project7_retention/predictions/A5.json, A_analysis_1.json, A_analysis_2.json; cpu-angad fig6_20261120/a3_scored/a3_stats.json

=== BRANCH E35 ===
title: A3 cue-delay track twin (Sun et al. 2025)
dates: 2026-11-20 to 2026-11-22 (A3.json 2026-11-20T13:49:26Z; scored ledger 36 lines 3269-3295; curves ledger line 4149)
question: Does trial-type information along the shared grey segment fall as the segment lengthens, and does learning orthogonalize trial types as in mouse CA1?
prediction_before_data: "Trial-type information along the grey segment before the first reward cue falls as the segment lengthens: the population vector correlation between near and far trials there rises with extend." (project7_retention/predictions/A3.json:8; 2026-11-20; author: registered design)
result: Primary rho 0.791, n = 20, p 0.0002, confirmed, but the same r already rises with extend at initialisation (0.793 to 0.979); learning raised near-far repetition in every A3 world (change -0.357 at extend 0 to -0.241 at extend 20); "Sun et al. report the opposite direction in mice. Second animal mismatch" (ledger 3274-3295; ledger line 4149 region).
status: supported (registered primary; present at initialisation; learning direction opposite to mice)
instrument_known_answer: passed (6 known-answer tests for figure6_a3.py, ledger line 3270-3271)
in_version_B: no
destination: supplement
reason: The learning-direction mismatch with Sun et al. 2025 is the existing seed of R2.e (animal comparison of learning order).
sources: EXPERIMENT_LEDGER.md sections 36, 38; project7_retention/predictions/A3.json, A_analysis_2.json; cpu-angad fig6_20261120/a3_scored/a3_stats.json

=== BRANCH E36 ===
title: A4 four connected rooms twin (Duvelle et al. 2021)
dates: 2026-11-20 to 2026-11-22 (A4.json; networks built, ledger line 3548)
question: Is box identity decodable from the hidden state and does it rise with steps since entry and with distal cues?
prediction_before_data: "Box identity is decodable from the hidden state above chance and rises with steps since entry; it is higher with distal cues than without." (project7_retention/predictions/A4.json:9; 2026-11-20; author: registered design)
result: Not recorded in ledger 17-38 (9 A4 networks noted as built from nothing, ledger line 3548; A4 inheritance guard not informative, ledger line 4518). The rat side of this comparison runs later (ledger 41 H, 131).
status: not run (no registered score found)
instrument_known_answer: not run
in_version_B: no
destination: main R5
reason: The network arm of the Duvelle holding comparison that R5 needs; unscored, so it is an open gap.
sources: EXPERIMENT_LEDGER.md section 38; project7_retention/predictions/A4.json

=== BRANCH E37 ===
title: P1 and P1b replay jumps between merged places
dates: 2026-11-20 to 2026-11-20 (P1.json 2026-11-20T13:08:46Z; ledger 31 lines 2898-2905, 2926-2927; sign check ledger 32 lines 3022-3029)
question: Does offline replay jump between merged places more often the smaller their aliasing gap?
prediction_before_data: "the excess partner-jump rate (offline rollout minus the same decoder on wake activity) falls as the aliasing gap rises" (project7_retention/predictions/P1.json:5; 2026-11-20; author: registered design)
result: P1 FAILED: Spearman +0.38 (p = 0.014, n = 40) against a predicted negative sign; measure does not separate replay from decoder ambiguity (wake decoder jumps to partners on 0.50 of steps); P1b failed its own validation (false excess +0.07 to +0.18); sign check found no code error (ledger 2898-2905, 2926-2927, 3022-3029).
status: failed
instrument_known_answer: failed (P1b planted one-sided path gives a false excess)
in_version_B: no
destination: later paper
reason: Offline activity and replay are moved out by ledger 134.
sources: EXPERIMENT_LEDGER.md sections 31, 32; project7_retention/predictions/P1.json; cpu-angad P1_20261120/sign_check/sign_check.jsonl

=== BRANCH E38 ===
title: P1c retention along a real path (open-loop rollout)
dates: 2026-11-20 to 2026-11-20 (P1c.json 2026-11-20T17:09:41Z; ledger 31 lines 2949-2961)
question: Along a real path without observations, does the side a network carries drift to the twin faster where the aliasing gap is smaller?
prediction_before_data: "drift rate rises with merge strength: across networks that hold side at wake, the drift rate falls as the aliasing gap rises" (project7_retention/predictions/P1c.json:6; 2026-11-20T17:09:41Z; author: registered design)
result: Registered direction met (Spearman -0.87, p = 3.5e-8, n = 24) but not interpretable: the correlation comes from three encoding clusters; within encoding Spearman -0.26, +0.57, +0.26 (all p > 0.13); the open-loop rollout leaves the path about as fast as it loses side (ledger 2949-2961).
status: void (confounded by head-direction encoding)
instrument_known_answer: passed (synthetic held code lambda 0.000, known rates within 1%)
in_version_B: no
destination: closed: uninformative
reason: The design cannot separate merge strength from heading information.
sources: EXPERIMENT_LEDGER.md section 31; project7_retention/predictions/P1c.json; cpu-angad P1c_20261120/; paper/sections/04_L3_retention_clock.tex

=== BRANCH E39 ===
title: P2 replay onset against fold onset, and the fold-paper replay audit
dates: 2026-11-20 to 2026-11-20 (P2.json 2026-11-20T13:08:46Z; ledger 31 lines 2901-2903, 2928-2939)
question: Does replay appear at the same training checkpoint as the fold, and do the fold paper's replay claims survive an untrained control?
prediction_before_data: "replay and the fold appear at the same checkpoint: in networks that fold, the replay onset and the fold onset differ by at most one checkpoint" (project7_retention/predictions/P2.json:5; 2026-11-20; author: registered design)
result: P2 not answerable: the registered continuity readout scores 0.997 on untrained networks (n = 8); exploratory version 2 0.051 untrained against 0.772 trained (designed after seeing checkpoint-0 data); replay onset 4-6 checkpoints after fold onset in 8 of 8. Audit: coverage 1.145x wake at checkpoint 0 (fails); untrained rollouts beat the time-shift null (0.175 against 0.05); head-direction mismatch bug in run_replay.main for ablation arms (ledger 2901-2903, 2928-2939).
status: void
instrument_known_answer: failed (replay readout on untrained networks)
in_version_B: unsure (version B supplement replay claims are listed as contradicted, R1_R5_program section (d), supplementary.tex:1252, 1268)
destination: later paper
reason: Offline activity moves out; the audit result is needed to correct the fold-paper replay claims.
sources: EXPERIMENT_LEDGER.md section 31; project7_retention/predictions/P2.json; project5_symmetry/Report/elife/main.tex:351-379

=== BRANCH E40 ===
title: Unit-type battery and betti-1 validation on 120 networks
dates: 2026-11-20 to 2026-11-20 (ledger 31 lines 2903-2905, 2940-2943)
question: Which single-unit types appear in the networks, and can betti-1 detect a loop without false positives?
prediction_before_data: not recorded
result: Place 0.79-0.97 of units, head direction 0.001-0.077 (chance about 0.05), border 0.19-0.32, grid at most 0.014 (13 synthetic tests, 120 networks). betti-1 raw measure invalid (loop in 47 of 81 no-loop codes); with confidence >= 2.0 set on seeds 0-2, 0 of 54 false loops and 6 of 6 true loops on seeds 3-8; 0 of 112 arena networks and 5 of 8 translated-room networks show a loop (ledger 2903-2905, 2940-2943).
status: descriptive
instrument_known_answer: failed (raw betti-1, 47 of 81 false loops; RULES.txt bars betti-1 for claims)
in_version_B: unsure (supplementary.tex:1043 mentions betti)
destination: supplement
reason: Unit-type fractions describe the code behind R1 at single-unit level; betti-1 results cannot carry a claim.
sources: EXPERIMENT_LEDGER.md section 31; project7_retention/analysis/ (unit battery)

=== BRANCH E41 ===
title: N1 natural against random scenes (and N1b constant heading)
dates: 2026-11-20 to 2026-11-23 (N1.json 2026-11-20T13:22:19Z; ledger 31 lines 2853-2873; left unscored ledger line 4552)
question: Does held-out position decoding order natural > white > random-cell textures?
prediction_before_data: "held-out position decoding: natural > white > random_cells, in both worlds" (project7_retention/predictions/N1.json:6; 2026-11-20; author: registered design)
result: In the C4 arena every view is unique with natural and white textures (position bound 1.0000, memory value 0); switching to hd='const' still lets one view identify the orbit (0 of 1,296 shared states), so arena decoding measures the view; N1/N1b left unscored (ledger 2860-2873, 4552).
status: void
instrument_known_answer: failed (design: arena decoding measures the current view)
in_version_B: no
destination: closed: uninformative
reason: The arena arm cannot test memory; only the rooms arm could, and it was not scored.
sources: EXPERIMENT_LEDGER.md sections 31, 38; project7_retention/predictions/N1.json, N1b.json; project7_retention/scenes.py

=== BRANCH E42 ===
title: N2 movement policies and the RatInABox rodent port
dates: 2026-11-20 to 2026-11-24 (N2.json 2026-11-20T13:51:46Z; port ledger 31 lines 2823-2834, 2871-2895; scored ledger 40 line 4756)
question: Does the movement policy change what the map keeps only through the delay it sets, or in other ways?
prediction_before_data: "translated rooms: the gap is larger for the two home-base policies (rodent, rodent_no_wall) than for random_walk and rodent_no_home, ordered as the oracle delays" (project7_retention/predictions/N2.json:104; 2026-11-20; author: registered design)
result: Port matches RatInABox (near-wall 0.243 against 0.248; speed 0.0933 against 0.0930 m/s); rodent delay longer in steps (86.5 against 40) but not in cells moved (11 against 10) (ledger 2871-2880). Room half-life 15.7 (random walk), 15.6 (speed-matched), 12.3 (rodent), 11.8 (no home), 12.0 (no wall); rodent minus random walk -3.48 steps [-4.13, -2.83]; registered measure has no code, no verdict (ledger 4756).
status: descriptive (no verdict)
instrument_known_answer: passed (port statistics against RatInABox; twin leak test 0 of 200)
in_version_B: no
destination: later paper
reason: Policy and experience effects on the map belong to the development/rearing program; the rodent port is reusable there.
sources: EXPERIMENT_LEDGER.md sections 31, 40; project7_retention/predictions/N2.json, N2b.json, N2c.json; policies/rodent.py (sha256 327c181b)

=== BRANCH E43 ===
title: N3 core results on the naturalistic rung (N3a cue-lag rows, N3b)
dates: 2026-11-20 to 2026-11-21 (N3a.json; erratum ledger 32 lines 2975-2976, 3001-3007; failed job ledger 35 lines 3113-3116)
question: Do Y1, Y2, Y3, G1 and the cue-lag sweep replicate with natural scenes and rodent movement?
prediction_before_data: not recorded (brief N3 lists the repeats without a direction, docs/brief_full_paper_20261120.md:137)
result: N3a_erratum_1_v2 failed after start with no message; "N3a cue-lag rows: not run" (ledger 3113-3116, 3341); N2-N3b not scorable (ledger line 4552).
status: not run
instrument_known_answer: not run
in_version_B: no
destination: closed: uninformative
reason: Never ran to completion.
sources: EXPERIMENT_LEDGER.md sections 32, 35, 38; project7_retention/predictions/N3a.json, N3a_erratum_1.json, N3a_erratum_2.json, N3b.json

=== BRANCH E44 ===
title: N4-N7 foraging, internal state, threat, shifting water; P3 replay after a state change
dates: 2026-11-20 to 2026-11-25 (ledger 31 lines 2823-2834; inventory ledger line 5428)
question: Do foraging, needs, threat and resource shifts change the map only through prediction, and does replay follow a state change?
prediction_before_data: "R4. Density follows occupancy unless value is routed. In a prediction-only map, occupancy-matched field density is flat near goals." (docs/what_a_predictive_map_keeps.md:200; revised 2026-11-18; author: owner)
result: "no network was ever trained on the forage world (N4 to N7 blocked)" (ledger line 5428); forage world and stores built (ledger 2830-2834, 2892-2893).
status: not run
instrument_known_answer: not run
in_version_B: no
destination: later paper
reason: Need, foraging and value routing are moved out by ledger 134.
sources: EXPERIMENT_LEDGER.md sections 31, 82; project7_retention/predictions/N4.json-N7.json, P3.json; forage.py

=== BRANCH E45 ===
title: L6 and L8 under the master spec (capacity and horizon sweeps)
dates: 2026-11-19 to 2026-11-20 (approved ledger 20 line 2232-2234; instances ledger 29 lines 2648-2651; dropped ledger 30 line 2660-2661)
question: How do width (L6) and prediction horizon (L8) change what the map keeps?
prediction_before_data: not recorded
result: Approved (L6 about 95 GPU hours, L8 about 67) and instances rented; "L8 dropped (not in the brief); L6 replaced by M7" (ledger line 2660-2661).
status: not run
instrument_known_answer: not run
in_version_B: no
destination: closed: uninformative
reason: Superseded by M7 (E16) and later horizon tests (ledger 64-65, fork G).
sources: EXPERIMENT_LEDGER.md sections 20, 29, 30

=== BRANCH F01 ===
title: Why most L4 distinctions never split: the probe-floor diagnostics
dates: 2026-11-21 to 2026-11-21 (ledger 3417, 3755-3768, 3985-4010)
question: Is the absence of splits in the L4 value and delay tests a property of the networks or a measurement floor of the retention_l4 probe?
prediction_before_data: "Find why most distinctions never split: value, lag against the BPTT window, or a measurement floor." (EXPERIMENT_LEDGER.md:3417; written 2026-11-21 14:41 UTC; author: owner)
result: synthetic planting shrinks signals (planted 0.2 -> 0.037, 0.3 -> 0.099 at L8), detection at 0.2 is 35%, false splits at 0 are 23 of 100, "every registered check failed" (3757-3759); real value-zero states: rho4 recovery ratio 0.32 to 0.91 (L8) and 0.08 to 0.54 (L32), false splits 8 of 50 (16%, bar 5%), floor depends on lag (3989-3993); BPTT window excluded (full BPTT, longest lag 32; 3766); L3/M5 decoding half-life recovered at 0.963-0.968 of truth (3997)
status: supported (the floor explanation holds; the probe failed its registered checks)
instrument_known_answer: failed (retention_l4 probe on planted synthetic and real-state codes, cpu-angad ~/symm/results/project7/L4_diagnostics_20261121/real/summary_real.json, recovery_table.csv)
in_version_B: no
destination: later paper
reason: It qualifies the value and delay laws (L4), which ledger 134 moves out; it is the instrument record behind those nulls.
sources: EXPERIMENT_LEDGER.md:3755-3768, 3985-4010; cpu-angad ~/symm/results/project7/L4_diagnostics_20261121/

=== BRANCH F02 ===
title: Value positive-control pilot at high payoff (v64, v128)
dates: 2026-11-21 to 2026-11-23 (ledger 3422, 3509, 3586-3589, 4565)
question: Does raising the payoff value far above the L4 range (V5 1.44e-5, 2.21e-5) make a cue-lag distinction split, as a positive control for the value test?
prediction_before_data: "the criterion to 2 of 2 split at v128" (EXPERIMENT_LEDGER.md:3588-3589; written 2026-11-21 17:24 UTC; author: registered design, L4pilot_value.json and amendment1)
result: 0 of 2 split at v64 and 0 of 2 at v128 (L4pilot_value/pilot_value.json cf749100; EXPERIMENT_LEDGER.md:4565); confound stated before running: more views also raise the payoff's loss share (3589)
status: failed
instrument_known_answer: failed (same retention_l4 split detector as F01, whose planted checks failed)
in_version_B: no
destination: closed: uninformative
reason: Two seeds per level and a detector with a known floor cannot separate "value does not act" from "the detector misses it".
sources: EXPERIMENT_LEDGER.md:3586-3589, 4565; project7_retention/predictions/L4pilot_value.json

=== BRANCH F07 ===
title: Cross-figure audit: which effects are present before training
dates: 2026-11-21 to 2026-11-21 (ledger 3423-3425, 3543-3566)
question: Which registered effects and codes exist in untrained networks, and does training rebuild codes in new unit directions or only change the readout?
prediction_before_data: "A cross-figure audit (manifests, representation change against init, untrained baselines, the Y3 input audit, planted effects, raw images) runs on existing networks" (EXPERIMENT_LEDGER.md:3423-3424; written 2026-11-21 14:41 UTC; author: owner); no direction predicted
result: representation-change measure passed calibration (readout swap cos 1.0; planted subspace swap 0.03-0.06 at CKA 1.0); 0 of 548 networks readout-only; present before training: Y2 rule 5/5, fig 5 O2 and O3, rooms x1 partial 0.332 at step 0 against 0.318 trained; learned: M5 D_sidek -0.006 untrained against 0.989 trained (n = 8); A3 trial type decodes at 0.84 at step 0; S2 trained q below untrained (-0.21 to -0.39) (3544-3557)
status: descriptive
instrument_known_answer: passed (representation-change measure, readout swap and planted subspace swap, EXPERIMENT_LEDGER.md:3544)
in_version_B: no
destination: main R2
reason: It is the per-effect split of what step 0 gives and what training makes, which R2 states.
sources: EXPERIMENT_LEDGER.md:3543-3566; cpu-angad ~/symm/results/project7/audit_20261121/

=== BRANCH F08 ===
title: Y1 step-0 merge against sham and shuffle baselines
dates: 2026-11-21 to 2026-11-21 (ledger 3564-3565, 3723-3726)
question: Is the partial merge of heading-distinguished poses at step 0 above generic confusion once a sham and a shuffled-code baseline are applied?
prediction_before_data: "Heading-separable places are not partly merged at initialisation if, in any condition, the excess over the sham includes 0 (no merge beyond generic confusion) or the forbidden index reaches 1 (a full merge)." (project7_retention/predictions/cohortA_fig1.json:206; author: registered design)
result: step-0 forbidden-merge index above the sham in 15 of 15 conditions (0.006 to 0.546) and below the shuffled-code value in 14 of 15 (exception harmonic2, -0.326 [-0.829, 0.177]) (3723-3725); the shuffled code reads 0.981 (3564)
status: supported (relative to the sham)
instrument_known_answer: failed (forbidden-merge index reads 0.981 on a shuffled code; read only against sham and shuffle; EXPERIMENT_LEDGER.md:3564-3565)
in_version_B: no
destination: main R2
reason: It decides whether "step 0 already merges" survives the instrument baseline; version B and draft section 02 state it without the baselines (4276).
sources: EXPERIMENT_LEDGER.md:3564-3566, 3723-3726, 4276; cpu-angad audit_20261121/followup/y1_step0_baseline.csv

=== BRANCH F09 ===
title: Weights Q2 in Y1: what carries the heading separation
dates: 2026-11-21 to 2026-11-21 (ledger 3950-3954)
question: Does the heading input or the recurrent pathway carry the separation of poses that the heading distinguishes?
prediction_before_data: not recorded
result: zeroing the heading input merges the forbidden rotations (+0.968 [0.947, 0.989]; random 0.000); recurrent read or write of the heading subspace carries +0.18-0.19 (sham-corrected); noisy heading +0.65-0.71; surgeries also cut position decoding, so they are not specific; 75 networks, exploratory (3951-3954)
status: descriptive (exploratory; surgeries not specific)
instrument_known_answer: not run
in_version_B: no
destination: supplement
reason: It is a causal control for R1 (the separation comes from the heading input), secondary because the surgery is not specific.
sources: EXPERIMENT_LEDGER.md:3950-3954; cpu-angad ~/symm/results/project7/weights_20261121/

=== BRANCH F10 ===
title: Weights Q1: do linearised dynamics hold the room side?
dates: 2026-11-21 to 2026-11-21 (ledger 3611-3617, 3643-3655, 3691-3695)
question: Does the Jacobian-product gain inside the side subspace match the causal and decoding half-lives of the room side in prediction-trained room networks?
prediction_before_data: "No direction predicted." (EXPERIMENT_LEDGER.md:3617; registration cpu-angad weights_20261121/q1_registration.json, 2026-11-21 17:31:40Z; author: registered design)
result: registered outcome "shorter than both": T_dyn median 2.99 steps (n = 12); log(T_dyn/T_causal) -1.95 [-2.06, -1.83]; 12 of 12 shorter than both; step 0 was slow (leading modulus 1.06), training made the dynamics contracting (3645-3652)
status: supported (registered outcome "shorter than both")
instrument_known_answer: passed (107 ground-truth cases, half-life error at most 1.4%; LayerNorm-cell ground truth 6 of 6 after calibration; EXPERIMENT_LEDGER.md:3613, 3692-3695)
in_version_B: no
destination: later paper
reason: It is the mechanism of holding and losing the room under prediction, which ledger 134 moves out.
sources: EXPERIMENT_LEDGER.md:3611-3617, 3643-3655, 3691-3695; cpu-angad weights_20261121/q1_summary.json

=== BRANCH F11 ===
title: Weights window test: re-inference from recent history or persistence
dates: 2026-11-21 to 2026-11-21 (ledger 3683-3690, 3731-3736)
question: Does an exact Bayes filter on the last m steps explain the room retention of the networks, so that the networks re-infer rather than hold?
prediction_before_data: "Tiers: m* <= 4 closes the mechanism; 4 < m* <= 16 sufficient information, mechanism open; none up to 32 means something persists." (EXPERIMENT_LEDGER.md:3687-3688; registration window_registration.json 2026-11-21 18:13:32Z; author: registered design)
result: registered verdict m* = 32, "not settled"; rule defect: window information is a step function at the cue (rho_m 1.000 when the window reaches the cue, at most 0.075 otherwise); networks hold rho 0.715 at lags 11-15 while windows m <= 8 give at most 0.025, so re-inference from cue-free history is ruled out (3732-3736)
status: void (registered verdict "not settled" from a rule defect; the interpretation is beyond the rule)
instrument_known_answer: passed (windowed Bayes filter validated to 1e-9 and 0.0; EXPERIMENT_LEDGER.md:3684, 3731)
in_version_B: no
destination: later paper
reason: Room-holding mechanism under prediction moves out under ledger 134.
sources: EXPERIMENT_LEDGER.md:3683-3690, 3731-3743; cpu-angad weights_20261121/window_summary.json

=== BRANCH F12 ===
title: Donor test: does a nonlinear manifold hold the room side?
dates: 2026-11-21 to 2026-11-21 (ledger 3737-3753, 3826-3839, 3905)
question: Does patching a real other-room state at the cue switch the network's predictions, and for how long does the switch persist?
prediction_before_data: "Primary measure F (prediction switch); bands use CLOCK_BAND 1.5 against each network's own decoding half-life and the same-measure push." (EXPERIMENT_LEDGER.md:3752-3753; registration donor_registration.json 2026-11-21 18:48:58Z; author: registered design)
result: verdict "nonlinear manifold holds side"; F first bin median 0.899, 13 of 13 above 0.5; persistence T_abs median 23.08 steps (18.01-24.83); same-room donor F 0.044; generic push persists 6.4 steps (3828-3834, 3738)
status: supported
instrument_known_answer: not run (no planted donor known answer recorded; same-room and push controls only)
in_version_B: no
destination: later paper
reason: Room-holding mechanism under prediction moves out under ledger 134.
sources: EXPERIMENT_LEDGER.md:3737-3753, 3826-3839; cpu-angad weights_20261121/donor_summary.json

=== BRANCH F13 ===
title: Weights Q2 rooms: recurrent pathway carries the side
dates: 2026-11-21 to 2026-11-21 (ledger 4013-4018)
question: Which pathway, recurrent read, recurrent write or input write, carries the room side in M5 networks?
prediction_before_data: not recorded
result: W_hh not reading sidek: D_sidek 0.989 -> 0.132 [0.100, 0.163] (control 0.998); not writing: D 0.132 (control 0.947); input not writing: D 0.898 (control 0.992); n = 8, exploratory (4014-4018)
status: descriptive (exploratory)
instrument_known_answer: not run
in_version_B: no
destination: later paper
reason: Room-holding mechanism under prediction moves out under ledger 134.
sources: EXPERIMENT_LEDGER.md:4013-4018; cpu-angad weights_20261121/q2_rooms_summary.json

=== BRANCH F14 ===
title: S2 erasure at the cue: Q3, restoration and non-composing control
dates: 2026-11-21 to 2026-11-21 (ledger 3897-3904, 3908, 3955-3962, 4019-4053)
question: Does training erase an S2 distinction by dropping the input write or the recurrent hold, and does restoring both bring it back?
prediction_before_data: "rules restores / partial / no useful effect (SEI 0.1)" (EXPERIMENT_LEDGER.md:3908; registration restore_registration.json 2026-11-21 20:14:45Z; author: registered design); non-composing rule "'write and hold must align' / 'direction-free'" (3961)
result: Q3 correlational: cue-time separation odour 2.34 -> 0.29, touch 1.73 -> 0.16, vision 1.96 -> 0.20 (3899); restoration: odour and touch "no useful effect" for single edits, c_both "inconclusive", vision void (4021-4023); non-composing verdict "write and hold must share a direction, and any shared direction serves" (c_both - nc1 +0.123 [0.059, 0.187]); post hoc direction-free equivalence fails (4038-4046); summary: restoring both, aligned, returns about 60% of the gap (4052)
status: partial (restoration inconclusive; vision void)
instrument_known_answer: failed (vision input calibration diverged, c_in about 1e17; random control c_rand forms its own memory channel and is not a null; EXPERIMENT_LEDGER.md:3956-3957, 4023)
in_version_B: no
destination: later paper
reason: It is the mechanism of losing a distinction under prediction, out of scope under ledger 134.
sources: EXPERIMENT_LEDGER.md:3897-3904, 3955-3962, 4019-4053; cpu-angad weights_20261121/

=== BRANCH F15 ===
title: Timing of acquisition: does delay or value predict when a distinction splits (figures 4-6)
dates: 2026-11-21 to 2026-11-23 (ledger 3532-3539, 3634-3637, 3965-3983, 4028-4033, 4100-4104, 4145-4148, 4166-4217, 4511-4519)
question: Across worlds, do the ideal observer's delay, the value, the bound or the initial gradient predict the training step at which a distinction is acquired?
prediction_before_data: "the timing claim for value or delay fails if the LR test gives p >= 0.05, or if the 95% intervals of the value and delay coefficients include 0 while the interval of G0 or of the bound excludes 0" (project7_retention/predictions/T_timing_fig456.json:186; frozen 2026-11-21 17:59:57Z, after end states were known and before any timing quantity, EXPERIMENT_LEDGER.md:3537, 3634; author: registered design)
result: pooled Cox LR 69.2, delay -1.12 [-1.63, -0.61], value 0.54 [-0.48, 1.56], held-out family test shows no transferable rule (3974-3981); timing-floor test FAILED (tau vs delay -0.40 at 0.001; "no delay claim from the timing instrument ... until the floor is modelled", 4166-4169); strength validation FAILED (4180); speed claim withdrawn (4183); in-range networks: split time vs delay tau-b +0.16 [-0.25, 0.55], Cox -0.07 (4249); cohort seeds 25-29: end-state D +0.164 [-0.096, 0.296], co-primary not claimed (4512-4513)
status: failed (no delay or value timing law survives the instrument floor)
instrument_known_answer: failed (timing decoder floor depends on delay, T_timing_floor.json; strength measure failed planted validation at low strengths; EXPERIMENT_LEDGER.md:4166-4168, 4180, 4192)
in_version_B: no
destination: later paper
reason: Value, delay and timing laws move out under ledger 134; the registered tests failed or lost their instrument.
sources: EXPERIMENT_LEDGER.md:3532-3539, 3965-3983, 4166-4217, 4511-4519; project7_retention/predictions/T_timing_fig456.json, T_timing_floor.json, T_timing_strength.json, T_timing_endstate*.json; cpu-angad audit_20261121/timing/

=== BRANCH F16 ===
title: Inheritance from initialisation and current-input visibility of kept distinctions
dates: 2026-11-22 to 2026-11-23 (ledger 4211-4217, 4224-4226, 4248-4252, 4281-4290, 4518)
question: Does training keep the distinctions that the untrained network, or the current input alone, already makes readable, and almost never build new ones?
prediction_before_data: "within world, the gain-0.5 arm ends above the gain-2.0 arm on final log10 S* and on final F" (project7_retention/predictions/T_inherit_gain.json:354; frozen 2026-11-22 11:25:53Z; author: registered design; never launched)
result: cue family fixes final status in 198 of 200 networks; step-0 and final status concordant in 182 of 200; only 3 of 91 networks without a step-0 code end with one (4213-4216); input-only readout is at least as strong as the step-0 code in 16 of 17 detected worlds (4250); input-only k = 1 strength vs in-range fraction rho +0.78, p 5e-5, 40 worlds (4288); cohort: input visibility vs in-range rho 0.741 (36 worlds), per-world constants, so it replicates over seeds, not worlds (4518); prediction frequency frac5 fails (A2 vs Y3 wall, 4284); conclusion: the decoding pipeline "largely measures current-input visibility" (4290); T_inherit_gain not launched (4252)
status: partial (exploratory association; the causal gain test was not run)
instrument_known_answer: failed (S* in-range status shares the variance-fraction measure with the predictor; Y3 wall networks hold a causal code below the S* floor; EXPERIMENT_LEDGER.md:4289)
in_version_B: no
destination: supplement
reason: It supports R1 and R2 (the kept geometry is what the input distinguishes) and is the instrument lesson for every decoding claim; the gain test never ran.
sources: EXPERIMENT_LEDGER.md:4211-4217, 4248-4252, 4281-4290, 4518; project7_retention/predictions/T_inherit_gain.json, T_timing_endstate_cohort_amendment5.json, _amendment6.json

=== BRANCH F17 ===
title: Latch emergence at acquisition (H-hold mechanism test)
dates: 2026-11-22 to 2026-11-22 (ledger 4105-4120, 4218-4223)
question: Does the persistence-to-linear-hold ratio jump at the split time in networks that acquire a distinction and stay near 1 in networks that never do?
prediction_before_data: "the persistence / T_dyn ratio should jump at the split time in acquirers and stay near 1 in never-class networks. Registered before computing." (EXPERIMENT_LEDGER.md:4119-4120; written 2026-11-22 about 08:10 UTC; author: parent agent, registered as latch registration 920d56c2)
result: P1 not testable (3 of 8 computable); P1b FAILED (0 of 4); P2 FAILED (3 of 5 never networks have R >= 2 at 80,000); sham not split-specific; "Latch at acquisition" not supported; in wall worlds every network grows a switchable code between 706 and 1,818 updates (4219-4220)
status: failed
instrument_known_answer: not run (F calibrated later; planted holds read low, EXPERIMENT_LEDGER.md:4323)
in_version_B: no
destination: later paper
reason: Holding mechanism and value accounts move out under ledger 134.
sources: EXPERIMENT_LEDGER.md:4105-4120, 4218-4223; cpu-angad weights_20261121/latch/latch_summary.json b28d4be0

=== BRANCH F18 ===
title: Causal hold measure F and the ideal-referenced ratio rho, with planted finite holds
dates: 2026-11-22 to 2026-11-23 (ledger 4227-4232, 4291-4307, 4322-4327, 4337-4350, 4497-4498, 4529-4538)
question: Can a causal prediction-switch measure (F, and F_network / F_ideal) recover how long a network holds a distinction, and compare worlds?
prediction_before_data: registered descriptive prediction of the hold table, rooms F at the median lag > 0.5 and Y3 odour and wall < 0.2 (EXPERIMENT_LEDGER.md:4305, registration 750148b1; author: registered design); bars ">= 0.8 holds like the ideal, 0.3-0.8 partial, < 0.3 does not hold" (4337; ideal_registration.json 7cab2be0)
result: hold table: rooms F 0.913, Y3 odour 0.012, wall 0.186; untrained F -0.006 to 0.006 (4293-4306); calibration check 1 FAILED (perfect hold reads F 0.72, bar 0.8-1.25; T = 30 reads 16.1) (4323); ideal-referenced table: rooms 0.913, A3 0.955 and 0.918, A2 0.801, Y3 wall 0.262, odour 0.034 (4339-4348); planted finite holds: Q1 PASS (rho monotone in T in 5 of 5 worlds), Q2a FAIL (same T differs by up to 0.526 across worlds), so no cross-world rho comparison and every class label withdrawn (4530-4531); "calibrated" withdrawn (4497); odour rho biased low by about 2x by the anchor subset (4533, 4537); equivalent half-lives withdrawn (4538)
status: partial (ordinal within a world; not comparable across worlds)
instrument_known_answer: failed (F calibration bars failed; rho passes monotonicity Q1 and fails cross-world comparability Q2a; cpu-angad latch/review/calib/calibration_bars.json, latch/planted/planted_score.json c3e460d8)
in_version_B: no
destination: later paper
reason: It is the retention instrument for the room-loss and value questions that ledger 134 moves out; usable only within a world.
sources: EXPERIMENT_LEDGER.md:4227-4232, 4291-4350, 4497-4498, 4529-4538; cpu-angad weights_20261121/latch/

=== BRANCH F19 ===
title: Decoding against causal use at matched lags (Y3 odour and wall)
dates: 2026-11-22 to 2026-11-22 (ledger 4221-4222, 4246, 4309, 4325-4326)
question: Do linear and MLP decoders read a distinction at lags where the network's own predictions no longer use it?
prediction_before_data: not recorded (rerun registered as a19fd3d3, EXPERIMENT_LEDGER.md:4325; prediction text not quoted in the ledger)
result: registered verdict "decoding outlasts use", 5 of 6; wall: decoders track F (Spearman 0.92-0.99); odour: at lags 6-18 F -0.01 to 0.12 while decoders read 0.06-0.34 (linear) and 0.10-0.34 (MLP); dissociation stands for odour only (4325-4326); first run was a censoring artefact (4309)
status: supported (odour only)
instrument_known_answer: failed (F calibration check 1 failed its bars, EXPERIMENT_LEDGER.md:4323; first lag-matched run censored, 4309)
in_version_B: no
destination: supplement
reason: It shows decodability is not retention in one world family, which the R1 reviewers ask for (R1.j); the worlds themselves belong to the value question.
sources: EXPERIMENT_LEDGER.md:4309, 4322-4326; cpu-angad weights_20261121/latch/review/lagdecode2_summary.json

=== BRANCH F20 ===
title: What separates held from unheld worlds: dwell, cue bits, tracking, cardinality
dates: 2026-11-22 to 2026-11-22 (ledger 4307-4333)
question: Why do networks hold rooms, A2 and A3 distinctions for 20-40 steps but Y3 distinctions for about 4-10 steps?
prediction_before_data: "prediction under the cue-informativeness reading: F at the required lag rises above 0.5" (EXPERIMENT_LEDGER.md:4321; written 2026-11-22; author: parent agent; drafted, not frozen)
result: latent dwell pattern withdrawn as a labelling artefact (4330); tracking account withdrawn, F decays at the same rate with or without crossings (4319-4320); cue informativeness up to 0.84 bits not supported (vision 0.84 bits F 0.00 like odour 0.30 bits F 0.01) (4329); cardinality untested, no existing world isolates it (4333); "four explanations ... have now failed or been withdrawn" (4331)
status: failed (four candidate explanations failed or withdrawn; one untested)
instrument_known_answer: failed (F calibration, EXPERIMENT_LEDGER.md:4323)
in_version_B: no
destination: later paper
reason: It asks what sets retention of a hidden context, the room-loss and value question that ledger 134 moves out.
sources: EXPERIMENT_LEDGER.md:4307-4333; cpu-angad audit_20261121/review/hold_env_*.jsonl, hold_entropy_exploratory.json, weights_20261121/latch/review/split/crossing_split.json

=== BRANCH F21 ===
title: M6 matched series: cue informativeness at low value
dates: 2026-11-22 to 2026-11-22 (ledger 4334, 4356-4358)
question: Within one two-room geometry with a binary latent, does raising cue informativeness from 0.05 to 1.0 bits per event make the networks hold the side causally?
prediction_before_data: not recorded (registration d4e4a12a cited at EXPERIMENT_LEDGER.md:4356; prediction text not quoted)
result: rho at the required median lag 0.001-0.003 in every world (texture, odour, path_integration, doorway_cue, none), F_ideal 0.937-1.0; none hold; consistent with merged maps (r about 0.98) (4356); value stayed low while informativeness varied (4357)
status: supported (null: no hold at any informativeness)
instrument_known_answer: passed (validity gates, maximum posterior difference 1.4e-8; ideal F 0.937-1.0 shows the measure can read a hold here; EXPERIMENT_LEDGER.md:4356, 4364)
in_version_B: no
destination: later paper
reason: It bears on why prediction discards a held context, out of scope under ledger 134; it is a clean null for that later paper.
sources: EXPERIMENT_LEDGER.md:4334, 4356-4358; cpu-angad weights_20261121/latch/m6/ideal_table.json 612139f6

=== BRANCH F22 ===
title: Y3 input audit and the input-energy reading
dates: 2026-11-21 to 2026-11-21 (ledger 3558-3561, 3656-3661, 3676-3677)
question: Does input energy rather than information set which sense the network keeps in Y3?
prediction_before_data: not recorded
result: wall total input variance 7.0-14.9x odour, twin-distinguishing component 0.88-1.91x (3559-3560); parent correction: wall-minus-odour gain (0.051, 0.028, 0.032, 0.088) tracks neither ratio; the total-variance ratio is mostly cue frequency; "input energy beats information" NOT supported (3656-3661)
status: failed
instrument_known_answer: not run
in_version_B: no
destination: closed: uninformative
reason: The reading was withdrawn and replaced by the registered loss-arm test (F23).
sources: EXPERIMENT_LEDGER.md:3558-3561, 3656-3661

=== BRANCH F23 ===
title: Y3 loss arms: does the loss weight of a sense column set what is kept?
dates: 2026-11-21 to 2026-11-23 (ledger 3702-3703, 3781-3782, 3811-3818, 4378-4380, 4400-4404, 4416-4421, 4428-4433, 4502-4508, 4535-4537)
question: With the world fixed, does a variance-normalised loss (arm L) or a scaled wall input (arm E) change the retention and the causal hold of the Y3 wall and odour distinctions?
prediction_before_data: "the loss account is falsified if the lower bound of D_L is above 0 or the lower bound of Delta is at or below 0" (project7_retention/predictions/Y3_loss_arms.json:31; frozen 2026-11-21 19:05:15Z; author: registered design); parent graded expectation "arm L rho exceeds the original in both worlds, more in odour (32x value) than wall (9x) in relative terms" (EXPERIMENT_LEDGER.md:4380; recorded 2026-11-22 17:33 UTC before any arm ratio was read; author: parent agent)
result: decoding, 12 seeds: D_O 0.0247 [-0.0039, 0.0532]; D_L -0.0741 [-0.1084, -0.0399]; verdict "shrinks", loss account not falsified, salience/information account FALSIFIED (4417-4419); causal rho seeds 20-22: wall 0.262 -> 0.707 (L), 0.017 (E); odour 0.034 -> 0.399 (L); registered threshold predictions FAILED by their letter (4401-4403, 4429-4431); fresh confirmation seeds 23-31, n = 9: wall L > original +0.461 [0.396, 0.502], odour +0.239, E < original 0.205 lower, Holm p 0.0059 each, all three pass (4504); robust to matched anchors (4536)
status: supported (registered fresh-seed contrasts pass; registered threshold readings failed)
instrument_known_answer: passed (rho monotone in planted hold within a world, planted_score Q1; matched-anchor check; EXPERIMENT_LEDGER.md:4530, 4535)
in_version_B: no
destination: later paper
reason: It is the strongest test of the payment (value) account of retention, which ledger 134 moves out; R4.g (loss reweighting with no head) can reuse its design.
sources: EXPERIMENT_LEDGER.md:4378-4433, 4502-4508, 4535-4537; project7_retention/predictions/Y3_loss_arms*.json; cpu-angad Y3_loss_arms_scoring_20261122/, weights_20261121/latch/confirm/confirm_score.json

=== BRANCH F24 ===
title: Extended training of Y3 networks (80k to 320k updates)
dates: 2026-11-22 to 2026-11-23 (ledger 4371, 4382, 4390, 4437-4443, 4553-4554)
question: Is the short Y3 hold at 80,000 updates a finite-training plateau or an equilibrium floor?
prediction_before_data: "rho rises: the mean rho at 320,000 above 0.3 in a world, or the 6-network delta interval above 0 with rho(80k) <= rho(160k) <= rho(320k) in the world means" (project7_retention/predictions/T_extended_training.json:71; frozen 2026-11-22 17:33:24Z; author: registered design)
result: rho at 80k/160k/320k: wall 0.252/0.569/0.639, odour 0.041/0.263/0.190; Delta +0.268 [0.126, 0.410]; finite-training plateau TRUE, equilibrium floor false, monotone clause fails on odour (4438-4440); second scoring agrees (4443); matched anchors Delta +0.281 [0.168, 0.394]; the 0.3 bar is uncalibrated (4554)
status: supported (registered plateau reading true; monotone clause fails on odour)
instrument_known_answer: passed (rho monotone in planted hold within a world, EXPERIMENT_LEDGER.md:4530)
in_version_B: no
destination: later paper
reason: Retention speed under prediction is part of the value and room-loss questions that move out; it also answers the capacity alternative only for Y3.
sources: EXPERIMENT_LEDGER.md:4437-4443, 4553-4554; cpu-angad weights_20261121/latch/extended/extended_score.json 9ac08093

=== BRANCH F25 ===
title: Prediction horizon and the Y3 hold (T_horizon)
dates: 2026-11-22 to 2026-11-23 (ledger 4386, 4398-4399, 4462, 4489-4492)
question: Does a longer prediction horizon (k = 1, 5, 20), through the latent's predictive value, lengthen the hold of the Y3 distinctions?
prediction_before_data: "rho(k=20) > rho(k=5) > rho(k=1): stratified one-sided p < 0.05 and the ordering in both world means" (project7_retention/predictions/T_horizon.json:99; frozen 2026-11-22 18:28:18Z; author: registered design)
result: registered primary FAILED (stratified JT p 0.531 and 0.408), confounded by lag; fixed-lag secondary (amendment 3, lags chosen after k = 1) JT p 0.0496, driven by 2 of 3 wall k20 seeds; horizon not reported as a lever (4490-4492)
status: failed
instrument_known_answer: passed (horizon_latch.py bit-for-bit check at k = 5, EXPERIMENT_LEDGER.md:4434)
in_version_B: no
destination: closed: null worth reporting
reason: A valid instrument and a registered test find no horizon effect on holding, which matches the rooms horizon null (ledger 64-65) and informs predictive-horizon accounts; it belongs with the later room-loss paper.
sources: EXPERIMENT_LEDGER.md:4462, 4489-4492; project7_retention/predictions/T_horizon*.json; cpu-angad audit_20261121/horizon/score/horizon_tests.json

=== BRANCH F26 ===
title: GRU control on the Y3 worlds
dates: 2026-11-22 to 2026-11-23 (ledger 4123-4124, 4152, 4174-4175, 4185, 4479-4488, 4519, 4555)
question: Does a gated cell lower the delay penalty on retention (H-hold) and raise the causal hold at fixed value?
prediction_before_data: "under H-hold, gating lowers the delay penalty: slope > 0 (interval above 0)" (project7_retention/predictions/T_gru_control.json:45; frozen 2026-11-22 08:56:35Z; author: registered design)
result: registered primary cell x delay slope +0.020 [-0.064, 0.104], df 3, 5 of 8 worlds: counts against H-hold, weak test (4486); exploratory rho: wall 0.262 -> 0.781, odour 0.034 -> 0.512 (n = 3) (4480-4481); GRU above its original in 13 of 13 pairs on matched anchors (4555); "gating raises use without strength" withdrawn (4519)
status: failed (registered primary); the exploratory causal hold rises
instrument_known_answer: failed (S* decoding measure misses causal codes; GRU step-0 S* delay-biased 2.6-2.9x; EXPERIMENT_LEDGER.md:4487-4488, 4519)
in_version_B: no
destination: later paper
reason: Architecture effects on holding a hidden context belong to the room-loss and value paper; R1.d and R4.c cover architecture for this paper.
sources: EXPERIMENT_LEDGER.md:4479-4488, 4519, 4555; project7_retention/predictions/T_gru_control*.json; cpu-angad audit_20261121/gru/gru_primary.json

=== BRANCH F27 ===
title: Value of the hold (intervention 8): would holding pay?
dates: 2026-11-22 to 2026-11-22 (ledger 4392-4397, 4409-4415)
question: Does supplying the true latent class to a Y3 network lower its prediction loss enough to make holding worth its cost?
prediction_before_data: registered readings "would pay" / "not worth it" (registration c2522e9d, 2026-11-22 17:28:18Z, EXPERIMENT_LEDGER.md:4392-4393; author: registered design; prediction text not quoted)
result: registered reading: rooms "would pay" (0.55), wall and odour "not worth it", but post hoc the class move cost is class-independent (4393-4395); real-donor follow-up FAILED its positive reference (rooms G_true -9.25e-3) (4409); class-component transplant FAILED its positive reference again (0.22, bar 0.5); intervention 8 CLOSED as not measurable with three designs (4413)
status: void
instrument_known_answer: failed (rooms positive reference failed in two of three designs, EXPERIMENT_LEDGER.md:4409, 4413)
in_version_B: no
destination: closed: uninformative
reason: Its instrument failed the positive reference in every design that could decide it.
sources: EXPERIMENT_LEDGER.md:4392-4397, 4409-4415; cpu-angad value_of_hold_20261122/

=== BRANCH F28 ===
title: Squared-error value and predictive information against the hold across worlds
dates: 2026-11-22 to 2026-11-23 (ledger 4357-4358, 4373-4377, 4385, 4407, 4422-4427, 4531)
question: Does the latent's predictive value (squared-error V, dqq) or its predictive information in bits order the hold across 15 worlds?
prediction_before_data: not recorded (exploratory)
result: all-steps mean V vs rho Spearman 0.854 (p 5.2e-5, n = 15 worlds, not independent) (4407); predictive information per step does not separate holders (k = 5 margin -0.0237 bits) (4423); cross-world rho comparison later withdrawn because rho is not comparable across worlds (4530-4531, 4534)
status: void (the cross-world comparison rests on a measure that failed cross-world comparability)
instrument_known_answer: failed (rho Q2a cross-world comparability failed, EXPERIMENT_LEDGER.md:4530)
in_version_B: no
destination: closed: uninformative
reason: The registered planted check withdrew every cross-world rho comparison; the correlation is disclosed as not supported (4534).
sources: EXPERIMENT_LEDGER.md:4373-4377, 4407, 4422-4427, 4530-4534; cpu-angad weights_20261121/latch/value_all/value_all.csv, predinfo_20261122/

=== BRANCH F29 ===
title: Open-ended interpretability of holders and non-holders
dates: 2026-11-22 to 2026-11-23 (ledger 4381, 4383-4384, 4444-4460)
question: Do networks that hold a distinction share a mechanism (fixed points, non-normal dynamics, readout alignment) that non-holders lack?
prediction_before_data: not recorded (exploratory; "Every method checked on a planted case first", EXPERIMENT_LEDGER.md:4381)
result: holders do not share one mechanism (A2 fixed axis, rooms stationary decaying code, A3 rotating code) (4447); non-normality does not separate holders (4448); seeds agree on the data manifold (top-10 CCA 0.990-0.996) (4449); no replay, trained networks freeze in silence (4452); readout-alignment finding withdrawn as a ceiling artefact (4459); Y3 wall code rebuilds as rho rises with extended training (4456)
status: descriptive
instrument_known_answer: passed (12 planted tests on both hosts, EXPERIMENT_LEDGER.md:4444)
in_version_B: no
destination: later paper
reason: Holding mechanism and offline activity move out under ledger 134.
sources: EXPERIMENT_LEDGER.md:4444-4460; cpu-angad interp_20261122/summary.json, followup/followup_table.json

=== BRANCH F30 ===
title: Carpenter twin on M6 (repetition over experience)
dates: 2026-11-21 to 2026-11-21 (ledger 3599-3605, 3769-3777)
question: Does the between-compartment rate-map correlation of a predictive network fall over training when the compartment is identifiable, as grid maps do in rats (Carpenter et al. 2015)?
prediction_before_data: "Identifiability: at the final checkpoint the median r of matched_junction (room identifiable, bound 1.0) is below that of matched_none (bound 0.5) in all 5 seed pairs; and r falls over training in matched_junction" (project7_retention/predictions/T_carpenter_twin.json:59; frozen before measurement, content 06106ac3; author: registered design)
result: FAILED: final r_junction < r_none in 1 of 5 pairs (p = 0.969), difference +0.0014 [-0.0007, 0.0035]; r rises over training in 10 of 10 networks (rho 0.90-0.97); planted tests 10 of 10 passed (3770-3774)
status: failed
instrument_known_answer: passed (10 of 10 planted tests, EXPERIMENT_LEDGER.md:3774)
in_version_B: main.tex:772; supplementary.tex:1916
destination: main R5
reason: It is the registered animal comparison over experience: networks move toward repetition where rats separate, the R5 mismatch.
sources: EXPERIMENT_LEDGER.md:3599-3605, 3769-3777; project7_retention/predictions/T_carpenter_twin.json

=== BRANCH F31 ===
title: Faithful Carpenter twin (corridor start against ring control)
dates: 2026-11-21 to 2026-11-22 (ledger 3778, 3806-3809, 3937-3944, 4072, 4084, 4156)
question: With rodent-like paths and a corridor start that visits both rooms, do networks keep repetition without a path-integration module?
prediction_before_data: "Repetition persists without a path-integration module: the corridor-start networks end with r >= 0.95 in at least 8 of 10 seeds, and the refutation rule below is not met." (project7_retention/predictions/T_carpenter_faithful.json:49; frozen 2026-11-21 21:01:08Z; author: registered design)
result: not run: re-quote about $17.6 against the approved $4.6; compile route failed; "Carpenter faithful stays at about $17.6 uncompiled and does not run" (4072, 4156)
status: not run
instrument_known_answer: not run
in_version_B: no
destination: closed: uninformative
reason: Never run for cost; test 3 (F33) stands in for the question.
sources: EXPERIMENT_LEDGER.md:3937-3944, 4072, 4156; project7_retention/predictions/T_carpenter_faithful.json

=== BRANCH F32 ===
title: Colgin twin: does training history set remapping abruptness?
dates: 2026-11-21 to 2026-11-22 (ledger 3592-3598, 3779, 3803-3805, 3931-3935, 4259-4264)
question: Does training at two locations joined by a passage, against one location, make a predictive network change more abruptly across a morph series between two enclosures (Colgin et al.)?
prediction_before_data: "Colgin conjecture (location-driven): HL > 0 and Holm-adjusted p < 0.05 in both settings" (project7_retention/predictions/T_colgin_twin.json:116; frozen 2026-11-21 20:25:01Z; author: registered design)
result: setting B FAILED: stepness double > single in 6 of 10 pairs, p = 0.461, HL +0.0020 [-0.0221, 0.0365]; setting A not run; no orthogonalisation of square and circle (PV correlation 0.73 double, 0.76 single; Colgin CA3 0.03) (4260-4262)
status: failed
instrument_known_answer: failed (midpoint jump present in the views alone, stepness 0.313; Colgin criterion fires on ramps 99.8-100%, so a replacement criterion was used; EXPERIMENT_LEDGER.md:3780, 3932)
in_version_B: no
destination: supplement
reason: It is a registered animal-comparison failure (no pattern separation of distinct enclosures) that bears on R5 at the level of learning principles.
sources: EXPERIMENT_LEDGER.md:3592-3598, 3779, 3931-3935, 4259-4264; project7_retention/predictions/T_colgin_twin.json; cpu-angad twins_design_20261121/colgin_scores/score.json

=== BRANCH F33 ===
title: Test 3: Carpenter worlds with an exact position integrator as input
dates: 2026-11-22 to 2026-11-23 (ledger 4121, 4133-4140, 4157-4158, 4265-4271, 4583)
question: Does supplying self-motion position as input, so the room evidence need not be held, let the M6 network separate its two compartments?
prediction_before_data: "In matched_junction the integrator arm separates the rooms more than the yoked arm: the paired drop (r at step 0 minus r at the final checkpoint; integrator minus yoked) is positive." (project7_retention/predictions/T_integrator_carpenter.json:122; frozen 2026-11-22 08:31:15Z; author: registered design)
result: primary passes by its letter (9 of 10, p = 0.0107, median 0.023) but tracks the step-0 input difference; final r 0.978-0.980 in all four arms; room decoder integrator 0.577 -> 0.732, above yoked in 10 of 10; outcome "decode-but-repeat" chosen by the parent after scoring (4266-4269, 4583)
status: supported (by letter only; carried by the step-0 input difference)
instrument_known_answer: passed (gate v2: integrator room bound 1.0 and yoked bounds 1.0 and 0.5, EXPERIMENT_LEDGER.md:4157)
in_version_B: no
destination: supplement
reason: It shows repetition persists when the room is supplied as input, a control for the R5 repetition result and the R1 merge account.
sources: EXPERIMENT_LEDGER.md:4133-4140, 4157-4158, 4265-4271, 4583; cpu-angad T_integrator_scoring_20261122/summary_both.json cbbc8516

=== BRANCH F34 ===
title: Competing models: SR, successor features and CSCG on the same worlds
dates: 2026-11-21 to 2026-11-22 (ledger 3917-3928, 3958-3960, 4055-4065)
question: On the M6, rooms and A2 worlds, do successor-representation, successor-feature and clone-structured-graph models merge or separate look-alike places as the predictive RNN does?
prediction_before_data: not recorded
result: M6 between-room r: RNN 0.581 -> 0.978, SR on true states -0.024, SF one map 0.989 (3919); side accuracy RNN 0.526, CSCG 0.598, SR 1.000 (4057-4058); A2: RNN decodes 0.736 with repetition 0.849, CSCG 0.795 with repetition 0.086, oracle repetition 0.028 (4061-4062); trained RNNs end like an observation-based successor model (3924)
status: descriptive
instrument_known_answer: passed (9 of 9 and 11 of 11 ground-truth tests, EXPERIMENT_LEDGER.md:3918, 4056)
in_version_B: main.tex:921; supplementary.tex:1887
destination: main R1
reason: It is the competitor baseline for the fold and the repetition result (a structure learner separates where the RNN repeats), which R1.a and R5 require.
sources: EXPERIMENT_LEDGER.md:3917-3928, 4055-4065; cpu-angad competitors_20261121/matched/matched_table.csv

=== BRANCH F35 ===
title: Rate remapping in A2 compartments
dates: 2026-11-22 to 2026-11-22 (ledger 4126, 4151)
question: Is the A2 decode-but-repeat code a rate remapping of the compartment fields (Leutgeb et al. 2005)?
prediction_before_data: "In the trained networks the decoder units show rate remapping: P1, median FC of the decoder units >= 0.5 and above the median unit-shuffle FC of the same units" (project7_retention/predictions/T_rate_remap_A2.json:16; content 908f4ba8; author: registered design)
result: registered rule met in 5 of 5 trained networks AND in 5 of 5 untrained networks, so the test has no specificity; unregistered: decoder-unit rate difference 0.096 -> 0.539, field correlation 0.763 -> 0.593 (4151)
status: void (rule not specific)
instrument_known_answer: failed (untrained networks pass the registered rule, EXPERIMENT_LEDGER.md:4151)
in_version_B: no
destination: closed: uninformative
reason: The registered test passes on untrained networks and so cannot decide rate remapping.
sources: EXPERIMENT_LEDGER.md:4151; project7_retention/predictions/T_rate_remap_A2.json

=== BRANCH F36 ===
title: A3 repetition over training against Sun et al. 2025
dates: 2026-11-22 to 2026-11-22 (ledger 3679-3680, 4150, 4236, 4245, 4253-4256)
question: Does near-far repetition in A3 rise or fall over training, compared with the orthogonalisation over learning in mouse CA1 (Sun et al. 2025)?
prediction_before_data: not recorded (descriptive request, EXPERIMENT_LEDGER.md:3679-3680)
result: population repetition rises in all 4 worlds (cue_delay_0 +0.357 [0.247, 0.467] to cue_delay_20 +0.241), opposite to Sun et al. (4150); unit-set check: a decoder minority separates near from far over training (PV correlation falls by 0.49 to 0.87) while the population barely separates (-0.034 to -0.113); M6 merges in all active units (+0.528) and in the 50 most informative (+0.502) (4254-4256)
status: descriptive
instrument_known_answer: not run (decoder units are selected for the distinction, EXPERIMENT_LEDGER.md:4255)
in_version_B: no
destination: main R2
reason: It is the R2.e comparison of learning order with Sun et al. 2025 at the level of a learning principle, and it narrows the mismatch to the whole-population measure.
sources: EXPERIMENT_LEDGER.md:4150, 4253-4256; cpu-angad audit_20261121 a3_table.json, unit_sets_20261122/unit_sets_summary.csv 7da167d1

=== BRANCH F37 ===
title: S2 q curves: acquired then discarded?
dates: 2026-11-21 to 2026-11-22 (ledger 3727-3728, 4149, 4171, 4336)
question: Do S2 networks classed "never" first acquire the distinction and then discard it?
prediction_before_data: not recorded (classes fixed before computing, EXPERIMENT_LEDGER.md:3727)
result: rise_then_fall 26 of 45, fall 4, rise 6, flat 9 (4149); the "learned then lost" reading withdrawn because the classes come from the senses q curves, not the timing curves (4171); S2 L8 not measurable by the latch instrument, curve follow-up dropped (4336)
status: void (reading withdrawn; follow-up not measurable)
instrument_known_answer: failed (decoder q reads input-visible codes, EXPERIMENT_LEDGER.md:4585)
in_version_B: no
destination: closed: uninformative
reason: The reading was withdrawn and the causal follow-up could not be measured.
sources: EXPERIMENT_LEDGER.md:3727-3728, 4149, 4171, 4336; cpu-angad s2_curve_classes.json

=== BRANCH F38 ===
title: G3 originals and G5: predictive distance against view similarity and geodesic distance
dates: 2026-11-23 to 2026-11-23 (ledger 4551-4563)
question: In six G3 layouts and 21 G5 layouts, does training move the map toward predictive distance beyond view similarity and path distance?
prediction_before_data: registration gives a direction and no pass rule (EXPERIMENT_LEDGER.md:4551, 4558; G5_analysis_v1.json frozen before scoring; author: registered design)
result: G3 partial trained against step 0: lower in 6 of 6 worlds (-0.091 to -0.230); view control negative in 6 of 6 (4551, 4563); G5 AUC(-d_5) minus AUC(-geodesic): trained +0.045 [0.010, 0.079], step 0 +0.137, trained minus step 0 negative in 21 of 21 layouts; d_5 minus view similarity rises from -0.049 to +0.002 in 21 of 21 (4559-4561)
status: descriptive (direction holds on average at step 0 more than after training)
instrument_known_answer: not run (no planted metric code; geodesic ties favour d_5, EXPERIMENT_LEDGER.md:4559)
in_version_B: no
destination: main R3
reason: It decides whether spacing follows views or predictive distance (the R3 alternative), with step-0 baselines across 27 layouts.
sources: EXPERIMENT_LEDGER.md:4551-4563; cpu-angad geometry_G3_originals_20261123/, g5_auc_20261123/g5_auc_summary.json cca2a1c2

=== BRANCH F39 ===
title: Continual learning A -> B -> A (CL pilot and core)
dates: 2026-11-21 to 2026-11-23 (ledger 3618-3626, 3704-3708, 3715, 3946-3949, 3963, 4054, 4463-4472, 4510)
question: Which distinctions learned in world A survive training in world B, what predicts survival, and does erosion sit in the write or the hold?
prediction_before_data: "The section asks which distinctions a predictive learner keeps across sequential environments, and what predicts survival: input energy, value, identifiability, regime." and "Continual learning must add predictions that can fail, not a relabelling." (EXPERIMENT_LEDGER.md:3619-3624; 2026-11-21 17:52 UTC; author: owner); H1 falsifier "If the interval includes 0 or lies below 0, learning B does not remove A distinctions beyond continued-A drift in the new worlds." (project7_retention/predictions/T_CL_core.json:179; author: registered design)
result: pilot GO, D 0.056 [0.024, 0.089], 9 of 10 (4054); core: H1 SUPPORTED D 0.173 [0.073, 0.273], carried mostly by vision_C1; H2 and H3 CONTRADICTED; H4, H5 not supported; H6 savings 0.968 (saturated); H7 SUPPORTED; H_hold not separated (4464-4470, 4510)
status: partial
instrument_known_answer: failed (pilot's unit-permuted negative control failed its bar on floor, 0.2276 against chance 0.2501, EXPERIMENT_LEDGER.md:3963)
in_version_B: no
destination: later paper
reason: Continual learning moves out under ledger 134.
sources: EXPERIMENT_LEDGER.md:3618-3626, 3946-3963, 4054, 4463-4472, 4510; project7_retention/predictions/T_CL_pilot.json, T_CL_core*.json; cpu-angad T_CL_core_scoring/readings.json e5b39341

=== BRANCH F40 ===
title: Region data DANDI 000447: memory-held distinctions in CA1 and PFC
dates: 2026-11-21 to 2026-11-21 (ledger 3711, 3719, 3783-3801, 3883-3896)
question: Do CA1 and PFC trajectory splitters and arm repetition in DANDI 000447 carry memory-held distinctions beyond the measured behaviour, as an animal anchor for a region comparison?
prediction_before_data: "Kinsky 2020-style Poisson GLM splitters with lateral, speed and direction covariates; neural against behaviour decoding, bootstrap per rat" (EXPERIMENT_LEDGER.md:3797-3798; reading rule regions_20261122/reading_rule.json 2026-11-21 19:16:43Z; author: registered design; exploratory, sessions already seen)
result: uncontrolled splitters confounded (behaviour-only decoder 0.90 inbound, 0.64 outbound) (3790); controlled: CA1 and PFC outbound no evidence beyond behaviour (R1 1 of 5 and 0 of 5); inbound not established; repetition not established (2 of 5 rats) (3886-3892); DANDI 000447 cannot anchor the comparison (3895)
status: failed (no evidence beyond behaviour)
instrument_known_answer: passed (synthetic gates G1-G4; 12 of 12 planted tests; EXPERIMENT_LEDGER.md:3788, 3884)
in_version_B: no
destination: closed: null worth reporting
reason: Valid gates and a behaviour-controlled null show that the published splitter signal here is not shown beyond behaviour; it does not develop R1-R5.
sources: EXPERIMENT_LEDGER.md:3783-3801, 3883-3896; cpu-angad ~/symm/results/project7/regions_20261122/controlled/verdict.json

=== BRANCH F41 ===
title: Two-module hippocampus-PFC model
dates: 2026-11-21 to 2026-11-22 (ledger 3640-3641, 3745-3749, 3819-3824, 3846-3855, 4068-4069, 4134)
question: Does a predictive hippocampal module paired with a PFC actor module change which distinctions are kept in closed-loop tasks?
prediction_before_data: not recorded
result: model built and tested (10 of 10 tests; bandit 100% and cued T-maze 99.8-100% of optimal) (3745-3746); batched benchmark 89.0 ms per network-update at S = 10 (target 176, PASS) (4068); the rooms_goal experiment deferred and its budget released (4134)
status: not run
instrument_known_answer: not applicable
in_version_B: no
destination: closed: uninformative
reason: Built and benchmarked, never trained on a scientific question.
sources: EXPERIMENT_LEDGER.md:3745-3749, 3819-3824, 3846-3855, 4068-4069, 4134; project7_retention/twomodule/

=== BRANCH F42 ===
title: Rich world: discrete-pose export of the rearing raycaster
dates: 2026-11-21 to 2026-11-21 (ledger 3710, 3717, 3864-3874, 4000-4011)
question: Can a richer visual world with an exact oracle supply matched pairs that separate input energy, value and delay?
prediction_before_data: not recorded
result: oracle reproduces observer.py to 2.4e-13 (3866); energy estimator retracted for selection bias (4001); no pair separates energy from value; one clean value-only pair (far_60 vs mixed_116); PARKED, no training (4011)
status: not run
instrument_known_answer: passed (oracle reproduction to 2.4e-13, EXPERIMENT_LEDGER.md:3866)
in_version_B: no
destination: closed: uninformative
reason: Parked before training; it belongs to the rearing and development program (next paper).
sources: EXPERIMENT_LEDGER.md:3864-3874, 4000-4011; cpu-angad ~/symm/results/project7/rich_world_20261122/

=== BRANCH G01 ===
title: Belief modes kept by loss value, and the cross-mode cost of a raised cue weight
dates: 2026-11-23 to 2026-11-24 (EXPERIMENT_LEDGER.md:4590-4632)
question: Are the ideal-observer belief directions a network keeps ordered by their value to its own loss, and does raising one cue weight cost the retention of other modes?
prediction_before_data: "A3 (competition): modes carried by columns whose weight does not rise lose gain when the cue weight rises." (EXPERIMENT_LEDGER.md:4599; written 2026-11-23; author: registered design, after the loss-arm rho was known)
result: A1 failed (wall 0.072 [0.026, 0.117], mode-null p 0.30; odour 0.152, p 0.16); A2 not supported; A3 holds:
  non-cue modes fall -0.069 [-0.089, -0.050], 51 of 51 (wall) and -0.112, 49 of 49 (odour); step-0 change 0.000; no
  shared memory limit, non-cue gain still rises to 320k updates (L 39, EXPERIMENT_LEDGER.md:4624-4628)
status: partial (A1 failed, A2 not supported, A3 supported)
instrument_known_answer: passed (planted top-m, random-m, perfect and memoryless filters, EXPERIMENT_LEDGER.md:4602); low power stated (planted weak filter reads 0.15, p 0.09, line 4624)
in_version_B: no
destination: later paper
reason: value and loss-weight laws of retention are out of scope (R1-R5 program section c).
sources: EXPERIMENT_LEDGER.md L 39; project7_retention/analysis/manifold/belief_modes.py; cpu-angad ~/symm/results/project7/manifold_20261123/A

=== BRANCH G02 ===
title: Learning clock per mode and optimiser normalisation
dates: 2026-11-24 (EXPERIMENT_LEDGER.md:4646-4653)
question: Does log learning time of each mode fall with log value, and does RMSprop second-moment normalisation explain the slowdown of non-cue modes?
prediction_before_data: not recorded (followup_design.json 96852850 was frozen before computation, line 4646, but no direction is quoted in the ledger)
result: log T on log value -0.410 [-0.432, -0.388] (wall), -0.365 [-0.378, -0.352] (odour), n = 12 seeds; null p 0.0033;
  value equals variance under the unweighted loss; delay not identified; non-cue time factor 1.218 and 1.501 (parent);
  sqrt second moment of W 1.51 and 1.72 arm over original (L 39, lines 4647-4652). Later (RESULTS_AND_IDEAS 10.18 citing L 98)
  SGD and Adam keep the non-cue loss, so RMSprop is withdrawn as necessary cause.
status: partial
instrument_known_answer: not run (T50 censored fit recomputed by parent, line 4646; no planted learning-time check recorded)
in_version_B: no
destination: later paper
reason: learning-speed law of modes is a value/delay branch outside R1-R5.
sources: EXPERIMENT_LEDGER.md L 39 follow-up; logs/parent_d.py, parent_e.py; project5_symmetry/RESULTS_AND_IDEAS.md 10.18 principle 3

=== BRANCH G03 ===
title: Sheet geometry of held latent classes (analysis B) and the S2 hold question
dates: 2026-11-23 (EXPERIMENT_LEDGER.md:4604-4644)
question: Is a hold that the class-mean code misses carried by a pose-specific normal sheet separation that decays slowly?
prediction_before_data: "B2: normal, pose-specific separation relative to within-sheet spread ranks the networks' rho better than the class-mean code does" (EXPERIMENT_LEDGER.md:4607; written 2026-11-23; author: registered design)
result: B1 statistic holds (shared fraction 0.179 rooms against 0.757 A2) but the explanation is not supported; B2 FAILED
  (wall 0.930 against 0.948, difference -0.018 [-0.033, 0.002], n = 27); B3 FAILED at clause ii; S2: no trained network
  holds the cue class (best 0.537 against 0.5; step 0 up to 0.753) (L 39, lines 4636-4641)
status: failed
instrument_known_answer: failed then corrected (transport planted check 1 of 11 failed, bar error, line 4615); sheet measure contains input history at step 0 (line 4637)
in_version_B: no
destination: closed: uninformative
reason: the sheet instrument does not beat the class-mean code and adds no claim (parent reading, line 4644).
sources: EXPERIMENT_LEDGER.md L 39 B; project7_retention/analysis/manifold/sheets.py; cpu-angad manifold_20261123/B

=== BRANCH G04 ===
title: Predicted against received senses: does being a loss target bring a sense into the state?
dates: 2026-11-24 (EXPERIMENT_LEDGER.md:4663, 4741-4749)
question: With the same inputs, does predicting a sense (not only receiving it) raise its drive in the recurrent state and its share of the place code?
prediction_before_data: "Prediction: modality drive (F2) and the sense's contribution to place coding (F3) rise with the sense's weight in the loss and are near the step-0 value in the input-only arms." (EXPERIMENT_LEDGER.md:4663; written 2026-11-24; author: registered design)
result: drive predicted / input / step 0: Y3 odour 0.00108 / 0.00003 / 0.00088 (n = 8), Y3 floor 0.00855 / 0.00000 /
  0.00326 (n = 8); nine of ten primary tests pass Holm; frozen expectation "input-only stays near step 0" FAILED in 4 of
  5 contrasts (input-only ends below step 0); effect is being a loss target (horizon 0 included), not predicting the
  future (L 40 F, lines 4742-4744)
status: partial
instrument_known_answer: not run (no planted drive code recorded; within-state shuffle null only, line 4661)
in_version_B: no
destination: supplement
reason: shows the objective, not the input, puts a sense into the state (R1 objective source); n = 3 cells and RMSprop scope.
sources: EXPERIMENT_LEDGER.md L 40 F; analysis/features/; cpu-angad coverage_20261124/F

=== BRANCH G05 ===
title: Unit-type census, trained against step 0, over 435 networks
dates: 2026-11-24 (EXPERIMENT_LEDGER.md:4660, 4748)
question: Which unit types (place, head direction, border, grid) are present after training and at step 0?
prediction_before_data: "Expectation from the 120 fold networks: many place units, few head-direction, no grid. A step-0 count equal to the trained count means the type is not learned." (EXPERIMENT_LEDGER.md:4660; written 2026-11-24; author: registered design)
result: place units rise in 87 of 87 worlds (step 0 at the 5% null rate except A1); head-direction units at the null
  rate; border units fall in Y3, M6, N3b, N1 and rise in G1 only; grid units below the null rate (L 40 F1, line 4748)
status: supported
instrument_known_answer: not run (shuffle null only; unit_battery.py); contrast with L 58 per-unit shift null, which finds place tuning at step 0 in 0.742-0.876 of units
in_version_B: main.tex:248 (place units, "untrained networks have many too")
destination: supplement
reason: supports R2 at the unit level, but its pooled place criterion disagrees with L 58 by 7.6 to 40.6 times.
sources: EXPERIMENT_LEDGER.md L 40 F1; analysis/features/unit_battery.py

=== BRANCH G06 ===
title: Unimodal maps (one sense kept)
dates: 2026-11-24 (EXPERIMENT_LEDGER.md:4662, 4747)
question: Does a single kept sense support a place map when the others are replaced?
prediction_before_data: not recorded (F3 is defined, no expectation stated, line 4662)
result: only vision alone keeps a map (Y3 about 0.10 against 0.15-0.24 full; M6 0.11 against 0.46); other senses at
  most 0.008; keep-only inputs are off-distribution, vision loss up to 62 times (L 40 F3, line 4747)
status: descriptive
instrument_known_answer: not run
in_version_B: no
destination: closed: uninformative
reason: off-distribution stress test; the ledger calls it a stress test, not a measurement.
sources: EXPERIMENT_LEDGER.md L 40 F3

=== BRANCH G07 ===
title: Goal-distance readout against predictive-distance geometry (G7)
dates: 2026-11-24 (EXPERIMENT_LEDGER.md:4666, 4710)
question: Does a sharper predictive-distance geometry give a better goal-distance readout?
prediction_before_data: "G7 as registered (analysis only): readout of goal distance against the partial of D_5" (EXPERIMENT_LEDGER.md:4666; written 2026-11-24; author: registered design; direction from the earlier registration, not quoted here)
result: FAILED: Spearman -0.166 (n = 555 trained), interval [-0.379, 0.061] over 96 world conditions; step 0 -0.313;
  readout rises with training (0.955 against 0.415) while the partial falls (0.275 to 0.163) (L 40 G, line 4710)
status: failed
instrument_known_answer: not run
in_version_B: no
destination: closed: null worth reporting
reason: a registered predictive-geometry-to-function link failed with valid readouts; it informs the SR-geometry literature.
sources: EXPERIMENT_LEDGER.md L 40 G; cpu-angad coverage_20261124/G (parent_chk.py)

=== BRANCH G08 ===
title: Field size against scene correlation (G4 and L 43)
dates: 2026-11-24 (EXPERIMENT_LEDGER.md:4711, 4717-4721)
question: Does place-field size follow the autocorrelation length of the views rather than arena size?
prediction_before_data: "If field size follows scene correlation, area rises with length across textures within a geometry and policy (paired by seed), with step 0 flat." (EXPERIMENT_LEDGER.md:4719; written 2026-11-24; author: registered design)
result: G4 bar met (Spearman 0.943, p 0.0083) but length and side correlate 0.943, confounded (line 4711); L 43 VOID
  in 4 of 6 families (lengths differ 4-7%); length alone does not explain areas (line 4721)
status: void
instrument_known_answer: not run
in_version_B: no
destination: closed: uninformative
reason: design confounded (G4) and void (L 43); no separation of scene correlation from arena size.
sources: EXPERIMENT_LEDGER.md L 40 G, L 43; G4 code (path not recorded)

=== BRANCH G09 ===
title: Networks against boundary-vector, predictive and successor codes (G1, G2)
dates: 2026-11-24 (EXPERIMENT_LEDGER.md:4667-4668, 4712-4713)
question: Is the trained code closer to a predictive code than to a boundary-vector-cell (BVC) or successor code of the same box?
prediction_before_data: not recorded (comparison "registered and not run" earlier, line 4667; the direction is not quoted in L 40)
result: G1 networks lie between codes (elongation log2 1.687 trained, 0.822 step 0, BVC 2.114, predictive 1.345);
  G2 direction FAILED: predictive 0.631, BVC 0.737, successor 0.652; predictive minus better -0.106 [-0.118, -0.094];
  training moves the matrices toward the BVC model (L 40 G, lines 4712-4713)
status: failed
instrument_known_answer: not run (predictive code has no unit above threshold, measure undefined for it, line 4712)
in_version_B: no
destination: main R1
reason: this is the only BVC comparison in the record and it favours BVC; R1.a must redo it on the R1 metrics.
sources: EXPERIMENT_LEDGER.md L 40 G; cpu-angad coverage_20261124/G

=== BRANCH G14 ===
title: Compartment identity against time since entry in rats (Harland 2017), workstream H
dates: 2026-11-24 (EXPERIMENT_LEDGER.md:4686-4689, 4723-4729)
question: Does compartment identity in CA1 firing change with time since entry, at matched local position, as it does in the networks?
prediction_before_data: "(a) falls toward its floor in sham parallel and not in sham radial: supports a decay of identity; (b) flat or rises in sham parallel: favours path integration or hidden-state accounts, and the network decline has no animal counterpart here" (EXPERIMENT_LEDGER.md:4688; written 2026-11-24; author: registered design)
result: outcome by the frozen rule NONE of the four; identity strength stays near 1 in all seven parallel trajectory
  rats (late alpha 0.73-1.08); sham 5409 0.88-0.82, 5414 1.13-0.94; a four-way decoder falls (5409 0.53 to 0.45; 5414
  0.76 to 0.57); networks, same estimator, 0.24 in the first bin then -0.10 to -0.01 (L 41 H, lines 4724-4727)
status: partial (no registered outcome assigned; direction against the networks)
instrument_known_answer: passed (planted constant and 5 s decaying codes recovered at real yields; first planted run failed the drift null in 5414 and a slow-gain term was added before any real score, line 4724)
in_version_B: no
destination: main R5
reason: the holding half of R5; the two measures disagree, two sham rats only, so R5.f recount and R5.d Duvelle are needed.
sources: EXPERIMENT_LEDGER.md L 41 H; cpu-angad coverage_20261124/H/rats_main.csv; /mnt/data/manasvenkatasairavulapalli/symm_cosyne/harland2017/raw

=== BRANCH G15 ===
title: Decoder against twin-swap causal curve by place in translated rooms (P1)
dates: 2026-11-24 (EXPERIMENT_LEDGER.md:4692, 4761-4762, 4767)
question: Does the causal effect of the room outlast the decoder (a probe failure), and where in the maze is the room held and used?
prediction_before_data: "If the causal effect stays after the decoder reaches its floor, "over-folding" names a probe failure and the label goes. Expectation from the cohort networks: causal minus decoder near 0.38 at lags 21 to 30." (EXPERIMENT_LEDGER.md:4692; written 2026-11-24; author: registered design)
result: probe-failure outcome did NOT occur; interior decoder 0.974, 0.656, 0.262, 0.055, -0.014 at lags 4-10 to 31-50;
  door decoder 0.997 to 0.264; corridor arm 0.997-0.972 through lag 50; on the same states causal minus decoder is
  -0.227 [-0.271, -0.184], not +0.38; 99.2% of interior steps give the same ideal forecast for both rooms (L 41 P,
  lines 4761-4762)
status: failed (the expectation failed; the place-dependent reading was later blocked, L 50 line 4851)
instrument_known_answer: failed (planted gate missed one bar, |rho - F| 0.056 against 0.05, scored anyway, line 4760)
in_version_B: no (the place table and door lag curve were removed from version B, L 50 line 4857)
destination: supplement
reason: establishes the prediction-only room loss that R4 contrasts against; its place reading is refused (L 50).
sources: EXPERIMENT_LEDGER.md L 41 P; cpu-angad coverage_20261124/P/p1_ranges.csv

=== BRANCH G16 ===
title: Two clocks (view against belief) as a learning result
dates: 2026-11-24 (EXPERIMENT_LEDGER.md:4763)
question: Do trained networks hold belief on a slower clock than view, as a learned dissociation?
prediction_before_data: not recorded
result: trained 16.7 (view) against 32.6 (belief), ratio 1.95; a leaky integrator of raw inputs gives 2.04, echo-state
  1.6-1.9; "The dissociation is NO evidence about learning. The claim is withdrawn as a novelty." (L 41 P, line 4763)
status: failed
instrument_known_answer: failed (untrained reference codes reproduce the effect)
in_version_B: no
destination: closed: null worth reporting
reason: an input-only filter reproduces the two-clock ratio; this guards against the same claim elsewhere.
sources: EXPERIMENT_LEDGER.md L 41 P; cpu-angad coverage_20261124/P/clocks_per_code.csv

=== BRANCH G17 ===
title: Current-input limit and the history gap (P2, L 41 review, L 53 resolution)
dates: 2026-11-24 to 2026-11-25 (EXPERIMENT_LEDGER.md:4680, 4764, 4895-4897)
question: Do trained networks separate twin poses beyond what their current input allows, and how much of the input-to-history gap do they recover?
prediction_before_data: "Expectation: trained networks exceed the limit in C1 axis, C1 const and C4 flip; step 0 not known." (EXPERIMENT_LEDGER.md:4693; written 2026-11-24; author: registered design)
result: L 41 found supplement Eq. 1 is not an upper limit (Table S5: C4 flip 0.750 against networks 0.917) (line 4680);
  after the decoder audit (half the orbits held out understated networks) the path-held-out share of the gap is C1 axis
  0.943 [0.939, 0.946], C2 flip 0.754 [0.737, 0.770], C4 flip 0.847; every network exceeds its input limit, full-heading
  cells included; n = 10, 10, 10, 10, 10, 10, 8, 8 (L 53, line 4897)
status: supported
instrument_known_answer: passed (exact forward-filter reference; decoder defect found by audit D1 and replaced, line 4895)
in_version_B: main.tex:423-429 (table of input limit, network and share)
destination: main R1
reason: the part of the quotient geometry beyond the current input; the core R1 number.
sources: EXPERIMENT_LEDGER.md L 41, L 53; project5_symmetry/analysis/history_gap_path_only.py; project5_symmetry/Report/data/history_gap_path_only.json

=== BRANCH G18 ===
title: Field repetition at step 0, silencing of heading, and the Calton 2003 comparison (P3)
dates: 2026-11-24 (EXPERIMENT_LEDGER.md:4682, 4694, 4765-4766)
question: Is field repetition present before training, and how does silencing the heading input change repetition and directionality?
prediction_before_data: "Calton 2003 reports that directional modulation rises; no expectation for networks." (EXPERIMENT_LEDGER.md:4694; written 2026-11-24; author: registered design)
result: repetition step 0 to trained: translated 0.903 to 0.997, rotated 0.713 to -0.201, four rooms 0.832 to 0.993
  (replicate set, 24 of 24 step-0 checkpoints rebuilt); silencing: rotated repetition -0.200 to 0.939 only above
  fraction 0.6; networks become less directional (mean vector length 0.314 to 0.058, 10 of 10), opposite in sign to
  Calton 2003 (abstract only) (L 41 P, lines 4765-4766)
status: descriptive
instrument_known_answer: not run (repetition classifier validated elsewhere, L 2.15)
in_version_B: main.tex:157 (step-0 repetition 0.903 and 0.713)
destination: main R2
reason: step-0 repetition is R2 evidence; the Calton sign mismatch belongs with R5.i as a stated mismatch.
sources: EXPERIMENT_LEDGER.md L 41 P; cpu-angad coverage_20261124/P

=== BRANCH G19 ===
title: Objective or search: does prediction alone fail to find the room memory? (Q, L 42 and L 52)
dates: 2026-11-24 to 2026-11-25 (EXPERIMENT_LEDGER.md:4701-4707, 4884-4889)
question: Is the room discarded because prediction does not pay for it (objective) or because training does not find a solution that would lower the prediction loss (search)?
prediction_before_data: "Lower: prediction alone would gain from the memory and does not find it (search). Equal: the network keeps the room without using it for views (objective silent). Higher elsewhere: the report head costs prediction." (EXPERIMENT_LEDGER.md:4706; written 2026-11-24; author: registered design)
result: 387 networks, 0 failed; report networks lower the view loss on movement-affected steps (0.8% arm -5.82e-4
  [-1.06e-3, -1.05e-4]) and raise it on rest steps in 6 of 6 seeds; whole loss higher in every arm; "Search failure"
  is not supported; Q1 cannot tell a leak from a hold (passive trace T = 5 gives the same fit) (L 52, lines 4886-4888)
status: partial (search not supported; head cost and memory cost not separated)
instrument_known_answer: failed for Q1 (a passive leaky trace reproduces the write-and-hold fit, line 4888)
in_version_B: no
destination: later paper
reason: mechanism of the room loss under prediction, moved out by ledger 134.
sources: EXPERIMENT_LEDGER.md L 42, L 52; cpu-angad robust_20261124/check/parent_Q/q3.py

=== BRANCH G20 ===
title: Basin test (random against report-solution starts, horizons 5 and 50)
dates: 2026-11-24 to 2026-11-25 (EXPERIMENT_LEDGER.md:4707, 4889)
question: Does prediction alone keep the room when started from a report solution, at horizons 5 and 50?
prediction_before_data: not recorded
result: not run; needs a quote; at k = 5 weakly informative (gain 0.6% of the loss); estimated 1.6-4.3 GPU-hours (L 52, line 4889)
status: not run
instrument_known_answer: not applicable
in_version_B: no
destination: later paper
reason: room-loss mechanism; T-B (L 76) answered the related withdrawal question.
sources: EXPERIMENT_LEDGER.md L 42, L 52

=== BRANCH G21 ===
title: Matched-pair multiverse of the central contrast (X1, with the training-noise arm)
dates: 2026-11-24 to 2026-11-25 (EXPERIMENT_LEDGER.md:4735, 5114-5119, 5272)
question: Does the flip-over-axis separation hold across decoders, splits, path banks and evaluation noise?
prediction_before_data: "Expectation: complete separation in C2 in every specification with a decoder that passes its planted check; C1 difference below 0.02." (EXPERIMENT_LEDGER.md:4735; written 2026-11-24; author: registered design)
result: C2 complete separation 480 of 480 split-level specifications (difference 0.397-0.488); C4 480 of 480; C1
  criterion that counts against FIRES (42 of 480, 8.75%, bar 5%), split-averaged C1 difference at most 0.0088;
  training-noise arm C2 240 of 240, C1 55 of 720 over both (L 71 line 5115-5117; L 77 line 5272)
status: supported (C2, C4); failed (C1 clause)
instrument_known_answer: passed for six decoders; failed for kNN-15 and the MLP, which were excluded (line 5114)
in_version_B: no
destination: main R1
reason: robustness of the R1 headline contrast to readout choice, which three reviewers ask for.
sources: EXPERIMENT_LEDGER.md L 44 X1, L 71, L 77; cpu-angad robust_20261124/X1/scores/scores_long.csv

=== BRANCH G22 ===
title: Two-room repetition multiverse and the reference-frame check (X2, L 61 correction 4, L 62)
dates: 2026-11-24 to 2026-11-25 (EXPERIMENT_LEDGER.md:4736, 4957, 4964-4965)
question: Does field repetition exceed in translated over rotated rooms in every analysis specification, and in which reference frame?
prediction_before_data: "Expectation: translation above rotation in every specification." (EXPERIMENT_LEDGER.md:4736; written 2026-11-24; author: registered design)
result: translation exceeds rotation in 48 of 48 specifications in both network sets, smallest gap 0.553; rotated value
  from -0.157 to 0.312; frame check: rotated compass frame 0.836 [0.778, 0.888], half-turn frame -0.144 (top 100
  units); all units 0.724 and 0.306 (L 62, lines 4964-4965; L 61, line 4957)
status: supported (translation above rotation); the "no repetition in rotated rooms" sentence fails over all units
instrument_known_answer: passed (35 of 36 planted checks; the failure is a faulty planted world, line 4964)
in_version_B: main.tex:146 (0.836 compass frame)
destination: main R5
reason: network side of the repetition comparison with rats; frame dependence is reviewer item R5.h.
sources: EXPERIMENT_LEDGER.md L 44 X2, L 61, L 62; analysis/rotated_room_frames.py, rotated_room_frames_allunits.py

=== BRANCH G23 ===
title: Order of separation against exact worth (X3)
dates: 2026-11-24 to 2026-11-25 (EXPERIMENT_LEDGER.md:4737, 4940)
question: Does separation time of look-alike places fall with the exact predictive worth of the distinction, beyond the input difference?
prediction_before_data: "Contrary record stated in advance: the registered payoff and horizon tests in the timed worlds failed, so a pooled relation may be absent." (EXPERIMENT_LEDGER.md:4737; written 2026-11-24; author: registered design)
result: registered sentence refused: half time does not fall with worth (pooled partial -0.132, bar -0.3; cohort
  -0.003); amount of separation goes with worth post hoc (partial 0.490, 297 rows); 12 L4d networks under the owner's
  hold are in the pooled rows, so nothing is adopted (L 59, line 4940; L 53, line 4894)
status: failed
instrument_known_answer: not run
in_version_B: no
destination: later paper
reason: value law of separation, out of scope; contaminated by L4d rows until removed.
sources: EXPERIMENT_LEDGER.md L 44 X3, L 53, L 59

=== BRANCH G24 ===
title: Door effect and memory subspace on fresh paths (X4)
dates: 2026-11-24 to 2026-11-25 (EXPERIMENT_LEDGER.md:4738, 4939)
question: Does the published door effect survive fresh paths and matching on steps inside rooms, and is the removed subspace room-specific?
prediction_before_data: "Expectation: door effect positive at lags 11 to 25, near zero above 25; W removal costs more than random removal under both decoders." (EXPERIMENT_LEDGER.md:4738; written 2026-11-24; author: registered design)
result: published strata 0.217 [0.190, 0.244] (8 of 8); matched on room steps 0.030 [-0.012, 0.071], 14% of the
  published size, undecided; removing the 20-23 dimensional subspace drops room accuracy 0.983 to 0.501 against 0.966
  random; a same-room-history subspace removes the planted room too, so "room specific" is not supported (L 59, line 4939)
status: failed (the published door effect is mostly unmatched history)
instrument_known_answer: failed (the subspace removal also removes a planted room, line 4939)
in_version_B: no (cut from the new main text, line 4939)
destination: closed: null worth reporting
reason: retracts the earlier door-effect claim; the correction must be stated because version A printed it.
sources: EXPERIMENT_LEDGER.md L 44 X4, L 59; cpu-angad robust_20261124/X4

=== BRANCH G25 ===
title: Loss-weight arms over the full lag curve (X5)
dates: 2026-11-24 to 2026-11-25 (EXPERIMENT_LEDGER.md:4739, 4894)
question: Are the wall and odour loss-weight retention effects robust over lags and anchor choices?
prediction_before_data: "Expectation from the confirmed analysis: wall L and E robust over lags, odour L dependent on lag." (EXPERIMENT_LEDGER.md:4739; written 2026-11-24; author: registered design)
result: ran, not read: the causal-ratio rule is disputed by the code audit; "its result is not to be read before a rule-D rerun" (L 53, line 4894; L 71, line 5125)
status: void
instrument_known_answer: failed (audit disputes the donor rule in four-class worlds, line 4894)
in_version_B: no
destination: closed: uninformative
reason: unread under a disputed rule; value branch is out of scope anyway.
sources: EXPERIMENT_LEDGER.md L 44 X5, L 53

=== BRANCH G26 ===
title: Emergence atlas: what appears when during predictive training (L 45, L 56, L 58)
dates: 2026-11-24 to 2026-11-25 (EXPERIMENT_LEDGER.md:4769-4785, 4918, 4930-4935)
question: Which properties are absent at step 0 and present after training, in which order, and what predicts their timing?
prediction_before_data: "Expectations are weak; the order place, then separation, then history use, then causal use is a guess and may fail." (EXPERIMENT_LEDGER.md:4784; written 2026-11-24; author: registered design; numeric predictions in robust_20261124/EM/confirm_registration.json)
result: stage 2 on cohort seeds 25-29: HOLD R1, R2, R3, S1, S3, S4, S5, S6, S8, S9; FAIL S2, S7; Holm R3 1.83e-4; place
  tuning at step 0 in 0.742-0.876 of units in 70 of 70 networks by each unit's shift null; pooled place fraction 0.030-
  0.104 at step 0, 0.666-0.990 final; "The word EMERGE is not allowed for any property"; no order supported (L 58,
  lines 4932-4933)
status: partial
instrument_known_answer: passed for the planted null definitions (sharpness read on bounded and unbounded scales, line 4773); the two place criteria disagree by 7.6 to 40.6 times (line 4933)
in_version_B: main.tex:248 ("untrained networks have many too")
destination: main R2
reason: the strongest R2 evidence that structure is present at step 0; it also refuses every emergence-order claim.
sources: EXPERIMENT_LEDGER.md L 45, L 56, L 58; cpu-angad robust_20261124/EM/confirm_verdicts.json; SP/robust/EM_SYNTHESIS.md

=== BRANCH G27 ===
title: Room decoding at the door after steps inside a room (R1 returned states, L 46 and L 50)
dates: 2026-11-24 to 2026-11-25 (EXPERIMENT_LEDGER.md:4787-4795, 4851, 4857)
question: At matched cell, heading, room and lag, is the room lost after steps inside a room and kept without them?
prediction_before_data: "(a) place-gated: the interior group decodes lower by 0.2 or more (scaled) and the interior rate is at least twice the arm rate, interval excluding 1" (EXPERIMENT_LEDGER.md:4790; written 2026-11-24; author: registered design)
result: 2,706 door states per group, 8 networks: 2 x accuracy - 1 = 0.872 with no interior step against -0.006 with at
  least 10 (difference 0.878; minimum network 0.769); leaky integrator 0.720 against 0.521; step 0 0.041 against 0.016;
  outcome (a) fires at the door only; "place-gated" refused; R2-R4 name no outcome (L 50, line 4851)
status: supported (matched-history contrast); the place reading is refused
instrument_known_answer: passed for references (leaky integrator and step 0 run through the same pipeline, line 4851)
in_version_B: main.tex:468; supplementary.tex:1935
destination: main R4
reason: the prediction-only room loss that R4's report geometry is compared with; ledger 134 keeps the room loss as a result.
sources: EXPERIMENT_LEDGER.md L 46, L 50; cpu-angad robust_20261124/check/parent_RH/p.py; SP/robust/RH_SYNTHESIS.md

=== BRANCH G28 ===
title: What symmetric inputs hide: the corrected theorem (F0, theory task T1)
dates: 2026-11-24 (EXPERIMENT_LEDGER.md:4804-4807)
question: What exactly does an invariant heading signal hide from an exact observer in symmetric arenas?
prediction_before_data: not recorded (a check of theory task T1)
result: PASSED: start-relative ceiling exactly 1 at 200 of 200 steps in C2 and C4 axis and const; own enumeration of
  331,776 paths: half-turn member 0.5000000000, start-relative member 1.0000000000; "The theorem printed in versions A
  and B is false as worded"; what the inputs hide is one group element for the whole path; across-path statistics have
  the same limit for folded and unfolded codes (L 47, lines 4805-4807)
status: supported
instrument_known_answer: passed (exact enumeration, own program parent_bf.py)
in_version_B: main.tex:100, 460 (exact observer; 0.8133 and 0.593)
destination: main R1
reason: the corrected lemma that defines what R1 can and cannot claim; it removes "fold forced by the theorem".
sources: EXPERIMENT_LEDGER.md L 47 F0; scratchpad/robust/parent_F0; scratchpad/robust/science/panel_result.json

=== BRANCH G29 ===
title: Within-path fold index (K1)
dates: 2026-11-24 to 2026-11-25 (EXPERIMENT_LEDGER.md:4810, 4854, 4916, 4955)
question: Within one path, do states at a place and at its twin coincide under axis and const signals, beyond a memoryless code?
prediction_before_data: "A: index below 0.1 in at least 9 of 10 axis and 9 of 10 const networks in every" (EXPERIMENT_LEDGER.md:4810, line truncated in the ledger text; written 2026-11-24; author: registered design)
result: VOID (flip index 0.385 at lags 10-25, bar 0.4); axis and const index below 0.1 at every bin from lag 10 in 20
  of 20; start-relative member 0.712 against memoryless 0.705; leaky and echo-state codes 0.806 and 0.862; parent
  recompute reproduces; L 61 correction 2: a memoryless function has index 0 by construction, so the index cannot
  separate a fold from a short memory (L 50 line 4854; L 56 line 4916; L 61 line 4955)
status: void
instrument_known_answer: failed (the all-pairs index cannot distinguish a fold from a short memory, line 4955)
in_version_B: no
destination: supplement
reason: a disclosed instrument failure for R1; R1.b replaces it with a causal-state ratio.
sources: EXPERIMENT_LEDGER.md L 47 K1, L 50, L 56, L 61; scratchpad/geom/k1_parent.py; cpu-angad robust_20261124/K/K1

=== BRANCH G30 ===
title: Captured-share certificate of a held label (K2)
dates: 2026-11-24 to 2026-11-25 (EXPERIMENT_LEDGER.md:4811, 4917)
question: Is captured share of the loss a valid measure of a held label?
prediction_before_data: not recorded (purpose: "decide whether captured share is a valid measure of a held label", line 4811)
result: captured share rejected; S_cell not supported (fails the same graded case); R_c the only survivor (L 56, line 4917)
status: failed
instrument_known_answer: failed (graded known case)
in_version_B: no
destination: closed: uninformative
reason: instrument rejected; superseded measures in L 52 shares.
sources: EXPERIMENT_LEDGER.md L 47 K2, L 56

=== BRANCH G31 ===
title: Exact checks of room-step shares and repetition on resolved steps (K3)
dates: 2026-11-24 to 2026-11-25 (EXPERIMENT_LEDGER.md:4812, 4917)
question: What share of room steps precede the first differing view, and does field repetition hold on steps where the exact observer is certain?
prediction_before_data: "sentence A only above 0.8 in the holding networks on resolved steps, sentence B only below 0.3 at lags where prediction-only networks stay above 0.8, otherwise no sentence" (EXPERIMENT_LEDGER.md:4812; written 2026-11-24; author: registered design)
result: 0.8133 and 0.5934 confirmed; repetition verdict none; N10 not tested by its bar (L 56, line 4917)
status: partial
instrument_known_answer: passed (exact computation)
in_version_B: main.tex:460
destination: supplement
reason: exact reference numbers for the rooms; no new claim.
sources: EXPERIMENT_LEDGER.md L 47 K3, L 56

=== BRANCH G32 ===
title: Door absence beyond lag 50 in the confirmation cohort (K4)
dates: 2026-11-24 to 2026-11-25 (EXPERIMENT_LEDGER.md:4813, 4882, 4917)
question: Is the room absent at the door beyond lag 50 in fresh cohort networks, with a positive control at short lags?
prediction_before_data: "door beyond lag 50 scaled decoder below 0.1 and |G| below 0.1 in at least 9 of 10, positive control at door lags 4-10 (decoder at least 0.9, G at least 0.4) in at least 9 of 10" (EXPERIMENT_LEDGER.md:4813; written 2026-11-24; author: registered design)
result: door absence beyond lag 50 in 10 of 10 cohort networks, confirmed on fresh paths; 99.3% of rows have at least
  10 interior steps, so K4 restates the interior-history contrast; references void (L 56, line 4917)
status: supported (restates G27)
instrument_known_answer: failed (leaky and echo-state references void, line 4917)
in_version_B: no
destination: supplement
reason: replication of the prediction-only room loss on new initial weights; adds no separate claim.
sources: EXPERIMENT_LEDGER.md L 47 K4, L 56

=== BRANCH G33 ===
title: Door use against report rate (K5)
dates: 2026-11-24 to 2026-11-25 (EXPERIMENT_LEDGER.md:4814, 4855, 4917)
question: At which report rate do networks use the room at the door?
prediction_before_data: not recorded (design line 4814 lists measures only)
result: D at or above 0.3 in 6 of 6 at 4%, 20% and 100%; 2 of 6 at 0.8%; 0 of 6 at 0%; 100% is below 4% (0.145, 6 of
  6); the rate is a fraction of room-interior steps (L 50 line 4855; L 56 line 4917)
status: supported (outcome A at 4%)
instrument_known_answer: not run (K5 instrument reused later as the T-A instrument; rollout check 0.0 in 18 of 18, L 65 T-A line 5011)
in_version_B: main.tex:106, 556 (report on at least 4% of steps inside rooms)
destination: main R4
reason: the report-rate dependence of the held room is the causal handle of R4.
sources: EXPERIMENT_LEDGER.md L 47 K5, L 50, L 56; cpu-angad robust_20261124/K/K5

=== BRANCH G34 ===
title: Competing models on the same worlds (K6: CSCG, successor features, hidden-state filter)
dates: 2026-11-24 to 2026-11-25 (EXPERIMENT_LEDGER.md:4815, 4952)
question: Which competing models keep the start-relative copy within a path and which fold, on the arenas and the translated rooms?
prediction_before_data: not recorded ("owner's standing rule" motivates it; no outcome quoted, line 4815)
result: "K6 arena outcome Z, rooms R2 (search claim refuted by the checker)"; parent recomputation of K6 still listed as a free test (L 61, lines 4952, 4958)
status: partial (outcome labels recorded, numbers not in the ledger)
instrument_known_answer: not recorded
in_version_B: no
destination: main R1
reason: the competing-model rows R1 needs (CSCG, SR); numbers must be traced from K_SYNTHESIS.md and recomputed before use.
sources: EXPERIMENT_LEDGER.md L 47 K6, L 61; K_SYNTHESIS.md (path not recorded in the ledger)

=== BRANCH G35 ===
title: Interpretability census of 3,931 networks (Part I)
dates: 2026-11-24 to 2026-11-25 (EXPERIMENT_LEDGER.md:4830-4838, 4922-4928)
question: Across all stored networks, what does training do to the recurrent matrix, the state variance partition and the local dynamics?
prediction_before_data: not recorded ("A census of many measures", no direction, line 4837)
result: 3,931 of 3,992 networks scored; medians over 3,836 networks with step 0: current-input variance share 0.784
  against 0.258; leading Jacobian modulus 0.848 against 1.033; stable rank axis 8.2-8.5 (step 0 140-147); training makes
  a low-rank, non-normal, contracting input-driven map (L 57, lines 4925-4926)
status: descriptive
instrument_known_answer: passed (planted checks 58 of 58 on run 2; run 1 46 of 54, plants changed before any census score, line 4924)
in_version_B: no
destination: main R2
reason: training, not the untrained architecture, makes the contraction; this bounds the Markovian-bias alternative of R2.
sources: EXPERIMENT_LEDGER.md L 49, L 57; cpu-angad interp_umap_20261124/I/report.md; project7_retention/analysis/interp/interp.py

=== BRANCH G36 ===
title: UMAP of population states and the network map (Part U)
dates: 2026-11-24 to 2026-11-25 (EXPERIMENT_LEDGER.md:4840-4845, 4945-4948)
question: Do population states lie on one sheet or two per place pair, and do pictures add anything to full-space numbers?
prediction_before_data: "A statement about sheets is written only if the full-space number agrees with it." (EXPERIMENT_LEDGER.md:4843; written 2026-11-24; author: registered design)
result: twin purity full space trained against step 0: axis 0.503 / 0.499, flip 0.938 / 0.577, full 0.971 / 0.638
  (n = 5); pictures and numbers disagree in 41 of 169 trained cells; UMAP misses the room in translated rooms; seed
  share of the network map 0.648 at step 0 against 0.132 trained (L 60, lines 4946-4948)
status: descriptive
instrument_known_answer: failed in part (decay gate failed in both arenas; decaying codes look like two sheets, line 4945)
in_version_B: no
destination: supplement
reason: illustration only; the "training replaces the seed fingerprint with the world" result is descriptive.
sources: EXPERIMENT_LEDGER.md L 49, L 60; cpu-angad interp_umap_20261124/U/report.md; scratchpad/geom/purity.py

=== BRANCH G37 ===
title: Distinct share by prediction horizon (k = 0, 1, 5) and the equal-future partition (L 51, L 55, L 61)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:4873-4875, 4907-4912, 4920, 4954)
question: How much state variance differs between a place and its twin, and does it follow what next-view prediction given the inputs requires?
prediction_before_data: "G1 the distinct share follows the inputs that the context changes and not its predictive worth (fails if shares at equal input difference rise with exact worth" (EXPERIMENT_LEDGER.md:4877; written 2026-11-25; author: registered design, "Predictions from the owner's frame")
result: distinct share k = 0: 0.0000 in 6 of 6; k = 1: flip 0.193-0.197; k = 5: flip 0.236-0.250, full 0.358-0.380;
  step 0 flip 0.035-0.055 (n = 3 per cell, one arena) (line 4908); mostly a position code (line 4909); L 61: twins
  under flip and full do NOT have identical futures given the inputs (C2 partition 648 classes under axis and const,
  1,296 under flip and full), so the "by-product" hypothesis of L 55-56 is withdrawn (line 4954)
status: supported (n = 3 per cell)
instrument_known_answer: passed for the partition (own refinement program scratchpad/geom/partition.py reproduces all class counts, line 4954); distinct-share measure not validated on a planted code (R1-R5 program, R1 status N)
in_version_B: main.tex:379-388
destination: main R1
reason: the objective component of R1 (prediction separates poses with different futures); needs R1.c at n = 5 per arm.
sources: EXPERIMENT_LEDGER.md L 51, L 55, L 56, L 61, L 63; scratchpad/geom/pilot.py, horizon.py, odd_parts.py; project5_symmetry/Report/data/distinct_share_{horizon,step0}.json

=== BRANCH G38 ===
title: Part G geometry battery (G1-G8): what sets metric and distinct share across tasks
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:4877-4880, 4899-4901, 4905)
question: Does the learned geometry follow the inputs, the space, the predicted future or the availability of the hidden context?
prediction_before_data: "G2 the metric is sensory early and spatial late, and the spatial share rises with heading information (fails if order reverses or step 0 matches)" (EXPERIMENT_LEDGER.md:4877; written 2026-11-25; author: registered design)
result: 746 development and 533 held-out networks; G1 not supported (share against input difference -0.058, p 0.59);
  G2 holds in primary cells; G3 holds with little power; G4 holds as operationalised; G5 fails; G6 fails (C1 sham falls
  too); G7 cue difference raises share; G8 separate stages; 8 of 252 causal pairs at p < 0.05 against 12.6 by chance (L 55, line 4905)
status: partial
instrument_known_answer: passed (planted folded, unfolded, constant-context, remapped and decaying codes, line 4879); thresholds amended five times
in_version_B: no
destination: supplement
reason: G2 (metric sensory early, spatial late) supports R2/R3; most clauses fail or lack power.
sources: EXPERIMENT_LEDGER.md L 51, L 54, L 55; cpu-angad interp_umap_20261124/G/report.md

=== BRANCH G39 ===
title: Prediction horizon in the rooms (T-A, L 64 and L 65 T-A result)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:4974-4982, 5009-5015)
question: Does predicting further ahead (k = 13, 20, where twin futures differ) make networks keep the room at the door?
prediction_before_data: "B: G below 0.1 in at least 5 of 6 at both: the loss is not explained by the five-step equivalence of the room." (EXPERIMENT_LEDGER.md:4979; written 2026-11-25 before training; author: registered design; exact expectation "nothing in the training forces it", line 4979)
result: outcome B: door lags above 50 G = 0.001 [-0.003, 0.005] (k = 5), -0.001 (k = 13), -0.002 (k = 20); 6 of 6 below
  0.1 at k = 13 and 20; control lags 4-10 G 0.655, 0.720, 0.816; not void (loss ratio 1.35 and 1.75, bar 2.0); 18
  networks, $0.69 Vast (L 65 T-A, lines 5011-5014)
status: supported (registered outcome B)
instrument_known_answer: passed (K5 instrument, rollout check 0.0 in 18 of 18; exact partition recomputed, line 5015)
in_version_B: main.tex:525-530 (section "A longer prediction horizon does not keep the room")
destination: main R4
reason: shows the prediction-only room loss is not a horizon artefact; it is the baseline R4 contrasts with the report.
sources: EXPERIMENT_LEDGER.md L 64, second L 65 (line 5009); cpu-angad horizon_rooms_20261125/{runs,score}; analysis/exact_partition_rooms.py

=== BRANCH G40 ===
title: Retention of the original forecast across sequential environments, and recurrent width (first L 65)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:4984-4996)
question: Does retaining the original decoder's coordinates predict retention of the network's own forecast and transfer to new textures; does width change door forecast G?
prediction_before_data: not recorded ("Exploratory follow-up", no direction, line 4986)
result: sequential B worse than source A in 25/25 (MSE ratio median 1.2892); interleaved lower than sequential in 25/25
  (0.7704); on held-out textures interleaved/sequential 1.0002, 0.9976, 0.9988; width: prediction-only door G at lags
  4-10 0.324, 0.617, 0.770 (250, 500, 1000 units), at lags above 50 -0.001, -0.001, 0.002 (first L 65, lines 4990-4993)
status: descriptive
instrument_known_answer: passed (check_native_scene.py rebuilt targets exactly; cyclic target swap raised MSE in 5 of 5 worlds, line 4992)
in_version_B: no
destination: later paper
reason: continual learning is out of scope; the width numbers are the capacity rival for the room loss (RESULTS_AND_IDEAS 10.18).
sources: EXPERIMENT_LEDGER.md first L 65 (line 4984); project7_retention/analysis/continual/native_retention.py; project7_retention/reports/data/m7_door_width.csv

=== BRANCH G41 ===
title: Contraction of the lost room difference under identical inputs (room transport, L 66)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:4998-5004)
question: When a room is forgotten, does the room component shrink, turn, or survive; and does a report-trained state attract toward endpoints?
prediction_before_data: not recorded (exploratory; no direction stated)
result: prediction only, normalized distance at steps 0, 2, 4, 8, 16: 1, .488, .187, .026, .0005 (5 networks); report:
  starting separation 8.46 against 2.01, relative distance 1.294 at step 40; quarter and three-quarter interpolations
  end within 10% of an endpoint in 96.2% and 97.0% of pairs; L 71 recount: the twin direction contracts slower than an
  equal-norm random one up to step 8 (lines 5003-5004; L 71 line 5121)
status: descriptive
instrument_known_answer: passed in part (equal-norm random perturbation control; history reproduced to 1e-5, line 5002)
in_version_B: no
destination: main R4
reason: direct state-space contrast of prediction-only collapse against report holding, needed by R4 panel (a).
sources: EXPERIMENT_LEDGER.md L 66, L 71; project7_retention/analysis/geometry_followup/room_transport.py; project7_retention/reports/data/room_transport.csv

=== BRANCH G42 ===
title: Readout exchange and appearance shift after sequential training (L 66 second part)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5005-5006)
question: After A-to-B training, does the old output head still fit the retrained core, and do forecasts move toward the new appearance?
prediction_before_data: not recorded
result: swapping the A head back onto the B-trained core lowers old-world error in 25 of 25, median recovered fraction
  .896 (vision_C1 .113); forecast change cosine with the B-minus-A appearance median .581 against continued-A .033 (lines 5005-5006)
status: descriptive
instrument_known_answer: passed (same-checkpoint combinations reproduce prior errors exactly, line 5005)
in_version_B: no
destination: later paper
reason: continual learning, out of scope.
sources: EXPERIMENT_LEDGER.md L 66; analysis/continual/{readout_exchange,appearance_shift}.py

=== BRANCH G43 ===
title: Can a remembered room be revised? (cue revision, L 67)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5017-5043)
question: In report-trained networks, how many conflicting cue views revise a held room, and which state direction carries the delayed update?
prediction_before_data: "Positive development replication is higher switch frequency after eight than one in each of the five 500-unit seeds, with congruent accuracy above 90% at the interior endpoint." (EXPERIMENT_LEDGER.md:5022; written 2026-11-25; author: registered design)
result: one against eight conflicting views .030 against 1.000 cued-room reports (500 units, all 5 seeds); round3 .026
  against 1.000 (6 of 6); report-null axis edit .980 switch against random .032; width reverses the bounded-edit
  direction (250: .712/.194; 1000: .135/.725) (L 67, lines 5034-5040)
status: supported (prospective checks met in both cohorts)
instrument_known_answer: passed (verify_cue_revision.py reconstruction, max errors 1.1e-5 to 2.0e-4, line 5041)
in_version_B: no
destination: later paper
reason: memory revision dynamics in report networks is outside R1-R5; the branch rule of ledger 134 blocks it here.
sources: EXPERIMENT_LEDGER.md L 67; project7_retention/analysis/geometry_followup/cue_*.py; project7_retention/reports/data/cue_revision_source.tar.gz

=== BRANCH G44 ===
title: Pose atlas: the held room is a rigid translation of the map (L 68)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5045-5072)
question: Does the room contrast translate a common spatial map, deform its local geometry, or disappear?
prediction_before_data: not recorded (exploratory; alternatives named, line 5047)
result: prediction only: room distance below 1% of its cue value by steps 11-14 in 15 of 15 networks, maximum gap
  0.000173 edges; report: gaps 2.650, 3.069, 3.491 edge lengths (250, 500, 1000 units), one translation explains
  96.4-98.1% of displacement energy, tangent fraction 0.33% (maximum 1.74%), tangent overlap .803 against .189
  shuffled; nearest-neighbour retrieval 100% trained, 70.8-88.9% at initialization, current views 75% (lines 5060-5061)
status: descriptive (the frozen second-archive joint criterion FAILED, 3 of 6 against 5 of 6, line 5066)
instrument_known_answer: passed (planted translation, rotation, merger and deformation; within-heading shuffles; verify_pose_atlas.py, line 5068, 5072)
in_version_B: no
destination: main R4
reason: this is R4's headline number (ledger 134); geometry replicated in 6 of 6 round3 networks even though the joint criterion failed.
sources: EXPERIMENT_LEDGER.md L 68; project7_retention/analysis/manifold/atlas_*.py; project7_retention/reports/data/pose_atlas.csv

=== BRANCH G45 ===
title: Cue-naive third response and cue-free collisions (L 68 follow-ups)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5051-5057, 5062-5066, 5076-5078)
question: Does a cue-naive history occupy a third, spatially organised response, and can a shared displacement restore it causally?
prediction_before_data: "Require, jointly per seed, two context axes to explain at least 85% of held-out context variance ... Overall replication requires at least five of the six to meet all thresholds." (EXPERIMENT_LEDGER.md:5057; written 2026-11-25; author: registered design)
result: cue-naive distance to the A-B line 63.0-80.1% of A-B distance; two axes 94.3-96.5% of between-history energy;
  transfer reaches the cue-naive endpoint in 720 of 720 cases against 15.4% random; round3 replication 3 of 6, below
  5 of 6: FAILED; cue-free collisions 15 of 1,728 (round3) and 0 of 1,440 (M7) (lines 5062-5066, 5078)
status: failed (frozen replication); descriptive otherwise
instrument_known_answer: passed (verify_three_maps.py, max activity error 3.3e-6, line 5072)
in_version_B: no
destination: supplement
reason: a second structure of the report geometry; supports R4 descriptively but failed its frozen replication.
sources: EXPERIMENT_LEDGER.md L 68; project7_retention/reports/data/pose_atlas_* CSVs

=== BRANCH G46 ===
title: Which units carry and can change a remembered room (L 69)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5080-5094)
question: Is the room offset concentrated on few units, and are the top units sufficient to switch the remembered room?
prediction_before_data: "Call a switch if the final distance is at most 5% of A-B separation." (EXPERIMENT_LEDGER.md:5082; written 2026-11-25; author: registered design; no outcome predicted)
result: top 25 units carry 63.5-78.4% of held-out room difference and 2.0-3.8% of position variance (11 networks);
  top-25 swap flips the immediate report in every case; reaches target after 32 turns in 71.3% (M7) and 25.8% (round3);
  random 25-unit swaps 0%; equal-length dense swaps 99.9% and 100% (lines 5088-5090)
status: descriptive
instrument_known_answer: passed (planted two-unit contrast recovered; full and zero swaps behave as known answers, line 5092)
in_version_B: no
destination: supplement
reason: unit-level detail of R4; it shows concentration, not necessity.
sources: EXPERIMENT_LEDGER.md L 69; project7_retention/analysis/manifold/unit_*.py; project7_retention/reports/data/unit_concentration.csv

=== BRANCH G47 ===
title: Paired trajectories in neural state space (L 70)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5096-5108)
question: Under identical input, do the two room states merge, approach a shared moving trajectory, or keep distinct trajectories?
prediction_before_data: not recorded (exploratory diagnostics)
result: final mean room separation 0.014% of cue value (prediction only) against 103.4% (report); prediction-only
  trajectories travel 9.76 initial gaps with velocity cosine .9989; edited sparse states that end cue-naive never first
  enter a remembered-room neighbourhood (lines 5102-5104)
status: descriptive
instrument_known_answer: passed (144 walk gaps checked against L 68 magnitudes; fork distances reproduced 6,336 outcomes, line 5106)
in_version_B: no
destination: supplement
reason: trajectory view of the R4 contrast; adds the movie figure, no new claim.
sources: EXPERIMENT_LEDGER.md L 70; project7_retention/reports/data/trajectory_motion.csv; figures/hidden_trajectories.html

=== BRANCH G48 ===
title: Development of a transferable room direction across training (L 72)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5127-5153)
question: Is the final report-trained room code an amplification of the initial room pattern, and when during training is it acquired?
prediction_before_data: "Cross-width criterion at least four of five in *each* width." (EXPERIMENT_LEDGER.md:5145; written 2026-11-25 before the intervention widths were tested; author: registered design)
result: delayed gap near floor at update 19,356 in every seed; durable code in 4 of 5 at 31,063, 5 of 5 at 49,850;
  initial-to-final direction cosine .031; amplified early cue reaches final endpoints in 720 of 720 pose/seed pairs at
  width 500; cross-width amplified-handoff criterion 3/5 (250), 5/5 (500), 3/5 (1000): FAILED the predeclared 4 of 5
  (lines 5147-5151)
status: partial (timing criterion passed; handoff criterion failed)
instrument_known_answer: passed (verify_training_room.py, max error 9.1e-6; random polarity shams 2.3% both-close, line 5149, 5153)
in_version_B: no
destination: supplement
reason: development of the R4 code over training (R4.b); width failure limits it.
sources: EXPERIMENT_LEDGER.md L 72; project7_retention/analysis/manifold/training_room_*.py; project7_retention/reports/data/training_room*

=== BRANCH G49 ===
title: Why a held distinction is or is not used: survival, amplitude, direction (L 73, corrected in L 75 and L 76)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5155-5170, 5233, 5268)
question: Is the room lost from use by its amplitude or by its direction, and does a longer horizon slow contraction?
prediction_before_data: "Horizon question: survival at k = 8 larger at k = 13 and 20 than at 5 in at least 5 of 6 seed pairs (slower contraction)" (EXPERIMENT_LEDGER.md:5159; written 2026-11-25; author: registered design)
result: horizon slower contraction 4 of 6 seed pairs against a bar of 5: FAILS (line 5164); report survival 1.289 at
  k = 8; the k = 0 use values were from an inconsistent move and are replaced by k = 1: k5 0.020, k20 0.061, report 0.342;
  "use falls while the separation holds" WITHDRAWN (lines 5233, 5268)
status: failed (registered horizon clause); main reading withdrawn
instrument_known_answer: failed (the k = 0 forecast used an inconsistent move, line 5233)
in_version_B: no
destination: later paper
reason: mechanism of the room loss; out of scope by ledger 134.
sources: EXPERIMENT_LEDGER.md L 73, L 75, L 76; cpu-angad use_geometry_20261125/use_geom.py, use_paired.csv, use_paired_k1.csv

=== BRANCH G50 ===
title: Current decomposition of the shrinking room difference (L 74)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5172-5180)
question: Which stage of the cell (recurrent matrix, layer normalisation, rectification) shrinks the twin difference, and does external input do it?
prediction_before_data: "Expectation not fixed" (EXPERIMENT_LEDGER.md:5174; written 2026-11-25; author: registered design)
result: rectification removes about 31% per step in every group; net W plus LN -0.035 to +0.030 without report against
  +0.398 with it; random difference total -0.55 to -0.57; external view accounts for about a third of the shrinkage
  without report; 28 networks (lines 5178-5179)
status: descriptive
instrument_known_answer: not run (exact product of stage factors; random-difference control)
in_version_B: no
destination: later paper
reason: room-loss mechanism, out of scope.
sources: EXPERIMENT_LEDGER.md L 74; cpu-angad use_geometry_20261125/cur.py, currents.csv

=== BRANCH G51 ===
title: Manifold over training and matched place maps across learning (L 75)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5182-5224, 5232)
question: Does the place map form before, with or after the room gap, and does the spatial map keep its shape while the report room signal appears?
prediction_before_data: "Joint criterion within each seed: report network's cross-time distance-rank correlation at least 0.90, and its cross-time spatial edge cosine below the matched prediction-only run. Require 4/5 at each width." (EXPERIMENT_LEDGER.md:5196; written 2026-11-25; author: registered design)
result: at 49,850 median report gap 3.77 edges; constant B-minus-A vector explains 96.1-97.3% of twin separation; place
  map rank correlation 0.60 at step 0 to 0.88-0.92 in every group; cross-width criterion 4/5 (250) and 3/5 (1000):
  FAILED the cross-width requirement (lines 5210, 5216, 5232)
status: partial
instrument_known_answer: passed (translation, rotation and permutation cases; injected displacement 0.414 to 1.000 after correct removal, line 5222)
in_version_B: no
destination: main R4
reason: the development of the rigid translation (R4.b) and the step-0 place map (R2).
sources: EXPERIMENT_LEDGER.md L 75; project7_retention/analysis/manifold/development_*.py; project7_retention/reports/figures/manifold_evolution.png

=== BRANCH G52 ===
title: Forward against backward predictive features of map distance (L 75)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5190, 5214)
question: Do map distances predict similarity of expected future views beyond current image and position distance (an SR-type account)?
prediction_before_data: "A predictive-feature advantage would pertain to this walk and these banked views." (EXPERIMENT_LEDGER.md:5190; written 2026-11-25; author: registered design; comparison against a backward-step walk fixed before scoring)
result: "Predictive geometry failed its specificity test": forward features reduce error by median 6.6%, the backward
  model by 21.1%; backward wins in 10 of 10 final networks and in 5 of 5 initializations (line 5214)
status: failed
instrument_known_answer: passed (synthetic forward and backward targets selected their own models, line 5214)
in_version_B: no
destination: main R3
reason: evidence against a predictive (SR) spacing account; R3 must state that spacing follows views, not predicted futures.
sources: EXPERIMENT_LEDGER.md L 75; project7_retention/analysis/manifold/development_geometry.py (path stated in line 5222)

=== BRANCH G53 ===
title: Input order and context: equal-content turn cycles and the transplanted room shift (L 75)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5228, 5240-5264)
question: Does a single room displacement select a distributed, room-specific response to the order of identical inputs?
prediction_before_data: "freeze a practically informative bar of 0.5 recovery, exceeding the shuffled shift by 0.3 at the final checkpoint in at least four of five networks per width." (EXPERIMENT_LEDGER.md:5242; written 2026-11-25; author: registered design)
result: transplant scores 0.99945-0.99997 across widths against permuted -0.0915 to 0.0017 (5 and 5 networks): passed;
  little lasting turn-order memory (order separation 0.0033 edges after 16 more turns); late context-dependent order
  response 0.258 (report) against numerically zero (prediction only) (lines 5256, 5260)
status: supported
instrument_known_answer: passed (verify_input_order.py max squared error 5.6e-17; constant-translation null passed, line 5266)
in_version_B: no
destination: supplement
reason: functional consequence of the R4 translation; secondary to the pose atlas.
sources: EXPERIMENT_LEDGER.md L 75; project7_retention/analysis/manifold/input_history_*.py; project7_retention/reports/data/input*

=== BRANCH G54 ===
title: Offline room retention without inputs (L 75 offline_B)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5234)
question: Do prediction and report networks keep the room in offline (input-free) rollouts?
prediction_before_data: "bar 0.8" (EXPERIMENT_LEDGER.md:5234; frozen.json first; author: registered design)
result: contrast 0 in all groups, bar 0.8 FAILS; pose tracked from actions alone 0.78-0.80 without report, 0.44 with
  it; states 1.6-3.2 awake distances off the awake map; awake readout only 79% right, so offline retention undecided (line 5234)
status: failed
instrument_known_answer: failed (readout 79% right awake)
in_version_B: no
destination: later paper
reason: offline activity, out of scope.
sources: EXPERIMENT_LEDGER.md L 75 (offline_B)

=== BRANCH G55 ===
title: Does prediction keep a memory it was given? (T-B report withdrawal, L 76)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5236-5238, 5268, 5356-5359)
question: After report training, does continued prediction alone keep the room at the door?
prediction_before_data: "B "prediction does not protect it": RP below 0.1 in at least 5 of 6." (EXPERIMENT_LEDGER.md:5238; written 2026-11-25 before launch; author: registered design)
result: outcome B: RP 0.001 (6 of 6 below 0.1); RR 0.619; PP 0.004; R 0.388; RP time course 0.158 at 440 updates,
  -0.002 at 2,918; short lags improve while the room is lost; $0.90 Vast (L 76 result, line 5358)
status: supported (registered outcome B)
instrument_known_answer: passed (K5 door instrument, as in L 64)
in_version_B: unsure (main.tex:803-812 describe the continuation without the numbers)
destination: main R4
reason: shows the held room needs the report gradient to persist; R4's "memory lost when report training stops".
sources: EXPERIMENT_LEDGER.md L 76; cpu-angad ~/symm/results/project7/withdrawal_20261125 (runs, score/parts, agg.py)

=== BRANCH G56 ===
title: Recurrent feedback holds the report room: clamp and crossed edits (L 77 sub-result)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5274-5294)
question: Does the one-dimensional room shift have to pass through recurrent feedback to keep the two trajectories?
prediction_before_data: "Frozen criterion at each width: ≥4/5 seeds preserve ≥95% paired correctness after 16 steps when only the report coordinate is erased, and fall below 10% when the room coordinate is erased with the immediate logits preserved." (EXPERIMENT_LEDGER.md:5280; written 2026-11-25; author: registered design)
result: clamping the room coordinate on 16 turns: twin distance 1.50% of intact, both-correct 100% to 0%; orthogonal
  sham 100%; crossed edits invert labels in 10 of 10 networks (widths 500, 1,000); all passed the frozen cross-width
  criterion; zero input: separation 85.7%, both-correct 22.9% (lines 5286-5292)
status: supported
instrument_known_answer: passed (native API replays; nonnegative feasibility checked to 1e-4; matched-norm shams, line 5288)
in_version_B: no
destination: main R4
reason: the mechanism part of R4 (held by recurrent feedback); absent from version B.
sources: EXPERIMENT_LEDGER.md L 77; project7_retention/analysis/manifold/recurrent_feedback.py, feedback_*.py; project7_retention/reports/data/feedback_summary.csv

=== BRANCH G57 ===
title: Driven against held separation, and the sudden onset of holding (L 78 H-drive, H-threshold)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5296-5299, 5311)
question: Is twin separation driven by differing inputs or held by the state, and why does report holding appear suddenly in training?
prediction_before_data: "P3, rotated rooms and C2 flip or full separate by drive: identical inputs collapse |d| below 5% within 20 steps in at least 80% of networks" (EXPERIMENT_LEDGER.md:5298; written 2026-11-25; author: registered design)
result: P1 not met as worded; P2 met on point values (0.92, 0.25); P3 FAILS (rotated 7 of 8, C2 flip 7 of 10, C2 full
  0 of 10); P4 trivially true; T1 met in 4 of 5; T2 untestable; T3 undecided (L 79 header, line 5311)
status: partial
instrument_known_answer: not run (random equal-length difference and step 0 controls, line 5298)
in_version_B: no
destination: later paper
reason: room-loss and holding mechanism, out of scope.
sources: EXPERIMENT_LEDGER.md L 78, L 79

=== BRANCH G58 ===
title: Absolute or relative compass mapping, and matched half-turn adaptation (L 78b, L 79 results)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5301-5316, 5340-5342)
question: Do prediction networks learn an absolute compass-to-view mapping, and can half-turn augmentation teach a relative one at low cost?
prediction_before_data: "Success: half-turn MSE decreases >25% vs matched control while native MSE increases by <0.002 absolute in at least 4/5 seeds." (EXPERIMENT_LEDGER.md:5307; written 2026-11-25; author: registered design)
result: translated-trained native to half-turn relabelled MSE 0.000781 to 0.026844; rotated-trained 0.001980 to
  0.001918; adaptation cuts half-turn MSE 61.1-63.3% but raises ordinary MSE .00055 to .00298: 0 of 5 pass; quarter
  turn transfers 23.4-32.9% (0 of 5 meet 75%); recurrent matrix carries 69.4% of the gain (lines 5340-5342)
status: failed (registered adaptation criteria)
instrument_known_answer: passed (native API and saved forecast tensors rechecked, line 5352)
in_version_B: no
destination: supplement
reason: shows the heading frame is set by the training world, which bears on R1 (heading invariance), but it is secondary.
sources: EXPERIMENT_LEDGER.md L 78-79; project7_retention/analysis/manifold/compass_*.py; project7_retention/reports/data/compass*

=== BRANCH G59 ===
title: Is the loss of the room set by place? (L 79)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5309-5322)
question: In prediction-only networks, is the per-step gain of the twin difference set by distance to a distinguishing view?
prediction_before_data: "in prediction-only networks the gain is nearer 0 (above -0.1) at poses within the training horizon of a distinguishing view in the arm and below -0.3 in the interior" (EXPERIMENT_LEDGER.md:5312; written 2026-11-25; author: registered design)
result: distance reading FAILS (arm and interior poses both 1-5 moves away differ by a factor: walk interior -0.479,
  wait in the arm -0.106 for k5); worth account not supported at pose level (rank correlation 0.31, -0.03, -0.02, 0.27);
  report networks show no place dependence (met) (lines 5320-5322); place label defect found later (L 84, line 5479)
status: failed
instrument_known_answer: failed (place label defect: every row says "in", L 84 line 5479)
in_version_B: no
destination: later paper
reason: room-loss mechanism, out of scope.
sources: EXPERIMENT_LEDGER.md L 79, L 84; cpu-angad use_geometry_20261125/placegain.{py,csv}, worth.{py,out}

=== BRANCH G60 ===
title: Delayed-choice actors: cue direction at the decision and timing dependence (L 79b)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5324-5354)
question: In archived moving PPO and supervised actors, is long-delay choice lost by cue amplitude or direction, and does it depend on the trained delays?
prediction_before_data: "the mean native accuracy at trained ages 16 and 24 exceeds the mean at previously untrained ages 12 and 20 by at least 30 percentage points in sequential PPO seeds 11 AND 13, while seed 12 changes by at most 10 points" (EXPERIMENT_LEDGER.md:5332; written 2026-11-25; author: registered design)
result: timing test passed: 92.19 and 45.83 percentage points (seeds 11, 13), 0 for seed 12; erasing the context gives
  50% in every actor; 14 of 18 actors at 50% at age 24; broad-delay rescue failed retention in both ancestors (lines 5344-5350)
status: partial (timing prediction supported; rescue failed)
instrument_known_answer: passed (2,880 saved choices reconstructed, max error 2.75e-6, line 5344)
in_version_B: no
destination: later paper
reason: delayed-choice RL actors belong to the map_dynamics line, outside R1-R5.
sources: EXPERIMENT_LEDGER.md L 79b; cpu-angad ~/symm/results/map_dynamics/memory_diagnostics_20261017/training_repair1; actor_cue_*.py

=== BRANCH G61 ===
title: Manifold after report removal (L 80 A)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5369, 5422)
question: After report removal, does the gap fall by amplitude, by rotation, or by loss of selective gain first?
prediction_before_data: "does the gap fall by amplitude (cosine with the R direction stays above 0.8 while the norm falls), by rotation (cosine below 0.5 while the norm is above half), or by lost selective gain first" (EXPERIMENT_LEDGER.md:5369; written 2026-11-25; author: registered design)
result: no frozen event class fires in 5 of 6 RP seeds; post hoc cosine falls first in 4 of 6 (line 5422)
status: failed
instrument_known_answer: failed (mask defect found, 48 of 80 states invalid; corrected copies not all rerun, line 5421)
in_version_B: no
destination: closed: uninformative
reason: no registered class fired and the mask defect left parts unrerun.
sources: EXPERIMENT_LEDGER.md L 80 A

=== BRANCH G62 ===
title: Does holding the room cost prediction? (L 80 B)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5370, 5423)
question: Does removing the held difference lower the loss where no twin-distinct view follows (holding costs) and raise it where one does (holding pays)?
prediction_before_data: "Holding costs if loss falls after removal at anchors where no twin-distinct view follows in the horizon (two-sided interval), and pays if it rises where one does." (EXPERIMENT_LEDGER.md:5370; written 2026-11-25; author: registered design)
result: holding costs NOT found (n = 6 per arm; RP +0.07e-3); holding pays at twin-view anchors for RP 80,440 and
  160,000 and RR at H20; R fails its random control; RR above RP in full loss in 6 of 6, not separable from the report
  gradient (line 5423)
status: failed (cost clause); partial (pays clause)
instrument_known_answer: failed in part (R fails its random control; cue-naive control not clean, line 5423)
in_version_B: no
destination: later paper
reason: room-loss mechanism (cost of holding), out of scope.
sources: EXPERIMENT_LEDGER.md L 80 B

=== BRANCH G63 ===
title: View against motion swap: what sets holding (L 80 C, L 83)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5371, 5424, 5432)
question: Does the gain of the twin difference follow the current view or the motion?
prediction_before_data: "Prediction (view account): gain follows the view. ... Falsifier: gain follows the motion or the recurrent state, with the view swap changing the gain by less than 25% of the arm minus interior gap." (EXPERIMENT_LEDGER.md:5371; written 2026-11-25; author: registered design)
result: waiting: f_view 0.81-1.08, f_action -0.04 to 0.11 (28 networks): view account confirmed; moving: f_view 0.66-0.90
  with arm16 anchors but 0.31-0.67 with 4-step anchors; falsifier fires in no group mean (L 83, line 5432)
status: supported (waiting); partial (moving)
instrument_known_answer: not run
in_version_B: no
destination: later paper
reason: room-loss mechanism, out of scope.
sources: EXPERIMENT_LEDGER.md L 80 C, L 83; cpu-angad use_geometry_20261125/swap_parent.py

=== BRANCH G64 ===
title: Manifold instruments on planted controls (L 80 D, L 84 C): TwoNN, curvature, local dimension, homology
dates: 2026-11-25 to 2026-11-26 (EXPERIMENT_LEDGER.md:5372, 5425, 5440, 5483)
question: Which manifold quantities track the exact equal-future quotient, and why do smooth-manifold instruments fail on these codes?
prediction_before_data: "Account under test: a trained network driven by the discrete inputs of a random walk is a contracting driven system. ... Smooth-manifold instruments ... then depend on sampling and scale. The account can fail." (EXPERIMENT_LEDGER.md:5436; written 2026-11-26; author: registered design)
result: most instruments fail planted controls; TwoNN on a noise-free lattice 12,142 (truth 2); local dimension reads
  tuning width (1.87-5.5 for one 2-D sheet); curvature 0.31 for a flat 3-D sheet; valid: participation ratio, sheet
  distance, twin tangent overlap; last 2 inputs explain 0.877 of within-pose residual (L 80 D line 5425; L 84 C line 5483)
status: supported (the instrument-failure account)
instrument_known_answer: failed (TwoNN, curvature, local dimension, homology on planted lattices)
in_version_B: unsure (supplement prints a TwoNN dimension 1.55-1.83, which these results invalidate; grep found no "TwoNN" string today)
destination: supplement
reason: a failed instrument the paper must disclose (rule 3 of RULES.txt); it also supports the contracting-filter account of R2.
sources: EXPERIMENT_LEDGER.md L 80 D, L 84 C; cpu-angad use_geometry_20261125/s84

=== BRANCH G65 ===
title: Recurrent matrix spectra by geometry (L 80 E), withdrawn as a memory measure (L 84 E)
dates: 2026-11-25 to 2026-11-26 (EXPERIMENT_LEDGER.md:5373, 5426, 5485)
question: Do recurrent spectra record holding history and classify arena symmetry?
prediction_before_data: not recorded
result: report networks spectral radius 15.8 against 4.2-4.8; "The spectrum records history" (L 80 E) WITHDRAWN: top
  eigenvector has cosine 0.97-0.98 with the all-ones vector, removed by layer normalisation; radius without the mean
  mode 2.0-2.1 (prediction), 3.2-3.6 (report); matrix features classify C1, C2, C4 at 0.91-1.00 within a code (lines 5426, 5485)
status: failed (withdrawn)
instrument_known_answer: failed (mean mode dominates the radius)
in_version_B: no
destination: closed: uninformative
reason: the headline was a layer-norm artefact; the classification result has no follow-up use.
sources: EXPERIMENT_LEDGER.md L 80 E, L 84 E

=== BRANCH G66 ===
title: Trained cell run as a continuous-time rate equation (L 80 F)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5374, 5426)
question: Do the held/driven and arm/interior splits survive Euler steps alpha 1 to 0.1?
prediction_before_data: not recorded ("Not a trained continuous-time model", line 5374)
result: arm minus interior split 0.44 to 0.33 (23 of 23 above 0.1); place decoding 0.98-0.99; forecast loss 25-38 times worse (line 5426)
status: descriptive
instrument_known_answer: not run
in_version_B: no
destination: closed: uninformative
reason: weights trained at alpha 1, so the rate-equation reading is off-distribution.
sources: EXPERIMENT_LEDGER.md L 80 F

=== BRANCH G67 ===
title: Quotient metric: does symmetry change the geometry of the map? (L 81)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5361-5392)
question: Does neural distance follow the quotient distance D_H of the expected symmetry group, and does a half-turn compass alone give the half-turn metric?
prediction_before_data: "(iii) s1 keeps D1 largest under every compass." (EXPERIMENT_LEDGER.md:5383; written 2026-11-25 before scoring; author: registered design)
result: A not supported (expected H in 4 of 8 worlds; hexagonal planted check fails, hexagonal scan void); B not
  supported; factorial (i) holds 5 of 5 seeds in both cohorts (full compass D2 0.45 in s2 against 0.23 in s1); (ii)
  holds; (iii) FAILS: s1 with harmonic2 has D2 0.57 against D1 0.21; 120 networks; quotient relation grows late
  (s2_full D2 0.10 at 4,683 to 0.43 at 80,000) (lines 5387-5391)
status: partial
instrument_known_answer: failed for hexagonal worlds (3 of 4 planted codes, line 5380); passed for square planted pure codes (they read their own H largest, line 5392)
in_version_B: no
destination: main R1
reason: (iii) is the strongest within-record evidence that the compass invariance, not the arena, sets the metric; it qualifies R1.
sources: EXPERIMENT_LEDGER.md L 81; project7_retention/analysis/manifold/symmetry_metric*.py; project7_retention/reports/data/symmetry_metric_factorial.csv

=== BRANCH G68 ===
title: Variance partition, unit sparsity and decoding over 36 worlds (L 82 part 1)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5398, 5411)
question: How is state variance split between place, heading and their interaction, trained against step 0?
prediction_before_data: "a geometry effect is stated only if trained differs from step 0 and the sign is the same in at least 80% of worlds" (EXPERIMENT_LEDGER.md:5402; written 2026-11-25; author: registered design)
result: place 0.509 (step 0 0.142), heading 0.095 (0.012), interaction 0.219 (0.075), remainder 0.180 (0.775), same
  direction in 36 of 36 worlds; Gini of place variance 0.445 (0.753); mixed units 0.659 (0.006); decoding error 0.50
  steps with 500 units (line 5411)
status: supported (by the reading rule)
instrument_known_answer: passed (planted place share 0.981 and 0.903, decoding exact, line 5404)
in_version_B: no
destination: supplement
reason: quantifies what training adds over step 0 (R2) across worlds; secondary to the R2 geometry panel.
sources: EXPERIMENT_LEDGER.md L 82; project7_retention/analysis/manifold/geometry_census.py; project7_retention/reports/data/geometry_census.csv

=== BRANCH G69 ===
title: Feature units: corner, dead-end, wallside, junction (L 82 part 2)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5399-5400, 5404, 5412)
question: Do units specialise for corners, dead ends, walls and junctions with training?
prediction_before_data: not recorded (reading rule only, line 5402)
result: corner units 0.107 (step 0 0.165), up in 3 of 36; dead-end 0.081 (0.183), up in 0 of 14; specialisation falls
  with training; wallside and junction void (line 5412)
status: descriptive
instrument_known_answer: failed for wallside (false positives 0.102-0.120) and junction (0.100-0.110), bar 0.05; passed for corner and dead-end (line 5404)
in_version_B: no
destination: supplement
reason: a cell-type null (specialisation falls) that supports R2's "present at step 0" reading.
sources: EXPERIMENT_LEDGER.md L 82; project7_retention/reports/data/geometry_census.csv

=== BRANCH G70 ===
title: Local magnification follows the rate of view change (L 82 part 2)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5399, 5412)
question: Does the neighbour-step neural distance (local magnification) follow view change between neighbours, wall distance or openness?
prediction_before_data: "a geometry effect is stated only if trained differs from step 0 and the sign is the same in at least 80% of worlds" (EXPERIMENT_LEDGER.md:5402; written 2026-11-25; author: registered design; no direction predicted)
result: magnification follows view change, coefficient 0.834 trained against 0.691 at step 0, trained above step 0 in
  35 of 36 worlds; no sign-stable wall or openness effect (16 and 23 of 36); 180 of 190 networks (10 G6 failed to
  rebuild) (line 5410, 5412)
status: supported (descriptive rule met)
instrument_known_answer: failed in part (only planted check is the wall bump, 0.38, which reads positive; no planted view-metric code, R1-R5 program R3 status N)
in_version_B: no
destination: main R3
reason: the R3 headline (ledger 134); needs R3.a validation and a raw-input baseline before it is a claim.
sources: EXPERIMENT_LEDGER.md L 82; project7_retention/analysis/manifold/geometry_census.py; project7_retention/reports/data/geometry_census.csv

=== BRANCH G71 ===
title: Blind updating with movement commands and the barrier control (L 82 part 3a)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5401, 5407, 5413-5417)
question: Without views, does the state update place from movement commands and stop at walls?
prediction_before_data: "Prediction: decoded forward displacement over three steps near 0 in barrier networks and near 3 in box networks in 5 of 5 seeds." (EXPERIMENT_LEDGER.md:5407; written 2026-11-25 after the offline result, before scoring; author: registered design)
result: error at 40 blind steps 0.70 (step 0 18.6), no update 7.17; below no update in 168 of 180; barrier networks
  0.00 against box 2.21 (5 of 5 each), predicted near 3, measured near 2.2, equal to free (lines 5413-5414)
status: supported (barrier clause; magnitude 2.2 not 3)
instrument_known_answer: passed (planted place code decoding exact, line 5404)
in_version_B: no
destination: later paper
reason: path integration and wall rules belong to the wall-change line, out of scope.
sources: EXPERIMENT_LEDGER.md L 82; project7_retention/analysis/manifold/barrier_control.py; project7_retention/reports/data/barrier_control.csv

=== BRANCH G72 ===
title: Spontaneous activity under noise (L 82 part 3b)
dates: 2026-11-25 (EXPERIMENT_LEDGER.md:5401, 5415)
question: Under zero inputs and hidden noise, does the network generate sequential place activity?
prediction_before_data: not recorded (reading rule only)
result: noise 0.03: 0.986 of steps stay; noise 0.3: 0.925 stay, moves to a graph neighbour 0.556 against 0.034
  shuffled; coverage 4 cells in 140 steps; "No sequence replay" (line 5415)
status: failed (no sequences)
instrument_known_answer: not run
in_version_B: no
destination: later paper
reason: offline activity and replay, out of scope.
sources: EXPERIMENT_LEDGER.md L 82

=== BRANCH G73 ===
title: The trained state forgets its past at one rate (L 84 A1)
dates: 2026-11-26 (EXPERIMENT_LEDGER.md:5437-5438, 5480)
question: After training, how fast does the state forget a same-pose history displacement, and how much variance does pose explain?
prediction_before_data: "P1: in prediction networks at least 90% of the squared error of `same` is gone by 20 steps." (EXPERIMENT_LEDGER.md:5438; written 2026-11-26; author: registered design)
result: P1 holds: share of reference left at 20 steps 0.0000 in 23 of 23 prediction networks (0.41 at step 0); pose
  explains 0.89-0.90 of state variance (report 0.68, step 0 0.23-0.24); P3 and P4 as registered FAIL (unmatched
  histories swamped the room part); P5 planted order recovered (line 5480)
status: partial (P1 supported; P3, P4 failed for a design reason)
instrument_known_answer: passed for P5 (planted affine systems recover the dimension order, line 5480)
in_version_B: no
destination: main R2
reason: training makes the state a contracting filter of recent input (pose share 0.23 to 0.90); core R2 contrast.
sources: EXPERIMENT_LEDGER.md L 84 A1; cpu-angad use_geometry_20261125/s84/history.py, history.csv

=== BRANCH G74 ===
title: Selective holding of the room near a revealing view (L 84 A2, independent recompute L 93)
dates: 2026-11-26 (EXPERIMENT_LEDGER.md:5481, 5557-5560)
question: With matched histories, is the room difference held slower than other history in the corridor arm, and lost at the general rate inside rooms?
prediction_before_data: not recorded (A2 is POST HOC, after P3, line 5481)
result: arm turn room -0.001 to -0.022 per step against other history -0.21 to -0.25; room walk -0.42 to -0.49 against
  -0.39 to -0.46; independent recompute REPRODUCED in direction (arm room -0.092 to -0.150 against -0.330 to -0.364),
  NOT REPRODUCED in size (L 84 line 5481; L 93 line 5560)
status: supported in direction (post hoc)
instrument_known_answer: passed (step() reproduces the native pass to 0.0 in 56 of 56 rows, line 5558)
in_version_B: no
destination: later paper
reason: room-loss mechanism; the paper may quote the selectivity only as the difference to control (L 93).
sources: EXPERIMENT_LEDGER.md L 84 A2, L 93; cpu-angad use_geometry_20261125/s84/select.csv, s93_indep

=== BRANCH G75 ===
title: Trajectory sets the memory by time spent in the room (L 84 B)
dates: 2026-11-26 (EXPERIMENT_LEDGER.md:5439, 5482)
question: Can place-by-movement gains predict the surviving room difference of held-out random paths?
prediction_before_data: not recorded (design line 5439 states baselines only)
result: R2 of log room survival at 10 steps from place-by-movement gains 0.73-0.85, place alone 0.76-0.86, movement
  alone 0.08-0.28, time about 0; at 20 steps 0.92-0.96; movement statistics change the memory (forward x0.3 -1.2 to
  -2.0, x3 -3.3 to -3.9) (line 5482)
status: descriptive (post hoc with correct places)
instrument_known_answer: not run
in_version_B: no
destination: later paper
reason: room-loss mechanism, out of scope.
sources: EXPERIMENT_LEDGER.md L 84 B; cpu-angad use_geometry_20261125/s84/traj_ct.csv

=== BRANCH G76 ===
title: Forgetting and arena symmetry: is there a symmetry-specific filter? (L 84 D)
dates: 2026-11-26 (EXPERIMENT_LEDGER.md:5441, 5484)
question: Does the twin displacement decay at a different rate from a same-pose displacement in C1, C2, C4 under each compass code?
prediction_before_data: not recorded
result: C2 const and axis: twin equals same-pose rate (-0.19 against -0.19), random -0.11 to -0.12; flip and full: twin
  like random; C1 control +0.024, so the C4 flip effect is not symmetry-specific; "no learned symmetry-specific filter
  found" (line 5484)
status: descriptive
instrument_known_answer: failed in part (irrep ordering: planted partial recovery only, line 5484)
in_version_B: no
destination: supplement
reason: supports R1's reading that forgetting follows what the inputs can correct, not a learned symmetry filter.
sources: EXPERIMENT_LEDGER.md L 84 D; cpu-angad use_geometry_20261125/s84/arena.csv

=== BRANCH G77 ===
title: Which parameter group carries the loss of holding after report withdrawal (L 84 E)
dates: 2026-11-26 (EXPERIMENT_LEDGER.md:5442, 5485)
question: Which weights, swapped from R into RP, restore holding?
prediction_before_data: not recorded
result: input plus recurrent weights restore holding 1.00 (80,440 and 82,918); recurrent alone 0.69-0.71; input alone
  0.89-0.99; at 160,000 only 0.40; attribution depends on time (line 5485)
status: descriptive
instrument_known_answer: not run
in_version_B: no
destination: later paper
reason: mechanism of forgetting after withdrawal and continual learning, out of scope.
sources: EXPERIMENT_LEDGER.md L 84 E

=== BRANCH G78 ===
title: Boundary knowledge in weights or in the current input (L 85 A)
dates: 2026-11-26 (EXPERIMENT_LEDGER.md:5448, 5457, 5506-5507)
question: Is the barrier stop stored in the weights or read from the current episode, and do box-trained networks stop at a visible new barrier?
prediction_before_data: "P-A (Widloski and Foster 2022, rats: replay reroutes at once while place fields stay): box-trained in the barrier world stops in face, and place maps keep median unit correlation above 0.5 away from the barrier." (EXPERIMENT_LEDGER.md:5448; written 2026-11-26; author: registered design)
result: barrier-trained in box 1.28 facing (own free 2.92), 3.29 away; box-trained in barrier world 4.56 facing: does not
  stop; P-A map part holds (correlation 0.999), rerouting part FAILS (5 of 5 box-trained seeds do not stop); recount
  matches (L 85 line 5457; L 88 line 5506)
status: partial
instrument_known_answer: not run (crossed start errors 1.1-2.3 cells, line 5457)
in_version_B: no
destination: later paper
reason: wall-change line, out of scope.
sources: EXPERIMENT_LEDGER.md L 85 A, L 88; project7_retention/reports/data/influence_cross_boundary.csv

=== BRANCH G79 ===
title: Quotient metric in crossed worlds: weights or current views (L 85 B)
dates: 2026-11-26 (EXPERIMENT_LEDGER.md:5449, 5458)
question: Does the D4 quotient coefficient follow the training world or the current world's views?
prediction_before_data: "P-B: D4 follows the test world (input), because section 81 shows D1 grows first." (EXPERIMENT_LEDGER.md:5449; written 2026-11-26; author: registered design)
result: P-B FAILS: s4-trained 0.357 own, 0.144 in s1 world; s1-trained -0.022 own, 0.135 in s4 world; same order in 5 of
  5 seeds (step 0 0.053-0.065): half follows training and half the current views (line 5458)
status: failed
instrument_known_answer: not run (same regression as L 81)
in_version_B: no
destination: supplement
reason: splits the R1 quotient metric into a learned and an input part; secondary to L 81.
sources: EXPERIMENT_LEDGER.md L 85 B, L 88; project7_retention/reports/data/influence_cross_codes.csv

=== BRANCH G80 ===
title: Spacing coefficient in crossed worlds (L 85 C)
dates: 2026-11-26 (EXPERIMENT_LEDGER.md:5450, 5459)
question: Does local spacing follow the current world's view change more than the training world's?
prediction_before_data: "P-C: the test-world coefficient exceeds the train-world coefficient in every seed." (EXPERIMENT_LEDGER.md:5450; written 2026-11-26; author: registered design)
result: P-C FAILS in 2 of 4 crossings (barrier to box 0.97 / -0.05; s1 to s4 0.75 / 0.16; box to barrier 0.34 / 0.63;
  s4 to s1 0.28 / 0.61); train and test view changes correlate 0.82 and 0.94, so coefficients are partly unstable (line 5459)
status: failed
instrument_known_answer: not run (no planted view-metric code)
in_version_B: no
destination: main R3
reason: the only crossed test of the R3 view-change law; it limits R3 to the training world until R3.a and R3.b run.
sources: EXPERIMENT_LEDGER.md L 85 C, L 88

=== BRANCH G81 ===
title: Offline activity with adaptation currents (L 85 D)
dates: 2026-11-26 (EXPERIMENT_LEDGER.md:5451, 5460)
question: Does adding adaptation to silent dynamics give sequential place activity, as Levenstein et al. 2024 report?
prediction_before_data: "Fails if no b meets it in at least half of the worlds." (EXPERIMENT_LEDGER.md:5451; written 2026-11-26; author: registered design)
result: FAILS: worlds meeting the sequence criterion 0, 0, 2, 0, 0 of 36 at b 0 to 3; adaptation moves activity as jumps (line 5460)
status: failed
instrument_known_answer: not run (sequence criterion fixed before; recount 23 of 180 at b 0.3 without the distance criterion, L 88 line 5506)
in_version_B: no
destination: later paper
reason: offline activity and replay, out of scope.
sources: EXPERIMENT_LEDGER.md L 85 D, L 88; project7_retention/reports/data/offline_adaptation.csv

=== BRANCH G82 ===
title: Can needs organise movement content in the forage stores? (L 85 E)
dates: 2026-11-26 (EXPERIMENT_LEDGER.md:5452, 5461, 5464)
question: Does the need state carry information about future place beyond the present pose when actions are withheld?
prediction_before_data: "If the first is positive and the second zero, N7 as registered cannot make needs organise movement content and needs an arm whose rollout withholds the actions." (EXPERIMENT_LEDGER.md:5452; written 2026-11-26; author: registered design)
result: held-out gain 0.055, 0.247, 0.239, 0.121 bits at k 1, 5, 10, 20 (stores_v2); with actions pose is determined;
  N7 as registered measures retention of water, not organisation of replay (lines 5461, 5464)
status: supported
instrument_known_answer: not run (shuffled-needs reference given, line 5461)
in_version_B: no
destination: later paper
reason: need states and foraging, out of scope.
sources: EXPERIMENT_LEDGER.md L 85 E; project7_retention/reports/data/forage_need_gain.json

=== BRANCH G83 ===
title: Selective holding across worlds, and the shared report direction (L 87 parts 1 and 2, L 91)
dates: 2026-11-26 (EXPERIMENT_LEDGER.md:5488-5503, 5535-5540)
question: Do prediction networks hold a context selectively near poses that reveal it in other worlds, and is the report room switch one shared direction?
prediction_before_data: "G1: waiting 1-2 moves from a revealing pose, advantage at least 0.05 in at least 80% of networks of each world that has revealing poses." and "S1: the mean of the other class switches at least 80% of anchors in at least 4 of 5 M7 seeds." (EXPERIMENT_LEDGER.md:5491-5492; written 2026-11-26; author: registered design)
result: G1 holds in 24 of 26 world cells (advantage 0.15-0.29); generality bar NOT cleanly met outside the original maze
  (1 of 2 readable layouts); G3 FAILS; arena advantage is the slow loss of place differences; L 91: six of nine unread
  cells have no revealing pose by construction; S1 holds: other-class mean switches 0.93-1.00 of anchors, random and
  reversed 0.00; one direction carries 0.83-0.97 of squared length (lines 5499-5503, 5537-5540)
status: partial (part 1); supported (part 2)
instrument_known_answer: failed in part (G3 failed, a wrong-place control was added post hoc, line 5495); part 2 random and reversed controls passed
in_version_B: no
destination: main R4
reason: part 2 (shared translation transplant) is R4 evidence; part 1 is room-loss mechanism for the later paper.
sources: EXPERIMENT_LEDGER.md L 87, L 91; cpu-angad use_geometry_20261125/s87/gen2_{0,1}.csv, share.csv, diag91.py

=== BRANCH G84 ===
title: Does horizon or place type set how far from a revealing pose the copy is held? (L 92)
dates: 2026-11-26 (EXPERIMENT_LEDGER.md:5542-5555)
question: Is the reach of holding set by the forecast horizon, the place type, or time since the copy was seen?
prediction_before_data: "If |k20 - k5| < 0.05 in at least 5 of 6 pairs, reach is not set by the horizon." (EXPERIMENT_LEDGER.md:5545; written 2026-11-26; author: registered design)
result: H1 FAILS toward "reach is not set by the horizon": k20 minus k5 within ±0.05 in 6 of 6 pairs (-0.024 to 0.004);
  H2 not testable (room D = 3 has fewer than 30 anchors); H3 FAILS (advantage higher at R 13-20 than R 2-6 in 6 of 6);
  step 0 |advantage| at most 0.015 (lines 5551-5554)
status: failed (registered H1, H3); H2 not testable
instrument_known_answer: not run (wrong-place control; step 0 null)
in_version_B: no
destination: later paper
reason: room-loss mechanism, out of scope.
sources: EXPERIMENT_LEDGER.md L 92; cpu-angad use_geometry_20261125/s92/hz2.py, hz2_{0,1}.csv

=== BRANCH G85 ===
title: What updates first when a wall changes (W1, L 86, L 89)
dates: 2026-11-26 (EXPERIMENT_LEDGER.md:5474-5475, 5515-5521)
question: After a wall is added, does map spacing change before or after blind movement stops at the wall?
prediction_before_data: "W-P1: after the barrier is added, spacing (current-view coefficient above train-view) changes at or before the update at which blind stop reaches half of its final change, in 5 of 5." (EXPERIMENT_LEDGER.md:5475; written 2026-11-26 before training; author: registered design)
result: W-P1 FAILS in the opposite direction in 5 of 5: blind stop half change at 50-165 updates, spacing at 6,023-13,406
  (36 to 160 times earlier); W-P2 holds; W-P3 not supported; W-P4 holds (far map 0.986); recount matches (L 86 line
  5517; L 89 line 5520)
status: failed (W-P1); supported (W-P2, W-P4)
instrument_known_answer: not run (two measures of different sensitivity, line 5521)
in_version_B: no
destination: later paper
reason: wall-change learning order, out of scope.
sources: EXPERIMENT_LEDGER.md L 86 W1, L 89; project7_retention/reports/data/wall_change_boundary.csv, wall_change_codes.csv

=== BRANCH G86 ===
title: Need-directed silent dynamics with actions withheld (F1, L 86, L 90)
dates: 2026-11-26 (EXPERIMENT_LEDGER.md:5466-5473, 5509-5513, 5523-5533)
question: When a predictor is trained with actions withheld, does silent activity move toward the goal of the current need?
prediction_before_data: "P1: withheld true at least 0.5 cell in 4 of 5 seeds." (EXPERIMENT_LEDGER.md:5471; written 2026-11-26 before training; author: registered design)
result: P1 FAILS (0.04, 0.27, 1.02, 0.63, 0.25; 2 of 5 at 0.5); step-0 null higher (0.42 to 1.41); decoder reads need as
  place; P5 FAILS; training diverged at the registered learning rate (three amendments); place error with true needs
  1.83-2.21 cells against 0.40-0.42 yoked (5 of 5); ~$1.30 Vast (L 86 F1 lines 5525-5528; L 90 line 5532)
status: failed
instrument_known_answer: failed (directedness null exceeds trained networks; planted path 5.5-11.3 cells passed, line 5526)
in_version_B: no
destination: later paper
reason: need states and offline activity, out of scope.
sources: EXPERIMENT_LEDGER.md L 86 F1, L 90; project7_retention/analysis/manifold/forage_replay.py; project7_retention/reports/data/forage_replay.csv

=== BRANCH G87 ===
title: Which weights carry the fast stop at a new wall (L 94 A, L 95)
dates: 2026-11-26 (EXPERIMENT_LEDGER.md:5567-5574, 5593-5595)
question: Is the fast movement-rule change after a wall change carried by recurrent, view-input or action-input weights?
prediction_before_data: not recorded (exploratory, designed after L 86 results, line 5565)
result: P with C's recurrent weights 1.99 cells (59% to 94% of the change); view input 6% to 53%; action input at most 6%;
  top 4 singular components 51% to 89%; recount reproduces; blocks do not add (seed 24 sum 112%) (L 94 line 5568-5572; L 95 line 5594)
status: descriptive
instrument_known_answer: not run (own-arm swaps as specificity control, line 5571)
in_version_B: no
destination: later paper
reason: wall-change line, out of scope.
sources: EXPERIMENT_LEDGER.md L 94 A, L 95; project7_retention/analysis/manifold/weight_splice.py; project7_retention/reports/data/wall_splice*.csv

=== BRANCH G88 ===
title: Need-invariant replay decoder and the place-code cost of needs (L 94 B)
dates: 2026-11-26 (EXPERIMENT_LEDGER.md:5576-5582)
question: Does a decoder that cannot read need change the F1 directedness answer, and does the need signal cost the place code?
prediction_before_data: not recorded (exploratory)
result: inv decoder lowers untrained leak 1.10 to 0.28 but the untrained null stays (0.70, 0.61); P1 still fails;
  true minus yoked positive in 5 of 5 (0.44 to 1.68), not evidence (states 12.9 template distances off); place error
  with true needs 1.55 cells against 0.30 yoked (n = 5 each), decoder-artifact alternative rejected (lines 5578-5582)
status: failed (P1); supported (place-code cost)
instrument_known_answer: failed (leak measure gives -0.38 in yoked networks where it should be 0, line 5581)
in_version_B: no
destination: later paper
reason: need states, out of scope.
sources: EXPERIMENT_LEDGER.md L 94 B; project7_retention/reports/data/forage_replay_rescore.csv

=== BRANCH G89 ===
title: Animal comparison for wall-change learning (L 94 C)
dates: 2026-11-26 (EXPERIMENT_LEDGER.md:5584-5588)
question: Do rat barrier studies show local field change, stable far fields and fast behaviour change as the networks do?
prediction_before_data: not recorded (literature reading)
result: supported: local field change and stable far fields (Rivard 2004; Alvernhe 2011; Widloski and Foster 2022);
  rats used a new shortcut on the first run in 73 of 75 sessions (Alvernhe 2008); contrary: 29% CA1 and 54% CA3 far
  fields changed (Alvernhe 2008); network change takes about 100 updates (lines 5585-5588)
status: descriptive
instrument_known_answer: not applicable
in_version_B: no
destination: later paper
reason: wall-change animal comparison belongs with the wall-change line.
sources: EXPERIMENT_LEDGER.md L 94 C

=== BRANCH G90 ===
title: sRSA and dimension for every stored network (L 96)
dates: 2026-11-26 (EXPERIMENT_LEDGER.md:5597-5598, 5644-5648)
question: Across all stored networks, how far does neural distance agree with floor distance, and how many dimensions does the code use, trained against step 0 and inputs?
prediction_before_data: "descriptive, no predictions" (EXPERIMENT_LEDGER.md:5597; written 2026-11-26; author: registered design)
result: 1,366 networks: sRSA median 0.297 trained, 0.180 at step 0, 0.095 for the inputs; above both baselines in 0.70
  of networks; above the owner's 0.6 bar in 111 of 1,366; participation ratio 19.4 against 13.4; top-2 share 0.35
  against 0.61 (lower in 0.98) (L 96 results, lines 5646-5647)
status: descriptive
instrument_known_answer: not run (sRSA penalises folded codes, so low values can be the fold, line 5648)
in_version_B: no
destination: main R2
reason: the largest step-0 against trained comparison in the record (1,366 networks) with an input baseline.
sources: EXPERIMENT_LEDGER.md L 96; cpu-angad use_geometry_20261125/s96/srsa_all.py; project7_retention/reports/data/srsa_all_networks.csv

=== BRANCH G91 ===
title: Topology of the population code by the Gardner et al. 2022 pipeline (L 97)
dates: 2026-11-26 (EXPERIMENT_LEDGER.md:5600-5604, 5632-5633)
question: What shape do the codes have, read by persistent homology with a unit-shuffle null?
prediction_before_data: "Gate ... place x heading must give 1 significant H1 bar and 0 H2 in arenas; place only must give 0 H1 in arenas and 1 H1 on the loop track; random Gaussian points must give 0 significant H1 and H2. If the gate fails in a world, that world's networks are not read." (EXPERIMENT_LEDGER.md:5603; written 2026-11-26; author: registered design)
result: gate FAILS: planted place x heading 46 significant H1 bars (truth 1); place only 40 (truth 0); random 1; a
  pure ring code passes (one bar 87.8); networks not read (L 97 result, line 5633)
status: void
instrument_known_answer: failed (Gardner pipeline on planted place x heading lattices)
in_version_B: unsure (analysis map lists supplementary 1034-1041; grep for "Gardner" found nothing today)
destination: supplement
reason: a failed instrument the paper must disclose (RULES.txt rule 3 names it); usable only for ring variables.
sources: EXPERIMENT_LEDGER.md L 97; cpu-angad use_geometry_20261125/s97/gate.py, gate2.py

=== BRANCH G92 ===
title: Does the first gradient predict the fast recurrent change at a wall? (first L 98 A)
dates: 2026-11-26 (EXPERIMENT_LEDGER.md:5606-5612)
question: Does the step-0 prediction-loss gradient on the recurrent weights point toward the realised fast change after a wall change?
prediction_before_data: "Principle 4 via principle 3 predicts that the top modes match the four recurrent components found in ledger 94." (project5_symmetry/RESULTS_AND_IDEAS.md 10.18, test 2; written 2026-11-26; author: agent proposal approved by owner "lets do the 4", EXPERIMENT_LEDGER.md:5606)
result: cosine of -G with the realised change 0.237-0.317 (added) against 0.068-0.220 own; rank-4 step along -G moves
  the stop 4.34 to 2.80 against realised 2.45 and random 4.35; not specific: top-4 gradient share 0.836-0.895 in wall
  networks and 0.802-0.917 own; "large low-rank error, so learned first" not supported (lines 5609-5612)
status: failed (specificity clause)
instrument_known_answer: passed (random rank-4 step control, line 5610)
in_version_B: no
destination: later paper
reason: wall-change learning order, out of scope.
sources: EXPERIMENT_LEDGER.md first L 98 A (line 5606); project7_retention/analysis/manifold/gradient_modes.py; project7_retention/reports/data/wall_gradient_*.csv

=== BRANCH G93 ===
title: Decoder-free goal views in silent activity (first L 98 B)
dates: 2026-11-26 (EXPERIMENT_LEDGER.md:5614-5620)
question: With the decoder removed, do actions-withheld, true-need networks expect the views of the needed goal during silent steps?
prediction_before_data: not recorded (measure designed after F1 failed, line 5619)
result: actions withheld, true needs, high-need anchors: tau200 vdir10 0.125-0.467, tau600 0.095-0.216; yoked -0.045
  to 0.076; untrained -0.001 to 0.003; peaks near silent step 10; no sequence criterion met (lines 5615-5618)
status: supported (exploratory; needs fresh seeds)
instrument_known_answer: passed (untrained networks read near 0; wake sensitivity vcal 0.260-0.373 against 0.009 untrained, line 5615); place decoder in view space failed its wake check and was dropped (line 5614)
in_version_B: no
destination: later paper
reason: offline activity and need states, out of scope.
sources: EXPERIMENT_LEDGER.md first L 98 B; project7_retention/reports/data/forage_goal_view.csv

=== BRANCH G94 ===
title: Long training and curve forecasts of retention (first L 98 C)
dates: 2026-11-26 (EXPERIMENT_LEDGER.md:5622-5630)
question: Does training to 160,000 updates bring back the door memory in prediction-only rooms, and can retention curves be forecast?
prediction_before_data: "3. Long training at fixed width. If door retention keeps rising toward the ideal observer, the capacity account wins; if it saturates below, principle 2 stands." (project5_symmetry/RESULTS_AND_IDEAS.md 10.18; written 2026-11-26; author: agent proposal)
result: rooms prediction-only door G at lags above 50: all 48 values from 1,818 to 160,000 updates between -0.007 and
  0.011 (6 networks); "doubling training from 80,000 to 160,000 does not bring the door memory back"; curve-forecast
  intervals cover truth in 33-67% of synthetic cases (lines 5623, 5627)
status: supported (no rise); curve forecasts failed their synthetic check
instrument_known_answer: failed for curve forecasts (synthetic recovery coverage 33-67%, line 5627); existing scorers reproduced a stored T-A score exactly (line 5622)
in_version_B: no
destination: supplement
reason: rules out a training-length account of the prediction-only room loss used in R4 and R5.
sources: EXPERIMENT_LEDGER.md first L 98 C; project7_retention/reports/data/curve_forecast.csv, representation_drift.csv

=== BRANCH H01 ===
title: Number of latent variables the code needs
dates: 2026-11-26 to 2026-11-26 (L5635, results L5650)
question: How many world variables (position, heading, room, last moves) does the trained state depend on?
prediction_before_data: "a variable is used if its gain is above 0.02 in at least 4 of 5 networks" (EXPERIMENT_LEDGER.md:5638;
  written 2026-11-26; author: registered design; reading rule, no direction predicted)
result: Trained held-out R2: position 0.50 to 0.61, heading adds +0.27 to +0.39, last action +0.03 to +0.07, world state beyond
  position x heading 0.000; total 0.89 to 0.97; step 0 total -0.15 to 0.26; 7 worlds x 5 seeds (ledger 98 latent, L5652-5653)
status: partial (history step read only on the loop track by the registered rule)
instrument_known_answer: failed (history step: planted previous-pose trace 0.008 to 0.020 against bar 0.02 in 6 of 7 worlds;
  place and heading steps passed; L5651)
in_version_B: no
destination: main R1
reason: It quantifies the strongest alternative to R1 (state is mostly a function of current pose and last move).
sources: EXPERIMENT_LEDGER.md section 98 (latent variables) L5635-5653; cpu-angad ~/symm/results/project7/use_geometry_20261125/s98/latent_{0,1}.csv; recount note L5655-5656

=== BRANCH H02 ===
title: Optimiser swap for loss-weight competition (register test 1)
dates: 2026-11-26 to 2026-11-26 (L5640, results L5673)
question: Does the cross-mode cost of a raised cue weight, and its retention gain, need RMSprop's second-moment normaliser?
prediction_before_data: "Principle 3 predicts that the slope and the cross-mode slowdown change; the capacity account predicts no
  change." (project5_symmetry/RESULTS_AND_IDEAS.md section 10.18 "Tests that discriminate" item 1; written 2026-11-26; author: agent proposal)
result: Non-cue gain change negative in 5 of 5 seeds under RMSprop, Adam and SGD (SGD -0.020 to -0.285); retention gain RMSprop
  +0.376 to +0.460, Adam +0.255 to +0.407 (5 of 5), SGD 3 of 5; n = 5 per optimiser (L5674-5676)
status: supported (RMSprop normaliser rejected as a necessary cause; L5675)
instrument_known_answer: passed (stored RMSprop A3 window 3 reproduces section 39, -0.0693; L5673)
in_version_B: no
destination: later paper
reason: Loss-weight competition is part of the value/learning-speed laws that ledger 134 moves out.
sources: L5640-5679; project7_retention/analysis/manifold/t1_optimizer.py; project7_retention/reports/data/t1_optimizer.csv

=== BRANCH H03 ===
title: Goal views in silent activity, fresh seeds (register test B add-on)
dates: 2026-11-26 to 2026-11-26 (L5681)
question: Do withheld-action networks given true needs expect the needed goal's views in silent rollouts on fresh seeds?
prediction_before_data: "The measure, the comparison (true needs against yoked needs, actions withheld, tau200) and the nulls were
  fixed in section 98 B before these networks were trained." (EXPERIMENT_LEDGER.md:5681; author: registered design)
result: vdir10 true needs 0.175 to 0.364 against yoked -0.003 to 0.004 and untrained -0.001 to 0.001; 5 of 5 against 5 of 5;
  calibration vcal 0.363 to 0.367 both arms (L5682-5683); first-cohort recount in tracker 99 (L5659)
status: supported (expectation of goal views; not a replayed path)
instrument_known_answer: not run (scale in view-distance units uncalibrated; L5685)
in_version_B: no
destination: later paper
reason: Need states and offline activity are out of scope by ledger 134 and R1-R5 program section (c).
sources: L5659, L5681-5685; project7_retention/reports/data/forage_goal_view_fresh.csv

=== BRANCH H04 ===
title: Path or direct expectation of the goal (route instrument)
dates: 2026-11-26 to 2026-11-26 (L5697)
question: Is the need-conditioned goal expectation a walk along the route or a direct prior on the goal's views?
prediction_before_data: "Discriminating test: block the recurrent path (clamp the state) during silence; a direct prior survives,
  internal movement does not." (EXPERIMENT_LEDGER.md:5661; written 2026-11-26; author: agent proposal; the route test was run instead)
result: True-need networks peak at route place j = 8 at silent step 2 in 8 of 10; slope -0.411 to 0.211 against planted walk 0.50
  and planted blend 0; read as a direct goal prior (L5700-5701)
status: supported (direct expectation)
instrument_known_answer: passed (route instrument separates planted walk and blend); failed (ring instrument, not used; L5698-5699)
in_version_B: no
destination: later paper
reason: Offline activity under need is out of scope for the representation-geometry paper.
sources: L5697-5701; project7_retention/analysis/manifold/goal_path.py; project7_retention/reports/data/goal_path.csv

=== BRANCH H05 ===
title: Levenstein-style map picture (section 100 T1, Isomap-Procrustes)
dates: 2026-11-26 to 2026-11-26 (L5663, results L5689)
question: Does the wake code form a 2-D map in the Levenstein et al. 2024 sense, trained against step 0?
prediction_before_data: "Map in their sense if R2 trained > step 0 + 0.2 in at least 4 of 5 networks." (EXPERIMENT_LEDGER.md:5666;
  written 2026-11-26; author: registered design)
result: Isomap R2 trained against step 0: Y1_s1_full 0.957 vs 0.005 (5 of 5); g5 irregular 0.773 vs 0.010 (5 of 5); Y1_s4 0.287
  (5 of 5); N2 C4 0.239 (4 of 5); rooms 0.234 (0 of 5); loop 0.074; radial 0.053; 7 worlds x 5 seeds (L5689)
status: supported (in asymmetric arenas; folded in four-fold arenas)
instrument_known_answer: failed (gate passed on planted place code 0.99 and random 0.0002-0.0006, L5688; but Isomap reads a known
  view-corrected 2-D attractor at 0.19, section 105 battery, R1_R5_program.txt line 174-177)
in_version_B: unsure (main.tex:1200 mentions Isomap; analysis map marks main 909-917 unsure)
destination: main R2
reason: It is the global-isometry instrument behind R2 "training makes the global map"; R2.g must gate it before any sentence.
sources: L5663-5692; cpu-angad use_geometry_20261125/s100/mf_{0,1,2}.csv; script s100/mf.py

=== BRANCH H06 ===
title: Attractor test in darkness (section 100 T2 and amendment 1)
dates: 2026-11-26 to 2026-11-26 (L5667, L5690, amendment L5694-5704)
question: Is the trained code an attractor that holds position when the input is removed?
prediction_before_data: "Attractor if off ratio stays below 2 and position holds in at least 0.5 of starts at step 50 under (a)."
  (EXPERIMENT_LEDGER.md:5667; written 2026-11-26; author: registered design)
result: FAILS in 35 of 35 trained networks; off ratio 3.6 to 4.5 in arenas; with darkness = zero view, stay, heading kept (post hoc)
  still 35 of 35 fail, start position kept at 10 steps in 0.52 to 0.66 (step 0: 0.06 to 0.09) (L5690, L5704)
status: failed
instrument_known_answer: not run (no attractor known answer until section 105; first design zeroed inputs never seen in training, L5695)
in_version_B: unsure (main.tex:928-934 states the networks are not attractors in darkness, from section 105)
destination: supplement
reason: It characterises the dynamics behind R2 and R4 (contracting filter, no attractor) but is not one of R1-R5.
sources: L5667-5704; cpu-angad use_geometry_20261125/s100/mf_*.csv, mf2_*.csv

=== BRANCH H07 ===
title: Offline activity without input (section 100 T3)
dates: 2026-11-26 to 2026-11-26 (L5668, L5691, L5705)
question: Do trained networks generate replay-like trajectories with noise and no input?
prediction_before_data: "Replay-like if continuity exceeds the shuffle null by 0.2 and more than 5 cells are visited, with off ratio
  below 2." (EXPERIMENT_LEDGER.md:5668; written 2026-11-26; author: registered design)
result: FAILS in 35 of 35; 3.5 to 4.0 cells in 200 steps, jump 0.035 to 0.047 cells per step; post hoc darkness rerun 6.9 to 8.6
  cells, still off-manifold (L5691, L5705)
status: failed
instrument_known_answer: failed (untrained networks meet the continuity and coverage parts; L5705)
in_version_B: no
destination: closed: uninformative
reason: The continuity criterion passes untrained networks, and offline activity is out of scope (R1-R5 program section c).
sources: L5668, L5691-5705; cpu-angad use_geometry_20261125/s100/mf2_*.csv

=== BRANCH H08 ===
title: Perturbation spectrum (finite-time Lyapunov exponents)
dates: 2026-11-26 to 2026-11-26 (L5707, results L5713)
question: Are trained networks contracting except along a few slow directions aligned with the position code?
prediction_before_data: "Predictions (b): largest exponent in darkness between -0.1 and 0 and at least 10 exponents below -0.3 in at
  least 4 of 5 networks; alignment at least 5 times random" (EXPERIMENT_LEDGER.md:5711; written 2026-11-26; author: registered design)
result: Near-criticality rejected (exponents above -0.05: median 1 to 4 trained, 31 to 33 at step 0); top-2 slow directions in the
  position tangent at 7.2 to 17.7 x random (35 of 35); darkness range fails in arenas (largest exponent +0.14 to +0.15);
  push criterion does not separate training; 7 worlds x 5 seeds (L5714-5717)
status: partial ((b) partly)
instrument_known_answer: passed (planted linear system exponents 0.000, 0.000, -0.6931; L5713); slow-direction count failed G2 later
  (ESN gives 5 to 12; section 105, L5864)
in_version_B: no
destination: supplement
reason: It supports R2 "training turns an expanding network into a contracting one with slow directions along position".
sources: L5707-5717; cpu-angad use_geometry_20261125/s101/ftle_{0,1,2}.csv

=== BRANCH H09 ===
title: Weight-space perturbations of the learned change
dates: 2026-11-26 to 2026-11-26 (L5719, results L5727)
question: Which part of the learned weight change builds the map, the slow subspace and the prediction loss?
prediction_before_data: "P1 low rank: rank 8 restores at least 80% of the step-0-to-trained gap in loss and in sRSA in at least 4 of
  5 networks per world (the probe spectrum suggests it fails)." (EXPERIMENT_LEDGER.md:5725; written 2026-11-26; author: registered design)
result: P1 FAILS (rank 8 restores 0.48 to 0.79 of the loss gap, 0 of 16 at 0.8); P2 FAILS (5 of 16); P3 HOLDS (top direction raises
  loss 14.7 to 56.0 x random, 16 of 16); trained inputs set contraction, recurrent change places slow directions (L5728-5732);
  rooms n = 1 (L5727)
status: partial
instrument_known_answer: passed (planted rank-2 change recovered to 5.6e-16; L5727); hand-built 2-D attractor needs 47 components
  (section 105, L5871), so low rank is not a test of an attractor
in_version_B: no
destination: supplement
reason: Mechanistic detail for R2 (what training changes), secondary to the geometry claims.
sources: L5719-5732; cpu-angad use_geometry_20261125/s102/wsp_{0,1,2}.csv

=== BRANCH H10 ===
title: Usable value at initialisation predicts hold ratio
dates: 2026-11-26 to 2026-11-27 (L5734, result L5848, recount L5925)
question: Does value reachable from the untrained state (V5 x step-0 decodability) predict the hold ratio better than V5?
prediction_before_data: "U supports the account if its Spearman with rho exceeds V5's by >= 0.2 and its partial correlation given V5
  has a world-bootstrap 95% interval above 0." (EXPERIMENT_LEDGER.md:5742; written 2026-11-26; author: owner)
result: Spearman U 0.968 [0.830, 1.000] against V5 0.904 [0.659, 0.978], gain 0.064 below 0.2; partial 0.835 [0.209, 1.000];
  without the 5 M6 worlds partial 0.432; n = 15 worlds, 55 networks (L5849-5850)
status: failed ("does not support" by the registered rule; clause 1 could not pass, L5736)
instrument_known_answer: passed (planted visible D 1.00, permuted -0.038, confound -0.007; L5855)
in_version_B: no
destination: later paper
reason: Value laws of retention are out of scope (ledger 134; R1-R5 program section c).
sources: L5734-5746, L5848-5858, L5925; project7_retention/reports/data/usable_value.csv; project7_retention/analysis/manifold/usable_value.py

=== BRANCH H11 ===
title: Where new fields form after a barrier (prediction error E against view change D and barrier distance B)
dates: 2026-11-26 to 2026-11-26 (L5748, results L5771, recount L5832)
question: After a wall change, do new fields form where the parent's next-view prediction error was largest, beyond D and B?
prediction_before_data: "E supports the account if its partial Spearman given D and B is above 0 in at least 80% of cross networks
  (8 of 10)" (EXPERIMENT_LEDGER.md:5762; written 2026-11-26; author: registered design)
result: Partial E above 0 in 5 of 10 cross networks, median 0.019 against own -0.086; cross minus own 0.105 [-0.032, 0.201];
  new fields 10.0% against 5.0%; n = 10 per arm (L5775-5777)
status: void (registered known answer (a) failed, so the real result is not read as a test; L5768)
instrument_known_answer: failed (planted E 4 of 10, bar 10 of 10; dose-matched amendment planted B -0.101 against bar 0.1; L5768, L5772)
in_version_B: no
destination: later paper
reason: Wall-change remapping is out of scope (ledger 134); E, D, B are collinear (0.786 to 0.902) in this world pair.
sources: L5748-5780, L5832; project7_retention/analysis/manifold/field_birth.py; project7_retention/reports/data/field_birth.csv

=== BRANCH H12 ===
title: Field-birth strata and detail follow-ups (post hoc)
dates: 2026-11-26 to 2026-11-26 (L5782, L5790)
question: Inside cells whose views changed, does prediction error set field gains and losses beyond view change?
prediction_before_data: not recorded (post hoc, chosen after the pooled null; L5782)
result: Changed cells: partial E above 0 in 10 of 10 cross, median 0.308, against own 4 of 10; unchanged cells negative and mostly
  wall distance; turnover 0.927 and 0.843 of new-field units also lose a field (L5783-5797)
status: descriptive (post hoc; later withdrawn by H16)
instrument_known_answer: passed in part (dose-matched planted E 0.304 and 0.614 in the changed stratum; no stratum known answer for
  losses; L5791, L5796)
in_version_B: no
destination: closed: uninformative
reason: Section 107's registered test (H16) found the effect not specific to the world change; this reading is superseded.
sources: L5782-5797; project7_retention/reports/data/field_birth_strata.csv, field_birth_detail.csv, field_birth_loss.csv

=== BRANCH H13 ===
title: Hand-built known answers battery (CANN-PI, CANN-V, LEAK, ESN) against trained networks (105 part A)
dates: 2026-11-26 to 2026-11-26 (L5799, results L5860)
question: Can the dynamics battery detect an attractor, and how do trained networks compare with hand-built and passive models?
prediction_before_data: "Prediction from sections 100 and 101: mixed or filter-like in every arena." (EXPERIMENT_LEDGER.md:5819;
  written 2026-11-26; author: registered design)
result: G1 FAILS in every arena (dark kept at 10: CANN-PI 0.14 to 0.18, CANN-V weak 0.35 to 0.47, bar 0.9), so no network is
  classified; next-view R2 Y1: trained 0.94, CANN-V strong 0.98, LEAK 0.87, ESN 0.78, step 0 0.66, memoryless 0.60; rooms
  decoding trained 0.62, CANN-V strong 0.58 to 0.63; dark alignment trained 9.1 to 16.7, step 0 4.4 to 4.9, LEAK/ESN 0.5 to 1.5
  (L5863-5879)
status: void (registered classification blocked by G1 failure; descriptive readings only)
instrument_known_answer: failed (G1 kept measure; G2 slow-direction count, ESN 5 to 12; alignment passed; L5863-5864)
in_version_B: main.tex:928-934
destination: main R1
reason: The battery is the input-only and hand-built baseline set (R1.a, R2.g); it shows a view-table attractor predicts as well and loses the room equally.
sources: L5799-5821, L5860-5880, L5834; cpu-angad use_geometry_20261125/s105/battery_[0-3].csv; script s105/battery.py

=== BRANCH H14 ===
title: Self-kept darkness persistence measure (105 amendment 1)
dates: 2026-11-27 to 2026-11-27 (L5894, results L5918)
question: With persistence scored against the start state's own decoded cell, do the known answers pass and how long do trained networks hold position in darkness?
prediction_before_data: "Known-answer bar (fixed now): CANN-PI and CANN-V weak self-kept at 10 at least 0.9 in every arena; LEAK
  and ESN self-kept at 10 below 0.5." (EXPERIMENT_LEDGER.md:5895; written 2026-11-27, post hoc after G1 failed; author: registered design)
result: CANN-PI fails (0.32 to 0.45); CANN-V weak 0.93 to 0.98, LEAK 0.09 to 0.25, ESN 0.05 to 0.20 pass; trained self-kept at 10
  and 50: Y1 0.65 and 0.17, G5 0.69 and 0.14, rooms 0.57 and 0.45, loop 0.99 and 0.77; step 0 0.08 to 0.24 (L5919-5920)
status: descriptive (persistence not used to classify by the amendment rule)
instrument_known_answer: failed (CANN-PI; decoder tie-breaking among identical bumps; L5919)
in_version_B: no
destination: supplement
reason: Instrument disclosure for the darkness measures that version B and R2 use; the hold is between passive filters and an attractor.
sources: L5894-5895, L5918-5921; cpu-angad use_geometry_20261125/s105/dark_job*.csv; battery_dark.py

=== BRANCH H15 ===
title: Trained continuous-time and no-LayerNorm cells (105 part B)
dates: 2026-11-27 to 2026-11-28 (L5822, launch L5891, results L5941, storage loss L5948)
question: Does a slower (leaky) update create an attractor, and does LayerNorm change the map?
prediction_before_data: "P-B1. If the one-step overwrite explains the missing attractor, the layernorm alpha 0.2 networks are
  attractor-like (rule above) in at least 4 of 5 networks per arena" (EXPERIMENT_LEDGER.md:5826; written 2026-11-26; author: registered design)
result: P-B1 FAILS: alpha 0.2 self-kept at 10 0.40 (Y1) and 0.42 (G5) against parents 0.65 and 0.69; alignment 2.92 and 2.49;
  sRSA 0.52 and 0.51 against 0.67 and 0.57. No-LN alpha 1: sRSA 0.81 against 0.67 (Y1), self-kept at 50 0.35 against 0.17; n = 5
  (one group 4) per arm; leaky arms loss 2.8 to 3.4 x parents (L5943-5946)
status: failed (P-B1; undertraining not excluded, L5944)
instrument_known_answer: passed (gate: ckpt_0 equals parents to 0.0, alpha 1 reproduces current cell; L5834); battery gates as H13/H14
in_version_B: no
destination: supplement
reason: Cell generality for R1.d and R2 (the map depends on LayerNorm); intermediate checkpoints of 32 of 40 networks are lost (section 110).
sources: L5822-5828, L5891-5892, L5915-5916, L5941-5953; cpu-angad use_geometry_20261125/s105/Brun/B_job*.csv, s105/partB_runs

=== BRANCH H16 ===
title: Turnover after a barrier: occupancy, immediate against learned change, development
dates: 2026-11-26 to 2026-11-27 (L5836, result L5882, recount L5926)
question: Is the error effect on code change explained by occupancy, and is there a fast sensory and a slow error-driven part?
prediction_before_data: "H2 two timescales (cross networks): partial of I with D (controls E_0, O, Wd, B) above 0 in at least 8 of
  10, AND the paired difference ... has a 95% bootstrap interval above 0." (EXPERIMENT_LEDGER.md:5842; written 2026-11-26; author: registered design)
result: H1 FAILS second clause (cross 0.218 [0.020, 0.390], own 0.120; cross minus own 0.098 [-0.133, 0.450]); H2 FAILS (immediate
  change follows E_0 0.340; learned minus immediate -0.068); H3 FAILS (7 of 10, bar 8); n = 10 per arm (L5884-5886)
status: failed (two-timescale prediction withdrawn; L5889)
instrument_known_answer: passed (planted E_0 10 of 10, 0.612; planted O 0.051; D^4 0.030; planted I 10 of 10; L5883)
in_version_B: no
destination: later paper
reason: Wall-change remapping is out of scope (ledger 134); the null is informative for the "surprise-driven remapping" account.
sources: L5836-5846, L5882-5889, L5926; project7_retention/analysis/manifold/fb_dev.py; project7_retention/reports/data/field_turnover_dev.csv

=== BRANCH H17 ===
title: Erased or overlaid: room identity inside the translated rooms
dates: 2026-11-27 to 2026-11-28 (L5897, known answers L5930, result L5932, recount L5939)
question: Inside the rooms, is the room erased from the state or still present in a form a pooled linear readout misses?
prediction_before_data: "ERASED: d below 0.05 x its 4-10 value, or at most 3 x the float floor, in at least 6 of 8, AND every gated
  nonlinear instrument ... at most 0.55 in at least 6 of 8." (EXPERIMENT_LEDGER.md:5913; written 2026-11-27; author: registered design)
result: ERASED: twin difference 0.207, 0.032, 0.003, 0.000, 0.000 place steps at lags 4-10 to 31-50 against step 0 1.342 to 0.864;
  sparse-code L1 0.012 and MLP at most 0.039 at lags 21-50; corridor arm keeps 0.59 to 0.64; n = 8 networks (L5932-5938)
status: supported (ERASED in 8 of 8; OVERLAID in 0 of 8)
instrument_known_answer: passed (twin difference, sparse-code L1, MLP); failed (centred kNN, single latent; excluded; L5930)
in_version_B: main.tex:495-502
destination: main R4
reason: It is the decoder-free proof that prediction alone merges the two room copies (R4 prediction-only collapse).
sources: L5897-5914, L5930-5939; project7_retention/reports/data/room_overlay.csv; project7_retention/analysis/symmetry_followup/overlay.py

=== BRANCH H18 ===
title: Does the fold depend on the cell?
dates: 2026-11-28 to 2026-11-28 (L5955, results L5963)
question: Does the fold survive a change of recurrent cell (leaky, no LayerNorm)?
prediction_before_data: "Every cell passes the Y1 rule at ckpt_80000 in Y1_s1_full, in at least 4 of 5 seeds, and no cell folds at
  ckpt_0 beyond what the parents' step 0 shows." (EXPERIMENT_LEDGER.md:5961; written 2026-11-28; author: registered design)
result: Empty test: both worlds have a trivial quotient, F_q is nan in all 100 rows; loader hazard found and fixed (old loader gives
  sRSA 0.624 against 0.839) (L5965-5967)
status: void
instrument_known_answer: passed (fixed loader reproduces stored parents exactly; L5966)
in_version_B: no
destination: closed: uninformative
reason: Wrong worlds chosen; the cell-generality question for R1 needs training on s4_absent or s4_harmonic2 (L5968, R1.d).
sources: L5955-5968, L5927; cpu-angad use_geometry_20261125/s111/s111_fold.csv

=== BRANCH H19 ===
title: Training dark stretch and darkness hold
dates: 2026-11-28 to 2026-11-28 (L5970, results L6023)
question: Does a longer training rollout (k = 5, 13, 20) lengthen how long position is held in darkness?
prediction_before_data: "Self-kept at 20 dark steps rises with k: one-sided Jonckheere-Terpstra over k = 5 < 13 < 20, n = 6 per arm,
  exact or 10,000-permutation p below 0.05, and median k = 20 minus median k = 5 at least 0.1." (EXPERIMENT_LEDGER.md:5975;
  written 2026-11-28; author: registered design)
result: Primary FAILS: self-kept at 20 medians 0.518, 0.563, 0.563; JT p = 0.27; k20 minus k5 +0.045; n = 6 per arm (L6025)
status: failed
instrument_known_answer: passed in part (battery of H13/H14; CANN-PI failed there)
in_version_B: no
destination: later paper
reason: Memory-horizon causes are out of scope (ledger 134).
sources: L5970-5978, L6023-6027; cpu-angad use_geometry_20261125/s112/s112_scores.csv

=== BRANCH H20 ===
title: BVC and SR models against prediction error for field births
dates: 2026-11-27 to 2026-11-28 (L5980, result L6006, recount L6029)
question: Do a boundary-vector-cell model and a successor-representation model predict where new fields form as well as E?
prediction_before_data: "Readings: C only, C beats E; both, ...; E only, E beats C; neither, no unique information either way"
  (EXPERIMENT_LEDGER.md:5999; written 2026-11-27; author: registered design; no direction preferred)
result: BVC known answer failed, not read; SR "SR only" with linear rank controls (4 of 4 variants), unresolved with decile-dummy
  controls (2 of 2); n = 10 per arm (L6007-6021); analysis map quotes "0.570 [0.475, 0.618]"
status: partial
instrument_known_answer: failed (BVC planted: partial E given BVC 0.108 against bar 0.1; L6008)
in_version_B: no
destination: later paper
reason: Wall-change remapping is out of scope; H21 later showed the SR effect depended on a failing control.
sources: L5980-6021, L6029; project7_retention/analysis/manifold/fb_race.py; project7_retention/reports/data/field_birth_race.csv

=== BRANCH H21 ===
title: SR effect against a smooth map, and a BVC place-cell test
dates: 2026-11-27 to 2026-11-28 (L6047, result L6084)
question: Is the SR field-birth effect more than a geometry-only map centred on the changed cells, and does a BVC place-cell map beat E?
prediction_before_data: "a population produces duplicates near the inserted barrier if its inserted rate is at least 0.05 AND at
  least 2 x its removed rate" (EXPERIMENT_LEDGER.md:6073; written 2026-11-27; author: registered design)
result: Part A "not separable from a geometry-only map" under controls P and N; Part B "neither"; BVC place-cell model makes duplicate
  fields, networks do not; analysis map quotes "0.144 [-0.087, 0.224]" (L6085, L6098)
status: failed (the section 113 "SR beats E" reading withdrawn; L6098)
instrument_known_answer: failed (linear rank control fails a known answer; L6098)
in_version_B: no
destination: later paper
reason: Wall-change remapping is out of scope; the duplicate-field contrast with BVC is a candidate for that paper.
sources: L6047-6098; project7_retention/analysis/manifold/fb_race2.py; project7_retention/reports/data/field_birth_race2.csv

=== BRANCH H22 ===
title: What sets the 10 to 20 step memory horizon (noLN, quiet, CTRNN arms)
dates: 2026-11-28 to 2026-11-28 (L6035, gates L6077, result L6103)
question: Does one cause set the dark hold, room memory inside rooms and over-folding?
prediction_before_data: "One cause: an arm that lengthens the dark hold also raises room memory and lowers over-folding. Separate
  causes: an arm moves the dark hold alone." (EXPERIMENT_LEDGER.md:6042; written 2026-11-28; author: registered design)
result: No arm moves the dark hold (noLN +0.08, Holm 0.083 and 0.143; bar +0.10); CTRNN raises room G 11-15 0.287 against 0.092 but is
  undertrained (loss 4.1 x); over-folding not moved; n = 5 per group (L6107-6112)
status: failed (neither registered reading holds)
instrument_known_answer: passed (gates G1-G3; reproduction of section 112 row; L6079-6081, L6105); failed (wake R2 ridge -2.2 in Y1, not read; L6111)
in_version_B: no
destination: later paper
reason: Memory-horizon causes are out of scope (ledger 134).
sources: L6035-6042, L6077-6081, L6103-6112; cpu-angad ~/symm/results/project7/horizon_cause_20261128

=== BRANCH H23 ===
title: Map flexibility after a wall change: savings and structure kept
dates: 2026-11-28 to 2026-11-28 (L6115, result L6168)
question: After a wall change, does a network relearn faster than a fresh one and keep its cell geometry (Whittington et al. 2020 claim)?
prediction_before_data: not recorded (decision readings at L6128 not quoted in this extract; TEM quote at L6116 is the motivation)
result: Relearns the 1-step view prediction in about 2% of the updates a fresh network needs; keeps cell geometry, unit fields and
  population vectors at 0.97 to 0.99 of no-change values; analysis map quotes "0.983 [0.954, 0.999]"; sRSA and q = 0.9 loss
  statistics carry no information (T = 0 in 10 of 10) (L6170-6172, L6205)
status: supported (small world change; L6170)
instrument_known_answer: passed (130 known-answer rows in map_flex.csv; L6168)
in_version_B: no
destination: later paper
reason: Wall-change learning is out of scope; the world change is one barrier, too small to test TEM across environments.
sources: L6115-6205; project7_retention/analysis/manifold/flex.py; project7_retention/reports/data/map_flex.csv

=== BRANCH H24 ===
title: When the map forms, and whether step-0 position share predicts it
dates: 2026-11-28 to 2026-11-28 (L6137, result L6150)
question: Does the onset of the map fall as the step-0 position share rises, and does a longer horizon raise that share?
prediction_before_data: "H1: the onset (update at which sRSA reaches half its step-0-to-80,000 gain) falls as the step-0 position
  share PS_g rises. H2: a longer prediction horizon raises PS_g." (EXPERIMENT_LEDGER.md:6140; written 2026-11-28; author: registered design)
result: H1 untestable in wall and odour (all onsets censored); rooms Spearman +0.204 [-0.188, 0.561] against bar <= -0.6; H2 reversed
  in Y3 (-0.580, -0.896); sRSA is not monotone (random 0.25 to 0.30, dips, peaks near 1,133 updates) (L6155-6164)
status: failed
instrument_known_answer: passed (synthetic known answers only; L6137); the half-gain onset is undefined on non-monotone curves (L6164)
in_version_B: no
destination: later paper
reason: Map onset is out of scope (ledger 134 branch rule); the non-monotone sRSA curve matters for R2 wording.
sources: L6137-6164; project7_retention/analysis/manifold/map_onset.py; project7_retention/reports/data/map_onset.csv

=== BRANCH H25 ===
title: Hindsight analysis of the memory and darkness failures
dates: 2026-11-28 to 2026-11-28 (L6207)
question: Do the memory and darkness failures of sections 100 to 116 share one mechanism in the weights and dynamics?
prediction_before_data: not recorded (post hoc, not registered; L6207)
result: Rooms parents tau10 9.87 steps (n = 5); across 4 groups tau10 with interior G Spearman 0.699 (n = 20), within groups -0.15;
  refitted dark decoder keeps 0.932 of accuracy at 50 dark steps in rooms, 0.454 in Y1 noisy (L6210-6213)
status: descriptive (post hoc)
instrument_known_answer: passed (agent reports 24 of 24 known answers; L6209)
in_version_B: main.tex (analysis map: main 521-523)
destination: later paper
reason: Memory-horizon mechanism is out of scope; the refitted decoder shows the rooms dark-hold failures were a decoder shift.
sources: L6207-6215; cpu-angad ~/symm/results/project7/hindsight_20261128/hs_all.csv, REPORT.md

=== BRANCH H26 ===
title: Hindsight analysis of the whole program; two-state report networks
dates: 2026-11-28 to 2026-11-28 (L6217)
question: Which few causes explain the failed, null and withdrawn results, and what distinguishes report-trained networks?
prediction_before_data: not recorded (post hoc, not registered; L6217)
result: 68 inventory rows: fading memory 18, nearby-payoff objective 14, broken measures 16, input symmetry 9, unexplained 11;
  report networks split twin pairs in 0.839 to 0.979 against 0.006 at p = 0 (n = 6 per rate); W_hh stable rank 21.3 to 2.7
  (L6219-6224)
status: descriptive (post hoc; causal role untested, L6224)
instrument_known_answer: not run (fixed-point finder has no known-answer gate; R4.i)
in_version_B: no
destination: supplement
reason: The two-state split is R4 evidence that needs R4.i gating first; the inventory is the agent's judgment.
sources: L6217-6228; cpu-angad ~/symm/results/project7/hindsight_full_20261128/REPORT.md, hf_r5_all.csv

=== BRANCH H27 ===
title: Input-scale causal test of fading memory
dates: 2026-11-28 to 2026-11-28 (L6229)
question: Does the input drive set tau10 causally at a fixed trained checkpoint?
prediction_before_data: not recorded in this extract (prediction in I/PREDICTION.md, sha256 0001fd6630b41d2f, written 10:47:57 UTC
  before the first output; L6229)
result: Rooms parents tau10 71.34, 15.40, 9.875, 7.073, 4.164 steps at input x 0.5 to 2 (n = 5); c < 1 confounded with damage
  (loss 9.1 to 146.7 x); LN identity makes input and recurrence one ratio (L6232-6235)
status: partial (c > 1 direction not explained by damage)
instrument_known_answer: passed (tau10 known answer ln 0.1 / ln 0.8 = 10.32, cited L6540); damage control run (L6234)
in_version_B: main.tex (analysis map: main 523-525)
destination: later paper
reason: Memory-horizon mechanism is out of scope (ledger 134).
sources: L6229-6239; cpu-angad ~/symm/results/project7/input_scale_20261128/results.csv

=== BRANCH H28 ===
title: Input gain at training and memory length
dates: 2026-11-28 to 2026-11-28 (L6242, result L6324)
question: Does training with a fixed input multiplier give a different tau10, or does training restore the parents' balance?
prediction_before_data: "Two readings, fixed now. Training restores the balance: tau10 in each arm within a factor 1.25 of the parent
  median." (EXPERIMENT_LEDGER.md:6248; written 2026-11-28; author: registered design)
result: No arm moves tau10; every median ratio inside the 1.25 band; room memory falls by about a third in both arms (L6332-6342);
  5 seeds per group, 30 networks
status: supported ("training restores the balance")
instrument_known_answer: passed (gates G1-G4; L6255)
in_version_B: main.tex (analysis map: main 524-531)
destination: later paper
reason: Memory-horizon mechanism is out of scope (ledger 134).
sources: L6242-6256, L6324-6342; cpu-angad ~/symm/results/project7/input_gain_20261128/s122_networks.csv

=== BRANCH H29 ===
title: Sequential arenas pilot on RL_for_pRNN (policy and steps to a map criterion)
dates: 2026-11-28 to 2026-11-28 (L6257, result L6284)
question: Does the policy that generates experience change how fast the pRNN reaches a map criterion, its savings and forgetting?
prediction_before_data: not recorded (pilot measures throughput and steps to criterion; L6259)
result: A1 steps to criterion: random 491,520; need 884,736; curious 983,040 to 1,179,648; A2 criterion at ceiling (T = 0 in 6 of 6);
  occupancy need 4.80 of 7.43 bits; 2 seeds (L6287-6294)
status: descriptive (full run precondition failed, L6296)
instrument_known_answer: passed (planted place code meets criterion; random and shuffled do not; L6272)
in_version_B: no
destination: later paper
reason: Policy-generated experience is out of scope (ledger 134).
sources: L6257-6296; cpu-angad ~/symm/results/project7/seqarena_pilot_20261128

=== BRANCH H30 ===
title: Sequential arenas full run: map acquisition, transfer and forgetting by policy
dates: 2026-11-28 to 2026-11-28 (L6300, result L6344)
question: Does the policy change how fast and how well the pRNN acquires, transfers and forgets arena maps?
prediction_before_data: not recorded (registered analysis script, sha256 c6a6321c, no direction stated in this extract; L6308)
result: Random reaches the random-policy A1 level first (557,056 env steps at q = 0.8); A1 end ratio need 0.445, curious 0.525 against
  random 0.277 (lower is better); 35 runs, 5 seeds (L6345-6367)
status: descriptive
instrument_known_answer: passed (probe gates of section 123); confound note on evaluation probe (L6524)
in_version_B: no
destination: later paper
reason: Policy-generated experience is out of scope (ledger 134).
sources: L6300-6367; cpu-angad ~/symm/results/project7/seqarena_full_20261128/result/per_seed.csv

=== BRANCH H31 ===
title: Yoked replay: order or content of PPO experience
dates: 2026-11-28 to 2026-11-29 (L6369, result L6408)
question: Does the order or the content of PPO-generated experience make the pRNN map worse?
prediction_before_data: not recorded in this extract (registered readings (S), (N) in yoked_analysis.py sha256 74cf5f80; L6376)
result: Curious: shuffled 0.5245 against ordered 0.5250 (content); need: shuffled 0.3807 against ordered 0.4454, random 0.2871
  (mixed: order and content); R-shuf control 0.2781; 5 seeds (L6420-6435)
status: supported (curious (S)); partial (need mixed)
instrument_known_answer: passed (K0 ordered replay bitwise equal; shuffle control within 0.009; L6429-6430)
in_version_B: no
destination: later paper
reason: Policy-generated experience is out of scope (ledger 134).
sources: L6369-6435; cpu-angad ~/symm/results/project7/seqarena_yoked_20261129/result/per_seed.csv

=== BRANCH H32 ===
title: Action-matched random policy
dates: 2026-11-29 to 2026-11-29 (L6438, result L6509)
question: Do the marginal action frequencies of PPO experience make the pRNN map worse?
prediction_before_data: not recorded in this extract (registered readings in score_matched.py sha256 4ae07614; L6444)
result: M-cur median 0.4952 against Y-shuf 0.5245, (A) FAILED 3 of 5; M-need median 0.3026 against Y-shuf 0.3807, within 0.05 in
  0 of 5, near random 0.2871 (L6515-6516); 5 seeds per arm
status: partial (curiosity reproduced by its action frequencies in part; need not)
instrument_known_answer: passed (section 125 gates reused)
in_version_B: no
destination: later paper
reason: Policy-generated experience is out of scope (ledger 134).
sources: L6438-6516; cpu-angad ~/symm/results/project7/seqarena_matched_20261129/result/per_seed.csv

=== BRANCH H33 ===
title: Census of the door result over every stored translated-room network
dates: 2026-11-29 to 2026-11-29 (L6465, result L6530)
question: Does the loss of the room after interior steps hold across every stored network setting?
prediction_before_data: not recorded in this extract (gate rule at L6470; groups and expectations at L6468)
result: Prediction-only networks: 99 LOSE, 2 INTERMEDIATE, 0 KEEP of 101 at lags 16 to 50; KEEP in room-report arms 20 of 20 and
  in CTRNN (alpha 0.2, lr x 5) 5 of 5 (returned 0.696); four times the training leaves returned -0.017 to -0.009 (L6532-6535)
status: supported
instrument_known_answer: passed (net_census.py reproduces stored R1 parts exactly; gate L6470); 10 jobs failed the world check (L6531)
in_version_B: main.tex:477; supplementary.tex:1927
destination: main R4
reason: It establishes prediction-only collapse across width, window, path, noise, LayerNorm, horizon and training length (R4 baseline).
sources: L6465-6470, L6530-6535; cpu-angad ~/symm/results/project7/census_20261129/census_rows.csv, census_groups.csv

=== BRANCH H34 ===
title: Convergence time by cell (128 F1)
dates: 2026-11-29 to 2026-11-29 (L6537, result L6553)
question: Do cells that keep the room have longer convergence time tau10?
prediction_before_data: not recorded (registered, then corrected to a POSTDICTION: values were computed earlier in section 119; L6554)
result: tau10 parents 9.875, CTRNN 16.603 (5 of 5 above every parent), noLN 11.19, quiet 7.244; quiet still loses the room (L6555-6556)
status: descriptive (postdiction)
instrument_known_answer: passed (tau10 known answer 10.32; L6540)
in_version_B: no
destination: later paper
reason: Room-loss mechanism moves to a later paper (ledger 134).
sources: L6537-6557; cpu-angad ~/symm/results/project7/hindsight_20261128/hs_all.csv

=== BRANCH H35 ===
title: View gain of a hand-built attractor and room retention (128 F2)
dates: 2026-11-29 to 2026-11-29 (L6541, result L6559)
question: Does strong view correction erase the room in a hand-built attractor (account B, view correction against memory)?
prediction_before_data: registered falsifier "retention does not fall with g" (EXPERIMENT_LEDGER.md:6564; written 2026-11-29; author: registered design)
result: Retention 0.593, 0.606, 0.626, 0.759, 0.947, 0.817 at gain 0 to 3; place error 4.961 to 0.008 cells; 2,054 anchors each (L6563)
status: failed (falsifier fires; L6564)
instrument_known_answer: passed (known.json in F2; L6559)
in_version_B: no
destination: later paper
reason: Room-loss mechanism moves out (ledger 134); the result says a held bump keeps the room under strong view correction.
sources: L6559-6565; cpu-angad ~/symm/results/project7/why_room_20261129/F2/f2_results.csv

=== BRANCH H36 ===
title: Masked training and the leaky cell at longer training
dates: 2026-11-29 to 2026-11-29 (L6544, interims L6611 and L6786, result L6900)
question: Does forced integration (views on 1 step in 6) or a slower update keep the room at a loss comparable to the parents'?
prediction_before_data: "Does forcing integration ... or a slower update (leaky cell) keep the room after interior steps, at a loss
  comparable to the parents'?" (EXPERIMENT_LEDGER.md:6546; question; decision "loss within 1.5 x" at L6789 and L6902; author: registered design)
result: Leaky at 320,000: returned 0.667, KEEPS 5 of 5, loss 1.33 x parents, so "a slower update keeps the room at matched training";
  keep fades by lag 31-50 (0.241); masked LOSES 5 of 5 on its schedule (returned 0.027) (L6901-6904)
status: supported (leaky); failed (masked keeps nothing)
instrument_known_answer: passed (census decoder as H33)
in_version_B: main.tex:486-491
destination: later paper
reason: Room-loss mechanism moves out (ledger 134); version B already cites the leaky keep and must be checked against 320,000 values.
sources: L6544-6575, L6611, L6786-6789, L6900-6907; cpu-angad ~/symm/results/project7/masked_leaky_20261129/score/rows_320000.csv

=== BRANCH H37 ===
title: Probe-statistics test of the PPO map deficit
dates: 2026-11-29 to 2026-11-29 (L6575, result L6873)
question: Is the worse map of PPO experience a train/test shift of the input statistics on the evaluation probe?
prediction_before_data: not recorded in this extract (covariate-shift hypothesis (T) stated at L6577)
result: Deficit stays on the matched probe: need d 0.1637 default, 0.1474 matched (4 of 4); curious 0.2436 and 0.1122 (5 of 5);
  mneed no default deficit 0.0174 (L6876-6879)
status: failed (covariate-shift account; each deficit is "representation")
instrument_known_answer: passed (24 of 25 networks pass checks; one excluded; L6874)
in_version_B: no
destination: later paper
reason: Policy-generated experience is out of scope (ledger 134).
sources: L6575-6610, L6872-6882; cpu-angad ~/symm/results/project7/seqarena_probe_20261129/result/scores.csv

=== BRANCH H38 ===
title: What erases the room within networks: per-step contraction (second 130, S1 and S2)
dates: 2026-11-29 to 2026-11-29 (L6620, S2 result L6632, correction L6662)
question: Within a network, which histories keep the room and which single steps erase it: overwrite or contraction?
prediction_before_data: "P1: in trained default-cell networks, median r is negative in the interior and near zero in the arm (|median
  r| < 0.02)" (EXPERIMENT_LEDGER.md:6626; written 2026-11-29; author: registered design)
result: Per-step factor interior: step 0 0.993, trained 0.925, leaky 0.848 (corrected: leaky 0.843 against 0.593, P3 HOLDS);
  stay steps contract as much as moves (0.918 against 0.940): contraction, not overwrite; 26 networks (L6633-6635, L6665)
status: partial (P1 in part; P2 contraction; P3 corrected to holds)
instrument_known_answer: not run (decoder-free paired paths; float floor from section 108)
in_version_B: no
destination: later paper
reason: Room-loss mechanism moves out (ledger 134).
sources: L6620-6638, L6662-6666; cpu-angad ~/symm/results/project7/within_20261129/S2/summary.csv

=== BRANCH H39 ===
title: Rectification test of the room loss (130 S2b)
dates: 2026-11-29 to 2026-11-29 (L6640)
question: Is the room difference lost because its units are switched off by the ReLU?
prediction_before_data: not recorded in this extract
result: FAILS: from lag 11 both runs share about 185 active units and the difference is carried by units active in both (L6644); 21 networks
status: failed
instrument_known_answer: not run
in_version_B: no
destination: later paper
reason: Room-loss mechanism moves out (ledger 134).
sources: L6640-6646; cpu-angad ~/symm/results/project7/within_20261129/S2b; units_by_lag.py

=== BRANCH H40 ===
title: Gain of the step map along the room difference (130 S3)
dates: 2026-11-29 to 2026-11-29 (L6647, result L6653)
question: Does the trained map contract the room difference because of place (the whole local map) or direction (the room axis)?
prediction_before_data: "(a) holds if g_rand and g_max are both much lower in the interior than in the arm while g_room / g_rand is
  similar in the two places." (EXPERIMENT_LEDGER.md:6650; written 2026-11-29; author: registered design)
result: Place rejected; direction holds: g_rand about 0.50 in interior and arm; g_room / g_rand 1.14 to 1.42 interior against about
  1.8 arm; step 0 1.64 to 1.71 everywhere; leaky ratio 1.00 interior (L6655-6658); 21 networks
status: supported (direction account)
instrument_known_answer: passed (linearisation check g_room / realised 1.000 interior; L6654)
in_version_B: no
destination: later paper
reason: Room-loss mechanism moves out (ledger 134).
sources: L6647-6661; cpu-angad ~/symm/results/project7/within_20261129/S3; gain_s3.py

=== BRANCH H41 ===
title: Failure analysis of the masked arm
dates: 2026-11-29 to 2026-11-29 (L6668)
question: Did masked networks fail to integrate, or does integration not carry the room?
prediction_before_data: not recorded (post hoc; L6668)
result: Masked networks integrate room-local position across five viewless steps (about 0.97) and lose the room anyway (L6672)
status: descriptive (post hoc)
instrument_known_answer: not run
in_version_B: no
destination: later paper
reason: Room-loss mechanism moves out; the result shows a room-local integrator is one map for both rooms (relevant context for R1).
sources: L6668-6673; cpu-angad ~/symm/results/project7/within_20261129/S3m, pos/, posf/

=== BRANCH H42 ===
title: Known-answer test of predictive-pressure measures in a deep linear network (first 131, Test 1)
dates: 2026-11-29 to 2026-11-29 (L6679, results L6740)
question: Which measure of training signal per distinction recovers the known learning speed of deep linear network modes?
prediction_before_data: not recorded in this extract (registered measures (i) to (iv) and gate G0 at L6680; quote not extracted)
result: G0 slopes -0.932 to -0.912; projected gradient (iii) PASS, slopes 0.979 to 1.022, null CI [-0.0003, 0.0160]; V5-style loss
  reduction, payoff per event and NTK measures FAIL; n = 5 seeds x 6 strengths (L6741-6747)
status: supported (projected gradient passes; linear networks only)
instrument_known_answer: passed (G0 and projected gradient on Saxe et al. 2014 known answer; L6741-6742)
in_version_B: no
destination: main R2
reason: It validates the projected-gradient instrument that R2.d needs; a nonlinear-RNN known answer is still missing.
sources: L6674-6686, L6734-6747; cpu-angad ~/symm/results/project7/pressure_duvelle_20261129/instance/t1/t1_summary.json

=== BRANCH H43 ===
title: Compartment identity against time since entry in Duvelle et al. 2021 CA1 data (first 131, Test 2)
dates: 2026-11-29 to 2026-11-29 (L6687, amendment L6715, results L6749)
question: Does CA1 population activity carry compartment identity in identical boxes, and does it decay after entry as the networks' does?
prediction_before_data: "Model prediction (sections 127 to 130): identity that coming views do not reveal decays after entry unless a
  mechanism holds it." (EXPERIMENT_LEDGER.md:6689; written 2026-11-29; author: registered design)
result: Rat-mean accuracy 0.408 to 0.501 against chance 0.25 in every bin; 40+ s minus 0-2 s -0.062 [-0.109, -0.014] (decay by the
  registered rule), but the shuffle null falls 0.228 to 0.193; null-corrected -0.026 [-0.088, 0.037]; 5 rats, 29 days (L6750-6753;
  corrected value from R1_R5_program.txt line 427-429)
status: partial (registered decay reading does not survive the post hoc null correction; undecided)
instrument_known_answer: not run (shuffle null only; no planted code; R1_R5_program.txt line 429)
in_version_B: no (Duvelle cited only at main.tex:81)
destination: main R5
reason: It is the second rat data set for the R5 holding mismatch; it needs R5.d (time-shifted null) before use.
sources: L6687-6694, L6715, L6749-6753; cpu-angad ~/symm/results/project7/pressure_duvelle_20261129/instance/t2/t2_summary.json, posthoc_nullcorr.json

=== BRANCH H44 ===
title: Inside the map: composition, room axis and stability (second 131)
dates: 2026-11-29 to 2026-11-29 (L6695, result L6708)
question: What is the representation made of, where does the room sit in it, and how stable is it over training and revisits?
prediction_before_data: not recorded in this extract (exploratory registration L6695)
result: Shared room-local map 0.80 to 0.87 of state variance trained against 0.11 to 0.25 at step 0 (n = 8); room part interior 0.004
  at lags 11-50, arm 0.087 to 0.092; CKA 84,638 to 320,000 0.991; revisit distance trained 0.33 to 0.35 place steps against step 0
  1.96 to 2.35 (L6709-6712); 41 checkpoints
status: descriptive ("stability trades against memory" not supported by the independent check; L6814)
instrument_known_answer: not run (independent check of 127 to 132 by a fresh agent, L6805-6816)
in_version_B: no
destination: main R2
reason: The step-0 against trained shared-map share is R2 evidence (made by training, not given at step 0).
sources: L6695-6713, L6805-6816; cpu-angad ~/symm/results/project7/inside_map_20261129/summary.json

=== BRANCH H45 ===
title: Loss-landscape test: pressure or drift (132 G)
dates: 2026-11-29 to 2026-11-29 (L6727, result L6756)
question: At the trained point, does the prediction-loss gradient actively remove the room, or is retention a flat direction?
prediction_before_data: "Pressure: lowering the prediction loss actively removes the room inside the rooms (the loss gradient points
  against retention). Drift: retention is a flat direction of the loss" (EXPERIMENT_LEDGER.md:6729; written 2026-11-29; author: registered design)
result: Neither clean: "pressure" in 3 of 8 orig, "drift" in 3 of 8; descent on L lowers R in 5 of 8, ratio -0.008 to -0.013; 13
  networks (L6758-6762)
status: void (random-vector null too narrow for gradients of state functions; L6761)
instrument_known_answer: failed (null calibration; L6761)
in_version_B: no
destination: closed: uninformative
reason: The registered rule could not return a clean reading; room-loss mechanism also moves out.
sources: L6727-6762; cpu-angad ~/symm/results/project7/landscape_20261129/G/*_a1_*.json

=== BRANCH H46 ===
title: Loss-curve view of room acquisition at the door (132 LC)
dates: 2026-11-29 to 2026-11-29 (L6765)
question: Over training checkpoints, is the room acquired and then erased, or never acquired after interior steps?
prediction_before_data: not recorded in this extract
result: Door after interior steps ("returned") -0.004 at 0, +0.030 at 49, -0.039 at 414 updates; shared map 0.189 to 0.766 by 49
  updates; L4, 5 networks x 14 checkpoints (L6766-6770); surviving reading "no acquire-then-erase at 10 or more interior steps" (L6816)
status: descriptive
instrument_known_answer: passed (independent check, L6816)
in_version_B: no
destination: later paper
reason: Room-loss mechanism moves out (ledger 134).
sources: L6765-6785, L6816; cpu-angad ~/symm/results/project7/landscape_20261129/lc/door_rows.csv

=== BRANCH H47 ===
title: Learning signal from the door back across interior steps (132 addenda)
dates: 2026-11-29 to 2026-11-29 (L6791, L6799)
question: How much of the door's learning signal reaches back across 20 interior steps, by cell and over training?
prediction_before_data: "the default-cell signal 20 steps back is below 1e-4 ... and the leaky signal above 1e-2" (EXPERIMENT_LEDGER.md:6801;
  registered prediction restated in the result; author: registered design)
result: HOLDS: default 2.4e-5, leaky 0.022; across training factor 0.982 (step 0) to 0.548 (320,000), ratio at j = 20 0.62 to 7.9e-6;
  51 checkpoints (L6801-6803)
status: supported
instrument_known_answer: not run
in_version_B: no
destination: later paper
reason: Room-loss mechanism moves out (ledger 134).
sources: L6791-6803; cpu-angad ~/symm/results/project7/landscape_20261129/grad; grad_door.py

=== BRANCH H48 ===
title: Gradient reach and per-step contraction
dates: 2026-11-29 to 2026-11-29 (L6821, result L6849)
question: Does the per-step contraction of the recurrent dynamics set how far back a payoff reaches a distinction?
prediction_before_data: "A1: Spearman(tau10, reach) over networks > 0, with a 95% bootstrap interval ... that excludes 0."
  (EXPERIMENT_LEDGER.md:6830; written 2026-11-29; author: registered design)
result: A1 FAILS in the falsifying direction: -0.308 [-0.480, -0.110], n = 98; A2 passes (1.150); A3 fails (ctrnn 1.47 against
  4.25); B1 -0.168 [-0.550, 0.266], n = 25; B2, B3 fail; verdict FALSIFIED (L6855-6867)
status: failed (falsified as registered)
instrument_known_answer: failed then amended (first known-answer run failed the P bar, amendment 1 before any network score; L6845)
in_version_B: no
destination: closed: null worth reporting
reason: A registered mechanistic account was falsified with a direction-sensitive test; ledger 134 names it.
sources: L6821-6870; cpu-angad ~/symm/results/project7/gradient_reach_20261129; code/agg_A.py, agg_B.py

=== BRANCH H49 ===
title: State-conditional action-matched random policy
dates: 2026-11-29 to 2026-11-30 (L6916, result in section 135)
question: Do need's per-state action frequencies explain the content part of its worse A1 map?
prediction_before_data: "If need's per-state action frequencies explain the content part: S near Y ("state"). If the content part
  needs history beyond the state: S near M ("history"). No direction is preferred." (EXPERIMENT_LEDGER.md:6916 section, Predictions
  line; written 2026-11-29; author: registered design)
result: "state": near_Y in 5 of 5 seeds; medians S 0.3688, Y 0.3807, M 0.3026, random 0.2871; spend about $0.11 (section 135 result)
status: supported
instrument_known_answer: passed (G-unit, G-sim, G-kernel wrong-table fail, G-occ; 14-case scorer self-test)
in_version_B: no
destination: later paper
reason: Policy-generated experience is out of scope (ledger 134); it was launched after the 2026-11-30 pause request.
sources: EXPERIMENT_LEDGER.md section 135 (L6916 to end); cpu-angad ~/symm/results/project7/seqarena_statecond_20261129/result/per_seed.csv
```

## Chat handoff, 7 November 2026 (historical)

This section is the owner-requested context for starting a new chat. It summarizes
the recent discussion; [PROGRAM.md](program/PROGRAM.md) remains the owner of
research priorities, and existing result/experiment registers own evidence and
execution status. Older sections below are historical. Their venue targets,
launch instructions, running-job statements and proposed next steps are not
current authorization or verified present status.

### Review status, 8 November 2026

The first owner-requested Opus 5.5 critique completed (maximum effort, read-only).
It recommends simplifying section 15 and using initialization to probe the existing
context-retention failure before a larger context-updating study. This is advice,
not a selected campaign, verified novelty or independent empirical validation.
The second owner-requested review, focused on novelty and the paper's scientific
argument, is also completed. It favors testing whether context loss is a continuing
learning transient or a finite-budget convergence/history effect, using acquisition
and withdrawal starts. This tests learning history; it would not by itself establish
an untrained-initialization mechanism or asymptotic equilibrium. No campaign is selected.

Parent source checks confirmed that `Report/elife/main_best.tex` still calls the
inherited network “unchanged” despite explicitly different training settings, and
still prints the half-lag interval previously flagged as untraceable in
`EXPERIMENT_LEDGER.md` section 2.12. A subsequent parent reconstruction now reproduces
that interval from the eight network rows using the existing Student-interval helper.
Do not replace it merely because a bootstrap differs. The ledger amendment and
`Report/CITATION_PROVENANCE.md` 8 November entry record the calculation, development
checkpoint aggregate checks and remaining historical-provenance limit. No decoder
was refitted and no manuscript number changed.
The native-output assay remains unidentifiable (ledger section 2.17); report-trained
decodability alone does not validate a positive native-use control. The critique's
proposed persistence sweep, sample size and null interpretation are not adopted:
a null would not establish objective-driven forgetting, and ongoing observations
do not eliminate a next-step predictor's possible need for history. Bistability
is a candidate mechanism, not a necessary general form of persistent memory.
The second review's suggestion to compare at a loss-selected checkpoint is not
adopted: preserve all assigned runs and fixed-budget trajectories. The prior native
measurement failure must be closed before interpreting any forecast-memory statistic.
Next: audit available continuation checkpoints and their optimizer/loss histories,
calibrate the native target contrast, and check closest theory methods before
selecting runs. Initialization remains an active axis; neither critique replaces
the owner's program priorities. No training or compute launch was performed.
Changed documentation was inspected and `git diff --check` passed.

### Read first

Experimental grounding, 8 November: the owner requires a concrete experimental
paradigm, not computational literature alone. Source audit and design section 15.2
now distinguish Grieves compartment discrimination, Sun 2ACDC anticipation and
W-maze alternation, including alternative strategies and contrary Duvelle evidence.
Next milestone is a published-task/data-feasibility contract; no final task or new
campaign is selected. Public dataset metadata only were inspected; no raw animal
data were downloaded and no model or animal-data analysis was executed in this audit.

1. Repository `AGENTS.md` and `~/.claude/CLAUDE.md`, especially section 9's
   **Research quality — global user standard**. The owner's replacement AGENTS
   instructions apply. Quality and sufficient thinking time take priority over
   speed/output volume. AI agreement is not independent evidence.
2. [Research program](program/PROGRAM.md), especially the 6 November clarification.
3. [Navigation study design](program/NAVIGATION_STUDY_DESIGN.md), especially
   sections 2–5, 11–14. Section 14 records the latest capacity/depth/objective review.
4. [Citation provenance](Report/CITATION_PROVENANCE.md), especially
   “Sensory capacity, depth and objectives (6 November 2026)”.
5. [Results and ideas](RESULTS_AND_IDEAS.md) and
   [experiment ledger](../EXPERIMENT_LEDGER.md) before interpreting inherited results
   or proposing execution. The [integrated report](Report/overfolding_study_report.tex)
   contains later qualifications and failed predictions.

### What the owner wants

- Publication/submission is set aside for now. Reconsider the science rather
  than cosmetically rewriting or defending the original paper.
- Symmetry is a quantifiable instrument for studying acquired representations,
  memory, learning and reuse. Repeated place fields caused by ambiguous inputs
  are insufficient as the whole scientific story.
- Investigate flexible behavior and cognitive-map reuse across changed
  appearances, goals, relations and uncertainty. Distinguish these changes.
  Explore learning complexity and what makes a task natural for a model, without
  asserting a universal entropy-to-learning-time law.
- Combine neuroscience and CS/ML. Animal explanation requires animal evidence
  and falsifiable behavioral/intervention predictions; AI transfer is a separate
  claim. A working virtual animal is not itself a validated animal mechanism.
- “Populated environments” explicitly means **both many objects/sensory cues
  and other moving animals/agents**. Co-design world, sensing, memory, learning,
  behavior, scientific access and GPU implementation.
- Do not turn this discussion into a mandatory architecture, a large factorial
  sweep, or a fixed study sequence. Select work from consequential unresolved
  explanations and the strongest alternatives.

### Architecture and objectives: current position

No final architecture is selected. The earlier suggestion of a single 500-unit
pRNN-derived core was revised: it is a continuity reference, not established
adequate capacity for rich perception, memory or interaction. A GRU is a proposed
competence/architecture comparator, not a selected biological explanation.

The working interfaces are learned sensory encoding, recurrent inference/state
updating, action-conditioned prediction, and separate actor/value outputs.
Perceptual depth, stacked recurrent depth, transition-function depth, retrieval
iterations and temporal gradient horizon are different variables. The existing
`RNN2L` changes timing and targets, so it is not a clean depth-only comparison.
Count encoder parameters, recurrent parameters, all online states, fast memory
and head capacity separately. No neuron budget has been shown sufficient.

Continuous position/heading are proposed in a shared physical world; finite and
continuous command interfaces should share physics/sensing. Spatial and action
discretization are separate. MiniGrid remains a calibration reference. Audit
odometry, heading, reward, resets and other channels before interpreting memory.
True coordinates, context or other animals' private states are not default inputs.

For each head close the target, loss, information access and gradient path:
observation forecasts learn from measured sensory futures; actor/value learning
uses declared rewards/returns; analyst decoders do not train the agent by default.
Prediction-only, task-only, joint and stopped-gradient modes are comparison roles,
not a locked allocation. Reward/continuation heads and online imagined planning
are separate extensions. Physiological need, intrinsic reward, extrinsic reward
and representation loss remain distinct. Loss coefficients, sensor likelihoods,
cell, depth, size, memory organization and training method remain open.

### Literature and interpretation boundaries

The recent review covered Behrens et al. (2018), *What Is a Cognitive Map?*;
Whittington et al. (2022), *How to build a cognitive map*; TEM (2020); and TEM-t
(ICLR 2022). Exact links, checked passages and access limits are in the citation
ledger. The reviews emphasize relational reuse and latent task state. TEM/TEM-t
use symbolic sensory inputs and explicit architectural/training structure; they
do not establish raw-vision acquisition by a generic shallow RNN.

Some figures were inspected only through captions. The 2022 arXiv v1 figures 1
and 6 artwork were viewed with transparency/label limitations. Journal figure
numbering differs. Do not claim every figure was visually inspected.

The original paper contains transfer/interference and frozen-readout learning
results beyond aliasing. But equal heading entropy does not mean equal
task-relevant information; folding does not universally improve learning;
finite-horizon squared-error prediction does not imply a minimal sufficient
representation; and decoder failure alone does not establish absent information.
Existing nulls and failed controls remain binding. No aggregate raw-run recount
or independent empirical confirmation was performed in this discussion.

### Work completed and how to continue

Recent edits added the 6 November clarification to `program/PROGRAM.md`, section
14 to `program/NAVIGATION_STUDY_DESIGN.md`, and the matching source record to
`Report/CITATION_PROVENANCE.md`. Local-link and whitespace checks passed. No new
training, simulation, benchmark or cloud launch was performed in this discussion.
These documents are proposals/source records, not a validated protocol.

Continue the co-design discussion at the unresolved inference/reuse demands and
head-training contract. Before substantial research, state the consequential
question, closest primary prior work, strongest alternative and next
discriminating test. Do not jump directly to another module, larger sweep or
implementation. A final architecture is not the prerequisite for every useful
theoretical question; additions must resolve a specified uncertainty.

The working tree already contained extensive unrelated edits and untracked
files. Preserve them. The navigation design existed as an untracked file before
the latest amendment. No commit/push was made in this discussion. No infrastructure
inventory was performed. Follow current compute policy: Mac for orchestration/
edits, cpu-angad for analysis/storage, new compute on Vast.ai only after quoting
the exact launch and receiving approval. Historical AWS instructions below are
superseded; do not execute them.

---

## Historical handoffs (preserved)

## Cue-aware training pilot, 2026-10-18

### Completed training and scientific interpretation

The pilot supports task-dependent retention of a transient cue for a spatial readout.
It does not establish a compression mechanism, learned modules, or room-specific replay.
All nine models completed the registered updates. Final training, evaluation, and upload records
returned exit 0. The successful L4 instance `i-04d36e2e2e849e8c9` is terminated.
No further GPU launch is authorized by this interpretation task.

Primary conflicting-rule mean squared error, averaged over three network seeds per arm:
prediction-only 0.244601; shared-rule 0.244593; conflicting-rule 0.000745.
The zero/context-blind baseline is 0.244606. A post hoc cue-only baseline is 0.102978.
The conflicting-rule arm beats the cue-only baseline in every seed. Late cue decoding is
perfect in that arm and near chance in the other arms. These are linear readout results.
All models share one path bank; time points and duplicated room-B histories are not new replicates.
The replay candidate construction retains both rooms at every step. Consequently, physical and
quotient feasibility coincide in this assay. The replay contrast cannot identify room switching.

Full interpretation, denominators, seed ranges, limitations, and ranked next experiments:
`RESULTS_AND_IDEAS.md` 10.8. Raw outputs remain under the campaign prefix below,
`attempt_02/artifacts/`. Reproducible recount and selected claim audit:
`attempt_02/scientific_interpretation_v1.tgz` under the same prefix.
AWS recount command `605b95e0-ecb5-42fb-9aae-225a779d45d9` returned exit 0.
It verified raw task rows, coverage, graph witnesses, and planted positive/negative controls.

Next scientific priority: independently cross an observed room cue with the rule cue, then test
held-out cue–goal combinations. Validate a room-sensitive decoder before interpreting replay.
The saved next-run performance plan is `attempt_02/performance-check.json` in S3.
It requires measured useful GPU throughput and memory headroom before another approved launch.

### Historical launch record

User approved USD 20 total for one AWS L4 campaign. Trainer, decoder, and managed launcher
are implemented. AWS focused tests and a tiny trained integration pipeline passed.
Protocol, limitations, failed export test, and evidence are recorded in `RESULTS_AND_IDEAS.md` 10.7.
AWS accepted one g6.2xlarge in us-east-2a: `i-02885d95dac14d605` at `2026-10-17T21:57:38+00:00`.
Absolute termination deadline: `2026-10-18T13:57:22+00:00` (19:27:22 IST today).
The first attempt failed before training: PyTorch 2.14 requires an indexed CUDA device in
`set_per_process_memory_fraction`. Failure logs and exit code 1 reached S3; the worker shut down.
The device-index correction passed its focused regression on AWS. Retry 2 is
`i-04d36e2e2e849e8c9`, us-east-2a, accepted at `2026-10-17T22:04:06+00:00`.
Its S3 prefix is the campaign prefix plus `attempt_02/`. The memory cap and deadline are unchanged.
Verified: all nine models produced finite first-update losses and gradients. Their initial
checkpoints, paired data, configuration, and running status reached S3. Worker and budget timer
are active. Training continues; final readout and replay evaluation remain pending.
Next: inspect `attempt_02/artifacts/train/status.json`, terminal `exit_code`, and evaluation outputs.
Verify terminal artifacts and actual termination before reporting training complete.
The source, configuration, and launch record are in the campaign prefix in section 10.7.
No GPU training result is claimed.
The paired sensory histories cannot identify physical room. Do not interpret cue retention as
room memory or wake candidate coverage as an offline guarantee. Preserve the historical entries below.

## Experimental settings implemented and checked, 2026-10-18

The user requested all three research extensions with three parallel Sol agents, including replay.
Added `experiments/symmetry_compression.py`, `context_reuse.py`, and `replay_context.py`, with focused tests.
AWS tests and CLI controls passed. Scope is exact compression references, cue-conditioned frozen-code
readouts, and graph-based replay controls. No trained-network experiment or new training ran.
Canonical questions, limitations, run evidence, and next actions are in `RESULTS_AND_IDEAS.md` 10.6.
README has runnable commands. No commit or push. The historical handoff below remains unchanged.

## Field-level symmetry results, arena generator, novelty review, 2026-10-17/18

### Goal
The user wants general, novel principles about symmetry and predictive maps, with impact for
computational neuroscience, not an analysis tied to square arenas. The user's framing (2026-10-18):
symmetry eases representational load; a brain should represent symmetric things once. Cosyne 2027
was the target and is now DROPPED (user, 2026-10-18). The user warned twice against tunnel vision:
keep several lines open, connect each to neuroscience, and look for laws, not single analyses.

### Current state
Done and committed on branch `close-paper` (commits `6229ce66`, `fd5247c3`, `a9ae0f29`, `c234a65e`):
- Field classifier `analysis/field_class.py` (tests `../tests/project5_symmetry/test_field_class.py`,
  19 pass; 98/98 synthetic checks). Translated rooms: 0.844 of extra fields at the twin on steps the
  exact filter knows the room, 0.854 where it does not; borrow null 0.097; 8/8 networks.
- Heading check: twin-heading share 0.441 in rooms (untuned 0.25); in open arenas partner fields do
  not prefer the twin heading (s2 full 0.331 vs 0.30), so the over-folded class is claimed for rooms only.
- Approximate symmetry (postdiction): s2 const, 0.239 of extra fields at quarter-turn images (chance
  0.019, 10/10); goal choices 0.088 to each quarter-turn image (`checks/u1/u1_networks.csv`).
- Harland 2017 rat reanalysis `analysis/harland_partner.py`: parallel 0.307 vs cell shuffle 0.090
  (9 rats); radial 0.176 vs 0.098 (7 rats). One identifiable lesion rat only.
- Architecture: trained transformer twin decoding 0.492 (untrained 0.774), reconstruction k=0 0.536;
  RNN/GRU/LSTM 0.957-0.967 (`Report/data/other_architectures.csv`, `phase_horizon_k0.csv`).
- 15-NN decoder loses the room as fast as the linear one: half-life 14.4 vs 14.6, tail 0.511.
- Cosyne draft (dropped): `Report/cosyne/cosyne2027.tex`, numbers in `Report/cosyne/NUMBER_AUDIT.md`.
- Register: `RESULTS_AND_IDEAS.md` section 10.5 (results, symmetry kinds, declared predictions).

Done, NOT committed, in the sibling repo `../rearing-predictive-maps` (ask before committing; that
repo's commits carry no AI attribution):
- `project6_rearing/symmetry_profile.py`: exact automorphism groups of the observation-labelled
  transition system (rotations, room translations, non-geometric maps), per sensor (layout,
  panorama; egocentric 7x7 not wired), break counts, view aliasing, history depth, planar b1.
- Generators `group_arena` (C_n/D_n with a break dial) and `room_array` (line or ring of rooms, cue
  regimes) in `project6_rearing/spec.py`; defaults in `config.py`, `configs/default.yaml`; open
  values D54-D56 in `OPEN_DECISIONS.md`; reuse entry in `docs/REUSE.md`.
- Tests `project6_rearing/tests/test_symmetry_profile.py`; full suite 415 passed (170 s, 1.5 GB);
  ruff clean. Panorama gives groups 1, 2, 4 for fold s1, s2, s4; a 4-grey-level patch removes C4.

Running: subagent `ib-compression` (predictive information bottleneck on two-room beliefs,
`analysis/ib_merge.py`, outputs `/mnt/data/manasvenkatasairavulapalli/symm_cosyne/ib/` on cpu-angad).
Not yet reported or checked.

### Tried and failed (keep the records)
- Twin distance S(lag) (`analysis/twin_geometry.py`, uncommitted): failed validation twice. Pooled sheet
  means mix lags (half-life 49-67% short); per-key projection shrinks with lag because direction error
  grows as separation falls (c_k = sep/sqrt(sep^2+|e_k|^2)). Parked; README with numbers in
  `/mnt/data/manasvenkatasairavulapalli/symm_cosyne/twin_geometry/`. Do not cite any S value.
- Open-arena "over-folded" fields: not twin states by the heading check (above).
- Mirror-room test (P-MR): withdrawn; no room view is mirror-symmetric, so it could only confirm.
- Relative-frame test: already in the paper (`Report/elife/main_best.tex` 989-1008); not new.
- Merge-then-split as a rat prediction: Grieves 2016 found no session effect (p = 0.64); model-only.

### Current best theory (from six novelty agents, 2026-10-18; two sources re-read)
One principle in two parts. (1) Symmetry sets what can be merged, through the group action of the
inputs, not their information: Jeffery 2022 states "directional information is the prime
symmetry-breaking cue" (verified); no information-matched test was found; ours gives 0.952 vs 0.501.
(2) Payoff sets what is merged: no published law predicts which distinctions a learner merges from
payoff, lag and noise (two agents, independent searches; not proof of absence). Candidate (agent's
derivation, unverified): merging starts at lag L* = tau * ln(payoff * frequency / cost); raising payoff
k-fold shifts L* by tau * ln k. Use the field's terms: MDP homomorphism, approximate homomorphism
(Taylor, Precup and Panangaden 2008), belief state, causal state.
Threats to address: Duvelle 2021 (identical boxes, distinct maps); Grieves 2016 radial null with a
whole-map measure; Shai et al. 2024 (transformers encode belief states linearly) vs our transformer drop;
Cheng, Overington and Jeffery 2024 (odour-distinguished symmetric boxes: no single field rotated, but
the ensemble sometimes rotated en bloc; verified).

### Next steps
1. Ask the user to approve the Round 6 evaluation (60 trained networks on S3; runner
   `program/round6_review/eval_round6.sh`; estimate 2-4 h CPU on cpu-angad, not measured). Before it
   runs, write the lag-law prediction and its failure condition into `RESULTS_AND_IDEAS.md` 10.5.
2. Fit the lag law on Round 5 (report rates 0, 0.008, 0.04, 0.2, 1; 6 networks each) plus Round 6.
3. Collect the `ib-compression` report; check its validation before reading its merge order.
4. Ask whether to commit the rearing-repo generator; then add break strength under sensory noise
   (observer.py pair bound on encoded views) and a dial sweep (ask first: rule 10 of that repo).
5. Harland data: partner fields should carry the layout transform in movement-direction tuning.
6. Scaling sweep (designed, needs approval): GPU $16-27, or CPU for hidden sizes 100/250 (~13 h).

### Constraints
- Run compute on cpu-angad (`ssh cpu-angad`, user manasvenkatasairavulapalli); write outputs under
  `/mnt/data/manasvenkatasairavulapalli/` (root disk was 100% full; `formal_rl_runs` moved there with a
  symlink). Threads 4, nice 19, under 2 GB. Code reaches cpu-angad as a plain copy at `~/symm/repo`.
  Run Python with `-I` from home: a stray `/tmp/inspect.py` on the box shadows the stdlib.
- Any training needs user review first. Keep the symmetry paper and the rearing project separate.
- Recompute every number from its file before it enters any text.

## Reviewer dispersion, ceiling, and scope revision, 2026-10-06

Updated the canonical eLife main and supplement. Table 2 now includes min–max and
counted n in every condition, plus the exact history ceiling. Added a dedicated
Results subsection defining the observer and reporting ceiling-minus-decoder gaps
on identical held-out paths. Kept that paired comparison distinct from Table 2's
separate benchmark. Recomputed from saved CSVs on cpu-angad; script and results:
`~/symm/results/manuscript_overfold_revision/reviewer_tables/`.
The numerical source map records inputs and validation. No training was launched.

The Introduction and theorem discussion now make over-folding and downstream
learning the empirical contribution beyond the impossibility bound. Clarified
free actions in the theorem statement and the orbit-wise bound for fixed points
in Methods. Main and SI explicitly state that architecture/annulus controls do not
replace hidden-size or arena-size sweeps. Those sweeps remain unrun, consistent
with the parked controls in RESULTS_AND_IDEAS.md.

Action-shuffling/aligned-heading: no matching result recovered from current TeX,
source/result names, current eLife/bioRxiv PDFs, older eLife main.pdf, archived
r.pdf/r_fixed.pdf, Git history searches, or the scoped fleet filename inventory.
The user has no older source and asked to inspect the main PDF; that check is done.
No result table was invented or unrelated shuffle/heading tests relabelled. These
controls remain unverified and are not claimed as evidence. The unresolved item
requires recovered results or a separately defined experiment, not a prose repair.

The first SI/main reference check used the repository root and failed because the
script expects project5_symmetry as cwd. Rerunning there passed without code changes.
The first main build exposed empty subsection links; replaced those added links
with the over-folding figure reference. No scientific measurement changed.


Validation: main `latexmk -xelatex -interaction=nonstopmode -halt-on-error main_best.tex`
and SI `latexmk -pdf -interaction=nonstopmode -halt-on-error supplementary.tex` both
returned exit 0. Local TeX and PDF inspection use the existing exception because
fleet TeX is unavailable. `python3 scratch/rewrite/check_si_main_refs.py` from the
project directory passed. Generated table rows and matched-path gaps match the
main source; no undefined-reference, citation, or empty-link warnings remain.
Inspected the final table, ceiling subsection, fixed-point paragraph, and SI
architecture scope. Existing layout warnings remain outside the revised table.
`git diff --check` passed. This was a targeted revision, not full certification.

## Main and supplement over-folding revision, 2026-10-06

Revised `Report/elife/main_best.tex` and `supplementary.tex` in response to the
animal interpretation review. Added an over-folding Discussion section, reward-dependent
separation and transfer/interference predictions, and a bounded belief-state comparison.
The abstract now includes over-folding and the transformer result. Animal over-folding
remains conditional on available history and population identity information; the
measured model payoff frequency is not an animal measurement. A graded retention curve
is future work, not a demonstrated normative law. No training was launched.

Reconciled entry versus informative-input clocks, legacy versus landmark-pilot
interventions, and the completed legacy room-report controls versus unrun pilot controls.
Moved the recurrent nonconvergence caveat into the main text. Source inspection found
that ablation decoding refits each condition, while the swap uses the intact decoder;
corrected the main Methods. Source inspection also found that the pooled tail statistic
uses lag >= 20, not > 30. Corrected the main Results, caption, and figure label, and
removed indefinite-retention language. Existing result tables were not changed.

Added Shai 2024 and Grieves 2017 references. The latter already proposes learning-dependent
field separation. Primary-source checks are in `Report/CITATION_PROVENANCE.md`.
Recomputation script and output on cpu-angad:
`~/symm/results/manuscript_overfold_revision/{verify_manuscript_numbers.py,verified_numbers.json}`.
The initially empty legacy selection was a string-valued step filter error; the corrected
script selects step as text. A missing full-heading filter was also corrected before
using the worth row. No result inferred from either failed selection was retained.
The Europe PMC XML fetch failed; the author PDF confirmed the Grieves passage.

Regenerated `fig_overfold.pdf` and its PNG on cpu-angad from existing tables.
Built main with `latexmk -xelatex -interaction=nonstopmode -halt-on-error main_best.tex`
and supplement with `latexmk -pdf -interaction=nonstopmode -halt-on-error supplementary.tex`;
both returned exit 0. TeX rendering ran locally because fleet TeX is unavailable.
Inspected the revised figure, Discussion page, and cohort clarification page visually.
Builds retain layout warnings, including the room-entry table and SI reproduction paths;
this is not a full typesetting or publication-readiness certification.
`git diff --check` returned exit 0. Unrelated working-tree changes were preserved.


## Standalone conversation report, 2026-10-06

Created `Report/overfolding_study_report.tex` and its standalone PDF at the user's
request. It consolidates the experiment specification, implementation and compute
history, developmental results, decoder and information analyses, energy-controlled
interventions, finite normative theory, neuroscience interpretation, and unrun work.
The README links the report. The main manuscript remains unchanged by this export.

Regenerated seven numerical tables on the fleet using
`~/symm/results/overfolding_information_v1/export_study_report.py`; numerical output
is `study_report_export/tables.json` under the same directory. Confirmed complete
coverage in the existing reports. Tables are embedded in the TeX, so compilation
needs no external data files. Earlier prompt-supplied legacy accuracies are not
relabelled as newly verified results. The unknown future tint gate uses q-squared;
the known-gate expression uses q. No normalized pilot v or transition is claimed.

Focused existing checks: `python -m pytest tests/project5_symmetry/test_predictive_benchmark.py
tests/project5_symmetry/test_overfolding_information.py
tests/project5_symmetry/test_overfolding_interpret.py
tests/project5_symmetry/test_overfolding.py -q -k "exact_partition or bits_known or
information_signal or nonlinear_signal or subspace_removes or matched_control or
retention_fit_known or tint_risk or filter_symmetric"` returned 9 passed,
21 deselected, one existing TorchScript warning, exit 0. This is targeted metric
validation, not whole-manuscript certification.

`latexmk -pdf -interaction=nonstopmode -halt-on-error -cd
project5_symmetry/Report/overfolding_study_report.tex` returned exit 0.
Numerical aggregation ran on the fleet. Local TeX rendering was an explicit
exception because the fleet lacks TeX. Result tables were visually inspected.
Two underfull-box notices remain; no overfull boxes or unresolved references
remain in the final TeX log. No training, infrastructure change, commit, or push.

## Normative manuscript extension, 2026-10-06

The user authorized adding the normative analysis and earlier pilot analyses to
the paper. Canonical eLife sources `Report/elife/main_best.tex` and
`Report/elife/supplementary.tex` now include the experienced-process definition,
a restricted deterministic cost--error benchmark, and the pilot's decoding,
information, energy-matched intervention, measurement-audit and developmental
findings. `Report/references.bib`, `Report/CITATION_PROVENANCE.md`, `NUMBER_MAP.md`
and README record references, reproduction, and scope. Original exact-symmetry
theorem text is unchanged. The bioRxiv port is not updated in this turn.

The benchmark is an exact enumeration of all deterministic partitions of a
three-symbol observation, not an exact rate--distortion solution for the maze.
It explicitly separates cue encounter probability, cue error and target contrast.
Code: `analysis/predictive_benchmark.py`; focused test:
`tests/project5_symmetry/test_predictive_benchmark.py`. The first test failed on
the absent module; implementation passed the analytic frontier, endpoint and
absent-information checks (1 passed, exit 0). The test is a grouped check of
several limiting cases, not a trained-network result.

Fleet output: `~/symm/results/overfolding_information_v1/normative_manuscript.json`;
the producing source is preserved as `normative_manuscript_source.py` alongside it.
The JSON includes the exact frontier and regenerated pilot table and is uploaded
to the existing S3 optimized-pilot prefix under `information_v1/`.
The network comparison is contextual: pilot costs are not matched to the example.
The requested same-process optimality-gap comparison therefore remains unresolved.
Do not put neuron count or decoder-accessible bits on the example's entropy axis.

Live developmental report now contains all 492 checkpoint evaluations across
12 networks; status is `ready_for_review`. The information and independent-bank
queues are complete. Candidate developmental fits remain descriptive and do not
establish a transition. No new training or cloud worker was launched.

Verification: `latexmk -xelatex -interaction=nonstopmode -halt-on-error main_best.tex`
and `latexmk -pdf -interaction=nonstopmode -halt-on-error supplementary.tex` both
returned exit 0. Local TeX rendering was an explicit exception because no TeX
executable was available on cpu-angad. The new supplement table page was rendered
and visually inspected. The builds retain overfull-box warnings in the main
document; this is not a whole-manuscript scientific or layout certification.
Build logs: `/tmp/overfolding_main_build.log` and `/tmp/overfolding_si_build.log`.

Next: define and measure a representation constraint for the same process used
to evaluate networks before claiming a distance from a normative optimum.

## Over-folding implementation, 2026-10-04

The new experiment code is in `environments/overfolding.py`, `experiments/run_overfolding.py`,
and `analysis/overfolding.py`. Usage and differences from the draft equations are in
`README.md`, under “Approximate-symmetry experiment”. The focused command is
`python3 -m pytest tests/project5_symmetry/test_overfolding.py -q`.

Implementation checks run in the isolated fleet source directory
`~/symm/overfolding_dev`. Smoke artifacts are in `~/symm/results/overfolding_impl`;
the fleet tmux session is `overfolding-checks`. The full training sweep is unlaunched.
The initial transfer stalled and was retried. The development and probe tests first failed
because those functions were absent, then passed after implementation.
Later checks caught probability underflow in the observer, an unidentified logistic
threshold, and a rollout-noise broadcast error in a two-model ensemble. Regression
tests cover each failure. The final run is recorded in `final_check.log` on the fleet.
Final verification: `python3 -m pytest tests/project5_symmetry/test_overfolding.py -q`
returned 21 passed, with the existing TorchScript deprecation warning. The full CLI
check returned exit code 0. Final outputs are `values_final.json`,
`corridor_verified.{csv,json,pdf}`, and `cue_probe_verified.{csv,json,pdf}` in that
artifact directory. `source_final.tar` preserves the checked code. The final tmux
session was `overfolding-final`; the completed job is recorded in `~/fleet/RUNS.md`.

The initial corridor and cue-probe smoke samples do not support plateau estimates.
Those runs verify the execution path, not the scientific claim. The example manifest's
below/near/above selections are placeholders; the pilot must select them before the sweep.
Next: size and authorize the training job, configure incremental durable storage, then run
the pilot. Keep the existing paper unchanged until the full reanalysis supports its proposed panel.

Pre-launch check, 2026-10-04: the independent review found that aggregation discarded
capacity, unlearning, hidden-noise and signal summaries. The aggregate now preserves
their intermediate and final summaries in `controls`, outside the primary collapse.
The regression first failed on a missing statsmodels installation, then on the absent
controls collection. Statsmodels is now declared in root `requirements.txt` and installed
in the fleet environment. The focused pytest command returned 22 passed, one existing
TorchScript warning, exit 0. Evidence: `~/symm/results/overfolding_readiness_tests.log`
and `.exit`; failed checks remain in `overfolding_controls_failure*.log`.

A CPU training smoke used the pilot graph (hidden size 500, k=5, length 600, batch 8),
one update and a reduced path bank. It saved a finite checkpoint and returned exit 0.
Evidence: `~/symm/results/overfolding_readiness_retry.{log,exit}` and
`~/symm/results/overfolding_readiness/{check.py,source_checked.tar,pilot/}`.
The initial smoke failed before training because `/tmp/inspect.py` shadowed Python's
standard library; retrying from the isolated source directory removed that collision.
No GPU check ran: the hub environment reports CPU-only PyTorch. The full sweep remains
unlaunched. GPU runtime verification, an approved compute budget, and incremental durable
checkpoint backup remain prerequisites for pilot launch.

L40S acquisition, 2026-10-04: the user approved a $25 pilot cap. New instance
requests failed with `InsufficientInstanceCapacity` for g6e.xlarge Spot and
g6e.xlarge/2xlarge/4xlarge on-demand across us-east-1a/b/c/d. Spot g6e.2xlarge
also failed in us-east-1a/c. Oregon g6e.xlarge Spot requests failed for capacity
in us-west-2a/b/c and with `MaxSpotInstanceCountExceeded` in us-west-2d.
No worker or training run started. Existing stopped instances were not changed.
Prepared launch files and captured errors live at `~/symm/launch_overfolding/`
on cpu-angad. Source and errors also live under
`s3://pythia-fork-experiments-434457397267/capstate/acq/overfolding/pilot_20261004/`.
The draft worker still requires a successful GPU smoke; its condition choices are
the earlier provisional pilot choices. Before retrying, use the enumeration to fix
the lowest/middle/highest pilot cells. The prepared launch limits a Spot worker
to $2.50/hour for eight hours; the larger on-demand fallback uses six hours.
No automatic capacity retry is running. The $25 authorization persists for this pilot.

Regional retry, 2026-10-04: Ohio Spot and Oregon on-demand requests failed for
capacity. Ohio on-demand succeeded in us-east-2a. Instance `i-02e38ec96886b7072`
failed before training because the nested venv could not import the AMI's torch;
it uploaded `artifacts/run.log` and `exit_code=1` to the original S3 prefix and
shut down. The retry uses the AMI CUDA interpreter directly. Instance
`i-030e8158c642bcde3` starts the retry at
`s3://pythia-fork-experiments-434457397267/capstate/acq/overfolding/pilot_20261004_retry1/`.
The hub's independent termination guard retains the original deadline,
2026-10-05T00:28:08Z. The total authorization remains $25, including the failed setup.
The worker now enumerates V and selects the lowest, median and highest landmark cells
before making the pilot manifest. The GPU smoke completed 20 updates with finite
checkpoints for all four ensemble members; `artifacts/gpu_smoke_passed` is in S3.
The pilot is running in tmux `overfolding-pilot`. Its first training update and
initial checkpoints are backed up under `artifacts/runs/pilot/landmark_wall_c0.1/`.
The runner reports estimated memory 1664320000 bytes against its 2000000000-byte cap.
Training is not complete; the budget deadline takes precedence over completing the queue.

Budget update, 2026-10-04: the user raised the total pilot authorization to $50,
including previous attempts. The EC2 BudgetUSD tag is updated. The existing
2026-10-05T00:28:08Z shutdown deadline remains active; this is a conservative stop,
not a commitment to spend the entire authorization. The latest synced worker log
reached step 200 with finite losses below their starting values for every ensemble
member. Training JSONL uploads continue. The failed first instance is terminated.

Optimization in progress, 2026-10-04: the user requested throughput optimization and
deadline extension, then authorized instance-only SSM access. Dedicated role/profile
`overfolding-pilot-ssm` grants SSM management and access to the overfolding S3 prefix;
the shared fleet role is unchanged. The running agent did not register after profile
replacement. Managed replacement `i-052ef857893973110` registered successfully.
Its local timer and independent hub guard expire 2026-10-05T15:28:08Z. The original
worker was terminated after its four step-2000 checkpoints reached S3.
Both workers and previous attempts share the $50 authorization.

The replacement benchmarks the existing runner with all twelve pilot models together,
first eager, then compiled. It preserves B=8, T=600, H=500, k=5, truncation=200 and
the original optimizer. The estimated training memory cap is 6 GB; the benchmark
has a 22 GB host cgroup limit and a 900-second timeout per candidate.
Tmux: `overfolding-benchmark`. Outputs:
`s3://pythia-fork-experiments-434457397267/capstate/acq/overfolding/pilot_20261004_optimized/optimization/`.
The eager benchmark passed finite-checkpoint validation with exit 0. Its
`optimization/comparison.json` records 3.00365 times the model throughput of the
original four-model run. Compilation hit the 900-second limit with exit 124; the limit was not
extended. Worker tmux `overfolding-optimized` selected eager12 and started all twelve
models into `optimized_artifacts/runs` with the same manifest at 17:08 UTC.
SSM verification returned exit 0 and showed finite first-step losses for every model. `run-optimized.sh` and `artifacts/execution.json` record the selection.
Artifacts sync every minute; completion or failure shuts down the worker. Preserve
the earlier partial run under its original prefix; do not mix benchmark or
superseded checkpoints into the pilot analysis.

Monitoring added 2026-10-04: worker tmux `overfolding-monitor` runs
`/opt/overfolding/monitor.py` every 300 seconds with MemoryMax=256M. It records
finite losses, stale logs, and S3 checkpoint size matches in
`artifacts/monitor.json` and `artifacts/monitor.jsonl` under the optimized prefix.
First report: healthy, no issues, all twelve models at step 1600. SSM command
`842a14aa-6102-4e6c-b117-652ac3d103a2` returned Success/0. The monitor records
issues; it does not send chat alerts, restart training, or extend the budget.
It shares the worker lifetime; the independent hub termination guard remains active.

Checkpoint review queued, 2026-10-05: user approved evaluating at 40K before a
stopping decision. CPU tmux `overfolding-review40k` runs
`~/symm/launch_overfolding/review40k.py`, reusing the existing evaluator at
20K, 30K, and 40K for every pilot seed. Fixed evaluation seed 100000, 40000
states, length 600; one checkpoint per subprocess, two CPU threads, MemoryMax=2G.
Outputs: `~/symm/results/overfolding_review40k/`, mirrored to the optimized S3
prefix under `review40k/`. Private signed access resides in `access.json`; never
print it. `status.json` distinguishes waiting, evaluating, failed, and ready.
The queue does not stop training. Review retention estimates and held-out loss
before deciding; missing or unstable fits are not convergence evidence. No
stability threshold has been declared, and no conclusion is yet available.

Pilot checkpoint analysis, 2026-10-05: descriptive review covers 36 evaluations
of 12 networks (four seeds per condition) at 20K/30K/40K. Reproduction command on
cpu-angad: `python3 ~/symm/results/overfolding_review40k/summarize_review.py`.
Output: same directory, `descriptive_review.json`; raw per-seed JSON/CSV files
remain under `step_*`. No condition or network was excluded. Nonfinite lag-bin
values are counted explicitly; no extrapolated plateau is reported as identified
when the evaluator flags `unidentified_tail`. The first aggregation attempt
failed on missing bins; the corrected summary preserves missing counts.

Mean held-out prediction loss (four networks per row):

| Condition | 20K | 30K | 40K | Mean paired reduction, 30K to 40K |
|---|---:|---:|---:|---:|
| Wall c=0.1 | 0.001586 | 0.001014 | 0.000759 | 25.07% |
| Centre c=0.25 | 0.001594 | 0.000988 | 0.000751 | 23.95% |
| Corner c=1 | 0.001686 | 0.001117 | 0.000829 | 25.76% |

At 40K, corner long-lag (>40) mean room decoding is 0.4959 versus memoryless
0.4914 (four networks). Centre has no scored >40 bin. Wall has only 74 scored
observations per network in that bin; its below-chance estimate is not evidence
of negative memory. All wall fits and two centre fits are flagged unidentified.
Within-room position and repeating maps remain well developed, but the pilot
has not established a retention plateau or a predictive-value threshold.
The loss improvement does not support convergence at 40K. Continue the already
running 80K pilot within its existing cap; no new training was launched.
Evaluation at the final checkpoint remains future work. These are exploratory
results from the same evaluation paths, not a confirmatory collapse test.

Focused validation ran on cpu-angad: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
~/symm/venv/bin/python -m pytest tests/project5_symmetry/test_overfolding.py -q
-k "decoder_recovers_planted or retention_fit_known"` returned 2 passed,
20 deselected, exit 0. The summary command returned exit 0. No weak-signal
sensitivity or empirical equivalence claim follows from these checks.

Full pilot analysis requested, 2026-10-05: CPU tmux `overfolding-analysis-all`
runs `~/symm/launch_overfolding/review_all.py`, reusing completed outputs under
`~/symm/results/overfolding_review40k`. The manifest covers 492 checkpoint/network
pairs: all twelve pilot networks at 0 through 80K, every 2K updates. Previously
completed 20K/30K/40K evaluations are skipped, not overwritten. Priority is
60K, 74K, then 80K, followed by earlier checkpoints. The 80K inputs were not yet
available at launch; the queue waits without changing GPU training.

The first 60K evaluation started successfully. Same settings as the earlier
review: 40000 states, length 600, evaluation seed 100000, two CPU threads,
MemoryMax=2G. `all_access.json` contains private signed transport URLs; never print.
Each successful evaluation triggers `report_all.py` to refresh `report.json`,
`per_network.csv`, and development/retention PNG/PDF figures. These mirror to
`pilot_20261004_optimized/review40k/` in the existing S3 bucket. Each plot shows
per-network curves; group means require all four seeds. Partial results are not
presented as complete condition comparisons. No additional GPU spending, no
training restart, no relaxed cutoff, no automatic scientific stopping decision.

Analysis limits: the pilot can describe learning trajectories and observed
retention. It cannot test cross-dial collapse, matched tint/landmark pairs,
capacity versus optimization, horizon/size effects, or the animal prediction.
A sigmoid midpoint is not evidence of a transition without an identified plateau.
The earlier 36 evaluations remain the only completed comparison at this launch.

Developmental fits enabled, 2026-10-05: the user requested developmental and
all planned analyses. The existing `overfolding-analysis-all` queue continues;
no duplicate evaluator or training run was launched. `report_all.py` now calls
the existing `fit_development` for each network after each completed checkpoint.
`report.json` adds `development_fits` with candidate midpoint/width, input steps,
identified/excluded plateau counts, and a complete-coverage flag. It also adds
`planned_analyses`, distinguishing implemented pilot outputs from analyses that
require untrained sweeps, controls, or credible unfolding transitions.

Do not interpret a numerical sigmoid fit as evidence of unfolding. Inspect the
raw trajectories and plateau identifiability first. Timing-versus-value remains
unestablished. The synthetic development test passed: `python -m pytest
tests/project5_symmetry/test_overfolding.py -q -k
development_midpoint_and_constant_censoring`, 1 passed, 21 deselected, exit 0,
on cpu-angad using the project venv. Reports retain the queue's single writer
and existing S3 upload mechanism; CPU and memory limits are unchanged.

Primary question restored, 2026-10-05: the user asked to retain the original
study goal. The primary test concerns evidence versus predictive value; development
is secondary. `~/symm/results/overfolding_review40k/primary_question.py` joins all
12 final (80K) pilot evaluations to the original enumeration. Its output is
`primary_question.json`, with observer ceiling, network decoder, memoryless floor,
path null, sample counts, raw V, fit status, and inference limits. Command exited 0.

Raw paired-action V: wall c=.1 = 3.383447251341817e-05; centre c=.25 =
4.347089246125389e-05; corner c=1 = 9.384976519169828e-05. Baseline enumeration
is nonzero: 2.3334857603202867e-05. This is the implemented paired-action estimand,
not a proved general Bayes-risk gap. No normalized v or threshold is reported:
no matched zero-value reference loss is available in this pilot. B is 1 on all
scored final bins. For the corner condition, >40-lag room decoding averages
0.4886 versus memoryless 0.4914 across four networks; this is descriptive, not
an equivalence test. Centre has no scored >40 bin. Wall has 74 scored samples
per network there. The pilot has not located a retained-versus-forgotten transition.

Measurement reconciliation is now a prerequisite for headline claims. The parallel
program's `ANALYSIS_20261005.md`, section 11, flags lag-clock disagreement.
Source inspection confirms `Maze.silent` assigns twins only inside rooms and
leaves corridor states non-silent; `stage2_retention.render_table` instead compares
translated corridor views. Those conventions differ. Do not transfer a decay time
between them or interpret pilot `unidentified_tail` parameters as memory lengths.
The parallel manuscript analyses remain separate; their reported values have not
been independently revalidated in this join.

Next work, in order: reconcile predictive-value and lag definitions using the
existing calculators; check decoder sensitivity/nonlinear retention; then use
capacity/unlearning and both dials to discriminate the objective from learning
dynamics. The full sweep is not authorized by the pilot cap. Do not claim the
central principle, cross-dial collapse, v*, or 1/v development scaling from these
three landmark conditions. The fold manuscript gets the existing-run ceiling/
retention reanalysis; new dials and development remain the next project.

Measurement audit, 2026-10-05: `analysis/overfolding_audit.py` decomposes the
existing paired-action value by whether both target states remain inside rooms.
The CPU command `python -m project5_symmetry.analysis.overfolding_audit --out
../results/overfolding_review40k/measurement_audit.json` returned exit 0.
It checks direct squared differences against `Maze.value` and checks that the
two silence conventions agree inside rooms. Outputs and full command log are
`~/symm/results/overfolding_review40k/measurement_audit.{json,log,exit}`.
Tmux session: `overfolding-measurement-audit`; process cap: 2 GiB and one CPU.

The baseline interior contribution is exactly zero. Its entire nonzero value
comes from target pairs with at least one state outside the room interiors.
This resolves the source of that value, not its interpretation as a Bayes-risk
gap. Do not subtract baseline V: conditions select different silent starting
states. The wall and centre pilot values are dominated by outside-target
contributions. The corner condition has a larger interior than outside component.
All values retain the existing trainer horizon and uniform silent-start weighting.

The audit finds silent corridor states under rendered-input comparison in every
pilot condition. Existing pilot outputs remain unchanged. Before estimating a
memory length, recompute final-checkpoint retention using last distinguishing
input as the clock, with the same paths, ceiling filter, decoder and balancing.
Report the old clock as a sensitivity analysis. Recompute developmental retention
after this paired comparison; current developmental fits remain provisional.

Interpretability sequence (exploratory, not completed): first compare linear and
nonlinear room decoders using identical held-out paths, local-state balancing,
memoryless controls and training-only hyperparameter selection. Then compare
room-conditioned hidden states during identical silent input continuations.
If information persists, test whether removing a training-fitted room subspace
changes held-out prediction loss, against equal-rank random removals. Measure
local-position decoding alongside loss to detect nonspecific map damage.
Decodability alone does not establish predictive use; perturbation damage alone
does not establish selective room use. Existing legacy-network interventions
cannot substitute for these pilot measurements. Capacity and unlearning remain
necessary to distinguish an objective explanation from failure to learn memory.

Pilot interpretability execution, 2026-10-05: the user authorized the corrected
clock, nonlinear decoding, and room-subspace ablations. The implementation is
`analysis/overfolding_interpret.py`; `collect` now optionally returns state IDs
without changing sampling or model evaluation. `README.md` contains the command
and estimand limits. The original evaluation queue and its outputs remain intact.

The new queue uses tmux `overfolding-interpret-final` on cpu-angad, with 2 GiB
MemoryMax and two CPUs. Its single-writer output directory is
`~/symm/results/overfolding_interpret_final_v1/`. It processes the final pilot
checkpoints sequentially, starting with the corner condition. Paths and model
noise use seed 100000, matching the existing evaluation. Each network collects
once; both clocks and decoder families use that collection. The source archive,
per-network JSON/logs and queue status upload to the optimized pilot S3 prefix
under `interpret_final_v1/`. No GPU or additional paid instance was launched.

Each corrected lag bin uses linear logistic and fixed gradient-boosted tree
decoders, including memoryless and path-identity controls. Every outer fold holds
out complete paths. There is no hyperparameter selection on test data or random
row validation. The intervention fits the room-difference subspace within each
training fold, matching local cell and heading. It removes the subspace once at
held-out anchors, with matched future inputs and rollout noise. Random subspaces
match rank; removed energy is reported separately. Fixed training-fitted room and
position readouts are tested after removal. The candidate subspace can contain
estimation noise. No mechanistic claim follows from fitting it alone.

Verification: `python -m pytest tests/project5_symmetry/test_overfolding_interpret.py
-q` returned 4 passed, one existing TorchScript deprecation warning, exit 0.
Checks cover corridor silence and path reset, planted nonlinear signal and null,
selective removal of planted room information, and anchor-rollout equivalence to
the original model. The initial tests failed because the module was absent.
The first launch stopped before analysis with HTTP 301 during source upload:
the signing region differed from the bucket region. The bucket-location lookup
identified us-east-1; regenerated upload URLs resolved the error. Failure evidence
is `startup.log`; retry evidence is `startup_retry.log` and `status.json`.
Completion update: all 12 final networks finished; `queue.exit` is 0 and
`status.json` records completion at 2026-10-05T13:00:27.871714+00:00.
`analysis/overfolding_interpret_report.py --root
../results/overfolding_interpret_final_v1 --reference-dir
../results/overfolding_review40k` returned exit 0. It verified every original-clock
bin against the previous final-checkpoint CSVs. `report.json` records 12 unique
networks and complete coverage; `interpretation.png` and `.pdf` show individual
network results. The report and figures use the same S3 `interpret_final_v1/`
prefix as the per-network results. The report source is `source_report.py` there.

The corrected clock changes zero room-interior lags on these pilot evaluation
paths, in every condition and seed. Thus the corridor definition discrepancy
does not change these pilot retention results. This does not revise the separate
legacy-network reconciliation. The tested nonlinear decoder does not establish
sustained retention: in the corner >40 bin, its mean accuracy is
0.5008591065292096 against a memoryless accuracy of 0.49398625429553267,
across four networks. The path-identity control there is 0.6494845360824743.
Centre has no scored >40 bin; the wall tail remains sparsely sampled. These
controls and shared evaluation paths prevent treating small excesses as proof.

Candidate-subspace removal increases prediction loss in each condition, with
less position-readout damage than equal-rank random removal. It also removes
more hidden-state energy. For the corner condition, mean delta loss is
0.0037658289395653965 for candidate removal versus 0.001222654204403474 for
random removal. Mean removed squared norms are 29.374723937633295 and
9.389818902339403, respectively. These are four-network means; random draws
are averaged within a network. Intact held-out room-probe accuracy is near
chance. The intervention therefore does not identify selective room-memory use.
The fitted subspace remains a candidate, not a validated room representation.
All underlying folds, counts, controls and network values remain in the JSONs.

Next scientific checks, outside this completed analysis: independent evaluation
path banks to assess decoder/null variability, then random removals matched for
removed energy before a room-specific causal interpretation. Capacity/unlearning
and the tint sweep remain unrun. No threshold or collapse claim is supported.

Remaining saved-checkpoint work, 2026-10-05: the user explicitly selected saved
analyses first, excluding new training for now. `overfolding_interpret.py` now
supports `--energy-matched`, using the existing legacy `random_equal_variance`
method. It fits controls to training covariance, checks the existing 10% energy
tolerance, orthonormality and orthogonality, and retains failed attempts with
validity flags. Held-out energy never selects controls. The report excludes a
network from matched-control summaries if any planned match fails, avoiding an
unpaired comparison after dropping different folds. Raw attempts remain saved.

The new queue is `overfolding-remaining` on cpu-angad, with 2 GiB MemoryMax and
two CPU cores. Output: `~/symm/results/overfolding_remaining_v2/`. It runs the
12 final checkpoints with evaluation seeds 100000, 200000 and 300000, yielding
36 repeated evaluations, not additional network replicates. Each bank has its
own `bank_<seed>/` output directory. One checkpoint runs at a time. Every network
JSON/log and each bank report/figure uploads to the optimized S3 prefix under
`remaining_v2/`; `bank_reports.json` combines the completed bank reports.
The source snapshot is `source.tar`. The subsequent report change that excludes
incomplete matched comparisons is preserved separately as `source_report.py`.
The queue and upload scripts live in the output directory; private `access.json`
must never be printed. `status.json` reports progress; `queue.exit` records exit.
The first completed network records 50 valid matches from 50 attempts. Its
training energy ratios range from 0.910764085950057 to 1.0897298537729767.
This verifies control construction for that network, not a biological or
mechanistic result. The initial report command with `--reference-dir` returned
exit 0 and counted two completed networks; evidence is `first_report_check.log`.
The full follow-up remains running.

Verification: `python -m pytest tests/project5_symmetry/test_overfolding_interpret.py
-q` returned 5 passed, one existing warning, exit 0. The added test checks a
known feasible match and an impossible match. Its first run failed because the
legacy module was absent from the isolated pilot source; the existing module was
transferred unchanged and the test then passed. No tolerance or test was relaxed.

The developmental queue `overfolding-analysis-all` continues separately in
`~/symm/results/overfolding_review40k/`, with incremental reports and S3 backup.
The live report read during this turn counted 245 checkpoint evaluations across
12 networks; coverage remained incomplete. Candidate sigmoid fits remain
numerical summaries, not evidence of an unfolding transition. Do not report the
saved-checkpoint programme complete until both queues finish and their reports
confirm coverage. No new GPU instance, training experiment, or budget was added.

Information analysis, 2026-10-05: the user clarified that information-guided work
means measurement of saved checkpoints, not a new training objective.
`analysis/overfolding_information.py` reuses the existing path-held-out decoders
with optional probability scoring in `overfolding_interpret.decoding_rows`.
Scores are binary cross entropy in bits, `1 - CE` against a balanced prior, and
the memoryless-minus-hidden CE difference. Negative estimates remain unclipped.
These are fixed-decoder held-out scores, not exact mutual information, conditional
mutual information, or evidence of causal predictive use. Calibration and decoder
expressiveness can change the scores. All scored steps retain the existing
silent/interior, B>=0.99, local-cell balance and corrected-lag filters.

Queue: `overfolding-information` on cpu-angad. Single-writer output:
`~/symm/results/overfolding_information_v1/`. The predeclared exploratory grid
uses every pilot network at 0, 20K, 40K, 60K and 80K, with final checkpoints first.
Evaluation seed is 100000. The original full developmental queue remains active
and writes separately; this information grid is a coarser additional analysis.
No new training or GPU instance was launched. Collection estimate is
427520000 bytes before decoder copies; the active scope caps memory at 2 GiB
and CPU at two cores. Each checkpoint runs in its own process. Network JSON,
logs, the incremental report and source archive upload to the optimized pilot
S3 prefix under `information_v1/`. `information_queue.py` records selection and
the inherited analysis deadline. Private `access.json` must never be printed.

The first launch failed before evaluation with S3 `SignatureDoesNotMatch`.
Failure evidence remains in `startup_failed.log` and `startup_failed.exit`.
Explicit SigV4 signing corrected the transport configuration. The retry reached
checkpoint evaluation with the scope active and its limits verified. Do not
claim the analysis complete until the per-checkpoint records and queue exit agree.
First-result check: the incremental report contains the completed centre seed-0
80K checkpoint, with five scored lag bins; the next checkpoint is evaluating.
S3 `head-object` confirms that result was backed up. This is execution evidence,
not a complete condition comparison.

Focused check on cpu-angad: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
~/symm/venv/bin/python -m pytest tests/project5_symmetry/test_overfolding_information.py
tests/project5_symmetry/test_overfolding_interpret.py -q` returned 7 passed,
one existing TorchScript deprecation warning, exit 0. The new tests first failed
on the absent scorer/API. They now verify known probability scores, penalties
for confident wrong predictions, a planted room signal, and an absent signal.

Method reference checked 2026-10-05: Xu et al. (2020),
https://arxiv.org/abs/2002.10689, abstract: "takes into account the modeling power
and computational constraints of the observer." This motivates reporting
decoder-dependent information; our finite fitted scores do not claim to attain
the predictive-family optimum. Scikit-learn log-loss documentation confirms
natural-log scoring: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.log_loss.html.
The implementation divides by log(2). No borrowed empirical number enters the claim.

Next: inspect complete condition groups from the information queue, compare
against input/path controls, then join by network and checkpoint to the existing
developmental trajectories. Preserve sparse lag bins and unidentified plateaus;
do not infer a transition, threshold, or information-bottleneck mechanism from
these exploratory scores alone.

The historical handoff below is preserved; its project-state statements predate this implementation.

Written 2026-07-15. State at the end of a long session on the biology and a numerical audit.
Companion doc: **`BIOLOGY_LEDGER.md`** (the full record of what was verified, refuted, and fixed).
The standing rules that came out of this session live in `~/.claude/CLAUDE.md` §5 (numbers) and §6 (memory).

**Source of truth:** `Report/elife/main_best.tex` (eLife class; edit here). `Report/elife/main.tex` is
the frozen pre-reframe baseline — ignore. The biorxiv version must be re-ported after edits settle.
As of the previous handoff both versions compiled cleanly; this session's ~35 edits have NOT been
recompiled (build integrity checked programmatically — all \cite/\ref resolve, no orphan labels).

---

## 0. THE ONE THING TO DO FIRST

**Decide what to do about two numbers the paper states that we cannot reproduce.** They are the only
edits left that change what the paper *claims* rather than how it reads, so they are yours, not mine.
See §3. Everything else this session is either done or is mechanical cleanup.

---

## 1. WHERE THE PROJECT IS

Strong specialist paper (eLife / PLoS Comp Biol tier), technically near-submittable, **not**
submittable yet. Science core solid and untouched:

- `axis` vs `parity` — matched information, opposite equivariance, opposite fold (0.552 vs 0.955).
  No rival model can state this prediction; no animal experiment can run it.
- A theorem with a 1/|G| bound the data HIT (C4: 0.275 against a predicted 0.25).
- **Harland et al. 2017 is a published causal test of the law with zero free parameters, read that
  way by nobody.** The single best asset in the paper.

The limitation no editing fixes: **it is a simulation plus a reinterpretation of the existing
literature — no new animal data.** The experiment that would break it open is unrun.

---

## 2. WHAT LANDED THIS SESSION (done, in the paper, verified)

1. **Per-unit heterogeneity kills the BVC objection.** New pipeline `unit_heterogeneity.py` — 56,000
   units, FIRST per-unit data in the project (everything before was per-network means). The fold is
   NOT carried by a subpopulation: 93% of units fold in s2/axis (median 0.94); most vs least
   boundary-tuned quartile fold at 0.947 vs 0.923 — 0.024 on an effect of 0.9; r(border,fold)=0.16.
   A BVC account needs that difference to be the whole story; it is a rounding error. Written into the
   BVC rebuttal section.

2. **Information/equivariance double dissociation.** `mixed = ev_conj - ev_add` tracks INFORMATION
   (ordered full>parity>axis>const, ~flat across arenas); phase decoding tracks EQUIVARIANCE (axis vs
   parity, same one bit, differ by 0.40). Same networks, two orthogonal causes. New Results subsection.
   NOTE: mixed selectivity is NOT a fold readout — 88% of its rise is in the C1 arena; reported as an
   information readout with that null stated.

3. **~30 audit defects fixed** across three passes. Load-bearing: "n=6 per arena" was n=4 (C4);
   "110 of 112 networks" was 103 with a SYSTEMATIC failure (all 8 s4/axis prefer X/C4, contradicting
   our own decoder — now stated); two "exact floor" p-values were normal approximations; CSCG table
   row inverted vs our own quoted text; abstract "folds completely" -> "almost completely" (residual is
   real, p=0.008); G reverted to its falsified definition in 3 places (fixed to "subgroup OF the
   environment's symmetry group that the compass can't break").

4. **A mechanism I invented, retracted.** Claimed s1's bidirectional tuning reproduces Alexander et
   al.'s egocentric-boundary mechanism. It does not — `const` (no compass) has FLAT tuning, and our
   agent samples headings uniformly so the occupancy confound is absent. Alexander now cited as an
   alternative we CANNOT rule out; answered with Harland's lesion (a fact about the map).

5. **New verified bib entries:** shibata1994, sugar2011, vangroen1992, li2025, naber2001, alexander2020.
   Anatomy claim narrowed to "no substantial direct EXCITATORY route" (li2025 found a GABAergic
   RSPd->CA1 projection — cited AGAINST ourselves).

---

## 3. THE OPEN DECISION — orphan numbers (DO THIS FIRST)

Three numbers were in the paper with NO code producing them (confirmed: the words appear nowhere in
the repo outside the manuscript). I wrote `orphan_metrics.py`, validated gridness on a synthetic
hexagonal grid (+0.994) and a place field (-0.091), recomputed. Results in `Report/data/orphan_metrics.csv`
(112 networks):

| claim | paper | recomputed | what to do |
|---|---|---|---|
| gridness max | 0.08 | **0.028** | SURVIVES, stronger. "No grid cells" is safe. Update the number. |
| frac units gridness>0.08 | 0 | 0.002 | matches. fine. |
| **Fano factor of field counts** | **0.52** | **1.157** | **CONCLUSION MAY FLIP.** Paper says "dispersed, Poisson decisively rejected." Fano~1.16 is Poisson-LIKE. Re-examine. |
| **omnidirectionality median** | **0.64** | **0.345** | **WRONG DIRECTION.** Our place cells are LESS omnidirectional than claimed — a real limitation. State it honestly. |
| omnidirectionality mean | 0.56 | 0.379 | same. |
| frac unit-pairs >0.8 | 0.35 | 0.168 | same. |

CAVEAT: a mismatch could mean the paper's number was wrong OR that my definition differs from whatever
(uncaptured) code produced the original. No way to tell — there was no script. Either way the paper
now cites numbers we cannot reproduce, so they must change. I did NOT edit these in; the Fano and
omnidirectionality changes alter what the paper claims — your call.
Locations: `main_best.tex` ~L970 (Fano), ~L1482 & ~L1784 (gridness), ~L1803-1805 (omni).

---

## 4. STILL OPEN (mechanical, lower priority)

- **More untraceable numbers** the audit flagged, not yet chased: field-size-by-horizon
  (30.6/38.1/38.5/37.4), corridor-conditioning series (0.84...1.00 / 0.63->0.52), Isomap orbit
  distances (0.17-0.18 vs 0.85-0.89). Same rule: find the script or cut.
- **`field_stats.csv` vs `cell_properties.csv` disagree** on field counts (1.781 vs 1.746); only one
  cited. Pick one.
- **Validation-suite holes** (`test_compass_symmetry.py`, 20/20 but): every synthetic has ONE unit
  (aggregation over 500 untested); `rot_gain` has no calibrated null; `cx` uses the same formula as
  the analysis so a transpose would be invisible.
- **Figures 11 -> ~6.** Abstract leads with repetition; repetition is currently figure 10. Cut hard.
- **Full LaTeX compile**, then re-port to biorxiv.

---

## 5. THE BIOLOGY / HASSELMO PLAN (full record in BIOLOGY_LEDGER.md)

- **Zhang 2022 demoted** antecedent -> consequent (Harland's intact radial condition + anatomy show
  the hippocampus does NOT read those dysgranular cells).
- **The experiment the account stands on:** {one cue, two cues} x {sham, HD lesion}. Repetition in
  exactly ONE of four cells, nothing fitted. Two cells already observed. Hasselmo has the apparatus;
  Dudchenko/Wood/Grieves have the lesion AND the place cells.
- **Send Hasselmo an INTRODUCTION, not an analysis** (he has no place cells). Do NOT propose the AB
  rate-map symmetry analysis (arithmetic corollary of his own Fig 4 for the 60% conjunctive cells).
  DO offer: his MEC HD null is already our "MEC doesn't fold" arm; the severance experiment his
  Reviewer 1 demanded and he declined (only simulation can run it).
- **Say the hard thing first:** Alexander et al. 2020 (his own lab) is the strongest deflationary
  account and we cannot rule it out. Answer = it explains tuning, not Harland's lesion.
- Traps (ledger §5): use the MEC **HD** null not the grid null (hexagonal lattice is
  inversion-symmetric); "symmetry tracks environment" is Zhang's result not LaChance's; the POR paper
  is LaChance/Graham/Shapiro/Morris/Taube 2022, and its "cannot differentiate N from S" quote is a
  setup the authors immediately REBUT — do not quote it alone.

---

## 6. GIT / LOGISTICS

- **15 commits unpushed.** User must run `git push origin main` (classifier blocks me on this remote).
  Never put AI/Claude attribution in commits.
- Uncommitted: `main_best.tex`, `references.bib` (modified); new: `BIOLOGY_LEDGER.md`, `HANDOFF.md`,
  four scripts (`compass_symmetry.py`, `test_compass_symmetry.py`, `unit_heterogeneity.py`,
  `orphan_metrics.py`), three CSVs. `dst.html`/`sa.html` are stray, not mine — ignore/clean.
- **Checkpoints + data on the external drive**, not in the repo:
  `/Volumes/Crucial X6/prnn_backup/checkpoints` and `.../data`. 112 checkpoints, all verified loadable.
  All 54 CSVs parse cleanly — **NO corruption** (user worried about the cloud transfer; it is fine).
- All new analyses CPU-only, memory-bounded (CLAUDE.md §6), run in minutes.

---

## 7. HONEST STANDING NOTE

Three audits, three rounds of real errors — several mine, some invented mechanisms. **Do not report
this paper as clean.** Assume the next pass finds more; keep the numbers-are-guilty discipline
(CLAUDE.md §5). The habit that worked all session: the user refused to trust a result, and every time
they pushed, the check found something real.
