# Rewrite change-log — Feynman ground-up rebuild

Source of truth: `Report/elife/main_best.tex` (rebuilt). Backup of the pre-rebuild version:
`scratchpad/main_best_ORIG.tex`. Assembler: `scratchpad/assemble.py` (splices floats/Methods
byte-exact from the backup). Verification summary at the end.

## 19 November 2026: preprint bundle and scientific audit

- Expanded the Discussion to separate availability, linear accessibility, native forecast
  use and fixed-readout behavior. Added the squared-loss Bayes-risk identity and explained
  why an operational reset-belief gap need not equal the restricted optimal risk gap.
  The cue-delay hypothesis remains conditional on controlling training opportunities and
  distinguishing native futures. The existing author disclosure is unchanged.
- Fixed the LastPage regression in the bioRxiv port and flushed the two-cue figure before
  the model-comparison float. `bash compile_report.sh preprint` rebuilds the main PDF and
  scoped Supplementary Information, then combines them with bookmarks and distinct internal
  destinations. Rendered pages around Figure 9, Table 3 and the supplement handoff.
- The independent recount selected committed per-network or per-bin rows at `758020e8`.
  Cohorts, the Student interval, control contrasts and observing conditions are in
  [NUMBER_MAP.md](NUMBER_MAP.md). Regenerated the exact two-room observer on 2,000 paths:
  the saved 301,357 room steps and conditional results matched. A focused test run returned
  87 passed, one skipped and seven deselected. The exact recount passed separately.
  Floating-point warnings from the synthetic probes remain in the log.
- Mirrored the timed-payoff and cue-lag calibration CSVs into the existing retention
  results directory. The main result tables were reconstructed from saved data. The newer
  retention and calibration sources are in the working tree. No new network training or
  comprehensive rerun of every supplementary analysis occurred.
- Checked bibliography identifiers and corrected the entries listed in citation provenance.
  Synchronized the local READMEs. The GitHub change is a docs-only
  [draft PR](https://github.com/RavulapalliManas/Symmetry_Cognitive_Maps/pull/29).
  Manuscript posting and author review remain separate.

## 19 November 2026: What a predictive map keeps

- The owner's preprint brief sets the title rule and scope. Use the question title pending
  confirmation of both L4 effects. Revise the abstract, introduction and discussion around
  exact ambiguity, readable retention and forecast benefit. Plitt and Giocomo (2021) and
  Sanders et al. (2020) motivate the question alongside the compartment studies. Animal
  comparisons and the city-block reanalysis remain in the historical supplement source.
  The bioRxiv supplement omits those sections. Development, rearing and routing are predictions.
- L3: recomputed the summaries in
  `project7_retention/reports/data/side_retention_per_network.csv` over all eight seeds.
  The room-trained, room-scored median is 14.45. Pooled side medians are 16.68 using the
  last distinguishing input and 32.59 using the last belief change. The no-later-view
  subset gives 14.11. Checked per-cell balancing and path splits in the evaluator.
  The position-stratified result reuses the original trained seeds and does not warrant
  a universal half-life. Replication on fresh trained histories remains open.
- L1/L2 and L4 design: read the timed-payoff and refractory cue-lag source CSVs in
  `cpu-angad:~/symm/results/project7/sweeps_20261119/`. Recalculated the 14.5276 ratio
  from the endpoint rows and checked the cue bound and both lag columns. For the cue-lag
  sweep the event-level five-step gap changes by about 2 percent, but the all-step gap
  varies approximately fivefold. This falsifies a stronger claim that total forecast
  incentive is matched across lags. The registered feature-count sweep supersedes the
  original payoff-length design. The checked training mirror held X0.1 work, with no
  completed L4 retention comparison located. The abstract makes no delay-law claim.
- L5 is withheld pending a scoped interpretation. The aligned reduced model has far
  better agreement than the random-initialization control in the saved L5 summary.
  No trained cross-sense comparison was verified. Later results need source reconstruction
  and the preprint's title gate before promotion.
- Rebuilt the canonical manuscript and both bioRxiv deliverables. Checked rendered pages
  and final references. The selected retention and oracle known-answer tests passed
  (8 passed, 33 deselected, NumPy/scikit-learn warnings in the synthetic retention tests).
  The bioRxiv class retains its known conditional warning. The preprint and author list
  remain for review with Bittu and Debayan before any posting.

## 19 November 2026: motivation and later follow-up in the working manuscript

- Strengthened the introduction around reuse, memory and behavior; clarified that identical current
  views do not imply identical histories and that the matched-heading contrast has temporal confounds.
- Added Duvelle et al. 2021 as a contrary animal observation, checked against the primary article.
  Added a bounded, qualitative account of the exploratory report-withdrawal follow-up and the
  unidentifiable native-output assay, with the optimizer-reset and fixed-test-bank limitations.
- Sources: `EXPERIMENT_LEDGER.md` section 2.17 and `RESULTS_AND_IDEAS.md` section 10; raw remote
  follow-up records were not independently reconstructed in this edit. No new headline numerical
  claim or causal-use conclusion was added. Later pilots remain separate from this paper.
- Rebuilt `Report/elife/main_best.pdf` and the separately preserved
  `Report/biorxiv_updated/main.pdf`; the latter includes the current supplement. Both LaTeX builds
  completed; the bioRxiv class retains its existing conditional warning. No scientific validation,
  comprehensive result audit, submission or publication is implied.

## 7 November 2026: publication-readiness claim corrections

- What: narrow the heading-information contrast to equal marginal heading entropy;
  retain the temporal-statistics interaction as an unresolved alternative.
- What: withdraw identification of the learned code with a minimal causal-state
  representation and exclusion of generic temporal credit-assignment difficulty.
- What: distinguish the literature comparison from a matched model benchmark and
  make the proposed animal contrast conditional on complete inputs and prior history.
- What: replace the class's submission-status banner with `Working manuscript`;
  retaining the layout does not declare a journal choice or submission.
- Where: `Report/elife/main_best.tex`; recent prior work and the remaining scientific
  gap are recorded in `Report/CITATION_PROVENANCE.md`.
- Why: the theorem bounds identifiability; finite-horizon squared-error training
  does not establish minimal memory, and the report loss changes the teaching signal.
- Scope: no numerical results, historical failures, protocols or hypothesis outcomes
  are changed. The older `Report/biorxiv/main.tex` is not synchronized by this edit.
- Verification: `latexmk -xelatex -interaction=nonstopmode -halt-on-error main_best.tex`
  and `git diff --check` returned exit code 0. No unresolved citation/reference warning
  remains. The changed information passage, animal caption, comparison table and
  state-abstraction paragraph were inspected in rendered pages. Layout warnings
  remain elsewhere; this is not a submission-ready layout or a validated new result.

## 7 November 2026: initialization retained as an active research axis

- What and where: update `program/PROGRAM.md` to preserve the owner's initialization
  direction and priority for research quality over speed, volume and venue expectations.
- Why: direct recent precedents narrow the novelty claim without closing the axis.
  Distinguish initial computation, acquired computation, sensory access and optimization.
- Scope: retain existing protocols, pilot limitations and competing program directions;
  no new experiment, allocation, result or manuscript claim is introduced.

## 7 November 2026: methods-based initialization gap and candidate specification

- What: record direct overlap with acquired task organization, dynamical scaffolds,
  frozen-core transfer and latent-context discovery. Distinguish published papers,
  public submissions and unverified full-method access.
- Where: `Report/CITATION_PROVENANCE.md`, `program/NAVIGATION_STUDY_DESIGN.md`
  section 15, and the corresponding pointer in `program/PROGRAM.md`.
- Why: specify the population, initial alignment treatment, experience contrast,
  native-risk interaction, baseline information access and falsifying outcomes
  before any further experiments. Avoid matched-success selection and unsupported
  subtraction of an initial component from a learned circuit.
- Scope: bounded design/theory candidate; no new code, numerical analysis, training,
  experiment allocation, manuscript result or claim of verified novelty.

## 7 November 2026: recurrent-baseline and temporal-credit scope

- What and where: record the original Levenstein controls and pinned code in
  `Report/CITATION_PROVENANCE.md`; strengthen the tuned recurrent baseline and
  forward-memory/forecast-horizon/gradient-truncation contract in design section 15.5.
- Why: within-family robustness is substantial but does not identify universality
  across recurrence families. Our unconverged GRU/LSTM controls leave the same objection
  open. The original initializer already includes a diagonal persistence prior.
- Scope: source and design corrections only; no training, new numerical result,
  inferred editorial judgment or manuscript result change. Documentation checked
  with `git diff --check` and inspection of the amended passages.

## 8 November 2026: experimental paradigm grounding

- What and where: preserve the owner's experimental grounding requirement in
  `program/PROGRAM.md`, source/method boundaries in `Report/CITATION_PROVENANCE.md`,
  task-contract requirements in design section 15.2, and continuity in `HANDOFF.md`.
- Why: cue memory, reward collection, place-field geometry and memory-guided choice
  are distinct outcomes. The published paradigms constrain different parts of the claim.
- Scope: source/metadata audit only; no animal-data analysis, model training, final
  paradigm selection or novelty certification. Whitespace and link targets checked.

## What changed (exposition + structure only — no scientific meaning changed)

**Whole-document.** 2132 → 1611 lines; eLife PDF 43 → **36 pages**. Every one of the 12 figures, 7
tables, the Theorem, the Proof, Eq 1, and the entire Methods + back matter is spliced **byte-exact**
from the backup (never retyped), so no table/caption/Methods number can have drifted. All prose
numbers verified: zero numeric tokens in the new prose are absent from the original.

**Abstract.** Single 26-line wall → four short paragraphs, same content, same hedges, shorter sentences.

**Introduction.** Kept the place-field-repetition hook. Added the two-identical-rooms running example
and built the intuition *before* naming bisimulation / equivariance / MDP homomorphism (now one glossed
clause each). Roadmap tightened; Harland lesion foregrounded.

**Results — reordered into the Feynman arc (14 → 11 subsections):**
1. The phenomenon (compartments) — was mid-list, now opens Results.
2. **The quotient theorem** — moved *before* the design; now opens with a plain-language argument, then
   the Theorem/Proof as its crystallization (was: Theorem stated cold, intuition after).
3. The design — now *motivated first* (the two hypotheses), specs second (was: specs cold).
4. Place cells emerge and repeat.
5. Matched bits, opposite maps (headline dissociation).
6. The C4 ceiling.
7. A folded map, not a broken one (geometry).
8. Prediction builds the fold; reconstruction does not (objective).
9. Map and replay are one variable.
10. Survives a noisy and a learned compass (was two subsections, merged).
11. Two fingerprints, and no cell type carries the fold (mixed selectivity + population + PV + field
    stats + cross-seed, consolidated).

**Discussion — cut ~930 → ~400 lines, reordered to lead with the strongest evidence (13 → 7 subsections):**
- Leads with the animal-data dissociation (Grieves/Spiers/Fuhs) and then **the Harland lesion**, which
  was previously buried mid-Discussion.
- The in-silico lesion is folded into the causal-test subsection.
- Cortical compass (Zhang/LaChance), coexistence objection, anatomy, "directional shadow," and the
  tuning-curve identifiability point consolidated into one subsection.
- BVC-downstream + relation-to-models (SR/bisimulation, CSCG/TEM) consolidated.
- Honest-negatives scorecard kept (Table 6).
- **The 2×2 {cue}×{lesion} decisive experiment surfaced as the Outlook centerpiece** (was buried).

**Relocated to Supplementary (`supplementary.tex`), with main-text pointers:**
- The nonlinear-decoder control (kNN/MLP at chance) → new SI section.
- The three superseded single-cell readouts (rotational autocorrelation, odd power, RSA) and why
  orbit-phase decoding is primary → new SI section (references the isotypic figure S13b,c).
- Added main-text pointers to Fig. S8 (glued fundamental domain) and Fig. S13 (population code), which
  the rebuild would otherwise have left uncited. SI figure numbering unchanged (S1–S13).

**Methods.** Kept verbatim (eLife house standard; holds audited numbers). The two load-bearing controls
(corridor-memory, decoder-bias null) are pointed to from Results where the claims are made.

## Invariants preserved (see `REWRITE_INVARIANTS.md` for the full checklist)
Theorem proposition, Eq 1 semantics, all causal claims, the closed hypothesis set, and every calibrated
hedge verified present in the rebuilt text (16/16 distinctive hedge phrases; the LaChance
"failure to reject… no reported power" phrase confirmed after a line-wrap false-negative). Title
unchanged (phenomenon-hook framing retained per the chosen option).

## Second pass — readability polish (em-dashes + heaviness)

On review the draft still read heavy, largely from em-dash overuse (an AI tell flagged in the user's
style notes). Second pass: em-dashes cut from **118 → 3** across both documents (the 3 remaining are
the "not applicable" cells in Tables 3 and 6). Em-dashes were converted, per context, to periods
(splitting long sentences), commas, colons, or parentheses — not blind-swapped — and the worst
run-ons were broken up, in the abstract, introduction, every Results and Discussion prose block, and
the figure/table captions. Re-verified: no numeric token changed (number-diff against the backup is
empty), all 14/14 distinctive hedges present, both compile clean (eLife 36 pp, bioRxiv 28 pp, 0
undefined refs). Methods was already em-dash-free and untouched.

## Third pass — SMVF coherence audit + guarded grammar/visual/de-AI

Ran the scientific-manuscript-verification framework (AUDIT + IMPROVE). **Coherence (figure↔text,
para↔results):** all 12 figures + 7 tables referenced, no orphans, no nonexistent-figure discussion,
every Results subsection cites the right float, all caption↔text numbers match (verified against the
CSVs in `../data/`). **Applied under the Invariant Engine (no number/hedge/claim/citation changed):**
- Fixed a factual coherence error: line ~706 called the k-sweep endpoint the "$C_4$ ceiling" but
  `tab:horizon` is the $C_2$ arena → "a resolved map".
- Added 3 missing panel cross-refs (fig:brain a in the four-room prose; fig:fold b, d).
- Grammar: 5 `\citet` contact-clause "that" insertions (190, 204, 782, 911, 1183), comma-splice →
  semicolon (632), redundant "both" removed (688).
- Visual: overfull URL (139 pt) + inline-math (47 pt) cleared with `xurl` + `\emergencystretch=2em`;
  `$\sim$$100^\circ$` → `$\sim 100^\circ$`.
- Light de-AI: dropped a filler "Crucially,". The pervasive "X, not Y" antithesis was KEPT — it is
  load-bearing (invariance-not-information, prediction-not-reconstruction); removing it changes
  meaning, which the Invariant Engine forbids.
- **Two provenance ambiguities resolved by annotation (no data recomputed, only existing verified
  numbers consolidated):** (i) fig:fold caption now states its bars are the 64-network field-statistics
  ensemble while the text's per-unit distributions are over the full 112-network sweep (56,000 units);
  (ii) a Methods sentence now unifies the per-analysis ensemble sizes (phase/geometry n=10/10/8 = 112;
  C$_4$ ceiling and fold/lesion figures n=6/6/4, n=4 in C$_4$). Verified against the CSVs in `../data/`.
- Re-verified: eLife 36 pp / 0 undefined / 0 overfull > 6 pt; bioRxiv re-ported, 28 pp / 0 undefined.

## Verification
- eLife `main_best.tex`: xelatex + bibtex clean, **36 pp, 0 undefined references/citations**. 3 overfull
  hboxes >20pt (the pre-existing Data-availability repo URL, and one inline `$\max R^2$`); ~37 further
  ~6pt cosmetic — a typographic cleanup pass is available on request.
- `supplementary.tex`: pdflatex clean, **15 pp, 0 undefined refs**; figure numbering S1–S13 preserved.
- Floats byte-exact vs backup: all 20 (12 fig + 7 tab + Eq 1) verbatim; Theorem + Proof verbatim.
- Number diff: no numeric token in the new prose is absent from the original.


## Environment, memory, and behavior synthesis, 31 October 2026

- **What:** Extended the existing research report with the experienced-process theory, loss-specific equivalence, downstream aliasing cost, intrinsic/extrinsic distinctions, animal evidence, and nine replotted empirical plates. The historical pilot body remains verbatim.
- **Where:** `Report/overfolding_study_report.tex`; `analysis/replot_environment_memory.py`; `analysis/environment_memory_theory.py`; `Report/images/environment_memory/`. Reproduction and continuing status remain in the existing README and results register.
- **Why:** Connect environmental structure to learned memory and behavior without equating sensory prediction with behavioral sufficiency. Preserve failed controls and distinguish illustrative derivation from measured networks.
- **Corrections:** The active root README now links the correct Grieves DOI, 10.1002/hipo.22496. The synthesis flags the retention-table position-quality outlier, scopes interference rescue to translated rooms, and labels plotted worth as a movement-conditioned plug-in forecast gap. No original data table or main-paper result was changed.

## Physics, dynamics, and circuit extension, 31 October 2026

- Extended the same report with cue-to-output operators, finite-horizon memory, noise and metric
  assumptions, symmetry conditions, stationary density versus directional current, internal-state
  gating, policy feedback, and four falsifiable hypotheses. Prior integrated and historical bodies
  remain verbatim. This is new theory, rather than a style-only revision.
- Added one empirical dynamical plate from 30 saved inputs and two exact illustrative plates.
  Registered failed criteria, per-network units, source hashes, and explicit clamp qualifications.
- Added eleven bibliography entries using a twelve-source primary ledger, with the existing
  Levenstein preprint retained. Updated CURBD publication status to Neuron 2026.
- Annotated the historical July dynamics note with input-alignment and inference corrections.
  No historical numbers, raw data, main-paper results, or training protocols were changed.

## Representational geometry extension, 31 October 2026

- Added section7 to the maintained report: conditional representation distributions, competing
  reference geometries, checkpoint comparisons, local information metrics, abstraction and causal
  tests. Prior integrated/physics extensions and the historical body remain verbatim.
- Replotted five saved tables into two empirical plates, preserving calibration failures and
  distinct denominators. Added one separate exact occupancy-matched transition illustration.
- Added seven bibliography entries from eight primary sources; Stachenfeld2017 was already cited.
  No new neural training, hidden-trajectory reconstruction or main-paper result changes.

## Executed local-world pilot, 31 October 2026

- Added report section 8 with actual local training, nine controlled worlds,54 models,216 checkpoints,
  initialization/current-input baselines, prediction/decoding/routing dissociation and readout audit.
- Added a new range-sensor world module, a guarded MLX training runner, frozen replay config,
  result analysis and post-hoc frozen-readout audit. Reused the existing Apple Silicon runtime.
- Preserved failed engineering records, sequential exploratory cohort protocols and the scoring
  wording deviation. No legacy cell, original source dataset or previous report body was changed.

## Animal-modeling objective, 31 October 2026

- Recorded the owner's enduring goal in root project instructions and the current program:
  simple animal mechanisms, experimental interpretation and design, then separate AI transfer.
- Added report section 9 to distinguish information regimes, conditional-mean forecasting,
  and fixed-decision sources of error. Defined behavioral tests of internal-state effects,
  representation development, robustness, and calibrated uncertainty.
- Preserved all earlier report sections and results. This is an analytical/design amendment;
  it adds no trained models, animal fits, or validated biological mechanism.
- Corrected the scope after the owner's clarification: information distribution is one axis.
  Root instructions, program framing, and navigation now state standards of rigor across all
  branches. The proposed study sequence is specific to that axis; scientific results are unchanged.

## Experience and initialization study, 1 November 2026

- Added a controlled ReLU-RNN initialization extension to the existing guarded local runner.
  The frozen 36-instance protocol crosses recurrent structure/gain with weight and experience
  seeds, preserving full checkpoints and parameter/stream controls.
- Added longitudinal tuning, activity-field, acquisition, robustness and probe-support analysis
  with planted controls. Recorded the completed pilot in results register 10.16 and ledger 14.
- Corrected zero-padding in the historical learning-speed estimator and flagged saved speed
  rankings for raw-log recount. Preserved historical result CSVs and source snapshots.
- Recorded the active study, distinctions among initial weights/activity/prior experience,
  biological interpretation, arena controls, and separate LIF/interference proposals.

## 1 November 2026: initialization characterization and later learning

- Apply the owner's strict sRSA > 0.6 map criterion through a separate evaluation amendment;
  retain the original training protocol and coordinate-decoding results.
- Characterize all 216 parent checkpoints in parameter, spatial and dynamical terms.
- Execute the registered paired continuation: all 36 parents, three later credit/plasticity
  conditions, five checkpoints through update 2,000. Preserve all failures and dependent branches.
- Record no new primary-criterion emergence, a coordinate-decoding/sRSA dissociation, and the
  distinction between clamped settling and maps. Keep biological/local-learning claims separate.
- Add replay, gradient-credit and frozen-representation controls, source snapshots, paired
  tables, sensitivity scores and inspected PNG/PDF figures. Fifty-three focused tests pass.
- Keep historical initialization-speed rankings pending recount. Preserve the first analysis
  warning log and independent numerical recount; final scoring uses explicit contractions.
- Update the maintained program, results register, experiment ledger, citation provenance,
  README and local campaign/check registers. The main manuscript source and PDF are unchanged.

## 1 November 2026: duration and trajectory scope correction

- Reclassify the 600-to-2,000-update continuation as early training. Withdraw an inference
  that objective mismatch should take priority over a duration comparison.
- Audit earlier initialization protocol units and reconstruct both actual local experience
  streams through 2,000 updates, with exact terminal RNG-state agreement.
- Quantify the training/diagnostic trajectory difference. Preserve the declared sRSA assay
  while limiting its interpretation to that input distribution.
- Specify a proposed 80,000-update duration comparison without changing or launching a
  training protocol. No long-run outcome or universal 60,000-update requirement is claimed.

## 1 November 2026: primary model size and circuit-prior redesign

- Supersede the unlaunched 48-unit GPU draft after the owner requests 500 units as the
  primary scale, plus explicit 1,000/10,000-unit comparisons.
- Restore the existing PyTorch visual pRNN as the reference architecture. Separate an
  original-protocol replication from a width-controlled experiment.
- Specify paired initialization, input-alignment, state/credit and structured-circuit
  questions. Distinguish initial structure, permanent constraints and supplied spatial maps.
- Add primary literature scope for identity, orthogonal, low-rank, E/I, clustered LIF and
  continuous-attractor references. Breffle's LIF input channels must not be called visual learning.
- Record analytical dense-model sizes and refreshed live GPU offers, with no claimed
  timings, complete runtime estimate, reservation or paid launch.

## 29 November 2026: memory-horizon scope note

- What: one paragraph added to Report/biorxiv_updated/main.tex, at the end of "A longer prediction horizon does not keep the room". It states that training, not the input scale, sets the convergence time of the rooms k = 5 networks, and that this time alone does not set room use.
- Where: numbers from ledger sections 119 (convergence time 9.9 steps), 121 (scaling after training: 71 and 4.2 steps, loss 147 and 57 times), 122 (training with input x 0.5 and 2: 10.7 and 8.8 steps, held-out loss 1.12 and 0.91, G 0.062 and 0.059 against 0.092). All recounted from the cpu-angad CSV files on 28 to 29 November.
- Why: owner request to state the memory horizon as set by training, with its limits (optimiser confound; G does not follow the convergence time).
- Build: latexmk in biorxiv_updated only (exit 0, no undefined references, 25 pages). Not built through compile_report.sh preprint, because that step reruns port_from_elife.py from elife/main_best.tex (19 November), which lacks the sections added directly to biorxiv_updated/main.tex since; running it would overwrite them.
- Methods added (same day): "Room use in the forecast" defines the forecast contrast from the frozen K5 scorer definition (robust_20261124/K/K5/code/freeze.py), and "Convergence time and input gain" gives the measure, its linear-filter known answer (10.32), both scalings, the loss, the declared 1.25 band, the test and the RMSprop confound.
- Notation: the forecast contrast was written $G$, which the paper also uses for the symmetry group. It is now $\Gamma$ in the horizon section (one symbol, no number changed) and in the new text.
- Build fix: port_from_elife.py --working now keeps an existing biorxiv_updated/main.tex (and its figures) and regenerates only the supplement, class and style; the old behaviour remains when no main.tex exists. Checked on a scratch copy (main.tex byte-identical, md5 37415c96; supplement identical) and with bash compile_report.sh preprint (exit 0; main 26 pages, supplement 45 pages, no undefined references; supplement unchanged). The header comment of compile_report.sh now names the source of each build. A backup of the pre-fix main.tex, supplement and figures is in the session scratchpad.
- Methods added: "Prediction horizon in the rooms" (training of the 18 T-A networks, the fixed anchor bank, the declared bar and void clause), from ledger sections 64 and 65 and the network configs.
- Independent check (a fresh agent with the raw files, not the narrative; 40 claims): 36 confirmed. Fixed: "within 0.007 of zero" to 0.008 (maximum 0.0073); "50 steps or more" to "more than 50" (the cell is lag > 50); Gamma values now stated as means over six seeds with 95% t intervals; the place of the lag 4 to 10 values named; "all networks are not converged" to "none of the networks has converged"; "would gain from keeping the room" to "could lower its loss by keeping the room"; the convergence-time definition now says median over pairs of each pair's relative distance. The lead sentence of the scope paragraph no longer says training sets the time; it states the measured contrast (scaling during training moves the time far less than after) and the significant rooms shift (Holm 0.016). The Gamma sentence is marked as not a declared test. The 1.35 and 1.75 loss ratios now trace to horizon_rooms_20261125/score/loss5_out_20261129.txt (rerun).
- Erased or hidden room (same day): one Results paragraph at the end of the main paragraph of "At matched lag, networks lose the room after steps inside a room", and the Methods paragraph "Erased or hidden room". Where: ledger section 108 (registered verdict ERASED, 8 of 8). Numbers recounted on 29 November from project7_retention/reports/data/room_overlay.csv (sha256 aff4eebb, 1,440 rows, 8 networks): linear 0.055 (mean) at lags 21 to 30; twin difference 0.207 place steps at 4 to 10, median 8.5e-5 and maximum 1.9e-4 at 21 to 30; step-0 networks 1.073; MLP 0.001 and sparse-code L1 0.012 at 21 to 30; planted K1b 0.952 (MLP), 0.799 (sparse code), 0.117 (linear). Why: a reviewer can read a failing linear decoder as a hidden, nonlinear room code; this result answers that objection and was in the register but not in the paper. Drawbacks kept in the Methods: the twin path's entry move is not allowed by the maze; two of four nonlinear readouts failed their gates. No citation added for superposition or sparse autoencoders (none in references.bib; to add only after a primary-source check). Build: ./compile_report.sh preprint, exit 0, 26 pages, no undefined references.
- Erased or hidden room, independent check (same day; a fresh agent with the CSV, overlay.py and the ledger, not the narrative; 14 claims, 9 confirmed). Fixed: the planted signal is a direction per cell and heading inside one shared four-dimensional subspace (the text said one subspace per key); its size is now an offset of a third of a place step per room, a separation of two thirds; the failed first planted check (K1a, linear 0.995 against 0.6) and its declared replacement are stated; the conclusion is scoped to lags 21 to 50 and to the two readouts that passed; the not-allowed entry step is also stated in Results; the decision rule says both lag ranges; k = 8 is named the smallest candidate, with 67% silent latents. Added the corridor-arm contrast (twin difference 0.64 and 0.59 place steps at lags 21-30 and 31-50, medians, recounted from room_overlay.csv). Citations added after an arXiv check: elhage2022superposition, makhzani2014ksparse (references.bib; CITATION_PROVENANCE.md). Not changed: "inputs differ only at views that tell the rooms apart" rests on the ledger's check on cpu-angad files (83,725 of 83,725 anchors), which the agent could not recompute from the repo. Build: exit 0, 26 pages, no undefined citations or references.
- The input-match claim traced (same day): cpu-angad coverage_20261124/P/overlay/logs/c{20..27}_{0,80000}.log record lag_in_equals_lag_d = 1.0 on 83,725 anchors in 16 of 16 runs (overlay.py line 144: the lag since the last input difference equals the lag since the last view that tells the rooms apart).
- Three existing results added (same day, owner request after the four lab-lens reviews). What: main text, "Compartment repetition" gets the failed Carpenter twin with carpenter2015 cited; "Relation to other models" gets a paragraph on clone-structured graphs and hand-built attractors run on our worlds, with darkness persistence; the supplement (source elife/supplementary.tex) gets a new section "Matched competitors, darkness and the Carpenter twin" (label si:competitors). The supplement sentence "The map is a slowly contracting manifold, an approximate continuous attractor" is scoped to the input-driven case and now points to the darkness result, because ledger 105 found the networks expand along their slowest direction in darkness. Where: ledger 38 (Carpenter twin, summary_m6/summary.json; competitors_20261121/matched/matched_table.csv), 47 K6 (K/K6/tables/rooms_beyond50.csv, arena_verdicts.csv), 105 part A and amendment 1 (s105/battery_*.csv, dark_job*.csv, 92 rows each). All main-text numbers recounted from these files on 29 November; the part B loss ratios (2.8 to 3.4) are from the ledger, not recounted. Corrections found while recounting: the K6 arena count of 46 excludes 3 flip fits, which keep (positive control); room fits use 1 to 4 clones, not 0.5 to 4. Not added: the clone-graph likelihood figures of the K6 synthesis (0.647 to 0.706 bits), which I could not trace to a table; the text says instead that no fit was shown to reach the exact model's likelihood. Why: these results answer reviewer objections (no competitor on the same worlds; no input-free persistence test) and two count against the paper's account (CSCG separates compartments the networks repeat; the Carpenter direction fails). Build: ./compile_report.sh preprint exit 0; main 26 pages, supplement 46 pages, no undefined citations or references.
- Census of the door result (same day; ledger section 127, registered before scoring; owner "including all the work that we have done till now"). What: main text, one paragraph after the door result in "At matched lag, networks lose the room after steps inside a room"; Limitations sentence "Those sweeps remain unrun" replaced (hidden size 250 to 1,000 was tested for the room loss; arena size and hidden size for separation were not); supplement: new section "Census of the door result over the stored translated-room networks" (label si:census) with a 26-row table, and the matching sentence in "Other architectures" scoped. Where: cpu-angad census_20261129/census_rows.csv (4bdfefdc), census_groups.csv (cc12c040); counts recounted with awk, equal. Result: 99 of 101 prediction-only networks lose the room after interior steps, 0 keep; room-report arms keep (20 of 20); the leaky cell (alpha 0.2, learning rates x 5) keeps (5 of 5, median 0.696) but is undertrained (4.1 times the loss), stated with its alternative. Build: exit 0; main 27 pages, supplement 46 pages, no undefined citations or references.
- Census text, independent check (same day; a fresh Sonnet agent with census_rows.csv, the configs, logs and the ledger; all counts, medians, 26 table rows and every group label against its config.json confirmed). Fixed: "128 networks" to 126 distinct networks (128 was scored parts, L4 three times, originals excluded); "reproduces the eight original networks exactly" to identical on seed 20 and to 5e-7 on the eight; "4.1 times the held-out loss of the others" to "of the parent networks" (4.087 against the k5 parents only); the exceptions' own values (0.457, 0.466) instead of the group median 0.497; the rule stated in the sentence instead of "read it well"; "Two changes keep the room" to "The room stays readable in two settings", with the report arm's loss requiring it and the leaky arm undertrained by its registered 1.5 x rule; limits added (one decoder, the door cell, one maze, one bank); the path arms' anchors and batch sizes; the strata definition. Build exit 0; 27 + 46 pages; no undefined citations or references.
- Leaky keep at matched loss (29 November, about 18:20Z): replaced the census sentence that the leaky keep might be undertraining, in biorxiv_updated/main.tex (door-result census paragraph) and the census section of elife/supplementary.tex. Where: ledger section 129 result at 320,000 updates; numbers recounted from cpu-angad masked_leaky_20261129/score/rows_320000.csv (sha256 7678801c) and loss_320000.csv (abb3792c): 5 of 5 KEEP, returned median 0.667, loss 1.33 x (mean; median 1.29 x; seed 20 1.68 x), by lag 0.995, 0.855, 0.241; masked on its schedule 0.027, 5 of 5 LOSE. Why: the paper named this test as the one that separates the two readings, and it is now done. Drawback stated in the text: the leaky memory falls to 0.241 at lags 31 to 50.

## 30 November 2026: version 3 rewrite of the bioRxiv paper (claims_v3)

- What: Report/biorxiv_updated/main.tex and supplementary.tex rewritten in full around the five claims of overnight_20261130/claims_v3.txt, with its CORRECTIONS block applied. New title "What prediction builds into a cognitive map, and what it leaves out". Main text: four-paragraph introduction, eight numbered predictions (H1-H8) with registration status, six results sections with claim headings, a discussion against Low et al. 2023, CSCG and Raju et al. 2024, Sanders et al. 2020, Kanitscheider and Fiete, TEM, Levenstein et al. 2024 and Zhou et al. 2019, a separate limits section, three animal predictions with falsifiers, and Methods. Supplement: registration and deviation table, known-answer table, full baseline, learning-dynamics, report-arm, competing-learner and rat values, a list of withdrawn version-B statements, and Figs. S1-S5. Figures are figures/v3_fig1-5.pdf and v3_ed1-5.pdf, included through \IfFileExists with a visible placeholder; all ten files were present at the final build.
- Where: ledger sections 136-142 and overnight_20261130 result folders; earlier sections 41 H, 47, 68, 82, 131 and project7_retention/predictions/Y1.json for worlds, networks and rat measures. Captions follow overnight_20261130/figures/captions.txt (08:25 and 08:40 versions).
- Why: owner scope decision (ledger 134) and claims_v3. Withdrawn claims (geometry present at step 0, global geometry, local spacing raised by training, room specificity of the translation) appear only as nulls or withdrawals; the version-B sentences of R1_R5_program.txt section (d) are not in the text.
- Deviation from claims_v3: C1 is not stated as surviving the reservoir test. Ledger 141 amendment 2 (08:42Z, after claims_v3 was written) reports that an untrained LESN of 4,000 to 8,000 units reaches the trained twin separation (0.961 against 0.961, bar 0.948), not yet confirmed on fresh paths. The text states the kill, keeps the width-efficiency statement and keeps the merge principle, which rests on the off-quotient comparison with the ideal observer and CSCG.
- Bibliography: new file biorxiv_updated/references.bib with 6 entries (Zhou 2019, Kanitscheider and Fiete arXiv 1609.09059, Tino 2004, Jaeger 2007, Chizat arXiv 1812.07956, Saxe arXiv 1312.6120), each checked against Crossref, Europe PMC or arXiv; Tino 2004 by DOI and title only (abstract server did not respond). ../references.bib unchanged. Low et al. 2023 checked against the Europe PMC full text (aligned ring manifolds).
- Build: latexmk -pdf main.tex supplementary.tex in biorxiv_updated, exit 0; main 12 pages, supplement 8 pages; 0 undefined references and citations. Not built through compile_report.sh preprint: that path reruns port_from_elife.py, which regenerates supplementary.tex from elife/supplementary.tex and would overwrite this supplement.

## 30 November 2026 (afternoon): revision pass to claims_v4 and four blind reviews

- What: Report/biorxiv_updated/main.tex and supplementary.tex revised to claims_v4.txt (with its AMENDMENT 3 block) and the reviews in overnight_20261130/review_v3/ (Fiete, Klindt, Rajan, Levenstein). New title "What predictive learning adds to a cognitive map beyond its input". The paper now asks what predictive learning adds beyond the input and an untrained filter; it states two failed answers (the quotient: merge forced by the input, separation undecided after ledger 141 amendments 2 and 3; local spacing: no evidence, instrument failed) and four surviving ones (compression, not lazy with seed convergence, erasure of a rarely paid context, holding under a report). Causal-state and predictive-state framing added. Every credit of the quotient or separation to learning removed from abstract, introduction, headings, figure titles and discussion. "Rich" replaced by "not lazy"; "long unweighted history" replaced by the registered exponential result (g = 0.8, 17 of 17); "any held variable" narrowed to "a room or a random bit"; SF-per-room sentence corrected (door anchors are "neither"); H1 stated as failed as registered with coverage (18 of 35 worlds); Duvelle registered decay (-0.062) stated before the post hoc value; ledger 76 continuation test (H7, outcome B) and ledger 41 lag profile added; animal predictions reduced to two that are not already contradicted. Main text 12 to 10 pages. Figure order: the report figure (v3_fig4) now precedes the rat figure (v3_fig5); captions rewritten to match the 08:40 figure files, with untested or undrawn results named as "not drawn".
- Where: ledger 141 amendments 2 and 3 (reservoir/wide, reservoir/a3), 41 P1 (99.2%, lag profile), 52 (0.81% of steps, search failure not supported), 53 (history-gap share 0.754), 76 (T-B: RP 0.001, RR 0.619, PP 0.004), 131 (Duvelle registered and post hoc), 133 (gradient reach), 139 check note (SF door label). Fold mass 0.975-1.038 in 12 worlds read from part1_20261120/networks/Y1_final.jsonl; LEAK and ReLU-feature off-quotient values from baselines/baselines_table.csv.
- Bibliography: biorxiv_updated/references.bib gains crutchfield1989inferring, littman2002predictive, cover1965geometrical, barak2013sparseness, litwinkumar2017optimal (Crossref; Littman et al. from the NeurIPS page and the paper PDF). shalizi2001computational and shai2024belief were already in ../references.bib (Shai checked on arXiv 2405.15943). Nothing dropped.
- Build: latexmk -pdf main.tex supplementary.tex, exit 0, 0 undefined references and citations; main 10 pages, supplement 8 pages. compile_report.sh not used.
- Final captions (same pass): main Figs. 2-5 and supplementary Figs. S2 and S6 follow overnight_20261130/figures/captions.txt of 10:21 UTC (Fig. 2c width curve with fresh paths and compression; Fig. 2d LESN comparator and F_q; Fig. 2e best-decoder panel; Fig. 3d registered history embeddings, trained best: window of 1 in 4, decay 0.5 in 13, from figures/numbers.json; Fig. 4d dynamic range; Fig. 5e Duvelle registered and post hoc; new Fig. S6 room decodability by lag). The text cites the new panels. Figure files in biorxiv_updated/figures/ are still the 08:40 versions and v3_ed6.pdf is absent (it builds as a placeholder); the figure agent copies them. Build after the final captions: exit 0, 0 undefined references and citations; main 10 pages, supplement 9 pages.
- Caption sync to captions.txt of 10:29:10 UTC and the figure files recopied at 16:00 IST (same day): Fig. 2 lead sentence now states the separation comparison as undecided (paths 200-319 against fresh paths 320-399); Fig. 5d marks the SF-per-room code with an asterisk; Fig. S6 no longer states k = 5 for the ledger 50 networks ("horizon not re-read here"). No caption number changed, so no text number changed. Build: latexmk exit 0, 0 undefined references and citations, 0 errors; main 11 pages, supplement 9 pages; no placeholder boxes.


## 1 December 2026 | Sensory target claims and preprint sync

Revised the abstract and main results in the eLife draft and full preprint to make the equal-source-error comparison, current-view reconstruction control and supplied-correspondence edit explicit. Added the same-source visual and odor goal predictions and an exposure-controlled animal test in the Discussion, with Radvansky et al. and Davoudi et al. provenance. Restored the existing §162 section and Fig. S47 to the full preprint supplement, resolving the missing main-text reference. Rebuilt both editions with no unresolved citations or references and inspected the changed pages. The archived transfer analysis in §163 remains pending paid-compute approval.


## 1 December 2026 | Archived sensory-frame reversal

Added the verified §163 outcome to both editions as an analysis of eight archived lineages on fresh evaluation goals. Joint forecasting hurt visually aligned goals and helped odor-aligned goals relative to the vision-only forecast at matched source error. Joint errors were similar across the frames, with a tuned reservoir showing comparable odor error. Fresh-lineage confirmation and the same-input reconstruction comparison remain open. Rebuilt the local eLife and full preprint PDFs, checked cross-references, and visually inspected the changed Discussion pages. The complete per-goal scores, point predictions, independent recount and Vast release receipt are in the Mac experiment archive.
