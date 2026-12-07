# Citation provenance (borrowed numbers, quotes and paraphrases)

## Preprint reference and interpretation check, 19 November 2026

Cited keys from the manuscript and scoped supplement were enumerated from the final
LaTeX auxiliary files. The bibliography audit checked 52 distinct entries using DOI
registrant metadata, arXiv, and primary records for incomplete or disputed matches.
Crossref's closest-title hits for Ferns, Li and Ravindran were unrelated works and were
rejected. The sources are the [UAI paper](https://www.cs.mcgill.ca/~prakash/Pubs/Ferns_MetricsForMDPs.pdf),
[authors' paper](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/camera-ready-9.pdf)
and [Ravindran's thesis](https://all.cs.umass.edu/pubs/2004/ravindran_thesis04.pdf).
Online-first years for Grieves, Spiers and Jeffery differ from issue years; the bibliography
uses the issue years. Title matching is a metadata check, not a claim audit.

- [Leutgeb et al.](https://pubmed.ncbi.nlm.nih.gov/16040709/) gives the title
  *Independent codes for spatial and episodic memory in hippocampal neuronal ensembles*
  and DOI 10.1126/science.1114037. Both fields were corrected.
- [Bassett et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6672597/) gives Matthew L.
  Tullman and the published DOI already in the file. Corrected the given name.
  Its lesion result is conditional on the location and completeness of the lesion.
- [Nguyen et al.](https://proceedings.mlr.press/v229/nguyen23a.html) gives the CoRL
  publication metadata. Its belief equivariance theorem is prior work; this manuscript
  applies the invariance case to the declared observational equivalence.
- [Rich, Liaw and Lee](https://pubmed.ncbi.nlm.nih.gov/25124440/) gives the first
  author's indexed name and DOI. [Duvelle et al.](https://doi.org/10.1016/j.cub.2021.01.005)
  gives the full author list and distinguishes global position coding from explicit
  tracking of altered connectivity.
- [Plitt and Giocomo](https://pmc.ncbi.nlm.nih.gov/articles/PMC8893323/) used
  experience-dependent frequencies of visual morphs. Their observer is specific to
  estimating context on those tracks. [Shai et al.](https://proceedings.neurips.cc/paper_files/paper/2024/hash/8936fa1691764912d9519e1b5673ea66-Abstract-Conference.html)
  tested belief geometry in transformer residual streams; the paper's per-block
  decoders do not exclude multi-layer or nonlinear accessibility.
- [bioRxiv guidance, 20 October 2026](https://connect.biorxiv.org/news/2026/10/20/approach_to_ai)
  emphasizes verifiable human authorship, intellectual judgment, review and accountability.
  The existing author disclosure was retained verbatim. The present source check does
  not supply human sign-off and did not re-adjudicate every citation-to-claim pair in
  historical supplemental analyses.


## Experimental-paradigm grounding, 8 November 2026

Question: which animal paradigm distinguishes identified context, retained context
and its behavioral use during acquisition? The main alternative is that current
sensory/motor state, timing or reward feedback explains an apparent memory readout.
The discriminating next artifact is a published-task-to-model/data contract before
new simulations. No claim of an animal fifteen-step decay or initialization mechanism
follows from this literature comparison.

- **Grieves et al., Hippocampus 2016**, [primary full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC4745022/),
  Experiment 1, “Odor-location training,” nonrewarded probes and configuration
  crossover; Figure 1 and Discussion. Rats choose among the same odor/position
  options with different rewarded options across compartments. Parallel/radial
  orientation affects acquisition. Reward-scent probes and swapped apparatus parts
  control some unintended cues. Recording cohorts forage without sand pots and
  differ from the discrimination cohort; there is no within-animal neural mediation
  or controlled cue-to-choice retention interval. Crossover also changes odors,
  reward mapping and prior experience, not only an initial circuit property.
- **Sun et al., Nature 2025**, [primary article](https://doi.org/10.1038/s41586-024-08548-w),
  full text read through official NCBI BioC XML, Results “Learning the two-alternative
  cue–delay–choice task,” Figure 1b–f; Methods Behaviour/2ACDC task; adaptation
  Results Figure 5e–f and extended-grey-region Methods. A transient indicator
  distinguishes near/far reward trials on otherwise identical VR tracks. Wrong-zone
  licking is unpunished; licking at both zones then stopping after reward can collect
  reward without the final cue-dependent strategy. Pre-first-reward anticipation is
  more diagnostic than reward collection. Stretched trials and new indicators were
  already tested; neither manipulation alone is our novelty. Reward history, licking,
  speed, elapsed time and position must be retained in a faithful model comparison.
  This is an expectation/efficiency task, not an enforced incorrect-choice penalty.
  [Dataset v1](https://doi.org/10.25378/janelia.27273552.v1) public API metadata lists
  trial information, behavior and registered CA1 imaging. Metadata were inspected,
  not raw archives or trial schemas; practical processed-data access remains open.
- **Jadhav et al., Science 2012**, [primary paper and supplement](https://rnel.rice.edu/pubs/Jadhav%20et%20al_2012_Awake%20Hippocampal%20Sharp-Wave%20Ripples%20Support%20Spatial%20Memory.pdf),
  Figures 1–4. W-maze outbound choice depends on the preceding outer arm; inbound
  return to center does not require that distinction. Awake ripple disruption
  impairs outbound behavior while place-field measures remain intact. This separates
  place coding from memory-guided success, not storage from retrieval or planning.
  The standard task is self-paced, not a controlled-delay assay. The auxiliary audit
  inspected Shin et al. 2019 and DANDI 000978 metadata; no raw cohort mapping or new
  analysis was verified here.
- **Duvelle et al., Current Biology 2021**, [primary article](https://doi.org/10.1016/j.cub.2021.01.005),
  Results, Figures 1/4 and STAR Methods, read through official NCBI BioC XML.
  Rats distinguish global locations in geometrically identical rooms and adapt to
  door connectivity, while the measured CA1 place fields do not explicitly track
  changed connectivity. Task, cues and entry orientations differ from repeated-room
  studies. Repeated geometry therefore does not by itself establish obligatory folding.

Candidate emphasis: use a published cue–ambiguity–response structure to define the
behavioral question; retain compartments as a spatial anchor. First check whether
pre-feedback trial variables and errors are available in the actual data. Include
reward-history and current-input strategies; do not retain only correct/expert trials.
Animals are independent units with sessions/cells nested within animal. Untrained
initial connectivity, early measured activity and experimentally varied prior
experience are distinct treatments. No new data analysis or model training was run.

## Review follow-up and source reconstruction, 8 November 2026

The two owner-requested Opus 5.5 critiques are completed advice, not independent
scientific validation. Their shared recommendation is to explain the loss of
knowable context before expanding the candidate context-updating task. The second
suggests comparing acquisition and withdrawal histories to distinguish a continuing
learning transient from finite-budget convergence or history dependence. This is
not a selected campaign, a proof of equilibrium or a verified novelty claim.

- [Raju et al., Science Advances 2024](https://doi.org/10.1126/sciadv.adm8470),
  full primary text retrieved through Europe PMC XML, section “Sequence learning
  explains place field repetition, size, and shape variations,” Figure 4B–C.
  The authors attribute aliasing to difficulty learning distinct states after long
  identical temporal contexts. Retraining the rotated-room/asymmetric-connection
  case partially splits contexts. Generic learning-dependent repetition despite
  an informative connection is therefore already occupied; the exact task and
  measurement differences must be stated rather than claiming a permanent CSCG fold.
- [Proca et al., ICML 2025](https://proceedings.mlr.press/v267/proca25a.html),
  primary abstract inspected: temporal ordering affects learning and the loss
  contains an effective regularization term. Neither a transient-only nor an
  objective-only interpretation follows for our nonlinear cell.
  [Fokam et al., 2026 preprint](https://arxiv.org/abs/2609.00420), abstract inspected,
  explicitly studies memory acquisition and removal with correlated inputs in
  linear networks. Full assumptions/derivations remain to be audited before any
  claim that a nonlinear retention result advances beyond these theories.
- Parent arithmetic check: read `Report/data/stage2_development_checkpoints.csv`
  with Python's CSV reader, retain translation rows, assert unique seed/checkpoint
  pairs, and aggregate `half_lag_net_logit` at 16k, 32k and 80k updates. There are
  eight network rows at each checkpoint; means are 11.053846, 13.694732 and
  14.618453 steps. These reproduce the review's aggregates, not an asymptotic
  limit, a fresh decoder fit or generalization across worlds.
- Interval reconstruction: pass the eight `half_lag_net_logit` values from
  `outputs/environment_memory/dynamics_translation_memory.csv` to the existing
  `ci` helper in `analysis/stage2_development.py` using `runpy.run_path`.
  Output is mean 14.6184530143, lower 14.0307682089, upper 15.2061378196, count 8.
  The helper uses a Student interval over networks. Rounded endpoints reproduce
  the manuscript's 14.0–15.2. Thus the earlier “untraceable” record does not show
  a numerical error; historical manuscript-generation provenance remains missing.
  A different bootstrap interval is not grounds for replacing the printed number.

The proposed continuation comparison is not released for execution. Preserve all
assigned runs and fixed-budget trajectories rather than selecting checkpoints on
achieved validation loss. Distinct pretrained starts test learning history, not
automatically untrained initialization. Calibrate any native forecast statistic on
nonzero, history-dependent targets and known-answer predictors before interpreting
memory use. Matching a forecast component does not establish total forecast accuracy.
The previous native assay's identifiability failure and failed local-timescale
explanations remain binding. No new training or mechanism falsification was executed.

## Levenstein baseline and temporal-credit audit, 7 November 2026

Question: do the reported map/replay differences distinguish the predictive-learning
protocol from generic recurrent memory, initialization and optimization? Strongest
alternative: the shared cell's driven memory and training conditions explain the
contrast. The next discriminating comparison holds permitted information fixed and
tests the critical objective contrast in an independently tuned recurrent family.

- [Primary v2 text](https://www.biorxiv.org/content/10.1101/2024.04.28.591528v2.full),
  Methods, Predictive RNNs/Training, Figure 3g and the population accompanying Figure
  S7, freshly inspected. The paper reports 250 sampled hyperparameter settings and
  a matched next-step/single-step/five-step masked population, as well as feedforward,
  untrained and constructed-attractor controls. These are substantive controls;
  “no baselines” or “no tuning” would be inaccurate. No tuned GRU/LSTM comparison
  was identified in this text or the inspected original architecture/cell files.
- [Original release, pinned commit](https://github.com/dlevenstein/LevensteinEtAl2024_PredictiveLearning/tree/d824a628c02d1b0aa1881450fc460dfde1727a44),
  `BashScripts_ClusterTraining/hyperparm_panel.py`, `utils/Architectures.py` and
  `utils/thetaRNN.py` inspected. The sweep includes learning rate, sequence duration,
  BPTT truncation, size and neural timescale; it is not a validation-selected comparison
  of best configurations across recurrent families. The initializer already adds a
  timescale-dependent diagonal persistence term. Adding persistence or varying raw
  recurrent gain alone is therefore insufficient initialization novelty.
- The cell's forward state propagation, forecast rollout length and BPTT truncation
  are distinct. In the original `thetaRNN.py`, truncation detaches the carried state;
  it does not erase its numerical value. A forecast-horizon result cannot by itself
  identify either a required biological learning rule or a universal memory limit.
- [Krishna et al., ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/84a5e12638504e3256e5b6ebaca7a456-Abstract-Conference.html)
  derives sufficient conditions for offline reactivation from noisy recurrent state
  estimation using change-based inputs. This is a relevant broader account, with its
  own assumptions; it neither refutes the sensory-prediction study nor establishes
  sensory sequential prediction as uniquely necessary.

Our `elife/main_best.tex` explicitly reports unconverged GRU/LSTM controls. They do
not close this objection for our work. The candidate design's baseline requirement
is amended accordingly; no benchmark, mechanism or initialization advantage is newly
validated. Yale's [author profile](https://wti.yale.edu/profile/daniel-levenstein)
lists the work as bioRxiv (2024). No editorial reports were inspected, so no reason
for rejection or nonpublication is inferred from this public listing.

## Initialization-gap methods audit, 7 November 2026

Question: does recent work already explain initialization-dependent acquisition and
reuse of history computations? This audit narrows a proposed question; it does not
certify priority or an unexplored field. Published articles, public submissions and
preprints are distinguished. Earlier abstract-level records remain historical.

- **Krause and Mante, August 2026 preprint.**
  [Full article](https://www.biorxiv.org/content/10.64898/2026.08.08.743683v1.full),
  [supplement](https://www.biorxiv.org/content/biorxiv/early/2026/08/14/2026.08.08.743683/DC1/embed/media-1.pdf?download=true)
  and released analysis inspected. Figures 2–5 test functionally relevant recurrent
  subspaces across familiar subtasks; initial/final subspaces are also exchanged.
  Final organization is acquired, and input/output alignment participates in the
  explanation. New-task adaptation is not the executed cross-subtask assay.
  Supplement p. S5 selects successful networks; the
  [released NetworkConfig.m](https://github.com/ManteLab/operativeDimensions_taskOrganization/blob/854fc3c6796454896020e51919dfc8987f599ed8/code/analyses/utils/NetworkConfig.m)
  independently ranks final MSE. Thus acquired organization beyond initial geometry
  is occupied; unconditional acquisition probability is a different estimand.
  Repository HEAD was resolved through the GitHub API to the linked commit;
  the selection constant and final-loss sort were inspected directly.
- **Dinc et al., NeurIPS 2026-listed work.**
  [Official listing](https://neurips.cc/virtual/2026/poster/151225) and
  [institutional abstract](https://gi.ece.ucsb.edu/node/268) verified. Rank and initial
  strength are separated, with trainability and neuron-loss stability outcomes.
  The only located full-paper link is [OpenReview](https://openreview.net/forum?id=bz6Q9nPl9F);
  page, PDF and API requests returned access challenges. Full-method non-overlap
  remains unverified. Do not call a method novel because its abstract omits it.
- **Driscoll et al., Nature Neuroscience 2024.**
  [Primary article](https://doi.org/10.1038/s41593-024-01668-6);
  Methods, Transfer learning, retrieved through
  [Europe PMC XML](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11239504/fullTextXML).
  The held-out task trains its rule-input vector while the remaining connections
  stay fixed. Transfer benefit and cost are related to whether a new motif is
  required. Frozen-core/input-only adaptation already has a functional precedent.
- **Lee, Hocker and Savin, public ICLR 2026 submission.**
  [Primary indexed submission](https://openreview.net/forum?id=DyOXbjStzW) and
  [author publication page](https://jaeheon-lee486.github.io/publications/) checked.
  The abstract already concerns reuse/adaptation of slow features and expansion
  of pretrained dynamical scaffolds. The author page says under review; a current
  primary decision and full manuscript were not obtained. Do not describe it as
  an accepted conference paper or promote secondary acceptance/rejection labels.
- **Hummos et al., April 2026 bioRxiv preprint.**
  [Primary text](https://pmc.ncbi.nlm.nih.gov/articles/PMC13060181/), Results 1.3–1.7
  and Methods 3.2–3.5 inspected. NeuraGEM separates rapid latent inference from slow
  learning, tests unsignaled contexts, and models curriculum-dependent failures and
  rescue. Its main inference procedure uses error-based latent updates, including
  BPTT at test time; a learned feedback alternative is studied. Generic discovery
  and early-history trapping are occupied. A systematic initial-weight intervention
  was not identified in these inspected sections; that is not proof of no overlap.
- **Xu et al., Communications Biology, April 2026.**
  [Primary article](https://doi.org/10.1038/s42003-026-09938-8) and
  [PMC results/discussion](https://pmc.ncbi.nlm.nih.gov/articles/PMC13230790/) inspected.
  Pretrained input-driven manifolds transfer with lightweight adaptation in action
  recognition. Activity remains input anchored; removal drives it toward baseline.
  Robust pretrained geometry or adapter transfer alone is therefore insufficient
  novelty and does not establish persistent context memory.
- **Kurtkaya et al., ICML 2025.**
  [Published record](https://proceedings.mlr.press/v267/kurtkaya25a.html) and
  [preprint Results 3.2](https://arxiv.org/html/2502.17433v1) inspected. Task-window
  constraints can change the memory mechanism, so timing, resets and output losses
  must remain controlled. Earlier preprint and published experiment counts differ;
  no count is transferred between versions here.

**Decision.** The broad scaffold/acquired-organization/reuse gap is not established
as novel. Keep initialization as an active axis, with conditional scope for theory
and calibration. A narrower candidate asks whether initial driven dynamics and
experience predict the particular incorrect context-updating rule learned from
identifiable histories. The [candidate specification](../program/NAVIGATION_STUDY_DESIGN.md#15-initialization-dependent-context-updating-candidate-problem)
defines interventions, estimands, baselines, known-answer cases and stop conditions.
It is not an executable or confirmatory protocol. Retaining failures improves the
estimand but does not itself establish novelty. Complete closest-paper methods and
a prospective prediction beyond their mechanisms remain release requirements.
No human specialist review, new trained result or animal validation was obtained.

## Publication-readiness literature audit, 7 November 2026

This scoped review checks candidate contributions, not priority across all literature.
The canonical manuscript is `elife/main_best.tex` according to the rewrite changelog
and handoff; the older bioRxiv source remains unsynchronized.

- [PLOS Computational Biology publication criteria](https://journals.plos.org/ploscompbiol/s/journal-information),
  primary journal policy opened. Requires originality, innovation, importance,
  biological or methodological insight, rigorous methodology and evidence supporting
  the conclusions. Experimental validation is encouraged, not universally required.
  These criteria do not establish acceptance odds or require a count of novelty claims.
- [eLife peer-review model](https://elifesciences.org/about/peer-review), primary
  policy opened. Editorial selection precedes review; reviewed articles are published
  as Reviewed Preprints with assessments of significance and evidence. This is not
  the same post-review accept/reject process as PLOS Computational Biology.
- [Passlack and MacAskill, PLOS Computational Biology, 20 March 2026](https://doi.org/10.1371/journal.pcbi.1014093),
  primary abstract, introduction, task description and experimental-prediction
  sections inspected. Feature-based and outcome-based inference have complementary
  learning limitations; their combination supports distinct contextual representations.
  The model predicts different effects of disrupting supporting input during and after
  learning. Adding outcome supervision, transient cues or context-specific maps is
  therefore insufficient novelty by itself. Their explicit inference architecture
  does not establish the mechanism of retention loss in our recurrent predictor.
- [Keck et al., PLOS Computational Biology, 23 June 2025](https://doi.org/10.1371/journal.pcbi.1013056),
  primary article inspected. Temporal symmetry in local plasticity changes predictive
  representations and generalization. This differs from spatial observational aliasing;
  it is a precedent for linking a learning mechanism to a derived representation and
  to conditions where its benefit changes.
- [Bowler et al., Nature Neuroscience, 3 September 2026](https://doi.org/10.1038/s41593-026-02409-7),
  primary indexed results and discussion inspected. Structured early experience changes
  recurrent dynamics and later generalization, with animal/model comparisons and a
  recurrent-spectrum intervention. Generic curriculum-to-dynamics-to-flexibility claims
  do not distinguish our proposed extension.
- [Secer et al., Nature Communications 2025](https://doi.org/10.1038/s41467-025-63817-0),
  primary full-text results and discussion inspected. State-error correction and
  integration-gain recalibration differ; the explicit-error requirements are conditional
  on the continuous-attractor model class. Testing both processes does not itself
  establish a new mechanism in our networks.

Unresolved contribution: available context is lost or has limited readout accessibility,
but rarity, payoff magnitude, temporal credit assignment and input-dependent dynamics
are not yet separated. The native context-use follow-up was unidentifiable at its fixed
horizon. The proposed correction-source and relevance-switch studies remain exploratory
candidates, not selected or established novel contributions.

One candidate grounded in existing results is to relocate the future context-dependent
consequence while preserving the identifying cue and common probe history. It would
test prospective organization against passive decay and current-view accounts. Prior
task-relevance effects already exist; novelty would require a quantitative prediction,
an identifiable native-use intervention and a biological comparison or explicitly
limited artificial-agent claim. No new experiment or allocation is authorized here.

## Normative extension, checked 2026-10-06

- `still2010causal`: https://arxiv.org/abs/0708.1580, abstract, version revised
  19 August 2010. Source: "causal filtering finds a graded model-complexity
  hierarchy of approximations to the causal architecture." Supports the link
  between predictive modeling and complexity constraints, not an optimality claim
  about the pilot. The finite enumeration in the supplement is derived explicitly.
- `still2009interactive`: https://arxiv.org/abs/0709.1948, abstract and journal
  reference EPL 85 (2009) 28005. Source: "the observer's world model and action
  policy should result in maximal predictive power at minimal complexity."
  Supports the discussion of jointly specified policy and predictive model.
  No empirical number is borrowed from either source.

One entry per borrowed number, quote or close paraphrase in `elife/main_best.tex`. Each entry gives the
source, the exact location, a link, and the date it was checked against the primary text. Earlier
verified quotes (Grieves 2016, Harland 2017, Raju 2024, and others) are recorded in
`../scratch/rewrite/LIT_CHECK_novelty.md` and `../scratch/rewrite/LIT_CHECK_round2.md`.

## smith2019 (added 2026-10-04, Discussion, "The behavioural half of that experiment")

- Source: Smith, Cheek, Sweet, Dudchenko and Wood (2019). Lesions of the head direction cell system
  impair direction discrimination. Behavioral Neuroscience 133(6):602-613.
  DOI https://doi.org/10.1037/bne0000341 (Crossref record checked 2026-10-04).
  Accepted manuscript: http://hdl.handle.net/1893/30037 (text read 2026-10-03; local copy
  `/tmp/hdlesion_lit/smith2019.txt`, not kept in the repository).
- Numbers used: 7 of 12 lesioned rats reached criterion with three compartments, 6 of 12 with four,
  9 of 9 shams. Verbatim (accepted manuscript, Results): "only 7/12 rats in the LMNx group reached
  criterion at the three-compartment stage (p=0.045, Fisher's exact test) and only 6/12 reached criterion
  at the four-compartment stage (p=0.019, Fisher's exact test). All rats (9/9) in the Sham group completed
  the three- and four-compartment stages".
- Geometry used: "compartments arranged at 60o to one another" (Abstract).
- Paraphrase used: "the lesioned rats performed much like intact rats learning the task in compartments
  that all face the same direction". Verbatim (Discussion): "rats with LMN lesions in the current study
  showed remarkably similar performance (in terms of impaired task acquisition) to intact rats attempting
  to learn the odor-location conditional discrimination when all compartments face the same direction
  (Grieves et al., 2016)". The paraphrase drops "remarkably" and keeps the scope "impaired task
  acquisition" implicit; it does not strengthen the claim.

## canatar2021 (added 2026-10-04, Results "What the fold makes learnable" and Methods "Kernel theory")

- Source: Canatar, Bordelon and Pehlevan (2021). Spectral bias and task-model alignment explain
  generalization in kernel regression and infinitely wide neural networks. Nature Communications 12:2914.
  DOI https://doi.org/10.1038/s41467-021-23103-1 (Crossref record checked 2026-10-04).
- Used: Eq. 4 (generalisation error of kernel ridge regression from the kernel eigenvalues and the target
  power per mode), as implemented in `analysis/spectral_learning.py`; equation checked against the PMC
  version (PMC8131612) in the 2026-10-03 session (`LIT_CHECK_round2.md`, section F). No number from the
  paper is quoted.

## bhandari2018 (added 2026-10-04, Results "What the fold makes learnable")

- Source: Bhandari, Russo and Singal (2018). A finite time analysis of temporal difference learning with
  linear function approximation. arXiv:1806.02450 (https://arxiv.org/abs/1806.02450; arXiv record checked
  2026-10-04).
- Used: linear TD converges to the projected (least-squares TD) fixed point. No number from the paper is
  quoted.

## Keinath et al. 2020 (added 2026-10-04, SI section "Slow units and the persistence of the room code";
## plain-text citation, the SI has no bibliography)

- Source: Keinath, Nieto-Posadas, Robinson and Brandon (2020). DG-CA3 circuitry mediates hippocampal
  representations of latent information. Nature Communications 11:3026.
  DOI https://doi.org/10.1038/s41467-020-16825-1 (Crossref record checked 2026-10-04); full text PMC7296021.
- Quote used (truncated at the end, wording unchanged): "reliable remapping was observed when including only
  data recorded at least 5 s since entering the compartment" (verbatim continues "in both CA1 and CA3").
  Spot-checked verbatim 2026-10-03 (`../scratch/rewrite/LIT_CHECK_novelty.md`, section A).
- Paraphrase used: "Mice keep a code for the most recent entryway of a compartment for longer". Verbatim
  basis: "In both CA1 and CA3, only segmentation by the most recent entryway yielded reliable
  representation." Mice, one compartment with two entryways: a different layout from the model's two rooms.

## grieves2016 (quote added 2026-10-04, Introduction paragraph 1)

- Source: Grieves, Jenkins, Harland, Wood and Dudchenko (2016). Place field repetition and spatial learning in a
  multicompartment environment. Hippocampus 26(1):118-134. DOI 10.1002/hipo.22496; full text PMC4745022 (local copy
  read 2026-10-04, `/tmp/hdlesion_lit/grieves2016.txt`, not kept in the repository).
- Quote used: "significantly less place field repetition was apparent." Verbatim sentence: "However, when the same
  compartments were arranged radially, significantly less place field repetition was apparent."
- Paraphrase used: "A separate cohort of rats also took significantly longer to learn to tell the compartments apart
  in the parallel arrangement than in the radial one." Basis (Abstract): "Learning of the odor-location task in the
  parallel compartments was significantly impaired relative to learning in the radially arranged compartments.
  Fewer animals acquired the full discrimination in the parallel compartments compared to those trained in the
  radial compartments, and the former also required many more sessions to reach criterion".

## Citation-check corrections (2026-10-04, v5 rewrite)

Full evidence, with the source sentences, is in `scratch/rewrite/CITATION_CHECK_intro.md` (sections 2 to 4 and the
fetch log in section 6). Local copies of the sources were in `/tmp/citecheck/` and are not kept in the repository.

- **grieves2016** (https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4745022/fullTextXML). Quote now used in the
  Discussion: "directional information derived from the animal's self-motion, and from the overall shape of the
  environment". Verbatim sentence: "These data suggest that directional information derived from the animal's
  self-motion, and from the overall shape of the environment (relative orientation of compartments to one another and
  the corridor), are sufficient to support differential firing between compartments in the radial configuration of the
  environment." The Introduction now says only "credit directional information". Table row: "attributed to self-motion
  and the shape of the environment". Grieves et al. used their own apparatus, so "the same four compartments" as
  Spiers et al. was removed.
- **harland2017** (https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5607353/fullTextXML). (a) The t-tests
  t(10) = 1.06, p = 0.31 and t(5.2) = 3.30, p = 0.021 compare per-animal mean correlations (their Fig. 1C); the
  percentages 65%, 63%, 82%, 44% describe pooled correlations (their Fig. 2A). The text now attaches each test to the
  mean correlations. (b) Lesion extent, new in the text: 62.7% to 100% cell loss in the nuclei; quote "animals with
  larger lesions tended to show more place field repetition in the radial compartments". (c) Source wording "lower
  spatial information (LMN: mean 1.05 b/s ...; Sham: mean: 1.29 b/s ...), higher sparsity (LMN: mean 0.37 ...; Sham:
  mean: 0.32 ...)"; the text now says "higher sparsity" and "b/s, in the source's notation". (d) Harland et al. credit
  the head-direction cell system; the term "self-motion" does not occur in the paper.
- **jeffery2023** (https://pmc.ncbi.nlm.nih.gov/articles/PMC9745873/). Quotes now used: "is a translational
  symmetry, which echoes the translational symmetry of the environment" and "directional information is the prime
  symmetry-breaking cue for place cells". Verbatim sentences: "The repeating of place fields between one environmental
  sub-compartment and the next, in situations where the boxes have the same orientation in the room, is a
  translational symmetry, which echoes the translational symmetry of the environment itself." and "Overall, these
  experiments suggest that directional information is the prime symmetry-breaking cue for place cells, such that in
  similar environments that have the same alignment the cells will produce the same pattern, while in similar
  environments with different alignment they will remap." The "rotational asymmetry" quote was removed: that sentence
  is about head-direction tuning curves, not about field repetition.
- **jacob2017** (https://pmc.ncbi.nlm.nih.gov/articles/PMC5274535/). The analogy for the axis signal is now limited to
  "the within-compartment bidirectional cells ... recorded in dysgranular retrosplenial cortex, in a layout with a
  half-turn symmetry" (true of 70 of 116 bidirectional cells in the source).
- **calton2003** (https://pmc.ncbi.nlm.nih.gov/articles/PMC6740880/). The arena is a cylinder with a cue card. The
  field-count result is a non-significant difference (1.29 in controls, 1.53 after lesion); "no field multiplies" and
  "no multiplication of fields" were replaced by "no significant increase".
- **lachance2024** (https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11399390/fullTextXML). "Entorhinal"
  head-direction cells are "MEC/PaS" cells in the source; the text now says "medial entorhinal cortex and
  parasubiculum". The claim that the authors "name such a shape as necessary future work" was removed: the source
  sentence on future experiments concerns egocentric-bearing cells and the environment centroid.
- **givan2003, li2006, shalizi2001computational, zhang2019causal**. givan2003 (stochastic bisimulation; no use of
  "homomorphism") is no longer cited for symmetry-induced homomorphisms. li2006 is cited only for the model-irrelevance
  abstraction of fully observed decision processes. The "coarsest partition of histories" is attributed to
  shalizi2001computational.
- **stachenfeld2017**. No longer cited for "predict the next observation"; cited for the description of the
  hippocampal code as a predictive map.
- **Bibliography records.** `ravindran2004`: @phdthesis, single author (title page; thesis at
  https://www.cse.iitm.ac.in/~ravi/papers/thesis.pdf). `george2021`: DOI 10.1038/s41467-021-22559-5 added.
  `shalizi2001computational`: issue 3-4, pages 817--879 (Crossref record for DOI 10.1023/A:1010388907793, queried
  2026-10-04 without an e-mail parameter).

## spiers2015 (numbers added 2026-10-04, Discussion, rate-remapping paragraph)

- Source: Spiers, Hayman, Jovalekic, Marozzi and Jeffery (2015). Place field repetition and purely local remapping in
  a multicompartment environment. Cerebral Cortex 25(1):10-25. Full text:
  https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4400414/fullTextXML (fetched 2026-10-04 with curl; tags
  stripped and the passages read directly, with no language model in between).
- Used: "13 of 68 cells kept the same rank order of firing across the four compartments in two baseline sessions,
  against 3 expected by chance". Verbatim: "Firing across the 4 compartments was ranked such that the compartment with
  the peak firing was coded as 1, the next highest as 2, and so on. Of the 68 cells recorded in the repeated-baseline
  conditions, 13 had the same peak rate pattern in the 2 baseline sessions. A binomial test confirmed that 13 matches
  was significantly higher (P < 0.001) than the 3 matches predicted by chance".
- Quote used: "mild in degree compared with previous studies". Verbatim: "However, the effects are mild in degree
  compared with previous studies (e.g., Hayman et al. 2003), and it does not seem that firing rate is a substantial
  marker of global spatial location, though it may provide a modulating influence."
- Not used: the Cohen's d values (0.55 to 0.79) for the peak compartment against the others. The peak compartment is
  selected as the maximum, so these values are not comparable with any model readout.

## bietti2021 (added 2026-10-04, Results, "The spectrum of the code predicts how fast a readout learns")

- Source: Bietti, Venturi and Bruna (2021). On the Sample Complexity of Learning under Invariance and Geometric
  Stability. arXiv:2106.07148 (https://arxiv.org/abs/2106.07148; record checked through the arXiv API 2026-10-04).
- Claim used: for kernels invariant under a group, theory gives a gain in sample complexity equal to the size of the
  group. Basis (abstract): "improvements in sample complexity by a factor equal to the size of the group when using an
  invariant kernel over the group".

## 2026-10-04: hockeimer2023 author list corrected
- Removed "Giocomo, Lisa M." from the author list. Crossref (https://api.crossref.org/works/10.7554/eLife.85599) lists five authors: William Hockeimer, Ruo-Yah Lai, Maanasa Natrajan, William Snider, James J Knierim. Flagged by an external reader.

## 2026-10-04: lachance2024, grid cells in the two-cue experiment
- Quote (https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11399390/fullTextXML): "In addition to HD cells, we
  also recorded 61 MEC/PaS grid cells in the visual landmark experiment, which did not change their firing
  patterns". Supports the Discussion sentence that entorhinal (MEC/PaS) grid cells did not change while
  postrhinal cells became bidirectional. Flagged for checking by a cold reader.

## Standalone study report, checked 2026-10-06

- Reopened https://arxiv.org/abs/0708.1580 and https://arxiv.org/abs/0709.1948.
  Their abstracts support the bounded prior-work connections in `overfolding_study_report.tex`.
  No borrowed numerical result is used.
- https://arxiv.org/abs/2002.10689, title and abstract: establishes the prior
  concept of usable information under computational constraints. The report does not identify
  its fitted cross-entropy scores with that optimized theoretical quantity.
- The Grieves connection is identified as background documented in the existing ledger.
  No new animal number or literature-absence claim is introduced.

## 2026-10-06: four method references added for the SI program sections
- jezek2011: Crossref 10.1038/nature10439 (title, authors, Nature 478:246-249, 2011).
- facco2017: Crossref 10.1038/s41598-017-11873-y (Sci Rep 7:12140, 2017).
- cristianini2002: Crossref 10.7551/mitpress/1120.003.0052 (NIPS 14, pp. 367-374, 2002).
- kornblith2019: arXiv API id 1905.00414 (title and four authors, 2019); cited as the arXiv version.

## 2026-10-06: over-folding Discussion revision

- Shai et al. (2024), primary text: https://arxiv.org/html/2405.15943v1,
  sections 3.2–3.3. Belief-state geometry for RRXOR is recovered by concatenating
  residual streams across layers. This qualifies the comparison with our per-block
  linear probes; it does not establish that our transformer lacks state information.
  Bibliographic metadata checked at
  https://papers.nips.cc/paper_files/paper/2024/hash/8936fa1691764912d9519e1b5673ea66-Abstract-Conference.html.
- Grieves et al. (2016): primary author repository abstract,
  https://www.research.ed.ac.uk/en/publications/place-field-repetition-and-spatial-learning-in-a-multicompartment/.
  Recording and discrimination used separate groups. No within-animal learning curve
  linking discrimination to field separation is claimed here.
- Grieves et al. (2017): author manuscript, pages 8–9, lines 165–169,
  https://discovery.ucl.ac.uk/1571510/1/Grieves_Field%20repetition%20and%20local%20mapping%20in%20the%20hippocampus%20and%20medial%20entorhinal%20cortex.pdf.
  The review already proposes that discrimination learning can yield more distinct
  compartment fields. Credit this prediction rather than claim priority.
  Source snapshot: cpu-angad `~/symm/results/manuscript_overfold_revision/grieves2017.pdf`.
  Local PDF text inspection confirmed the passage after the web reader timed out.
- Spiers et al. (2015): https://pmc.ncbi.nlm.nih.gov/articles/PMC4400414/ and
  https://academic.oup.com/cercor/article/25/1/10/363850.
  Repetition coexists with rate-based compartment discrimination. The revision treats
  animal over-folding as a hypothesis; it does not infer complete population identity
  loss or assert an animal ideal-observer ceiling from the doorway alone.
- No new borrowed numerical result enters this revision.

## 2026-10-06: fixed points of the group action

Checked the orbit–stabilizer result in the University of Maryland lecture notes,
Theorem 3.107 and Corollary 3.108:
https://www.math.umd.edu/~pbrosnan/notes/ugalg/sect0035.html.
The orbit is in bijection with cosets of the stabilizer. The Methods clarification
uses the manuscript's posterior-invariance argument conditional on that orbit:
the bound is the reciprocal of its number of distinct positions. A singleton
orbit has no positional ambiguity from the symmetry. The stated free-action
theorem is preserved, with its assumption now explicit in the Results statement.

## 2026-10-18: experimental settings inspired by compression, modular reuse, and replay

These sources motivate experimental settings in `experiments/`. No borrowed empirical number,
quotation, or figure enters the manuscript. The eLife and bioRxiv sources are unchanged by this work.

- Whittington, Dorrell, Ganguli, and Behrens, primary abstract:
  https://arxiv.org/abs/2210.01768v2. The theory relates nonnegativity and energy constraints to
  disentanglement. Our finite entropy-cost reference does not implement those constraints and
  cannot claim the same result. Checked the abstract; no general theorem applicability is asserted.
- Marzen and Crutchfield, primary abstract: https://arxiv.org/abs/1412.2859.
  Predictive rate-distortion compresses predictive state information. Our calculation instead
  enumerates deterministic encoders of a declared resolved-state finite process. It does not
  infer causal states or establish optimality for the maze networks.
- Marton, Gagnon, Lajoie, and Rajan, primary abstract:
  https://arxiv.org/abs/2105.14108v2. Their model reuses pretrained recurrent modules across tasks.
  Our cue-conditioned frozen-code assay tests a narrower transfer/interference question; it does
  not reproduce MoLaP or demonstrate learned modular dynamics.
- Levenstein author research account:
  https://www.levensteinlab.org/research-1/hippocampusfromcircuitstodynamics.
  The account describes predictive recurrent models of hippocampal representation and replay.
  Full bioRxiv access failed during the agent's source check. The existing repository recurrence
  supplies the implementation reference and feeds predicted views back into the network. The new
  wrapper preserves that mode. No equivalence to zero-view replay with adaptation is claimed.
- Official API guidance checked before implementation: https://docs.python.org/3/library/argparse.html,
  https://docs.pytest.org/en/stable/how-to/usage.html,
  https://scikit-learn.org/stable/common_pitfalls.html, and
  https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html.
  Existing renderer, action encoding, readout conventions, and recurrence were inspected before reuse.

## 2026-10-18: scientific interpretation of the trained cue-aware pilot

Primary abstracts were rechecked for `RESULTS_AND_IDEAS.md` 10.8:
https://arxiv.org/abs/2210.01768v2 and https://arxiv.org/abs/2105.14108v2.
The former describes nonnegativity and energy constraints; our pilot applies neither constraint.
The latter describes reuse of pretrained recurrent modules; our dense core has no module intervention.
The author research account was also rechecked:
https://www.levensteinlab.org/research-1/hippocampusfromcircuitstodynamics.
It motivates predictive recurrence and replay. It does not validate our decoder or establish biological equivalence.
No borrowed empirical number, quotation, or figure enters this interpretation.

Official MSE documentation informed the recount:
https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_squared_error.html.
Pilot numbers come from archived raw rows, not these sources.
Their scripts, hashes, final CSVs, complete verification records, and selected claim audit are in
`attempt_02/scientific_interpretation_v1.tgz` under the campaign prefix in `RESULTS_AND_IDEAS.md` 10.8.
The cue-only baseline is post hoc. The lag bins are exploratory. Neither changes the registered primary comparison.

## 2026-10-18: central symmetry contribution planning

These sources support the prospective plan in `RESULTS_AND_IDEAS.md` section 10.9.
No borrowed empirical number or figure enters the manuscript through this amendment.
Short excerpts below identify the passages checked. Proposed experiments remain proposals.

- Richards et al., *A deep learning framework for neuroscience*, accepted author manuscript:
  https://spiral.imperial.ac.uk/bitstreams/e27712c0-c693-4554-9c86-d6abdca7df75/download.
  Checked the component definitions on manuscript pages 6–7.
  Exact excerpt: “Learning rules describe how the parameters in a model are updated.”
  Supports separating objectives, parameter updates, and architecture.
  This is a framework article, not evidence that a particular objective causes room-memory loss.
- Márton et al., *Efficient And Robust Multi-Task Learning In The Brain With Modular Latent Primitives*:
  https://arxiv.org/html/2105.14108v2, sections 3.1 and 3.4.
  Exact excerpt: “recurrent weights remain aplastic”.
  The task-training phase freezes recurrence and trains task-specific input and output weights.
  Supports reusable pretrained recurrent primitives as prior work.
  It does not establish spontaneous modularity in our dense predictive networks.
- Levenstein et al., *Sequential predictive learning is a unifying theory for hippocampal representation and replay*:
  https://www.biorxiv.org/content/10.1101/2024.04.28.591528v1.
  Checked the indexed primary abstract; direct full-text opening returned `Internal Error`.
  Exact excerpt: “spatially tuned cells, which robustly emerge from all forms of predictive learning, do not guarantee”.
  The abstract connects recurrent, head-direction-informed sequence prediction to offline simulation.
  Use this source for that prior contribution, not unverified details of its generation methods.
  It is distinct from the Neuron article *Predictive sequence learning in the hippocampal formation*.
- Peyrache et al., *Internally organized mechanisms of the head direction sense*:
  https://pubmed.ncbi.nlm.nih.gov/25730672/, primary abstract.
  Exact excerpt: “The temporal correlation structure of HD neurons was preserved during sleep”.
  Supports internally organized head-direction population activity across brain states.
  Does not establish retention of room identity, room-specific hippocampal replay, or equivalence to our network generation.
- Viejo and Peyrache, *Precise coupling of the thalamic head-direction system to hippocampal ripples*:
  https://pubmed.ncbi.nlm.nih.gov/32433538/, primary abstract.
  Exact excerpt: “are set in stable directions immediately before SWRs”.
  Supports measured head-direction stability before hippocampal sharp-wave ripples.
  Does not establish a causal direction signal controlling decoded hippocampal trajectory content.
- Sun et al., *Learning produces an orthogonalized state machine in the hippocampus*:
  https://www.nature.com/articles/s41586-024-08548-w, section comparing CSCG and neural networks, near Figure 4.
  Exact excerpt: “achieved high accuracy in predicting next sensory inputs without developing the orthogonalized representations”.
  Supports accurate prediction without the measured animal-like orthogonalization in the tested conventional networks.
  Softmax and other explicitly encouraged solutions qualify that result.
  This is close prior work; prediction without separated latent-state activity is not our general novelty claim.
- Raju et al., *Space is a latent sequence: A theory of the hippocampus*:
  https://pubmed.ncbi.nlm.nih.gov/39083616/, primary abstract.
  Exact excerpt: “mapping aliased egocentric sensory inputs to unique contexts”.
  Supports latent higher-order sequence learning and context inference as prior work.
  The primary abstract does not verify every identical-room mechanism attributed to this paper in historical agent notes.
- Marzen and Crutchfield, *Circumventing the Curse of Dimensionality in Prediction: Causal Rate-Distortion for Infinite-Order Markov Processes*:
  https://arxiv.org/abs/1412.2859, primary abstract and linked HTML.
  Exact excerpt: “casting predictive rate-distortion objective functions in terms of the forward- and reverse-time causal states”.
  Supports prior theory of predictive compression.
  Our finite encoder enumeration and neural assays do not establish optimal causal-state compression in the maze process.

Internal evidence checked against current source text: `elife/main_best.tex` section `sec:overfold`
and retention Methods; `elife/supplementary.tex` table `si:tab:swap` and paragraph
`Predictive value and interventions`; `overfolding_study_report.tex` planned controls.
The planning amendment preserves failed swap predictions and failed prediction-specificity controls.
It does not treat copied historical numbers as a fresh raw-data recount.
The current `map_dynamics/registries/preparation.yaml` records the expanded campaign's output-only freezing defect.
The prospective transfer comparison remains unavailable for those failed arms.

## 2026-10-18: causal follow-up implementation and transport

The owner authorizes execution of the prospective central-paper plan.
The new source and run records remain separate from the original campaigns.
PyTorch checkpoint documentation was inspected before adapting endpoint weights:
https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html.
The continuation resets the optimizer in every branch; it does not reconstruct missing historical optimizer state.
The corrected transfer adapter enables the actual output module's parameters rather than filtering aliased parameter names.
Focused AWS gradient and update checks supply the implementation evidence; documentation alone does not establish that correction.

The managed worker follows systemd's documented service and resource-limit interface:
https://www.freedesktop.org/software/systemd/man/latest/systemd-run.html.
S3 transport follows the documented presigned-request interface:
https://docs.aws.amazon.com/boto3/latest/guide/s3-presigned-urls.html.
The first attempt fails with `SignatureDoesNotMatch`.
Python's Request documentation explains the implicit content type when data is supplied:
https://docs.python.org/3/library/urllib.request.html#urllib.request.Request.
A same-URL request with the signed empty header succeeds.
The recovery explicitly signs and sends `application/gzip`; the original failed attempt remains archived.
Exact commands and responses belong to `map_dynamics/registries/preparation.yaml -> symmetry_causal_followup`.
These are implementation and transport facts, not new empirical neuroscience findings.

## 2026-10-18: causal follow-up evaluation

The registered balanced-accuracy definition follows scikit-learn's primary documentation:
https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html.
The seed mean follows NumPy's documented arithmetic mean:
https://numpy.org/doc/stable/reference/generated/numpy.mean.html.
These documentation sources define operations; they supply no empirical neuroscience number.

All new empirical values in `RESULTS_AND_IDEAS.md`, section “Evaluated results, 18 October 2026”, trace to the AWS artifact
`/var/tmp/manas-symmetry-causal-20261018/analysis/evaluation_summary.json` and its archived `analysis/summarize.py` source.
The canonical preparation registry records exact commands, source hashes, raw-check evidence, archive objects, and all denominators.
The probability-warning audit is command `a4bb843c-883e-43c5-b98c-c602ba3a7eba` on the existing AWS host.
The summary preserves all continuation seeds, all decoder fits, and original transfer failures.
The reported standard deviation is across network seeds, not across individual states or paths.


## Environment, memory, and behavior synthesis, checked 31 October 2026

Applies to the integrated section of `overfolding_study_report.tex`, not a rewrite of the main paper.
The literature search was targeted rather than systematic. Verification limitations remain explicit.

- **Grieves2016**: [Place field repetition and spatial learning in a multicompartment environment](https://pmc.ncbi.nlm.nih.gov/articles/PMC4745022/). Evidence: "For practical reasons, different animals were used in the recording experiments and in the behavioral studies". Boundary: Not exact information-theoretic indistinguishability or same-animal causal mediation. Do not claim all animals can never learn parallel rooms. Verification: Primary full text indexed in search, PubMed and publisher DOI verified; direct PMC retrieval challenged.
- **Harland2017**: [Lesions of the Head Direction Cell System Increase Hippocampal Place Field Repetition](https://pmc.ncbi.nlm.nih.gov/articles/PMC5607353/). Evidence: "place field repetition was observed in both parallel and radial compartments". Boundary: This paper does not itself establish the full downstream behavioral-learning chain; a lesion is not equivalent to deleting a signal in an artificial RNN. Verification: Indexed primary full text and publisher-hosted PDF metadata verified.
- **Fuhs2005**: [Influence of path integration versus environmental orientation on place cell remapping between visually identical environments](https://pubmed.ncbi.nlm.nih.gov/15958602/). Evidence: "none of the fields in this experiment remapped in the same-orientation condition". Boundary: Small study; not a general absence-of-memory result and not proof every symmetric environment must fold. Verification: Primary PubMed abstract read.
- **Aghajan2015**: [Impaired spatial selectivity and intact phase precession in two-dimensional virtual reality](https://pubmed.ncbi.nlm.nih.gov/25420065/). Evidence: "Selectivity to space and distance traveled were greatly enhanced in VR tasks with stereotypical trajectories.". Boundary: Not evidence all VR abolishes maps; setup and available cues differ across studies. Verification: Primary abstract read; author primary PDF indexed.
- **Aronov2014**: [Engagement of neural circuits underlying 2D spatial navigation in a rodent virtual reality system](https://pmc.ncbi.nlm.nih.gov/articles/PMC4454359/). Evidence: "supports 2D navigation by allowing animals to rotate and walk in any direction". Boundary: Differences across VR studies are not an isolated causal comparison of one cue; grid scale differed from real-world values. Verification: Primary abstract, full-text indexed methods and author PDF verified.
- **Ravassard2013**: [Multisensory control of hippocampal spatiotemporal selectivity](https://pubmed.ncbi.nlm.nih.gov/23641063/). Evidence: "distal visual and nonvestibular self-motion cues are sufficient to provide selectivity". Boundary: The manipulation changes multiple sensory inputs; do not assign the entire difference to vestibular signals alone. Verification: Primary PubMed abstract and author PDF indexed.
- **Sun2025**: [Learning produces an orthogonalized state machine in the hippocampus](https://pmc.ncbi.nlm.nih.gov/articles/PMC11964937/). Evidence: "achieved high prediction accuracy but did not naturally produce orthogonalized representations". Boundary: Does not establish the brain implements Baum-Welch or CSCG exactly. Reward experiences are part of learned sequences; reward necessity remains an open experimental question. Verification: Primary full text indexed and PubMed metadata verified.
- **Chiossi2025**: [Learning reshapes the hippocampal representation hierarchy](https://pmc.ncbi.nlm.nih.gov/articles/PMC11929462/). Evidence: "the hierarchy of the representations in the hippocampus could be altered locally via learning, according to the task demand". Boundary: Decoding and correlation with learning do not prove a downstream circuit uses that exact decoder. Direction persisted despite irrelevant reward-direction associations. Verification: Primary full text indexed and author-hosted paper read.
- **Krishnan2022**: [Reward expectation extinction restructures and degrades CA1 spatial maps through loss of a dopaminergic reward proximity signal](https://pmc.ncbi.nlm.nih.gov/articles/PMC9636178/). Evidence: "changes in place cell activity occurring as animals stop licking and not immediately following reward removal". Boundary: Not complete erasure; artificial report-loss withdrawal is a different intervention. Verification: Primary full text indexed, publisher and author PDF verified.
- **BrombergMartin2009**: [Midbrain dopamine neurons signal preference for advance information about upcoming rewards](https://pmc.ncbi.nlm.nih.gov/articles/PMC2723053/). Evidence: "the choice of information has no influence on the reward outcome". Boundary: Information about reward is not generic information gain, nor direct evidence for mouse navigation curiosity or causal dopamine generation of the preference. Verification: Primary full text indexed and abstract read.
- **Dangelo2017**: [Role of the medial prefrontal cortex and nucleus accumbens in an operant model of checking behaviour and uncertainty](https://pubmed.ncbi.nlm.nih.gov/29900415/). Evidence: "Uncertainty about which lever is reinforced can be reduced using the light-cue information". Boundary: An operant checking task is not hippocampal spatial-map evidence. Lesions affect multiple computations; excessive checking is not automatically optimal epistemic control. Verification: Primary PubMed abstract and publisher full text read.
- **Benquet2026**: [Visual uncertainty and task demands shape active sensing strategies in mice](https://pmc.ncbi.nlm.nih.gov/articles/PMC13388018/). Evidence: "They move to acquire new views of the visual scene to overcome visual uncertainty and perform the task more accurately.". Boundary: No hippocampal neural mechanism or curiosity-without-extrinsic-reward demonstration. Water reward trained the discrimination. Older PMC13320795 is preprint, not final citation. Verification: Published-version metadata from PubMed42379160; primary indexed final text and full preprint methods read.
- **Pathak2017**: [Curiosity-driven Exploration by Self-supervised Prediction](https://proceedings.mlr.press/v70/pathak17a.html). Evidence: "curiosity as the error in an agent’s ability to predict the consequence of its own actions". Boundary: Game benchmarks, not animal-mechanism validation. Pixel error, information gain, novelty and learning progress are different objectives. Verification: Primary proceedings abstract read.
- **Burda2019**: [Large-Scale Study of Curiosity-Driven Learning](https://arxiv.org/abs/1808.04355). Evidence: "We demonstrate limitations of the prediction-based rewards in stochastic setups.". Boundary: No theorem that every intrinsic reward prevents folding or preserves memory; effect depends on representation and policy. Verification: Primary abstract and author project page identifying ICLR2019 verified.

The root README Grieves DOI was corrected to 10.1002/hipo.22496. The main bibliography already used that DOI.
Computational sources on bisimulation, predictive models, and intrinsic objectives retain their primary links in the report bibliography.
No claim that the mouse active-sensing experiment demonstrates reward-free curiosity is made.

## Physics and circuit extension, checked 31 October 2026

Applies to section 6 of the maintained report. This was targeted primary-source research, not a
systematic literature review. Twelve papers, short excerpts, metadata, assumptions, and project
implications are recorded in `outputs/environment_memory/physics_literature.json`. Eleven
bibliography entries were added; the existing Levenstein preprint supplies the twelfth source.

- [Krishna et al., ICLR 2024](https://arxiv.org/html/2505.17003v1): a sufficient denoising/reactivation mechanism, with stationary-input/constant-policy assumptions. The theoretical correspondence concerns stationary occupancy rather than full temporal-transition fidelity. The density/current counterexample is a new mathematical inference about this limitation, not a reported finding of their paper. The arXiv deposit is from 2025.
- [Goldman 2009](https://pmc.ncbi.nlm.nih.gov/articles/PMC2674525/) and [Ganguli et al. 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC2596211/): sequential/nonnormal memory, cue alignment, and noise motivate finite-time input-output tests; these are constructive model theories, not identification of the present network mechanism.
- [Rajan et al. 2010](https://doi.org/10.1103/PhysRevE.82.011903): input-dependent stability in a specified random rate-network ensemble. It does not establish a cognitive-map critical point.
- [Mastrogiuseppe and Ostojic 2018](https://doi.org/10.1016/j.neuron.2018.07.003) and [Rajan et al. 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4824643/): structured recurrent computation and cooperation of drive with recurrent interactions. Neither low-dimensional activity nor a fitted sequence uniquely identifies wiring.
- [Saxe et al. 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6561300/): exact learning-mode differentiation under deep-linear assumptions. Learning-time transitions are not automatically neural-time attractor bifurcations.
- [Huang et al., NeurIPS 2025](https://arxiv.org/html/2410.03972v3): task success can coexist with different internal solutions across trained RNNs. The empirical relationships are model-family dependent.
- [Perich et al., Neuron 2026](https://doi.org/10.1016/j.neuron.2026.07.016): CURBD is now peer-reviewed, online 7 August 2026. Inferred directed population interactions need not be causal or synaptic. This updates the older preprint status.
- [Burgess et al. 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC5017916/) and [Livneh et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5577930/): internal state can modulate responses to presented learned cues; the latter adds specific pathway interventions. They do not establish hunger-dependent hippocampal map rewriting or a universal gain mechanism.
- [Levenstein et al. 2024](https://www.biorxiv.org/content/10.1101/2024.04.28.591528v2): remains a preprint as checked against the bioRxiv publication-link metadata. Geometric tuning, autonomous sequences, and useful delayed behavior require separate tests.

## Representational geometry methods, checked 31 October 2026

Section7 uses eight verified primary methods sources, recorded with full-text scope, excerpts,
assumptions and project-specific tests in `outputs/environment_memory/geometry_literature.json`.
The research was targeted rather than systematic. Seven bibliography entries were added; the
existing Stachenfeld citation supplies the eighth source.

- [Stachenfeld2017](https://doi.org/10.1038/nn.4650): policy-dependent successor geometry supplies a reference, not proof that these sensory predictors learn an SR. The new doorway calculation is our exact construction with privileged analyst targets.
- [Coifman and Lafon2006](https://doi.org/10.1016/j.acha.2006.04.006): diffusion geometry depends on kernel and density normalization. A neural-neighborhood walk is not automatically a behavioral transition operator.
- [Kriegeskorte et al.2008](https://doi.org/10.3389/neuro.06.004.2008): RDM comparison relates matched condition structure without identifying corresponding neurons; resemblance does not establish causal mechanism.
- [Kornblith et al.2019](https://proceedings.mlr.press/v97/kornblith19a.html): CKA and invariance properties. Global gain is removed by the comparison and must be measured separately.
- [Williams et al.2021](https://proceedings.neurips.cc/paper/2021/hash/252a3dbaeb32e7690242ad3b556e626b-Abstract.html): shape metrics factor out prespecified transformations; permissive alignment can remove meaningful deformation and needs held-out evaluation.
- [Gardner et al.2022](https://doi.org/10.1038/s41586-021-04268-7): toroidal grid-module topology across environments and sleep. Persistence uses preprocessed population/neighborhood geometry, not the final display coordinates. Topology alone does not uniquely identify circuitry or equal arena topology.
- [Bernardi et al.2020](https://doi.org/10.1016/j.cell.2020.09.031): abstraction is operationalized by generalization to withheld conditions. Parallelism does not guarantee CCGP; trial holdout alone is insufficient.
- [Sussillo and Barak2013](https://doi.org/10.1162/NECO_a_00409): fixed/slow points and local dynamics can explain trajectories when their approximations are validated. State-cloud alignment does not establish vector-field equivalence.

## Experience, initialization, and field development (1 November 2026)

These sources inform the active study in `program/PROGRAM.md`. They do not turn the
new range-sensor pilot into an animal-data fit or a validated biological circuit.

- [Huszár et al. 2022](https://www.nature.com/articles/s41593-022-01138-x), primary publisher
  abstract checked: birthdated CA1 populations differ in connectivity, coactivity and assembly
  dynamics. This supports developmental constraints on the starting circuit. It does not
  map a random initialization seed or an identity matrix to an animal's developmental state.
- [Priestley et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9233041/), *Signatures of
  rapid plasticity in hippocampal CA1 representations during novel experiences*, primary
  summary/method passages checked through indexed PMC text; direct PMC opening encountered
  a browser challenge. Novelty-associated field-formation dynamics motivate onset, field
  shift and amplitude measurements. These are correlates compatible with BTSP, not an
  identification of the current RNN learning rule.
- [Vaidya et al. 2025](https://www.nature.com/articles/s41593-025-01986-3), primary abstract
  checked: chronic CA1 tracking during learning reveals increasing stable-field representation
  and evidence of plasticity during formation and later retrieval. Stable fields therefore
  do not automatically imply permanently fixed synaptic weights. The artificial pilot does
  not measure biological days or reproduce this longitudinal experiment.
- [Breffle et al. 2024](https://elifesciences.org/articles/93981), version of record checked,
  including LIF equations, clustered connectivity, inputs and the stated absence of
  experience-dependent plasticity. Generic clustered dynamics can generate fields/preplay;
  this is a preconfigured-circuit control rather than a demonstration of learning them.
- [Bono et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10019888/), primary title,
  publication metadata and abstract checked: a spiking plasticity model learns predictive
  successor structure. This motivates an explicit spiking learning-rule comparison, not a
  claim that spiking neuron substitution inherits our sensory-prediction mechanism.
- Levenstein et al.'s sequential-prediction preprint remains covered by the prior ledger
  and the archived source-verification notes. Fresh full-text requests returned access errors.
  No new claim about the authors' initialization conclusions is attributed from those errors.
  The initialization audit instead reads our inherited constructor, initialization module,
  experiment source, and saved spectra directly.

## Initialization dynamics and temporal credit (1 November 2026)

- [Schuessler et al., arXiv:2006.11036v4](https://arxiv.org/abs/2006.11036), primary abstract
  checked on 1 November: gradient learning on low-dimensional tasks can produce low-rank
  recurrent changes. A linear-RNN calculation explains accelerated learning from random
  connectivity in that setting. This motivates measuring the learned change separately
  from the initial matrix. It does not establish a universal low-rank law or spatial-map
  emergence in the present nonlinear predictor. Full derivations were not reverified here.
- [Mastrogiuseppe and Ostojic, Neuron 2018](https://arxiv.org/abs/1711.09672), primary abstract
  and journal metadata checked: random plus low-rank connectivity gives a tractable link
  between connectivity, low-dimensional dynamics and computations in the studied class.
  This informs proposed structured priors; the unrestricted trained networks are not
  assumed to satisfy the theory's model assumptions.
- [Bellec et al., arXiv:1901.09049v2](https://arxiv.org/abs/1901.09049), primary abstract
  checked: online eligibility traces combined with learning signals approximate temporal
  credit in recurrent spiking networks. This supports a distinct future eligibility-rule
  comparison. Detaching the previous state in the present rate RNN is not e-prop or a
  biologically local plasticity rule. The related 2020 Nature Communications publisher
  page (doi:10.1038/s41467-020-17236-y) returned an identity-provider redirect, so no claim
  of newly verified full journal methods is made.

The current sRSA/dynamics characterization and paired later-learning intervention are
project measurements, not methods first introduced by this project. The proposed
contribution is to distinguish map acquisition, circuit change and settling under matched
initial circuits and experience, with operational failure criteria preserved.

## Width and principled circuit priors (1 November 2026)

The owner replaces the 48-unit GPU draft with a 500-unit primary study and explicit
1,000/10,000-unit scale comparisons. The following are primary-source motivations, not
claims of implemented reproductions or universal optimal initialization.

- [Le, Jaitly and Hinton 2015](https://arxiv.org/abs/1504.00941), author abstract verified:
  identity/scaled-identity recurrent initialization is studied for ReLU long-dependency
  tasks. The result does not transfer unchanged to the pRNN's normalized recurrent cell.
- [Henaff, Szlam and LeCun 2016/2017](https://arxiv.org/abs/1602.06662), primary abstract
  verified: constructed memory solutions clarify the effect of orthogonal/unitary
  initialization or constraints. Initial orthogonality and enforced orthogonality differ.
- [Mastrogiuseppe and Ostojic 2018](https://arxiv.org/abs/1711.09672), primary abstract and
  official supplementary-code repository checked: random-plus-low-rank circuitry relates
  connectivity geometry to dynamics. It motivates explicit input-alignment controls.
- [Song, Yang and Wang 2016](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1004792),
  primary publisher abstract and Dale-constraint passages checked: constrained positive-rate
  E/I networks can be trained for cognitive tasks. This is an architecture/plasticity
  constraint, not merely an initial weight distribution. No hippocampal cell ratio is inferred.
- [Rajan and Abbott 2006](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.97.188104),
  primary abstract checked: E/I column structure changes applicable random-matrix spectral
  results. Raw spectra alone do not establish nonlinear driven stability or map formation.
- [Breffle et al. 2024](https://elifesciences.org/articles/93981), existing full-method ledger
  retained; current primary title/abstract/version checked: clustered circuit dynamics
  motivate a preconfigured-field control rather than a learned-map inference.
- [Burak and Fiete 2009](https://pmc.ncbi.nlm.nih.gov/articles/PMC2632741/), indexed primary
  abstract checked; direct PMC opening encountered a challenge: constructed attractor
  models support velocity/heading-driven grid path integration. Full implementation details
  remain to be reread before replication. A supplied attractor structure is a positive
  mechanistic reference, not evidence of map emergence through training. Periodic grid
  tuning need not meet an Euclidean place-map sRSA threshold.

GPU memory-bandwidth context is verified against NVIDIA's L4 product page (300 GB/s) and
A100 40 GB PCIe product brief (up to 1,555 GB/s). These specifications are not measured
training speed. Live Vast quotes are offers at a search time, not reservations or invoices.

## Levenstein and Abrate methods audit (1 November 2026)

Question: which published manipulations distinguish initial circuitry, developmental
experience and predictive learning, and which of those have we actually implemented?
Scope: primary-paper/code inspection and existing-project comparison; no training or
cloud launch. Proposed controls are not results.

- **SUPPORTED, Levenstein source ledger.** The existing full-text verification in
  `scratch/rewrite/lit_20261015/fold_lit/01_levenstein_prnn.md` records the
  [v2 preprint](https://www.biorxiv.org/content/10.1101/2024.04.28.591528v2.full).
  Spatially tuned cells alone did not establish an attractor map or replay. Recurrence,
  head-direction input and multi-step prediction were discriminating factors in the
  tested models. Their discussion explicitly proposes structured initializations and
  multiple continuously learned environments. Fresh bioRxiv fetching failed this turn;
  retain the earlier verified-text scope rather than claiming a fresh full-text read.
- **MEASURED, our implementation.** `training/train.py` specifies 500 units, 80,000
  optimizer updates, batch eight, RMSprop and a custom normalized ReLU pRNN. Its header
  states epsilon 1e-8 while the executable constant is 1e-6. This discrepancy remains
  unresolved against the original methods. The recent 48-unit local model is a
  different pilot, not a faithful reproduction of either paper. A search of project
  Python, YAML, JSON and Markdown found Abrate literature notes, not an implementation
  of his released developmental training protocol.
- **SUPPORTED, Abrate paper plus code.** [Published ICLR paper](https://openreview.net/pdf/d2ccbea0b31dc4a641c407832fa9b9132a0f1564.pdf),
  pp.4–5, Table A3 p.17, and
  [code pinned to 7806f54](https://github.com/marcoabrate/movement2cogmaps/tree/7806f54e62c01f0a0921aa7e1a6fd399f3d10eee):
  one 500-unit sigmoid recurrent layer, a linear image decoder, next-image absolute
  prediction error, RMSprop, 1,500 epochs per main stage and nine-step truncated BPTT.
  Short paper anchors: “500 hidden units”; “9-timestep windows”; “1,500 epochs”.
  `run_paper_training.sh` passes previous stages through `--pretrained_behav`;
  `utils/trainer.py` copies their weights into a model with a new optimizer.
  `architectures/recurrent/training.py` carries hidden activity between windows and
  detaches its gradient. `architectures/rnn_core.py` uses default PyTorch Linear
  initialization, without custom recurrent structure. Parent inspection confirmed
  these source-level claims independently of the paper audit.
- **SUPPORTED, information channels.** The baseline concatenates grayscale panoramic
  images, Cartesian velocity and rotational motion. Simulation saves
  `agent.history['vel']` directly; no body-frame rotation was found in this pipeline.
  Do not describe the motion input as scalar egocentric speed. Preprocessing min–max
  normalizes each trajectory before subsampling. The separate adult-plus-grid model
  supplies position-derived grid activity to initialize hidden state. It is not
  evidence that grid fields emerge from the baseline learning objective.
- **SUPPORTED WITH LIMITS, developmental interpretation.** Paper section 3.3 reports
  that reverse adult-to-crawl training immediately produces spatial representations.
  This does not establish a requirement for ascending developmental order. The supplied
  reverse-order commands use 2,500 epochs per stage, unlike the main 1,500. Rate-of-change
  controls alter subsampling, batch streams and optimizer updates together. The
  released shell retains default model seed one; independent trained-network
  replication counts were not established. These limitations prevent treating every
  published contrast as an exposure- and optimizer-matched causal estimate.
- **INFERRED, training-unit arithmetic.** Conditional on the declared 7,200 raw frames
  per trajectory, stride ten and 17 training trajectories, all phase-offset subsamples
  yield 170 streams. The dataset length is 720 divided by nine, minus one, giving 79
  updates per epoch and 118,500 updates per main stage. This is code-derived arithmetic,
  not a measured training run or a universal minimum. Paper counts for test sequences
  disagree between the main text and Appendix E; inspect actual data before a runtime
  estimate or exposure match. Do not equate epochs, recurrent timesteps, new physical
  experience and optimizer updates.
- **SUPPORTED, related experience/policy study.** [Shilova et al. 2026 preprint](https://arxiv.org/html/2605.27929v1),
  sections 3–6 and Appendix A.2–A.4: a 64-dimensional GRU state and 16-dimensional
  stochastic transition latent predict abstract maze nodes and reward. The authors
  vary information-seeking versus reward-driven action selection and analyze latent
  geometry. Information gain affects policy, not the training loss. Mouse trajectories
  train separate models; section 7 explicitly says no simultaneous neural comparison.
  This motivates a policy-generated-experience contrast, not a claim that mouse neural
  geometry was measured or that visually ambiguous localization was solved.
- **SUPPORTED, related structured circuit.** [Wang et al. 2026 preprint](https://arxiv.org/html/2605.21356v1),
  sections S.1–S.2 and Table S1: sensory-driven and recurrent-driven populations of
  1,024 units each, softplus rates, fixed Dale signs, spectral-radius-normalized
  initialization and homeostatic synaptic scaling. Their masked sensory-prediction
  model tests grid/place co-emergence. These are maintained architectural and learning
  constraints, not an isolated initialization intervention. The parameter sweep uses
  one distinct seed per configuration, not repeated seeds for every configuration.

Proposed contribution: distinguish initial connectivity from prior learned experience,
then test their interaction with movement statistics using matched histories and fixed
held-out assays. Acquisition, field reliability, perturbation recovery, runtime memory
and forgetting require separate estimators. No biological mechanism or new result is
established by this methods comparison.

## Initialization rationale review (1 November 2026)

Review scope: assess whether the proposed initializations implement a meaningful
computational or physiological hypothesis before specifying another run allocation.
The review separates numerical conditioning, prior circuit computation, prior learned
experience, initial activity and permanently enforced architectural constraints.
Evidence strategy: inspect the actual normalized recurrent cell and original proposal;
check primary circuit-dynamics, predictive-learning and hippocampal-development sources;
compare independent advisory analyses without attributing them to the named scientists.
Acceptance: identify what each initialization changes, what a result would resolve,
which conclusions remain confounded, and what would make the question scientifically
discriminating. No training, replacement campaign or paid launch is part of this review.

Primary evidence checked during the review:

- **SUPPORTED.** [Rajan, Harvey and Tank 2016](https://arxiv.org/abs/1603.04687),
  author abstract: sequences propagate through “cooperation between recurrent synaptic
  interactions and external inputs”. The study starts from largely random circuitry
  and changes a subset of connections. This supports studying the driven computation;
  it does not require prewired sequence topology or identify our spatial-map mechanism.
- **SUPPORTED.** [Mastrogiuseppe and Ostojic 2018](https://arxiv.org/abs/1711.09672),
  author abstract: the framework determines connectivity needed to “implement specific
  computations”. Low rank is a model class, not a sufficient specification of which
  computation a proposed initialization implements. Transferring its interpretation
  to our normalized cell requires a model-specific argument and functional measurements.
- **SUPPORTED.** [Schuessler et al. 2020/2021](https://arxiv.org/abs/2006.11036),
  author abstract: “accelerated learning in the presence of random initial connectivity”.
  This is demonstrated in their analytically tractable setting. Initialization-dependent
  acquisition speed is therefore not a new general claim, nor proof of an animal prior.
- **SUPPORTED.** [Peyrache et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4376557/),
  abstract: “temporal correlation structure of HD neurons is preserved during sleep”.
  This supports internally organized dynamics in the head-direction circuit. It is
  neither a demonstration of innate CA1 place connectivity nor proof that organization
  was independent of all previous experience. The parent directly checked the passage.
- **SUPPORTED.** [Huszar et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC10807234/),
  abstract: “Neurons of the same birthdate displayed distinct connectivity, coactivity
  across brain states and assembly dynamics.” The study provides a physiological basis
  for developmental constraints on pre-exposure organization, not for eight recurrent
  modes or the proposed numerical coefficients. Parent checked abstract and discussion.
- **SUPPORTED WITH SCOPE LIMIT.** [Farooq and Dragoi 2024](https://www.nature.com/articles/s41467-024-52758-9),
  indexed primary discussion: sphere-rearing “did not block the emergence of preconfigured
  and plastic hippocampal time-compressed neuronal sequences”. The same discussion reports
  effects on ensemble repertoire and separation of multiple spatial experiences. This
  motivates explaining a physiological dissociation rather than a generic improvement
  in map score. Direct fresh publisher/PMC openings encountered access challenges;
  the retrieved primary search text supplied the passage. The original experimental
  manipulation does not isolate one synaptic or initialization mechanism.
- **MEASURED, source inspection.** `utils/thetaRNN.py` normalizes summed sensory and
  recurrent drive before ReLU. `utils/Architectures.py` adds a diagonal term to random
  recurrence. Therefore raw recurrent eigenvalues do not alone specify the driven
  memory computation. In the proposal, input-derived low-rank directions couple sensory
  and recurrent organization; absence of explicit position labels does not establish
  absence of initial spatial information.

Review findings, classified as assessments/inferences rather than published facts:

1. The existing question can support a computational history-dependence study, but
   its animal-learning motivation needs one specified pre-exposure computation and
   one physiological consequence. A finite-budget effect alone cannot identify that
   computation. Earlier budget/consistency review did not establish scientific importance.
2. Random, orthogonal and identity conditions remain propagation/conditioning controls
   unless given a functional prediction. Rank-eight input alignment remains a candidate
   sensory-memory prior, not a demonstrated spatial or sequence prior. Its rationale
   must separate forward memory, initial coding and temporal-credit conditioning.
3. The permutation control under AAAA addresses alignment in that history only. A
   claim that alignment causes the AABB/BBAA interaction requires the corresponding
   matched order contrast. The existing factorial identifies initialization packages.
4. Define initialization relative to first exposure to a particular environment.
   Starting weights, starting activity, acquired experience and permanent circuit
   constraints have different causal interpretations. No artificial condition yet
   identifies a literal developmental or genetic mechanism.
5. Retain the owner's sRSA threshold as one operational geometry measurement. A useful
   biological hypothesis must additionally predict functional retention, ensemble
   organization or behavior; crossing the threshold does not supply the mechanism.

Three independent advisory analyses addressed circuit dynamics, learning/objectives
and hippocampal physiology. Their judgments are analytical perspectives informed by
published work; they are not statements or endorsements from the named researchers.
They agree that the circuit computation is underspecified. Candidate directions include
input-accessible cue retention and prediction from pre-exposure ensemble organization.
These are questions for refinement, not a newly selected campaign or established novelty.

## Levenstein-associated behavior work and initialization overlap (1 November 2026)

Question: identify the user's remembered Levenstein-associated project and distinguish
evidence for predictive representations influencing behavior from evidence for circuit
initialization causing behavior. Search scope: official laboratory research/people/
publication pages, Yale faculty publications, McGill journal and poster, Mila directory,
and the author's public code README. An independent source lookup checked identity,
publication type and the initialization distinction. No contact with researchers or
training was performed. Public descriptions do not establish the scope of unpublished work.

- **SUPPORTED, exact project/person.** [Du et al. 2026](https://msurjonline.mcgill.ca/article/view/437),
  DOI 10.26443/msurj.v21i2.437, is titled *A Computational Model of the Hippocampus
  Supports Exploratory Behaviour in Reinforcement Learning Agents*. The authors are
  Sabrina Du, Adel Halawa, Aleksei Efremov, Adrien Peyrache, Daniel Levenstein and Blake
  Richards. The [Mila directory](https://mila.quebec/en/directory/sabrina-du) identifies
  Du as a McGill undergraduate supervised by Richards. Describe the work as a
  Levenstein-associated collaboration; these sources do not establish Yale lab membership.
- **SUPPORTED, publication scope.** The [one-page PDF](https://msurjonline.mcgill.ca/article/download/437/353/3233)
  explicitly calls itself an abstract. The journal categorizes the item as OSE
  Undergraduate Science Showcase Proceedings; the
  [issue page](https://msurjonline.mcgill.ca/issue/view/22) describes showcase abstracts.
  Yale's faculty page labels the item Peer-Reviewed Original Research, which must not
  be used to describe it as a full-length methods paper. Journal page, PDF and issue
  give differing publication dates; report the year 2026 without choosing a disputed day.
- **SUPPORTED, mechanism and tasks.** The abstract describes an existing RNN trained
  for sensory-sequence prediction. Its prediction error supplies intrinsic reward for
  an actor-critic agent. Novel-object recognition and multi-room exploration are the
  behavioral tasks, with random-agent comparisons. This supports a trained-predictor
  to intrinsic-reward to behavior connection. It does not establish initialization
  dependence, necessity of spatial geometry, or biological causal sufficiency.
- **SUPPORTED, poster.** The [official McGill poster](https://www.mcgill.ca/ose/files/ose/1-12_-_sabrina.pdf)
  uses a related title with 'Drives' instead of 'Supports'. It identifies the same
  collaboration and curiosity mechanism. Neither this poster nor the published
  abstract reports structured-versus-random initialization experiments. This is a
  scoped observation about these materials, not proof that the group has no such work.
- **SUPPORTED, public code scope.** [SabrinaDu7/RL_for_pRNN README](https://github.com/SabrinaDu7/RL_for_pRNN)
  describes coupling pRNN and curiosity-driven policy learning. The policy consumes
  recurrent hidden state and receives prediction-error reward; observations collected
  by that policy train the predictor. The README explicitly says the repository is
  components, not a scientific experiment making a particular result claim. It is
  an additional code lead, not a demonstrated initialization experiment or a verified
  reproduction of the proceedings results. Code was inspected as public documentation;
  no experiments were run and no results audited.
- **SUPPORTED, ongoing directions.** The [official research page](https://www.levensteinlab.org/research)
  says the lab is extending the predictive model to better reflect hippocampal circuit
  structure and studying replay's functional implications. It also names learning new
  environments without forgetting. The [people page](https://www.levensteinlab.org/people)
  describes adjacent work on CA3/predictive-RNN representations, continual learning,
  adaptive plasticity and homeostatic effects on task performance. These descriptions
  do not identify an initialization-to-behavior result or its specific project owner.

**UNVERIFIED:** whether Du/Halawa is the initialization-specific project the user
remembers; whether another lab member is pursuing a closer unpublished study; any
novelty claim that our broad initialization-to-behavior direction is unoccupied.

**Correction:** the October identity-search note in
`scratch/rewrite/lit_20261015/fold_lit/03_sabrina_du.md` inferred the name could be wrong
after failed searches. That inference is superseded by primary identity and publication
sources. The old search record remains visible with a dated correction.

## Initialization as a representational prior (1 November 2026)

Owner clarification: the question concerns whether hand-tuned and random RNN
initializations admit a meaningful mathematical correspondence to representations,
including the representations acquired through experience. Identification of a
Levenstein-associated behavior project did not answer that question. This is a
focused primary-source check, not an exhaustive novelty assessment. No experiments
were executed. Abstract-level evidence is identified below.

- **SUPPORTED, restricted connectivity-to-computation theory.**
  [Mastrogiuseppe and Ostojic 2018](https://arxiv.org/abs/1711.09672), published in
  Neuron, analyze random-plus-low-rank recurrent networks. The abstract states that
  dynamics can be inferred from connectivity through a geometrical approach. This
  establishes a correspondence for the studied model class, not a general prediction
  of learned spatial representations from arbitrary initial matrices. Abstract checked.
- **SUPPORTED, initial structure and learning regime.**
  [Liu et al., ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/1596a1eb4e0c47b729572d0c5751a15a-Abstract-Conference.html):
  "low-rank initialization biases learning towards richer learning". The abstract
  also explicitly reports an exception when initial low-rank structure aligns with
  task and data statistics. High rank typically produces smaller changes in their
  analyses, including recurrent models with experimentally informed connectivity.
  This is evidence against classifying a representational prior by rank alone.
  Proceedings abstract checked; a later PDF retrieval timed out.
- **SUPPORTED, sequence kernel at initialization.**
  [Alemohammad et al., The Recurrent Neural Tangent Kernel](https://arxiv.org/abs/2006.10246)
  characterize temporal weighting under different initialization parameters and
  nonlinearities in the infinite-width setting. Abstract checked. The neural tangent
  kernel describes output sensitivities to parameter changes; it must not be
  identified with a hidden-activity Gram matrix or treated as a universal finite-network
  theory of feature learning.
- **SUPPORTED, readout initialization and learned geometry.**
  [Schuessler et al., eLife 2024](https://elifesciences.org/articles/93060), version of
  record, report that "readout weight magnitude before training can serve as a control
  knob between the regimes". The regimes concern alignment of population dynamics
  with output directions; they differ in noise suppression and perturbation responses.
  Abstract and introduction checked. Initial recurrence alone therefore omits a
  demonstrated influence on learned geometry.
- **SUPPORTED, recent activity-covariance and animal comparison.**
  [Pachitariu et al., Nature 2026](https://www.nature.com/articles/s41586-026-10528-1),
  also described on the [authors' institutional page](https://www.janelia.org/publication/a-critical-initialization-for-biological-neural-networks),
  connect critically normalized random symmetric linear dynamics to population
  covariance statistics in mouse recordings and zero-shot working-memory performance
  in artificial networks. The abstract explicitly identifies hippocampal CA1 as an
  exception. This is relevant initialization-to-dynamics evidence, not proof of
  developmental place-map acquisition. Abstract checked on the institutional page;
  indexed primary methods text also retrieved. Publisher and PMC retrievals encountered
  intermittent access challenges.

**MATHEMATICAL CLARIFICATION.** Connectivity, driven activity, representation geometry
and the learning kernel are distinct objects. In a linear discrete-time RNN starting
from zero state, activity is a sum of input histories transformed by powers of the
recurrent matrix and the input matrix. Therefore an activity covariance additionally
depends on temporal input statistics. A Gram matrix of responses to fixed histories
provides one operational description of initial representation geometry, not a complete
description of dynamics, encoded variables or biological circuitry. Nonlinear and
normalized cells require their actual input-driven dynamics.

**RESEARCH ASSESSMENT, not established novelty.** A useful question is which measurable
properties of a pre-exposure circuit predict acquisition and persistence of spatial
representations across new experience distributions. Distinguish pre-existing map
content, a useful temporal substrate and optimization conditioning. The sources above
establish important special cases; this check does not establish a universal rule or
that the proposed spatial-development question is unoccupied.

## Recent initialization, representation and memory papers (1 November 2026)

Focused follow-up for the owner's question about recent papers. Coverage emphasizes
2025–2026 computational work. Publication status and inspection depth are recorded;
this is not an exhaustive systematic review or an independent reproduction.

- **SUPPORTED, direct matrix-organization result; preprint.** Krause and Mante,
  [Weight initialization shapes task organization in recurrent neural networks](https://doi.org/10.64898/2026.08.08.743683),
  August 2026. Primary full text was retrieved directly from bioRxiv using Python
  after the web reader failed. Publisher API and publisher-deposited Crossref metadata
  independently confirmed identity and abstract; API and page differ on the precise
  August posting day, so no exact day is selected. The study uses noisy 100-unit vanilla
  RNNs, context-dependent integration and phase-dependent sine generation, tanh/ReLU,
  and Adam/BPTT or Hessian-free training. Operative dimensions identify recurrent
  connectivity subspaces affecting local flow; reduced-rank reconstructions are tested
  on dynamics and performance. Lower initial recurrent variance produces lower-dimensional,
  more shared subtask subspaces; higher variance produces more segregated, higher-dimensional
  ones in these tasks. Primary results state: "this organization is not simply inherited
  from initialization". Early changes in sharing differ across regimes. Activity PCA
  shows related but weaker distinctions, and discussion explicitly warns that activity
  PCs need not align with operative connectivity directions. Total recurrent-weight
  change is not consistently smaller in their high-variance conditions; their regime
  labels must not become an unqualified general NTK statement. No animal developmental
  experiment or spatial map-acquisition test is established by this paper.
- **SUPPORTED, rank/strength separation; conference abstract scope.** Dinc et al.,
  [Synaptic Strength Controls Trainability and Structural Stability in Rank-Deficient RNNs](https://neurips.cc/virtual/2026/poster/151225),
  NeurIPS 2026 listing, also on the [authors' institutional page](https://gi.ece.ucsb.edu/node/268).
  Both primary abstracts describe initially low-rank networks whose full weight matrices
  remain trainable. Rank and synaptic strength are varied independently. Strong synapses
  support rapid learning, whereas weak synapses yield distributed computation and
  stability to neuron loss in the reported settings. Do not equate neuron-loss robustness
  with long-term retention or infer a universal ranking of initialization methods.
  The conference HTML was retrieved directly after web access failed. Its OpenReview
  link is https://openreview.net/forum?id=bz6Q9nPl9F; the manuscript could not be inspected
  through the web reader. Numerical effect sizes and full control details remain unaudited.
- **SUPPORTED, spontaneous covariance/dynamics; Nature article.**
  [Pachitariu et al. 2026](https://www.janelia.org/publication/a-critical-initialization-for-biological-neural-networks),
  DOI 10.1038/s41586-026-10528-1. The primary institutional abstract reports population
  covariance/dynamical similarities between mouse recordings and critically normalized
  random symmetric linear networks, plus usefulness for artificial zero-shot working
  memory. CA1 is explicitly an exception. This is not evidence that such initialization
  reproduces place-map development. Primary indexed methods text and abstract inspected;
  publisher full-text access remained intermittent. See the preceding audit for details.
- **SUPPORTED, development of memory dynamics; preprint.**
  [Haputhanthri et al. 2025](https://arxiv.org/html/2502.07256v1), Understanding and
  controlling the geometry of memory organization in RNNs. Results describe a search
  phase followed by abrupt performance gains, preceded by changes in phase-space
  geometry. Temporal consistency regularization encourages slowly changing activity
  in a selected subset of units and shortens search in the tested tasks. The paper
  explicitly notes that geometric changes need not always be bifurcations. This
  manipulates a learning objective; it is not an initialization-only comparison or
  demonstrated biological learning mechanism. Main results and discussion inspected.
- **SUPPORTED, task design and distinct memory mechanisms; ICML paper.**
  [Kurtkaya et al. 2025](https://proceedings.mlr.press/v267/kurtkaya25a.html), Dynamical
  phases of short-term memory mechanisms in RNNs. Slow-point manifolds and limit cycles
  support sequential memory; analytical models connect delay and learning-rate limits.
  The [preprint results](https://arxiv.org/html/2502.17433v1) show that adding a
  post-response interval can change the learned dynamical mechanism despite similar
  task performance. Published metadata/abstract and preprint main results inspected;
  do not silently treat the preprint's sample count as the published sample count.
  This is a task-design confound for interpreting initialization effects, not proof
  that initialization alone selects each mechanism in spatial learning.
- **SUPPORTED, empirical cortical priors; preprint.**
  [Shakiba et al. 2026](https://arxiv.org/html/2606.14975v1), Harnessing cortical geometry,
  wiring, and function as inductive biases for recurrent neural networks. MICrONS
  activity-derived initialization, neuronal positions and structural regularization
  are compared through ablations on decision tasks. The authors report the largest
  gain from function-derived initialization. Permuted-weight variants perform comparably;
  results therefore do not establish that exact neuron-to-weight assignment is required.
  Initialization and persistent spatial/communication constraints are distinct
  manipulations. These cortical tasks do not validate a hippocampal developmental
  mechanism. Main results, permutation control and initialization methods inspected.
- **SUPPORTED, learning-rule dependence; workshop paper.**
  [Liu, Zhang and Liu 2025 revision](https://arxiv.org/html/2410.11164v3), The Influence
  of Initial Connectivity on Biologically Plausible Learning, accepted to AI2ASE at
  AAAI2025 according to arXiv metadata. Recurrent gain affects both BPTT and their
  e-prop implementation; RFLO is equivalent in their setting, rather than a separately
  established replication. Lyapunov-based pretraining improves selected suboptimal
  conditions. Main results and simulation details inspected. This motivates testing
  initialization with the actual learning rule; it does not establish that this
  pretraining procedure occurs in animals.

**UPDATED RESEARCH ASSESSMENT.** The recent Krause–Mante result supplies a direct
initialization-to-learned-connectivity-organization precedent. A contribution cannot
be merely showing that initial variance changes task subspaces. It also qualifies
the earlier emphasis on specifying a useful computation already present before
learning: an initialization may instead change how learning creates that computation.
Distinguish this route from an existing map, useful initial state memory, or gradient
conditioning. Across these sources, reported outcomes concern different timescales
and interventions: learning speed, runtime cue memory, robustness to neuron loss and
retention during later learning must not be merged into one stability claim. A
predictive account of spatial acquisition/persistence across experience distributions
remains a candidate question requiring a narrower overlap audit, not established novelty.

## Task-methods review and navigation transfer (1 November 2026)

Owner asks whether the initialization results depend on artificial task design and
whether navigation provides a better established test. Scope: inspect concrete inputs,
targets, training interventions and functional assays. Distinguish recurrent computation,
spatial representation, localization/path integration and action selection. No training
or cloud compute was launched. Assessment of navigation transfer is an inference from
the methods, not an empirical transfer result.

Recent-paper task details checked against primary methods:

- **SUPPORTED.** Krause–Mante bioRxiv full text, cached under
  `/tmp/recent_rnn_initialization/krause_mante_2026.txt`: noisy 100-unit leaky RNNs;
  context-dependent integration selects one supplied sensory stream using explicit
  context inputs; phase-dependent sine generation supplies frequency, phase and
  selection inputs. Five recurrent Gaussian variances are compared while input/output
  initialization distributions are fixed. All three weight matrices learn. Operative
  dimensions and reduced-rank functional tests support task-specific connectivity
  conclusions; the study does not test sensory localization, exploration or learned
  goal-directed movement. It is not a matched comparison of biological circuit priors.
- **SUPPORTED.** [Haputhanthri et al.](https://arxiv.org/html/2502.07256v1), Methods S1.2:
  delayed addition supplies a random-number stream and a marker stream, with a final
  target equal to the sum of the two marked values. The paper also studies evidence
  accumulation and cue-responsive fixed-point formation. Its temporal-consistency
  penalty encourages slowly changing activity in a designated subset of units.
  Thus the intervention changes the learning objective; its memory benefit is not
  evidence for an initialization-only or navigation mechanism.
- **SUPPORTED.** [Kurtkaya et al. preprint methods/results](https://arxiv.org/html/2502.17433v1)
  include a delayed-activation task initialized at a specified neural state, with output
  held at zero before a prescribed response window. Low-rank models and scalar toy
  systems expose the mechanism; delayed cue discrimination extends the analysis to
  larger RNN ensembles. Delay, response window, post-response constraints and learning
  rate influence selected dynamics. Initial neural state and initial synaptic weights
  must not be conflated. Published ICML identity is verified in the preceding section.
- **SUPPORTED, deeper primary read than the previous abstract-level note.**
  Pachitariu et al. Nature full text was retrieved from the Europe PMC fullTextXML
  endpoint for PMC13391357. Recurrent dynamics and input patterns are fixed. Tasks
  include delayed binary classification and held-out-input feature retrieval with
  trained decoders. One benchmark aligns inputs with leading spontaneous-activity
  eigenvectors. The term zero-shot refers to new test inputs, not absence of decoder
  training. This is a demonstration of working-memory substrates and covariance
  statistics, not learned spatial-map development or a navigation policy. Source:
  https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13391357/fullTextXML .
- **SUPPORTED.** [Shakiba et al.](https://arxiv.org/html/2606.14975v1), Methods IV.4:
  One-Choice Inference provides one-hot goal and candidate-direction cues separated
  by a delay. Although described as a one-step navigation problem, it ends in a
  classification response rather than extended exploration/localization. The other
  tasks are perceptual decision-making and Go/NoGo. Initialization, spatial penalties
  and online communicability regularization are different interventions. The
  permuted-weight control weakens a requirement for exact biological weight assignment.
- **SUPPORTED.** [Liu et al.](https://arxiv.org/html/2410.11164v3) use Romo-style
  comparison, two-alternative perceptual decision and delayed-match-to-sample tasks.
  They compare initial gain under BPTT and their local approximation, with Lyapunov
  pretraining as an additional intervention. These are controlled memory/decision
  tasks, not navigation. Biologically motivated gradient approximations do not
  establish biological implementation of the entire procedure.
- **UNVERIFIED, retained limitation.** Dinc et al. 2026 task protocols and exact
  matched controls remain unread; a direct public OpenReview PDF request also returned
  HTTP 403. Only the primary conference/institutional abstracts were inspected.
  Do not infer navigation relevance or specific task families from that abstract.

Navigation precedents and their methods:

- **SUPPORTED.** [Banino et al., Nature 2018](https://www.nature.com/articles/s41586-018-0102-6),
  primary paper PDF retrieved and converted to text. A path-integrating LSTM is trained
  with synthetic place/head-direction population targets; supervised pretraining
  initializes activity from initial location/orientation codes. Spatial codes are then
  used in an actor-critic navigation agent with visual inputs and goal-code memory.
  Goal finding, changed doors, larger environments and shortcut probes establish
  actual policy-level navigation tests. They do not establish unsupervised acquisition
  of spatial organization from biologically realistic priors. Do not confuse privileged
  supervised-pretraining information with what the policy receives during evaluation.
- **SUPPORTED, fresh full-text inspection.** [Levenstein et al. 2024 v1](https://www.biorxiv.org/content/10.1101/2024.04.28.591528v1.full)
  was retrieved directly from bioRxiv after the web reader failed. Random exploration
  supplies egocentric sensory histories and action encodings. Next-step, masked
  sequential and rollout prediction are compared; head direction, recurrence and
  prediction horizon distinguish tested map/replay outcomes. Place-like tuning can
  occur without coherent offline replay. In the rollout variant, future speed and
  heading are supplied during learning; this is a required information-channel caveat.
  The paper studies representations and offline dynamics, not learned goal-directed
  action selection. Its discussion explicitly proposes structured initialization and
  continuous learning across environments. This fresh v1 read supplements, rather than
  replaces, the earlier v2 audit. The v1 training-methods text gives RMSprop epsilon
  1e-7; reconcile version/code differences before claiming literal trainer fidelity.
- **SUPPORTED, prior paper/code audit retained.** [Abrate et al., ICLR 2026](https://openreview.net/pdf/d2ccbea0b31dc4a641c407832fa9b9132a0f1564.pdf)
  train a sigmoid RNN to predict panoramic sensory images from movement trajectories
  and motion channels, carrying learned weights through developmental movement stages.
  This tests movement-shaped representation acquisition, not a learned navigation
  policy or an isolated initial-connectivity manipulation. The earlier code audit
  documents absolute velocity channels, carried forward state under short TBPTT,
  adult-first spatial coding and unmatched reverse-stage epochs. These qualifications
  remain in force; no fresh full-PDF read is claimed this turn.
- **SUPPORTED, recent mechanistic path-integration study.**
  [Chu et al., NeurIPS 2025](https://proceedings.nips.cc/paper_files/paper/2025/hash/938fc9c39a6fc95ccf9dedb773363b52-Abstract-Conference.html),
  primary PDF downloaded and text inspected. ReLU recurrence receives Cartesian
  velocity. Initial hidden activity is learned from an initial place-population code;
  cross-entropy supervision supplies synthetic place-code targets at each step.
  The authors classify units, prune velocity/recurrent connections and analyze
  attractor dynamics to infer band-to-grid processing, then construct structured
  circuits inspired by that mechanism. This is meaningful functional analysis, but
  does not test unknown-location sensory localization, goal-directed policy learning
  or a factorial comparison of initial connectivity families.
- **SUPPORTED, interpretive caution from primary systematic work.**
  [Schaeffer, Khona and Fiete, NeurIPS 2022](https://papers.neurips.cc/paper_files/paper/2022/hash/66808849a9f5d8e2d00dbdc844de6333-Abstract-Conference.html)
  and their [2023 follow-up](https://arxiv.org/html/2312.03954v3) separate successful
  path integration from grid-like tuning, and identify effects of target functions
  and implementation choices on the latter. This cautions against inferring a
  biological circuit from tuning resemblance alone. It does not establish that
  navigation-trained RNNs are absent or useless.

**RESEARCH ASSESSMENT.** Controlled tasks are useful for isolating computations; their
restricted inputs and timing also limit generalization. The navigation literature
already establishes trained localization, path integration and some goal-directed
policies. The unresolved question for this program must concern a specific relationship
among pre-exposure circuitry, movement-generated information, representation acquisition
and persistence, and behavioral use. A richer arena alone does not supply that
contribution. Distinguish seconds-long forward-state retention, field repeatability
under controlled sampling and preservation during subsequent learning. No universal
initialization rule or animal developmental mechanism follows from this review.

## Memory scaling, adaptive organization and encoder–recurrence coupling (2 November 2026)

Owner asks about memory versus parameter size, task-pressure-induced modularity or
reinitialization, and co-development of sensory encoders and recurrent dynamics.
Scope: focused primary-literature inspection, not a systematic review or experiment.
Runtime state memory, learned synaptic structure, and plasticity during later learning
are separate outcomes. Structural adaptation, functional reuse, rank compression and
random reinitialization are separate interventions or observations.

- **SUPPORTED, capacity theorem with restricted estimator.**
  [Dambre et al. 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3400147/), Information
  Processing Capacity of Dynamical Systems. Capacity is defined through optimal
  linear readout of orthogonal functions of input history. Theorem 4 bounds the sum
  by the number of accessible state variables; equality has additional fading-memory,
  full-rank and asymptotic-data assumptions. The bound is not a universal law for
  navigational memories, bits, elapsed retention time or the number of trainable
  synapses. Primary abstract and theorem text inspected. Dense recurrent connectivity
  has a quadratic number of parameters in state width, but the state dimension remains
  linear in width; this is elementary parameter counting, not a biological capacity law.
- **SUPPORTED, recent readout-scaling result.**
  [Takasu and Aoyagi 2025](https://doi.org/10.1103/cwvm-s53p), Physical Review Research,
  and [author preprint](https://arxiv.org/abs/2504.19657). Primary PDF model/theory
  inspected. A fixed random reservoir receives Gaussian white-noise input and neural
  noise; trained linear readouts reconstruct delayed inputs. Their scaling variable
  is the number of reservoir units accessible to a readout, not simply all trained
  RNN parameters. Correlations lead to sublinear growth of linear memory in their
  regimes; nonlinear processing capacities develop differently. Do not turn this
  into a universal width law for end-to-end-trained navigation networks. An arXiv HTML
  version retrieved only the supplement; the downloaded PDF supplied the main methods.
- **SUPPORTED, emergent functional reuse; resource-pressure interpretation qualified.**
  [Driscoll, Shenoy and Sussillo 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11239504/),
  Flexible multitask computation in recurrent networks utilizes shared dynamical motifs.
  Cognitive multitask RNNs are trained with BPTT and studied through fixed points,
  input interpolation and cluster lesions. Shared motifs support related computations;
  new tasks can be learned by changing a task-input vector while leaving recurrent
  weights fixed when the needed motifs are already available. Crucially, larger,
  noise-free networks still share motifs, so limited resources are not established
  as the cause. This is functional compositionality, not automatic sparsification or
  a demonstrated reduction in hardware cost. Primary full text retrieved through
  Europe PMC as well as indexed PMC passages. Their fixed-point approach has explicitly
  stated limits for continuously changing inputs and pattern generation.
- **SUPPORTED, explicitly specified selective renewal.**
  [Dohare et al. 2024](https://www.nature.com/articles/s41586-024-07711-7), Loss of
  plasticity in deep continual learning. Continual backpropagation periodically
  replaces eligible low-utility units, resampling incoming weights and zeroing outgoing
  weights. Primary methods/algorithm and experimental descriptions inspected. Tested
  continual supervised and reinforcement-learning settings establish maintenance of
  plasticity, not recurrent spatial-map retention or spontaneous self-reinitialization.
  [Sokar et al. 2023](https://proceedings.mlr.press/v202/sokar23a/sokar23a.pdf) study
  dormant neurons and propose ReDo, another externally specified recycling rule.
  Neither algorithm should be portrayed as a vanilla RNN deciding to reset itself.
- **SUPPORTED, structural plasticity under an imposed resource budget.**
  [Bellec et al., ICLR 2018](https://arxiv.org/abs/1711.05136), Deep Rewiring. The
  specified stochastic learning algorithm updates sparse connectivity while keeping
  the total active-connection count bounded. Authors report feedforward and recurrent
  benchmark results. Abstract and primary indexed paper text checked; this is not
  evidence that ordinary gradient descent autonomously invents rewiring or that
  the reported networks develop animal-like navigation.
- **SUPPORTED WITH SCOPE, newer continuous-memory/rank result.**
  [Gu et al. 2026 v2](https://arxiv.org/html/2608.01947v2), Divisive Normalization
  Shapes Low-Rank Slow Manifolds for Continuous Working Memory. Authors study angular
  velocity integration, memory-guided saccade and related canonical tasks. The
  architecture includes dynamic divisive normalization. They report low-effective-rank
  learned recurrent matrices and slow manifolds across hidden sizes, with separate
  explicit low-rank factorization experiments. Section 5.1 explicitly says the local
  gradient scaling does not formally minimize a global rank metric. The effective-rank
  measure is a singular-value energy threshold on recurrent matrices, not automatically
  manifold dimensionality, anatomical modularity or measured compute savings.
  Navigation/robotics and physiological learning rules are explicitly future work.
  Main analysis and limitations checked; arXiv metadata lists TMLR August 2026, but
  an independent venue-page verification was not performed. This architecture is not
  identified with our existing normalized cell.
- **SUPPORTED, joint visual/recurrent navigation learning.**
  [Mirowski et al., ICLR 2017](https://arxiv.org/abs/1611.03673), Learning to Navigate
  in Complex Environments, combine goal-driven reinforcement learning with depth
  prediction and loop-closure auxiliary tasks. Primary abstract/paper excerpts checked.
  This establishes a joint representation/control-training precedent, not an isolated
  study of encoder initialization or a general account of animal map development.
- **SUPPORTED, joint encoder and latent recurrent world model.**
  [Hafner et al., Nature 2025](https://www.nature.com/articles/s41586-025-08744-2),
  Mastering diverse control tasks through world models. The primary world-model methods
  specify a recurrent state-space model, sensory encoder, latent dynamics predictor,
  observation decoder and reward/continuation predictors trained with coupled prediction
  and representation objectives. Actor/critic learn using imagined trajectories;
  concurrent training does not mean one undifferentiated gradient path through every
  component. This is a successful engineering precedent for encoder/dynamics
  co-adaptation, not proof of stable hippocampal maps or an animal developmental rule.
- **SUPPORTED, behavioral training of recurrent navigational representations.**
  [Bono et al., ICLR 2024](https://arxiv.org/abs/2306.03857), Learning with a Mole.
  Full primary PDF and matching preprint HTML inspected. A ResNet RGB-D encoder and
  GRU integrate observations, actions and point-goal information. At waypoints, a
  blind auxiliary GRU policy uses the main agent's stored representation to reach
  subgoals. Representation learning uses action labels from simulator shortest paths;
  main representation/auxiliary training is followed by downstream PPO fine-tuning.
  The setup includes GPS/compass-derived goal inputs and privileged training labels.
  This tests behavioral accessibility of memory more directly than position decoding,
  but does not solve naturalistic localization without such information channels or
  establish continual map persistence. The auxiliary policy is not the deployed policy.

**RESEARCH ASSESSMENT.** An efficiency claim must specify parameter storage, activity,
synaptic updates, learning samples or actual execution cost. Functional modularity or
low effective rank alone does not prove a reduction in those costs. Sparse information
channels can make a navigation problem harder even in an unchanged arena. Encoder
changes alter both the information and coordinates presented to the recurrent circuit;
compare whole-system behavior and information on fixed probe histories before calling
cross-checkpoint decoder changes forgetting. A fixed encoder is a useful control, not
a replacement for studying co-development. Forward-state duration and gradient horizon
remain separate. The sources motivate studying resource allocation across perception,
memory and plasticity; they do not establish a universal scaling law, autonomous
reset mechanism or joint initialization-to-animal-behavior theory.

## Multisensory and olfactory spatial maps (2 November 2026)

Checked by a literature subagent against PubMed, PMC, publisher pages and bioRxiv/arXiv.
For Fischler-Ruiz, Poo and Singh, the abstracts were confirmed through search-result
summaries; the publisher full text was not opened.

- **SUPPORTED.** Radvansky & Dombeck (2018) *Nat Commun* 9:839, doi:10.1038/s41467-018-03262-4,
  PMC5827522. In odor-only virtual reality with the visual display off, CA1 place cells
  "showed properties similar to those previously reported for real and visual virtual environments."
- **SUPPORTED, attribution corrected.** Fischler-Ruiz, Clark, Joshi, Devi-Chou, Kitch, Schnitzer,
  Abbott & Axel (2021) *Neuron* 109:4036-4049, doi:10.1016/j.neuron.2021.09.055, PMID 34710366.
  Axel lab, not Dombeck lab. The same odor at different locations gave distinct place-cell
  representations; the authors propose an iterative path-integration model.
- **SUPPORTED.** Poo, Agarwal, Bonacci & Mainen (2022) *Nature* 601:595-599,
  doi:10.1038/s41586-021-04242-3. Rats. Posterior piriform ensembles represented odor identity
  and spatial location.
- **SUPPORTED, wording corrected.** Ravassard et al. (2013) *Science* 340:1342-1346,
  doi:10.1126/science.1232655. Virtual reality kept distal visual cues and removed vestibular and
  other real-world cues; 20% of cells were track-active in VR against 45% in the real world.
- **SUPPORTED.** Singh, van Breugel, Rao & Brunton (2023) *Nat Mach Intell* 5:58-70,
  doi:10.1038/s42256-022-00599-w. Deep-RL RNN agents tracking odor plumes; low-dimensional dynamics.
- **SUPPORTED.** Rajan, Clement & Bhalla (2006) *Science* 311:666-670, doi:10.1126/science.1122096.
  "Bilateral sampling was essential" for odor localization.
- **SUPPORTED.** Ernst & Banks (2002) *Nature* 415:429-433, doi:10.1038/415429a.
  Visual-haptic integration matches a maximum-likelihood integrator.
- **SUPPORTED.** Keinath, Julian, Epstein & Muzzio (2017) *Curr Biol* 27:309-317,
  doi:10.1016/j.cub.2016.11.046. Maps of disoriented mice followed ambiguous geometry "and not
  by nongeometric cues, even when those cues could resolve geometric ambiguities."
- **SUPPORTED.** Cheng, Overington & Jeffery (2024) *Hippocampus* 34:73-87, doi:10.1002/hipo.23589,
  PMID 38041644. Symmetric boxes scented lemon or vanilla: "The majority ... remapped between boxes
  but some repeated them." No unscented control.
- **SUPPORTED.** Spiers et al. (2015) *Cereb Cortex* 25:10-25, doi:10.1093/cercor/bht198. Changing
  one compartment's color, odor and floor together caused local remapping only; odor is confounded.
- **SUPPORTED.** Kulvicius et al. (2008) *J Comput Neurosci* 25:481-500, doi:10.1007/s10827-008-0090-x.
  Feed-forward model forms place cells from visual, olfactory or combined input; no recurrent or
  predictive learning and no symmetry test.
- **SUPPORTED, journal corrected.** Kepecs, Uchida & Mainen (2007) *J Neurophysiol* 98:205-213,
  doi:10.1152/jn.00071.2007. Sniff frequency shifts from 6-9 Hz to 9-12 Hz in reward expectation.
- **SUPPORTED.** Wachowiak (2011) *Neuron* 71:962-973, doi:10.1016/j.neuron.2011.08.030. Review of
  sniffing as active sensing.
- **UNVERIFIED.** Khan, Sarangi & Bhalla (2012) *Nat Commun*, doi:10.1038/ncomms1712. Only search
  snippets were seen. Do not cite as support.

**NOT FOUND.** (1) A study that adds distinct odors to visually identical compartments with an
unscented control and measures repetition. (2) A predictive or recurrent network that learns a
spatial map from odor or odor-plus-vision input, including any olfactory extension of Levenstein
et al. (2024). (3) Work that contrasts a modality's symmetry against its reliability as the factor
that decides which modality shapes a map. (4) A test of sniff rate against spatial ambiguity.
These are search results from one pass, not proof of absence.

**RESEARCH ASSESSMENT.** The odor-only place-cell results show that olfaction alone can support a
hippocampal map. Keinath et al. and the paper's over-folding result both show that a cue able to
resolve an ambiguity is not always used. The open question is what decides its use. The program
section in `program/PROGRAM.md` (2 November 2026) states the competing accounts and tests.

## Rotational errors for the lab talk (2 November 2026)

- **SUPPORTED through secondary sources.** Cheng K (1986) A purely geometric module in the rat's
  spatial representation. *Cognition* 23:149-178, doi:10.1016/0010-0277(86)90041-7. Disoriented rats
  trained to find food in a rectangular box often searched at the diagonally opposite corner
  (rotational errors). Checked through the Tufts pictorial review (pigeon.psy.tufts.edu/asc/Cheng)
  and search summaries; the primary text was not opened. The geometric-module interpretation is
  debated (Cheng & Newcombe 2005; Sheynikhovich et al. 2009); the talk cites only the behavior.

## Nature-family world models and the scope of the research gap (2 November 2026)

Owner recalls a 2024 Nature-family RNN/world-model study of the hippocampus and
challenges the implication that navigation plus abstraction is not established.
The broad framing is corrected: spatial/relational world modelling, recurrent
planning and comparisons with behavior and hippocampal recordings have substantial
precedents. An exact identification of the remembered paper remains uncertain.
This review does not establish novelty for a proposed combination of initialization,
memory, architecture, encoder learning and behavior.

- **SUPPORTED, closest RNN/world-model identity match.**
  [Jensen, Hennequin and Mattar 2024](https://www.nature.com/articles/s41593-024-01675-7),
  A recurrent network model of planning explains hippocampal replay and human behavior,
  Nature Neuroscience 27:1340–1348. Primary full-text passages retrieved through
  publisher indexing and [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11239510/).
  A GRU meta-RL controller chooses physical actions or policy rollouts in dynamic
  grid mazes. Learned predictors model state transitions and goal locations; rollout
  outcomes feed back into the controller. Training combines reward, prediction and
  entropy objectives; new-episode adaptation after training uses frozen parameters
  and evolving activity. The recurrent controller is interpreted as PFC/associated
  circuitry, and the rollout/world-model component as hippocampal interaction.
  Human comparisons concern behavior/thinking times; neural replay comparisons use
  rat recordings. It is not a direct fit to human hippocampal single-unit activity.
  Inputs include current location, wall locations, previous action/reward and elapsed
  time; egocentric visual localization is not the problem tested. Rollout capability
  is designed in, whereas its use is learned. Extended Data Fig. 4 also compares
  controller widths and planning propensity, directly relevant to resource/planning
  questions. Raw effect sizes and a capacity mechanism were not independently audited.
- **SUPPORTED, direct human hippocampal evidence; a different study.**
  [Courellis et al., Nature 2024](https://www.nature.com/articles/s41586-024-07799-x),
  Abstract representations emerge in human hippocampal neurons during inference,
  [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11338822/). Primary abstract, main
  findings and discussion inspected. Patient single-unit recordings show abstract
  coding of latent context and stimulus variables associated with inferential
  generalization, including changes following instructions. This establishes a
  human representational/behavioral target; the central result must not be described
  as validation of an RNN world model of spatial navigation.
- **SUPPORTED, earlier spatial/non-spatial model precedent.**
  [Whittington et al., Cell 2020](https://discovery.ucl.ac.uk/id/eprint/10115119/),
  The Tolman–Eichenbaum Machine. Primary author-deposited abstract checked. The
  model links structural knowledge to sensory representations, accounts for spatial
  cell properties and non-spatial relational representations, and predicts structural
  preservation across remapping. Its architectural priors are part of the explanation;
  it is not an arbitrary vanilla RNN or proof that every recurrent predictor learns
  the same organization. It directly refutes treating spatial-plus-abstract modelling
  as an empty research area.
- **SUPPORTED, closer acquisition-and-behavior precedent; year qualified.**
  [Sun et al., Nature 2025](https://www.nature.com/articles/s41586-024-08548-w),
  Learning produces an orthogonalized state machine in the hippocampus,
  [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11964937/). Published 12 February
  2025 despite the 024 in its DOI. Primary abstract, discussion and indexed model
  methods inspected. Longitudinal mouse CA1 recordings during virtual-track learning
  are compared with CSCGs and multiple RNN variants. Selected RNN architectures or
  objectives reproduce the final orthogonalized geometry; their decorrelation
  trajectories do not match the animal sequence as well as the CSCG account.
  Standard next-element LSTM/transformer prediction does not automatically reproduce
  the observed orthogonalization. This is direct precedent for comparing map
  acquisition, latent context and behavioral development, rather than a claim that
  only final-state tuning has been studied. It does not establish a unique biological
  model or a general equivalence between predictive RNNs and hippocampus.

**CORRECTED RESEARCH ASSESSMENT.** Existing successes should be treated as starting
models and constraints. The earlier initialization-focused selection underrepresented
world-model/planning and longitudinal neural-data work. A contribution needs a
specific competing mechanism and discriminating prediction, rather than the claim
that no study jointly includes all desired ingredients. Candidate initialization,
resource-allocation and sensory-coadaptation questions still require model-specific
overlap and failure analysis. The remembered 2024 paper cannot be assigned with
certainty from the description alone; Jensen et al. is the closest recurrent-planning
match, whereas Courellis et al. is a direct Nature/human-neuron match.

## Patchy cues, population geometry and grid–place co-development (2 November 2026)

**Scope.** Owner clarification: the relevant information condition is uneven or
patchy sensory cues. The supplied screenshot is titled Population geometry and
shows open, annulus, theta and figure-8 arenas. This entry audits that figure's
interpretation and relevant literature; it reports no new training or numerical
reanalysis. Existing scientific results and proposed allocations are unchanged.

- **VERIFIED FROM FIGURE AND CODE.** The matching generator is
  `analysis/make_paper_figures.py::fig4_geometry`, consuming `manifold_pc.npz`.
  `analysis/manifold_pc.py` collects hidden activity, averages visits by position
  through `run_tda.py::position_means`, and fits a whitened three-component PCA
  to those means. Thus these are position-conditioned means, pooling the heading
  and history distribution encountered at each location, rather than raw activity
  trajectories. Plot colors encode angle around the arena centroid. Loop counts
  in the titles are hard-coded arena reference values, not measured neural Betti
  numbers. Explained-variance percentages were visually inspected as printed in
  the supplied image; the underlying array and full spectrum were not recomputed.
- **INTERPRETATION LIMIT.** Variance outside a linear projection does not by itself
  establish intrinsic dimension or missing topology. This figure also changes
  arena layout; it does not isolate an effect of patchy cues within fixed geometry.
  Existing `analysis/topology_robustness.py` changes the embedding and distance
  metric together, so its method differences cannot be attributed solely to the
  projection. Recovery with a nonlinear method requires calibrated positive and
  negative controls before it supports a topology claim.
- **VERIFIED METHOD CORRECTION.**
  [Levenstein et al., 2024 preprint](https://www.biorxiv.org/content/10.1101/2024.04.28.591528v1.full),
  Figures 3 and 5 use Isomap visualizations, not UMAP. Their distinction between
  spatial tuning and continuous-attractor-like population dynamics is relevant;
  comparing our PCA image with their Isomap image is not a matched replication.
- **SUPPORTED, DIRECT CO-EMERGENCE PRECEDENT; PREPRINT.**
  [Wang et al., May 2026](https://arxiv.org/html/2605.21356v1), A simple model of
  co-emergence of grid and place fields, abstract, Sections 2–5 and Supplement S.2–S.5.
  One sensory-prediction RNN develops both types without imposed grid/place
  targets. Its declared priors include Dale signs, an input-driven/recurrently
  driven partition and homeostatic scaling. Simply joining separate emergence
  models is unsuccessful. The paper interprets the learned circuit through
  correction toward valid sensory states and motion-driven transitions. It uses
  spatially smooth, boundary-aware sensory fields and independently resampled
  channel masking; this is distinct from fixed spatial cue patchiness. These
  results establish direct overlap, not evidence that our proposed causal
  stabilization mechanism or an arbitrary architecture will work.
- **SUPPORTED, DESIGNED JOINT ATTRACTOR THEORY.**
  [Agmon and Burak, eLife 2020](https://elifesciences.org/articles/56894), abstract
  and introduction: reciprocal hippocampal–entorhinal interactions coordinate
  compatible spatial representations and account for remapping phenomena.
  This is a dynamical precedent with designed attractor structure, not a
  demonstration that all the spatial circuitry develops from unstructured
  sensory-predictive training.
- **SUPPORTED, DEVELOPMENTAL ASSOCIATION.**
  [Muessig et al., Neuron 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4460188/),
  summary and discussion: early place representations are more stable and
  accurate near boundaries; stability throughout the arena develops alongside
  grid maturation. This motivates a spatially specific prediction, not causal
  proof that grid input creates place fields or acts identically at cue patches.
- **SUPPORTED, ANIMAL INTERVENTION WITH SPECIFICITY LIMIT.**
  [Mallory et al., Nature Neuroscience 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5823610/),
  abstract and indexed primary text: entorhinal HCN1 manipulation expands grid
  scale and changes place-map scale, long-term stability and spatial learning.
  This is not a selective grid-to-place synapse or grid-phase intervention.
- **SUPPORTED, TOPOLOGY TARGET QUALIFICATION.**
  [Gardner et al., Nature 2022](https://www.nature.com/articles/s41586-021-04268-7),
  abstract and primary PDF: activity within individual grid modules has toroidal
  organization. Arena topology and grid-module topology are different targets;
  toroidal organization must not be imposed on place-population activity as a
  generic success criterion.

**PROPOSED QUESTION, NOT A RESULT.** Does learned reciprocal coupling stabilize
localization through sensory-poor regions while preserving appropriate movement,
context distinctions and uncertainty? Alternatives include curved but low-dimensional
codes, useful history-dependent states, sampling artifacts and generic recurrent
stabilization. Compare spatial cue distributions within fixed geometry and matched
experience, audit sensory and movement observability, and examine raw histories as
well as position means. Test coupling direction and removal during acquisition
separately from acute removal after learning. A matched non-grid recurrent control
is necessary for grid-specific attribution. The dynamical prediction is recovery
from state errors without erasing valid movement or ambiguity; reduced PCA rank
alone is not the predicted functional benefit. No novelty or animal mechanism is
established by this proposed question.

Scoped scientific-verification findings (AUDIT; not a manuscript certification):

```json
{"findings":[{"id":"GEOM-001","module":"figure-auditor","severity":"MAJOR","location":{"section":"supplied Population geometry screenshot","object":"arena loop labels"},"rule":"caption-interpretation","message":"Arena loop labels are reference values, not neural topology estimates.","evidence_ref":["analysis/make_paper_figures.py::fig4_geometry"],"suggested_action":"State arena topology explicitly and report calibrated neural estimates separately.","auto_fixable":false},{"id":"GEOM-002","module":"logic-engine","severity":"MAJOR","location":{"section":"interpretation of supplied screenshot","object":"dimensionality inference"},"rule":"overclaim","message":"A three-PC projection does not establish high intrinsic dimensionality or a causal effect of cue patchiness.","evidence_ref":["analysis/manifold_pc.py::main","owner clarification: patchy sensory cues"],"suggested_action":"Measure dimensionality, topology and functional memory separately under controlled cue conditions.","auto_fixable":false}],"skipped":["full manuscript certification","raw hidden-state reanalysis","new training"],"manuscript_rewritten":false}
```

## World-model dimensionality, task constraints and adaptation (2 November 2026)

**Owner amendment.** Study the conditions under which task-trained recurrent world
models acquire constrained representations and accommodate change. The previous
grid–place discussion is one possible mechanism, not the organizing architecture.
This is a source review and proposed framework, not a new numerical result or a
claim that low-dimensional predictive representations are an unstudied topic.

### Verified primary-source claims

- **C, SUPPORTED through indexed primary text.**
  [Recanatesi et al., Nature Communications 2021](https://www.nature.com/articles/s41467-021-21696-1),
  Predictive learning as a network mechanism for extracting low-dimensional latent
  space representations. The spatial-exploration model distinguishes participation
  ratio from intrinsic dimension: they can change in opposite directions during
  learning. The lattice argument assumes alignment of internal representations with
  the same decoded state; accurate prediction also permits combinatorial solutions.
  The discussion of predictive versus autoencoding controls explicitly notes
  finite-scale smoothness and multiscaling qualifications for intrinsic-dimension
  estimates. A general compression theorem is not established.
- **C, SUPPORTED through primary PDF abstract.**
  [Littman, Sutton and Singh, NeurIPS 2001](https://proceedings.neurips.cc/paper/2001/file/1e4d36177d71bbb3558e43af9577d70e-Paper.pdf),
  Predictive Representations of State. Action-conditional future predictions can
  represent controlled dynamical state. Their linear predictive-state size result
  is not a theorem equating RNN intrinsic dimension with arena dimension or the
  rank of a measured activity covariance.
- **C, SUPPORTED through primary proceedings abstract.**
  [Wang et al., ICML 2022](https://proceedings.mlr.press/v162/wang22c.html),
  Denoised MDPs: Learning World Models Better Than the World Itself. Factors are
  separated by controllability and reward relevance to extract useful world-model
  state. The definition of useful information is task-dependent. This does not
  demonstrate preservation of variables for arbitrary future reward functions.
- **C, SUPPORTED through primary indexed methods and prior ledger audit.**
  [Hafner et al., Nature 2025](https://www.nature.com/articles/s41586-025-08744-2),
  Mastering diverse control tasks through world models. Recurrent latent dynamics,
  observation prediction, reward/continuation prediction and imagined actor–critic
  learning are distinct components. Broad benchmark success does not identify a
  mechanism for intrinsic-dimension selection or continual map adaptation.
- **C, SUPPORTED through indexed primary results, discussion and methods.**
  [Dahmen et al., Nature Neuroscience 2026](https://www.nature.com/articles/s41593-026-02395-w),
  Strong and localized recurrence controls the dimensionality of neural activity
  across brain areas. Recurrent coupling and local connectivity motifs regulate
  covariance-based relative dimensionality in their theory and cortical analyses.
  This dimensionality is not intrinsic manifold dimension, and their spontaneous
  cortical recordings do not demonstrate navigation-map acquisition or its
  plasticity mechanism.
- **C, SUPPORTED through primary full text.**
  [Bellec et al., Nature Communications 2020](https://www.nature.com/articles/s41467-020-17236-y),
  A solution to the learning dilemma for recurrent networks of spiking neurons.
  E-prop combines local eligibility traces and learning signals for online
  approximate gradient learning. It supplies a credit-assignment precedent, not
  evidence that local learning guarantees a particular spatial dimensionality.
- **C, SUPPORTED through primary indexed results and discussion.**
  [Oby et al., PNAS 2019](https://doi.org/10.1073/pnas.1820296116),
  New neural activity patterns emerge with long-term learning. Sustained BCI
  learning can generate new motor-cortical activity patterns, including changes
  outside the previous correlation structure. This motivates distinguishing
  immediate repertoire constraints from longer-term plasticity; it is not
  direct hippocampal or navigation evidence.

### Proposed distinctions and falsifiable tests

**THEORETICAL WORKING DEFINITION, not an empirical finding.** A state is sufficient
relative to specified future prediction/control queries, action interventions,
history distribution and accuracy tolerance. Sufficiency does not require a network
to discard every additional variable. Compression therefore requires a separate
explanation of the task, learning bias, constraints or regularization. There is no
assumed universal target dimension for a two-dimensional arena. Any proposed
minimum requires explicit regularity/noise-robustness assumptions on the encoding.

**DESIGN PROPOSAL, not an executed experiment.** Use an unchanged arena and a cue
initially irrelevant to the goal rule; later make goal choice depend on that cue.
Probe cue/history retention before the switch, train a new readout with recurrence
frozen, then allow representation learning. Compare immediate transfer, relearning
and old-task retention. This separates retained-but-unused information from the
need to acquire a new recurrent computation, subject to stated decoder capacity
and information-availability limits. Appearance changes and changed transitions
are separate contrasts, not interchangeable instances of the same adaptation.

**CONTROL REQUIREMENTS.** Distinguish the learning objective from temporal credit
assignment and synaptic stabilization. Begin credit-assignment contrasts with the
same neuron model, objective and replayed trajectories. A switch from a rate RNN
to an adaptive spiking circuit plus a different update rule is a bundled change.
Report learning against exposure and performance; failure to learn the original
task is an alternative explanation for a dimension difference. Fixed probe
histories distinguish representational change from changed policy occupancy;
closed-loop behavioral tests remain separate. Evaluate intrinsic dimension at
multiple sampling scales, linear dimension, task information and perturbation
recovery separately. New task demands may require reuse or reorganization without
increasing dimension; dimension expansion is an outcome to test, not a requirement.

**SCOPED AUDIT LIMITS.** Some publisher/PMC direct opens were blocked; claims above
are limited to the primary indexed passages identified here, or the explicitly
noted PDF abstract/full text. No new simulations, learning-rule comparison,
dimensionality estimate or full-manuscript certification was performed. Existing
failed results and campaign status are unchanged.

## Theory questions for scalable animal modelling (2 November 2026)

Owner asks which theory problems merit discussion and support scalable modelling of
organisms, neural activity and behavior. The following is a literature-grounded
assessment, not an assertion that whole broad topics are untouched. No new study,
architecture or training allocation is selected.

- **SUPPORTED, geometry-to-performance theory with restricted scope.**
  [Wakhloo, Slatton and Chung, Nature Neuroscience 2026](https://www.nature.com/articles/s41593-025-02183-y),
  Neural population geometry and optimal coding of tasks with shared latent
  structure. Primary indexed abstract, results and discussion inspected. Their
  analytical model links covariance-based geometry to generalization of linear
  readouts on tasks sharing latent structure. Optimal codes can favor more
  dimensions as sample availability grows. This is not a general theory of
  intrinsic-dimension evolution in an actively learning recurrent agent.
- **SUPPORTED, direct data-constrained closed-loop precedent; PREPRINT.**
  [Zhou et al., March 2026, version 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC13001500/),
  Data-derived agents reveal dynamical reservoirs in mouse cortex for adaptive
  behavior. Primary indexed abstract, methods/results and discussion inspected;
  direct PMC opening returned a browser challenge. ARCTIC fits neural activity and
  behavior in a simulated navigation loop. Agents receive visual-cue and current
  maze-position inputs and empirical initial activity. Bounded chaotic regimes
  support flexible behavior in fitted models; the discussion explicitly does not
  establish biological chaos. Fitting these agents is not a demonstration of how
  the corresponding animal circuit develops through an animal learning rule.
- **SUPPORTED, degeneracy across successful task-trained networks.**
  [Huang, Singh, Martinelli and Rajan, NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/hash/979d5a0ecc2cc3653928c5b793fc416b-Abstract-Conference.html),
  Measuring and Controlling Solution Degeneracy across Task-Trained Recurrent
  Neural Networks. Primary proceedings abstract and indexed PDF inspected. Behavior,
  dynamics and weights can vary differently across task, learning, size and
  regularization manipulations. This motivates ensembles and cautions against
  interpreting one successful network as an identified animal mechanism. The
  conference author list differs from the initial arXiv version; use the
  proceedings record for claims about the final paper.
- **SUPPORTED, embodied animal-model comparison.**
  [Aldarondo et al., Nature 2024](https://www.nature.com/articles/s41586-024-07633-4),
  A virtual rodent predicts the structure of neural activity across behaviours.
  Primary author-hosted abstract inspected. An imitation-trained, biomechanically
  realistic virtual rodent relates controller activity to rat motor-system
  recordings. This is an important animal-modelling precedent, not a demonstrated
  developmental theory of spatial maps.
  The [2025 author correction](https://www.nature.com/articles/s41586-025-09407-y)
  reports repaired spike-processing dropout, revised included units and updated
  figures; the authors report unchanged findings/conclusions. No original unit
  counts or effect sizes are transcribed here.
- **SUPPORTED, longitudinal discrimination already reviewed.**
  [Sun et al., Nature 2025](https://www.nature.com/articles/s41586-024-08548-w),
  primary indexed discussion rechecked: multiple models reproduce aspects of the
  final hippocampal organization, while CSCG better reproduces the observed
  progression of learning than the tested RNN variants. This supports comparing
  developmental trajectories, not treating them as an unstudied category.

**PROPOSED THEORY TARGETS.** Predict which information is retained and which code
organization is selected under given tasks and experience; explain acquisition
and adaptation through specified learning processes; distinguish task-level
robustness from stability of individual neural trajectories; identify mechanisms
using joint neural/behavioral intervention predictions; and establish which
relationships survive scaling network capacity, environmental complexity and
experience. These are candidate extensions with direct precedents above, not
claims of novelty. Neural-unit count, parameter count, intrinsic dimension,
covariance dimension and functionally necessary memory are different quantities.

**PROPOSED MODELLING STRATEGY.** Use compatible measurements for agents trained
from experience and agents constrained by animal data. Compare held-out behavior,
learning progression, neural variability and perturbation responses, with an
explicit observation model for neural measurements. Test mechanisms first in
controlled, scalable settings; add body mechanics when they bear on the target
behavior. A successful fit is evidence of compatibility, not unique identification
of a learning mechanism. No new simulations or animal-data fits were performed.
## End-to-end navigation design tools (4 November 2026)

Design-only source checks support the proposed tools and interfaces in
`../program/NAVIGATION_STUDY_DESIGN.md`; no numerical analysis or experiment was run.
[Gymnasium spaces](https://gymnasium.farama.org/api/spaces/) provide finite/continuous
API representations, not equivalence of physical controls.
[MiniGrid source](https://github.com/Farama-Foundation/Minigrid/blob/main/minigrid/minigrid_env.py)
defines discrete actions and separate image/direction/mission observation channels.
[RatInABox documentation](https://ratinabox-lab.github.io/RatInABox/documentation.html)
describes continuous motion, imported trajectories and predefined spatial-cell
templates. It is optional; templates are not evidence of emergent learned cells.
[PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html),
[Ripser.py](https://ripser.scikit-tda.org/en/latest/) and
[PyTorch function transforms](https://docs.pytorch.org/docs/stable/func.html) are
candidate numerical tools. The PyTorch stable page redirects to versioned docs;
installed-version compatibility and all estimators remain untested in this design.
The existing code's bounded inspection findings and unresolved migration issues are
recorded in the design. Software capability is not evidence of a scientific mechanism.

## Component definitions, recurrent robustness and scalability (4 November 2026)

Design/literature pass only. The owner requests component-level comparison with
RNN neuroscience/modelling and robustness/scalability work. Definitions, comparison
contracts and conditional mathematical accounting are recorded in section 11 of
`../program/NAVIGATION_STUDY_DESIGN.md`. No experiments, numerical analyses,
benchmarks or new animal-data fits were performed.

### Primary-source claims and limits

- **SUPPORTED, circuit organization rather than dimension alone.**
  [Dubreuil et al., Nature Neuroscience 2022](https://www.nature.com/articles/s41593-022-01088-4),
  The role of population structure in computations through neural dynamics.
  Indexed primary results/discussion and primary manuscript checked in the
  independent source pass. Population organization and latent dynamical rank
  have complementary roles in their cognitive task/model family. This does not
  select a required rank or population count for our navigation circuit.
- **SUPPORTED, reuse; existing source record retained.**
  [Driscoll et al., Nature Neuroscience 2024](https://www.nature.com/articles/s41593-024-01668-6)
  uses dynamical motifs and, when suitable motifs exist, task-input learning with
  recurrence fixed. This is not zero-shot transfer or proof of hardware efficiency.
  Levenstein, Recanatesi, Jensen and Sun comparisons retain their previously
  recorded information-contract and developmental qualifications.
- **SUPPORTED, conditional contraction result.**
  [Miller and Hardt, Stable Recurrent Models, ICLR 2019](https://arxiv.org/abs/1805.10369).
  Primary abstract, paper and indexed text checked. Uniform strict contraction
  under common future inputs supports finite-context approximation under the
  stated regularity conditions. Training approximation needs additional assumptions.
  This is not a theorem about all stable circuits, closed-loop navigation or
  forgetting during later plasticity. The state/readout bounds in the design are
  direct iteration plus a Lipschitz readout assumption, not new experimental results.
- **SUPPORTED, metric-dependent dynamical certificate.**
  [Revay and Manchester, L4DC 2020](https://proceedings.mlr.press/v120/revay20a.html),
  Contracting Implicit Recurrent Neural Networks: Stable Models with Improved
  Trainability. Primary abstract and PDF sections 1.1–3 checked. The implicit
  parametrization admits a learned contraction metric and non-expansion, reducing
  conservatism relative to Euclidean constraints. Conditions do not automatically
  certify the legacy normalized cell, its discretization or the complete feedback loop.
- **SUPPORTED, linear norm preservation is a restricted property.**
  [Arjovsky, Shah and Bengio, ICML 2016](https://proceedings.mlr.press/v48/arjovsky16.pdf),
  Unitary Evolution Recurrent Neural Networks. Primary sections 2–4 checked in the
  source pass. Structured unitary recurrence supports long-dependency training;
  linear norm preservation does not establish rejection of noise, all nonlinear
  memory retention or behavioral robustness. Count complex state in a stated convention.
- **SUPPORTED, continuous-time stability assumptions.**
  [Erichson et al., ICLR 2021](https://www.stat.berkeley.edu/~mmahoney/pubs/lipschitz_rnns_iclr21.pdf),
  Lipschitz Recurrent Neural Networks. Primary abstract and stability formulation
  checked. Sufficient conditions concern a continuous-time linear-plus-Lipschitz
  recurrent model. Numerical integration, policy feedback, distribution shifts
  and continued learning require separate evidence. Continuous neural time and
  continuous actions are independent design properties.
- **SUPPORTED, constraint costs select different memory solutions; PREPRINT.**
  [Qian and Pehlevan, arXiv v1, 3 October 2026](https://arxiv.org/html/2610.04697v1),
  Efficiency and robustness partition the solution space for memory in recurrent
  networks. Primary abstract and sections 2–3 inspected. Weight-norm versus integrated
  squared-activity costs favor different solutions in a minimal recall task, with
  additional noise-sensitivity tradeoffs. The linear treatment fixes readout norm
  and target gain; nonlinear extensions are qualitative, not the same exact bound.
  These costs are not parameter count, measured biological energy or hardware latency.
- **SUPPORTED, efficient recurrence on known sequences.**
  [Orvieto et al., ICML 2023](https://proceedings.mlr.press/v202/orvieto23a.html),
  Resurrecting Recurrent Neural Networks for Long Sequences. Primary proceedings
  abstract and paper checked. LRU ablates linear/diagonal recurrence, initialization
  and signal normalization, with efficient training on sequence benchmarks. This
  motivates an efficient-memory comparator, not navigation or biological superiority.
- **SUPPORTED, structured state-space layer.**
  [Gu, Goel and Re, ICLR 2022](https://arxiv.org/abs/2111.00396),
  Efficiently Modeling Long Sequences with Structured State Spaces, primary v3
  inspected in the source pass. S4 uses structured linear state-space layers with
  recurrent/convolutional sequence computation; surrounding nonlinear layers must
  be included in a whole-network comparison. No navigation mechanism follows directly.
- **SUPPORTED, selection and hardware-aware implementation.**
  [Gu and Dao, Mamba, COLM 2024 / arXiv v2](https://arxiv.org/html/2312.00752v2),
  primary architecture and computation sections checked. Input-dependent affine
  state updates permit scan processing of available sequences. Count internal
  channel-by-state memory and caches, not width alone. Sequence efficiency and
  constant memory in elapsed length do not certify closed-loop robustness.
- **SUPPORTED, online approximate recurrent gradients.**
  [Murray, eLife 2019](https://elifesciences.org/articles/43299), Local online learning
  in recurrent networks with random feedback. Primary abstract and Appendix 1
  checked. RFLO approximates RTRL using local dependencies and random feedback.
  Exact RTRL/BPTT agreement assumes an equivalent fixed-weight gradient accumulation
  schedule; continuous online weight changes are a different procedure. The prior
  Bellec/e-prop source record supplies a complementary eligibility-trace comparison.

### Mathematical and comparison boundaries

The dense-RNN parameter/arithmetic/activation expressions in the design are direct
asymptotic operation/storage accounting under explicitly stated dense-rate-network
assumptions. They are not measured wall-clock time, GPU memory estimates or universal
costs for gates, sparse circuits, spiking learners or structured state-space models.
Known-sequence scans cannot generate unavailable future observations in autonomous
interaction. Separate state-, parameter-, experience- and compute-matched comparisons.
Source inspection establishes what a paper supports, not that our proposed
architecture reproduces its results. Some publisher direct opens were blocked;
indexed primary passages and the specified primary PDFs/manuscripts support the
corresponding claims above. No full-manuscript certification is asserted.

## Environment reuse and scientific lenses (4 November 2026)

Owner clarification: Gym2d means OpenAI Gym; the UCSB reference concerns dynamical
neuroscience/geometry. The current source-grounded interpretation matches Nina
Miolane's Geometric Intelligence Lab/course, not an exact author-supplied endorsement.
This pass reads literature/software descriptions only; no installs, benchmarks,
simulations or numerical analyses were performed.

- **SUPPORTED, reuse boundary.**
  [George et al., RatInABox, eLife 2024](https://elifesciences.org/articles/85274),
  primary paper and documentation checked. Geometry/movement can be used separately
  from predefined spatial responses. Default movement is a behavioral prior; analytic
  geometry-dependent cells and associated demonstrations do not establish sensory
  learning of a new map. RatInABox's Tom George is not Dileep George.
- **SUPPORTED, interface identity.**
  [Original OpenAI Gym](https://github.com/openai/gym) and the official
  [Gymnasium migration guide](https://gymnasium.farama.org/introduction/migration_guide/)
  checked. The original repository is archived; Gymnasium maintains the successor
  interface, including separate termination/truncation. API compatibility does not
  supply matched sensors, control dynamics or task information.
- **SUPPORTED, latent contexts and structural reuse.**
  [George et al., Nature Communications 2021](https://www.nature.com/articles/s41467-021-22559-5),
  Clone-structured graph representations enable flexible learning and vicarious
  evaluation of cognitive maps. Indexed primary results checked in the source pass.
  Action-conditioned latent sequence structure disambiguates repeated observations.
  Discrete emissions/clones are model priors, not spontaneous neuron creation.
  [Swaminathan et al., NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/file/5bc3356e0fa1753fff7e8d6628e71b22-Paper-Conference.pdf),
  Schema-learning and rebinding as mechanisms of in-context learning and emergence,
  explicitly preserves structural components while adapting emissions. This supports
  a separate rebinding assay, not automatic zero-shot transfer or proof an RNN
  implements the same factorization. Direct PDF access timed out for the root;
  the independent source pass inspected primary indexed PDF methods.
- **SUPPORTED, information-based memory under assumptions.**
  [Ganguli, Huh and Sompolinsky, PNAS 2008](https://pubmed.ncbi.nlm.nih.gov/19020074/),
  Memory traces in dynamical systems. Primary abstract and indexed paper checked.
  Fisher-information memory depends on dynamics, input alignment and noise. Do not
  treat its capacity bounds as universal laws for trained navigation RNNs or convert
  shrinking mean-state distances directly into information-loss claims.
- **SUPPORTED, spatial patterns depend on supplied statistics and constraints.**
  [Sorscher et al., NeurIPS 2019](https://papers.nips.cc/paper_files/paper/2019/hash/6e7d5d259be7bf56ed79029c4e621f44-Abstract.html),
  A unified theory for the origin of grid cells through the lens of pattern formation.
  Primary abstract and indexed PDF checked. The framework relates normative learning,
  representational symmetries and constraints to spatial patterns. Its model/input
  assumptions must be retained; it does not establish that arbitrary navigation
  tasks necessarily generate grids or that all input geometry is learned de novo.
- **SUPPORTED identity context; source-limited interpretation.**
  [UCSB ECE594N](https://gi.ece.ucsb.edu/ece-594n-special-topics-pattern-recognition),
  Geometric and Dynamical Principles of Neural Computation, lists Nina Miolane and
  the Geometric Intelligence Lab. Its course/lab pages establish the geometry/dynamics
  context, not an experimental result or an unexpressed scientific position.
  [Neurometry](https://gi.ece.ucsb.edu/neurometry) is a candidate analysis framework.
- **SUPPORTED, known-topology qualification.**
  [Acosta et al., CVPR Workshops 2023](https://openaccess.thecvf.com/content/CVPR2023W/TAG-PRA/html/Acosta_Quantifying_Extrinsic_Curvature_in_Neural_Manifolds_CVPRW_2023_paper.html),
  Quantifying Extrinsic Curvature in Neural Manifolds. The primary indexed PDF's
  Figure 2/methods specifies a topological-VAE latent space with known topology.
  Direct publisher access was blocked. This is deformation/curvature measurement
  conditional on a topology template, not independent discovery of unknown topology.
  The tool's stated invariances do not license arbitrary scaling/preprocessing.

**PROPOSED SYNTHESIS.** Treat the environment as a controlled source of legal
action–observation histories. Separate sensory identity, action-conditioned relations,
physical metric geometry and task relevance. The contrast table in design section 12
is a menu of competing-mechanism tests, not a selected experiment allocation or an
assertion of novelty. The earlier Levenstein input/objective qualifications continue
to apply. Software reuse does not transfer the validity of a biological claim.

## Joint intrinsic dimension, curvature, dynamics and biology (4 November 2026)

Owner emphasizes these quantities jointly and requests development of both models
and biological understanding, inspired by Miolane's work. Section 13 of the design
records conditional mathematics and proposed tests. No numerical estimator,
simulation, dataset analysis or new biological experiment was run.

- **SUPPORTED, fresh full primary access and biological qualification.**
  [Acosta et al., arXiv v3, 24 April 2023](https://arxiv.org/html/2212.10414v3),
  corresponding to CVPR Workshops 2023, Quantifying Extrinsic Curvature in Neural
  Manifolds. Sections 3–5 checked, including section 5.2.2. The method estimates
  extrinsic geometry through a topology-aware differentiable embedding. Its
  circular-track rat CA1 example chooses ring topology and uses measured positional
  angle to supervise latent angles. This supports behavior-anchored deformation,
  not unsupervised discovery of complete state or unknown topology. Ambient gain
  and metric changes are not covered by neuron-permutation/reparameterization
  invariance. Fresh v3 access strengthens the earlier indexed-PDF-only record;
  the earlier v2 manuscript has different title/organization and must not be merged.
- **SUPPORTED, latent computation versus linear activity dimension; PREPRINT.**
  [Dinc et al., arXiv v1, 20 February 2025](https://arxiv.org/html/2502.14337v1),
  Latent computing by biological neural networks: A dynamical systems framework.
  Primary abstract, section 2.5 and source-pass methods checked. Nonlinear embedding
  of low-dimensional latent processing can produce high linear/PCA activity
  dimension. This is not a result that intrinsic dimension must grow. Its biological
  decoding example concerns cortical visual discrimination, not developmental
  navigation or causal identification of the latent vector field. No journal
  publication status beyond this checked preprint is asserted.
- **SUPPORTED, distinct mechanisms behind memory behavior.**
  [Kurtkaya et al., ICML 2025 proceedings](https://proceedings.mlr.press/v267/kurtkaya25a.html),
  Dynamical phases of short-term memory mechanisms in RNNs. Primary proceedings
  and paper checked in the source pass. Slow-point structures and limit cycles
  support delayed-response tasks; output/reset constraints and learning conditions
  can select different mechanisms. Observing beyond the task window and changing
  a post-response training loss are different interventions. Learning-rate/delay
  relationships are specific to the analyzed models/tasks. This is computational
  evidence rather than new animal validation. No network counts are transcribed.
- **SUPPORTED, biological comparison precedents retained.**
  [Gardner et al., Nature 2022](https://www.nature.com/articles/s41586-021-04268-7)
  provides individual-grid-module topology, distinct from arena geometry and
  implementation of recurrence. [Sun et al., Nature 2025](https://www.nature.com/articles/s41586-024-08548-w)
  provides longitudinal CA1/behavior constraints. Their previously recorded
  scope/causal limits remain in force.

**MATHEMATICAL STATUS.** The design's induced metric, normal second fundamental
form and normal-acceleration identity assume a smooth full-rank embedding and
fixed positive-definite ambient metric. The forced-system acceleration expression
is the chain rule for smooth continuous-time trajectories. The polar-circle
example is a direct analytical counterexample: identical dimension/curvature can
coexist with local attraction or repulsion by changing the transverse rate.
It is not an executed simulation or claim about a trained circuit. The stated
Gaussian information metric assumes constant nonsingular covariance; it does
not replace Euclidean curvature, and variable covariance adds terms.

**PROPOSED BIOLOGICAL BRIDGE.** Compare specified latent distinctions, geometry,
temporal updating, noise sensitivity and behavior across learning or adaptation.
Declare neuronal sampling and spike/calcium observation transformations. Raw model
state, conditional means and filtered observations are different objects. Model
interventions can establish model causation; biological observational agreement
alone cannot identify recurrent connectivity or its learning rule. All proposed
tests remain behind the design-release requirement.

## Sensory capacity, depth and objectives (6 November 2026)

Source review for navigation design section 14. No numerical experiment, raw-run
recount or full-manuscript certification was performed. No borrowed empirical
number is introduced. Architectural recommendations remain proposals.

- **SOURCE-LIMITED primary review.** [Behrens et al., Neuron 2018](https://doi.org/10.1016/j.neuron.2018.10.002),
  *What Is a Cognitive Map? Organizing Knowledge for Flexible Behavior*.
  Indexed primary text and full preprint captions at
  [this manuscript mirror](https://scispace.com/pdf/what-is-a-cognitive-map-organising-knowledge-for-flexible-3rg0zciae8.pdf)
  were read. Figures 7 and 8 concern recurrent meta-learning and factorized
  sensory/structural representations. The Figure 8 caption links square periodicity
  to four-way-connected space. Publisher/local PDF access was blocked; figure
  pixels were not visually verified. These are review/model interpretations,
  not evidence that a particular neuron budget handles rich perception.
- **SUPPORTED primary preprint; version-specific figures.**
  [Whittington et al., arXiv v1](https://arxiv.org/html/2202.01682v1),
  *How to build a cognitive map: insights from models of the hippocampal formation*;
  journal title [*How to build a cognitive map*](https://www.nature.com/articles/s41593-022-01153-y).
  Text/captions connect relational generalization, latent task state and memory.
  ArXiv figures 1 and 6 artwork were visually inspected from temporary source PNGs;
  transparency obscured some labels, which were read in captions. ArXiv figures
  1/6/7/8 correspond by title to journal figures 1/2/3/4. Later hierarchy and
  factorization extensions include proposals, not universal established laws.
- **SUPPORTED primary methods.** [TEM, Cell 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7707106/),
  STAR Methods sensory inference, embedded hierarchy and optimization sections.
  Symbolic sensory coding, temporal filtering, structural/sensory conjunctions
  and fast Hebbian memory are explicit. A variational derivation motivates the
  model; implemented deterministic losses include sensory prediction and latent
  consistency. This is not raw visual learning or a learned actor-critic loop.
- **SUPPORTED primary implementation appendix.**
  [Whittington, Warren and Behrens, ICLR 2022 / arXiv v2](https://arxiv.org/html/2112.04035v2),
  *Relating transformers to models and neural representations of the hippocampal formation*.
  Recurrent action-dependent position codes interact with causal sensory retrieval.
  Appendix A.2 specifies sensory cross-entropy, position consistency and
  regularization; inputs are symbolic. The mathematical correspondence uses
  declared simplifications and does not establish arbitrary-model equivalence.
- **SUPPORTED primary indexed abstract and figure caption.**
  [Yang et al., Nature Neuroscience 2019](https://www.nature.com/articles/s41593-018-0310-2).
  Supervised recurrent models perform interrelated cognitive tasks with encoded
  stimuli/rule inputs. This is a counterexample to categorical single-RNN
  inadequacy, not evidence for our rich sensory or embodied task demands.
- **SUPPORTED primary indexed methods.**
  [Hafner et al., Nature 2025](https://www.nature.com/articles/s41586-025-08744-2).
  World-model representation, reward/continuation prediction and actor/critic
  objectives have separate roles. This is an engineering precedent, not a
  biological validation or a decision to implement imagined-policy learning here.
- **Official engineering references.** [PyTorch compile](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)
  and [activation checkpointing](https://docs.pytorch.org/docs/stable/checkpoint.html)
  describe candidate execution techniques. Their relevance does not establish
  a measured speedup, memory fit or unchanged learning for our implementation.

Local source inspection: `utils/Architectures.py` defines `RNN2L` with changed
timing/targets; it is not a controlled depth-only comparison. The custom
normalization in `utils/thetaRNN.py` differs from stock LayerNorm. No fresh
benchmark or numerical-equivalence check was run. Design statements about
capacity, objectives and populated environments are proposed contracts, not
results established by the cited sources.

## Twin worlds A1 and A2: primary-source record (added 2026-11-20, project7 comparison link)

Purpose: the design numbers of the two data-matched twins (master spec Group A, A1 and A2) and the published
statistics they are compared with. Read directly from the full text; tags stripped with a local script, no
language model between the text and the quotes. A bioRxiv preprint read by a fetch agent (10.1101/864090v1)
reports different mouse counts (4 rare, 5 frequent) from the published paper (6 and 6); only the published text
below is used.

### plitt2021 (A1 morph track)

- Source: Plitt and Giocomo (2021), Experience-dependent contextual codes in the hippocampus, Nature
  Neuroscience 24:705-714, author manuscript PMC8893323. Text: NCBI efetch
  https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=8893323&rettype=xml (fetched 2026-11-20;
  the PMC page itself returned a browser check). Snapshot: Mac scratchpad of the session, not kept.
- Track geometry. Methods, "Morphed environments": "trained mice ran down 450-cm virtual tracks to receive
  sugar-water rewards." Methods, "Place cell identification and plotting": "The track was divided into 10-cm bins,
  giving a total of 45 bins." Results, first section: "A trial began with the mouse running in a dark virtual
  corridor before entering the environment." and "At the end of the track, the mouse was immediately teleported
  back to the dark corridor to begin a new trial". The length of the dark corridor: NOT FOUND in the text.
- Cue (morph). Results, first section: "For each trial, a shared morph value, S~, was chosen for all features from
  one of five values (0, 0.25, 0.5, 0.75 and 1.0), and a jitter (uniformly distributed between −0.1 and 0.1) was
  independently added to each feature." and "we defined the overall morph value of a trial on the basis of the wall
  cues alone (the sum of the shared morph value and the jitter of the wall stimuli such that S = −0.1 to 1.1)."
  "For each trial, the morph values of the stimuli were fixed." Methods: "The tracks did not change in length nor
  were the location of salient landmarks changed." fh is "monotonic but nonlinear" in S.
- Payoff (reward) and timing. Methods, "Morphed environments": "These rewards were placed at a random location
  between 250 and 400 cm down the track. The reward location was indicated by a small white box with a blue star.
  Animals received a reward if they licked within 25 cm of the box." "rewards were omitted on 20% of trials for
  some sessions." Results: the mouse "was required to lick for a liquid reward at a visual cue randomly located on
  the back half of the track". The text gives no dependence of the reward on the morph value (the frequent-morph
  decision task of Extended Data Fig. 10 is a separate group). Inference, not a quote: the morph stimuli are on the
  walls of the whole track, so the morph is in view at every step of a trial.
- Priors. Results: rare morph, "<4% of trials with intermediate morph values before session 8"; frequent morph,
  "60% of trials with intermediate morph values before session 8". Methods, "Rare morph condition": "Only one
  session was run per day. For the first two sessions, the animals experienced trials with randomly interleaved
  S~=0 or S~=1 trials. On the third session, before imaging, the animals experienced 30–50 warm-up trials [...].
  During imaging (60–120 trials, depending on the running speed of the animal), 50% of the trials were S~=0.25, 0.5
  or 0.75 trials. [...] For the next four sessions (4–7), the animals again only experienced S~=0 and S~=1 trials.
  For session 8 and all subsequent sessions (8–N) the protocol used in the third session was repeated." Methods,
  "Frequent morph condition": "randomly interleaved S~=0,0.25,0.5,0.75 or 1.0 trials with equal probability on
  every session."
- Training schedule before the morph protocol. Methods, "Water restriction and VR training": "Training (from first
  head fixation to the beginning of the rare morph or frequent morph protocols) took 2–4 weeks." Well-trained mice
  ran "until they received around 0.8–1 ml of liquid (~200 rewards)".
- Ideal observer. Methods, "Probabilistic inference using rare and frequent morph priors": the prior is "the
  smoothed normalized histogram of previously seen fh or S values"; "we assumed that this is a Gaussian centered at
  fh with variance of 8.23 (25% of the range of wall frequencies)."
- Measured statistics, with n. Results: rare n = 6 mice (R1–R6), frequent n = 6 mice (F1–F6). Place cells: "rare =
  15,829 place cells across all S~ values, 43% of recorded population"; "frequent = 8,933 place cells [...] 30% of
  recorded population". Extreme-morph overlap: "6.07% and 1.98% of recorded cells had significant spatial
  information in both environments for rare morph and frequent morph sessions, respectively (chance 4.78% and
  1.06%, respectively; [...] N = 45 sessions pooled across all mice)". Shape: rare, "place cells maintained their
  representation until a threshold morph value (S ≈ 0.25–0.50) and then coherently switched"; frequent, "place
  cells gradually changed their representation across intermediate morph values"; similarity matrices differ
  "(P < 0.0011, two-sided permutation test using animal identities (IDs), n = 12 mice)" (Fig. 2e-h). Single
  trials: differences "significant for S~=0.25 trials after z-scoring within session similarity (P < 0.05
  two-sided mouse permutation test, n = 12 mice)" (Fig. 3c-f). Similarity fraction SF (Fig. 4; Methods "Similarity
  fraction (SF)"): SF = cos(trial, S~=1 centroid) / (cos(trial, S~=0 centroid) + cos(trial, S~=1 centroid)),
  centroids cross-validated for extreme trials. Posterior distance (Fig. 6a): "This ΔDKL measure took the expected
  sign [...] in 41 out of 45 sessions [...] (across animal mean±s.e.m.: rare ΔDKL = −0.88 ± 0.23, frequent ΔDKL =
  0.50±0.11; P<0.0011, two-sided animal permutation test, n = 12 mice)"; pooled "rare ΔDKL = −0.44, frequent ΔDKL =
  0.42" (Fig. 6b,c). Reconstructed priors (Fig. 6d): "rare ΔDKL = −0.46 ± 0.12, frequent ΔDKL = 0.46±0.07;
  P<0.0011, animal permutation test, n = 12 mice". Development: patterns "emerged early in training in most
  animals (Extended Data Figure 9a-g)".
- Derived for the twin, not a paper number: likelihood SD in S units 0.1046 = sqrt(8.23) / (8.23 / 0.25) x 1.2,
  which assumes a linear fh(S); the paper states fh(S) is nonlinear. UNVERIFIED as a property of the mice.

### spiers2015 (A2 parallel compartments; entry of 2026-10-04 above holds the rate-rank numbers)

- Source: Spiers et al. (2015), Cerebral Cortex 25(1):10-25, PMC4400414. Text: Europe PMC
  https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4400414/fullTextXML (fetched 2026-11-20 with curl).
- Geometry. Methods, "Apparatus": "60-cm high walls"; "4 identical compartments, labeled consecutively 1–4, and each
  40 cm long, 30 cm wide, connected by a corridor 120 cm long and 20 cm wide (Fig. 1A). Each compartment was
  separated from the connecting corridor by 2 narrow walls, positioned to allow a 10 cm gap through which the rat
  could enter and exit the compartment." "The entire environment was surrounded by white curtains to conceal any
  room cues, and 2 lamps behind the curtains, in the north east and south east, provided diffuse light sources."
  "The corridor is shown in rate maps, but it was excluded from the analysis". Results: "the smaller size of the
  compartment in the X-dimension (30 cm) than the Y-dimension (40 cm)". The position of the 10 cm gap along the
  compartment wall: NOT FOUND in the text (Fig. 1A only, not inspected).
- Payoff. Methods, "Recording Procedures": "For every trial, the rat was allowed to forage throughout the whole
  environment for 15 min. Cooked rice grains were scattered throughout the trial so as to motivate the rat to
  explore every region of the environment evenly and without depleting any of the compartments." Foraging only;
  no task.
- Schedule. "Ten rats experienced at least one session with the maze in the standard arrangement"; "Eight rats
  underwent a second standard trial"; between trials and sessions inner walls were swapped, outer walls swapped,
  the floor rotated, and the apparatus moved among 3 locations 30 cm apart. Trials: 15 min, 20 min delay. Start:
  "the rat was placed facing into the corner of the corridor adjacent to Compartment 1."
- Repetition measure and values. Methods, "Firing Rate Maps": each compartment "divided into an array of 9 × 12
  square bins, each 3.3 × 3.3 cm"; exclusion "Cells that fired over more than 75% of the total area of the 4
  compartments or that did not reach a peak firing rate of 0.5 Hz"; boxcar smoothing; "areas devoid of sampling
  were removed"; Pearson correlation bin by bin. Results, "Place field location repetition analysis": "bin-by-bin
  correlations between each pair of boxes, yielding a total of 6 correlation coefficient values per cell, and
  compared these correlations with those generated by randomly comparing unrelated firing fields"; "For the
  ordered data, the overall mean correlation coefficient across all 6 comparisons was 0.48 ± 0.03"; "For the
  shuffled data, the overall mean correlation was 0.01 ± 0.01"; "[t206 = 15.53, P < 0.0001]"; n = 104 cells from
  10 rats ("Place cell data (n = 104) from 10 rats"). Table 2 (ordered): 1-2 0.46, 1-3 0.43, 1-4 0.37, 2-3 0.60,
  2-4 0.46, 3-4 0.53; shuffled −0.04 to 0.05. Pair effect "[F5,618 = 4.8, P < 0.001]"; 2-3 "at 0.6, significantly
  higher than for any of the other pairs except 3 versus 4".
- Experience. Abstract: "this repetition does not diminish with extended experience." Discussion: "spatial
  discrimination did not improve with extended experience in the environment." Per-day repetition values: NOT FOUND
  in the text (only the rate analysis is split by first and last day, Fig. 6A).
- Behaviour. First exposure dwell "Percentage times for compartments 1–4 [...] 27 ± 2, 23 ± 1, 22 ± 1, and 28 ± 1"
  (n = 10 rats); end against inner "[t9 = 2.27, P < 0.05]".
- Position decoding (15-cell ensemble, 2 s window): X error "20.18 ± 0.86 bins", Y error "8.57 ± 0.51 bins".
- Not read: Grieves et al. 2016 (radial against parallel), Harland et al. 2017, Pecirno and Keinath. Any number
  from them is UNVERIFIED and is not used in the A2 draft.

## Part 5 twins A2-A4: Grieves 2016, Harland 2017, Sun 2025, Duvelle 2021 (added 2026-11-20)

Read from full text (tags stripped locally; non-breaking and thin spaces normalised before matching). Quotes were
extracted by reader agents from the local text and each load-bearing quote was then matched against the text with
grep (27 of 27 found). Figures and supplements were not read; values shown only in figures are NOT FOUND.

### grieves2016 (A2 radial compartments)

- Source: Grieves, Jenkins, Harland, Wood and Dudchenko (2016), Hippocampus 26(1):118-134, doi 10.1002/hipo.22496,
  PMC4745022; text from NCBI efetch (2026-11-20).
- Geometry. "consisted of four rectangular boxes (35 × 40 cm, width × length) with 30 cm high walls, painted blue";
  "Corridors were 20 cm wide"; "Two different corridors were used; one allowed a parallel configuration of the
  compartments, and the other allowed a 60° separation between compartments."; "the four compartments were accessed
  via a common corridor." Cue: "A 100 × 50 cm2 white sheet acted as a directional cue". Door size and position: NOT
  FOUND. How the rat moved between compartments during recording: NOT FOUND.
- Measure. 3 cm bins, Gaussian smoothing (sigma NOT FOUND); radial maps "rotated around the compartment center to
  align them vertically before correlation"; Pearson r over "the six unique compartment pairs", pairs with peak rate
  above 1 Hz in one or both; shuffle "paired randomly without replacement".
- Values (Experiment 2: 4 rats; 534 parallel and 755 radial cell records, not unique cells). Parallel against
  shuffle "t(2290) = 38.8, P < 0.001" "(d = 0.83)"; radial "the effect size was small (d = 0.11)"; parallel against
  radial "all cells: t(1287) = 22.3, P < .0001". Mean r per configuration: NOT FOUND (Fig. 5B only). Experiment 3,
  no orientation cue (5 rats; 238 and 301 cells): "F(1,532) = 366.1, P < 0.001; Cohen's d = 1.64". Repetition did
  not change "over the two‐week course of the recording experiment". Source inconsistency: Experiment 1 reports
  "F(1,10) = 5.6, P < 0.0002" (F(1,10) = 5.6 gives p of about 0.04); not used.
- Twin deviation: a gridworld cannot hold 60°; the radial twin uses compartments rotated by 90° around a common hub.

### harland2017 (A2 degraded head direction)

- Source: Harland, Grieves, Bett, Stentiford, Wood and Dudchenko (2017), Current Biology 27(17):2706-2712, doi
  10.1016/j.cub.2017.07.071, PMC5607353; text from Europe PMC (2026-11-20).
- Manipulation. Bilateral ibotenic acid in the lateral mammillary nuclei (LMN); "it abolishes head direction
  signals in the ADN and PoS" (by citation; head-direction cells were not recorded in these rats). Lesion extent
  "62.7% to 100% with a mean lesion size of 82.7%"; the effect "was not complete in all animals".
- Apparatus: "35 × 40 × 30 cm (width x length x height) wooden boxes", alleyways "20 cm wide"; "four identical
  compartments" arranged in parallel and radially (angle: NOT FOUND in this text; see Grieves 2016); "did not contain
  any explicit polarizing landmarks". Sessions: 18 min per configuration. Rats: 6 LMN, 6 sham.
- Measure: Pearson r between compartment maps with mean rate above 1 Hz in one or both; radial maps rotated.
- Values: "maze × group interaction: F(1,10) = 13.60, p < 0.005"; sham parallel against radial "t(5) = 11.56;
  p < 0.001"; LMN "t(5) = 2.34; p = 0.066"; parallel r ≥ 0.5 "65% for the Sham group; 63% for the LMN-lesion group";
  sham radial "(82%) here were low (r ≤ 0.5)"; LMN radial "a substantial fraction (44%) of cells [...] showed high
  (r ≥ 0.5) correlations"; effect sizes against shuffle: sham parallel d = 1.08, LMN parallel d = 1.02, LMN radial
  d = 0.53, "Sham radial correlations (d = 0.07)". Group mean r: NOT FOUND (Fig. 1C only).
- Twin: degraded head direction = the uninformative signal (`hd='const'`), the abolished case.

### sun2025 (A3 cue-delay track)

- Source: Sun, Winnubst, Natrajan, ..., Spruston (2025), Nature 640:165-175, doi 10.1038/s41586-024-08548-w,
  PMC11964937; text from Europe PMC (2026-11-20).
- Track: "a virtual 230-cm corridor"; "the indicator cue (40 cm long) and the two reward cues (near or far; 20 cm
  long)"; "The two trial types shared identical visual cues at all locations except the indicator region."; end
  "brick wall" then "a 2-s period of dark screens". The paper's own symbol model (Methods, CSCG): "Each 10-cm segment
  of the track was represented by a single sensory symbol"; RNN sequences (Methods, Vanilla RNNs): near
  "1,1,1,1,1,1,2,2,2,2,1,1,1,4,6,1,1,1,5,5,1,1,0", far "1,1,1,1,1,1,3,3,3,3,1,1,1,4,4,1,1,1,5,6,1,1,0" ('1' grey,
  '2'/'3' near/far cue, '4'/'5' near/far reward cue, '6' reward, '0' teleport). Trial types: probability 50%, with
  limited Poisson repeats (lambda 0.7, at most 3).
- Lengthened grey: "the linear track was extended from 230 cm to 330 cm"; reward positions moved "from [130, 150]
  cm to [180, 200] cm" (near) and "[180, 200] cm to [280, 300] cm" (far); interleaved every 5 or 6 trials; n = 3
  mice; no statistic reported (qualitative: near-trial pre-R1 cells "maintained their activity throughout the
  extended segment").
- Measures: population vector correlation between trial types per 5 cm bin; pre-R1 against pre-R2 "P = 9.96 × 10−5,
  97 total sessions from 11 mice"; order "off-diagonal elements decorrelated first, followed by the pre-R2 region,
  and finally the pre-R1 region". No decoding analysis in the paper.
- Models: vanilla RNNs "trained to predict the next sensory input" with ReLU or sigmoid units reached high accuracy
  "without developing the orthogonalized representations"; softmax RNNs did; LSTM and transformer did not unless the
  cost penalised correlation; the CSCG reproduced the learning order.

### duvelle2021 (A4 four connected rooms)

- Source: Duvelle, Grieves, Liu, Jeffery, Spiers et al. (2021), Current Biology, doi 10.1016/j.cub.2021.01.005,
  PMC7988036; text from NCBI efetch (XML malformed; tags stripped by regex) (2026-11-20).
- Environment: "four 60x60 cm gray-painted wooden boxes connected to each other via four 16x16 cm dark gray door
  systems"; "four geometrically identical boxes arranged in a square"; "All walls were 20 cm high"; saloon doors that
  "look and feel the same from a rat's point of view whether locked or not"; each box has "two 'dummy doors'" on its
  external sides; "distinct distal visual cues on each wall" of the room. The paper has no cue-removal condition
  (with and without distal cues is our manipulation). Floor and curtains: NOT FOUND.
- Task: goal box signalled by a bell, food thrown there; 5 sessions per day (all open, closed or one-way, all open),
  "Sessions lasted 23 min on average"; 5 rats; "261 place cells in Closed-Door [...] and 161 place cells in One-Way".
- Measures and values: 2 cm bins, Gaussian 2.5 bins; Pearson r of box maps with peak above 1 Hz in one; self against
  other boxes "Closed-Door: t(182) = 58.7, p < 0.001"; cross-box correlations "skewed toward low values (median
  0.10)"; adjacent against diagonal boxes not different; Bayesian decoding of 16 quadrants (accuracy in Fig. 4H
  only). Analysis against time since entering a box: NOT FOUND (our measure).
- Data: EBRAINS https://doi.org/10.25493/7NJQ-ANH.

## Figure 6 animal comparison values (added 2026-11-21)

Purpose: the published animal values for A1 and A2, beside the model values on the twin worlds (figure 6). Every
quote below was matched again on 2026-11-21 against full text fetched afresh (Plitt: NCBI efetch PMC8893323; Spiers:
Europe PMC PMC4400414; Grieves: NCBI efetch PMC4745022; Harland: Europe PMC PMC5607353; non-breaking spaces
normalised). Model values: `cpu-angad:~/symm/results/project7/twins_20261120/results_v3/` (repetition rule v2) and
`fig6_20261120/models/a1_model_repetition.json`. The animal statistics differ from the twins' in units, inclusion rules
and smoothing, so each row is a comparison of direction and rough size, not of equal quantities.

| Row | Animal value (n) | Source, location | Model value on the twin (Bayes / SR rows / SR eig) |
|---|---|---|---|
| A1 rare: remapping shape | "maintained their representation until a threshold morph value (S ≈ 0.25–0.50)" (6 mice) | [Plitt and Giocomo 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8893323/), Results, Fig. 2a,b | normalised SF at shared 0.25: 0.089 / 0.500 / 0.726 (a1.json, 2,309 trials) |
| A1 frequent: remapping shape | "gradually changed their representation across intermediate morph values" (6 mice) | Plitt and Giocomo 2021, Results, Fig. 2c,d | 0.127 / 0.500 / 0.613 |
| A1 rare against frequent at S~ = 0.25 | group difference "(P < 0.05 two-sided mouse permutation test, n = 12 mice)"; direction inferred from the threshold quote above, not stated as a number | Plitt and Giocomo 2021, Results, Fig. 3c-f | Bayes difference frequent minus rare 0.038; SR rows 0.000 |
| A1 posterior distance | ΔD_KL rare −0.88 ± 0.23, frequent 0.50 ± 0.11 (n = 12 mice); pooled −0.44 and 0.42 | Plitt and Giocomo 2021, Fig. 6a; Fig. 6b,c | not computed: needs the fh(S) map, not given in the text |
| A1 extremes overlap | 6.07% (rare) and 1.98% (frequent) of cells with fields in both S~ = 0 and S~ = 1, chance 4.78% and 1.06% (N = 45 sessions) | Plitt and Giocomo 2021, Results, Extended Data Fig. 4a | extremes repetition index (a different statistic): 0.120 / 0.118 / 0.651 rare; 0.238 / 0.278 / 0.737 frequent (457 trials) |
| A1 SF curve values | NOT FOUND in the text (Fig. 4 only); UNVERIFIED | Plitt and Giocomo 2021, Fig. 4b,c | as above |
| A2 parallel repetition | mean r over 6 compartment pairs 0.48 ± 0.03; shuffle 0.01 ± 0.01 (104 cells, 10 rats) | [Spiers et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4400414/), Results and Table 2 | compartments_full: 0.000 / 0.000 / 0.186 |
| A2 parallel pairs | 1-2 0.46, 1-3 0.43, 1-4 0.37, 2-3 0.60, 2-4 0.46, 3-4 0.53 | Spiers et al. 2015, Table 2 | Bayes 0.000 for every pair; SR eig 0.165, 0.155, 0.138, 0.259, 0.199, 0.253 |
| A2 parallel against shuffle | d = 0.83 (534 cell records, 4 rats) | [Grieves et al. 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4745022/), Results, Fig. 6A | see compartments_full |
| A2 radial against shuffle | d = 0.11 (755 cell records, 4 rats) | Grieves et al. 2016, Results | radial_full: 0.000 / 0.000 / 0.165 |
| A2 parallel against radial, no orientation cue | Cohen's d = 1.64, F(1,532) = 366.1 (238 and 301 cells, 5 rats) | Grieves et al. 2016, Experiment 3, Fig. 9B | difference parallel minus radial: 0.000 / 0.000 / 0.021 |
| A2 mean r per configuration | NOT FOUND in the text (Grieves Fig. 5B; Harland Fig. 1C); UNVERIFIED | | |
| A2 heading, parallel (sham against LMN) | high in both groups, "t(10) = 1.06; p = 0.31"; correlations r ≥ 0.5: "65% for the Sham group; 63% for the LMN-lesion group" (fractions of correlations); 6 and 6 rats | [Harland et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5607353/), Results, Fig. 1C; section "The Distribution of Correlations" | compartments_const minus compartments_full: 0.000 / 0.000 / 0.000 (the oracle predicts no heading effect) |
| A2 heading, radial (sham against LMN) | "t(5.2) = 3.30; p = 0.021"; sham "(82%)" of correlations low (r ≤ 0.5); LMN "a substantial fraction (44%)" of cells high (r ≥ 0.5) | Harland et al. 2017, Results, the sentence after the Fig. 1C citation (no figure named); section "The Distribution of Correlations" | radial_const minus radial_full: 1.000 / 0.000 / 0.000 |
| A2 effect sizes against shuffle | sham parallel d = 1.08, LMN parallel d = 1.02, LMN radial d = 0.53, sham radial d = 0.07 | Harland et al. 2017, Results | not computed for models (no shuffle distribution of seeds) |
| A2 maze × group | F(1,10) = 13.60, p < 0.005 | Harland et al. 2017, Results | |
| A2 odour (proposed experiment) | no animal data | | odour_shared minus odour_identity: 0.000 / 0.000 / 0.000 |

Reading. The animals repeat in parallel compartments (0.48) where the Bayesian model on the twin does not (0.000) and
the SR rows do not (0.000); the SR eigenvectors repeat weakly (0.186). Abolishing head direction leaves parallel
repetition unchanged in rats (p = 0.31), as the oracle predicts for the twin, and raises radial repetition (p = 0.021),
where the Bayesian model moves from 0.000 to 1.000. Neither rival model reproduces the parallel repetition, so the
animal-to-network comparison is the test of figure 6, not the models.

- Parent re-check (21 November 2026), Europe PMC full-text XML (https://www.ebi.ac.uk/europepmc/webservices/rest/<PMCID>/fullTextXML; the PMC pages served a bot check): Spiers et al. 2015 (PMC4400414), Results: "the overall mean correlation coefficient across all 6 comparisons was 0.48 ± 0.03 ... For the shuffled data, the overall mean correlation was 0.01 ± 0.01"; "Ten rats ... 104 cells met our acceptance criteria". Verified. Grieves et al. 2016 (PMC4745022): "Fig. 9 B; Univariate ANOVA: F (1,532) = 366.1, P < 0.001; Cohen's d = 1.64"; parallel against shuffle "t (2290) = 38.8 ... ( d = 0.83)"; radial against shuffle "t (2961) = 5.8 ... ( d = 0.11)". Verified. Correction: the two shuffle effect sizes are over 2,291 and 2,962 correlations from 534 and 755 cells, not over "cell records". Harland et al. 2017 (PMC5607353): "t(10) = 1.06; p = 0.31" (parallel) and "t(5.2) = 3.30; p = 0.021" (radial, equal variances not assumed). Verified.

Correction (2026-11-21, 09:10 UTC), section "Figure 6 animal comparison values": Grieves et al. 2016 effect sizes against
the shuffle are over correlations, not cells. d = 0.83 (parallel) goes with "t(2290) = 38.8", so about 2,291 compartment-
pair correlations; d = 0.11 (radial) goes with "t(2961) = 5.8", about 2,962 correlations. The rows above that give "534
cell records" and "755 cell records" as their n should read these correlation counts; 534 and 755 are the cell records
behind them. Values unchanged. (Pointed out by the parent's independent re-check.)

Wording (2026-11-21, 09:20 UTC), section "Figure 6 animal comparison values", replacing "cell records" in the rows and in
the correction above: Grieves et al. 2016 parallel against shuffle, d = 0.83 over 2,291 correlations from 534 cells;
radial against shuffle, d = 0.11 over 2,962 correlations from 755 cells (4 rats; the paper notes the number of unique cells
is lower, as cells were not tracked across days). This wording is used in the figure 6 table and legend.

## History-dependent remapping and acquired distinctions: source check (added 2026-11-21)

Question: do the 21 sources cited in the reframing plan ("What a predictive map keeps": how a predictive learner
acquires distinctions over learning, against history-dependent hippocampal remapping) say what the plan claims, and
what are the exact protocols of Colgin et al. 2010 and Carpenter et al. 2015 for simulated twins? Every source was
re-read on 2026-11-21; earlier entries in this file were not used as evidence. Routes: Europe PMC fullTextXML and NCBI
efetch (OA texts); PubMed efetch (abstracts); arXiv abstract pages; NeurIPS proceedings pages; bioRxiv API and full
text. Colgin 2010 is not in the PMC OA subset and the PMC page served a reCAPTCHA to the Mac; the PMC HTML was read
through `curl` on cpu-angad. Status key: VERIFIED (source supports the claim as worded), CORRECTED (claim or
metadata changed), UNVERIFIED (source not read). Quotes are verbatim, 40 words or fewer.

| # | Source | Status | Supporting passage | Correction or scope | URL |
|---|---|---|---|---|---|
| 1 | Lever, Wills, Cacucci, Burgess, O'Keefe 2002, Nature 416:90-94, doi 10.1038/416090a | VERIFIED (abstract and figure titles; body paywalled) | "the hippocampal-place-cell representations of those environments gradually and incrementally diverge; this divergence is specific to environmental shape, occurs independently of explicit reward, persists for periods of at least one month"; Fig. 2 title: "Repeated exposure to circle and square enclosures increases place field divergence." | "A long time" is "at least one month". The divergence is gradual and transfers to new enclosures of the same shape. Key `lever2002` in `Report/references.bib` is a different paper (Lever, Burton, O'Keefe, Rev Neurosci 2002). | https://pubmed.ncbi.nlm.nih.gov/11882899/ ; https://www.nature.com/articles/416090a |
| 2 | Bostock, Muller, Kubie 1991, Hippocampus 1(2):193-205, doi 10.1002/hipo.450010207 | VERIFIED (abstract only) | "similar in the presence of the white and black cards during initial black card exposures. During subsequent presentations of the black card, the spatial firing patterns associated with the 2 cards became distinct" | Cylinder; 36 cells. Per-rat counts and the number of exposures to differentiation are in the body, which was not read: UNVERIFIED. | https://pubmed.ncbi.nlm.nih.gov/1669293/ |
| 3 | Wills, Lever, Cacucci, Burgess, O'Keefe 2005, Science 308:873-876, doi 10.1126/science.1108905 | VERIFIED, scope added | "Almost all simultaneously-recorded cells (28/33) showed an abrupt switch from the square-like pattern to the circle-like one across the octagonal series." | Reported animals are a subset: "Of the 6 animals, one failed to show rapid remapping in the morph square and wooden circle, and one did not show wooden circle to morph-circle pattern transfer. This paper describes results from the remaining 4 animals." Training enclosures differed in material. In the second octagon series 2 of 4 rats switched at a different point. | https://pmc.ncbi.nlm.nih.gov/articles/PMC2680068/ |
| 4 | Colgin, Leutgeb S, Jezek, Leutgeb JK, Moser EI, McNaughton, Moser M-B 2010, J Neurophysiol 104(1):35-50, doi 10.1152/jn.00202.2010 | CORRECTED | Abstract: "As predicted from attractor-map theory, the latter animals expressed abrupt transitions between representations at the midpoint of the morph series." "the former group expressed no evidence of attractor dynamics during the morph series; there was only a gradual transition between endpoints." | The abrupt/gradual result is supported. "This explains the disagreement" is stronger than the source: Introduction, "Thus we conjectured that the reason for the differences between the two studies (Leutgeb JK et al. 2005a; Wills et al. 2005) was that"; Discussion, "The included rats in the Wills et al. (2005) study may reflect this mechanism." The two groups also differed in cue (white cue card against LED light bars), early circle enclosure (white fiberglass against morph circle), and pretraining (3-7 days of 20-min sessions, double group only); 4 rats per group. Both groups were tested in one central location; the separate locations were training only. | https://pmc.ncbi.nlm.nih.gov/articles/PMC2904215/ |
| 5 | Carpenter, Manson, Jeffery, Burgess, Barry 2015, Curr Biol 25(9):1176-1182, doi 10.1016/j.cub.2015.02.037 | VERIFIED, scope added | "During initial exposures to the multicompartment environment, grid firing patterns were dominated by local environmental cues, replicating between the two compartments. However, with prolonged experience, grid cell firing patterns formed a single, continuous representation that spanned both compartments." | The transition is gradual: "These observations argue against an abrupt change in representation." Cells were not followed through the whole transition. | https://pmc.ncbi.nlm.nih.gov/articles/PMC4425461/ |
| 6 | Fyhn, Hafting, Treves, Moser M-B, Moser EI 2007, Nature 446:190-194, doi 10.1038/nature05601 | VERIFIED (abstract) | "Whereas rate remapping is associated with stable grid fields, global remapping is always accompanied by a coordinate shift in the firing vertices of the grid cells." | Realignment is shift and rotation: "Grid fields of co-localized medial entorhinal cortex cells move and rotate in concert during this realignment." | https://pubmed.ncbi.nlm.nih.gov/17322902/ |
| 7 | Sanders, Wilson, Gershman 2020, eLife 9:e51140, doi 10.7554/eLife.51140 | VERIFIED | "We address these ambiguities by formalizing remapping in terms of hidden state inference." | Title: "Hippocampal remapping as hidden state inference". | https://pmc.ncbi.nlm.nih.gov/articles/PMC7282808/ |
| 8 | George, Rikhye, Gothoskar, Guntupalli, Dedieu, Lázaro-Gredilla 2021, Nat Commun 12:2392, doi 10.1038/s41467-021-22559-5 | VERIFIED, metadata added | "Here we propose a specific higher-order graph structure, clone-structured cognitive graph (CSCG), which forms clones of an observation for different contexts" | Article number 2392. Title: "Clone-structured graph representations enable flexible learning and vicarious evaluation of cognitive maps". | https://pmc.ncbi.nlm.nih.gov/articles/PMC8062558/ |
| 9 | Raju, Guntupalli, Zhou, Wendelken, Lázaro-Gredilla, George 2024 | VERIFIED; venue supplied | "Our model, clone-structured causal graph (CSCG), employs higher-order graph scaffolding to learn latent representations by mapping aliased egocentric sensory inputs to unique contexts." | Published venue: Science Advances 10(31):eadm8470, 2024, doi 10.1126/sciadv.adm8470. Here CSCG expands to "clone-structured causal graph", not "cognitive graph" as in item 8. | https://pmc.ncbi.nlm.nih.gov/articles/PMC11290523/ |
| 10 | Recanatesi, Farrell, Lajoie, Deneve, Rigotti, Shea-Brown 2021, Nat Commun 12:1417, doi 10.1038/s41467-021-21696-1 | VERIFIED | "Our goal is to build theoretical and data-analytic tools that explain why a predictive learning process leads to low-dimensional maps of the latent structure of the underlying tasks" | Title: "Predictive learning as a network mechanism for extracting low-dimensional latent space representations". | https://pmc.ncbi.nlm.nih.gov/articles/PMC7930246/ |
| 11 | Levenstein, Efremov, Henha Eyono, Peyrache, Richards 2024, bioRxiv, doi 10.1101/2024.04.28.591528 | CORRECTED (scope) | "Offline simulations only emerged in networks that used recurrent connections and head-direction information to predict multi-step observation sequences, which promoted the formation of a continuous attractor" | Multi-step prediction is one of three joint conditions (recurrence, head-direction input, multi-step prediction), not a sole requirement. Still a preprint: bioRxiv API lists v1 2024-04-29 and v2 2024-06-04, published link "NA". | https://api.biorxiv.org/details/biorxiv/10.1101/2024.04.28.591528 |
| 12 | Shilova, Sharafeldin, Balakrishnan, Choi 2026, arXiv:2605.27929 | CORRECTED (author order, title) | "Exploratory agents develop representations that are more spatially organized and better preserve the structure of maze transitions in latent space. In contrast, exploitative agents learn less organized representations." | Author order is Shilova, Sharafeldin, Balakrishnan, Choi. Title: "Exploratory Experience Shapes the Geometry of Predictive Representations". The model is predictive coding in a tree-like maze; "reward-driven" is the exploitative regime ("predicted reward during exploitation"). Preprint, v1 2026-05-27. | https://arxiv.org/abs/2605.27929 |
| 13 | Chizat, Oyallon, Bach 2019, NeurIPS | VERIFIED | "this "lazy training" phenomenon is not specific to over-parameterized neural networks, and is due to a choice of scaling, often implicit, that makes the model behave as its linearization around the initialization" | Title: "On Lazy Training in Differentiable Programming". Pages 2933-2943 from Semantic Scholar metadata only. | https://papers.nips.cc/paper/2019/hash/ae614c557843b1df326cb29c57225459-Abstract.html ; https://arxiv.org/abs/1812.07956 |
| 14 | Flesch, Juechems, Dumbalska, Saxe, Summerfield 2022, Neuron 110(7):1258-1270.e11, doi 10.1016/j.neuron.2022.01.005 | VERIFIED, erratum noted | "During lazy learning the input dimensionality is expanded by random projections to the network hidden layer, whereas in rich learning hidden units acquire structured representations that privilege relevant over irrelevant features." | Crossref records an erratum: Neuron 110(24):4212-4219, doi 10.1016/j.neuron.2022.12.004 (21 Dec 2022). Its content was not read. | https://pmc.ncbi.nlm.nih.gov/articles/PMC8992799/ |
| 15 | Farrell, Recanatesi, Shea-Brown 2023, Curr Opin Neurobiol 83:102780, doi 10.1016/j.conb.2023.102780 | VERIFIED (abstract) | "lazy networks solve tasks by making small changes in connectivity, while rich networks solve tasks by significantly modifying weights throughout the network" | Title: "From lazy to rich to exclusive task representations in neural networks and neural codes". | https://pubmed.ncbi.nlm.nih.gov/37757585/ |
| 16 | Liu, Baratin, Cornford, Mihalas, Shea-Brown, Lajoie 2024, ICLR | VERIFIED, scope added | "high-rank initializations typically yield smaller network changes indicative of lazier learning [...] Conversely, low-rank initialization biases learning towards richer learning." | Exception in the same abstract: "lazier learning can still occur with a low-rank initialization that aligns with task and data statistics." Title: "How connectivity structure shapes rich and lazy learning in neural circuits". Venue from the arXiv comment "Published at ICLR 2024". | https://arxiv.org/abs/2310.08513 |
| 17 | Saxe, McClelland, Ganguli 2019, PNAS 116(23):11537-11546, doi 10.1073/pnas.1820226116 | VERIFIED (metadata, abstract) | "We find exact solutions to this learning dynamics that yield a conceptual explanation for [...] the hierarchical differentiation of concepts through rapid developmental transitions" | No content claim was made in the plan. | https://pubmed.ncbi.nlm.nih.gov/31101713/ |
| 18 | Hermann, Lampinen 2020, NeurIPS, pp. 9995-10006 | VERIFIED, scope added | "the model preferentially represents one, and its preference reflects what was most linearly decodable from the untrained model. [...] in some cases, an easier, weakly predictive feature can suppress a more strongly predictive, but more difficult one." | The suppression result holds "in some cases". Title: "What shapes feature representations? Exploring datasets, architectures, and training". | https://papers.nips.cc/paper/2020/hash/71e9c6620d381d60196ebe694840aaaa-Abstract.html |
| 19 | Lampinen, Chan, Hermann 2024, TMLR | VERIFIED (arXiv; OpenReview blocked) | "features that are simpler to compute or learned first tend to be represented more strongly and densely than features that are more complex or learned later, even if all features are learned equally well." | Title: "Learned feature representations are biased by complexity, learning order, position, and more". TMLR from the arXiv comment; year 2024 from arXiv v3 (20 Sep 2024). The OpenReview record returned a challenge page: TMLR date UNVERIFIED. | https://arxiv.org/abs/2405.05847 ; https://openreview.net/forum?id=aY2nsgE97a |
| 20 | Schaeffer, Khona, Fiete 2022, NeurIPS, pp. 16052-16067 | VERIFIED | "we demonstrate that the results of such models may be more strongly driven by particular, non-fundamental, and post-hoc implementation choices than fundamental truths about neural circuits" | Full title: "No Free Lunch from Deep Learning in Neuroscience: A Case Study through Models of the Entorhinal-Hippocampal Circuit". | https://proceedings.neurips.cc/paper_files/paper/2022/hash/66808849a9f5d8e2d00dbdc844de6333-Abstract-Conference.html |
| 21 | Pecirno, Keinath, bioRxiv, doi 10.1101/2024.11.25.625265 | CORRECTED (title, date, publication) | "PV structures were significantly correlated with cumulative successor structures in only one case: when inputs were geometrically structured and predictive encoding was learned separately for each compartment (multi-SR)." | The cited title is v2 (2025-09-24). v1 (2024-11-25) is "Idiosyncratic navigation determines mouse CA1 representational structure in a multicompartment environment". Published: Curr Biol 35(24):6100-6113.e4, 2025, doi 10.1016/j.cub.2025.11.010, "Environmental representations in mouse hippocampal CA1 reflect the predictive structure of navigation". SR answer: yes, but only the per-compartment SR; "environment-wide encoding of predictive structure (SR) failed to produce significant correlations even when inputs were geometrically structured." The multi-SR uses "the M corresponding to the currently occupied compartment": compartment identity is given to the model, not learned. 11 mice. | https://www.biorxiv.org/content/10.1101/2024.11.25.625265v2.full ; https://pubmed.ncbi.nlm.nih.gov/41352349/ |

Counts: 21 sources; 17 VERIFIED (several with scope notes; 9 had its venue supplied), 4 CORRECTED (4, 11, 12, 21),
0 UNVERIFIED as a whole. Parts left UNVERIFIED: Bostock body,
Lever body, Fyhn body, Farrell body, Flesch erratum content, Lampinen TMLR date.

### Colgin et al. 2010 protocol (J Neurophysiol 104:35-50; PMC2904215, read 2026-11-21)

- Subjects: "Eight male Long Evans rats (four each for single location training and double location training
  groups; ∼350–450 g)" (Methods, Subjects). Food deprived to about 90% weight; tested in dark phase.
- Recording: hyperdrive with 12 tetrodes, "Approximately half of the tetrodes were lowered to CA3 and the others
  were turned down to CA1" (Methods, Surgery). LED tracking at 50 Hz.
- Room: "a black-curtained, circular testing arena, 2.5 m in diameter. Test boxes were placed on a table in the
  center of the arena" (Methods, Testing procedures). Foraging for chocolate cereal crumbs. 20-min rest in a flower
  pot outside the curtains before and after every session. Same carry trajectory, entry site and orientation.
- Enclosures (Methods, Single location training): white circle, fiberglass, "79 × 50 cm (diameter × height)"; morph
  box of "32 rectangular pieces of lightweight aluminum (7.5 × 50 cm [width × height])", configurable as "a
  62-cm-sided square, a 79-cm-diameter circle, and a series of four polygonal shapes". Intermediates are octagons;
  "2:6 indicates 4 walls composed of 2 segments and 4 walls composed of 6 segments" (Fig. 1 legend). Vinyl floor,
  constant.
- Single location group, location and cue: "the center of each shape was always placed in the same location"; "A
  white cue card (102 × 77 cm [width × height]) was taped to the curtains on one side of the arena". No pretraining.
- Single location schedule (Fig. 1 legend): days 1-3, "morph square–white circle" × 3 (6 sessions); day 4, morph
  square–white circle, then morph square–morph circle × 2; days 5-6, "morph square–morph circle" × 3; day 7, morph
  test. "Each session was 10 min in duration."
- Double location group, apparatus (Methods, Double location training): "no external cue card was used. Two
  side-by-side light bars containing four LEDs each (14 cm total length)" at "3 cm below the top of the north wall,
  in all enclosures"; these were the only illumination. "Double morph": morph square and morph circle, 30 pieces
  each, "with a 15-cm-wide gap left open on one side of each shape where the corridor was located". Corridor
  "22.5 × 50 × 15 cm [length × height × width]", a door at each end. The Fig. 2 schematic shows the square west,
  the circle east and the corridor between them; the distance between box centres is NOT REPORTED.
- Double location schedule (Fig. 2 legend): pretraining 3-7 days of "three 20-min sessions in the double morph box
  with the corridor open"; day 1 the same; day 2, one 20-min open session, then 10-min square/circle sessions with
  doors closed; day 3, two closed-door sessions, then single morph square and circle "placed in the double morph box
  square and circle locations"; day 4, first pair as day 3, then "the morph square and circle were placed in a
  common, central location"; days 5-6 identical to the single group; day 7 morph test.
- Morph sequence, day 7, both groups (Fig. 1 and Fig. 2 schematics): square, circle, 2:6, 4:4, 1:7, 3:5, square,
  circle; 10 min each; fixed order "alternating between square-like shapes and circle-like shapes, as in Wills et al.
  2005" (Fig. 1 legend). Circle-like: circle, 4:4, 3:5 (Results, double group). Plot order (Fig. 10): circle, 4:4,
  3:5, 2:6, 1:7, square. One morph day. Criterion for moving to the morph day: NOT REPORTED (fixed day 7).
- Cells (Methods): single group day 4, 55 CA3 and 70 CA1 (4 rats); day 7, 85 CA3 and 78 CA1 (4 rats). Double group
  day 4, 46 CA3 (4 rats) and 29 CA1 (3 rats); day 7, 84 CA3 and 32 CA1 (4 rats).
- Rate maps: 5 × 5 cm bins, "smoothing with a 5.16 cm SD Gaussian" (Methods, Spike sorting and place fields).
- Spatial correlation (Methods): per cell, pixel-wise rate correlation across trials; "Pixels visited <150 ms in
  either one of the trials and pixels not common to both maps were excluded." Chance from 1,000 random cell pairings.
- Population vector correlation (Methods): rate maps stacked over cells per 5 × 5 cm bin; CA3 and CA1 separate.
  Cross-correlation: one stack shifted in 5-cm steps up to 50 cm; a central peak means unchanged field locations.
- Rate overlap (Methods): ratio of mean rates, smaller over larger; cells active if >0.25 Hz in at least one shape.
- Abrupt/gradual criterion (Methods, In-field rate analysis): in-field rate from the largest connected region above
  20% of peak of the average map; field included if in-field rate "was >2 Hz in at least one of the morph shapes"
  (Results says "≥2 Hz"); "Sigmoid functions were fit [...] Fits with values of P < 0.05 were considered
  significant." Transition point = sigmoid step location. Group proportions by binomial test, slopes by Mann-Whitney.
- Key numbers, single group day 7: CA3 PV "significant linear trend [...] (P < 0.008), with no evidence of an abrupt
  transition"; order interaction F(1,286) = 18.3, P < 0.001 (Results; Fig. 5; Table S2). CA3 sigmoid fits 11 of 28
  fields from 85 cells; CA1 8 of 38 fields from 78 cells (Fig. 6; Fig. S4). CA1 spatial correlations ">0.6" for all
  session pairs (Table S2).
- Key numbers, double group day 7: CA3 PV square against circle 0.03 ± 0.11, against 4:4 0.02 ± 0.09, against 3:5
  0.03 ± 0.11 (Results; Fig. 10C; Table S4). CA3 sigmoid fits 34 of 51 fields from 84 cells; against the single
  group Z = −2.35, P < 0.01 one-tailed. Slopes 35.2 ± 12.4 (CA3) and 26.7 ± 14.5 (CA1), against 7.4 ± 2.2 and
  4.4 ± 2.2; Mann-Whitney P < 0.01 and P < 0.03. CA3 transitions at the midpoint 30 of 34 (Fig. 11; Fig. S9A). CA1
  sigmoid fits 9 of 21 fields from 32 cells, Z = 1.77, P < 0.05 one-tailed, not significant two-tailed; 7 of 9 at the
  midpoint (Fig. S9B).
- Key result, double group day 4: separation kept after the move to one location; square-circle PV and spatial
  correlations rose, "however, this effect was relatively small" (Results; Fig. 8; Table S3).

### Carpenter et al. 2015 protocol (Curr Biol 25:1176-1182; PMC4425461 and Document S1, read 2026-11-21)

- Subjects: "8 experimentally naïve, male Lister Hooded rats (275-400g at surgery)"; 90% weight (Supplemental
  Experimental Procedures, Animals). Microdrives over dorsolateral mEC (2 rats also hippocampus).
- Screening box: "a square 1mx1m environment comprising four 60cm high grey walls", black floor sheet, room with
  "a number of distal landmarks" (Supplemental, Electrophysiological recording). Each session began with a 20-min
  baseline there.
- Multicompartment environment: "two 90x90x50cm compartments connected by a 180x40x50cm corridor"; "Painted matte
  black", transparent Perspex floor on a black groundsheet, "surrounded by four black curtains organised in a
  square" (Supplemental, Experimental environment and protocol). Connection: "Into the north face of each compartment
  was cut a trapezoidal doorway, measuring 10cm across at its base and 50cm across at its top." The corridor runs
  along the north faces: inferred from the 180 cm length and the north doorways, not stated. The compartments are
  "separated by the gap created by the central wall" (Supplemental, Analyses i).
- Cues: one light per compartment "at the centre of the south wall, 40cm from the floor", seen only through "a 3cm
  diameter window"; "No other light source was present." Tether counterbalanced so that "no directional cue was
  provided" (Supplemental).
- Trial: rat placed in the corridor facing north; 40 min "or when the rat had satisfactorily covered the entire
  environment". Between the two trials the floor was "rotated 180º" and cleaned, and compartments were swapped west
  and east (Supplemental).
- Schedule: "Rats ran at most one session per day for a maximum of 20 sessions" (Experimental Procedures).
  Recording continued while "at least one grid cell was still identifiable during screening" (Supplemental).
  Pretraining duration in the screening box: NOT REPORTED. Days between sessions: NOT REPORTED.
- n: 85 grid cells, 8 rats (Results); "recorded across 99 sessions"; "144 grid cell/session conjunctions"; 115 of
  144 held across both trials (Supplemental, Analyses i).
- Grid inclusion: gridness (Sargolini 2006) above the 99th percentile of 1,000 shuffles with spike times shifted by
  at least 20 s; mean screening gridness 0.89 (Experimental Procedures). Rate maps 2 × 2 cm bins; smoothed maps use a
  "5x5bin boxcar filter" (Supplemental).
- Between-compartment correlation: "Pearson product-moment correlation coefficient [...] comparing the firing rates
  in equivalent bins of the smoothed ratemaps of the two compartments"; bins dropped if unvisited in either or zero
  in both. Space-wise correlation compares the same global position across trials; compartment-wise compares the
  same physical compartment (Supplemental, Correlations; Fig. 1E).
- Repetition and global-map measures: ideal grids (product of three cosine gratings) fitted under the independent
  (free phase per compartment), local (same phase in both) and global (one continuous grid) models; local and global
  fits divided by the independent fit. Cell/sessions with independent fit < 0.45 excluded, "65/144, 45.14%".
  Significance: proportion of 1,000 random-phase-offset grids fitting better, Wilcoxon signed-rank against 0.5,
  first and last five sessions (Supplemental, Fitting of ideal grids; Fig. 2F). Corridor excluded from all fits.
- Key numbers: between-compartment correlation against session, r = −0.6674, p = 1.669 × 10−12 (Fig. 1D). Local fit
  against experience, r = −0.5913, p = 2.503 × 10−6 (Fig. 2C). Global fit, r = 0.4187, p = 0.0016 (Fig. 2D).
  Session × model, F(19,68) = 1.89, p = 0.0293 (Fig. 2E). Random-phase test, local in first five sessions z = −3.724,
  p = 1.964 × 10−4; local in last five p = 0.6377; global in last five p = 0.0019; global in first five p = 0.9133
  (Fig. 2F). Space-wise above compartment-wise, last five sessions, t20 = 6.560, p = 2.160 × 10−6 (Fig. 1E).
  Screening minus compartment gridness, first five t41 = 11.46, last five t25 = 0.8519, p = 0.4024 (Fig. 1G).
  Single scale 45-55 cm: local r = −0.6185, global r = 0.8001 (Fig. 3A,B). Single module, one rat, 10 sessions:
  F(8,25) = 9.99, p = 0.0019 (Fig. 3D,E). Thirds near the corridor: first five t(17) = −1.931, p = 0.0352; last five
  t(10) = 1.959, p = 0.0392 (Fig. 3F). Head-direction tuning same in both compartments throughout (Fig. S1A-C).

Parent spot-check, 2026-11-21 (independent of the agent's fetch):
- Carpenter 2015, Europe PMC fullTextXML PMC4425461: "r = 0.6674" (local, with the sign in the source), "r = 0.4187"
  (global fit increased), "6.560" (t), and the 0.45 best-fit threshold are present. Verified.
- Colgin 2010, NCBI efetch PMC2904215: abstract only; the full text is not open access through Europe PMC or efetch. The
  abstract confirms abrupt midpoint transitions after training at two locations joined by a passageway, and a gradual
  transition after training at one location. Protocol details (cues, pretraining, cell counts, 34/51, 35.2) are
  agent-verified only; the parent has not checked them.

## Animal comparisons for the eight current results of "What a predictive map keeps" (added 2026-11-21)

Question: for each current modelling result (EXPERIMENT_LEDGER.md sections 35-38; paper/sections/02, 04, 06), what is
the closest systems-neuroscience finding? Every source below was fetched on 2026-11-21 and read in the form stated in
the Status column. Routes: Europe PMC fullTextXML (https://www.ebi.ac.uk/europepmc/webservices/rest/<PMCID>/fullTextXML),
NCBI efetch (db=pmc for PMC texts, db=pubmed for abstracts). Tags stripped locally; non-breaking and thin spaces
normalised. Each quote was matched against the fetched text by a script (exact substring). Quotes are verbatim, 40 words
or fewer. ABSTRACT means only the abstract was read: claims beyond the abstract are not made. No language model stood
between the fetched text and the quotes. Journal, volume, issue, pages and DOI of every row were matched against
Europe PMC core metadata or the PubMed record (Hollup 2001 against the PMC front matter).

| # | Source | Status | Supporting passage | Scope or limit | URL |
|---|---|---|---|---|---|
| 1 | Skaggs and McNaughton 1998, J Neurosci 18(20):8455-8466, doi 10.1523/JNEUROSCI.18-20-08455.1998 | ABSTRACT (efetch returned front matter only) | "For each rat, a higher-than-chance fraction of cells had similarly shaped spatial firing fields in both boxes, but other cells had completely different fields in the two boxes." | 4 rats, "Populations of 10-39 CA1 pyramidal cells". Correlation "differed greatly across rats and, for three of the four rats, across recording sessions". Two near-identical boxes joined by a corridor. | https://pmc.ncbi.nlm.nih.gov/articles/PMC6792855/ |
| 2 | Rose, LaRocque, Riggall et al. 2016, Science 354(6316):1136-1139, doi 10.1126/science.aah7011 | VERIFIED (author manuscript, NCBI efetch) | "decoding accuracy remained elevated for the attended memory item (AMI), but dropped to the baseline for the UMI" ; "After a single pulse of TMS, there was a brief recovery of MVPA decoding of the UMI" | Humans, EEG and TMS. A figure legend gives "N=18 sessions, 2,952 trials"; which experiment it belongs to was not checked, so no n is used. | https://pmc.ncbi.nlm.nih.gov/articles/PMC5221753/ |
| 3 | Wolff, Jochim, Akyürek, Stokes 2017, Nat Neurosci 20(6):864-871, doi 10.1038/nn.4546 | VERIFIED (Europe PMC) | "memory item-specific information is decodable from the impulse response, even in the absence of attention and lingering delay activity" | Humans, EEG. "Thirty healthy adults" in Experiment 1, 19 in Experiment 2, 20 in Experiment 3. | https://pmc.ncbi.nlm.nih.gov/articles/PMC5446784/ |
| 4 | Stokes 2015, Trends Cogn Sci 19(7):394-405, doi 10.1016/j.tics.2015.05.004 | VERIFIED (Europe PMC) | "Accumulating evidence implicates activity-silent neural states for WM." | Review; prefrontal working memory, not hippocampus. Used for the term "activity-silent" only. | https://pmc.ncbi.nlm.nih.gov/articles/PMC4509720/ |
| 5 | Wood, Dudchenko, Robitsek, Eichenbaum 2000, Neuron 27(3):623-633, doi 10.1016/s0896-6273(00)00071-4 | ABSTRACT | "Two-thirds of the cells fired differentially as the rat traversed the common stem on left-turn and right-turn trials" | Continuous alternation on a modified T maze. Cell and rat counts are in the body: UNVERIFIED. | https://pubmed.ncbi.nlm.nih.gov/11055443/ |
| 6 | Frank, Brown, Wilson 2000, Neuron 27(1):169-178, doi 10.1016/s0896-6273(00)00018-0 | ABSTRACT | "many cells in CA1 and the EC fired at significantly different rates when the animal was in the same position depending on where the animal had come from or where it was going" | Counts UNVERIFIED. | https://pubmed.ncbi.nlm.nih.gov/10939340/ |
| 7 | Ferbinteanu and Shapiro 2003, Neuron 40(6):1227-1239, doi 10.1016/s0896-6273(03)00752-9 | ABSTRACT | "Diminished retrospective coding and, more markedly, reduced prospective coding in error trials suggested that the neuronal signal was important for task performance." | Correlational (error trials), not a perturbation of the code. Counts UNVERIFIED. | https://pubmed.ncbi.nlm.nih.gov/14687555/ |
| 8 | Ito, Zhang, Witter, Moser EI, Moser M-B 2015, Nature 522(7554):50-55, doi 10.1038/nature14396 | ABSTRACT | "Lesioning or optogenetic silencing of the nucleus reuniens substantially reduced trajectory-dependent CA1 firing." | The abstract does not state a behavioural effect of the silencing; none is claimed here. | https://pubmed.ncbi.nlm.nih.gov/26017312/ |
| 9 | Bower, Euston, McNaughton 2005, J Neurosci 25(6):1313-1323, doi 10.1523/JNEUROSCI.2901-04.2005 | ABSTRACT (efetch returned front matter only) | "hippocampal ensemble activity did not differentiate the sequential context of the repeated segment, indicating that complex sequences with repeated segments can be learned without differential encoding within the hippocampus" | Differential encoding appeared under the two other training conditions (barriers during training; reward withheld at the segment ends). | https://pmc.ncbi.nlm.nih.gov/articles/PMC6725980/ |
| 10 | Kinsky, Mau, Sullivan, Levy, Ruesch, Hasselmo 2020, Nat Commun 11:2443, doi 10.1038/s41467-020-16226-4 | VERIFIED (Europe PMC) | "splitter neurons were more likely to remain active and retained more consistent spatial information across multiple days than other neurons" | Mice, one-photon imaging. "Five male C57/BL6 mice"; one excluded for motion artefacts. Data: processed data at doi 10.17632/2twf9f834v.1 (paper's statement; the DOI resolves, HTTP 302). | https://pmc.ncbi.nlm.nih.gov/articles/PMC7229120/ |
| 11 | Robinson, Descamps, Russell, Buchholz, Bicknell et al. 2020, Cell 183(6):1586-1599.e10, doi 10.1016/j.cell.2020.09.061 | VERIFIED (Europe PMC, PMC7754708; PMC7773032 is a short related record) | "Targeted stimulation of a small number of place cells was sufficient to bias the behavior of animals during a spatial memory task" | Mice, VR, all-optical. Baseline behaviour "n = 12 sessions from 9 mice". Highlights: stimulation "triggers remapping". | https://pmc.ncbi.nlm.nih.gov/articles/PMC7754708/ |
| 12 | O'Keefe and Burgess 1996, Nature 381(6581):425-428, doi 10.1038/381425a0 | ABSTRACT | "the place field is formed by the summation of gaussian tuning curves, each oriented perpendicular to a box wall and peaked at a fixed distance from it" | Four rectangular boxes differing in side length. Counts UNVERIFIED. | https://pubmed.ncbi.nlm.nih.gov/8632799/ |
| 13 | Zhang and Manahan-Vaughan 2015, Cereb Cortex 25(2):423-432, doi 10.1093/cercor/bht239 | VERIFIED (Europe PMC) | "learning about a distinct odor constellation in an environment, where visual and auditory cues are suppressed, results in stable place fields that rotate when the odor constellations are rotated and remap when the odor constellations are shuffled" | Rats. "Thirty-one well-isolated cells from 6 rats were assessed". Visual cues suppressed: odour is the only spatial cue, not a cue in competition with walls. | https://pmc.ncbi.nlm.nih.gov/articles/PMC4380081/ |
| 14 | Fischler-Ruiz, Clark, Joshi, Devi-Chou, Kitch, Schnitzer, Abbott, Axel 2021, Neuron 109(24):4036-4049.e5, doi 10.1016/j.neuron.2021.09.055 | ABSTRACT (not open access) | "Presentation of the same odor at different locations generated distinct place cell representations." | Mice, virtual navigation with odour cues. Counts and the dataset route (twin table: Mendeley) UNVERIFIED. | https://pubmed.ncbi.nlm.nih.gov/34710366/ |
| 15 | Radvansky, Oh, Climer, Dombeck 2021, Cell Rep 36(5):109444, doi 10.1016/j.celrep.2021.109444 | VERIFIED (author manuscript, NCBI efetch) | "These tasks engage different proportions of visuo-spatial and olfacto-spatial mapping CA1 neurons and different population-level representations of each sensory-spatial coordinate. Switching between tasks results in global remapping." | Mice, multisensory VR. Visual-guided "n = 4 mice", odour-guided "n = 6 mice"; "1,547 neurons" and "1,692 neurons". Data "made available from the corresponding author on request". | https://pmc.ncbi.nlm.nih.gov/articles/PMC8382043/ |
| 16 | Ziv, Burns, Cocker, Hamel, Ghosh, Kitch, El Gamal, Schnitzer 2013, Nat Neurosci 16(3):264-266, doi 10.1038/nn.3329 | VERIFIED (author manuscript, NCBI efetch) | "cells within the ∼15–25% overlap between any two of these subsets retained the same place fields, which sufficed to preserve an accurate spatial representation across weeks" | Mice; long-term tracking "n = 4 mice" (515-1040 cells each); 13 mice for single-session counts. Familiar arena, no new learning. | https://pmc.ncbi.nlm.nih.gov/articles/PMC3784308/ |
| 17 | Dragoi and Tonegawa 2011, Nature 469(7330):397-401, doi 10.1038/nature09633 | VERIFIED (author manuscript, NCBI efetch) | "14.2% were significant preplay events for the place cell sequence on the novel arm" | Of spiking events with at least four novel-arm place cells active. The Methods summary names "four mice"; whether every analysis uses the same four was not checked. | https://pmc.ncbi.nlm.nih.gov/articles/PMC3104398/ |
| 18 | McKenzie, Huszár, English, Kim, Christensen, Yoon, Buzsáki 2021, Neuron 109(6):1040-1054.e7, doi 10.1016/j.neuron.2021.01.011 | VERIFIED (author manuscript, NCBI efetch) | "Emergence of place fields could be predicted from sporadic firing in the new place field location and the temporal relationship to peer neurons prior to the optogenetic perturbation." | Mice, optogenetic induction on a linear track. Counts not extracted. | https://pmc.ncbi.nlm.nih.gov/articles/PMC8095399/ |
| 19 | Duvelle, Grieves, Hok, Poucet, Arleo, Jeffery, Save 2019, J Neurosci 39(13):2522-2541, doi 10.1523/JNEUROSCI.1578-18.2018 | VERIFIED (Europe PMC) | "Importantly, place cells were not modulated by goal value. This suggests that dorsal hippocampal place cells encode space independently of its associated value despite the effect of that value on spatial behavior." | "Six male Long–Evans rats". Rats preferred the higher-value goal. Out-of-field goal firing was present; value modulation was not. | https://pmc.ncbi.nlm.nih.gov/articles/PMC6435828/ |
| 20 | Gauthier and Tank 2018, Neuron 99(1):179-193.e7, doi 10.1016/j.neuron.2018.06.008 | VERIFIED (author manuscript, NCBI efetch) | "Across different virtual environments, most cells remapped randomly, but reward encoding consistently arose from a single pool of cells, suggesting they formed a dedicated channel for reward." | Mice, CA1 and subiculum. 12 mice used of 24 implanted (5 condition AB, 7 condition A end A mid). | https://pmc.ncbi.nlm.nih.gov/articles/PMC7023678/ |
| 21 | Hollup, Molden, Donnett, Moser M-B, Moser EI 2001, J Neurosci 21(5):1635-1644, doi 10.1523/JNEUROSCI.21-05-01635.2001 | ABSTRACT (efetch returned front matter only) | "The percentage of cells with peak activity around the hidden platform was more than twice the percentage firing in equally large areas elsewhere in the arena." | Rats, annular watermaze. "There was no accumulation of firing in any particular region in rats that were trained with a variable platform location." | https://pmc.ncbi.nlm.nih.gov/articles/PMC6762966/ |
| 22 | Grieves, Jenkins, Harland, Wood, Dudchenko 2016, Hippocampus 26(1):118-134 (behavioural experiment; recording numbers are in the 2026-11-20 entry) | VERIFIED (Europe PMC) | "Only four of the six animals trained in the parallel compartments reached criterion in the three box training, and only two of the six animals reached criterion in the four box training." | Odour-location task; training limits 30, 30 and 15 days per stage. Abstract: "place field repetition constrains spatial learning". | https://pmc.ncbi.nlm.nih.gov/articles/PMC4745022/ |
| 23 | Sun, Winnubst, Natrajan, ..., Spruston 2025, Nature 640:165-175 (model passage; track numbers are in the 2026-11-20 entry) | VERIFIED (Europe PMC) | "RNNs using rectified linear or sigmoid activation functions trained using backpropagation through time achieved high accuracy in predicting next sensory inputs without developing the orthogonalized representations" ; "progressive decorrelations in initially similar hippocampal neural activity" | The mouse result is decorrelation over learning. The paper's next-step RNNs did not orthogonalise; its CSCG reproduced both the end state and the learning order. | https://pmc.ncbi.nlm.nih.gov/articles/PMC11964937/ |

Re-matched on 2026-11-21 against text fetched afresh (earlier entries hold the full records): Carpenter et al. 2015
(PMC4425461, Europe PMC) "grid firing patterns were dominated by local environmental cues, replicating between the two
compartments" and "These observations argue against an abrupt change in representation"; Spiers et al. 2015 (PMC4400414)
"0.48 ± 0.03"; Plitt and Giocomo 2021 (PMC8893323, efetch) "maintained their representation until a threshold morph
value"; Lever et al. 2002 and Bostock et al. 1991 (PubMed abstracts) as quoted in the "History-dependent remapping"
section above. All found.

Dataset routes checked on 2026-11-21 (API calls, not downloads): DANDI 000054 (Plitt and Giocomo 2021) "OPEN"; DANDI
000447 "Novel-familiar-novel WTrack (CA1-PFC)" "OPEN"; Zenodo 14867736 "Mouse CA1 Calcium Imaging and Behavioural
Dataset in 3x3 Geometric Morph Paradigm", access "open"; EBRAINS doi 10.25493/7NJQ-ANH (Duvelle et al. 2021) resolves to
a Knowledge Graph dataset page, download terms not checked. Sun et al. 2025 Janelia figshare: a figshare API search
returned no record; route UNVERIFIED. Radvansky et al. 2021: on request only. Not checked: Kong 2021 (Dryad),
Fischler-Ruiz 2021 (Mendeley), Bjerknes 2018 (NIRD), Gauthier and Tank 2018, Ziv 2013, Carpenter 2015, Colgin 2010.

Not used as support (not read in this check): Climer 2025, Kim 2015, Kong 2021, Omer 2018, Danjo 2018, Bos 2019,
Kennedy and Shapiro 2009, Bjerknes 2018, Jeffery and Anderson 2003, Shapiro, Tanila and Eichenbaum 1997. McKenzie et al.
2014 (PMC4082468) was read and dropped: it does not report a learned reduction of a distinction below its naive level.

## Continual learning: prior work on what survives sequential environments (added 2026-11-21)

Question: what does prior work predict about which distinctions survive when a learner meets environments in sequence
(A, then B, then A), and has anyone measured survival against an exact information ceiling? Routes as in the section
above, plus NCBI esearch and esummary (Europe PMC returned HTTP 503 during this check), the arXiv API, the bioRxiv full-text
page, and Crossref metadata. Each quote was matched against the fetched text by a script (exact substring), 40 words or
fewer. Journal, volume, issue, pages and DOI come from the PubMed esummary, the PMC front matter, or the arXiv and bioRxiv
records. ABSTRACT means only the abstract was read.

| # | Source | Status | Supporting passage | Scope or limit | URL |
|---|---|---|---|---|---|
| C1 | McClelland, McNaughton, O'Reilly 1995, Psychol Rev 102(3):419-457, doi 10.1037/0033-295X.102.3.419 | ABSTRACT | "These models discover the structure in ensembles of items if learning of each item is gradual and interleaved with learning about other items." ; "The hippocampal system permits rapid learning of new items without disrupting this structure" | Theory and simulation. No information ceiling. | https://pubmed.ncbi.nlm.nih.gov/7624455/ |
| C2 | Kumaran, Hassabis, McClelland 2016, Trends Cogn Sci 20(7):512-534, doi 10.1016/j.tics.2016.05.004 | ABSTRACT | "replay allows goal-dependent weighting of experience statistics" ; "neocortical learning can be rapid for information that is consistent with known structure" | Review. | https://pubmed.ncbi.nlm.nih.gov/27315762/ |
| C3 | McCloskey and Cohen 1989, Psychology of Learning and Motivation 24:109-165, doi 10.1016/S0079-7421(08)60536-8 | UNVERIFIED (Crossref metadata only; text paywalled) | none | Title "Catastrophic Interference in Connectionist Networks: The Sequential Learning Problem" (Crossref). No content claim is made. | https://doi.org/10.1016/S0079-7421(08)60536-8 |
| C4 | French 1999, Trends Cogn Sci 3(4):128-135, doi 10.1016/s1364-6613(99)01294-2 | ABSTRACT | "The very features that give these networks their remarkable abilities to generalize, to function in the presence of degraded input, and so on, are found to be the root cause of catastrophic forgetting." | Review. | https://pubmed.ncbi.nlm.nih.gov/10322466/ |
| C5 | Kirkpatrick, Pascanu, Rabinowitz, Veness, Desjardins et al. 2017, PNAS 114(13):3521-3526, doi 10.1073/pnas.1611835114 | ABSTRACT (efetch front matter and abstract) | "Our approach remembers old tasks by selectively slowing down learning on the weights important for those tasks." | Feedforward and reinforcement-learning tasks. Survival is measured as task performance; no ceiling. | https://pmc.ncbi.nlm.nih.gov/articles/PMC5380101/ |
| C6 | van de Ven, Siegelmann, Tolias 2020, Nat Commun 11:4069, doi 10.1038/s41467-020-17866-2 | VERIFIED (NCBI efetch) | "We propose a new, brain-inspired variant of replay in which internal or hidden representations are replayed that are generated by the network’s own, context-modulated feedback connections." | Image-classification benchmarks. No ceiling. | https://pmc.ncbi.nlm.nih.gov/articles/PMC7426273/ |
| C7 | Flesch, Balaguer, Dekker, Nili, Summerfield 2018, PNAS 115(44):E10313-E10322, doi 10.1073/pnas.1800755115 | VERIFIED (NCBI efetch) | "Humans, but not machines, seem to benefit from training regimes that blocked one task at a time, especially when they had a prior bias to represent stimuli in a way that encouraged task separation." | Humans and feedforward networks; two orthogonal categorisation rules. | https://pmc.ncbi.nlm.nih.gov/articles/PMC6217400/ |
| C8 | Lee, Goldt, Saxe 2021, arXiv:2107.04384 | ABSTRACT (arXiv) | "we find that when tasks depend on similar features, intermediate task similarity leads to greatest forgetting" | Two-layer teacher-student networks. The teacher is an exact reference, but inputs are fully observed. Venue (ICML 2021) not checked here. | https://arxiv.org/abs/2107.04384 |
| C9 | Evron, Moroshko, Ward, Srebro 2022, arXiv:2205.09588 | ABSTRACT (arXiv) | "We analyze how much the model forgets the true labels of earlier tasks after training on subsequent tasks, obtaining exact expressions and bounds." | Overparameterised linear regression. Venue not checked. | https://arxiv.org/abs/2205.09588 |
| C10 | Ehret, Henning, Cervera, Meulemans et al. 2020, arXiv:2006.12109 (arXiv comment: "Published at ICLR 2021") | ABSTRACT (arXiv) | "the performance of weight-importance methods is not directly affected by the length of the processed sequences, but rather by high working memory requirements" | RNNs on sequential-data benchmarks. No ceiling. | https://arxiv.org/abs/2006.12109 |
| C11 | Peng, Giampouras, Vidal 2023, arXiv:2305.00316 (arXiv comment: "Accepted to ICML 2023") | ABSTRACT (arXiv) | "proposing a new continual learning framework called Ideal Continual Learner (ICL), which is guaranteed to avoid catastrophic forgetting by construction" | "Ideal" refers to a learning framework, not to an observer of the environment. | https://arxiv.org/abs/2305.00316 |
| C12 | Alme, Miao, Jezek, Treves, Moser EI, Moser M-B 2014, PNAS 111(52):18428-18435, doi 10.1073/pnas.1421056111 | ABSTRACT (efetch front matter, significance and abstract) | "Spatial firing patterns remained uncorrelated across all 55 pairs of environments, with minimal overlap in the populations of active cells." | Rats, CA3, 11 rooms, "an average of 30 active cells per animal". The interference link is the paper's framing, not a behavioural test. | https://pmc.ncbi.nlm.nih.gov/articles/PMC4284589/ |
| C13 | Leutgeb S, Leutgeb JK, Treves, Moser M-B, Moser EI 2004, Science 305(5688):1295-1298, doi 10.1126/science.1100265 | ABSTRACT | "In CA3, distinct subsets of pyramidal cells were activated in each room, regardless of the similarity of the testing enclosure. In CA1, the activated populations overlapped, and the overlap increased in similar enclosures." | Rats. Counts UNVERIFIED. | https://pubmed.ncbi.nlm.nih.gov/15272123/ |
| C14 | Guo, Favila, Kim, Molitor, Kuhl 2021, Nat Commun 12:4816, doi 10.1038/s41467-021-25126-0 | VERIFIED (Europe PMC) | "While it has been speculated that remapping may contribute to the resolution of episodic memory interference in humans, direct evidence is surprisingly limited." ; "greater initial overlap leading to stronger decorrelation" | Humans, high-resolution fMRI of CA3/dentate gyrus. | https://pmc.ncbi.nlm.nih.gov/articles/PMC8355182/ |
| C15 | Kanter, Lykken, Avesar, Weible, Dickinson et al. 2017, Neuron 93(6):1480-1492.e6, doi 10.1016/j.neuron.2017.03.001 | ABSTRACT | "Depolarization of MECII impaired spatial memory and elicited drastic changes in CA1 place cells in a familiar environment, similar to those seen during remapping between distinct environments, while hyperpolarization did not." | Mice, chemogenetic. Shows induced remapping goes with impaired memory; not a test of interference protection. | https://pubmed.ncbi.nlm.nih.gov/28334610/ |
| C16 | Whittington, Muller, Mark, Chen, Barry, Burgess, Behrens 2020, Cell 183(5):1249-1263.e23, doi 10.1016/j.cell.2020.10.024 | VERIFIED (NCBI efetch) | "TEM also generates predictions that hippocampal remapping is not random as previously believed; rather, structural knowledge is preserved across environments." ; "Learning to predict the next sensory observation in environments that share the same structure but differ in their sensory observations." | Reference agents: "An agent that knows structure (node agent) will reach peak predictive performance after it has visited all nodes". These are bounds on inference speed within an environment, not on retention after a switch. The schedule of environments during training was not checked. | https://pmc.ncbi.nlm.nih.gov/articles/PMC7707106/ |
| C17 | George, Rikhye, Gothoskar, Guntupalli, Dedieu, Lázaro-Gredilla 2021, Nat Commun 12:2392 (metadata in the "History-dependent remapping" section above) | VERIFIED (Europe PMC) | "We learn a single CSCG from sequences of random walks in each of these rooms where the walks are switched between different rooms at irregular intervals, without providing any supervision about the room identity or time of switching." | Multiple maps are learned from interleaved switches. In the two-room stitching test, one CSCG was trained on both sequences; no test of forgetting under sequential training was found. | https://pmc.ncbi.nlm.nih.gov/articles/PMC8062558/ |
| C18 | Wang, Di Tullio, Rooke, Balasubramanian 2025, arXiv:2408.05798v3 (PMC11838703; preprint) | VERIFIED (Europe PMC) | "simulating agents exploring two rooms over three sessions in a sequence R1-R2-R1" ; "After training in each room, we recorded hidden layer firing patterns." | Recurrent autoencoder of sensory episodes (CA3 model). Early cycles "(Pearson correlation r = 0.35 when the agent enters a familiar room)"; cycle 30 "( r = 0.92 )". Rooms differ by unique signals; no ceiling. | https://pmc.ncbi.nlm.nih.gov/articles/PMC11838703/ |
| C19 | Hwang, Neupane, Jazayeri, Fiete 2026, bioRxiv doi 10.64898/2026.08.25.747129 (posted 2026-08-30; preprint) | VERIFIED (bioRxiv full-text page) | "we studied avoidance of catastrophic forgetting , a phenomenon that artificial neural networks exhibit, by testing performance in the first environment during and after the learning of new environments" ; "In contrast to monkeys and humans, recurrent neural networks failed at all generalizations." | Abstract sequential image-navigation task; humans and 2 monkeys; grid-scaffold model with a policy RNN. No ceiling. Cited Kymn 2024 and Chandra 2025 were not read. | https://www.biorxiv.org/content/10.64898/2026.08.25.747129v1.full |
| C20 | Pettersen, Schøyen, Malthe-Sørenssen, Lepperød 2025, eLife 13:RP99302, doi 10.7554/eLife.99302 | VERIFIED (Europe PMC) | "When the network is trained to perform the same task in multiple simulated environments, its place-like units learn to remap like biological place cells, displaying global, geometric, and rate remapping." | Trained across environments; no sequential-training forgetting test found. | https://pmc.ncbi.nlm.nih.gov/articles/PMC12303569/ |

Search for a ceiling comparison (2026-11-21): PubMed "continual learning[tiab] AND ideal observer[tiab]" and "catastrophic
forgetting[tiab] AND Bayesian optimal[tiab]" returned no record. PubMed "catastrophic interference[tiab] AND hippocampal
remapping[tiab]" returned no record. arXiv searches combining "continual learning" or "catastrophic forgetting" with
"hippocampus", "place cells" or "cognitive map" returned no record. Two web searches found no study that scores a
sequentially trained network's retention of each distinction against an ideal-observer bound. This is the result of the
searches run, not proof of absence. Sanders, Wilson and Gershman 2020 (row 7 of the "History-dependent remapping"
table) treats remapping as ideal hidden-state inference but trains no network. Li 2026 (Neural Comput 38(12):2224-2256,
PubMed 42854080, abstract read) is a complexity-theoretic account of navigational reuse and has no such measurement.

## Expansion scoping: rich held-out world and region-wise datasets (added 2026-11-21)

Question: which naturalistic world can test the acquisition rule out of sample, and which public multi-region recordings
can test the region-wise comparison? Status values: RE-MATCHED means the quote was matched as an exact substring
against text fetched on 2026-11-21 (NCBI efetch db=pmc, the CRCNS page, the DANDI, DataCite, Zenodo or Dryad API, or the
GitHub README). AGENT-READ means a sub-agent read the page and the quote was not re-matched. ABSTRACT means only the
abstract was read. Metadata only; no data file was downloaded.

### Environments

| # | Source | Status | Supporting passage | Scope or limit | URL |
|---|---|---|---|---|---|
| 1 | George, Rastogi, de Cothi, Clopath, Stachenfeld, Barry 2024, eLife 12:RP85274, doi 10.7554/eLife.85274 (RatInABox) | RE-MATCHED (README); licence MIT (GitHub API) | "fully continuous in space; this means that position and neural firing rates are calculated rapidly online with float precision rather than pre-calculated over a discretised mesh." | No rendered images; "FieldOfViewNeurons()" is a cell model of what the agent sees. Release 1.15.3 is the version in project7_retention/rodent.py. | https://github.com/RatInABox-Lab/RatInABox |
| 2 | Chevalier-Boisvert et al. 2023, arXiv:2306.13831 (Miniworld) | RE-MATCHED (README); GitHub API licence Apache-2.0 | "Aug 11, 2025: This project has been deprecated due to a lack of wide spread community use, and is no longer planned to receive any additional updates or support." | Licence conflict: the README says "Provided under a permissive MIT license". Default observation 80 x 60 RGB, 8 discrete actions (AGENT-READ). | https://github.com/Farama-Foundation/Miniworld |
| 3 | Pasukonis, Lillicrap, Hafner 2022, arXiv:2210.13383 (Memory Maze) | RE-MATCHED (README); licence MIT (GitHub API) | "The default environment has 64x64 image observations" | "Discrete(6)" actions; "ExtraObs" variant exposes agent position and maze layout. Whether a fixed custom layout is accepted is UNVERIFIED. Last push 2023-06-23. | https://github.com/jurgisp/memory-maze |
| 4 | Beattie et al. 2016, arXiv:1612.03801 (DeepMind Lab) | AGENT-READ; GitHub API licence NOASSERTION | "currently ships as source code only" | Engine GPL-2.0, assets CC BY 4.0 (AGENT-READ). Default 320 x 240; last push 2023-01-04 (GitHub API). | https://github.com/google-deepmind/lab |
| 5 | Savva et al. 2019, arXiv:1904.01201 (Habitat-sim) | AGENT-READ; GitHub API archived True, licence MIT | "no longer receiving official active development" | Scenes are scans or CAD meshes; default 128 x 128, HFOV 90 degrees (AGENT-READ). | https://github.com/facebookresearch/habitat-sim |
| 6 | Kempka et al. 2016, arXiv:1605.02097 (ViZDoom) | AGENT-READ | "up to 7000 frames/steps per second in sync mode, single-threaded on a modern CPU" | Code MIT; ZDoom parts under other licences (AGENT-READ). | https://github.com/Farama-Foundation/ViZDoom |
| 7 | Merel et al. 2019, arXiv:1911.09451; dm_control (virtual rodent) | AGENT-READ | "def rodent_maze_forage" | Egocentric 64 x 64 camera, fovy 80; velocimeter and gyro at the head (AGENT-READ). Action dimension UNVERIFIED. | https://github.com/google-deepmind/dm_control |
| 8 | Voudouris et al. 2023, arXiv:2312.11414 (Animal-AI) | AGENT-READ | "The arena is a fixed size of `40x40`" | First-person camera, nine discrete actions (AGENT-READ). | https://github.com/Kinds-of-Intelligence-CFI/animal-ai |
| 9 | Schönfeld and Wiskott 2013, Front Comput Neurosci 7:104, doi 10.3389/fncom.2013.00104 (RatLab) | AGENT-READ | "The virtual rat cannot be controlled directly." | GPL-3.0; 320 degree field of view. No closed-loop control. | https://gitlab.com/fabschon/ratlab |
| 10 | Saxe, McClelland, Ganguli 2019, PNAS 116(23):11537-11546, doi 10.1073/pnas.1820226116 | ABSTRACT (Europe PMC; PMC full text not returned by efetch) | "how the statistical structure of an environment can interact with nonlinear deep-learning dynamics to give rise to these regularities" | Closest prior work for an energy-ordered acquisition rule (deep linear networks). The singular-value timescale result is in the body: UNVERIFIED in this check. | https://pmc.ncbi.nlm.nih.gov/articles/PMC6561300/ |

### Datasets and papers with two or more of CA1, CA3, DG, MEC, LEC, subiculum, PFC

CRCNS terms apply to every CRCNS row: "Redistribution of the data is not permitted" (RE-MATCHED, https://crcns.org/terms).

| # | Source | Status | Supporting passage | Scope or limit | URL |
|---|---|---|---|---|---|
| 11 | CRCNS hc-6 (Karlsson, Carr, Frank 2015), data doi 10.6080/K0NK3BZJ | RE-MATCHED | "Simultaneous extracellular recordings from hippocampal areas CA1 and CA3 (or MEC and CA1) from rats performing an alternation task in two W-shapped tracks that are geometrically identically but visually distinct." | Spelling as on the page. "nine male Long-Evans rats" (AGENT-READ). Per-region unit counts UNVERIFIED. CRCNS account required. | https://crcns.org/data-sets/hc/hc-6/about-hc-5 |
| 12 | Karlsson and Frank 2009, Nat Neurosci 12(7):913-918, doi 10.1038/nn.2344 | RE-MATCHED (NCBI efetch, PMC2750914) | "The environments were oriented at 90 degrees with respect to one another and were separated by a high barrier so the animal had access to largely distinct sets of visual cues from each environment" | "Three male Long-Evans rats" in this paper. The two tracks are cue-distinguished, not aliased. | https://pmc.ncbi.nlm.nih.gov/articles/PMC2750914/ |
| 13 | CRCNS hc-3 (Mizuseki, Sirota, Pastalkova, Diba, Buzsáki), data doi 10.6080/K09G5JRZ | RE-MATCHED | "includes responses of 7,737 neurons in eleven animals while they performed one of fourteen behaviors" | Regions CA1, CA3, DG, EC2-EC5 (AGENT-READ). Size about 433 GB compressed (AGENT-READ). | https://crcns.org/data-sets/hc/hc-3/about-hc-3 |
| 14 | Mizuseki, Sirota, Pastalkova, Buzsáki 2009, Neuron 64(2):267-280, doi 10.1016/j.neuron.2009.08.037 | RE-MATCHED (PMC2771122) | "recorded simultaneously in multiple layers of the dorsocaudal medial EC and either the CA1 or CA3 pyramidal layer, or the granule cell layer" | "820 out of 2744 neurons in 5 rats" (RE-MATCHED). | https://pmc.ncbi.nlm.nih.gov/articles/PMC2771122/ |
| 15 | CRCNS hc-28 (Jadhav and Frank 2020), data doi 10.6080/K02N50G9 | RE-MATCHED | "from three male Long-Evans rats learning a continuous alternation W-track task" | CA1 and PFC (prelimbic and infralimbic). The lab asks for authorship (AGENT-READ). | https://crcns.org/data-sets/hc/hc-28/about-hc-28 |
| 16 | Jadhav, Rothschild, Roumis, Frank 2016, Neuron 90(1):113-127, doi 10.1016/j.neuron.2016.02.010 | RE-MATCHED (PMC4824654) | "simultaneously record the activity of neurons in hippocampus and prefrontal cortex of rats learning either a W-track spatial alternation task" | Linked to hc-28. | https://pmc.ncbi.nlm.nih.gov/articles/PMC4824654/ |
| 17 | DANDI 000978 "Single Day W-Track Learning" | RE-MATCHED (DANDI API) | "8 animals (male Long Evans rats) learning a W-Track alternation task in a single day over 8 behavioral sessions" | "spike times for dorsal CA1 and prefrontal single units". Simultaneity INFERRED. CC-BY-4.0; 323 GB; no paper linked. | https://dandiarchive.org/dandiset/000978 |
| 18 | DANDI 000447 "Novel-familiar-novel WTrack (CA1-PFC)" | RE-MATCHED (DANDI API) | "Each file contains data from 3 behavioral epochs - Novel Wtrack (first exposure) - Familiar WTrack - Novel WTrack (second exposure)" | 5 rats; CC-BY-4.0; 35.5 GB. Paper doi 10.1016/j.celrep.2023.112246. | https://dandiarchive.org/dandiset/000447 |
| 19 | Tang, Shin, Jadhav 2023, Cell Rep 42(3):112246, doi 10.1016/j.celrep.2023.112246 | RE-MATCHED (PMC10124109) | "We collected behavioral and electrophysiological data from five rats." | The paper says data are "available upon request"; DANDI 000447 names this paper. | https://pmc.ncbi.nlm.nih.gov/articles/PMC10124109/ |
| 20 | Shin, Tang, Jadhav 2019, Neuron 104(6):1110-1125, doi 10.1016/j.neuron.2019.09.012 | RE-MATCHED (PMC6923537) | "The published article includes all datasets generated or analyzed during this study." | "Six adult male Long-Evans rats". Whether DANDI 000978 holds these data is UNVERIFIED (8 rats there). | https://pmc.ncbi.nlm.nih.gov/articles/PMC6923537/ |
| 21 | DANDI 001695 (Gonzalez, Vöröslakos) | RE-MATCHED (DANDI API) | "simultaneous extracellular recordings from the mouse hippocampal formation (DG, CA1, CA2, CA3) and the retrosplenial cortex (RSC)" | "Maze navigation (Novel or 2-maze configurations)". 6 mice; CC-BY-4.0; 3.09 GB; no paper linked. | https://dandiarchive.org/dandiset/001695 |
| 22 | DANDI 001880 (Huszár) | RE-MATCHED (DANDI API) | "Simultaneous electrophysiological recordings of CA1 and CA3 neurons in mice (n=8) performing a place-reward association task." | CC0-1.0; 6.52 GB; no paper linked. | https://dandiarchive.org/dandiset/001880 |
| 23 | DANDI 001371; Prince et al. 2025, Nat Commun, doi 10.1038/s41467-025-60122-8 | RE-MATCHED (DANDI API) | "electrophysiological and behavioral data from hippocampal CA1 and medial prefrontal cortex in mice performing a virtual reality spatial navigation task" | 7 mice; CC-BY-4.0; 14,537 GB. | https://dandiarchive.org/dandiset/001371 |
| 24 | DANDI 001701 | RE-MATCHED (DANDI API) | "Neuropixels recordings from medial entorhinal cortex and hippocampus while mice learned a spatial match-to-sample task" | 12 mice; CC-BY-4.0. Subfields not named. | https://dandiarchive.org/dandiset/001701 |
| 25 | DANDI 000165 | RE-MATCHED (DANDI API) | "Recordings from all layers of CA1, CA3, and DG were taken during home cage rest and linear track movement." | Chemogenetic manipulation; 64 mice; simultaneity not stated. | https://dandiarchive.org/dandiset/000165 |
| 26 | DANDI 000638 | RE-MATCHED (DANDI API) | "dual region silicon probe recording" | Hippocampus and entorhinal cortex, head-fixed VR, control and epileptic mice. | https://dandiarchive.org/dandiset/000638 |
| 27 | DANDI 001539; eLife 2022, doi 10.7554/eLife.79545 | RE-MATCHED (DANDI API) | "Odor-Place Spatial Association Task" | Hippocampus, PFC, olfactory bulb; 8 rats. | https://dandiarchive.org/dandiset/001539 |
| 28 | CRCNS hc-13; Yu et al. 2017, eLife, doi 10.7554/eLife.27621 | RE-MATCHED | "contains recordings from hippocampus regions CA1 and dorsal medial prefrontal cortex (PFC) from rats performing a foraging task" | Paper not read. | https://crcns.org/data-sets/hc/hc-13/about-hc-13 |
| 29 | CRCNS hc-5; Pastalkova et al. 2008, Science | RE-MATCHED | "left and right hippocampal CA1 and right entorhinal cortex" | One rat. | https://crcns.org/data-sets/hc/hc-5/about-hc-5 |
| 30 | CRCNS hc-25; Maingret et al. 2016, Nat Neurosci | RE-MATCHED | "simultaneously recorded from the dorsal hippocampus (CA1) and medial prefrontal cortex (mPFC) of nine Long-Evans rats" | Object-place task and sleep. | https://crcns.org/data-sets/hc/hc-25/about-hc-25 |
| 31 | CRCNS pfc-2; Fujisawa et al. 2008, Nat Neurosci, doi 10.1038/nn.2134 | RE-MATCHED | "Neuronal activity was monitored simultaneously in the PFC (64 channels) and the intermediate CA1" | Three rats (AGENT-READ). | https://crcns.org/data-sets/pfc/pfc-2/about-pfc-2 |
| 32 | EBRAINS doi 10.25493/q0fg-1x8 | RE-MATCHED (DataCite API) | "up to 620 neurons recorded simultaneously in the CA1 and CA3 regions of rats that were freely foraging in an arena" | CC BY 4.0 (AGENT-READ). Access route UNVERIFIED (page needs JavaScript). | https://doi.org/10.25493/q0fg-1x8 |
| 33 | EBRAINS doi 10.25493/gtvb-fqr | RE-MATCHED (DataCite API) | "three were implanted in all three brain areas" | LEC, MEC, CA1 in 3 of 9 rats. Access UNVERIFIED. | https://doi.org/10.25493/gtvb-fqr |
| 34 | EBRAINS doi 10.25493/r5fr-edg | RE-MATCHED (DataCite API) | "medial entorhinal cortex (n=10), the hippocampus (n=2), or both regions (n=7)" | Access UNVERIFIED. | https://doi.org/10.25493/r5fr-edg |
| 35 | Zenodo 5566548; Ólafsdóttir, Carpenter, Barry 2016, Nat Neurosci | RE-MATCHED (Zenodo API) | "eight in MEC (deep layers) and eight in hippocampus" | Z-track and open field; cc-by-4.0. | https://zenodo.org/records/5566548 |
| 36 | Quirk et al. 2021, Nat Neurosci, doi 10.1038/s41593-021-00919-0; Dryad doi 10.6076/D1MK58 | RE-MATCHED (PMC8556344; Dryad API licence cc0) | "The data for all recordings are available at datadryad.org" | MEC and hippocampus in separate mice (AGENT-READ). | https://pmc.ncbi.nlm.nih.gov/articles/PMC8556344/ |
| 37 | Neunuebel and Knierim 2014, Neuron 81(2):416-427, doi 10.1016/j.neuron.2013.11.017 | RE-MATCHED (PMC3904133) | "we recorded single-unit activity simultaneously from CA3 and DG" | "Seven male, Long-Evans rats". No data statement found. | https://pmc.ncbi.nlm.nih.gov/articles/PMC3904133/ |
| 38 | Kay et al. 2016, Nature 531:185-190, doi 10.1038/nature17144 | RE-MATCHED (PMC5037107) | "We recorded neural activity in hippocampal subregions CA1, CA2, CA3, and DG" | "Eight male Long-Evans rats"; W-maze. No data statement found. | https://pmc.ncbi.nlm.nih.gov/articles/PMC5037107/ |
| 39 | Kitanishi, Umaba, Mizuseki 2021, Sci Adv 7(11):eabf1913, doi 10.1126/sciadv.abf1913 | RE-MATCHED (PMC7946376) | "315 and 319 putative principal cells in the CA1 and SUB, respectively, from 22 recording sessions in 11 rats" | Data "available from the corresponding authors upon reasonable request". | https://pmc.ncbi.nlm.nih.gov/articles/PMC7946376/ |
| 40 | GoodSmith et al. 2017, Neuron 93(3):677-690, doi 10.1016/j.neuron.2016.12.026 | RE-MATCHED (PMC5300955) | "a dataset of 242 cells from 57 tetrodes" | DG and CA3 "across all four rooms". No data statement found. | https://pmc.ncbi.nlm.nih.gov/articles/PMC5300955/ |
| 41 | Hainmueller and Bartos 2018, Nature 558:292-296, doi 10.1038/s41586-018-0191-2 | RE-MATCHED (PMC7115829) | "imaging neuronal activity in CA1 and DG of the same mice" | Data route UNVERIFIED. | https://pmc.ncbi.nlm.nih.gov/articles/PMC7115829/ |
| 42 | Igarashi et al. 2014, Nature 510:143-147, doi 10.1038/nature13162 | AGENT-READ | "all 4 animals with simultaneous MEC and dCA1 recordings" | Data route UNVERIFIED. | https://www.nature.com/articles/nature13162 |
| 43 | Leutgeb JK, Leutgeb S, Moser M-B, Moser EI 2007, Science 315:961-966, doi 10.1126/science.1135801 | ABSTRACT (AGENT-READ) | "minimal changes in the shape of the environment" | DG vs CA3 morph-type shape change. Simultaneity and data route UNVERIFIED. | https://pubmed.ncbi.nlm.nih.gov/17303747/ |

Searched and not found as public multi-region data: a morph dataset with two or more regions (Colgin 2010 and Leutgeb
2007 have no data statement found; DANDI 000054 is CA1 only), and an aliased repeated-compartment dataset with two or
more regions (GoodSmith 2017 four rooms: no statement found). Leutgeb, Knierim and Kentros lab archives: none found.

## Region-wise comparison: DANDI 000447 and the W-track twin (added 2026-11-22)

Question: can the splitter, repetition and stem-decoding measures run on the same definitions in CA1, PFC and the
W-track twin (project7_retention/pomdp/wtrack.py)? Status values as in the scoping entry above. RE-MATCHED here means
an exact substring of text fetched on 2026-11-21 UTC: the DANDI API (version 0.250724.2224), the NWB files themselves,
or the PMC XML of PMC10124109 with tags removed and white space collapsed. Data of record:
cpu-angad:~/symm/data/dandi_000447/ (manifest: processed/manifest.json). Code: project7_retention/analysis/regions/.

| # | Source | Status | Supporting passage | Scope or limit | URL |
|---|---|---|---|---|---|
| 44 | DANDI 000447 version 0.250724.2224, doi 10.48324/dandi.000447/0.250724.2224 | RE-MATCHED (DANDI API) | "Shin, Justin; Jadhav, Shantanu P (2025) Novel-familiar-novel WTrack (CA1-PFC) (Version 0.250724.2224) [Data set]. DANDI Archive." | The citation string to use. Licence "spdx:CC-BY-4.0" (DANDI API `license`). Tang, Wenbo is a contributor with includeInCitation false. 5 assets, 35,480,893,784 bytes. | https://dandiarchive.org/dandiset/000447/0.250724.2224 |
| 45 | DANDI 000447 description | RE-MATCHED (DANDI API) | "dorsal CA1 region of the hippocampus and primarily the prelimbic region of prefrontal cortex" | The electrode `location` labels in the files are only "CA1" and "PFC". | https://api.dandiarchive.org/api/dandisets/000447/versions/0.250724.2224/ |
| 46 | DANDI 000447 NWB trials table (sub-JDS-NFN-AM2 file; the other four files have the same columns, descriptions not compared) | RE-MATCHED (NWB column descriptions) | "Inbound = 1; Outbound = 0" and "well ID at trajectory end (Well-1 Center; Well-2 Left; Well-3 Right)" | Read with h5py from intervals/trials. Each file holds one session ("session_id" 01) with 3 run epochs. | https://dandiarchive.org/dandiset/000447 |
| 47 | Tang, Shin, Jadhav 2023, Cell Rep 42(3):112246, doi 10.1016/j.celrep.2023.112246 | RE-MATCHED (PMC10124109) | "We recorded simultaneously from the PFC and the dorsal CA1 region of the hippocampus using high-density arrays with 32–64 tetrodes" | The files agree: both regions' units fire in every 10-s bin of every run epoch (regions_20261122/animals). | https://pmc.ncbi.nlm.nih.gov/articles/PMC10124109/ |
| 48 | Tang et al. 2023 | RE-MATCHED (PMC10124109) | "mean ± SD = 30.5 ± 9.8 CA1 and 37.4 ± 19.3 PFC cells per session per animal" | The paper excludes putative interneurons; the files have no waveform or cell-type column, so our counts (units with 100 or more spikes) are not comparable one to one. | https://pmc.ncbi.nlm.nih.gov/articles/PMC10124109/ |
| 49 | Tang et al. 2023 | RE-MATCHED (PMC10124109) | "then returned to the familiar environment (F) where they had learned the task de novo on previous days, and finally reexposed to the novel environment (N′" | Epoch order N, F, N′ within one day. The fitted track frames agree: N and N′ share one camera frame, F another (regions_20261122/animals/animals.json `geometry`). | https://pmc.ncbi.nlm.nih.gov/articles/PMC10124109/ |
| 50 | Tang et al. 2023, STAR Methods | RE-MATCHED (PMC10124109) | "by comparing the mean firing rates on the Left- (or L-) vs. Right- (or R-) side trajectories for outbound (OUT, OUT L vs. OUT R ) and inbound (IN, IN L vs. IN R ), respectively" | SI = (FR_L - FR_R) / (FR_L + FR_R) (equation in the same paragraph; the PMC text renders it with spaces). The paper applies SI to whole trajectories; measures.py applies it to the shared stem only and adds a trial-label shuffle. | https://pmc.ncbi.nlm.nih.gov/articles/PMC10124109/ |
| 51 | Tang et al. 2023, STAR Methods | RE-MATCHED (PMC10124109) | "Only cells that had at least one spatial field (peak rate ≥3 Hz) detected on either the L- or R-side trajectory were considered" | Used as the splitter eligibility rule on the stem. | https://pmc.ncbi.nlm.nih.gov/articles/PMC10124109/ |
| 52 | Tang et al. 2023, STAR Methods | RE-MATCHED (PMC10124109) | "Spatial fields were calculated only during locomotor periods (> 5 cm/s; all SWR times excluded) at positions with sufficient occupancy (> 20 ms)" | measures.py uses 5 cm/s and 20 ms; SWR times are not in the files and are not excluded. | https://pmc.ncbi.nlm.nih.gov/articles/PMC10124109/ |
| 53 | Tang et al. 2023, STAR Methods | RE-MATCHED (PMC10124109) | "and at least 100 spikes in a given session were included in analyses. Putative interneurons were identified and excluded based on spike width and firing rate criterion" | measures.py keeps the 100-spike rule per run epoch; the interneuron exclusion is not reproducible from the files. | https://pmc.ncbi.nlm.nih.gov/articles/PMC10124109/ |
| 54 | Tang et al. 2023, STAR Methods | RE-MATCHED (PMC10124109) | "The linearized rate maps were then calculated with 2-cm spatial bins of the linear positions" | The 1D smoothing width is not legible in the PMC text; measures.py uses a Gaussian of 2 bins (our choice). | https://pmc.ncbi.nlm.nih.gov/articles/PMC10124109/ |
| 55 | Frank, Brown, Wilson 2000, Neuron 27(1):169-178, doi 10.1016/s0896-6273(00)00018-0 | ABSTRACT (PubMed 10939340) | "many cells in CA1 and the EC fired at significantly different rates when the animal was in the same position depending on where the animal had come from or where it was going" | W-track trajectory coding (prospective and retrospective). Methods not read. | https://pubmed.ncbi.nlm.nih.gov/10939340/ |
| 56 | Wood, Dudchenko, Robitsek, Eichenbaum 2000, Neuron 27(3):623-633, doi 10.1016/s0896-6273(00)00071-4 | ABSTRACT (PubMed 11055443) | "Two-thirds of the cells fired differentially as the rat traversed the common stem on left-turn and right-turn trials, even when potentially confounding variations in running speed, heading, and position on the stem were taken into account." | T-maze, not W-track. The confound control is the point: our behaviour-only decoder is the analogous check. | https://pubmed.ncbi.nlm.nih.gov/11055443/ |
| 57 | Yu, Liu, Loback, Grossrubatscher, Frank 2018, Nat Commun 9:2209, doi 10.1038/s41467-018-04498-w; Singer, Karlsson, Nathe, Carr, Frank 2010, J Neurosci 30:11586-11604 | CITED (Tang et al. 2023 reference list, refs 50 and 53); not read | none | Tang et al. cite ref 50 for the path-equivalent coefficient, the closest published measure to the repetition index between outer arms. Content UNVERIFIED. | https://pmc.ncbi.nlm.nih.gov/articles/PMC10124109/ |
| 58 | Kinsky, Mau, Sullivan, Levy, Ruesch, Hasselmo 2020, Nat Commun 11:2443, doi 10.1038/s41467-020-16226-4 | RE-MATCHED (PMC7229120) | "we performed an ANOVA for each splitter neuron which included the animal’s upcoming trajectory, position along the stem, speed, and lateral position along the stem as covariates" | Cites Wood et al. 2000 for it. Calcium imaging in mice; a continuous alternation task. controls.controlled_splitter replaces the ANOVA with a Poisson GLM, adds movement direction and uses a label permutation (reading rule, 2026-11-21T19:16:43Z). Ito et al. 2015 (Nature 522:50) has no PMC full text: methods not read. The same paper is row 10 of an earlier section, for another passage. | https://pmc.ncbi.nlm.nih.gov/articles/PMC7229120/ |

## Rate remapping: source check for the A2 rate-remapping test (added 2026-11-22)

Question: does Leutgeb et al. 2005 support "fields keep their location while firing rates change with context", and
under which manipulation? Read 2026-11-22 from the NCBI E-utilities efetch abstract of PMID 16040709 and the Crossref
record of the DOI (the PubMed web page returned a cookie page and science.org returned 403 to the fetch agent). The
metadata-only entry near the top of this file covers the title and DOI.

| # | Source | Status | Supporting passage | Scope or limit | URL |
|---|---|---|---|---|---|
| 59 | Leutgeb S, Leutgeb JK, Barnes CA, Moser EI, McNaughton BL, Moser M-B 2005, Science 309(5734):619-623, doi 10.1126/science.1114037, PMID 16040709 | ABSTRACT (E-utilities efetch; Crossref metadata) | "In the variable cue-constant place condition, the firing rates of active cells varied, often over more than an order of magnitude, whereas the location of firing remained constant." | Rate remapping holds when the chamber changes and its place stays. The abstract names no subregion; the CA3 and CA1 split and the measures (spatial correlation, rate measure, population vector correlation) are UNVERIFIED (methods not read). | https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=16040709&rettype=abstract&retmode=text |
| 60 | Leutgeb et al. 2005, as row 59 | ABSTRACT | "In the variable place-constant cue condition, both location and rates changed, so that population vectors for a given location in the chamber were statistically independent." | An identical chamber in different places gave a change of location and rate (global remapping), not rate remapping. The A2 compartments are identical boxes at different places, the condition of this sentence, not of row 59. | https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=16040709&rettype=abstract&retmode=text |

## Animal and theory comparisons: primary-source check for the predictive-map paper (added 2026-11-22)

Question: do the sources behind "networks merge where animals separate" and "kept codes are held by a nonlinear latch"
say what the paper uses them for? Text read 2026-11-22 UTC from NCBI E-utilities efetch (PubMed abstract PMID 18267787;
PMC XML of PMC11964937) and from a course-hosted PDF of Bengio et al. Europe PMC fullTextXML returned HTTP 500 for every
PMC id tried today. Rows 61 and 63 to 65 below point to earlier entries that were re-matched on 2026-11-21 and were not
re-fetched today. "Supports", "contradicts" and "limits" describe the comparison, not the source.

| # | Source | Status | Supporting passage | Scope or limit | URL |
|---|---|---|---|---|---|
| 61 | Bengio, Simard, Frasconi 1994, IEEE Trans Neural Netw 5(2):157-166, doi 10.1109/72.279181, PMID 18267787 | ABSTRACT (efetch) plus BODY (author PDF, below) | Abstract: "These results expose a trade-off between efficient learning by gradient descent and latching on information for long periods." Body, Section 3 ("Theorem 4" follows): "We now show the consequences of robust latching, i.e., vanishing gradient" ; "when storing one or more bit of information in a way that is resistant to noise, the gradient with respect to past events rapidly becomes very small in comparison to the gradient with respect to recent events." Body, Section 2: "This robustness essentially depends on the nonlinearity." | SUPPORTS "kept codes are held by a nonlinear latch" as a description of the dynamics: the one-neuron latch holds one bit through a nonlinear map with a hyperbolic attractor. LIMITS: the paper concerns trainability. It does not state that trained networks use such a latch, so that step is ours and needs the paper's own intervention test. The PDF is a course-hosted copy with an AT&T Bell Laboratories and Firenze affiliation line, not the IEEE typeset version: theorem numbers and page numbers may differ from the journal. The garbled Theorem 4 statement (limit of the derivative of a_t with respect to a_0 going to 0 as t grows) was not transcribed. | https://pubmed.ncbi.nlm.nih.gov/18267787/ ; https://www.dlsi.ua.es/~mlf/nnafmc/papers/bengio94learning.pdf |
| 62 | Sun, Winnubst, Natrajan, ..., Spruston 2025, Nature 640:165-175, doi 10.1038/s41586-024-08548-w (the A3 source: project7_retention/predictions/A3.json names "Sun et al.'s measure"; same paper as row 23 and the sun2025 entry of 2026-11-20) | VERIFIED (PMC11964937 XML, efetch) | Direction: "a population vector correlation for the two trial types ( Methods ), which decreased systematically in selected positions during training." Order: "the neural activity at the track region right before the far reward zone (pre-R2) decorrelating generally earlier than the region before the near reward zone (pre-R1; Fig. 2e,f )." Measure (Methods): "Each 5-cm spatial bin, we defined the population vector as the mean Δ F / F 0 value for all neurons." Fig. 2f legend: "Comparing all sessions showed significant difference between pre-R1 and pre-R2 regions (two-sided Wilcoxon signed-rank test, *** P = 9.96 × 10 −5 , 97 total sessions from 11 mice)." | Near and far similarity falls over learning (decorrelation), cue-delay positions included. Mice: 11, CA1 calcium imaging. SUPPORTS the "animals separate" half of the comparison. LIMITS: the beginning and end of the track "remained correlated throughout training for most mice", so separation is not uniform. The PV is stated per 5-cm bin, as cited, but the per-bin normalisation is not in the quoted sentence and was not read. The paper's next-step RNNs did not orthogonalise (row 23). | https://pmc.ncbi.nlm.nih.gov/articles/PMC11964937/ |
| 63 | Carpenter, Manson, Jeffery, Burgess, Barry 2015, Curr Biol 25(9):1176-1182, doi 10.1016/j.cub.2015.02.037 | VERIFIED 2026-11-21 (row 5 of the 2026-11-21 table; protocol entry above it) | "During initial exposures to the multicompartment environment, grid firing patterns were dominated by local environmental cues, replicating between the two compartments. However, with prolonged experience, grid cell firing patterns formed a single, continuous representation that spanned both compartments." Time scale: "Rats ran at most one session per day for a maximum of 20 sessions" (Supplemental, Experimental Procedures); between-compartment correlation against session r = -0.6674, p = 1.669 × 10-12 (Fig. 1D). | Experience moves grid cells from repeating across identical compartments to one global map, over up to 20 daily sessions, gradually. The direction runs from repetition to merging, so it CONTRADICTS "animals separate" for grid cells over days and SUPPORTS "animals start merged-by-repetition". Days between sessions and pretraining length are NOT REPORTED. | https://pmc.ncbi.nlm.nih.gov/articles/PMC4425461/ |
| 64 | Skaggs and McNaughton 1998, J Neurosci 18(20):8455-8466, doi 10.1523/JNEUROSCI.18-20-08455.1998 | ABSTRACT only (row 1 of the 2026-11-21 table); full text NOT REACHED 2026-11-22 (PMC efetch returned 6,923 bytes of front matter; Europe PMC HTTP 500; jneurosci.org PDF URL returned an HTML page) | "For each rat, a higher-than-chance fraction of cells had similarly shaped spatial firing fields in both boxes, but other cells had completely different fields in the two boxes." | Partial repetition in CA1 between near-identical boxes joined by a corridor, 4 rats, 10-39 cells, rat-dependent. MIXED: it supports repetition of a subset and separation of the rest. The body (box dimensions, exposure schedule, correlation measure) is UNVERIFIED. | https://pmc.ncbi.nlm.nih.gov/articles/PMC6792855/ |
| 65 | Spiers, Hayman, Jovalekic, Marozzi, Jeffery 2015, Cereb Cortex 25(1):10-25, doi 10.1093/cercor/bht198 | VERIFIED 2026-11-21 (Europe PMC fullTextXML, row A2 of the Part 5 table and the parent re-check); not re-fetched 2026-11-22 | "the overall mean correlation coefficient across all 6 comparisons was 0.48 ± 0.03 ... For the shuffled data, the overall mean correlation was 0.01 ± 0.01"; "Ten rats ... 104 cells met our acceptance criteria". | CA1 fields repeat across four parallel identical compartments with no task demand (mean r 0.48 against shuffle 0.01, n = 104 cells, 10 rats). CONTRADICTS "animals separate" for identical compartments in a foraging task, and SUPPORTS "animals repeat". Pairwise values are in Table 2 (see the Part 5 table). | https://pmc.ncbi.nlm.nih.gov/articles/PMC4400414/ |
| 66 | Leutgeb et al. 2005, Science 309(5734):619-623, doi 10.1126/science.1114037 (methods detail for the variable-place-constant-cue condition) | NOT REACHED (Europe PMC core record: isOpenAccess N, inEPMC N, hasPDF N; science.org PDF URL returned a non-PDF response) | none beyond rows 59 and 60 | The methods of the identical-chamber-in-different-places condition are UNVERIFIED: chamber count, rooms, rats and cell numbers, and the CA3 and CA1 split are not confirmed. Do not cite a methods detail from this source until the full text is read. | https://pubmed.ncbi.nlm.nih.gov/16040709/ |

Net reading of rows 61 to 66 for the two sentences (2026-11-22): the animal evidence on identical compartments runs from
repetition (Spiers, Carpenter early sessions, part of Skaggs) toward merging (Carpenter late sessions) or toward partial
separation (Skaggs), and Sun's mice separate similar track segments over learning under a task demand. "Networks merge
where animals separate" is supported by Sun only where the task demands the distinction. It is not supported by Spiers,
where animals repeat rather than separate. The latch sentence is supported as dynamics theory (row 61) and unsupported as
a statement about the trained networks until the paper's intervention test is cited.

Correction to row 63 (parent, 22 Nov 2026; source re-read from the PMC abstract, https://pmc.ncbi.nlm.nih.gov/articles/PMC4425461/, via NCBI efetch): the row's verdict "contradicts 'animals separate'" is wrong. The abstract says grid firing at first "replicat[ed] between the two compartments" and "with prolonged experience, grid cell firing patterns formed a single, continuous representation that spanned both compartments." A continuous grid gives the two compartments different grid phases, so experience separates them. Carpenter 2015 supports "animals separate with experience" for mEC grid cells. Spiers 2015 (row 65) reports repetition in CA1 place cells, so the animal evidence differs by region.

## Erased or hidden room citations, 29 November 2026

- [Elhage et al. 2022](https://arxiv.org/abs/2209.10652), arXiv:2209.10652, 16 authors read from the abstract page. Abstract quote: "arising as a result of models storing additional sparse features in "superposition."" Supports: networks can store sparse features overlapping in fewer dimensions. Not supported by this source: any statement about linear probes; the paper text does not attribute that to it.
- [Makhzani and Frey 2014](https://arxiv.org/abs/1312.5663), arXiv:1312.5663, ICLR 2014 per the DBLP listing on the page. Abstract quote: "an autoencoder with linear activation function, where in hidden layers only the k highest activities are kept." Supports: the top-k sparse autoencoder used in section 108.


## Sensory reference frames and the reconstruction control, 1 December 2026

- **CA1 reference frames.** [Radvansky et al., Cell Reports (2021)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8382043/) Results and Figures 2–4 show task-related changes in CA1 representations in the same visual and olfactory environment. The manipulation changes behavioral demands.
- **Entorhinal reference frames.** [Davoudi et al., Neuron (2026)](https://pubmed.ncbi.nlm.nih.gov/41923616/) reports preferential olfactory and visual coding in lateral and medial entorhinal cortex, respectively, across task demands. This observational result motivates measuring both the acquired representation and how it is used at retrieval.
- **Model control.** The archived `outputs/environment_memory/sensory_correspondence/scoring/endpoints.csv` rows at 1,000 updates, eight seeds and odd target phases reproduce the paired median visual-reconstruction reductions in matched target squared error of 0.016520 and 0.011321 in quarter- and half-turn arenas. Each pair favors reconstruction. Next-view prediction has a paired median shape advantage of 0.053906 in the quarter-turn arena, with all eight pairs favorable. These are vision-only objectives with the original source-fit gate. The paired goal-frame reversal remains a prediction (ledger §163).
