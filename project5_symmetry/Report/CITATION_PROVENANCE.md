# Citation provenance (borrowed numbers, quotes and paraphrases)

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
