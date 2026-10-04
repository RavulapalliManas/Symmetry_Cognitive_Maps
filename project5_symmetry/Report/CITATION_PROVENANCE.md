# Citation provenance (borrowed numbers, quotes and paraphrases)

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
