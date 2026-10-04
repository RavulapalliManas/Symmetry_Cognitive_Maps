# Gate 0 contract v3 — symmetry paper, full rewrite (2026-10-04)

Supersedes CONTRACT_v2.md. Changes: L1 shows that reaching the input limit depends on the learner; the
learning physics joins the main text; coined terms leave the paper (user rule, CLAUDE.md 0.6); the
title changes. Numbers come from the files named in `v5/NUMBER_SOURCES.md`.

1. **Readers.** (a) Systems neuroscientists who record place and head-direction cells in look-alike
   rooms. (b) Computational neuroscientists who build learned models of the hippocampal map.
   (c) NeuroAI and ML readers who ask what a predictive network represents when inputs are ambiguous.
   Shared assumption: the head-direction system separates rotated rooms because it supplies directional
   information, so a poorer signal should separate them less well.

2. **The denial.** What separates two look-alike places is not how much the head-direction signal tells
   about heading. It is whether the signal reads differently at the two places. Calibration: we affirm
   that the head-direction system is what separates rotated rooms (Grieves 2016; Harland 2017); we deny
   that its information content is the operative property.

3. **The ping.** A recurrent network trained only to predict its next view gives one state to exactly
   the places that its views and its head-direction signal cannot tell apart, and this aliasing sets what
   any downstream learner can learn from the map.

4. **The nugget.** If two places produce the same stream of views and movement signals, a network driven
   from them passes through the same states. A heading signal reads the same after a translation and
   differently after a rotation. So which places share a state is decided by how the signal transforms
   under the symmetry of the layout, and a one-bit signal of the right kind is enough to separate them.

5. **ABT.**
   - AND: place fields repeat across identical rooms that lie side by side, far less across rooms that
     are rotated; head-direction lesions restore repetition in rotated rooms and impair learning there.
   - BUT: a lesion removes both the information the signal carries and its dependence on room
     orientation, so no animal experiment says which property does the work, or what the merged code
     costs a learner.
   - THEREFORE: in networks we hold the information fixed at one bit and change only whether the bit
     reads the same at symmetric places. That alone decides the map, and the resulting aliasing
     predicts transfer, failure to discriminate, interference and the lesion effects, with the learning
     curves following from the code's spectrum with nothing fitted.

## Front-matter claims (each refutable, each with its evidence)
1. Matched-information test: two one-bit signals give opposite maps in a symmetric arena and the same
   map in an asymmetric one (disambiguation accuracy, paths and orbits held out; annulus replicate).
2. Limits: each signal aliases exactly the symmetries it leaves unchanged (mirror identity; C4 floors;
   input bound; share of variance differing between partners 0.0001). Recurrent learners separate
   nearly all the rest; a fixed-window transformer separates none.
3. Consequences: goal transfer, no discrimination, interference (masking test), lesion and learning,
   blind navigation errors; kernel theory predicts readout learning curves with nothing fitted.
4. Animals: repetition and its dependence on arrangement, the lesion interaction, impaired learning
   after lesion (direction only), and the departures (rate differences, entry code, anchoring).

## Terminology (one term per concept; established terms only)
| Concept | Term in the paper | Not used |
|---|---|---|
| two positions share one population state | the fold; folded; to fold (defined once in the Introduction as perceptual aliasing, Whitehead & Ballard 1991, applied to all positions a symmetry relates) | aliasing as the paper's own term |
| the opposite | separate; disambiguate | lift |
| the space the folded code maps | quotient X/G | - |
| a position's image under a symmetry | partner (defined at first use as "symmetry-related position") | orbit-mate |
| region the symmetry maps onto its images | fundamental domain; "domain" | copy |
| the decoder readout | disambiguation accuracy (described operationally; no standard name exists) | orbit-phase decoding |
| single-unit phenomenon | field repetition (Spiers 2015; Grieves 2016) | - |
| the heading input | head-direction signal | compass |
| the four inputs | \textit{full}, \textit{parity}, \textit{axis}, \textit{const} | flipped bit |

## Precision rules
- Training is not development.
- The aliasing argument is an upper bound on what can be separated, never a prediction that the rest is.
- Hedges in REWRITE_INVARIANTS.md section 4 keep their strength, except those overturned by the
  2026-10-02/04 evidence (residual; replay as one variable; rate remapping), logged in the edit logs.
- Voice: plain, first-person plural, one point per paragraph stated in its first sentence, no rhetorical
  contrast pairs, no em-dashes, no discovery chronology.

## Amendment, 2026-10-04 (user decision)

The user chose to bring back "fold" as the paper's single named concept ("Bring back 'fold' only"). The paper defines
it once, in the Introduction, against the established term: "This is perceptual aliasing (Whitehead and Ballard 1991),
applied to positions that a symmetry relates. ... We call this a fold, and say that the map is folded." From there the
paper says the fold, folded, to fold. "Aliasing" and "aliased" stay only where they carry the literature's sense
(perceptual aliasing, aliased observations, aliased belief, aliased views, and one Methods sentence on identical views).
The other terms of the table are unchanged: partner, fundamental domain / domain, disambiguation accuracy,
head-direction signal, separate / disambiguate. "Lift", "orbit-phase", "compass", "copy" (as a region) and "encoding"
(for the signal variants) stay out. Script: scratch/rewrite/apply_fold_v5.py (idempotent; run after apply_si_v5.py).
Lines above this amendment that say "aliasing" for the paper's concept now read "the fold".
