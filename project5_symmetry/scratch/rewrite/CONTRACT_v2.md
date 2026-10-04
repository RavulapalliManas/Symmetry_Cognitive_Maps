# Gate 0 contract v2 — symmetry paper (2026-10-04)

Supersedes CONTRACT.md (2026-10-02) after the 2026-10-02/04 results. Evidence and numbers:
`../../RESULTS_AND_IDEAS.md` (register) and `LEDGER.md`. Every number used in prose is recomputed
from its CSV at the time of writing (global rule §5.1).

1. **Readers.** (a) Computational neuroscientists who build learned models of the hippocampal map.
   (b) Systems neuroscientists who record place and head-direction cells in look-alike environments.
   (c) NeuroAI / ML readers who ask what a predictive world model learns when inputs are ambiguous.
   Shared assumption: a learned map separates two places when the agent's signals carry enough
   information to tell them apart; arena symmetry is a nuisance removed with a cue card.

2. **The denial.** What looks like a question of how much an agent's signals tell it is a question of
   how those signals transform under the symmetries of its experience. Calibration: affirm that
   directional information matters (Grieves 2016; Harland 2017); deny that its amount decides.

3. **The ping.** A predictive learner given no spatial prior maps its world only up to the symmetries
   its own self-motion signal leaves unchanged, and that quotient, not the arena, sets what it can
   later learn.

4. **The nugget.** If two places produce the same stream of views and movement signals, no learner can
   tell them apart. With almost nothing built in, the map is therefore set by the symmetry of the
   agent's experience. A heading signal reads the same after a translation and differently after a
   rotation.

5. **ABT.**
   - AND: place cells repeat their fields across rooms related by a translation and far less across
     rooms related by a rotation; head-direction lesions restore repetition in rotated rooms and slow
     learning there (Grieves 2016; Harland 2017; Smith 2019); predictive networks grow place-like
     maps with no spatial prior (Levenstein 2024).
   - BUT: no study has separated how much a self-motion signal tells from how it transforms under the
     symmetry, or asked what the resulting map makes learnable; in animals a lesion removes both at once.
   - THEREFORE: in a minimally specified predictive network we hold the bits fixed and vary only the
     transformation. The map becomes the quotient by the symmetries the signal leaves unchanged, and
     that quotient predicts transfer, interference and the lesion effects on learning, with nothing
     fitted. The symmetry of an environment becomes a controlled variable in how predictive maps form.

## Front-matter claims (three, each refutable, each with its evidence)
1. Matched-information test: two one-bit heading signals give opposite maps in a symmetric arena and
   the same map in an asymmetric one; the fold is exact and falls to the floor of each signal's
   invariance group (phase tables, leak-free decoding; mirror identity; C4 floors; annulus).
2. Consequences: what a readout transfers, fails to discriminate and suffers as interference is
   predicted from the frozen code's spectrum with nothing fitted (group transfer; TD value; masking
   test; kernel theory).
3. Animals: the account reproduces field repetition and the head-direction lesion interaction, and
   matches the lesion's effect on learning in radial compartments (Smith 2019); it departs from mice
   in anchoring and in the persistence of the entry code (stated as limits; L4-L6 outcomes).

## Supporting results (Results body, not front matter)
Prediction builds the map (non-predictive objectives tested form no map: identity k=0, delayed
reconstruction); training trajectory (fold first, separation later); replay and theta content follow
the fold for copy identity; measurement cautions (path-identity decoder leak, RSA under folding,
TDA readout calibration); architecture generality (L1, pending).

## Precision rules (unchanged unless noted)
- "Fold": defined once geometrically; measured by leak-free orbit-phase decoding (paths held out).
- One term for the input: "head-direction signal".
- Keep every hedge in `REWRITE_INVARIANTS.md` §4, EXCEPT hedges that the new evidence overturns (the
  "not exactly complete" residual): those change only with the user's approval, logged per edit.
- Training is not development: describe training trajectories as model training, never as animal
  development; the developmental program is the next paper.
