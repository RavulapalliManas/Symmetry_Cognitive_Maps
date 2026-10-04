# Gate 0 contract — symmetry paper, front-matter rewrite (2026-10-02)

Framing decision: D1-final in `LEDGER.md`. Evidence for novelty: `LIT_CHECK_framing2.md`.
Numbers: every value used in the new front matter is recomputed in `front_numbers.csv`
(script `recompute_front_numbers.py`).

1. **Readers.** (a) Computational neuroscientists who build learned models of the hippocampal map
   and ask what such a map represents. (b) Systems neuroscientists who record place and
   head-direction cells in look-alike environments. Shared assumption: a learned map separates two
   places when the animal's signals carry enough information to tell them apart; the symmetry of
   the environment is a nuisance that experimenters remove with a cue card, not a variable that sets
   what the map represents.

2. **The denial.** What looks like a question of how much an animal's signals tell it is a question
   of how those signals transform under the symmetries of its whole experience: what it sees, how it
   moves, where it starts, and what its head-direction signal reports. Calibration: affirm that
   directional information matters (Grieves 2016, Jeffery 2023, Harland 2017 say so); deny that its
   amount is the deciding variable.

3. **The ping.** A map learned by prediction treats as one place every set of positions related by a
   symmetry of the agent's experience that its head-direction signal leaves unchanged.

4. **The nugget.** If moving through two places produces the same stream of views and movement
   signals, no learner can tell them apart. A head-direction signal reads the same after a
   translation and differently after a rotation.

5. **ABT.**
   - AND: place cells repeat their fields across identical rooms related by a translation and far
     less across rooms related by a rotation; theory says an ideal predictor merges histories that
     share a future.
   - BUT: no study has separated how much a signal tells the animal from how it transforms under the
     symmetry, and animals cannot, because a lesion removes both at once.
   - THEREFORE: we hold the bits fixed in a predictive network and vary only how the head-direction
     signal transforms; the map merges the places related by symmetries the signal leaves unchanged,
     which accounts for the rodent repetition data and the head-direction lesion, and makes the
     symmetry of experience a variable in how a map develops.

## Claims, in order (each refutable, each with its evidence)
1. Matched-bit test: same one bit, opposite maps in a symmetric arena, indistinguishable maps in an
   asymmetric arena (Table phase).
2. Which places merge: each code falls close to the chance level of the symmetries it leaves
   unchanged (Table c4). Theorem stated as a corollary of Nguyen et al. 2023, Lemma 1.
3. The objective decides: reconstruction merges positions under every code; prediction does not
   (Table horizon). Cite Levenstein Fig. 3e for the general horizon effect.
4. Animal data: compartments (Grieves, Spiers) reproduced; Harland lesion sign predicted; in-silico
   lesion separates information loss from symmetry loss.
5. Measurement warning: single-cell symmetry measures report folding where none can exist (model).

## Precision rules
- Not "equivariance, not information". Use: not how much the signal tells about heading, but whether
  it changes under the symmetry, which is the same as whether it carries any information about which
  copy the agent is in.
- "Fold": defined once, geometrically, with "coincide", and measured by orbit-phase decoding.
- One term for the input: "head-direction signal". "Compass" only as the metaphor in the intuition,
  never as a technical noun.
- Keep every hedge in `REWRITE_INVARIANTS.md` §4 ("almost completely", "consistent with but not
  diagnostic", "untested here rather than refuted", and the rest).
