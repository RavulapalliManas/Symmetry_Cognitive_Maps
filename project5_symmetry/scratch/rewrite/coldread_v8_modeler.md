# Cold read, v8 (main_best.pdf): modeler view

Ranked by severity. p = PDF page, l = margin line.

## Problems

1. **axis and flip do not have identical statistics (p1 l13-14; p2 l84-85; p5 l155).** The movement input is speed plus heading, so heading is the only turn signal. Every 90° turn changes the axis bit (E→S, S→W). Only half of the turns change the flip bit (E→S keeps it). The marginal entropy is matched, but the temporal statistics and the turn information are not. "Nothing else distinguishes the two" is false. The C1 tie (0.964 against 0.963) is the control that saves the result. Rewrite l84-85: "The two carry the same information about heading at each step, with the same marginal statistics. They differ in what a half-turn does to them, and in how often a turn changes them. In the asymmetric arena that second difference has no effect (Table 2)."

2. **The scope of the theorem contradicts itself.** p3 l132: "Its conditions hold in every experiment here". p17 l435-436: the room mazes satisfy it "only approximately". p24 l720-721: they "test the principle empirically rather than instantiating the theorem". The abstract (l20) inherits the problem. Restrict l132 to "every open-arena experiment".

3. **The silencing section has four gaps (p9 l227-249, Fig. 5).**
   - At test time, zeroing heading gives an input the network never saw. Under const each channel is 1/4, not 0. "Folds" is not separated from "out of distribution". The text does not say which trained signal is silenced.
   - The Methods define neither the map measure (Fig. 5b, "% vs sham") nor "sham" for networks.
   - l233 says "the theorem predicts different consequences for each". The theorem says nothing about degradation. Write "the account".
   - "C1 and C4 lose the same third" (Fig. 5b) rests on p = 0.61 at n = 6 against 4. The Methods also report that C2 loses less than C4 in every network (U = 24, the maximum).

4. **Intact rotated-room repetition has three values:** −0.080 (Fig. 2a, n = 8), −0.137 (l252, n = 6) and about −0.19 (Fig. 5c, dose 0). Translated rooms read 0.997→0.982 in the text and 0.996→0.996 in the caption. Table 4 explains the network sets. The text at l251 does not. Add "(a separate set of six networks per maze; Methods)".

5. **The room results come before the decoder rule, and their numbers are not in Fig. 2.** l142-146 define the path-held-out rule after the room section. The rotated-room value 0.987 (l108) comes from the unseen-cells decoder, which can recognise paths. The leak-free value (0.996, l253) is in another network set. The values 0.497 (l113) and 0.238 (l117) cite Fig. 2, which shows other decoders (about 0.51 and 0.26). In Table 5, the rotation bins overlap ("0–2 / 2–5"), and "0.9" at 10+ steps contradicts "rises to its ceiling" (l729).

6. **The ceiling argument claims more than the theorem gives (p6 l184-190).** l185 says "no lower and no higher", but the theorem gives an upper bound only. const at 0.248 equals chance, and a broken code reads the same. Only axis (0.472, chance 0.25) separates "folded" from "broken". Nothing tests whether 0.472 is below 1/2. Rewrite: "The theorem caps a code folded by |G| rotations at 1/|G|. A code that still maps the folded arena should reach that cap, and a broken code should sit at chance."

7. **"Twins" has three meanings in l66-68:** a half-turn, then "three twins" under the quarter-turns, then a translation between rooms. Rewrite: "Call two positions twins if a symmetry of the layout (a half-turn, a quarter-turn, or the shift from one room to the other) carries one onto the other."

8. **The predictor comparison is underspecified (p8-9 l200-226).**
   - "A learner that predicts well and maps nothing" rests on twin separation only (0.492, n = 5). The paper reports no transformer position R² and no error values. Write "separates no twins".
   - The views are symmetric, so view prediction never needs the identity of the twin. The paper does not test why the RNNs separate twins anyway.
   - The networks match the memoryless input limit within 0.024 (l213). So the RNNs seem to carry their current input forward, with no added memory. This mechanism is underplayed under an unrelated header.

9. **The single-cell claim is too strong (l311): "A high symmetry index therefore reports a heading signal ... not a fold".** Fig. 7a: 0.61 without a fold, 0.97 with one, and 93.1% of folded units above 0.8. The index is confounded, but it is not uninformative. At l403, "93% of units are bidirectional" uses a term that the text never defines. It is a different statistic from the 93.1% at l314. At l404, change "removes the apparent paradox" to "suggests one resolution of".

10. **The city-block prediction cannot test the fold (l315-327).** A conjunctive place-by-direction code with a per-cell direction preference gives the same pattern: correlation within one orientation and none across orthogonal alleys. The paper raises this objection for the CA1 data (l325-326), and it applies equally to the model. "Present but smaller (r = 0.23)" reads as support. Methods l771-772 say the scramble control "reproduces (indeed exceeds)" it.

11. **Fig. 6f disagrees with the Methods.** At half silencing, one rotation network sits near 0.52. Methods l811: "all 8 networks reach criterion", and the text calls the effect "smaller". The effect is bimodal.

12. **The pass rate in "nothing fitted" (l291) depends on the ridge.** It is 591 of 592 at 10^-3 and 495 of 592 at 10^-5 (l689). The text does not define a "case".

13. **Smaller gaps.** Jeffery (2023) is cited for the information account (l53-54) and for symmetry breaking (l425-428). The eight exceptions in "104 of the 112" (l193) rest on n = 4 networks from another sweep (l795). The Table 3 autoencoder row has no room-maze result behind it.

14. **Names drift.**
    - "Silencing" becomes "lesion dose", "full lesion" and "sham" in Fig. 5.
    - "Orbit-held-out decoder" becomes "an earlier decoder" (l244).
    - "Map of the folded arena", "variance between sets of twins" and "orbit variance" name one quantity.
    - "Translated/rotated" becomes "parallel/radial".
    - The Fig. 3b caption calls every r a half-turn correlation, but the C4 row is a quarter-turn correlation.

## Sentences I had to re-read

- l136-140: "...two reasons it might not. Its objective might not require it". "Its" has no clear referent, and a table splits the passage. Rewrite: "A network might still fail to separate twins its inputs distinguish, for two reasons. Its training objective might not require it. Or its heading signal might carry too little information."
- l239-240: "The part of the code that varies from one set of twins to the next, which is the map of the folded arena, shrinks". Write: "The map of the folded arena (the variance of the code across sets of twins) shrinks by about a third in every arena, between 31% and 38%".
- l244-246: "These accuracies come from an earlier decoder whose reading ... is near 0.55 ... so 0.862 is an upper estimate". Move this to the caption. In the text, keep "(orbit-held-out decoder, which reads about 0.55 on a fully folded code; Methods)".
- l400-401: "folds along the symmetries that the signal it reads cannot distinguish". Rewrite: "folds along every symmetry that leaves its input signal unchanged".
- l269: "that it goes no further is the measured part". Rewrite: "That it goes no further is not required by the theorem; we measured it."

## Repetition

- l136-137 and l201-202 make one point: the theorem bounds, it does not guarantee.
- l161-169 and l305-314 both make the symmetric-cell point, with different numbers (0.90, 0.61). Cut l167-169 to one sentence.
- l112 and l436-437 both say that the networks fold translated rooms more than rats do.

## Overclaims and underclaims

- l329-330: "Not because of how much it says". This was shown in networks only. Add "In our networks".
- l87: "The answer is unambiguous." Let the numbers carry it.
- l349 "decisive test" and l353 "found exactly this pattern". The model reproduces the direction of a known result. Write "a signed test" and "found this pattern".
- l288: "A fold can also speed learning". This holds only for goals that respect the symmetry (const is slower than full). Say so in that sentence.
- Underclaim: see item 8.

## Where the prose carries and where it is flat

These passages carry the reader with confidence and no hype:
- the thought experiment (l59-72)
- "The surprise is the asymmetric arena" (l167)
- "A decoder at chance is a negative result, and a code that had simply broken down would give one too" (l183)
- the compass-removal opening (l228-231)

These passages are flat:
- The kernel paragraph (l288-299) stacks five numbers with no intuition. Add: a symmetric goal already lies in the subspace the folded code keeps.
- "Panels (a) and (b) together are the argument" (Fig. 5) tells and does not show.
- The decoder caveats at l244-246 stall the strongest section.

## Verdict

The matched pair is a clean design, and the C1/C2 contrast (0.964 against 0.963, then 0.952 against 0.501) carries the paper. Its headline claim of "identical statistics" is false for the turn information that each bit carries. The scope of the theorem and the silencing-as-lesion analogy are also stated loosely. Items 1-6 need text changes and a few numbers, not new experiments. They decide whether a modeling referee trusts the rest.
