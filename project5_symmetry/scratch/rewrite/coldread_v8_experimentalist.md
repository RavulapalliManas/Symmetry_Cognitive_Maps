# Cold read, v8 (main_best.pdf), as a CA1 and head-direction experimentalist

Ranked by how much each item slows me (most first). Pages are PDF pages.

1. **"cells" means grid positions and neurons (type 1, 2).** p3: "a decoder tested at cells it had never seen read out the room at 0.987." Fig. 2 says "room decoded at unseen cells", Fig. 4c says "a cell and its twin", and Fig. 5d says "fields per cell" where p9 says "fields per unit". Rewrite: "a decoder tested at positions it had never seen read out the room at 0.987." Use "position" for the grid and "unit" for model neurons, figures included.

2. **"Twins" breaks its own definition (type 1, 2).** p2: "Call two positions twins if a half-turn of the arena about its centre carries one onto the other. In an arena with fourfold symmetry a position has three twins, and in two identical rooms the twin of a spot is the same spot in the other room." A half-turn gives one twin, and translated rooms are not related by a half-turn. Rewrite: "Call two positions twins if a symmetry of the layout (a rotation, or the shift that carries one identical room onto another) carries one onto the other."

3. **The lesion is "decisive" on p13 and "cannot decide" on p2 (type 3).** p2: "A lesion cannot decide between them, because it removes both at once". p13: "The lesion experiments supply the decisive test". Rewrite p13: "The lesion experiments test a signed prediction of the account."

4. **Theorem conditions contradict Limitations (type 3).** p3: "Its conditions hold in every experiment here". p17: "The room mazes satisfy the theorem only approximately". Rewrite p3: "Its conditions hold exactly in the open arenas and approximately in the room mazes (Methods)."

5. **One "93%" stands for two measurements (type 2, 6).** p13: "under axis in the half-turn arena, 93.1% of all units score above 0.8" (rate-map symmetry). p16: "Under axis in the asymmetric arena, 93% of units are bidirectional". The supplement shows p16 is directional tuning in C1, and the main text never defines "bidirectional". For a head-direction person, a two-peaked tuning curve and a symmetric rate map are different properties, and p16 merges them. Rewrite: "the directional tuning of 93% of units has two opposite peaks (Methods), yet twins stay separated."

6. **One measure has three names and two values (type 2, 6).** The three names are "half-turn correlation r" (Fig. 3b), "symmetry index" (p13) and "rate-map symmetry under a half-turn" (Fig. 7a). C1 axis is "(0.90)" on p6 and "averages 0.61" on p13. Add to p13: "(smoothed maps, all units; Fig. 3b uses the 40 most informative units)."

7. **Intact baselines change between sections (type 4, 6).** Rotated-room repetition is −0.080 (p3), "−0.137 intact" (p9), and about −0.2 at dose 0 (Fig. 5c). Room decoding is 0.987 (p3) and 0.996 (p9). Translated repetition is "0.996 → 0.996" in the Fig. 5c caption, but p9 reports 0.982 when silenced. Only Table 4 shows these are three network sets. Name the set in the text: "In a second set of two-room networks (n = 6 per maze), fields repeat…".

8. **Test-time silencing is called a lesion (type 5).** You zero an input the network never saw in training. An LMN-lesioned rat lives and learns without the signal. A referee will read the 31–38% loss as a possible out-of-distribution effect. Fig. 5 says "lesion dose" and "sham", the text says "silencing", and "sham" is undefined for networks. Wording: "Acute silencing at test reproduces the direction of the lesion effects."

9. **"Abolishes" and "exactly" overclaim (type 5).** p13: "lateral mammillary nuclei, which abolishes the head-direction signal (Blair et al., 1999; Bassett et al., 2007)". Those papers show the loss in the anterior thalamus. Add "in the anterior thalamus". "found exactly this pattern" should be "found this pattern".

10. **"Both outcomes" with one mismatch (type 5).** p15: "Our networks show both outcomes (Fig. 5d), although in the asymmetric arena our field count falls where Calton and colleagues saw no change." Rewrite: "Our networks show the increase in the symmetric arenas (16% and 20%). In the asymmetric arena the count falls by 11%, where Calton and colleagues saw no change."

11. **Prediction does and does not require twin identity (type 3).** p8: "Predicting the next view therefore does not require knowing which of two twins the agent is at". p9: "Prediction is what makes the networks use the heading at all." Add a bridge sentence. Also, a failed linear decoder does not show that the transformer lacks the information. Wording: "a linear decoder could not read twin identity from the transformer's states (0.492, n = 5)."

12. **"Identical statistics" (type 5).** Abstract: "carry exactly one bit, with identical statistics". This holds per step under a uniform heading prior. It fails over time: every 90° turn toggles axis, and only half of them toggle flip. Wording: "each carries one bit per step, with the same marginal statistics".

13. **The four-condition count skips the third (type 3).** p15: "Two of the four have close precedents … The fourth is open". The intact two-cue square is not counted. Also, "that the symmetric cortical cells survive the lesion" is not needed. const folds too (Table 2, 0.502), so the prediction does not depend on those cells.

14. **The flip goal transfer has a partial account (type 5).** p11: "One condition has no such account: under flip, 0.209 of the goal reaches one of the twins a quarter-turn away". flip reads the same at a quarter-turn twin for half of the headings, so some transfer is expected. Table 1's "no" hides this. Wording: "what has no account is that one quarter-turn twin receives more (0.209) than the other."

15. **The untrained baseline looks like chance (type 1).** p11: "against 0.50 for an untrained network." With four symmetric starts, I read 0.50 as a coin flip. Add the Methods anchors: "(true-state readout 0.97; random actions 0.025)".

16. **"Present but smaller" (type 5).** p13: "the same-orientation correlation is present but smaller (r = 0.23; 127 pairs of fields from 40 cells in 5 rats)". Methods says that a cell-level directionality scramble "reproduces (indeed exceeds)" this value. The 127 pairs are not independent. The orthogonal correlation also depends on an arbitrary pairing of E/W with N/S. Wording: "r = 0.23 …, a value that cell-level directional tuning alone reproduces".

17. **Hard sentence (type 1).** p9: "The part of the code that varies from one set of twins to the next, which is the map of the folded arena, shrinks by about a third in every arena, between 31% and 38%, and the loss is not ordered by symmetry (Methods)." Rewrite: "Silencing shrinks the map of the folded arena (the variance of the code between sets of twins) by 31% to 38% in every arena. The loss is not ordered by symmetry." On p9, "near chance (0.566 and 0.567)" comes before the 0.55-floor caveat. Put the caveat first.

18. **Other double names and early terms (type 2).** "parallel/radial" (Fig. 1c, p13–15) duplicates "translated/rotated". "An earlier decoder" (p9) is the "orbit-held-out decoder" (Fig. 5a). Fig. 1b uses "fundamental domain", "orbit" and "X/G" before the text defines them.

19. **Figure mismatches (type 6).** Fig. 5c stops at dose 0.6, where rotated repetition is still near 0, so it does not yet show "a graded version" of 0.958. Fig. 5c also prints Harland statistics ("65% → 63% n.s.") that no caption mentions. The "ceiling" line in Fig. 5a has no explanation. In Fig. 3b, "r = 0.98" printed three times looks like a copy error.

20. **Repeats (type 4).** "Differ only in what a half-turn does" appears five times (p1, p2, Table 1 caption, p5 heading, p5 l.155). The bound caveat on p3 reappears on p8 ("it does not say that a network will separate the rest"). The Grieves/Harland/Smith summary appears three times.

21. **Priority wording (type 5).** p16: "which is our claim reached independently". Use "which agrees with our result".

## Dull and fun (type 7)

Fun: the compass thought experiment (p2); "One bit does the work of two when the symmetry flips it, and nothing when it does not"; "It is tempting to predict … For an intact rat, the account predicts that they do not"; "Head direction is simply the signal we could vary cleanly"; the "take the compass away" opener (p9).

Dull: the decoder caveat on p9; the kernel paragraph ("591 of 592 cases … 20 shuffles"), where the point that the fold halves the training positions (9.7 against 19.9) is buried; the input-limit paragraph (p9).

## Verdict

The matched axis/flip pair is clean, and it persuades me. The prose loses trust through terminology, not logic: "cells" means two things, "twins" breaks its own definition, one "93%" stands for two measurements, and the intact baselines change between sections. The lesion and CA1 paragraphs also claim more than the data show ("decisive", "abolishes", "exactly", "both outcomes", "present").
