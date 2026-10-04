# Cold read v6: story, terms, readability, practice

Reader: a systems neuroscientist (hippocampus, head-direction cells) who reads computational papers and has not seen this paper.
Source: `project5_symmetry/Report/elife/main_best.tex`, 1920 lines. All line numbers refer to that file.
Mode: audit only. I changed no manuscript file. I did not check cited sources against the originals. Numbers quoted from Zhang 2022, Lachance 2024, Harland 2017, Calton 2003 and Fuhs 2005 are therefore unverified here.

---

## 1. Intuition trace (title, abstract, Introduction only)

### What I took away, in plain words

- **Question.** Rats lose place-field repetition when identical rooms are rotated relative to each other. A head-direction lesion brings the repetition back. Which property of the head-direction signal keeps rotated rooms apart: the amount of heading information it carries, or whether it reads differently at the two corresponding places?
- **Why a physiologist should care.** A lesion removes both properties at once, so animal data cannot separate them. Also, if two places share one code, whatever the animal learns at one place goes to the other. That is a behavioural cost, and Grieves 2016 saw one.
- **Key idea.** If every input (view and self-motion signal) is the same at two places, a network that only sees those inputs must give them the same state. This is perceptual aliasing. The head-direction signal reads the same at corresponding places of translated rooms and differently in rotated rooms. So translated rooms must share a code, and rotated rooms can be separated.
- **Main finding.** Two one-bit heading signals with identical statistics give opposite results in a half-turn-symmetric arena: 0.501 against 0.952 decoding of which partner the agent is at (chance 0.5). The deciding property is whether the signal changes under the symmetry, not how many bits it has. The shared code then fixes what a downstream readout can learn.

I could reconstruct all four. The intuition is good. The places where I lost the thread follow.

### Sentences where intuition lost the thread

| Line | What happened | What was missing |
|---|---|---|
| 11-12 (title) | "how the head-direction signal transforms" means nothing to a physiologist before reading the paper. "how much it tells" is informal. | A plain statement: "by whether the head-direction signal differs between the places, not by how much heading information it carries". |
| 28-30 | "One read the same at a position and at its image under a half-turn of the arena" | "image" is undefined for this reader. "position and the position opposite it after a 180-degree rotation of the arena" works. Also, the reader does not yet know the arena is one symmetric room, not two rooms. |
| 31-32 | "gave one state to exactly the positions whose inputs coincide, as if the arena were folded along its symmetry" | Good image. But "exactly" is stronger than the evidence: the networks give one state to positions whose inputs coincide (proved), and separate "nearly" everything else (line 108). |
| 34-35 | "the spectrum of the code predicted how fast a linear readout learned, with nothing fitted" | No reason is given why a physiologist should care about this. One clause on what it means ("how fast a downstream learner can learn a goal follows from the code alone") would help. |
| 52-57 | The first open question is stated as "what it is about a head-direction signal that separates rotated rooms". The two properties are introduced in the next sentences. | Fine, but the paragraph then cites Jeffery 2023 inside the question (line 55) and the thread pauses. Move Jeffery to after the two properties. |
| 62-66 | The thought experiment is clear. | None. This is the best paragraph in the paper. |
| 67-68 | The text jumps from "two identical rooms" to "an arena whose whole layout has a symmetry" without saying why. | A reason: "Rooms joined by a corridor are only approximately symmetric, so we state the argument for one arena whose whole layout is symmetric." The corridor caveat comes only at line 74-76, after the definition. |
| 69-73 | Three conditions (views and movement unchanged; same initial state; same start probability and same movement statistics) are stacked over four sentences. | A short numbered list, or one sentence that names all three conditions before the conclusion. |
| 74 | "Because the same holds at every position, the map behaves as if the arena had been folded onto itself" | A picture. Fig. 1d is the quotient, but it is not cited here. Cite Fig. 1d at the definition of the fold. |
| 80-83 | "the next view can often be predicted from the turns the agent makes and the views it has just seen, without knowing which of two symmetric positions it occupies" | This contradicts the claim the Introduction later makes for prediction (line 594 says prediction "does" require it). The reader does not know which claim to keep. |
| 84-85 | "a single bit that differs between symmetric positions might separate them weakly where the full heading separates them well" | This is the "amount of information" hypothesis. It is the hypothesis that the paper tests, but it is presented as a secondary reason why a learner may fail. Name it as the alternative hypothesis. |
| 93-95 | $C_1$, $C_2$, $C_4$ are introduced with no picture and no plain words beyond "half-turn" and "quarter-turn". | Cite Fig. 1b here. |
| 96-99 | The four signals. "parity groups east with south and west with north, so a half-turn reverses it" | No worked example. One example ("facing east gives 1; after a half-turn the agent faces west, which gives 0") makes this click. Also "parity" suggests even/odd heading index. With the order E,S,W,N used in the paper, even/odd is {E,W} vs {S,N}, which is the *axis* signal. The name actively misleads (see section 3). |
| 100 | *axis* resembles Jacob 2017 cells | Good. But "within-compartment bidirectional cells" needs one clause of definition. |
| 107-108 | "Each signal folds the map along exactly the symmetries that leave it unchanged" | Clear, if the reader already holds "fold". |
| 108-110 | The transformer arrives with no setup. | The Introduction never says that the learner type is a variable. Add it to the list at lines 101-102, or drop it from the Introduction. |
| 111-114 | Three consequences for learning and one spectral statement in four sentences. "a value readout", "erodes", "eigenvalue spectrum". | A physiologist needs the bridge: "A readout stands for a downstream area that learns from the map". The spectrum sentence needs a reason to exist here. |
| 116-118 | The measurement warning (single-cell symmetry scores are high even with no symmetry) | This is the most practical point for a recording lab. It is the last sentence of a long paragraph. It deserves its own short paragraph or a place in the abstract. |
| 120-123 | "they show the rate differences between repeated fields that Spiers 2015 report only as a weak, direct effect of a cue" | I read it three times. Rewrite (see section 4, item 6). |

---

## 2. Story trace through Results and Discussion

Legend: (a) could I predict why the subsection is there before reading it; (b) does the first sentence state the question; (c) does the end set up the next subsection.

### Results

**R0, lines 130-131 (preamble).** One sentence that lists Fig. 1 panels. It uses "quotient" (line 131) with no definition. Better to say what the Results will do, in order.

**R1, lines 152-197, "Identical rooms share one map under translation and separate under rotation".**
- (a) Yes. The Introduction opens with this animal result.
- (b) No. Line 154, "We begin with the layout in which repeated place fields were first studied", states a setting, not a question.
- (c) No. It ends at line 196-197 with the corridor exclusion and a pointer to Limitations.
- Detour: lines 173-197 are 25 lines of decoder-floor calibration (nearest-neighbour classifier, held-out paths, memoryless code, path-identity code, four-room replicate). A physiologist loses the main point. Two numbers carry the story (repetition 0.997 against -0.080; room decoding 0.998 under rotation). The rest belongs in Methods or Supplementary.
- Result before question: the first figure cited in Results is Fig. "function" panel c (line 161). In the float order this figure comes after six others (it sits at line 616), so the reader probably jumps from Fig. 1 to a late figure. The two-room data sits in a figure whose other panels are about horizon and replay.
- Wrong cross-reference: line 197 says the corridor is excluded "for the reason given in Limitations". The reason is in Methods (lines 1791-1802). Limitations (line 1520-1522) only names the corridor.

**R2, lines 216-262, "Why symmetric places must share a state".**
- (a) Yes. R1 begs the question.
- (b) Yes, line 218.
- (c) Partly. It ends by defining disambiguation accuracy and forward-referencing the single-cell section. It does not set up the matched-signal design.
- Problem: the theorem's statement (226-231) is in group-theory language that the Introduction did not prepare (free action, equivariant likelihood, "measurable with respect to the agent's belief"). The informal version at 218-221 is enough for the main text. The formal version could go to a box or Methods.
- Problem: "orbit" and "partner" are defined at 222-224, after "partner" was already used at line 105 and "orbit" at line 146.

**R3, lines 264-321, "Two one-bit signals that differ only under a half-turn".**
- (a) Yes. The Introduction promised the pair.
- (b) Yes. Line 266, "Two hypotheses make different predictions." Good.
- (c) No. It ends with rate-map observations (315-321), which are results, not design.
- Result before its question: the rate-map paragraph (315-321) reports a result (fields repeat under *axis* in $C_2$) inside the design subsection, before R4 asks the question.

**R4, lines 323-377, "The same bit of heading gives opposite maps".**
- (a) Yes.
- (b) It opens with the answer (line 325), not the question. Acceptable because R3 asked it.
- (c) No. It ends with robustness checks (annulus). The next subsection's question (does the fold match the group-theoretic ceiling?) is not set up.
- This is the core result. It is clean.

**R5, lines 379-483, "Each signal folds the map along exactly the symmetries that leave it unchanged".**
- (a) Partly. The $C_4$ ceiling test is predictable. The input-equivalence bound (443-460) is not.
- (b) Yes, line 381.
- (c) No.
- Three topics in one subsection: (1) $C_4$ ceilings (381-425); (2) the fold is exact, with decoder scatter (427-441); (3) how close networks get to the input bound, Eq. 1 (443-460). Topic 3 answers a different question: "where the inputs differ, do the networks separate the partners?" That is the question Line 252-254 says "most of what follows addresses". It should be its own subsection, placed right after R2 or right after R4.
- Repetition: lines 427-430 restate the identical-input argument of lines 218-221 and again in Methods 1681-1685.
- Detour: lines 420-425 on *const* in $C_4$ use a third readout ("position within a quarter of the arena") and a different network set. It interrupts the ceiling argument.

**R6, lines 485-579, "A folded code is an accurate map of one domain".**
- (a) Yes. Line 487 gives the reason well: chance decoding could mean a degraded code.
- (b) Yes, line 487-488. Best opener in Results.
- (c) No.
- Term drift: the title says "map of one domain"; the text says "map of the quotient" (491, 547), "a smaller space" (488). Domain and quotient are different objects (a set of representatives versus the set of orbits). Pick one for the reader.
- Detour: lines 562-572 report a disagreement between the geometry and the decoder and then state that no claim rests on it. This is honest, but it is long for a result that carries no claim.
- Buried result: lines 574-579 show that an invariant signal pulls partner states together even in $C_1$, where nothing folds. This is the same point as the single-cell warning (976-983) and the cortex argument (1222-1226). The three places should be one.

**R7, lines 581-661, "Prediction uses the head-direction signal; reconstructing the current view does not".**
- (a) Yes. The Introduction (80-83) named the objective as a variable.
- (b) Yes, line 583.
- (c) No. It ends with replay and "we draw no further conclusion".
- Contradiction inside the subsection: line 593-594 states "predicting the view after a movement does [require knowing which look-alike position]". Line 647-648 states "Next-view prediction can evidently be solved without knowing which partner the agent is at." The title follows the first claim. The data (transformer 0.492 under *full*) support the second.
- Detour: replay (653-661). The caption (623) says the panel "does not give a valid comparison across signals", and the text says "we draw no further conclusion". It should go to Supplementary. Its presence also produces an overclaim in Table bio2 (see section 5).

**R8, lines 663-704, "The fold survives a noisy head-direction signal and arises from a learned one".**
- (a) Yes, a robustness check.
- (b) Yes, lines 665-666.
- (c) Yes. Line 686-688 links to a head-direction system without its anchor, which leads to the lesion.
- Order problem: it is a robustness check of R4. Between "objective" (R7) and "lesion" (R9) it interrupts the flow.

**R9, lines 706-738, "Silencing the head-direction signal folds the map only where a symmetry exists".**
- (a) Yes.
- (b) Yes, lines 709-711. Good.
- (c) Partly. Line 738 points to the Discussion, not to the next subsection.
- Forward reference: line 737 cites a value readout result "(AUC 0.943; Section learnable)" before the reader has met value readouts. The value 0.943 does not appear in that section.

**R10, lines 767-870, "What a folded map lets a downstream learner learn".**
- (a) Yes. The Introduction raised the cost question at lines 57-60.
- (b) Yes, line 770.
- (c) No. It ends with the second navigation test, which is a negative qualifier.
- Overloaded: goal spread in arenas, TD in two rooms, interference, lesion effect on learning, closed-loop navigation, and a two-goal test. The navigation paragraph (859-870) is the longest sentence cluster in the paper and ends with a failed declared prediction (0.41 to the image). It needs its own short subsection or Supplementary.
- Detour: the lesion paragraph (850-857) repeats part of R9.

**R11, lines 872-947, "The spectrum of the code predicts how fast a readout learns".**
- (a) No. Nothing earlier tells a physiologist why learning speed from a spectrum matters. Line 875 asserts "These consequences have a common description" without saying what is gained.
- (b) Partly.
- (c) No.
- Repetition: line 880-881 repeats the variance-share numbers of lines 438-441.
- Detour: lines 935-947 (training dynamics) have nothing to do with the spectrum. The figure caption (889) promotes it to the title. Move to Supplementary or to its own short paragraph with its own question.
- Detour: lines 927-933 (TD fixed point) are needed only to explain the interference result of R10. They should sit with R10.

**R12, lines 949-1032, "Single-cell measures cannot establish a fold, and no cell type carries it".**
- (a) Partly. Line 262 promised this section for the measurement point. The mixed-selectivity part (952-974) is not predictable from the title.
- (b) No. Line 952 opens with a summary of the previous readout, and the question (is the transform result just "less information"?) arrives in the second sentence.
- (c) No.
- Order problem: the mixed-selectivity contrast (952-974) is the second half of the paper's central claim. It shows the one property that follows information, not transformation. It belongs right after R4, where the title's "not by how much it tells" is tested.
- Detour: lines 997-1010 (PV correlation, field counts, Fano factor, place-cell fractions, cross-seed agreement). Descriptive, "no null is claimed". Supplementary.

**R13, lines 1034-1048, "A prediction for the directional tuning of repeated fields".**
- (a) No. It appears without setup. The model half was already shown in Fig. "brain" panel b, cited first here at line 1041, eleven pages after panel a.
- (b) Yes.
- (c) n/a (last).
- The prediction has two halves (correlated across same-orientation alleys, not correlated across orthogonal alleys, lines 1039-1040). Only the first half is reported for the model.

### Discussion

**D0, lines 1052-1063.** Clear summary. Line 1059 "a pure speed signal separates almost none" has no supporting result in Results.

**D1, lines 1065-1107, "Field repetition and the arrangement of rooms".** Good. Line 1074 "The symmetry argument gives the reason" is stronger than the paper can support (see section 5). Line 1084-1088 claims the prediction requirement applies to compartments, but the horizon test was run only in the $C_2$ arena.

**D2, lines 1109-1162, "Head-direction lesions".** Strong section, but line 1118 is a single 900-character paragraph line holding six statistics. The Calton/Harland reconciliation (1149-1157) is a good idea. Lines 1158-1162 (Carpenter) assert a mechanism the model's own cue sweep argues against (section 5).

**D3, lines 1164-1244, "A head-direction signal unchanged by rotation exists in cortex, and the map does not read it".** The longest Discussion section. Its title states as fact what line 1203-1205 calls an assumption. It contains three topics: the existence of invariant cortical cells (1166-1188), which population the map reads (1190-1217), and why tuning cannot predict the map (1219-1244). The third topic repeats R6 (574-579) and R12 (976-983).

**D4, lines 1246-1310, "Relation to other models".** Line 1297 is one paragraph of 11 dense sentences: causal states, bisimulation, MDP homomorphism, model-irrelevance abstraction. A physiologist will not get through it. Move it to Methods or Supplementary and keep one sentence in the Discussion.

**D5, lines 1345-1476, "What the model reproduces".** Line 1347 "Most rows are reproduced" is false by count (section 5). "the departures are of three kinds" names only one kind.

**D6, lines 1478-1530, "Limitations".** Reads as a list of unrelated results with new numbers (slow units, context state, ring reset). New results in Limitations are hard to find and hard to check.

**D7, lines 1532-1583, "Predictions and outlook".** The four-cell experiment (1548-1571) is a strong, concrete proposal. It is one 24-line paragraph. Split it: design, predictions per cell, assumptions.

### Proposed order

1. Rooms: the animal result reproduced (R1, cut to the main numbers; move decoder calibration to Methods).
2. Why: the aliasing argument, the measure (disambiguation accuracy), and the input bound of Eq. 1 (R2 plus lines 443-460).
3. The matched pair: design and result (R3 + R4), with robustness (decoders, annulus, noise, learned signal from R8).
4. Information versus transformation: mixed selectivity follows bits, disambiguation follows transformation (lines 952-974, moved up).
5. The group ceilings in $C_4$ (R5, first part).
6. A folded code is a map of the quotient (R6).
7. What lets a network reach the bound: objective and learner (R7 without replay).
8. Silencing as a model of the lesion (R9).
9. What a folded map lets a downstream learner learn, with the spectrum and the TD fixed point folded in (R10 + R11; navigation and training dynamics to Supplementary).
10. What a recording can and cannot show: single-cell measures, no cell type, the directional prediction (R12 rest + R6 lines 574-579 + R13).

This order follows the title: first "which property", then "not information", then "what it costs".

---

## 3. Term inventory

"Std?" asks whether the term is standard in some field, and which. "Synonyms" lists the other words the paper uses for the same thing.

| Term | First use | Defined | Std? | Synonyms in the paper | Verdict |
|---|---|---|---|---|---|
| fold / folded | 32 (abstract, as "folded along its symmetry") | 74 | No (coined; the user's one allowed term) | "share one map" (181), "share a state" (216), "merge" (57), "give one state" (31), "aliased" (1293), "orbit is one point" (558). Homonyms: "cross-validation folds" (1648), "twofold/fourfold/onefold" (728, 1169-1176, 1237, 1574-1578), "Theorem (the fold)" (226). | Keep. Define it at 74 with Fig. 1d. Use it only for the network code. Replace "cross-validation folds" with "cross-validation splits". Keep "twofold" for layouts, but write "two-fold symmetric" or "$C_2$" to avoid the clash. Do not call the theorem "the fold". |
| perceptual aliasing | 74 | 74 (by citation) | Yes (reinforcement learning, POMDPs) | "aliased observations" (1293) | Keep. Good anchor for "fold". |
| orbit | 146 (Fig. 1 caption) | 223 | Yes (group theory) | "symmetry-related positions", "a position and its images" | Define at first use in Fig. 1 caption, or move the definition up to the Introduction. |
| partner | 105 | 224 | No (informal) | "image" (29, 31, 33, 268, 413, 796, 853, 864), "symmetry-related position" (70, 105, 309, 749), "counterpart" (no, see below), "look-alike positions" (594), "half-turn image", "rotated partner" (679), "mirrored" (430, 437, 601) | Merge. Use one word. "Partner" is fine if defined at first use (line 105). Drop "image" in the abstract or define it. Replace "mirrored" (wrong: a mirror is a reflection; the symmetry is a rotation) with "rotated". Drop "look-alike". |
| counterpart | 924 | none | n/a | used for "the matching component" (924), "model analogue" (1009), "a controlled analogue" (1545) | Three meanings for one word. Replace each with a plain word. |
| fundamental domain / domain | 142 (caption) | 489 | Yes (geometry, group actions) | "half of the arena" (1655, 1717), "quarter of the arena" (422), "one copy of the arena" (110), "room" in the room experiments | Define at first use. Keep "fundamental domain" once, then "domain". Do not use "copy" or "half". |
| quotient $X/G$ | 131 | 146-148 (caption), 491 (text) | Yes (math) | "smaller space" (488), "map of one domain" (485 title), "map of the quotient" | Define once in text before use (131 uses it undefined). Section title at 485 should match: "map of the quotient" or "map of one domain", not both. |
| coset | 412 (caption) | none | Yes (group theory), but wrong here | none | Replace. The code names the orbit, not the coset. Write "can say which orbit, but not which position in the orbit". |
| $G$, $\lvert G\rvert$, $R^2$ (rotation) | 146, 257 | 223, 257 | Yes | "$R^2$" also means coefficient of determination (166, 495, 683) | Clash. $R^2$ is both the half-turn and the decoding fit, often in the same paragraph (494-498). Rename the rotation (for example $r_{180}$ or $g$). |
| equivariant / invariant / measurable w.r.t. belief / acts freely | 227-228 | none in text | Yes (math), except "policy measurable with respect to the agent's belief" (non-standard phrase) | "unchanged by", "reads the same", "leaves it unchanged" | For the main text, use "unchanged by" consistently. Keep formal terms in the theorem only, defined in a footnote or Methods. |
| disambiguation accuracy | 260 | 260 | No (paper says no standard name exists) | "decoding accuracy" (30), "accuracy" (passim), "half-turn accuracy" (434), "four-way accuracy" (385), "partners decoded at" (681), "the room decodes", "room discrimination" (AUC, 787) | Keep, defined at 260. Use "decoding accuracy" in the abstract consistent with it, or use "disambiguation accuracy" there. Keep "room discrimination" only for the TD AUC, and say so. |
| decoders (several) | 173, 188, 258, 966, 1671 | Methods 1640-1672 | Partly | "nearest-neighbour classifier", "generalising decoder", "decoder that holds out orbits but not trajectories", "orbit-held-out decoder", "original scheme", "leak-free scheme", "decoder tested only on paths it never saw" | Merge to two named decoders, defined once in Results (for example "orbit-held-out" and "path-held-out"), and label every number with one of the two. Today the reader cannot tell which decoder produced 0.986 (724), 0.862 (725), 0.971 (681), 0.552/0.955 (966). |
| map / code / representation / population state / hidden state / state | 23, 31, 170, 1052 | none | Yes, all | "state" also means agent state $(x,h)$ (443, 454, 589 "1296 states") | Homonym: "state" for hidden state and for (position, heading). Use "hidden state" for the network and "position-heading pair" or "agent state" for $(x,h)$. Use "code" for the population of hidden states and "map" only when its spatial content is at issue. |
| repetition (score) | 163-164 | 164 (Methods 1802 adds "100 most variable units") | Yes (Spiers, Grieves: "place field repetition") | Same word also used for a different measure at 986: "correlation of a rate map with its own 180° rotation", which Fig. caption 1015 calls "Rate-map $C_2$ symmetry index" and line 978 calls "rotational autocorrelation". | Two measures share one name, and one measure has three names. Keep "repetition score" for the between-room measure. Call the within-arena measure one name ("rotational symmetry index") everywhere. State the 100-unit selection at line 164. |
| value carried / spread / leak / transfer | 112 | 797 (Methods 1731) | "Generalization of value" is the standard concept | "carried in full" (112), "spreads" (794, 804), "reaches" (798), "leak" (table label, 813), "goal transfer" (1727), "spread into domain k" (1730) | Merge. Pick one ("value transfer" or "spread") and use it in the table, text and Methods. |
| variance share (partner-difference variance) | 438 | 438-439; Methods 1764 | No name; concept is standard (variance outside the $G$-invariant subspace) | "share of the code's variance across positions that differs between half-turn partners" (438), "share of variance that differs between the rooms" (899), "differing variance" (942), "no variance in the directions that differ" (880) | Define once with a short operational name and reuse it. |
| orbit variance | 719 | 719 ("measures whether the map of the quotient is still present") | No | "variance of the code across orbits" (719), "orbit variance" (751), and in Discussion "the loss of information" (727, 1146) | Not information. Do not call it "information" (727, 1146). Define in Methods; Methods has no definition. |
| $P^*$ | 1768 (Methods only) | 1768 | No | "training positions needed", "positions it needs", "reaches a relative error of 0.1 from N positions" | Fine as Methods-only. Main text uses words; keep it that way. |
| input-equivalent, $\sim$ | 444 | 444 | No (but "observationally equivalent" is standard in POMDP work) | "observationally identical" (236), "inputs coincide" (31), "exactly bisimilar" (1297) | Merge. Use "observationally identical" or "input-equivalent", not both. |
| distinguishable fraction | 453 ("fraction of partner pairs that the inputs distinguish"), 473 (table) | 453 | No | "distinguishable" (table), "distinguishable fraction" (1297) | Keep; name it once at 453. |
| mixed selectivity / nonlinear mixed selectivity | 956 | 954-956 | Yes (Rigotti et al. 2013, not cited) | "nonlinear mixing" (993), "mixing" (961), "more mixed" (972), "conjunction" (955) | Keep "nonlinear mixed selectivity" and cite the source of the term. |
| full / parity / axis / const | 96-99 | 96-99, Table 1 | No (coined labels) | "invariant signals", "one-bit signals", "the matched pair" | "parity" misleads: with the order E,S,W,N, heading parity (even/odd index) is {E,W} vs {S,N}, which is *axis*. The *parity* signal is a half-plane split (SE half vs NW half). Rename it (for example "half-plane" or "semicircle"). "axis" matches "axial/bidirectional" tuning in HD work; keep. |
| matched pair / matched contrast | 353 (caption), 361 | none | No | "the matched pair" (361), "the matched contrast" (353, 1260, 1283), "the central contrast" (1605), "the one-bit signals" (669) | Merge to one phrase, defined at 269. |
| $C_1$, $C_2$, $C_4$ vs s1, s2, s4 | 93 | 93 | Yes (cyclic groups) | "s1 ($C_1$, no symmetry)" in Tables 2, 3, 4 (333, 339, 475), "s4 arena" (392) | Drop s1/s2/s4. |
| horizon $k$ | 139 (caption: "predicts the observation $k$ steps ahead") | 585 | Yes (prediction horizon) | "rollout length" (587), "rollout horizon" (1588), "five-step rollout" (648) | Conflicting definitions: 139 says one observation $k$ steps ahead; 587 and 1588 call $k$ the rollout length (predicting steps 1 to $k$). State one definition. |
| silencing vs lesion vs ablation | 34 ("silencing"), 25 ("lesions") | 713 | "Lesion" is standard for animals | "the model's lesion" (1138), "model lesion" (1145), "full lesion" (761), "the lesion" (742, 855), "ablated" (715, 745), "dose" (760) | Use "silencing" for the model and "lesion" for animals, everywhere. Define "dose" or replace with "fraction of steps silenced". |
| self-motion / movement / action signals | 68 | 271 | Yes | "movement signals" (69), "encoded actions" (230), "five-dimensional movement vector" (271), "SpeedHD vector" (137), "action vector" (1616), "heading block" (273), "action code" (1300) | Merge. "SpeedHD" is never defined. |
| rooms / compartments / boxes; translated / parallel / side by side; rotated / radial / at 60° | 23, 41-44 | 43-44 | Yes (Grieves) | all of these | Map model terms to animal terms once (for example "translated (parallel in Grieves 2016)") and then hold one word per side. |
| original / main / replicate sweep | 176, 423, 1634, 1668 | 1633-1638, 1667-1669 | No | "replicate set of networks" (176, 191, 734, 1816), "original sweep" (423), "main sweep" (1668), "replicate cue-sweep networks" (1743) | At least four network sets. Define them in one table and tag each result. |
| repetition vs place-field repetition | 25 | 164 | Yes | see "repetition (score)" | as above |
| Kruskal stress, geodesic distances | 524, 527 | none (527 names it) | Yes (MDS) | "fit", "stress at the best scale" | Methods has no paragraph for the geometry analysis. "geodesic" on which graph? Define. |
| sham group | 535 | 535 | No | "sham order-2 group" (554) | Fine. |
| isotypic odd power, RA | 978 | Methods 1722-1724 | Yes in math (isotypic decomposition), not in neuroscience | "rotational autocorrelation" (978) | Define in text or drop from the main text. |
| $m_1$, $m_2$ | 1228 | none | No | none | Undefined symbols. Define or remove. |
| bidirectional / tetradirectional / multidirectional | 1169 | 1169-1170 | Yes (Jacob 2017, Zhang 2022) | "within-compartment bidirectional" (100) | Keep. |
| kernel, eigenmode, spectrum | 34, 876, 878 | 876 | Yes (ML theory) | "spectrum of the code", "eigenvalue spectrum" | Keep; define "kernel" in plain words at 876 (it is). Abstract (34) uses it with no definition. |
| causal states, bisimilar, model-irrelevance, MDP homomorphism | 1297 | 1297 (causal states only) | Yes (computational mechanics, RL) | "coarsest partition" | Too many for one paragraph. Keep one (causal states) in Discussion, move the rest. |
| directional index | 209 | Methods 1863 | Partly | "DI" | Fine. |
| anchoring | 1557 | 1557-1559 (by example) | Yes (HD and place literature) | "commit to one orientation" (1511), "re-anchored" (1497), "landmark anchor" (688) | Keep. |
| criterion | 786 | 835 (AUC 0.8) | Yes | none | Fine. |
| d′ | 1461 | Methods 1847 | Yes (signal detection) | "single-view discriminability" | Line 1461 says the cue is "set through Eq. 1". Eq. 1 is the accuracy bound, not $d'$. Fix the reference. |
| ODI | 1596 | 1596 | No | none | Methods only; fine. |
| "architecture-robustness over horizon-limitation" | 1526 | none | No | none | Undefined jargon. Replace with plain words. |

---

## 4. The 30 hardest sentences, with plainer rewrites

Each rewrite keeps every number, hedge, citation and claim strength.

1. **11-12 (title).** Problem: "transforms" and "how much it tells" are opaque before reading. Rewrite: "A learned spatial map separates symmetric places when the head-direction signal differs between them, not when it carries more heading information."
2. **31-32.** Problem: long; two claims joined by "and". Rewrite: "The networks gave one state to exactly the positions whose inputs coincide. The map behaved as if the arena were folded along its symmetry. This fold set what could be learned from the map."
3. **67-70.** Problem: nested conditional with an apposition inside the subject. Rewrite: "The same reasoning is exact for a network that predicts its next view from its current view and its own movement, in an arena whose whole layout has a symmetry. Suppose the symmetry leaves the views and the movement signals unchanged. Take a trajectory that starts at one position, and the rotated copy of that trajectory that starts at the symmetry-related position. The two feed the network identical inputs at every step."
4. **72-74.** Problem: second condition is added after the conclusion seems complete. Rewrite: "Suppose also that the agent is as likely to start at one position as at the other, and moves in the same way from both. Then nothing that reads the network's state can tell the two positions apart."
5. **80-83.** Problem: one sentence with a colon, a subordinate example and a citation-backed claim about a different topic. Rewrite: "Its objective may not require it. The next view can often be predicted from the agent's turns and its recent views, without knowing which of two symmetric positions it occupies. In the predictive networks we build on, whether a spatial map forms at all depends on the training objective and on the movement signals supplied \citep{levenstein2024}."
6. **120-123.** Problem: two clauses after a colon, the second inverted ("show ... only as"). Rewrite: "The networks fold translated rooms more completely than rats do. Apart from a brief memory of the last room entered, they hold no trace of which room they are in. They show the rate differences between repeated fields that \citet{spiers2015} report only as a weak, direct effect of a cue."
7. **116-118.** Problem: key practical point buried after a colon. Rewrite: "One consequence concerns measurement. Under a head-direction signal that a rotation leaves unchanged, single-cell scores of field symmetry are high even in an arena with no symmetry. So these scores cannot by themselves show that a map gives two places one code."
8. **192-194.** Problem: three reference codes and a reversed claim in one sentence. Rewrite: "With whole paths held out, the room decodes at 0.238. A code with no room information reads 0.228 under the same analysis, and a code that carries only path identity reads 0.244. Holding out paths therefore moves this analysis below chance even without room information (Methods)."
9. **226-231 (theorem).** Problem: jargon before definition ("acts freely", "equivariant", "measurable with respect to the agent's belief"). Rewrite in the main text: "Suppose a finite group $G$ of rotations maps the arena onto itself with no fixed cell. Suppose the start position is equally likely at every member of an orbit, the views at related positions are identical, the policy is the same everywhere, and the head-direction signal $\phi$ is unchanged by $G$. Then the network's state cannot depend on which member of the orbit the agent occupies, and any decoder of that member is right with probability at most $1/|G|$." Keep the formal statement in Methods.
10. **244-247.** Problem: abstract counterfactual with "information the agent's belief does not hold". Rewrite: "The hypothesis would fail for a policy that behaved differently in the two rooms, for example one that explored one room more thoroughly than its rotated copy. Such a policy would write room identity into the action stream."
11. **266-268.** Problem: long conditional pair with ellipsis of the verb. Rewrite: "If what separates symmetric positions is the amount of heading information, any reduced head-direction signal should weaken the separation. If it is how the signal transforms, a signal that reads the same at a position and at its partner should fold them together. A signal with the same information that reads differently should not."
12. **412 (caption).** Problem: wrong term ("coset") and "orbit element" jargon. Rewrite: "A code that folds every orbit of $G$ can say which orbit the agent is in, but not which position within the orbit, so a $|G|$-way decoder is bounded by $1/|G|$."
13. **420-425.** Problem: "decoded against the half-turn alone", a third readout and two network sets in two sentences. Rewrite: "The \textit{const} code in the $C_4$ arena shows why the group matters when a code is read out. A half-turn decoder finds no spatial information in it. Yet a decoder of position within one quarter of the arena reads $R^2 = +0.646$ (minimum $+0.535$ across the \textit{const} networks of the original sweep). Its four-way accuracy sits on the $C_4$ floor ($0.248$ in the replicate sweep, Table~3). A code folded by a larger group than the readout assumes is easily mistaken for a code that has stopped representing space." (See section 5 on "four".)
14. **434-438.** Problem: one sentence holds two test results, a caveat about the test, and a calibration range. Rewrite: "In the $C_4$ arena the half-turn accuracy reads $0.505$ under \textit{axis} and $0.506$ under \textit{const} (Table~2). A one-sample test puts both above $0.5$ ($p = 0.047$ and $0.035$, $n = 8$). That test does not account for the trajectory sample, which all networks share. On codes whose rotated states are identical, the decoder reads between $0.477$ and $0.507$, depending on that sample (Methods)."
15. **438-441.** Problem: abstract noun chain "share of the code's variance across positions that differs between half-turn partners". Rewrite: "A measure that needs no decoder gives the same picture. Split the variance of the code across positions into a part that is the same at half-turn partners and a part that differs. The part that differs is $0.0001$ of the total under \textit{axis} and $0.0002$ under \textit{const} in the $C_2$ arena, against $0.384$ under \textit{full} and $0.255$ under \textit{parity} ($n = 10$ each; Fig. spectrum a; Methods)."
16. **494-496.** Problem: formula before the definition of its terms, and an unexplained threshold. Rewrite: "Two linear decoders measure this: one for position in the whole arena ($R^2_{\text{raw}}$) and one for position within a domain ($R^2_{\text{domain}}$). For $104$ of the $112$ networks, the better of the two is at least $0.81$."
17. **532-535.** Problem: the reason precedes a hypothetical code that the reader must construct. Rewrite: "One artefact had to be excluded. The quotient metric is never larger than the arena metric, so any group shortens long distances. A code whose neural distances simply stop growing at long range would then fit a quotient metric better, for a reason unrelated to symmetry."
18. **568-572.** Problem: long justification, parenthetical inequality, then two disclaimers. Rewrite: "We trust the decoder here. A larger group can always fit a compressed code better, because $d_{X/G} \le d_X$ for every pair. This biases the stress comparison toward the larger group in exactly this nested case. We flag the disagreement and do not resolve it. No claim in this paper rests on the geometry measure where it and the decoder differ."
19. **574.** Problem: "the two conditions of the theorem" is an unclear referent. Rewrite: "The geometry also separates the two conditions of the theorem, an unchanged head-direction signal and symmetric views, which the decoder cannot."
20. **587 (Levenstein comparison).** Problem: a 60-word sentence with a semicolon that changes topic twice. Rewrite: "\citet{levenstein2024} also varied the horizon, in networks that predict masked observations. They found an attractor map only when at least two steps were predicted with speed and head-direction inputs. Our horizon is the rollout length of a different variant of the architecture, and our readout is disambiguation accuracy, not the formation of a map."
21. **589-591.** Problem: three numbers, a reference level that is never given, and a spread in one sentence. Rewrite: "At $k=0$ the inputs under \textit{full} still distinguish $1228$ of the $1296$ position-heading pairs. Yet the four signals give accuracies within about $0.005$ of one another. The spread across signals is $0.0052$ at $k=0$, against $0.427$ at $k=5$." (Remove or support "at the level expected from the views alone"; see section 5.)
22. **656-660.** Problem: "Replay is extensive only under full" followed by "The fold is not what limits it" with an unclear "it". Rewrite: "Offline trajectories cover much of the domain only under \textit{full}. Within a domain, an offline trajectory covers $0.84$ of what a waking path covers, against $0.25$ under \textit{parity}, $0.30$ under \textit{axis} and $0.19$ under \textit{const} ($n = 10$ networks each). The fold does not limit this coverage: in both decoders we used, the folded \textit{axis} code covers no less than the \textit{parity} code."
23. **686-688.** Problem: claim plus an unmarked analogy to biology in one sentence. Rewrite: "The fold is therefore not a product of the hand-built signals. It appears whenever the self-motion signal has no reference that the symmetry of the arena would change. We suggest that this is the situation of a head-direction system that has lost its landmark anchor."
24. **719-720.** Problem: a defining relative clause inside the subject. Rewrite: "The variance of the code across orbits measures whether the map of the quotient is still present. It falls by about a third in every arena: $-37.6\%$ in $C_1$, $-30.9\%$ in $C_2$, $-38.1\%$ in $C_4$."
25. **841-842.** Problem: "written onto the state that room A shares" is a hidden metaphor. Rewrite: "Under translation, the two rooms share states. Value learned from experience in room B is therefore also assigned to room A, and it degrades room A's own map of value."
26. **864-866.** Problem: a 55-word sentence plus a design caveat placed after the result. Rewrite: "Starting positions were drawn in symmetric sets. A folded agent therefore splits equally between the goal and its image ($0.476$ each) by construction. The test measures how often the agent reaches one of them, and where it goes when it errs." Put this before the results at line 862.
27. **904-908.** Problem: "closer ... than the curve predicted from each of 20 shuffles ... in 591" is an inverted count. Rewrite: "We made $592$ predictions on trained networks (four arenas; a goal that is the same in every domain and a goal confined to one domain). In $591$ of them, the predicted curve is closer to the measured one than the curves from all $20$ shuffles of the eigenvalues. The mean absolute $\log_{10}$ error is $0.143$, against $1.597$ for the best shuffle, with the goal that is the same in every domain, and $0.059$ against $0.427$ with the goal confined to one domain."
28. **971-974.** Problem: "easy to get backwards" then three clauses with "the fold is not the cause" between two claims. Rewrite: "This matters when recorded data are read. A folded code is more mixed than a code that separates partners, but the fold is not the cause. The two go together because a signal that fails to distinguish partners usually also carries less heading information. The missing information is what forces the mixing." (See section 5 on whether this causal claim is tested.)
29. **1229-1230.** Problem: ellipsis; the second clause has no verb. Rewrite: "A fully folded map can come with no directional tuning. A map that separates every position can come with strongly bidirectional tuning."
30. **1297 (first half).** Problem: eleven dense sentences, five formal concepts. Rewrite of the core claim: "The successor representation is predictive, but its states are given, not inferred from aliased views. Whether two symmetric compartments are one state or two is therefore an assumption of that model, not a result. Our result supplies the answer: under the conditions of the Theorem, positions that a symmetry relates are indistinguishable to the agent, so the agent's belief evolves on $X/G$ \citep[Lemma~1]{nguyen2023equivariant}." Move the homomorphism, causal-state and bisimulation material to Methods or Supplementary.

Five more that nearly made the list: 1118 (six statistics in one sentence), 1213-1217 (three nested qualifications), 1306-1310 (four claims joined by semicolons), 1525-1526 ("architecture-robustness over horizon-limitation"), 1536-1538 ("bounded by the symmetry of the agent's interaction with the world, that is, ...").

---

## 5. Risks to good scientific practice

Ordered by severity.

### Contradictions inside the paper

1. **Prediction "requires" partner identity versus prediction "can be solved without" it.** Line 593-594: "predicting the view after a movement does [require knowing which look-alike position]". Line 647-648: "Next-view prediction can evidently be solved without knowing which partner the agent is at." The transformer (0.492 under *full*, lower validation loss than GRU and LSTM, line 646) supports the second. Line 80-81 of the Introduction also supports the second. The subsection title (581) and line 594 overclaim.
2. **Mixed selectivity "ignores" invariance, but 40% of its range is the invariance contrast.** Lines 965-971 compare an accuracy difference (0.40) with a mixed-selectivity difference (0.04) on two different scales. On its own scale, mixed selectivity runs from 0.235 (*full*) to 0.333 (*const*), a range of 0.098. The *axis*-*parity* gap at equal bits is 0.331 - 0.292 = 0.039, or about 0.40 of that range. "Mixed selectivity does the reverse" and "ignores" are not supported. There is also no $n$, no test and no named source CSV in lines 956-969.
3. **"Most rows are reproduced" (line 1347).** Count of verdicts in Tables bio and bio2 (lines 1367-1445): 13 rows. "Reproduced" 4, "reproduced in direction" 1, "consistent" 1, "partly" 1, "tested, not found" 1, "not reproduced" 1, "mismatch" 2, "absent" 2. Five of 13 is not most. The same line says "the departures are of three kinds" and then describes one.
4. **Boundary-vector row of Table models (line 1328-1329).** The table says a boundary-vector model "predicts repetition in both" arrangements. The text (1256-1259) says BVCs are tuned to walls at allocentric bearings and need a head-direction signal. In rotated rooms, allocentric bearings of the walls differ, so the text's own logic predicts separation under rotation. The table and the text disagree.
5. **Carpenter grid transition (1158-1162) versus the model's cue sweep (1464-1469).** The Discussion says the folded code "separates once the animal acquires any cue ... that distinguishes the compartments". The model's own test shows that networks trained with a cue and tested without it decode at chance (0.504), and that field repetition stays at ceiling (0.997) across the cue sweep. The model argues against the mechanism the Discussion proposes. "We did not model this transition" (1162) is accurate but does not disclose the contrary evidence.
6. **Calton field count (1157).** "Our networks show both outcomes (Fig. lesion d)." Table bio (1383-1386) says the sign of the field-count change differs from Calton (ours falls 11.3%, theirs rises, n.s.). The Discussion sentence hides the mismatch the table reports.
7. **Lesion "abolishes" the signal versus partial lesions (1116-1118).** The same sentence block says lesions "abolish the head-direction signal and do not merely degrade it", then that they destroyed "62.7-100%" of cells, with larger lesions giving more repetition. A dose-dependent effect over partial lesions is not "abolish".
8. **Replay overclaim in Table bio2 (1415-1420).** Verdict "reproduced" for "head direction plus recurrence plus prediction are needed for offline replay". Results (660-661) say "we draw no further conclusion from replay", and the caption (623) says the panel "does not give a valid comparison across signals". The table states a conclusion the Results disown.
9. **"The corridor is excluded for the reason given in Limitations" (197)** points to the wrong section. Limitations 1522 says a temporal analysis "rules out corridor memory as the alternative". Methods 1840-1844 says the corridor is "a real, small, and transient confound specific to the translation arrangement". "Rules out" is stronger than Methods.
10. **"Four const networks of the original sweep" (423).** Methods (1634) gives the original sweep as $n = 8$ in $C_4$. Line 497-498 also uses eight *const*/$C_4$ networks. "Four" matches the lesion subset (n = 4 in $C_4$), not the original sweep. I cannot trace which set produced $R^2 = +0.646$.
11. **AUC 0.943 (737)** is cited to Section learnable. That section reports the within-room control after full silencing as 0.906 (rotation) and 0.939 (translation) (line 856). 0.943 does not appear there. It may come from the $n = 6$ cue-sweep replicate (1742-1744), but the text does not say so.
12. **"within 0.005 of one another" versus "spread 0.0052" (590-591).** The second number exceeds the first.
13. **Statistics paragraph (1880).** "All contrasts are two-sided exact Mann-Whitney U tests." The paper also uses Wilcoxon (174), one-sample $t$ (385, 432), $F$ (721), unnamed $t$ (725), Spearman (1463), Pearson (1609). The statement is false as written.
14. **Horizon $k$ has two definitions** (139: predicts the observation $k$ steps ahead; 587, 1588: rollout length).

### Mechanisms asserted without a test

15. **Mixed selectivity mechanism (961-962, 973-974).** "A network that is not given its heading has to recover it from the conjunction of where it is and what it sees, and that mixes the two variables." "The missing information is what forces the mixing." No test is reported that could have come back "not because of missing information" (for example, heading decodability from the hidden state versus mixed selectivity across networks).
16. **Learned heading (676-678).** "so that it had to integrate its own heading". The paper does not report that heading is decodable from the hidden state of these networks. The fold result follows from input invariance and does not need integration.
17. **"which is the situation of a head-direction system that has lost its landmark anchor" (687-688).** A biological analogy stated as a result.
18. **TEM "folds it as ours is folded" (1300-1301).** Asserted for another model without a run. Table models (1335) marks it "consistent".
19. **"The symmetry argument gives the reason" (1074)** and **"The network must fold the first" (1076).** For rooms joined by a corridor the theorem does not hold exactly (74-76, 1517-1522). "Must" applies only to the symmetric arenas. For compartments, the model "does fold", it is not proved that it "must".
20. **Discussion section title (1164)** "the map does not read it". Line 1203-1205 says the survival of the invariant cells through the lesion "is an assumption of this argument, not a measurement". The title states the conclusion as fact.
21. **"No multidirectional tuning curve in cortex licenses an inference about the hippocampal map" (1230-1231).** A general claim about cortex and hippocampus from a model with four headings and an additive input. Scope it to the model.
22. **Training-dynamics caption (889) "training passes through a folded stage".** The text (943-946) says room decoding rises at every checkpoint (0.643, 0.717, 0.779, 0.993), so the information that separates rooms never decreases. The text also says "we did not test this reading". The caption is stronger than the text.

### Numbers without n, test, or definition

23. "about 480 of the 500 units carry a place field (a median of about two fields per unit)" (317). No network count, no place-field criterion in text.
24. Fig. brain b and line 1041: $r = 0.62$ in the model with no $n$ (pairs, cells, networks) and no null.
25. Line 509: "$0.457 \pm 0.004$". The $\pm$ is not defined (CI, s.e.m. or s.d.).
26. Line 537: "the codes that separate partners prefer neither". No number.
27. Line 721: "$F = 10.78$, $p = 0.002$". Test and degrees of freedom not named. Line 725: "$t = 70.2$, $p = 3\times10^{-19}$". Which groups, which $t$-test, which df? With $n = 6, 6, 4$ networks, a $p$ of $10^{-19}$ needs explanation (pooled over units or steps?).
28. Lines 956-969: mixed-selectivity values, "91% to 97%", "$+0.085$ against $+0.096$", "88%". No $n$, no test.
29. Lines 1003-1008: Fano factor 0.65 "non-Poisson" with no test; "76-96%" place cells and "about 30%" border-modulated with no criteria in text.
30. Line 1262: "$r = 0.482$ against $0.449$". What is correlated with what is not stated.
31. Line 1609: Pearson $r = -0.37$, $p = 0.76$ over $n = 3$ arenas. A correlation over three points supports no conclusion. Remove the test and keep the three values.
32. Line 904: "four arenas" for the 592 fits. Which four? 592 fits divided by two goals is 296. I cannot reconstruct 296 from the stated network sets.
33. Line 1228: $m_1 = 0.011$, $m_2 = 0.009$. Undefined.

### Decoder leakage not disclosed in the Results

34. Methods 1659-1661 shows that the orbit-held-out decoder reads **0.771 and 0.871 on codes with no position information** (a trajectory label and a drifting random vector). The Results tell the reader only that this decoder reads 0.55-0.58 on identical codes (tab:horizon caption, 600-602). Many main-text values come from this decoder: the horizon table, the noise test (670-673), the learned signal in $C_1$ (0.971, 681), the lesion test (0.986, 0.862, 724-725, decoder not named), mixed-selectivity contrast (0.552 vs 0.955, 966), and the cortex argument (0.971 vs 0.552, 1225). High values under this decoder can include trajectory identity. The lesion result in $C_1$ ("holds at 0.862") is the most exposed: silencing heading does not remove a trajectory fingerprint. State the decoder for every number and give its trajectory-only ceiling in the Results.

### Hedges dropped or baselines missing

35. **Introduction 109:** "a transformer trained on the same views predicts them at least as well". The comparison (646-647) is only to the GRU and LSTM, which "had not fully converged". There is no comparison with the main networks.
36. **Introduction 112:** "A goal learned at one position is carried in full to the positions folded onto it and to no others." Under *parity* in $C_4$, 0.209 of the goal reaches one quarter-turn domain (805-806, Table leak). "To no others" is false for that cell.
37. **Introduction 113:** "what it learns in one room erodes what it learned in the other". The measured fall is 0.023 AUC on average (843), and at the TD fixed point within-room AUC is 0.996 against 0.997 (931-932). The Introduction gives no size.
38. **Line 590:** "at the level expected from the views alone". No expected level is computed. Under this decoder, identical codes read 0.550-0.584 (600-601), and the inputs at $k=0$ distinguish most partners (1228 of 1296). Neither gives 0.54.
39. **Lines 804 and 1042:** "as we declared before the measurement" and "made before any comparison with animal data". No pre-registration or timestamped record is cited. Cite the commit or file, or drop the claim.
40. **Line 1268:** the MEC/parasubiculum null ($p = 0.62$) "carries this point". At line 1185-1186 the paper itself calls it "a failure to reject, on a test with no reported power". The hedge is dropped two paragraphs later.
41. **Line 1116-1126, Harland:** "The prediction, its null half included, is what the data show, with no parameter fitted." The model was built after the Harland data were published. Call it "agrees with", not "prediction".
42. **Line 1087-1088:** the prediction requirement ("among the objectives tested here, it requires prediction") is applied to compartments, but the horizon test ran only in the $C_2$ arena. Table models (1337-1338) says the autoencoder was "not run on the compartment mazes".
43. **Line 730-733:** "reproduces the interaction" with repetition under rotation rising from $-0.198$ to $-0.025$ at 0.6 silencing. Both values are near zero. The full-silencing result (0.958, 735) supports the claim; the partial one does not. Also note three different intact rotation repetition values across network sets: $-0.080$ (165), $-0.198$ (732), $-0.137$ (735).
44. **Line 862-864:** navigation baseline of 0.50 for an untrained network is not explained (random actions give 0.025, line 1757). *parity* reaches the goal in 0.604 of trials although its decoder accuracy is 0.952; where it goes in the remaining 0.395 is not reported.
45. **Line 1039-1041:** the directional prediction has two halves. The "not across orthogonal alleys" half is not reported for the model. A test that reports only the confirming half cannot fail.
46. **Line 495:** the threshold 0.81 for "keeps position" has no stated origin.
47. **Line 1009:** Derdikman 2009 hairpin repetition is attributed to the same mechanism ("counterpart in the model"). The table (1376-1379) says it was not tested. Use "consistent with".
48. **Line 1234:** "entorhinal grid maps a synapse away" is an anatomical claim with no citation.

### Provenance

49. Lines 1168-1188, 1118, 1149 and 1149-1151 quote many numbers and phrases from Zhang 2022, Lachance 2024, Harland 2017 and Calton 2003. I did not verify them. Per the user's rules each needs a provenance file entry with a link. I did not find a reference to such a file in the manuscript.
50. File names appear in the main text (1260 `bvc_tuning.csv`, 1499 `orphan_metrics.csv`). This is not wrong, but it is inconsistent with the rest of Results and Discussion, which point to Methods.

---

## 6. The ten changes that would most improve readability and story

1. **Reorder Results to follow the title** (whole of 152-1048). Use the order in section 2: rooms, argument and bound, matched pair with robustness, information versus transformation (move 952-974 up), ceilings, quotient, objective and learner, silencing, learning consequences, measurement. This one change fixes most of the "result before question" and "no setup" problems.
2. **Fix the internal contradiction about prediction** (581 title, 593-594, 647-648, 80-83, 108-110, 1087-1088). Say once: prediction makes the head-direction signal useful to recurrent networks; next-view prediction does not force any learner to separate partners (the transformer does not).
3. **Name two decoders, define both in Results, label every number, and give the trajectory-only ceiling** (173-194, 258-262, 600-602, 670-673, 681-682, 724-725, 966, 1225; Methods 1640-1690). Today the reader cannot judge any orbit-held-out value, and the lesion $C_1$ value is exposed.
4. **Rename *parity*** (96-99, Table 1 at 290-292, Fig. setup caption 301-307, Methods 1618, and every use). With the order E,S,W,N, "parity" describes the *axis* signal. Add one worked example (east to west under a half-turn) at line 98.
5. **Collapse synonym rotation for the core objects** (see section 3): one word for partner (drop image, mirrored, look-alike, counterpart); one for quotient versus domain (485 title vs 491); one phrase for the matched pair; one for value transfer; one name per measure for "repetition" versus "rotational symmetry index" (164, 978, 986, 1015); "silencing" only for the model. Rename the half-turn so it is not $R^2$.
6. **Cut detours to Supplementary**: decoder calibration in R1 (173-197), replay (653-661), navigation two-goal test (859-870), training dynamics (935-947), descriptive single-unit statistics (997-1010), the formal theory paragraph (1297), and new results inside Limitations (1503-1515). Keep one sentence of each in the main text where needed.
7. **Correct the claims listed in section 5, items 1-14**: "most rows reproduced" (1347), the BVC table row (1328-1329), Carpenter (1158-1162), Calton "both outcomes" (1157), replay "reproduced" (1415-1420), "abolish" (1116-1118), "rules out" (1522), "four const networks" (423), AUC 0.943 (737), statistics paragraph (1880), mixed selectivity "ignores" (965-971), Introduction "to no others" (112) and "at least as well" (109).
8. **Make the Introduction carry the reader to the arena** (62-110). Add the reason for moving from two rooms to one symmetric arena before line 67. Cite Fig. 1b at 93 and Fig. 1d at 74. List the three conditions of the argument at 69-73. Move "orbit" and "partner" definitions from 222-224 to the Introduction.
9. **Rewrite the title and abstract in plain words** (11-12, 28-36). Replace "transforms" and "how much it tells" in the title. Define "image" or replace it with "the position opposite it after a half-turn". Put the measurement warning (116-118) into the abstract, because it is the result a recording lab can use. Say in one clause what the spectrum result means for a downstream area.
10. **Give every subsection a question as its first sentence and a bridge as its last** (154, 323-325, 379-381, 872-875, 952-954, 1036, and the closing lines 196-197, 321, 377, 460, 579, 661, 738, 870, 947, 1010). The Discussion subsections need the same: D3 (1164) should open with its question ("Does the map read a head-direction signal that the symmetry leaves unchanged?") and its title should not state the answer as fact.
