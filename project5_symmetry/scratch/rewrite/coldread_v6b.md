# Cold read of main_best.tex (v6), reader: hippocampal place-cell and head-direction physiologist

Scope: I read the title, abstract, Introduction, all Results, and all Discussion front to back. I skimmed Methods (lines 1519-1877). I looked at the PDF figures 1, 3, 4 and 11. All line numbers refer to `Report/elife/main_best.tex`. I did not edit any manuscript file. I did not open earlier audit files, so this read is independent of them.

## Verdict in five lines

- The core result is clear and good. Lines 67-86 (the two-room thought experiment) and 375-384 (the matched pair) meet the standard. Leave them alone.
- The paper has one technical error that changes a claim. Eq. 1 (lines 597-611) is a bound for a decoder of the current input, not for a recurrent network. Section 5, item S1 gives the details.
- The central property has at least seven names. The reader has to work out that "how the signal changes", "the transformation", "dependence on orientation" and "invariance" are one thing.
- Results switch between two decoders, and one of them leaks path identity. A reader cannot hold the floors (0.50, 0.55 to 0.58, 0.477 to 0.507) in mind. This is the largest single cause of re-reading.
- The Discussion (lines 1011-1517, about 500 lines) is more than half the length of Results (lines 149-1010, about 860 lines). It contains new experiments, repeated hedges, and three long tables. This is where a reader stops.

---

## 1. Where the story loses or bores the reader

### 1a. Stop points, in reading order

| Lines | What happens to the reader | Why |
|---|---|---|
| 11-12 | Re-reads the title | 26 words with a negated second clause. "Differs between them" and "how much it carries" are two new phrasings of the central contrast. The body uses neither. |
| 30-32 | Stops at "decoding accuracy" | The body calls this "disambiguation accuracy" (line 266). The abstract uses the word "fold" (line 32) as a noun before it is introduced as a term. |
| 93-95 | Asks "whose alternative?" | The rival "amount of information" account has no citation. Lines 59-60 say existing accounts credit "directional information", and Grieves et al. meant the signal that differs between rooms. A reader suspects a straw man. Section 5, item S5 covers this. |
| 108-111 | Re-reads twice | "An agent facing east gets the same reading as after a half-turn, when it faces west" describes an agent turning in place. The relevant comparison is position x at heading h against position rho^2 x at heading h+2. Readers who know head-direction cells will picture the animal turning, not the arena turning. |
| 151-153 | Fine | The roadmap sentence works. |
| 186-201 | Flips forward | The two-room result is shown in Fig. 9c (line 184), seven figures later. Decoders "tested only on paths it never saw" (line 198) and "trained and tested on the same paths" (line 200) appear before the decoders are defined at lines 268-274. |
| 203-212 | Skims | The four-room paragraph has five decoding numbers (0.238, 0.25, 0.228, 0.244, 0.273, 0.236). The point is one sentence: the four rooms share one map. The Fig. 2a caption (line 219) leads with two different decoders (0.262, 0.268) that are above chance, while the text leads with 0.238, which is below chance. The reader cannot tell whether the room is decodable. |
| 214-229 | Confused by Fig. 2 | Fig. 2b (city-block prediction) belongs to the last Results section (line 997). It sits here, between the rooms and the theorem. |
| 234-241 | Reads the same argument a second time | The identical-inputs argument appears at lines 81-84, 234-237, 495-498, and Methods 1544-1547. |
| 264-274 | Momentum stops | Two decoders, two leak magnitudes, and a floor are introduced immediately before the central result. A reader must now carry "path-held-out" and "orbit-held-out" through the rest of the paper. |
| 386-404 | Skims | "Four checks" in one paragraph. The decoder changes three times (lines 395, 400, 401, 403). The noise check reports the path-held-out pair (0.922, 0.556) and then, in the same parenthesis, the orbit-held-out clean values (0.955, 0.552). |
| 421-445 | Skips | Mixed selectivity is a side issue. The heading "only the transformation folds the map" introduces a new word for the central property. The section ends with a causal sentence (lines 443-445) that the section does not test. |
| 489-493 | Stops | `phase_s4_c4.csv` and "a first C4 sweep" with n = 4 appear in running text. The reader does not know which sweep this is. |
| 495-507 | Bored | This is the third statement of exactness. The last two sentences re-open the decoder-floor issue (0.477 to 0.507). |
| 509-591 | Skims | Quotient geometry, Kruskal stress, sham group, and an exception paragraph (583-591) that ends "No claim in this paper rests on the geometry where it and the decoder disagree". If no claim rests on it, a reader asks why it is in the main text. |
| 593-611 | Must stop | Eq. 1 is wrong as stated for recurrent networks. Section 5, item S1 covers this. |
| 636-647 | Re-reads | "1228 of the 1296 position-heading pairs" (line 639) does not match Table 5, where the fraction distinguished under full in C2 is 1.000. The k = 0 values (0.536 to 0.541) are below the stated floor of this decoder (0.550 to 0.584). |
| 692-703 | Wants more | The transformer result is the most surprising finding in Results, and it gets one sentence of interpretation. |
| 705-707 | Orphan | Replay in three lines with no number. Cut it or move it to the SI. |
| 717-735 | Skims | An F-test without degrees of freedom, three U-tests, and a decoder caveat in one paragraph. The take-home is the last sentence (733-735). |
| 738-744 | Confused | The intact rotated-room repetition is -0.080 (line 188), -0.137 (line 739) and -0.198 (line 744). These are three baselines for one quantity in three network sets. |
| 852-859 | Confused | The lesion's effect on learning sits in the "learnable" section and is separated from the lesion section (709-766). Within-room AUC after full silencing is 0.943 at line 741 and 0.906 at line 858. |
| 861-874 | Wants the comparison | The "untrained 0.50" baseline (line 867) is far above the random-action ground truth of 0.025 (Methods line 1721). No reason is given. |
| 932-935 | Orphan | The training-dynamics paragraph has no claim. |
| 1013-1021 | Fine but long | The opening Discussion paragraph restates Results in its first four sentences. |
| 1071 | Gives up | A single paragraph of about 250 words of Harland et al. statistics. |
| 1113-1186 | Gives up | The cortical section argues anatomy, power, hysteresis and Alexander et al. in about 75 lines. The hedge "a failure to reject, on a test with no reported power" appears three times (1132-1133, 1210, 1487). |
| 1283-1411 | Gives up | Two long tables, then a full new experiment (the graded cue, 1394-1411) inside the Discussion. |
| 1413-1464 | Gives up | Limitations report four new experiments (slow units, ring reset, context state, horizon on the compartment maze). |
| 1482-1505 | Re-reads | The animal prediction is good, but it is one 24-line paragraph with three nested caveats. |

### 1b. Scores per subsection (1 = poor, 5 = meets the standard)

| Subsection (lines) | Easy to follow | Interesting | Reason |
|---|---|---|---|
| Rooms (174-212) | 3 | 4 | A strong hook, but the decoders are used before they are defined and the figure is seven figures away. |
| Theory (231-274) | 3 | 3 | The theorem is clear. The two-decoder paragraph (264-274) kills momentum. |
| Design (276-331) | 4 | 3 | The table is clear. The axis/half intuition is the turning-in-place picture again (292-293). |
| Matched pair (333-404) | 3 | 5 | Lines 375-384 meet the standard. The "four checks" paragraph is a wall. |
| Information (421-445) | 2 | 2 | A side issue with a new term ("transformation") and an untested causal close. |
| Ceiling (447-507) | 4 | 4 | Lines 450-457 meet the standard. Lines 489-507 repeat and digress. |
| Quotient (509-591) | 2 | 3 | Three metrics and an exception paragraph for one point that the cosine alone (562-564) already makes. |
| Reach (593-707) | 2 | 4 | The bound is mis-stated. The transformer is the best surprise and is under-used. The replay paragraph is an orphan. |
| Lesion (709-766) | 2 | 4 | The design idea (712-715) is excellent. The numbers paragraph is dense, and the learning half sits in another section. |
| Learnable (768-874) | 3 | 5 | Lines 771-774 meet the standard. The navigation paragraph needs its baseline explained. |
| Spectrum (876-935) | 2 | 3 | The intuition for why a fold speeds learning is missing. The 914-930 paragraph has 14 numbers. |
| Fingerprints (937-1009) | 3 | 4 | A useful warning for experimenters. The 955-964 paragraph uses "repetition" for a second measure. |
| Discussion opening (1013-1021) | 3 | 4 | A recap, then a good general point (1016-1018). |
| Field repetition (1023-1061) | 4 | 4 | Good use of quotes. The Fuhs paragraph is long but earns it. |
| Head-direction lesions (1063-1111) | 3 | 4 | The signed prediction (1065-1068) meets the standard. Line 1071 is unreadable. |
| Cortex (1113-1186) | 2 | 4 | Interesting question, but over-argued. Repeated hedges and undefined numbers (1171, 1183). |
| Other models (1188-1249) | 2 | 3 | The BVC argument contradicts its own table row. The paragraph at 1245-1249 is one semicolon chain. |
| Model vs literature (1283-1411) | 2 | 2 | Two tables and a new experiment. The key animal match (Harland 2017) is missing from the tables. |
| Limitations (1413-1464) | 2 | 2 | New experiments are hidden here. One sentence has about 90 words (1415-1424). |
| Predictions (1466-1517) | 2 | 4 | The 2 x 2 lesion-by-cue design is the best idea in the Discussion. It is buried. |

---

## 2. Where intuition fails

1. **Lines 108-111 and 292-293: axis against half.** The text explains the bits with an agent turning in place. The reader needs the matched pair of states. A one-line picture fixes it: "Stand at a spot in room A facing east. At the matching spot of the half-turned room B you face west. axis says 'east-west axis' both times. half says 'east/south' then 'west/north'." Add this as a panel in Fig. 1 or Fig. 3a. Fig. 3a currently shows the matrices but not the consequence.
2. **Lines 396-399: the learned heading.** "Such a heading has no fixed reference, so no rotation of the whole arena changes it" is correct but abstract. Give the picture: an integrator that starts at zero wherever the episode starts reads the same for a path and for the same path turned by a half-turn.
3. **Lines 636-643: why prediction recruits the head-direction signal and an autoencoder does not.** The text says that it happens, not why. At k = 0 the target is the current view, which does not depend on heading beyond what the view already shows. At k >= 1 the next view after a turn depends on which way the agent faces relative to landmarks that are out of sight. One sentence would let the reader feel it.
4. **Lines 692-703: the transformer.** Under full in C2 the current input alone distinguishes every corresponding pair (Table 5, fraction 1.000). Yet the transformer reads 0.492. The reader needs to know which layer was decoded and why a network that receives the heading at every step discards it. With no picture, the result reads like a bug.
5. **Lines 546-551: the folded metric.** Give the paper-folding image here, where it pays off: fold the square along its half-turn and measure distances on the folded sheet.
6. **Lines 721-723: "variance of the code across orbits measures whether the map of the folded arena is still present".** This is not intuitive. Say that this is the variance that a folded map keeps, so a fall means the map itself degrades.
7. **Lines 843-850: interference.** Why does it appear during learning and vanish at the fixed point? No picture is given. The reason is that early TD updates in room B push the shared weights before the room-A targets correct them.
8. **Lines 914-923: why a fold speeds learning.** Give the intuition before the numbers: "each training position also teaches its corresponding position, so a folded code needs about half as many examples, if the goal is the same in both domains."
9. **Lines 943-951: why an unchanging signal makes C1 rate maps look symmetric.** The text asserts the pull ("An unchanging signal pulls corresponding states together wherever it is used", line 951) without a reason. Two positions a half-turn apart, seen at headings h and h+2, receive the same head-direction input. Half of a unit's drive is then shared.
10. **Lines 1013-1018: "represents an arena up to the symmetries that its inputs cannot distinguish".** "Up to" is a mathematician's phrase. Most readers in this field will not parse it.
11. **Lines 1166-1177: the "not sufficient / not necessary" argument.** This is a good argument, but the numbers (93%, 0.997) have no stated measure, so the reader cannot check the claim.

---

## 3. Terms

### 3a. Synonym rotation (one concept, several names)

| Concept | Names used (line) | Recommendation |
|---|---|---|
| Whether a symmetry leaves the signal unchanged | "differs between them" (11), "reads differently" (27, 57), "what a half-turn does to them" (276), "how the signal changes" (118), "what the symmetry does to the signal" (339, 363), "the transformation" (421), "dependence on orientation" (713, 714, 751, 1096), "how the signal transforms" (1014, 1041, 1248), "invariance" (985, 1278, 1477), "unchanged by" (Tables 1, 3, 4) | Use "invariance": a signal is invariant under a symmetry if the symmetry leaves it unchanged. The group-theory literature and the paper's own Methods (1586, 1612) use this term. Keep "unchanged by" as the plain gloss. Delete "dependence on orientation" and "the transformation". |
| Amount of heading information | "how much it carries" (12), "how much it tells" (118, 340, 1015), "amount of heading information" (424), "information" (712, 1096), "bits" | Use "heading information (bits)". |
| Positions a symmetry relates | "symmetric places" (11), "corresponding positions" (74), "matching spots" (69), "orbit" (239), "rotated positions" (1145), "positions a half-turn apart" (500) | Keep "corresponding positions" (defined at 74) and "orbit" for the set. Say once at 239 that corresponding positions are members of one orbit. Change the title to match. |
| Folded arena | "folded arena" (32, 509), "X/G" (170), "quotient" (517, 1016), "a smaller space" (514) | Use "folded arena X/G". Give "quotient" once, as the mathematical name, at line 517 only. |
| Folding | "fold" (86), "merges" (62), "share one map" (174), "share a state" (231, 772), "share a code" (34), "lie on top of each other" (541), "remap" for the opposite (Fig. 1c) | Use "fold" and "folded" (the two kept terms). For the opposite, use "separate" every time. Remove "fields remap" from Fig. 1c, because "remapping" means something else to this audience. |
| Separating corresponding positions | "tell apart", "separate", "distinguish", "disambiguate", "decode", "keep apart" | Use "separate" for the network and "decode" for the decoder. |
| Self-made heading signal | "learned head-direction signal" (803), "angular velocity" (397), "learned" (Table 4, line 822), "integrates its own turns" (146), "learned-signal" (1431) | Name it once as "the learned signal (from angular velocity)" and reuse that name. |
| Rooms | "rooms", "compartments", "boxes", "two-room maze", "compartment mazes" (1455), "parallel/radial" applied to the model (1065-1068, Fig. 10c) | Use "rooms" and "translated/rotated" for the model. Use "compartments" and "parallel/radial" for the animals. |
| Silencing | "silencing", "lesion", "ablated", "model lesion" | Acceptable. Define "model lesion = silencing at test" once at line 717. |
| Code | "map", "code", "representation", "population state", "state" | Tolerable. Use "state" for a single time step and "map" for the population over space. |

### 3b. Terms used before they are defined

- "fold" (abstract line 32), defined at 86. This is acceptable in an abstract only if it is introduced as a definition there.
- "fundamental domain": used in running text at 402. It is defined in the Fig. 1 caption (164) and properly at 514.
- "orbit": Fig. 1 caption (169), defined at 239.
- "AUC" and "value readout": used at 741, defined at 834.
- "spatial representational similarity": 688 and 946. It is defined only in Methods (1659).
- "isotypic odd power": 946. Defined only in Methods (1686-1688).
- "directional index": Fig. 2b caption (223). Defined only in Methods (1825).
- "replicate networks", "main sweep", "first C4 sweep": 492, 522, 738. Never defined in Results. Methods (1599-1604, 1631) explains them.
- "repetition score": used in the abstract sense at 36. Defined at 188. Acceptable.
- "Kruskal stress": 551. Used without a one-clause gloss.
- "quotient X/G": Discussion 1016. Defined at 517. Acceptable.
- "pRNN": appears only in the Fig. 1 caption (159). Either use it or drop it.

### 3c. Coined terms beyond "fold/folded" and "disambiguation accuracy"

- "corresponding positions" (74). Plain English and robustly defined. Acceptable, but it duplicates "orbit". Pick one as primary.
- "path-held-out decoder" and "orbit-held-out decoder" (269-271). These are coined labels. Recommendation: drop the orbit-held-out decoder from the main text and call the remaining one "the decoder". Describe it once.
- "input-equivalent" (598). A coined term used once. Replace it with "produce the same input".
- "folded metric", "sham group" (549, 558). Descriptive. Acceptable if "sham group" is defined once.
- "the matched pair" (375). Acceptable.
- "value carried" / "spread" (798, 1694). Two names for one measure. Pick "value carried".
- "observational discriminability index (ODI)" (1564). Methods only. Acceptable there.
- "rate-asymmetry readout" (1405), "domain confidence" (1751), "within-room control" (1701). Methods-level. Acceptable.
- "the limit" (593, 1018, 1428) for the theorem's bound. Use "the bound" every time. "The limit" collides with "Limitations" and "Three limits apply" (141).

### 3d. Symbol and label clashes

- **k**: the prediction horizon (637). It also indexes "domain k" (1694) and isotypic characters P_k (1687).
- **rho**: the quarter-turn (240). It is also Spearman rho (1398, 1459).
- **W**: the heading "West" (Table 1). It is also the Wilcoxon statistic at 1130-1132 ("W = 1", "W = 207").
- **d**: Cohen's d (1073), delay d (1655), distance d (1711), d' (1396), and the metric d_X (549).
- **h**: heading (287). It is also the hidden state h(x) at 1724.
- **P**: cyclic shift matrix (1584), isotypic power P_k (1687), number of training positions P and P* (1732).
- **p**: silencing fraction (1706). It is also the p-values.
- **"repetition"**: the cross-room repetition score (188). At 956-962 it also names the single-unit half-turn self-correlation, which Fig. 13a calls "rate-map symmetry index" and the abstract calls "single-cell symmetry scores" (37). Use "symmetry index" for the single-unit measure.
- **"Theorem"** (1455) and **"theorem"** (elsewhere). Pick one.
- **Line 1396**: "set through Eq.~\ref{eq:bound}" points to the disambiguation bound. The tint is set by the d' formula in Methods (1809). This looks like a wrong reference.

---

## 4. The 25 sentences most in need of rewriting

Every rewrite keeps the numbers, hedges, citations and claim strength of the original.

1. **24-27.** Original: "A head-direction signal could keep rotated rooms apart for two reasons: it tells the animal which way it faces, and it reads differently at the same spot in two rotated rooms."
   Rewrite: "A head-direction signal has two properties that could keep rotated rooms apart. It tells the animal which way it faces. It also reads differently at the same spot in two rotated rooms."
2. **29-31.** Original: "Networks given the first could not tell a position from the position a half-turn away (decoding accuracy $0.501$; chance $0.5$)."
   Rewrite: "Networks given the first could not tell a position from the position a half-turn away (disambiguation accuracy $0.501$; chance $0.5$)."
3. **31-32.** Original: "The networks gave one state to the positions whose inputs coincide, as if the arena were folded along its symmetry. This fold decides what can be learned from the map:"
   Rewrite: "Where the inputs at two positions coincide, the networks gave both positions one state, as if the arena were folded along its symmetry. We call this a fold. The fold decides what can be learned from the map:"
4. **93-95.** Original: "Or the signal might be too poor. This is the alternative to the account above: perhaps what matters is how much the head-direction signal tells, so that a single bit separates corresponding positions weakly where the full heading separates them well."
   Rewrite: "Or the signal might carry too little. On this alternative, what matters is the amount of heading information: perhaps a single bit separates corresponding positions weakly, and the full heading separates them well."
5. **108-111.** Original: "An agent facing east gets the same reading as after a half-turn, when it faces west. ... An agent facing east gets the opposite reading after a half-turn."
   Rewrite: "Take a spot in one room where the agent faces east. At the matching spot in the half-turned room, it faces west. \textit{axis} reads the same at the two spots. \textit{half} reads the opposite."
6. **118.** Original: "The answer is how the signal changes, not how much it tells."
   Rewrite: "What decides the result is whether the symmetry leaves the signal unchanged, not how much the signal tells."
7. **129-131.** Original: "A value readout cannot be taught to tell translated rooms apart, and what it learns in one room slightly lowers its discrimination within the other."
   Rewrite: "A value readout cannot be taught to tell translated rooms apart. What it learns in one room also slightly lowers its discrimination within the other."
8. **199-201.** Original: "A slightly higher value for a decoder that is trained and tested on the same paths ($0.515$) reflects the path and not the room (Methods)."
   Rewrite: "A decoder trained and tested on the same paths reads slightly higher ($0.515$). The excess reflects the path, not the room (Methods)."
9. **271-274.** Original: "It was used for some of the earlier analyses, and it can partly recognise paths: on codes that carry the identity of a trajectory and nothing about position it reads $0.771$ to $0.871$, and on codes whose corresponding states are identical it reads $0.550$ to $0.584$ (Methods). Its values near $0.55$ therefore mean chance, and its high values may include path identity."
   Rewrite: "It was used for some of the earlier analyses, and it can partly recognise paths. On codes that carry the identity of a trajectory and nothing about position, it reads $0.771$ to $0.871$. On codes whose corresponding states are identical, it reads $0.550$ to $0.584$ (Methods). For this decoder, values near $0.55$ mean chance, and high values may include path identity."
10. **393-395.** Original: "...($0.922$ under \textit{half} against $0.556$ under \textit{axis}, complete separation, $p = 0.0022$, $n = 6$ each; orbit-held-out decoder, which gives $0.955$ and $0.552$ for the clean networks; Fig.~\ref{fig:generality}a)."
    Rewrite: "...($0.922$ under \textit{half} against $0.556$ under \textit{axis}; complete separation, $p = 0.0022$, $n = 6$ each; orbit-held-out decoder; Fig.~\ref{fig:generality}a). The same decoder gives $0.955$ and $0.552$ for the clean networks."
11. **424.** Original: "The amount of heading information is not irrelevant. It shapes the code, but it does something else."
    Rewrite: "The amount of heading information does change the code, but in a different way."
12. **443-445.** Original: "A folded code is more mixed than a code that separates corresponding positions, but in these networks that is because a signal that fails to separate them usually also carries less information, not because the fold mixes the code."
    Rewrite: "Folded codes are more mixed than codes that separate corresponding positions. In these networks, the reason is that a signal that fails to separate them usually also carries less information. The fold does not mix the code."
13. **489.** Original: "A code folded by a larger group than the readout assumes is easy to mistake for a code that has stopped representing space."
    Rewrite: "A readout that assumes a smaller group than the one that folded the code can make the code look as if it no longer represents space."
14. **555-558.** Original: "The folded metric is never larger than the arena metric, so any group shortens long distances, and a code whose neural distances merely stop growing at long range would fit a folded metric better for a reason unrelated to symmetry."
    Rewrite: "The folded metric is never larger than the arena metric, so any group shortens long distances. A code whose neural distances merely stop growing at long range would then fit a folded metric better, for a reason unrelated to symmetry."
15. **583.** Original: "Across all networks, the head-direction signal decides which space the code maps, with one exception."
    Rewrite: "In all networks but one condition, the head-direction signal alone predicts which space the code maps."
16. **712-715.** Original: "A lesion of the head-direction system removes two things at once: the information the signal carries, and its dependence on orientation. ... Losing the dependence on orientation should fold the map only where the arena has a symmetry."
    Rewrite: "A lesion of the head-direction system removes two things at once: the heading information, and the fact that the signal differs at corresponding positions. ... Losing that difference should fold the map only where the arena has a symmetry."
17. **730-732.** Original: "This decoder can partly recognise paths, which silencing does not remove, so $0.862$ is an upper estimate for $C_1$; the contrast between arenas, made with the same decoder on the same paths, is what we use."
    Rewrite: "This decoder can partly recognise paths, and silencing does not remove that signal, so $0.862$ is an upper estimate for $C_1$. We use only the contrast between arenas, which is made with the same decoder on the same paths."
18. **804-805.** Original: "The places to which a value spreads are the orbit of the group that leaves the signal unchanged. The theorem requires the value to reach that orbit; that it goes no further is the measured part."
    Rewrite: "A value spreads over the goal's orbit under the rotations that leave the signal unchanged. The theorem requires the value to reach that orbit. That it goes no further is what we measured."
19. **863-865.** Original: "Starting positions were drawn in symmetric sets, so a folded agent splits its arrivals equally between the goal and its corresponding positions by construction; the test measures how often it reaches one of them, and where it goes when it errs."
    Rewrite: "Starting positions were drawn in symmetric sets. By construction, a folded agent therefore splits its arrivals equally between the goal and its corresponding positions. The test measures how often the agent reaches one of them, and where it goes when it errs."
20. **1013-1014.** Original: "A recurrent network trained only to predict its next view represents an arena up to the symmetries that its inputs cannot distinguish."
    Rewrite: "A recurrent network trained only to predict its next view gives one state to positions that a symmetry of its inputs relates."
21. **1017.** Original: "Any self-motion signal can separate only those corresponding positions at which it reads differently; a speed signal, which no rotation or translation changes, separates none of them (the \textit{const} networks receive speed alone)."
    Rewrite: "Any self-motion signal can separate only the corresponding positions at which it reads differently. A speed signal is unchanged by every rotation and translation, so it separates none of them. The \textit{const} networks receive speed alone."
22. **1115-1116.** Original: "\citet{zhang2022} recorded retrosplenial cells whose own tuning rotated the layout's symmetry:"
    Rewrite: "\citet{zhang2022} recorded retrosplenial cells whose own tuning took on the symmetry of the layout:"
23. **1166-1168.** Original: "This changes how the multidirectional cells of \citet{zhang2022} should be read, by us as by others. They are not the input whose reading folds the map."
    Rewrite: "On this account, the multidirectional cells of \citet{zhang2022} are not the input whose reading folds the map." (The deleted clause, "by us as by others", adds no content. The claim strength stays the same. Section 5 lists this claim as an overclaim.)
24. **1245-1249.** Original: one sentence with four semicolons, from "The relevant object is the subgroup..." to "...give opposite maps".
    Rewrite: "The relevant object is the subgroup of the environment's symmetry that the self-motion signal fails to break. A learned predictive code must fold together the positions that this subgroup relates. A decoder of those positions is bounded at $1/|G|$. What governs the outcome is how the signal transforms rather than its information, so two signals that carry the same single bit give opposite maps (Table~\ref{tab:models})." (After the terminology change, replace "how the signal transforms" with "the invariance of the signal".)
25. **1415-1424.** Original: a sentence of about 90 words, from "The arenas are discrete..." to "...\citep{sorscher2023unified}".
    Rewrite: "The arenas are discrete $18\times18$ grids with four headings. The head-direction 'ring' therefore has four points and no continuous topology. Nothing here speaks to the toroidal manifolds of entorhinal cortex \citep{gardner2022toroidal}. The tuning is place-like but not grid-like (gridness under \textit{full}: mean $-0.29$, maximum $+0.08$, none above $0.3$). Invariant signals can reach $0.50$ through field repetition rather than hexagonal tuning. This is expected given a supplied head-direction signal and no non-negativity constraint \citep{sorscher2023unified}."

---

## 5. Scientific practice

### S1. Eq. 1 is not an upper bound for a recurrent network (lines 597-611, Table 5 at 613-632, also 123-124, 703, 1019-1020, 1471-1472)

- Line 598-599 says: "No decoder can separate input-equivalent states". Input equivalence is defined on a single step, (x,h) against (rho^2 x, h+2). A recurrent state depends on the whole history.
- In C1 the arena is not symmetric. Two states with the same current input therefore have different histories, and a network with memory can separate them. So the value 0.967 for axis and const in C1 (line 611, Table 5) is a bound for a decoder of the current input only. It is not a bound for the networks.
- In C2 and C4 under axis and const, the bound and the theorem coincide, because the whole trajectory is symmetric. Under full and half, the bound is 1.000, which any decoder of the current input already reaches.
- Consequence: "Recurrent networks trained to predict come close to separating everything their inputs allow" (124) and "recurrent predictors separate nearly all the positions their inputs distinguish" (1019-1020) are not shown. The data show that the networks reach, and do not exceed, what a decoder of the current input could reach. The C1 axis value (0.964 against 0.967) suggests the networks do not use memory to resolve the 6.6% of aliased states. That is a finding in its own right.
- Fix: rename Eq. 1 as "the separation available from the current input". Add a decoder trained on the raw current input (view and head-direction signal) as a reference row in Table 5. Restate lines 124, 609-611, 703 and 1019-1020 to match.

### S2. Internal contradictions

1. **Autoencoder on the compartment mazes.** Line 1042 says reconstruction "left translated and rotated rooms indistinguishable in the two-room maze, Supplementary Information". Table 7 (line 1276) says "not run on the compartment mazes". Lines 1458-1459 report k = 0 on the compartment maze.
2. **Horizon on the compartment maze.** Line 1460 says "$k = 5$ and $k = 10$ remain untested". Methods (1522) says the rollout horizon is k = 5 "unless stated", so the main two-room networks of lines 177-201 appear to be k = 5. State the horizon of the room networks, then correct line 1460.
3. **Intact rotated-room repetition.** It is -0.080 (188, n = 8), -0.137 (739, n = 6) and -0.198 (744, n = 8). Room decoding is 0.998 (189) and 0.996 (740). Name the network set at each value, or report one set.
4. **Within-room AUC after full silencing.** It is 0.943 (741) and 0.906 under rotation (858). These are presumably different network sets (Methods 1706-1708), but the reader sees one quantity with two values.
5. **"1228 of the 1296 position-heading pairs" (639)** against "fraction distinguished 1.000" (Table 5, C2 full). These are two different counts. Say which pairs line 639 counts.
6. **Decoder floor at k = 0.** Lines 640-642 call 0.536 to 0.541 "the floor of this decoder", which "reads 0.550 to 0.584". The measured values are below the stated floor.
7. **Transformer described as recurrent.** Line 126 says the transformer "predicts the views better than the other recurrent networks we trained". A transformer is not recurrent. Line 698 compares it only with the GRU and the LSTM, "which had not fully converged". It is not compared with the main networks. Line 126 therefore overstates the comparison.
8. **BVC argument against Table 7.** Lines 1204-1206 and the Fig. 14 caption (1228-1229) say a boundary-vector model "cannot produce" the axis/half dissociation. Table 7 (1267) says a BVC model produces it "only through a head-direction signal that anchors the boundary bearings, which is the account tested here". A BVC model whose bearings come from the axis signal would itself have bearings that are ambiguous by a half-turn, so it would fold. The prose claim is too strong and contradicts the table.
9. **Fig. 1b against its caption.** The figure labels C2 "2 landmarks, each repeated x2". The caption (162-163) says "one landmark pair repeated".
10. **Fig. 3b against its caption.** The first "C2, full" example unit shows two mirror-symmetric vertical bands, and the second shows two fields. The caption (322-323) says fields are "single and sharp when the code separates corresponding positions". Choose example units that show the claim, or say that the panel shows unselected units.

### S3. Claims stronger than the evidence

- **Title, 118, 339-340, 1014-1015: "not on how much it carries".** Amount does matter where it is measured. In C4, full gives 0.970 and half gives 0.917 (Table 2). Four-way, full gives 0.945 and half gives 0.855 (Table 3). In C2, full gives 0.967 and half gives 0.952. The supported claim is narrower: at a fixed one bit, invariance decides the fold, and amount changes only how well unfolded positions separate. Say this once, plainly.
- **Line 593 heading: "prediction and recurrence".** Recurrence is not isolated. The transformer differs from the GRU in architecture, memory form, and convergence, so "recurrence" is a mechanism without a test.
- **Line 541: "PCA is used because it keeps distances".** A projection to three dimensions does not keep distances. Write "PCA is linear, so it does not create the clustering".
- **Line 1081: "The map was reading a signal that distinguishes rotated rooms."** The intact radial data show only that the map was not folded. Other cues that differ between rooms (for example, the corridor path) are not excluded.
- **Line 1147: "The lesion answers it."** The next sentence admits that the survival of the multidirectional cells through the lesion is "an assumption ... not a measurement". "The lesion bears on it" matches the evidence.
- **Lines 1167-1168: "They are not the input whose reading folds the map."** This is asserted as fact. It rests on the same assumption as line 1147.
- **Line 1236: "Our result supplies the state space".** The result supplies the state space for the conditions of the theorem only.
- **Table 7 (1265-1273).** The entries for other models ("no", "consistent", "not addressed") are the author's reading, not tests. Add "(our reading)" to the column header.
- **Lines 907-912 and the abstract (34-35): "with nothing fitted".** The ridge is set to 10^-3 times mean K(x,x) (1727). At a near-ridgeless 10^-5, the theory passes 495 of 592 fits, not 591 (1738-1739). This is a researcher choice that changes the headline count. Report both counts in Results. The shuffle null (eigenvalue shuffles) is easy to beat, so 591 of 592 is a test that can barely fail. Name a harder null, for example the spectrum of an untrained network.
- **Lines 1017-1018: "Any self-motion signal can separate only those corresponding positions at which it reads differently".** This holds under the theorem's conditions. Line 72 itself says that step counting across a corridor can separate translated rooms. Add "under the conditions of the theorem".
- **Line 1171: "its units are already 93% bidirectional" and "the tuning barely moves ($0.997$)".** The measure is not named. The only 93% in Results (line 958, 93.1%) is a different measure (rate-map self-correlation) in a different arena (C2). This could be a conflation. Trace the number and name the metric.
- **Table 4 (Table bio2), row "prospective coding" (1356-1360).** The source is "---". This row is not an observation in animals, so it should not count toward "13 rows" (1285).
- **Table bio (1299-1334) omits Harland et al. 2017.** The Discussion calls this the central lesion test (1070-1081). It should be a row.
- **Line 1491-1493: the "anchoring" prediction.** It comes from Keinath et al. 2017, not from the model. Limitations (1443-1447) say the model does not anchor. Say that this part of the prediction does not come from the model.

### S4. Numbers without n, test, decoder or metric

| Line | Number | Missing |
|---|---|---|
| 30-31 | 0.501, 0.952 | n = 10; the decoder (path-held-out) |
| 189 | R² = 0.95, 0.79 | Why rotation is lower; no comment |
| 194 | "an order of magnitude farther" | No number in the main text |
| 211 | 0.273 against 0.236, "in every network" | The test and p (presumably Wilcoxon, p = 0.0078, n = 8) |
| 330-331 | 474-485 place-field units | Fine (n = 10) |
| 430 | "91% to 97%" of units carry mixed selectivity | The criterion |
| 436-438 | mixed-selectivity differences | The test (presumably Mann-Whitney) |
| 492 | R² = +0.646, n = 4 "of a first C4 sweep" | Which sweep; why it is not the main sweep |
| 553-561 | stress values, "prefers by 0.343" | n and test in the text (caption gives n = 10) |
| 609-611 | 6.6% | Fine, but see S1 |
| 723 | F = 10.78, p = 0.002 | Degrees of freedom; the F-test type |
| 733 | -11%, +16%, +20% fields | Test and n (Table bio gives p = 0.031 for C1 only) |
| 866-871 | untrained 0.50; const C4 0.123 each | Why untrained is far above random (0.025, Methods 1721); n for the const C4 agent |
| 919-921 | factor 1.70, 2.18 | n |
| 945 | 0.61 symmetry index in C1 under axis | n and the network set |
| 949 | cosine 0.811; sham preference 0.145 | n |
| 961 | "an effect of size 0.9" | Which effect |
| 962 | r = 0.16, 0.25, -0.15 | n (units or networks?) and test |
| 969-970 | PV correlations 0.98, 0.28, 0.58 | n |
| 1005 | CA1 r = 0.23 | CI or permutation p (Methods 1830 runs a shuffle; report its result) |
| 1173 | m1 = 0.011, m2 = 0.009 | n |
| 1183 | 0.230 against 0.203; 0.895 against 0.929 | Metric name |
| 1197-1204 | BVC fractions; r = 0.482 against 0.449 | n; what r measures |
| 1101 | Harland 1.29 to 1.05 b/s; Calton 1.29 to 1.53 fields | Two different quantities both start at 1.29. Check both against the primary sources. I could not verify them without network access. |

### S5. Framing

- **The rival hypothesis (93-95) has no proponent.** Grieves et al. and Harland et al. credit "directional information". In context, that already means a signal that differs between rotated rooms. The paper presents the "amount" account as the standard view without a citation. Either cite someone who holds it, or present it as the natural reading of a lesion result (a lesion removes amount and invariance together). Lines 1096-1099 already say this well.
- **Exactness depends on test-time noise.** Lines 82-83 and 497-499 rely on "identical inputs from the same initial state". Methods (1594) mentions "production noise" in training. Say that noise is off at test, or the 0.000 difference cannot hold.
- **The orbit-held-out decoder carries key claims.** These are the learned signal in C1 and C4 (400, 403), the noise sweep (395, Fig. 5a), the horizon (Table 6), and the lesion (727-731, Fig. 10a). This decoder reads 0.771 to 0.871 on codes with no position information (273). The lesion C1 value of 0.862 lies inside that leak range. Rerun these with the path-held-out decoder, or present them as secondary.
- **The four-room null is post hoc.** Line 1791-1795 says the declared test was inconclusive and the comparison with null codes was chosen afterwards. Line 208-211 presents the post-hoc comparison without saying this. Add "post hoc" in Results.
- **The path-held-out decoder has low power for weak signals (1637-1640).** It read 0.505 to 0.514 on a code built to give about 0.55. This caveat belongs in Results next to every "at chance" claim from the cue sweep (1398, 1401-1404).

---

## 6. The ten changes that would most improve the paper, ranked

1. **Correct Eq. 1 and every claim built on it** (597-611, Table 5 at 613-632, 123-126, 703, 1019-1021, 1471-1474). State it as the separation available from the current input. Add a raw-input decoder as a reference. Report that the networks do not exceed it, which is itself informative.
2. **Use one name for the central property** and sweep the title (11-12), the abstract (24-32), lines 118, 339-340, the heading at 421, lines 712-715, 751, 1014-1015, 1041, 1096, 1248 and 1477. Use "invariant/unchanged" for the property and "bits" for amount. Rename the single-unit measure "symmetry index" so that "repetition" means only the cross-room score (956-962).
3. **Use one decoder in the main text.** Delete the two-decoder paragraph (264-274) and the decoder asides (395, 400-403, 641-642, 727-732, Table 6, Fig. 5a, Fig. 9a, Fig. 10a). Either rerun these with the path-held-out decoder or move them to the SI. This removes most re-reading in Results.
4. **Fix the internal contradictions in S2:** the autoencoder on the mazes (1042 against 1276 and 1458), the untested k = 5 (1460), the three rotated-room baselines (188, 739, 744), the two within-room AUCs (741, 858), 1228 of 1296 (639), the floor (640-642), "other recurrent networks" (126), the BVC claim (1204-1206 against 1267), and Figs. 1b and 3b.
5. **Narrow the "not how much" claim** to what Tables 2 and 3 support (title, 118, 339-340, 1014-1015). Give the rival account a proponent, or reframe it as the lesion confound (93-95, 1096-1099).
6. **Move new results out of the Discussion and Limitations:** the graded cue (1394-1411), slow units, ring reset and context state (1438-1450), and the horizon on the maze (1457-1460). Then cut the Discussion by about a third. The most cuttable parts are the cortex section (1113-1186), the repeated power hedges (1132-1133, 1210, 1487), the Harland statistics (1071, keep three numbers), and the tables of Section 1283 (move to the SI and keep a five-row summary).
7. **Fix the overclaims in S3:** lines 1081, 1147, 1167-1168, 1236, 1017-1018, 541, the recurrence heading at 593, the "nothing fitted" count at 907-912 (report 495 of 592 at the near-ridgeless setting), and the Table 7 header. Trace the undefined numbers at 1171, 1173 and 1183.
8. **Reorder the Results so that each figure sits next to its claim.** Move the two-room panel (Fig. 9c) into Fig. 2. Move Fig. 2b (city-block) to the fingerprints section. Put the lesion's learning results (852-859) inside the lesion section (709-766), or put the lesion section after the learnable section.
9. **Cut or compress the side sections:** mixed selectivity (421-445, keep two sentences), the quotient geometry (509-591, keep the domain R² and the cosine; move stress and the sham group to the SI), the replay orphan (705-707), training dynamics (932-935), and the repeated exactness argument (495-507).
10. **Fix the intuition at the point of entry.** Replace the turning-in-place picture (108-111, 292-293) with the matched-states picture and add it to Fig. 1 or Fig. 3a. Add the one-sentence intuitions from Section 2 at 396-399, 636-643, 692-703, 721-723, 843-850 and 914-923. Define AUC, spatial representational similarity, isotypic power and directional index where they first appear (741, 688, 946, Fig. 2b). Remove the symbol clashes (k, rho, W, d, h, P, p) and the wrong reference at 1396.

## Parts that already meet the standard (leave them alone)

- 43-53: the opening paragraph. A concrete animal result with a direct quote.
- 67-86: the two-room thought experiment and the definition of the fold against perceptual aliasing.
- 252-262: the three remarks on what the theorem does and does not say.
- 375-384: the matched-pair paragraph.
- 450-457: the ceiling prediction for two groups at once.
- 771-774: the downstream-area framing.
- 831-841: TD discrimination with the fixed-point prediction.
- 1034-1040: the behavioural cost, with the model's more extreme form stated plainly.
- 1054-1061: the Fuhs qualifications.
- 1065-1068: the signed lesion prediction.
- 1101-1109: the Calton/Harland reconciliation. The idea is good, but the paragraph needs trimming.
- 1494-1496: the 2 x 2 design with one predicted cell.
