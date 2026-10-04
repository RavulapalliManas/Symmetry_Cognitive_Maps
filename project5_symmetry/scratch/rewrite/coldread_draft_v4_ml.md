# Cold read of draft v4: title, abstract, Introduction (ML and RL-theory reader)

Reader profile: computational neuroscientist with a machine-learning and RL-theory background. I know representation learning, equivariance, state abstraction and kernel methods. I know the hippocampus at textbook level.

I read only `coldread_draft_v4_input.tex`, once, start to finish. All line numbers refer to that file. The prior work in section 5 comes from my memory. I did not check it.

---

## 1. The open question

As I understood it: a head-direction lesion removes both the heading information in the signal and the way the signal changes between rotated rooms, so which of these two properties lets the place code separate rotated rooms?

I found it at lines 33-36, stated directly: "A head-direction signal has two properties that could do this work. It carries information about heading, and it changes when the room is rotated. A lesion removes both. So the experiments leave open which property separates rotated rooms, and what the resulting code then lets an animal learn."

The abstract implies the question at lines 7-9 but does not state it as a question.

There are two problems:

- The second half ("what the resulting code then lets an animal learn") is not shown to be open. Lines 28-29 and 32-33 report that rats' learning was measured. What may be open is the link from the code to the learning, but the sentence does not say that.
- The next paragraph (lines 38-49) answers half of the first part with a determinism argument: an input that the symmetry leaves unchanged cannot separate partners. After that, the question that remains is narrower: does a trained learner reach the separation its inputs allow? That narrower question is the one the model answers. The Introduction states it only in passing: "it does not say whether a learner separates the ones it could" (lines 51-52).

## 2. Why it matters

The abstract has no sentence that says why the question matters.

The Introduction gives three stakes at lines 63-75:

- **Measurement.** Experimenters who score repetition cell by cell lose. Lines 63-66: "For measurement: repetition is scored cell by cell, and in our networks given an invariant head-direction signal, the single-cell scores of symmetry report a fold even in an arena that has none (Results), so a score of this kind cannot by itself show that a map gives two places one code." This is the clearest stake. It rests on a result that is not in the five-result list (lines 96-117) and not in the abstract, so I cannot tell if it is a main finding or a side remark.
- **Learning.** Lines 68-70: "Which places a code merges therefore decides what can be learned from it, and the compartment experiments measured this cost in rats \citep{grieves2016, smith2019}." The text does not name who loses. The rats' cost is already measured. The general statement before it (lines 66-68) is true of any shared representation, so it does not need this paper.
- **Development.** Lines 70-73 cite pup head-direction maturation and sphere-raised rats. Then lines 74-75 withdraw it: "Here we set one feature, symmetry, and train networks; we do not model development." Lines 124-125 withdraw it again. I count this stake as missing.

So the text has one concrete stake (measurement) and one generic stake (learning). It withdraws the third stake (development).

## 3. Why a model

These are the reasons the text gives.

**The case against animal experiments is clear.** Lines 58-61: "None separates how much a signal tells about heading from how it changes under the symmetry, and no animal experiment can: a lesion removes the whole signal, changing the cues changes what the animal sees, and head-direction cells whose tuning follows the symmetry of a layout coexist in cortex with cells that break it." The first two clauses convince me. I had to read the third clause twice. I infer that it means no one can silence one head-direction population and spare the other, but the text does not say so.

**The case against pure theory has one valid argument.** Lines 51-52: "Theory says which positions a learner cannot separate; it does not say whether a learner separates the ones it could." Lines 52-54 support it: a network can discard a signal its objective does not reward (levenstein2024). An identifiability bound says nothing about whether learning reaches it. That is a real reason to train a model.

**The second argument against pure theory fails.** Lines 54-55: "Theory also does not say which property of a signal matters when a signal is present." The paragraph before it (lines 43-47) is a theory that does say which property matters for the bound. An input the symmetry leaves unchanged cannot separate partners, and an input it changes can. That argument predicts the axis-bit result ($0.501$) with no training. So the first result is half theory (the axis bit at chance is forced) and half model (the flipped bit near ceiling).

**Under a strict test, the text does not give the strongest argument for a model.** The text cites a theory of optimal predictors: causal states (shalizi2001computational) and bisimulation (givan2003). An optimal predictor merges histories whose predicted futures match. The Introduction does not say if next-view prediction requires separating partners. If it does not, optimal-predictor theory predicts no separation, and any separation the RNN shows comes from its architecture. A model is necessary to find that out, and theory cannot supply it. The transformer result (lines 105-106) points this way. The Introduction does not make this argument, so its case against pure theory rests on lines 51-52 alone.

**The rearing analogy does not count as a reason.** Lines 73-74 say: "A model in which every feature of experience can be set is a computational counterpart of controlled rearing." Lines 74-75 and 124-125 then take it back.

## 4. The one contribution

In my words: in recurrent networks trained to predict their next view, the code merges the positions that no input stream can tell apart and separates nearly all the others, so whether rotated rooms get distinct codes depends on how the head-direction input transforms under the rotation, not on how much heading information it carries.

I can reduce it to one sentence. The text itself does not commit to one:

- The title claims the forced direction: repetition is "what a predictive map must do".
- The abstract leads with the bit dissociation, then adds the learnability quotient, then the lesion.
- The Introduction lists five results.

To get one contribution, I had to treat learnability and the lesion as consequences.

## 5. What is new and what sounds already known

### What sounds new to me

- A pair of single-bit head-direction inputs with matched information and statistics that differ only in how a half-turn acts on them (lines 80-84). This isolates the transformation from the information content. I do not know an earlier use of this control.
- The $C_4$ subgroup result: the axis bit leaves the half-turn subgroup unchanged, and accuracy stops at $0.472$ under a ceiling of $0.5$ (lines 103-105). This tests the bound without being a trivial case.
- An RNN reaches the bound and a transformer does not (lines 105-106). Architecture decides whether the bound is reached.
- Single-cell symmetry scores report a fold in an arena with no symmetry (lines 63-66). This is a methodological warning to experimenters. It needs more prominence if it is a main claim.

### What sounds already known

- **The forced direction is known.** Identical input histories into a deterministic system give identical states. The text says so itself (lines 47-49). It is fine to state, but it is not a result. Result two still counts it as one: "Under the axis bit and with no heading, partners pass through identical states, so the fold is exact" (lines 100-101).
- **The claim at line 17 is a tautology.** "rooms that share one code cannot be given different values" is true of any function of a shared representation.
- **Value spread is standard.** "a value taught at one place spreads to exactly its partners" (line 16) is generalization through a shared representation.
- **The kernel prediction may be exact by construction.** Train a linear readout on a fixed feature map with gradient descent on squared error, and the dynamics in the kernel eigenbasis are exact. In that case "with nothing fitted" (lines 17-18, 113-114) is what I expect, not a finding. The claim tells me something only if one of two conditions holds: the readout is trained by temporal-difference (TD) learning, or the curves are generalization curves on held-out states. The text does not say which.
- **Objective dependence comes from earlier work.** levenstein2024, cited at line 54, already shows that map formation depends on the objective.
- **The symmetry-repetition link comes from earlier work.** jeffery2023, cited at lines 57-58, already links repetition to layout symmetry and head-direction asymmetry. The new part must be the dissociation. Lines 58-59 claim exactly that, and I accept the claim as stated.

### Prior work I expect a reviewer to raise (from memory, unchecked)

- George et al. 2021, clone-structured cognitive graphs (Nature Communications), and Raju et al. 2024, "Space is a latent sequence" (Science Advances). Both treat place-field repetition in aliased, identical-room environments as a sequence-learning outcome. This is the closest competitor for the ML reader.
- Ravindran and Barto 2002-2003, MDP homomorphisms and symmetry-based abstraction. Van der Pol et al. 2020, MDP homomorphic networks. Li, Walsh and Littman 2006, unified state abstraction. These are the standard references for "quotient of the state space by a symmetry group".
- McCallum 1996 (utile distinction memory) and Chrisman 1992 resolve perceptual aliasing with history. Littman, Sutton and Singh 2002 introduce predictive state representations.
- Whittington et al. 2020, the Tolman-Eichenbaum Machine (Cell). Whittington, Warren and Behrens 2022 relate transformers to hippocampal models. Both are relevant to the RNN-transformer contrast.
- Stachenfeld, Botvinick and Gershman 2017, "The hippocampus as a predictive map". The phrase "predictive map" in the title collides with this paper's term for the successor representation.
- Recanatesi et al. 2021 (predictive learning extracts a low-dimensional latent space). Gornet and Thomson 2024 (cognitive maps from visual predictive coding). Banino et al. 2018, Cueva and Wei 2018, and Sorscher et al. 2019/2023 (path-integration RNNs).
- Bordelon, Canatar and Pehlevan 2020 and Canatar, Bordelon and Pehlevan 2021 (spectrum-dependent learning curves). Bordelon and Pehlevan 2022 (eLife), on population codes that shape inductive bias, is close to "kernel theory predicts readout learning from the code spectrum".
- Sanders, Wilson and Gershman 2020 (eLife), hippocampal remapping as hidden-state inference.
- Bernardi et al. 2020 (Cell), the geometry of abstraction and cross-condition generalization. This is relevant to value spreading to partners.
- Higgins et al. 2018, a definition of disentangled representations through symmetry groups. Anselmi and Poggio, invariant representations built on orbits. Both are relevant to the "orbit" and "quotient" language.
- Skaggs and McNaughton 1998 (two identical boxes) and Derdikman et al. 2009 (hairpin maze). Both are classic repetition results in compartmentalized environments.
- McNaughton, Barnes and O'Keefe 1983, directional place fields. A reviewer will use it to ask if single-cell rate maps, which average over heading, hide heading-specific codes. That would explain the measurement result at lines 63-66 without new theory.

## 6. Where I got lost

Each item below is a sentence I read twice.

1. **Lines 1-2 (title).** "Place-field repetition is what a predictive map must do when self-motion cannot resolve it: a cognitive map represents space only up to the symmetries self-motion cannot break". Two claims sit on either side of a colon. The title names one object two ways ("predictive map", "cognitive map"). "must do" and "only up to" cover only the forced direction. The model tests the separating direction, which the title omits. Line 105 ("Reaching the limit is not automatic") shows that a predictor need not separate what it could.

2. **Lines 7-9.** "A head-direction signal reads the same in translated rooms and differently in rotated ones, but it also carries heading information, and a lesion removes both." Any head-direction signal carries heading information by definition, so on first read the clause said nothing. On the second read I saw the contrast between the amount of information and the behaviour under the symmetry. For this reader, "invariant" versus "equivariant" would make it one read.

3. **Lines 14-15.** "The networks map positions whose inputs coincide onto one place, exactly, and separate the rest as far as their inputs allow." Two clauses earlier, "place" meant a location. Here it means one population state. "positions whose inputs coincide" is also unclear: inputs belong to trajectories, not to positions.

4. **Lines 15-18.** "This quotient fixes what can be learned: a value taught at one place spreads to exactly its partners, and rooms that share one code cannot be given different values, as kernel theory predicts with nothing fitted." "This quotient" has no antecedent in the abstract. Grammatically, "as kernel theory predicts" attaches to a claim that needs no theory. Only line 114 told me that kernel theory predicts learning curves.

5. **Lines 18-19.** "Silencing the head-direction signal makes rotated rooms as hard to tell apart as translated ones, consistent with impaired learning in lesioned rats." I could not tell who finds them hard to tell apart: the decoder, a value readout or a learner. The abstract does not say that the silencing happens in trained networks (line 87), while the rats were lesioned before they learned.

6. **Lines 29-33.** The Harland and Smith sentence runs 51 words. "against all sham-operated rats" leaves out its verb. I had to supply "whereas all sham-operated rats learned it."

7. **Line 34.** "It carries information about heading, and it changes when the room is rotated." The signal is anchored to the world. It does not change when a room is rotated. The reading at corresponding positions of the two rooms differs.

8. **Lines 34-36.** "...and what the resulting code then lets an animal learn." See section 1. The learning was measured, so it is not clear what is open.

9. **Line 38.** "Part of the answer is forced." I could not tell which of the two questions in lines 35-36 this answers. The paragraph gives a bound on separation. It does not fully answer either question.

10. **Lines 42-43.** "For a network that predicts its next view from its current view and its own movement, this becomes exact." "this" has no clear referent. See the step check below.

11. **Lines 54-55.** "Theory also does not say which property of a signal matters when a signal is present." The sentence contradicts lines 43-47. See section 3.

12. **Lines 58-61.** In the third clause, "...head-direction cells whose tuning follows the symmetry of a layout coexist in cortex with cells that break it", I had to infer why coexistence prevents the experiment.

13. **Lines 63-66 (measurement stake).** The sentence uses "invariant head-direction signal" before the axis bit appears at line 81. It uses "fold" before line 91 defines it, and it never defines "single-cell scores of symmetry". It reports a Result before the reader knows the set-up. I could not tell what the single-cell score averages over. If it is a rate map averaged over heading, a mismatch with population decoding is expected, because the decoder sees heading-specific states.

14. **Lines 73-75.** "A model in which every feature of experience can be set is a computational counterpart of controlled rearing. Here we set one feature, symmetry, and train networks; we do not model development." The second sentence takes back the first. I read both twice to find the claim that survives.

15. **Lines 89-92 (definitions).** "A position's \emph{partner} is its image under a symmetry of the arena..." and "...the quotient $X/G$, where $G$ is the group of symmetries that the inputs leave unchanged." The definition of partner uses the arena's symmetry group. The quotient uses the group that the inputs leave unchanged. In $C_4$ with the axis bit, these are $C_4$ and $C_2$, so it is unclear which orbit collapses. Also, $C_1$ has no symmetry, yet lines 97-99 report partner decoding in $C_1$. The definition does not cover that case.

16. **Lines 92-94.** "We measure the fold by orbit-phase decoding: a linear decoder, tested on trajectories and orbits it has never seen, must tell a position from its partner, and a folded map leaves it at chance." "Phase" is not defined. To test on unseen orbits, "which partner" needs one label convention across orbits, and the text does not give it. I guessed "which half of the arena" for $C_2$. The decoder is linear, so "separates" means "linearly decodable". The transformer result at lines 105-106 may then mean that the transformer encodes partner identity non-linearly. The text does not say.

17. **Lines 96-99 (result one).** Under the flipped bit, the current view and the current bit together already differ between partners at every step. A state that only mixes the current inputs non-linearly would pass the decoder. The Introduction does not say what high accuracy shows beyond this.

    My own quick reasoning, which I did not check against the Results: in an arena with a global half-turn symmetry, the half-turn relabels the heading input and leaves every future view unchanged. A predictor that uses changes in heading, and not absolute heading, then predicts equally well at both partners. If that holds, prediction never requires separating partners, and the RNN's separation comes from its architecture. The transformer result fits this reading. The paper needs to say which reading is true. The title's "must" invites the other reading, and so does result three ("only prediction recruits the head-direction signal", line 107).

18. **Lines 101-105.** "Elsewhere, accuracy matches the fraction of partners the inputs distinguish to within $0.024$ on average across twelve combinations of arena and signal..."
    - Accuracy on a two-way decision lies between 0.5 and 1, and a fraction lies between 0 and 1. The text does not give a conversion between them.
    - Three arenas times four signals gives twelve combinations. "Elsewhere" excludes the exact-fold cases, so fewer than twelve remain, unless the compartment mazes count.
    - In $C_1$ the views differ, so I expected a bound of 1.0. Against that bound, $0.963$ is off by 0.037, which is more than $0.024$.
    - The same sentence uses "floor" and "ceiling" for one quantity, $1/|G|$.

19. **Lines 107-109.** "...the same network performs within $0.005$ under every signal." The text does not say which measure, or at what level. I cannot tell whether reconstruction discards the head-direction signal (all signals at chance) or keeps it.

20. **Lines 109-114.** The text does not define "one copy of an arena", and I could not tell how copies relate to rooms. "a value readout never separates translated rooms" restates the fold. "within $1$ to $8$ episodes" leaves two questions open: what an episode is, and what the range runs over.

21. **Lines 114-117.** "silencing the head-direction signal reproduces the direction of the lesion result". I read this as "the sign matches and the size does not". If that is the meaning, the text needs to say it directly. Silencing an input at test time is out of distribution for a network trained with that input. The Introduction does not address that difference.

22. **Lines 119-121.** "apart from a memory of the last entry that fades within three steps". The text does not say what was entered, though I assume a room. This sentence also confirms that the maze case is approximate. That matters for the step check below.

### Step check of the theory paragraph (lines 38-49)

| Step | Text | Holds? | Problem |
|---|---|---|---|
| 1 | "What you see cannot help, because the rooms look the same from every corresponding spot." (lines 39-40) | Yes, for identical rooms seen from inside | Near doorways the rest of the maze may be visible. The text does not say that the model's rooms block this. |
| 2 | "Your own movement can help, but only in some arrangements." (line 40) | No | Own movement includes translation. A path integrator that tracks displacement can tell translated rooms apart, because the animal walked from one room to the other. The text reduces movement to heading without saying so. |
| 3 | "Slide one room beside the other and your heading reads the same in both; turn one room relative to the other and your heading reads differently between them." (lines 40-41) | Yes | It assumes one global frame for the head-direction signal. The assumption is fine but unstated. |
| 4 | "...this becomes exact." (lines 42-43) | Unclear | "this" has no clear referent. Exactness holds only for the impossibility direction. |
| 5 | "...a trajectory from one and its image from the other present identical inputs at every step" (lines 44-45) | Only for whole-environment symmetries | The rodent case that opens the paper (lines 24-33) is rooms inside a maze. A translation maps one room to the other but does not map the maze to itself. The trajectory and its image diverge once they leave the room or see past it. The exact argument covers the $C_2$ and $C_4$ arenas, not the compartment mazes. Lines 119-121 confirm that the maze case is approximate. |
| 6 | "...a network driven by identical inputs from the same starting state passes through identical states, whatever it has learned." (lines 45-46) | Yes | It needs a deterministic network, one fixed initial state and no noise. |
| 7 | "No learner can separate such positions." (lines 46-47) | Overstated | It holds for a learner whose state is a deterministic function of the input history from a shared start state. It fails for a learner that gets a start cue or a different initial state per start. For a decoder on states visited mid-trajectory, the needed claim is that the distribution of states at a position equals the distribution at its partner. That needs a symmetric start distribution and a symmetric policy. The text does not state either condition. |
| 8 | "This is the perceptual-aliasing problem \citep{whitehead1991}" (line 47) | Partly | In whitehead1991, perceptual aliasing is aliasing of single observations, which history can resolve. Here the whole history is aliased, which is closer to indistinguishable states in a POMDP. |
| 9 | "...in state-abstraction terms it is the statement that symmetry-related histories with identical futures are equivalent \citep{givan2003, shalizi2001computational}." (lines 48-49) | Weak | Here the two histories are identical input sequences, not only symmetry-related ones, so their equivalence is trivial and needs neither bisimulation nor causal states. givan2003 concerns fully observed MDPs. The paragraph starts with positions and ends with histories without saying how the two relate. |
| 10 | "Theory says which positions a learner cannot separate; it does not say whether a learner separates the ones it could." (lines 51-52) | Yes | None. |
| 11 | "Theory also does not say which property of a signal matters when a signal is present." (lines 54-55) | No | It contradicts steps 5-7. |

## 7. Terms used before definition

| Term | First sentence that uses it | Problem |
|---|---|---|
| predictive map | line 1, "Place-field repetition is what a predictive map must do..." | This is an established RL and neuroscience term for the successor representation (Stachenfeld et al. 2017, from memory). Here it means a next-view-predicting RNN. It drifts to "cognitive map" (line 2), "spatial map" (line 53) and "map" (line 65). |
| self-motion | line 1, "...when self-motion cannot resolve it" | It is never defined. It drifts to "own movement" (lines 40, 42), "movement signals" (line 44) and "its speed and one of four head-direction signals" (line 80). A supplied allocentric heading input (line 122) is not self-motion in the usual sense. |
| partner | line 13, "...told each position from its rotated partner..." | It is defined at line 89 by arena symmetry, yet it is used for $C_1$ (lines 97-99), which has no symmetry. |
| flipped bit, axis bit | lines 12-14, "...networks given the flipped bit... networks given the axis bit..." | The sentence before introduces them, which is fine. The field terms for this reader are invariant and equivariant (the sign representation). |
| one place | line 15, "...onto one place, exactly..." | It means one population state. Everywhere else, "place" means a location. |
| quotient | line 16, "This quotient fixes what can be learned" | It has no antecedent. Line 92 defines it. |
| value, taught | line 16, "a value taught at one place spreads to exactly its partners" | The text does not say whether this is an RL value learned by TD or a supervised scalar target. The kernel claim depends on which. |
| code | line 17, "rooms that share one code cannot be given different values" | It is never defined: a population state or a rate map? It drifts to "state" (line 67) and "population state" (line 91). |
| kernel theory | line 17, "as kernel theory predicts with nothing fitted" | The text does not say which theory. Lines 113-114 clarify it only in part. |
| fold | line 65, "...report a fold even in an arena that has none" | Line 91 defines it. The term is coined. The field terms are aliasing or merging (population) and place-field repetition (single cell). The title treats repetition and fold as one thing. Lines 63-66 say that single-cell repetition scores can report a fold that is absent, so they are not one thing. |
| invariant head-direction signal | line 64, "...in our networks given an invariant head-direction signal..." | "Invariant" is never defined. The axis bit appears at lines 81-82. |
| single-cell scores of symmetry | line 65 | It is never defined. I could not tell what is scored, or over what it averages. |
| the predictive network we build on | line 53 | Line 77 describes it. This is a small issue. |
| orbit | line 90 | It is defined under the arena symmetry. The quotient at line 92 uses $G$, the group the inputs leave unchanged. In $C_4$ with the axis bit, the two groups differ. |
| orbit-phase decoding, phase | line 93 | "Phase" is never defined. The term is coined. |
| bidirectional head-direction cells | line 84 | It is not defined. This reader needs one clause. |
| limit / floor / ceiling / bound | lines 100, 104 and `Table~\ref{tab:bound}` | Four words name one quantity. |
| fraction of partners the inputs distinguish | line 102 | It is not defined, and the text does not say how it is computed. |
| copy of an arena | line 110 | It is not defined. I could not tell how a copy relates to a room or an arena. |
| episode | line 112 | It is not defined. |
| last entry | line 120 | It is not defined. |

**Term drift: the separating action.** The text uses "told ... from" (line 13), "tell apart" (lines 18, 111), "separate" (lines 15, 30, 51), "distinguish" (line 102) and "discrimination" (line 32). Two senses share one phrase. "learn to tell the compartments apart" (line 29) is behavioural, and "as hard to tell apart" (line 18) appears to be representational.

**Term drift: the transformation property.** The text describes it in about ten ways:

- "reads the same / reads differently" (lines 8, 40-41)
- "changes when the room is rotated" (line 34)
- "how it changes under the symmetry" (line 59)
- "follows the symmetry ... break it" (lines 60-61)
- "invariant" (line 64)
- "leaves unchanged / flips" (line 82)
- "how a half-turn changes them" (line 84)
- "the inputs leave unchanged" (line 92)
- "symmetries self-motion cannot break" (line 2)
- "cannot resolve" (line 1)

## 8. Would you read the Results?

Yes. The pair of matched-information bits isolates the transformation of the signal from its information content, and no animal experiment can do that. The first thing I would check is whether "separates partners" means more than a linear readout of the current view-and-bit conjunction (item 17 in section 6).

## 9. Scores

| Criterion | Score (1-5) | Justification |
|---|---|---|
| Motivation clarity | 3 | The puzzle and the lesion confound are clear on first read (lines 24-36), but the stakes paragraph gives one concrete stake and one generic stake, withdraws the third, and the abstract gives no stake. |
| Clarity of the method's role | 3 | The bit design is exact (lines 80-85) and the case against animal experiments is clear (lines 58-61), but the case against pure theory rests on lines 51-52 alone, and lines 54-55 contradict the paragraph before them. |
| Density (5 = easy to read) | 2 | The first three paragraphs read well, but the results paragraph (lines 96-117) packs 15 numerical values and 7 table, section or supplement references into one paragraph, and I re-read 22 sentences in total (section 6). |
| Abstract quality | 3 | It gives a clean design, a matched control and numbers, but it carries three messages, uses "quotient", "partners" and "one place" without definition, says nothing about why the question matters, and attaches "kernel theory predicts" to a claim that needs no theory. |
