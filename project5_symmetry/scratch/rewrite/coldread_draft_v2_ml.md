# Cold read of draft v2: ML and RL-theory reader

Reader: computational neuroscientist with a machine-learning and RL-theory background. I know the hippocampus at textbook level. I read only `coldread_draft_v2_input.tex` (title, abstract, Introduction), once.

## 1. The open question

Which property of a head-direction signal decides which symmetry-related places a learned map merges: how much the signal tells about heading, or whether the signal changes under the symmetry?

The text states it twice:

- Abstract: "Accounts of these results credit directional information without saying which property of it decides which places a map merges".
- Paragraph 5: "But a signal can differ both in how much it tells about heading and in how it changes under a symmetry, and a lesion removes both at once. We found no study, in animals or in models, that separates the two."

The paper answers its own question one paragraph before it poses it. Paragraph 4 says: "For a map, it follows that positions related by a symmetry cannot be told apart unless some signal in the agent's experience changes under that symmetry (Results, Theorem)." After that sentence, the deciding property is known: invariance. Paragraph 5 then says: "Theory does not settle ... which property of a signal does the separating." These two sentences contradict each other. A theory reader stops here.

## 2. Why it matters

The sentence that carries the stakes: "If what a learned map can tell apart is set by the symmetries of the experience it learns from, the enclosure is not a neutral container but one of the variables that shape the map being measured."

The people at risk are experimenters who interpret maps recorded in symmetric, cue-polarised boxes. They can credit the hippocampus with a property that the box set.

This sentence motivates the general thesis, not the open question. The thesis is that the symmetry of experience shapes the map. The open question is heading information versus invariance. No sentence says what goes wrong if people keep crediting "directional information" without that distinction. For example, the text does not name a lesion result that someone would misread, or an experiment that someone would design wrongly.

The stakes rest on two "[citation pending]" claims. The text gives no measure of how common symmetric enclosures are. It also gives no example of a published result that this effect changes.

## 3. Why a model

The case against animal experiments is clear and convincing:

- "animal experiments cannot settle this, because a lesion removes everything a signal carries at once"
- "No animal can be given this pair."

The case against pure theory is weak: "Theory does not settle what a network that has to learn its map will merge in practice, or which property of a signal does the separating." The first half is the real reason, and the text does not develop it. The second half is false by the paper's own Theorem paragraph.

The model adds two things that theory does not give. The text never states them together, so this list is my reconstruction:

- Theory gives only the necessity direction: an invariant signal forces a merge. Theory does not say that a trained network will use a non-invariant signal to separate positions. The 0.955 result tests that direction.
- The objective swap shows that a reconstruction-trained network ignores a symmetry-breaking signal it receives. That is a statement about learning, not about identifiability.

The necessity direction needs neither a trained network nor the causal-state machinery. Take a trajectory and its symmetric image. If the views, speed and head-direction input are identical along both, any deterministic recurrent network gives identical hidden states on both. That holds for trained and random weights alike. With a symmetric start distribution, no decoder can beat chance. So the 0.552 result is fixed by construction. It checks the setup. It is not evidence about learning, yet the intro presents it as half of the first result.

The 0.552 value then needs an explanation. If the merge is exact by construction, something breaks the symmetry by 0.05. Possible sources are decoder bias on held-out positions, an asymmetric start, or an imperfect arena. The intro gives no spread across the 10 networks and no explanation.

## 4. The one contribution

In recurrent networks trained to predict upcoming views, symmetry-related positions merge when the head-direction input is unchanged by the symmetry, whatever the amount of heading information it carries, and a reconstruction objective merges them even when the input could separate them.

## 5. What is new and what is known

These parts sound known:

- The Theorem. The paper itself derives it from Nguyen et al., Lemma 1. In RL terms, it is perceptual aliasing in a symmetric POMDP, and it follows from MDP-homomorphism and state-abstraction results.
- The explanation of the compartment data. Paragraph 2 gives it as "a simple source". The paper says that Jeffery 2023 already relates repetition to the translational symmetry of the layout and the rotational asymmetry of the head-direction signal. So the mechanism for the rat data is not new.
- Reconstruction of the current view merges aliased states. I expect this: the reconstruction objective needs no memory, so it has no reason to keep history that separates two identical views.
- Predictive training produces spatial maps. The paper builds on Levenstein 2024 for this.

These parts sound new:

- The matched pair of one-bit head-direction signals that dissociates heading information from invariance. This is the cleanest idea in the intro.
- The C4 result. The merge level tracks the subgroup that leaves the signal unchanged: four-to-one for no heading, two-to-one for a signal unchanged by the half-turn only.
- Single-cell rotational-symmetry scores report folding in the C1 arena. This is a useful methods warning. It is buried in the last sentences of a results paragraph and could stand as its own result.

I expect a reviewer to raise this prior work. I list it from memory; check each entry before you use it.

- Perceptual aliasing and history-based state splitting: Whitehead and Ballard (1991); Chrisman (1992); McCallum (1995, utile distinction memory).
- Predictive state representations: Littman, Sutton and Singh (2002).
- MDP homomorphisms and model minimisation: Ravindran and Barto (2002, 2003); Givan, Dean and Greig (2003). Symmetry in deep RL: van der Pol et al. (2020, MDP homomorphic networks).
- Bisimulation and state abstraction: Ferns, Panangaden and Precup (2004); Li, Walsh and Littman (2006).
- Prediction versus reconstruction objectives for learned state: Gelada et al. (2019, DeepMDP); Zhang et al. (2021, deep bisimulation for control).
- Symmetry-based definitions of representation structure: Higgins et al. (2018).
- Hippocampal models that split aliased observations by context or learn maps by prediction: clone-structured cognitive graphs (George et al. 2021); the Tolman-Eichenbaum machine (Whittington et al. 2020); the successor representation (Stachenfeld et al. 2017); Recanatesi et al. (2021).
- From textbook knowledge only: boundary vector cell models (Hartley et al. 2000; Barry et al. 2006). I expect a hippocampus reviewer to ask whether these models already explain the compartment results.

The sentence "We found no study, in animals or in models, that separates the two" will draw objections if any of the RL symmetry literature already contrasts invariant and non-invariant observations.

## 6. Where I got lost

1. "Two versions of it carry the same single bit about heading, with identical statistics; one is unchanged by the half-turn and the other is not." I could not picture the two signals. My guess: an axial bit (facing along one axis or the other) is unchanged by a half-turn, and a polar bit (facing into one half-plane or the other) is not. The intro needs one clause that says this. Also, "the same single bit" reads as "the identical signal". The intended meaning seems to be "one bit each".

2. "close to the chance level those symmetries set" (abstract) and "the signal unchanged only by the half-turn gives $0.482$ against $0.5$" (paragraph 7). For a four-way decoder, chance is 0.25. The 0.5 is a ceiling: the best accuracy possible when half-turn pairs merge. Calling a ceiling "chance" made me re-read the sentence three times. Also, 0.552 sits above its reference value and 0.482 sits below its reference value. The text gives no spread, so I cannot tell whether either gap is noise.

3. "Theory does not settle what a network that has to learn its map will merge in practice, or which property of a signal does the separating." This contradicts the Theorem sentence in the previous paragraph. See item 1.

4. "Whether it changes under the symmetry does, which is the same as whether it carries any information about which symmetric copy the agent occupies." Read plainly, the finding becomes: the network separates the copies when its inputs carry information about which copy it is in. That sounds tautological. The text must say which outcome could have come out the other way. As far as I can tell, only the separation result (0.955) and the reconstruction result could have failed.

5. "Distance walked through a connecting corridor could also carry room identity, ... and in our networks the corridor's trace fades within about ten steps of entering a room (Methods)." This sentence puts a result into the motivation. It also says that the compartment maze is not exactly symmetric: history can tell the rooms apart, and the network merges them because its memory is short. So the merge in the compartment maze comes from a memory limit, not from symmetry alone. That weakens the title claim for the one case tied to rat data.

Two smaller stalls:

- "In a symmetric arena the two produced opposite maps". A merged map and a separated map are not opposites.
- "Single-cell measures of symmetry ... report folding even in the $C_1$ arena, where none is possible". A C1 network can still merge positions that look alike. "None is forced" is the accurate phrase.

## 7. Terms used before definition

- "merges". First use, title: "Symmetry of experience decides which places a learned spatial map merges". The intro defines "folds" in paragraph 6 and never says that "merge" means "fold".
- "opposite maps". First use, abstract: "In a symmetric arena the two produced opposite maps". Never defined.
- "the chance level those symmetries set". First use, abstract: "close to the chance level those symmetries set". Never defined, and the value is a ceiling, not chance.
- The two head-direction signals. First use, abstract: "gave them two head-direction signals that carry the same single bit but change differently under the arena's half-turn symmetry". The text never describes them concretely.
- "radial". First use: "increased it across radial ones". The earlier text says "set at $60^\circ$ to one another". I inferred that "radial" means the rotated arrangement.
- "the network we build on". First use: "In the network we build on, whether a spatial map forms at all depends on the objective and on the movement signals". The intro never describes the architecture, the input format or the view model.
- $G$. First use: "the quotient space $X/G$". The text does not name $G$ as the arena's symmetry group. I inferred it.
- "orbit-phase decoding". First use: "We measure it by orbit-phase decoding". The text defines the procedure but does not explain "phase".
- "four-way accuracy". First use: "gives four-way accuracy $0.275$ against $0.25$". Not defined. I inferred a four-class decoder over each C4 orbit.
- "fold singularity". First use: "not a fold singularity". The text introduces the term only to rule it out. Few readers would have thought of it.

A terminology problem sits under several of these entries. "Fold" is a coined label. RL uses "perceptual aliasing" or "state aliasing". Mathematics uses "quotient map". Neuroscience uses "repetition" and "remapping". The Montúfar citation borrows "folding" from ReLU-network geometry, and an ML reader thinks of that sense first. The text also rotates among "merge", "fold", "repeat", "share one map", "collapse", "identification", "tell apart" and "separate". I checked several times whether these words mean different things.

## 8. Would you read the Results?

Yes. The matched one-bit signal pair is a dissociation that no animal experiment can do, and the reconstruction control is the one result that the cited theory does not predict.

I would read the Results to find out whether any outcome could have differed from the Theorem. If only the 0.955 result and the reconstruction result could have failed, the paper needs a reframe around those two results.

## 9. Scores (1 = poor, 5 = excellent)

- Motivation clarity: 3. The rodent puzzle is clear and concrete, but the paper's own Theorem answers the stated open question one paragraph before the text poses it.
- Clarity of the method's role: 3. "No animal can be given this pair" is clear, but the case against pure theory is partly false and never says which outcomes theory leaves open.
- Density: 2. Paragraph 6 holds the design, three arenas, two signals, the objective swap, the lesion, the fold definition, quotient spaces, orbits and the decoder in 8 sentences, and paragraph 7 carries 11 numeric values.
- Abstract quality: 3. It gives the puzzle, the design, numbers with a chance level, a control and an honest limit, but it never says what the two signals are, it uses undefined phrases ("opposite maps", "chance level those symmetries set"), and its last sentence restates the Theorem as the finding.
