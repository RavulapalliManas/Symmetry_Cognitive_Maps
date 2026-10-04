# Cold read: title, abstract, and Introduction (draft v3)

Reader: computational neuroscientist with a machine-learning and RL-theory background. I know representation learning, equivariance, and state abstraction. I know the hippocampus at textbook level. I read only `coldread_draft_v3_input.tex`, once.

## 1. The open question

When the inputs can distinguish two symmetric places, what decides whether a learned map gives them separate codes: how much heading information the input carries, how the input changes under the symmetry, or the training objective?

The text states a broad version: "What decides whether a map learned from experience gives two places one code or two?" It narrows this in paragraph 3: "It does not say what a learner will separate when it could." The narrow version is the real question. I found it, but only in the third paragraph.

## 2. Why it matters

Partly answered. One sentence names a concrete cost, and that cost falls on experimentalists who score repetition:

> "In our networks, the single-cell score that correlates a cell's firing map with its own rotation reports symmetry even in an arena that has none, so a score of this kind cannot by itself show that a map gives two places one code (Results)."

This is a real stake. But it comes from a separate result about a metric. It does not follow from the open question staying open.

The development half of "The answer matters for how maps are measured and for how they develop." is a list of facts: head-direction maturation, sphere rearing, cue-card removal, cue-card symmetry, and the call from Wills. No sentence says what goes wrong for a developmental researcher if the question stays open. I read it as context, not as a consequence.

Nothing addresses my own community. Folding is state aliasing. The obvious ML stake is whether aliasing helps (generalization across symmetric states) or hurts (partners that need different actions). The text does not mention it.

## 3. Why a model

For "why not an animal", the text is clear. Three passages carry it:

> "A lesion removes the whole signal. Changing the cues changes what the animal sees as well."

> "The two carry the same single bit with identical statistics, and no animal can be given this pair while everything else is held fixed."

> "We also changed the objective while holding the network and its inputs fixed, from predicting upcoming views to reconstructing the current one, which no animal experiment can do"

The model can give two inputs with the same information content but opposite behavior under the symmetry. It can also swap the objective with everything else fixed. Neither is possible in a rat.

For "why not pure theory", the text is weak. The only sentence is "It does not say what a learner will separate when it could." But the theory the paper cites says a lot. An ideal action-conditioned predictor separates two histories exactly when they predict different futures. So theory already predicts Results 1 and 3 for an ideal learner. The model's real job is to test whether a finite trained RNN reaches that ideal, which is Result 2. The Introduction should say this in one sentence. I had to construct it myself.

## 4. The one contribution

In recurrent networks trained to predict upcoming views, symmetric places get separate codes when an input changes under the symmetry, whatever its heading information content, and the networks reach this input-set limit under a predictive objective but not under a reconstruction objective.

## 5. What is new

Parts that sound new:

- The matched pair of single-bit heading inputs, with the same statistics and opposite behavior under the half-turn. This is a clean dissociation design.
- Result 2: trained networks match "the limit set by what the inputs can distinguish to within 0.031 on average" across twelve conditions. This is the one claim that theory alone does not give me.
- The claim that the rotation self-correlation score reports symmetry in an asymmetric arena. If it holds, it is the most useful finding for experimentalists. It sits in the motivation paragraph, where it is easy to miss.

Parts that sound already known:

- "Places related by a symmetry that leaves every input unchanged therefore cannot be told apart by any learner." This is standard. The paper itself cites Shalizi, Zhang 2019, and Nguyen 2023 for it.
- Result 1, as a concept. For anyone who works with equivariance, a G-invariant input cannot break G, and a non-invariant input can. The paper concedes this: "Whether it changes under the symmetry does, which is the same as whether it says anything about which partner the agent is at." Once those two are the same, Result 1 says that information about partner identity lets a decoder recover partner identity. The "amount of heading information" alternative reads as a strawman. The text names no one who held it.
- Result 3. A reconstruction objective needs no memory and no future, so the causal-state argument predicts that heading goes unused. If the current view is also an input, the task is an identity map and the result is close to automatic. The text does not say whether the current view is an input.
- Result 4. A predictive RNN that forms place-like maps (Levenstein 2024, cited) and repeats fields across identical rooms is a replication in a model.

Prior work I expect a reviewer to raise:

- State abstraction and MDP homomorphisms: Ravindran and Barto (2002, 2003); Li, Walsh, and Littman (2006); bisimulation (Givan, Dean, and Greig 2003; Ferns et al. 2004).
- Symmetry-based representation learning and equivariant RL: Higgins et al. (2018) on symmetry-based disentangling; van der Pol et al. (2020) on MDP homomorphic networks.
- Predictive state representations (Littman, Sutton, and Singh 2002), as the RL counterpart of causal states.
- Predictive and relational models of hippocampal maps: Stachenfeld et al. (2017), successor representation; Whittington et al. (2020), Tolman-Eichenbaum machine; Recanatesi et al. (2021), predictive learning in RNNs; Gornet and Thomson (2024).
- Clone-structured cognitive graphs (George et al. 2021; Raju et al. 2024). These address aliased observations directly and split them by sequence context. They are the closest competitor I know for "when does a learned map separate identical-looking places".
- Boundary-vector-cell models with a directional reference (Hartley et al. 2000; Barry et al. 2006). My textbook memory is that this model family was applied to multi-compartment data. A hippocampus reviewer will ask what a trained RNN adds over them.
- Head-direction emergence in RNNs trained on angular velocity (Cueva and Wei 2018; Cueva et al. 2020), for the angular-velocity control.

One citation looks misplaced. "The fold is a many-to-one identification \citep{montufar2014number}." Montufar et al. 2014 count the linear regions of deep ReLU networks, where "folding" means a layer folds input space onto itself. That is a different object from a population state that collapses symmetric positions. The citation seems borrowed for the word, not the concept.

## 6. Where I got lost

1. Abstract: "Whether a learner will separate places that it could, and on how much heading, is not forced; lesions cannot tell, because they remove the whole signal." I read this three times. "and on how much heading" has no verb I can attach it to. "lesions cannot tell" does not say what they cannot tell, and the abstract has not yet named the lesion. The amount-versus-transformation contrast is the point of the sentence, and the sentence does not state it.

2. "Three things could stop a learner from using a signal that distinguishes two places." The second item is "The learner might not use the signal." This restates the premise, so it is circular. I guessed it means "the learner might fail to reach the theoretical limit", which is Result 2. The text should say that.

3. The theory paragraph mixes two bounds. "An ideal predictor needs to distinguish two histories only when they predict different futures" is a bound on futures. "Places related by a symmetry that leaves every input unchanged therefore cannot be told apart by any learner" is a bound on inputs. I stalled on why the flipped bit should change predicted futures, because the views at partner positions are identical. It does so only if heading conditions the future, that is, if the network predicts views given future heading and speed, so heading acts as part of the action. The text never says this. Without it, the causal-state argument predicts folding even with the flipped bit, which contradicts Result 1. Also, "any learner" needs a symmetric start distribution, which is a condition of the cited Lemma 1. The text does not say where agents start.

4. "The same holds for each subgroup in the $C_4$ arena: four-way accuracy is $0.275$ with no heading, against a limit of $0.25$, and $0.482$ with the axis bit, against $0.5$". Nothing sets up "each subgroup". I had to derive that the axis bit is invariant under the half-turn subgroup of C4, so each four-member orbit collapses to two classes. Also, 0.275 is above a hard limit of 0.25. The sentence does not say whether that gap is noise.

5. "accuracy matches the limit set by what the inputs can distinguish to within $0.031$ on average". The text does not say how the limit is computed. From the C4 numbers I guess it is 1/|G| for the subgroup that the inputs leave unchanged, but I had to reverse-engineer that. "Twelve combinations" also needs inference. I guessed 3 arenas times 4 heading signals (none, axis bit, flipped bit, full), but the text never lists the four signals together.

## 7. Terms used before definition

- "repeat" and "repetition". First use: "Place cells repeat their fields across identical rooms related by a translation, and significantly less across rooms related by a rotation." The definition arrives at the end of paragraph 6: "Repetition keeps its usual meaning, one cell firing at the same place in two rooms."
- "separate" and "tell apart". First use: "a learner cannot separate places that nothing in its experience distinguishes". The operational meaning, a linear decoder tested on held-out orbits, arrives in paragraph 6.
- "lesions" in the abstract. First use: "lesions cannot tell, because they remove the whole signal." The signal is named six sentences later, in "the direction of a head-direction lesion effect in rats".
- "the direction of a head-direction lesion effect". First use is in the abstract. The direction, more repetition across rotated rooms, appears only in the Introduction.
- "full heading". First use: "the flipped bit let networks tell each position from its rotated partner almost as well as full heading". The text never says whether heading is continuous or one of four values. "splits the four headings" later suggests four.
- "remapped completely". First use: "which shared one map when side by side and remapped completely when their orientations differed by $180^\circ$." Not defined. I know it loosely.
- "parallel compartments" and "radial ones". First use: "lesions that abolish it left repetition across parallel compartments unchanged and increased it across radial ones". The previous sentence said "side by side" and "at $60^\circ$ to one another". I had to map parallel to translation and radial to rotation myself.
- "postsubicular lesions". First use: "lesions of the same system degrade place fields and, after postsubicular lesions, leave them unstable from session to session". Not defined.
- "the predictive network we build on". First use: "in the predictive network we build on, whether a spatial map forms at all depends on the training objective and on the movement signals the network receives". The network is described two paragraphs later.
- "map". Used from the title on. It becomes "population state" only in the terms paragraph.
- "egocentric views". First use: "Recurrent networks were trained only to predict their upcoming egocentric views". The text never says what a view is: pixels, landmark bearings, or distances.
- "the limit set by what the inputs can distinguish". First use is in the second result. Not defined.
- "subgroup". First use: "The same holds for each subgroup in the $C_4$ arena". Not set up.
- "reports symmetry". First use: "the single-cell score that correlates a cell's firing map with its own rotation reports symmetry even in an arena that has none". The threshold that counts as "reports symmetry" is not given.

Term drift: the text uses "heading", "head direction", "directional information", "head-direction signal", "heading input", and "heading signal". I wondered whether "directional information derived from self-motion" is a different quantity from the head-direction signal. Pick one term.

## 8. Would I read the Results?

Yes. Result 2 is the one claim that the cited theory does not already give me, and the matched-bit design makes it testable. I want to see how the limit is computed.

## 9. Scores

- Motivation clarity: 3. The question is explicit and the move from "forced" to "not forced" is clean, but the stakes paragraph lists facts without saying what fails, and no one is named as holding the amount-of-information view.
- Clarity of the method's role: 4. The limits of animal experiments are concrete and each design choice answers one of them, but the text never says why theory alone falls short, and the theory it cites already predicts two of the four results.
- Density: 3. Most sentences are short and readable, but paragraph 1 packs five experiments and anatomy terms into eight sentences, the stakes paragraph jumps across five topics, and the C4 sentence skips a group-theory step.
- Abstract quality: 3. It gives the phenomenon, the design, the key numbers with chance and baseline, and the control, but the third sentence does not parse, the abstract hides what the "different single bit" is, "significantly less" appears with no test or quotation marks, and the last sentence restates the title.
