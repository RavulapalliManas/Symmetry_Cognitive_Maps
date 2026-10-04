# Cold read: title, abstract, and Introduction (ML and RL-theory reader)

Reader profile: computational neuroscientist with an ML and RL-theory background. I know the hippocampus at textbook level only. I read only `coldread_baseline_input.tex`. I cite prior work from memory. I did not check any citation, because the task did not allow a search.

## 1. The open question

The question: when distinct positions look identical, what does a spatial code learned only by prediction represent?

The text states it in Introduction paragraph 4: "it raises a question the field has not asked of any learned spatial code: when distinct places look and feel the same, what does the map represent?"

The question arrives after the answer. Paragraph 3 already says "That is the whole idea in miniature." The abstract never states the question. It opens with a reinterpretation of data instead.

## 2. Why it matters

No sentence says what goes wrong, or for whom, if the question stays open.

The nearest sentences:

- "Most rodent electrophysiology, however, uses square arenas, which are rotationally symmetric, and symmetric landmarks make distinct positions look identical." This implies that models validated in asymmetric arenas may not transfer to standard experiments. The text does not draw that conclusion.
- "This repetition is usually read as a limit of the hippocampal map, an inability to tell identical rooms apart." This implies that experimenters misread their data. The text does not say what the misreading costs: a wrong experiment, a wrong model, or a wrong inference about memory.

I had to supply the stakes myself. For an ML reader the stakes are absent. Perceptual aliasing in POMDPs (partially observable Markov decision processes) is a decades-old topic, so "a question the field has not asked" needs a reason why the old answers do not apply.

## 3. Why a model

No sentence justifies a trained network over pure theory or an animal experiment.

The text undercuts its own method. Paragraph 5 gives the core result as a pure-theory argument: "Formally, if the head-direction encoding $\phi$ is invariant under a symmetry $g$ of the arena, $\phi(h+g)=\phi(h)$, then the whole (observation, action) input stream is $G$-equivariant, the posterior over position is $G$-invariant, and no downstream reading of that stream can lift the ambiguity." That argument holds for any observer. After I read it, I asked what the network adds.

Two sentences hint at an answer:

- "Head direction is here an \emph{instrument}, not the subject of the paper; it is the self-motion signal we can manipulate cleanly." This hints that you cannot change the invariance of a rat's head-direction code at a fixed bit count. The text never says so directly.
- "None asks what a code \emph{learned} from aliased observations must represent." This hints that the question is whether learning reaches the ideal-observer quotient. But the formal argument already says what the learned code "must" represent. The open part is whether training reaches it and how close it gets. The text does not present that as the point.

The model's real advantages, as I infer them: a clean change of compass invariance at fixed entropy, a swap of objective (prediction versus reconstruction), and a compass lesion with a replay readout. The text sells none of these as the reason for the method.

## 4. The one contribution

A recurrent network trained only to predict its next observation represents space as the quotient X/G, where G is the set of arena symmetries under which its head-direction input is invariant, so place-field repetition in identical compartments is the expected result of predictive learning and not a failure.

Problems with how the paper states its contribution:

- The abstract carries at least five claims: the quotient, equivariance over information, prediction over reconstruction, the map-replay coupling, and a negative partial-repetition result. I could not tell which one the authors would defend first.
- Replay is in the abstract's first paragraph: "the same mechanism sets both the map and the network's capacity to replay." The Introduction never mentions replay. The roadmap paragraph omits it.
- "We show the opposite." The claim that follows is not the opposite of "an inability to tell identical rooms apart". It is an explanation of that inability. The network still cannot tell the rooms apart.
- "It is a necessary consequence of learning to predict". A model can show sufficiency inside the model. It cannot show necessity for the rat.

## 5. What is new

Parts that sound new:

- The controlled compass pair: two 1-bit head-direction encodings with equal entropy, one invariant under a 180-degree rotation and one not, in a trained network.
- Evidence that a trained RNN actually reaches the X/G quotient, if the Results show it.
- The methods claim that single-cell symmetry measures report a fold in an arena with no symmetry, and that a decoding readout fixes it.
- The claim that one compass manipulation degrades map and replay together.
- The claim that a learned compass with no external anchor is sufficient.

Parts that sound known, with the prior work I expect a reviewer to raise:

- An ideal predictor merges histories that have the same distribution over futures. That is the definition of a predictive state representation (Littman, Sutton, and Singh 2002) and of causal states, or epsilon-machines (Crutchfield and Young 1989; Shalizi and Crutchfield 2001). The quotient by a symmetry group is a special case. A reviewer will call the core claim close to definitional.
- Symmetry-based state abstraction in RL: MDP homomorphisms (Ravindran and Barto 2002, 2003) and MDP homomorphic networks (van der Pol et al. 2020). Bisimulation metrics (Ferns, Panangaden, and Precup 2004). The text cites Givan 2003 and Li 2006 but not the homomorphism line, which is the closest match to "quotient by a group".
- Prediction versus reconstruction: deep bisimulation for control (Zhang et al. 2021, "Learning invariant representations for reinforcement learning without reconstruction"), DeepMDP (Gelada et al. 2019), contrastive predictive coding (van den Oord et al. 2018). ML already knows that reconstruction keeps irrelevant detail and that prediction keeps the state that matters for dynamics.
- Learned hippocampal models that handle aliasing: the Tolman-Eichenbaum Machine (Whittington et al. 2020), clone-structured cognitive graphs (George et al. 2021; Raju et al. 2024), predictive RNNs that extract latent space (Recanatesi et al. 2021), and maps from visual predictive coding (Gornet and Thomson 2024). A reviewer will ask what these models do in the Spiers and Grieves layouts. The text cites none of them, so "a question the field has not asked of any learned spatial code" will draw fire.
- Symmetry-based representation learning: Higgins et al. 2018 ("Towards a definition of disentangled representations"), and Cohen and Welling 2016 on group-equivariant networks.
- The head-direction account of the rotation result. The text itself cites harland2017: "abolishing the head-direction signal makes rotation-related rooms fold too". So the empirical link from head direction to rotation-dependent separation is older than this paper. I suspect the original experimenters already proposed it. If so, "usually read as a limit" is a strawman.

Other objections I expect:

- The "equivariance, not information" contrast uses the wrong information quantity. "carry the same entropy yet separate completely" compares marginal entropy. The relevant quantity is the mutual information between the compass and the copy index, given the local view. The invariant compass carries 0 bits about the copy index. The non-invariant compass carries 1 bit. With that quantity, information predicts the result, and the contrast disappears.
- The formal argument also needs a G-invariant prior over the start position. The text does not state that assumption.
- The rat data are single-cell field repetition. The text says "every single-cell measure of symmetry we tried reports a fold even in the $C_1$ arena, where none is possible". So the paper compares the model with rat data through the type of measure it calls unreliable. The text does not resolve this.
- The abstract reports a mismatch with rat data: "found no rate-based signature of the partial repetition reported in rodents \citep{spiers2015}". The Introduction then says "The law then earns its name against data". These two claims conflict. The Introduction omits the mismatch.
- "The two are therefore one variable". Two readouts that move together under one lesion are not thereby one variable. The "therefore" does not follow.
- The abstract's first sentence overgeneralizes: "Place cells fire at the same relative location in every identical compartment of a maze." The paper's own Grieves result says the repetition "largely disappeared" in the radial layout.
- Square arenas in rodent work usually carry a polarizing cue card. "square arenas, which are rotationally symmetric" needs a qualifier.
- The abstract gives bare p-values with no effect size, no n, and no named test. "are identical where there is no symmetry ($p=0.97$)" treats a null result as proof of identity.

## 6. Where I got lost

1. "It is the subgroup \emph{of} it that self-motion fails to break, fixed by equivariance and not by information, and both conditions are needed." The nearest pair is "equivariance" and "information", and the sentence rejects information. I read it three times before I guessed that "both conditions" means "a symmetry of the arena" and "not broken by self-motion". The Introduction clears this up about 50 lines later.
2. "A matched autoencoder discards the compass, folds every encoding alike ($p=0.59$) ... One step of prediction recruits the compass, restores the fold". If the autoencoder already folds everything, prediction cannot "restore" the fold. "Fold" has two meanings here: the collapse of copies, and the pattern where only the invariant compass collapses them. The Introduction repeats the clash: "It is built only under a \emph{predictive} objective, since a matched reconstruction objective folds every encoding alike". The fold is built only by prediction, yet reconstruction also folds.
3. "Read through the $C_4$ quotient, the code falls to the group-theoretic $1/|G|$ ceiling." I do not know which metric this is. 1/|G| looks like chance for decoding the copy index, which is a floor, not a ceiling. "Falls to a ceiling" makes the direction unclear. The Introduction version, "hits a parameter-free $1/|G|$ ceiling", does not define it either.
4. "An invariant compass in an arena with no symmetry folds nothing: a network given no compass at all still separates $x$ from its $180^\circ$ image in the $C_1$ arena, at $0.966$." The claim is about an invariant compass. The evidence is about no compass. The value 0.966 has no metric, no chance level, and no n.
5. "An invariant compass makes the code look symmetric whether or not the arena is, so every single-cell measure of symmetry we tried reports a fold even in the $C_1$ arena, where none is possible; we therefore measure the fold throughout by orbit-phase decoding, the one readout whose null survives that arena." I stalled on the mechanism: why does an invariant compass make tuning look symmetric in an asymmetric arena? Then I stalled on the consequence, which seems to undermine any comparison with rat single-cell data (see question 5). The sentence also holds three ideas.

## 7. Terms used before definition

| Term | First sentence that uses it |
|---|---|
| the network | "We show it is instead what a predictive code must do ... and that the same mechanism sets both the map and the network's capacity to replay." No network exists yet in the text. |
| replay | Same sentence. The abstract and the Introduction never define it. |
| quotient $X/G$, group $G$ | "It represents the quotient $X/G$: it writes every set of positions its self-motion signal cannot tell apart as a single place." Defined in the same sentence. Clear to me. A biologist will not follow it. |
| equivariance | "fixed by equivariance and not by information, and both conditions are needed." The Introduction explains it in paragraph 5. |
| one-bit head-direction encoding | "Two head-direction encodings of one bit each, one invariant under a $180^\circ$ rotation and one not, ..." The text never says what the bit encodes. |
| $C_4$, $C_2$, $C_1$ | "Read through the $C_4$ quotient, the code falls to the group-theoretic $1/|G|$ ceiling." Cyclic-group notation is never glossed. $C_1$ as "no symmetry" needs a gloss. |
| $1/|G|$ ceiling | Same sentence. The metric is never named. |
| compass | "A matched autoencoder discards the compass, ..." The abstract switches from "head-direction encoding" to "compass" without a link. |
| fold (verb and noun) | "... folds every encoding alike ($p=0.59$) ..." and "restores the fold". Never defined. |
| matched autoencoder | "A matched autoencoder discards the compass, ..." Matched on what is not stated. |
| waking coverage, offline | "... never generates more than $0.37\times$ waking coverage offline." |
| in the same order | "Weakening the compass then degrades the map and the replay together, in the same order." Order of what is not stated. |
| learned, unanchored compass | "A learned, unanchored compass builds the fold on its own." |
| graded symmetry-breaking cue sweep | "A graded symmetry-breaking cue sweep, powered to resolve a genuine information ramp, found no rate-based signature of the partial repetition reported in rodents ..." |
| information ramp | Same sentence. |
| rate-based signature | Same sentence. |
| partial repetition | Same sentence. How partial, and measured how, is not stated. |
| chance-exceeding residual | "... only a small chance-exceeding residual already present with no added cue." |
| fundamental domain | "... discarding which copy of the fundamental domain the agent occupies while keeping where it is inside that copy." |
| quotient law | "The rest of the paper establishes this quotient law and its consequences." The paper coins this name. |
| orbit-phase decoding | "... we therefore measure the fold throughout by orbit-phase decoding, the one readout whose null survives that arena." |
| 0.966 | "... still separates $x$ from its $180^\circ$ image in the $C_1$ arena, at $0.966$." |

## 8. Would I read the Results?

Yes. The one reason: the equal-entropy compass pair is a clean controlled experiment, and I want the decoding metric and effect sizes behind the bare p-values. I would read skeptically. The Introduction's formal argument already gives the main result, so the Results must show something beyond it.

## 9. Scores (1 = poor, 5 = excellent)

| Item | Score | Justification |
|---|---|---|
| Motivation clarity | 3 | The two-room thought experiment and the Spiers and Grieves setup are clear, but the open question arrives in paragraph 4 and no sentence states the stakes. |
| Clarity of the method's role | 2 | The Introduction derives the result without a network and never says what training adds. |
| Density (5 = easy to read) | 2 | The thought-experiment paragraphs read easily, but the abstract and the roadmap paragraph pack more than ten undefined terms and bare statistics. |
| Abstract quality | 2 | It holds five or more claims, uses "fold" in two senses, puts the negative result last, gives p-values with no effect size, and praises itself ("this is what makes the account unifying"). |
