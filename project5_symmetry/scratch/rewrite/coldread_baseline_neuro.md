# Cold read: title, abstract, and Introduction

Reader: a systems neuroscientist who records place cells and knows the remapping and head-direction (HD) literature. My machine-learning knowledge stops at "a recurrent network trained on a task". Group theory is not my field.

Input: `coldread_baseline_input.tex` only. I opened no other file and did no search. The prior work in item 5 comes from my memory. I did not check it.

## 1. The open question

When distinct places look and feel the same, what does a learned spatial map represent?

The text states this question once, in paragraph 4 of the Introduction: "This is the classical perceptual-aliasing problem \citep{whitehead1991}, and it raises a question the field has not asked of any learned spatial code: when distinct places look and feel the same, what does the map represent?"

Problems with how the text sets the question:

- The abstract never states the question. It goes straight to the answer.
- Introduction paragraph 1 sets a different question first: is repetition a failure of the hippocampus? I meet that framing, then a thought experiment, and only then the stated question.
- "a question the field has not asked" is too strong. Skaggs and McNaughton (1998) and Fuhs et al. (2005) asked what place cells do in visually identical boxes. Clone-structured models (George et al. 2021) ask it of a learned code.

## 2. Why it matters

No sentence tells me what goes wrong, or for whom, if the question stays open.

The nearest candidates:

- "Most rodent electrophysiology, however, uses square arenas, which are rotationally symmetric, and symmetric landmarks make distinct positions look identical." This sentence implies that standard recordings have the problem. It does not say what an experimenter gets wrong as a result. Standard square-arena recordings also use a polarizing cue card, and place cells there do not show four-fold fields. So the problem reads as hypothetical.
- "Throughout, we keep a folded code distinct from a broken one: the folded networks build a reproducible map of the fundamental domain and merely forget which copy of it they are in." This hints that someone might call a folded code broken. It does not say who does that, or what it costs.

The strongest stake for me is buried as a methods aside: "every single-cell measure of symmetry we tried reports a fold even in the $C_1$ arena, where none is possible". If that is true, single-cell repetition measures give false positives. That affects every lab that reports field repetition. The text does not use it as motivation.

## 3. Why a model

No sentence tells me why a trained network answers this question better than an animal experiment.

The nearest sentence: "Head direction is here an \emph{instrument}, not the subject of the paper; it is the self-motion signal we can manipulate cleanly." Another near miss: "every experiment here varies one factor at a time across it."

From the abstract I can infer what the model can do that a rat cannot:

- Give the network two HD inputs with the same information content but a different symmetry.
- Change the training objective (prediction against reconstruction) and keep everything else fixed.
- Decode position from the whole population, with a known ground truth.

The text does not give these as the reason for the method. It also cites the animal version of the main manipulation: "why abolishing the head-direction signal makes rotation-related rooms fold too \citep{harland2017}." So my first question is: what does the model tell me that Harland et al. (2017) did not? The Introduction does not answer it.

## 4. The one contribution

A network trained only to predict its next observation merges every set of positions that an arena symmetry relates and that its HD input cannot tell apart, so place-field repetition follows from the symmetry of the heading signal, not from a lack of information.

The abstract offers a competing headline. Abstract paragraph 3 claims a second main result: "The two are therefore one variable, self-motion integration forced by prediction, read out in two ways, and this is what makes the account unifying rather than a fact about one measurement." This map-and-replay link also closes abstract paragraph 1. The Introduction never mentions replay. I cannot tell which claim the authors would defend first.

## 5. What is new

These parts sound already known to me:

- The data. Spiers et al. (2015) and Grieves et al. (2016) found repetition in parallel compartments and less of it in rotated ones. The text cites both.
- The explanation. As I recall, Grieves et al. (2016) already attributed the radial result to directional input. The text itself cites Harland et al. (2017) for the HD-lesion test of that idea. So "HD breaks rotational aliasing but not translational aliasing" is already the experimental reading.
- The rhetorical reversal. The text says: "This repetition is usually read as a limit of the hippocampal map, an inability to tell identical rooms apart. We show the opposite." I do not accept that the claim is the opposite. If self-motion cannot resolve the rooms, then the hippocampus does fail to tell them apart. The paper adds a mechanism to the standard reading. It does not reverse it. The foil "usually read as a limit" also has no citation.
- Boundary-vector models. With a direction-referenced input, these models already produce repetition in parallel compartments. The text reduces them to "boundary-vector models \citep{hartley2000} read firing from local geometry", which undersells them.
- The successor representation (SR). Identical SR rows for symmetric states is a known property. The text admits this ("inherits it exactly").
- Replay in this model family. I think \citep{levenstein2024} is the paper that proposed sequential predictive learning as a theory of both hippocampal representation and replay. If so, prediction-driven replay is its result. The text does not say what is new over it.

These parts sound new to me:

- The matched-information control: two one-bit HD codes that differ only in their symmetry give opposite results. That is a clean separation of information from symmetry. I cannot do that in a rat.
- The claim that single-cell symmetry measures report a fold in an arena with no symmetry. If true, it matters for experimental analysis.
- The prediction-against-reconstruction dissociation, if it goes beyond Levenstein et al.
- The "$1/|G|$ ceiling" may be new. I do not know what quantity it bounds.

Prior work I expect a reviewer to raise (from memory, not checked):

- Skaggs and McNaughton 1998, J Neurosci. Two visually identical regions, partial repetition, and an explicit path-integration argument.
- Fuhs et al. 2005, J Neurophysiol. Identical boxes in the same orientation against opposite orientations. This is an older form of the rotation-against-translation contrast.
- Tanila 1999, Hippocampus. Place cells can develop distinct maps of identical environments with experience.
- Paz-Villagrán, Save, and Poucet 2004, Eur J Neurosci. Independent coding of connected identical compartments.
- Carpenter et al. 2015, Curr Biol. Grid cells repeat across two connected compartments, then form a global map with experience. This challenges "a necessary consequence of learning to predict".
- Derdikman et al. 2009 (hairpin maze). Frank et al. 2000 and Singer et al. 2010 (path-equivalent cells).
- Knierim, Kudrimoti, and McNaughton 1995, on HD anchoring and landmark stability.
- Whittington et al. 2020 (Tolman-Eichenbaum Machine) and George et al. 2021 (clone-structured cognitive graphs). Both are learned codes built to handle aliased observations.
- Ravindran and Barto (MDP homomorphisms), for symmetry-based state abstraction next to the bisimulation citations.

## 6. Where I got lost

1. Abstract: "Two head-direction encodings of one bit each, one invariant under a $180^\circ$ rotation and one not, carry the same entropy yet separate completely in a symmetric arena ($p=1.1\times10^{-5}$) and are identical where there is no symmetry ($p=0.97$)." I do not know what a one-bit HD encoding is. "Separate" has no object: do the encodings separate, or the network's position codes? No test and no n are given. Also, p = 0.97 does not show "identical". A non-significant difference is not evidence of equality.

2. Abstract: "What breaks the account is reconstruction, not prediction." On first read, this says that reconstruction falsifies the account. The next sentences mean something else: the reconstruction objective does not build the fold. Then replay appears in "never generates more than $0.37\times$ waking coverage offline", with no definition of replay in a network. The Introduction never comes back to replay.

3. Introduction: "So no amount of tracking your own motion separates two rooms related by a translation: whatever you predict about what you will see next is identical in the two." This is false for a path integrator that knows where it started. In Spiers and Grieves, the rat walks from one compartment to the next through a corridor. Integrated speed and heading give a displacement that tells the rooms apart. The argument holds only for "You are dropped into one of two identical rooms", which is not their protocol. The formal statement has the same hidden condition. "The posterior over position is $G$-invariant" holds only if the starting belief is also $G$-invariant. "A pure speed cue, invariant under all of them, resolves none" needs the same condition. I need to know whether the simulated agent walks between rooms or starts at random.

4. Introduction: "Both halves are load-bearing. An invariant compass in an arena with no symmetry folds nothing: a network given no compass at all still separates $x$ from its $180^\circ$ image in the $C_1$ arena, at $0.966$." The claim is about an invariant compass. The evidence is about no compass. "$C_1$ arena" has no definition. The value 0.966 has no metric (decoding accuracy? correlation?).

5. Introduction: "The fold shows first in single-cell tuning: fields grown with no spatial supervision repeat at symmetry-related locations when the compass is invariant, once under $C_2$ and four times under $C_4$." Then: "An invariant compass makes the code look symmetric whether or not the arena is, so every single-cell measure of symmetry we tried reports a fold even in the $C_1$ arena, where none is possible". I see three problems.
   - The count is inconsistent. "Once" under $C_2$ counts extra copies. "Four times" under $C_4$ counts total copies, or else $C_4$ gives five fields.
   - The second sentence seems to contradict the previous paragraph: "An invariant compass in an arena with no symmetry folds nothing". I had to re-read to see that "look symmetric" and "fold" mean different things.
   - Spiers and Grieves used single-cell field-repetition measures. If single-cell measures fail in the model, how does the paper compare itself to their data?

## 7. Terms used before definition

Each entry gives the term, the first sentence that uses it, and what the text does with it.

- Replay in a network. First use: "We show it is instead what a predictive code must do when its own sense of self-motion cannot resolve the symmetry, and that the same mechanism sets both the map and the network's capacity to replay." Never defined. The Introduction never mentions replay. The same sentence also says "the symmetry" before any symmetry is named.
- Quotient $X/G$. First use: "It represents the quotient $X/G$: it writes every set of positions its self-motion signal cannot tell apart as a single place." The same sentence glosses it. The gloss is enough for me.
- Group $G$, subgroup, symmetry group. First use: "The group $G$ is not the environment's symmetry group." Never defined. I infer "the set of rotations that leave the arena unchanged".
- Equivariance. First use: "It is the subgroup \emph{of} it that self-motion fails to break, fixed by equivariance and not by information, and both conditions are needed." The Introduction later glosses it as "how it transforms under the group". That gloss does not help a non-mathematician.
- $C_4$ (also $C_2$ and $C_1$). First use: "Read through the $C_4$ quotient, the code falls to the group-theoretic $1/|G|$ ceiling." Never defined. I guessed "four-fold rotational symmetry" from the $180^\circ$ example.
- $1/|G|$ ceiling. Same sentence. Never defined. I do not know what quantity it bounds. "Falls to a ceiling" also reads as a mixed metaphor.
- Compass. First use: "A matched autoencoder discards the compass, folds every encoding alike ($p=0.59$), and never generates more than $0.37\times$ waking coverage offline." The abstract never says that "compass" means the HD input. The Introduction thought experiment makes the link informally.
- Fold. Same sentence. Never defined. I inferred "symmetry-related positions merged into one code".
- Matched autoencoder, reconstruction. Same sentence. "Matched" in what respect is not stated.
- Waking coverage, offline. Same sentence. Never defined.
- One step of prediction. First use: "One step of prediction recruits the compass, restores the fold, and lets the network replay." One step compared with what?
- Unanchored compass. First use: "A learned, unanchored compass builds the fold on its own." In the HD literature, "anchored" means tied to landmarks. I do not know what this compass is unanchored from, or how it is learned.
- Graded symmetry-breaking cue sweep, information ramp, rate-based signature, chance-exceeding residual. First use: "A graded symmetry-breaking cue sweep, powered to resolve a genuine information ramp, found no rate-based signature of the partial repetition reported in rodents \citep{spiers2015}, only a small chance-exceeding residual already present with no added cue." All four are undefined.
- Modulo. First use: "It represents space not as it is, but modulo the symmetries its own motion cannot feel." A math term with no gloss.
- Orbit, fundamental domain. First use: "It writes each orbit of symmetry-related positions as a single place, discarding which copy of the fundamental domain the agent occupies while keeping where it is inside that copy." The word "copy" helps. The two terms are not defined.
- (observation, action) input stream, $h$, $G$-equivariant, $G$-invariant posterior. First use: "Formally, if the head-direction encoding $\phi$ is invariant under a symmetry $g$ of the arena, $\phi(h+g)=\phi(h)$, then the whole (observation, action) input stream is $G$-equivariant, the posterior over position is $G$-invariant, and no downstream reading of that stream can lift the ambiguity." The text never describes the network's inputs. "Action" appears here for the first time. $h$ is not defined.
- Quotient law. First use: "The rest of the paper establishes this quotient law and its consequences." The word "law" appears here for the first time.
- Orbit-phase decoding. First use: "we therefore measure the fold throughout by orbit-phase decoding, the one readout whose null survives that arena." Never defined. This is the paper's main measure.

A terminology clash also slowed me down. In my field, head direction is not a self-motion signal. Self-motion means idiothetic cues: vestibular, proprioceptive, and optic flow. HD cells integrate angular velocity, but landmarks anchor them. The text calls the HD input "self-motion", "a compass", and "an instrument". I had to work out that all three mean the same input.

## 8. Would I read the Results?

Yes. The reason: the claim that every single-cell symmetry measure reports a fold in an arena with no symmetry. If that holds, it changes how I analyze field repetition in my own data, and I want to see the null.

I would read the Results despite the abstract. The abstract alone would not get me there. Introduction paragraphs 1 to 3 did.

## 9. Scores

1 is poor and 5 is excellent.

- Motivation clarity: 3. The rodent hook and the stated question are clear. The stakes are missing, and the foil "usually read as a limit" has no citation and is not the opposite of the claim.
- Clarity of the method's role: 2. The text never says why a model, never describes the network's inputs, and never maps the $C_2$ and $C_4$ arenas onto the translated and rotated compartments of the rodent data.
- Density (5 = easy to read): 2. Introduction paragraphs 1 to 3 read easily. The abstract and Introduction paragraphs 5 and 6 stack undefined math terms and numbers with no metric.
- Abstract quality: 2. Paragraph 1 is clear. The rest makes four separate claims, uses more than ten undefined terms, and gives p-values with no test or n.

## Other problems

- The title is two titles joined by a colon, 27 words long. "When self-motion cannot resolve it": "it" can mean the repetition or the symmetry.
- The abstract and the Introduction disagree on scope. Replay leads the abstract but is absent from the Introduction.
- The abstract and the Introduction disagree on fit to data. The abstract ends: "found no rate-based signature of the partial repetition reported in rodents". The Introduction says: "The law then earns its name against data: it explains why place fields in identical compartments repeat". The model folds almost completely, and rats repeat partially. That mismatch is the first thing a place-cell reviewer will raise. The Introduction does not mention it.
- The model arenas are not the rodent apparatus. The model uses single square arenas with rotational symmetry. The rodent data come from separate compartments related by a translation or a $60^\circ$ rotation. The Introduction does not say whether the paper simulates translated compartments at all. So the explanation of the parallel arrangement may rest on analogy only.
