# Cold read of draft v4: title, abstract and Introduction

Reader profile: hippocampal systems neuroscientist. I record place cells and know the remapping and head-direction literature. I know machine learning only as "a recurrent network trained on a task". Group theory is not my field.

I read only `coldread_draft_v4_input.tex`, once, start to finish. All line numbers (L) refer to that file.

## 1. The open question

As I understood it: when a head-direction signal lets a rat tell rotated identical rooms apart, does it work because it tells the rat its heading or because its value at corresponding spots differs between the rooms, and what can the rat then learn from the resulting code?

I found it at L34-36: "So the experiments leave open which property separates rotated rooms, and what the resulting code then lets an animal learn." L58-59 restates the first half in clearer words: "None separates how much a signal tells about heading from how it changes under the symmetry".

Two problems with where the question sits:

- The abstract never asks it. L7-9 sets up the two properties, but no sentence in the abstract says in words which property wins.
- The title does not name the question. The title states the forced part (L38-49). The Introduction credits that part to earlier work (L47-49).

## 2. Why it matters

The sentence that tells me is L68-70: "Which places a code merges therefore decides what can be learned from it, and the compartment experiments measured this cost in rats \citep{grieves2016, smith2019}."

The clearest loser that the text names is the experimenter who scores repetition one cell at a time. L63-66 ends: "so a score of this kind cannot by itself show that a map gives two places one code." This hits me directly, because I score repetition per cell.

Problems with this paragraph:

- The measurement stake depends on this paper's own result ("(Results)", L65). It is a consequence of the work. It is not a reason the question was open before the work.
- The measurement result is not in the list of five results (L96-117). I cannot tell where in the Results to look for it.
- The development stake (L70-75) is raised and then withdrawn: "Here we set one feature, symmetry, and train networks; we do not model development." I do not see what a developmental researcher gains from this paper.
- No sentence says which interpretation of the Grieves, Harland or Smith data is at risk, or which experiment would change, if the question stays open. I had to infer "who loses". In that sense the "who loses" sentence is partly missing.

## 3. Why a model

What the text says:

- Against animal experiments, L58-61: "no animal experiment can: a lesion removes the whole signal, changing the cues changes what the animal sees, and head-direction cells whose tuning follows the symmetry of a layout coexist in cortex with cells that break it \citep{jacob2017, zhang2022, lachance2024}."
- Against pure theory, L51-52: "Theory says which positions a learner cannot separate; it does not say whether a learner separates the ones it could." L105-106 backs this up: "Reaching the limit is not automatic: a transformer trained on the same views predicts them without separating partners even under the full heading (Supplementary Information)."
- The manipulation that only a model allows, L83-84: "The two single bits carry the same information about heading, with identical statistics, and differ only in how a half-turn changes them."
- Further control over experience and objective, L73-74: "A model in which every feature of experience can be set is a computational counterpart of controlled rearing." Also L85-87 (objective swap, silencing).

My assessment: the case is convincing for the matched bits. I cannot give a rat a one-bit heading signal of my choosing.

"No animal experiment can" (L59) is overstated. I could compare rooms rotated by 180 degrees with rooms rotated by 90 degrees. An axis-type signal, like the bidirectional retrosplenial cells that L84-85 cites, would merge the first pair and separate the second. That animal experiment partly separates the two properties. The Introduction gives no prediction of this kind for animal work.

## 4. The one contribution

In my own words: recurrent networks trained to predict their next view give one code to exactly the places their inputs cannot tell apart, so a head-direction input separates rotated rooms by whether it changes under the rotation, not by how much heading it carries.

I could reduce it to one sentence, but it took effort. The Introduction presents five results as equals (L96-117). The learning-transfer claim (L109-114) reads as a second contribution. The title leads with a third thing, the forced argument, which the text itself credits to Whitehead 1991 and Givan 2003 (L47-49).

## 5. What is new and what sounds already known

New to me:

- Two one-bit heading signals with matched statistics that differ only in how a half-turn changes them (L80-84). This is a clean dissociation that I cannot run in a rat.
- The claim that reaching the input-set limit is not automatic, because a transformer fails to reach it (L105-106).
- The claim that single-cell repetition scores report a fold in an arena with no symmetry (L63-66).
- Learning curves predicted from the frozen code "with nothing fitted" (L112-114). I do not know what "kernel theory" is, so I cannot judge how new this is.

Sounds already known, or forced:

- Identical inputs give identical states (L42-46). The text calls this perceptual aliasing (L47). The title leads with this point.
- A symmetry account of repetition already exists: "\citet{jeffery2023} relates repetition to the translational symmetry of the layout and the rotational asymmetry of the head-direction signal" (L57-58). A directional or self-motion account also exists (L55-56). The gap left is narrow: the split between information and transformation (L58-59).
- The axis-bit result in the half-turn arena ($0.501$, L98) and the exact fold under the axis bit and no heading (L100-101) follow from the argument at L42-46. They are guaranteed, not found. Only the flipped-bit side ($0.952$) and the match to the limit elsewhere are empirical.
- The lesion result follows from the same argument. With heading silenced, rotated rooms give identical inputs, so the networks must merge them. I predicted this before reading any result.
- Dependence of the map on the training objective was already shown in the base model (L52-54, Levenstein 2024).
- "transfers anything learned at one to the other, which helps when the two should be treated alike and costs when they should not" (L67-68) is generalization against interference. That is standard.

A mismatch with rats that a reviewer will raise:

- The model is all-or-none where the rats are graded. L111-112: "a value readout never separates translated rooms". But in the rats, L28-29: "A separate cohort of rats also took significantly longer to learn to tell the compartments apart in the parallel arrangement than in the radial one." Slower is not never. L32-33 says half of lesioned rats did learn. L119 admits that the networks fold more completely than rats do. Given that, "consistent with impaired learning in lesioned rats" (L19) is generous.

Prior work I expect a reviewer to raise. This list is from memory and I did not check it.

- Skaggs and McNaughton 1998: CA1 in two visually identical connected boxes, with partial repetition.
- Tanila 1999: place cells come to separate two identical environments with experience.
- Fuhs et al. 2005: two identical boxes in the same or opposite orientation, path integration against orientation. This is the closest older version of the translation-against-rotation contrast.
- Derdikman et al. 2009 (hairpin maze) and Carpenter et al. 2015 (grid cells go from local to global over days in two compartments). Possibly Wernle et al. 2018.
- Knierim, Kudrimoti and McNaughton 1995, and the cue-rotation literature from Taube onward, on how head-direction and place cells follow rotated landmarks.
- Leutgeb et al. 2005 and population-vector correlation in general. Experimenters already use population measures, so the claim "repetition is scored cell by cell" (L63) needs support.
- Stachenfeld, Botvinick and Gershman 2017. "Predictive map" in the title is their term for the successor representation, which is not this model.
- Whittington et al. 2020 (Tolman-Eichenbaum Machine).
- George et al. 2021 (clone-structured cognitive graphs) and, I believe, Raju et al. 2024 ("Space is a latent sequence"). These deal with aliased observations and, I believe, with repeated rooms.
- Recanatesi et al. 2021, and Gornet and Thomson 2024: predictive learning of views gives place-like codes.
- Cueva and Wei 2018, and Banino et al. 2018: recurrent networks for path integration.
- Bordelon, Canatar and Pehlevan 2020, and Canatar et al. 2021: kernel learning curves from the spectrum. I assume this is what "kernel theory" means.
- Ravindran and Barto 2002 on symmetries in decision problems (MDP homomorphisms).

## 6. Where I got lost

Each item is a sentence I had to read twice.

1. L1-2, the title: "Place-field repetition is what a predictive map must do when self-motion cannot resolve it: a cognitive map represents space only up to the symmetries self-motion cannot break". "It" has no clear referent. The title uses two map terms ("predictive map", "cognitive map"). It is two titles joined by a colon.
2. L7-9: "A head-direction signal reads the same in translated rooms and differently in rotated ones, but it also carries heading information, and a lesion removes both." To me a head-direction signal is heading information. "Also" made no sense until L58-59 and L83-84 explained the split between amount and transformation.
3. L10-12: "Two head-direction signals were single bits with identical statistics: one reports the axis faced, which a half-turn leaves unchanged; the other, which a half-turn flips, groups east with south." The sentence chains three clauses with a colon and a semicolon. "Groups east with south" means nothing to me until L82.
4. L14-15: "The networks map positions whose inputs coincide onto one place, exactly, and separate the rest as far as their inputs allow." "One place" can mean one location in the arena or one population state. In my field "place" means location.
5. L15-18: "This quotient fixes what can be learned: a value taught at one place spreads to exactly its partners, and rooms that share one code cannot be given different values, as kernel theory predicts with nothing fitted." "This quotient" has no antecedent in the abstract. I do not know what "kernel theory" predicts here, or what "nothing fitted" is contrasted with.
6. L30-32: "lesions of the lateral mammillary nuclei, which abolish the head-direction signal, left repetition across parallel compartments unchanged and restored it across radial ones". "Restored" implies that repetition was there before and was lost. In intact rats it was largely absent in the radial arrangement (L27-28).
7. L34: "It carries information about heading, and it changes when the room is rotated." In the head-direction literature, "changes when the room is rotated" reads as cue control: the cells rotate with the landmarks. That would make rotated rooms look the same, which is the opposite of what the authors mean. I think they mean that heading at corresponding spots differs between the rooms.
8. L47-49: "This is the perceptual-aliasing problem \citep{whitehead1991}, and in state-abstraction terms it is the statement that symmetry-related histories with identical futures are equivalent \citep{givan2003, shalizi2001computational}." "State-abstraction" is undefined. I could not tell what this second clause adds.
9. L54-55: "Theory also does not say which property of a signal matters when a signal is present." This seems to contradict L42-46, which says the property that matters is whether the symmetry leaves the signal unchanged. After this sentence I was unsure what was still open.
10. L63-66: "For measurement: repetition is scored cell by cell, and in our networks given an invariant head-direction signal, the single-cell scores of symmetry report a fold even in an arena that has none (Results), so a score of this kind cannot by itself show that a map gives two places one code." "Invariant", "fold" and "single-cell scores of symmetry" are all undefined at this point. "That has none" left me unsure whether "none" means no symmetry or no fold.
11. L73-75: "A model in which every feature of experience can be set is a computational counterpart of controlled rearing. Here we set one feature, symmetry, and train networks; we do not model development." The paragraph builds a developmental stake and then withdraws it.
12. L91-92: "the quotient $X/G$, where $G$ is the group of symmetries that the inputs leave unchanged." The relation reads backwards. I expected symmetries that leave the inputs unchanged. $X$ is not defined.
13. L92-94: "We measure the fold by orbit-phase decoding". For a hippocampal reader "phase" means theta phase. Nothing in the sentence says what "phase" means here.
14. L101-103: "Elsewhere, accuracy matches the fraction of partners the inputs distinguish to within $0.024$ on average across twelve combinations of arena and signal". I do not know what "the fraction of partners the inputs distinguish" is, or why it is below 1 when the flipped bit is present.
15. L103-105: "in the $C_4$ arena each signal falls to the floor of the group it leaves unchanged ($0.248$ against $0.250$ with no heading; $0.472$, under the ceiling of $0.5$, with the axis bit". The same kind of limit is called a "floor" and then a "ceiling" in one sentence.
16. L107-109: "trained to reconstruct its current view, which needs no memory, the same network performs within $0.005$ under every signal". Within $0.005$ of what: of each other, or of chance? "Performs" at which measure?
17. L109-111: "A value taught in one copy of an arena spreads to exactly the partners the signal cannot tell apart". "Copy of an arena" is a new term. I did not know if it means a room in a maze or a partner region in one arena.
18. L112-114: "kernel theory predicts the readout learning curves from the spectrum of the frozen code with nothing fitted". I could not parse "spectrum of the frozen code".

## 7. Terms used before definition

| Term | First sentence that uses it | Problem |
|---|---|---|
| predictive map | L1, "Place-field repetition is what a predictive map must do when self-motion cannot resolve it" | Never defined. In my field it means the successor representation of Stachenfeld et al. 2017, not a next-view predictor. The title also says "cognitive map" (L2) for the same thing. |
| self-motion | L1, title | The main networks get heading as a supplied input, not from self-motion (L122). The text also says "movement signals" (L43) and "head-direction signal" for related things. Three terms, unclear overlap. |
| rotated partner / partner | L13, "networks given the flipped bit told each position from its rotated partner" | Defined at L89, 76 lines later. |
| flipped bit | L13, same sentence | "Flipped" reads as a bit the experimenter flipped. The bit is described at L82 but not named there. |
| decoding accuracy | L13, same sentence | Decoding of what, by what? Explained at L93-94. |
| quotient | L16, "This quotient fixes what can be learned" | Defined at L92 with group notation. No plain-language version in the abstract. |
| value | L16, "a value taught at one place spreads to exactly its partners" | Never defined. I assume a reward value, as in reinforcement learning. |
| kernel theory | L17, "as kernel theory predicts with nothing fitted" | Never defined anywhere in the text I read. |
| state-abstraction | L48, "in state-abstraction terms it is the statement that symmetry-related histories with identical futures are equivalent" | Never defined. |
| invariant (head-direction signal) | L64, "in our networks given an invariant head-direction signal" | Never formally defined. I inferred from L81-82 that it means the axis bit. |
| fold | L65, "the single-cell scores of symmetry report a fold even in an arena that has none" | Defined at L90. |
| single-cell scores of symmetry | L65, same sentence | Never defined. I do not know which score (rotational rate-map correlation, field-position match, other). |
| egocentric views | L77, "We trained recurrent networks only to predict their upcoming egocentric views" | What a "view" is in a grid world is not said. |
| speed | L80, "Each network receives its speed and one of four head-direction signals" | Unclear whether the network gets any turning signal in the main runs. L122-123 suggests it does not. |
| $X$ | L92, "the quotient $X/G$" | Never defined. I assume the set of positions. |
| orbit-phase decoding | L93, "We measure the fold by orbit-phase decoding" | "Phase" is undefined and collides with theta phase. |
| the limit their inputs set | L100, "the networks reach the limit their inputs set, in both directions" | How the limit is computed is not said. |
| floor of the group | L104, "each signal falls to the floor of the group it leaves unchanged" | Undefined, and called a "ceiling" in the same sentence. |
| recruits | L107, "only prediction recruits the head-direction signal" | No measure of "recruit" is given. |
| copy of an arena | L110, "A value taught in one copy of an arena" | New term, never defined. |
| value readout | L111, "a value readout never separates translated rooms" | Never defined. |
| episodes | L112, "separates rotated rooms within $1$ to $8$ episodes" | Unit of training not defined. |
| spectrum of the frozen code | L113, "from the spectrum of the frozen code" | Never defined. |
| compartment networks | L114, "the compartment networks repeat their fields across translated rooms" | Understandable from L79, but not named there. |
| last entry | L120, "apart from a memory of the last entry that fades within three steps" | Entry into a room, I assume. "Steps" of what is not said. |

## 8. Would you read the Results?

Yes. The one reason: L63-66 claims that single-cell repetition scores can report a fold where the population code has none. That bears on how I score my own recordings, and I want to see the evidence. I note that the result is not among the five results the Introduction lists, so I do not know where to find it.

## 9. Scores (1 to 5)

| Criterion | Score | Justification |
|---|---|---|
| Motivation clarity | 4 | The question at L34-36 grows directly out of experiments I know, but L54-55 seems to contradict the argument at L42-46, so I was unsure what was still open after the forced part. |
| Clarity of the method's role | 4 | L58-61 and L83-84 make clear that the model can give two heading bits with equal information and different behaviour under rotation, which no rat allows, though "no animal experiment can" (L59) is overstated. |
| Density (5 = easy to read) | 2 | L24-61 read easily, but the abstract and the results paragraph (L96-117) pack numbers, group terms and undefined methods ("kernel theory", "spectrum of the frozen code") into long chains of semicolon clauses. |
| Abstract quality | 2 | It opens with the phenomenon and gives a clean contrast against chance, but it never states the question or the answer in words, and "quotient" and "kernel theory" appear with no definition. |
