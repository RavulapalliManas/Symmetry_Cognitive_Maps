# Cold read, draft v2: hippocampal systems neuroscientist

Reader: I record place cells. I know the remapping and head-direction literature. I know machine
learning at the level of "a recurrent network trained on a task". Group theory is not my field.
I read only the title, abstract, and Introduction in `coldread_draft_v2_input.tex`, once.

## 1. The open question

Which property of a directional signal decides which symmetry-related places a map merges: how
much the signal says about heading, or whether the signal changes under the symmetry?

I found the question, but in two places and in two forms. The abstract says "Accounts of these
results credit directional information without saying which property of it decides which places a
map merges". Paragraph 5 says it again, bundled with a second question: "Theory does not settle
what a network that has to learn its map will merge in practice, or which property of a signal
does the separating." I learn what the two candidate properties are only in paragraph 5: "But a
signal can differ both in how much it tells about heading and in how it changes under a symmetry,
and a lesion removes both at once." That sentence is the real statement of the question.

Problem: paragraph 2 seems to answer the question before paragraph 5 poses it. "Slide one room
beside the other, and heading reads the same in both. Turn one room relative to the other, and
heading reads differently between them." After that, I think I already know the answer. Heading
helps where heading differs between the rooms. So when paragraph 5 says the question is open, I
don't believe it.

## 2. Why it matters

The sentence that tells me: "If what a learned map can tell apart is set by the symmetries of the
experience it learns from, the enclosure is not a neutral container but one of the variables that
shape the map being measured."

It doesn't land, for four reasons.

- It names no one who is harmed and no conclusion that would be wrong. I can't tell which
  published result is confounded, or which analysis I should change.
- The same paragraph says experimenters "polarise with a cue". A cue card breaks the symmetry.
  So the standard cylinder or square box is not symmetric, and the stake seems to apply only to
  compartment mazes. The text says "This matters beyond compartment mazes" but does not show how.
- "The enclosure shapes the map" is old news in my field: geometric determinants of place fields,
  grid distortion in non-square boxes. The text does not separate the new part (symmetry decides
  merging) from the old part.
- The premise "a map is learned from experience" is softer than stated. Place fields appear on
  the first pass through a new box, then stabilize. The argument leans on "learned" without
  saying how much of the map is learned.

The one concrete stake I found is buried at the end of the results paragraph: "Single-cell
measures of symmetry, such as how well a rate map matches its own rotation, report folding even
in the C_1 arena, where none is possible, so we read folding from the population." If that is
true, it affects how my field measures field repetition. It belongs in the "why it matters"
paragraph, not in an aside.

## 3. Why a model

The text says this clearly. The abstract: "animal experiments cannot settle this, because a lesion
removes everything a signal carries at once." The Introduction: "a lesion removes both at once"
and "No animal can be given this pair."

I accept the logic for lesions. I push back on the scope.

- A lesion is not the only animal tool. You can change the environment instead of the animal.
  Two identical cue cards 180 degrees apart give an axis-only reference. Virtual reality lets you
  set what the visual heading cue reports.
- The brain may already carry a heading signal that a half-turn leaves unchanged. Bidirectional
  cells in dysgranular retrosplenial cortex (Jacob et al. 2017) fire along an axis in
  two-compartment environments. So "No animal can be given this pair" may be false in an
  unexpected way: the animal may already have both. This is the natural experimental test of the
  paper's prediction, and the text does not mention it.
- The model also lets you swap the training objective with everything else fixed ("We also
  changed the objective while holding the network and its inputs fixed"). No animal experiment can
  do that either. The text does not present it as a reason for the model.

## 4. The one contribution

In recurrent networks trained to predict upcoming views, symmetry-related places get the same
population code when the head-direction input is unchanged by that symmetry, even when that input
carries as much heading information as an input that separates them.

## 5. What is new

Sounds new to me:

- The matched pair of one-bit heading signals: same information, different behaviour under the
  half-turn. I have not seen this manipulation.
- Decoding accuracy that lands near the chance level the symmetry sets, in C_2 and C_4. I want
  the spread across the 10 networks before I accept 0.552 as chance.
- The claim that single-cell rate-map rotation scores report symmetry where none exists.

Sounds already known:

- The data in paragraph 1. All of it is published. The summary is fair, apart from Calton (below)
  and one wording mismatch: the abstract says "far less" repetition across rotated rooms, and the
  Grieves quote says "significantly less".
- The core logic. Paragraph 2's thought experiment is common sense. The text itself says Jeffery
  (2023) already "relates repetition to the translational symmetry of the layout and the
  rotational asymmetry of the head-direction signal." So the symmetry framing is not new. The new
  part is the dissociation, and the text must state it more sharply against Jeffery 2023.
- The "Theorem". "positions related by a symmetry cannot be told apart unless some signal in the
  agent's experience changes under that symmetry" reads to me as: if nothing tells A from B, you
  cannot tell A from B. I can't judge the math. A reviewer will call it tautological unless the
  text says what part is not obvious.
- The objective result. The text says "In the network we build on, whether a spatial map forms at
  all depends on the objective and on the movement signals" (Levenstein 2024). Result 3
  (reconstruction folds everything) then sounds like a corollary of the cited work.
- The headline result. "Whether it changes under the symmetry does, which is the same as whether
  it carries any information about which symmetric copy the agent occupies." Put that way, the
  finding is: a signal separates two rooms if it carries information about which room you are in.
  A reviewer will say that is true by construction.

Prior work I expect a reviewer to raise. This is from memory; I did not check any of it.

- Skaggs and McNaughton 1998. Two identical boxes in the same orientation, partial repetition.
  This is the original translated-rooms result, and the text does not cite it.
- Sharp, Kubie and Muller 1990. A cylinder with two identical cue cards 180 degrees apart, which
  is a C_2 arena in a rat. If I remember right, the fields did not show the twofold symmetry. A
  reviewer will ask why rats do not fold there and the model does.
- The reorientation literature in rectangular (180-degree symmetric) enclosures: Cheng 1986;
  Hermer and Spelke 1994; Julian et al. 2015; Keinath et al. 2017 (place-cell maps in disoriented
  mice make 180-degree rotation errors that follow the geometry). This is the closest animal
  evidence for "symmetry decides what the map can tell apart", and none of it is cited.
- Jacob et al. 2017. Bidirectional heading cells in dysgranular retrosplenial cortex. See
  question 3.
- Carpenter et al. 2015. Grid cells repeat across two identical compartments at first, then form
  a global map with experience. Animals seem to un-merge the rooms over time, probably by path
  integration through the corridor. That challenges the dismissal of the corridor ("in rats linear
  path integration 'appears easily overridden by visual landmarks'"). It also bears directly on
  "The model merges translated rooms more completely than rats do". The ten-step fade of the
  corridor trace is a fact about the model, not about the rat.
- Derdikman et al. 2009 (hairpin maze) and Singer et al. 2010 (path equivalence on a W-track).
  Both tie repetition to running direction.
- Calton et al. 2003. If I recall the paper, its title is about place-cell instability after
  head-direction lesions. The text cites it only for "Yet lesions of the same system leave
  place-field number, size, firing rate and sparsity unchanged in a cylinder polarised by a cue
  card". A reviewer who knows the paper will read this as selective. If the lesion did destabilize
  fields in the cylinder, then "The same loss matters in one environment and not in another" is
  too strong.
- Models that handle identical rooms through sequence context: clone-structured cognitive graphs
  (George et al. 2021), the Tolman-Eichenbaum Machine (Whittington et al. 2020), the successor
  representation (Stachenfeld et al. 2017), predictive-learning RNNs (Recanatesi et al. 2021). I
  don't know this area well. A reviewer will ask how the result differs from what these models
  predict.

## 6. Where I got lost

1. "We trained recurrent networks to predict their upcoming views and gave them two head-direction
   signals that carry the same single bit but change differently under the arena's half-turn
   symmetry." A half-turn reverses every heading. How can a heading signal be unchanged by it? I
   guessed later that one signal reports the axis (north-south versus east-west) and the other the
   direction. The text never says. Paragraph 6 repeats the claim ("one is unchanged by the
   half-turn and the other is not") and still gives no example. This is the central manipulation,
   and I can't picture it.

2. Paragraph 2 versus paragraphs 5 and 7. Paragraph 2 says "The difference has a simple source"
   and works out the answer. Paragraph 5 says the answer is unknown. Paragraph 7 then says
   "Whether it changes under the symmetry does, which is the same as whether it carries any
   information about which symmetric copy the agent occupies." I re-read all three to find the
   surprise. I still can't tell whether the authors expected result 1 or found it surprising.

3. "When an environment's dynamics, observations and starting distribution are invariant under a
   group of transformations, an agent's belief about its state is invariant as well." I lost the
   thread here. "Group", "invariant", and "belief about its state" are new to me, and the
   paragraph cites three theory papers in three sentences. After it, I didn't know what was left
   for the networks to show. Paragraph 5 answers that, but only in part.

4. "We say that a map folds when positions related by a symmetry land on the same population
   state, so that the population traces out a copy of the quotient space X/G (the arena X with
   each set of symmetry-related positions, an orbit, collapsed to a point) rather than of X; the
   fold is a many-to-one identification, not a fold singularity." Four new terms in one sentence:
   fold, quotient space, orbit, many-to-one identification. G is never defined. The "not a fold
   singularity" clause warns me off a term I have never heard. The first clause, "positions related
   by a symmetry land on the same population state", was all I needed.

5. How does "fold" relate to place-field repetition? Paragraph 1 is all single-cell repetition.
   Paragraph 6 defines folding on the population. Paragraph 7 then says single-cell measures
   "report folding even in the C_1 arena, where none is possible." So does the rat data in
   paragraph 1, which came from single-cell rate-map comparisons, measure folding or not? And which
   measure gives result 4, "the compartment networks repeat their fields across translated rooms"?
   If the single-cell measure is unreliable, the bridge from the model to the rat data is unclear.

## 7. Terms used before definition

- merge. First use: "Symmetry of experience decides which places a learned spatial map merges"
  (title). Never defined. The Introduction then uses "fold" for what seems to be the same thing.
  "Repeat", "shared one map", "cannot be told apart", and "identification" also appear. I want one
  term, tied to my field's term (repetition).
- half-turn symmetry. First use: "...change differently under the arena's half-turn symmetry."
  (abstract). The abstract has not yet said that the arena is symmetric.
- single bit (of heading). First use: "...two head-direction signals that carry the same single
  bit..." (abstract). Never explained. See 6.1.
- opposite maps. First use: "In a symmetric arena the two produced opposite maps..." (abstract).
  It means one map folded and one did not. "Opposite" suggests mirror images.
- symmetric image / symmetry image. "telling a position from its symmetric image" (abstract),
  then "its symmetry image" (paragraph 6). Two forms for one term.
- chance level those symmetries set. First use: "Each map merged the positions related by
  symmetries its signal left unchanged, close to the chance level those symmetries set."
  (abstract). I can't work this out from the abstract. The grammar is also backwards: the
  symmetries leave the signal unchanged, not the reverse. Paragraph 7 makes it harder: "the signal
  unchanged only by the half-turn gives 0.482 against 0.5" in a four-way decode, where chance is
  0.25. So the 0.5 there is a ceiling, not chance. I stalled on this.
- causal states. First use: "...the coarsest such partition of histories defines the causal
  states of a process" (paragraph 4). Defined in passing. I did not follow "coarsest partition of
  histories".
- group of transformations; invariant; belief about its state. First use: "When an environment's
  dynamics, observations and starting distribution are invariant under a group of transformations,
  an agent's belief about its state is invariant as well." (paragraph 4).
- Theorem. First use: "(Results, Theorem)" (paragraph 4). Cited as a result without saying what it
  adds to the three cited papers.
- C_1, C_2, C_4. First use: "...no symmetry (C_1), a half-turn symmetry (C_2) or a quarter-turn
  symmetry (C_4)" (paragraph 6). Defined in place. The notation is unfamiliar but usable.
- quotient space X/G; orbit; many-to-one identification; fold singularity. All in one sentence in
  paragraph 6 (see 6.4). G is never defined.
- orbit-phase decoding / orbit-phase accuracy. First use: "We measure it by orbit-phase
  decoding..." (paragraph 6). The procedure is explained. The word "phase" is not.
- four-way accuracy. First use: "...gives four-way accuracy 0.275 against 0.25" (paragraph 7). I
  inferred it.
- the network we build on. First use: "In the network we build on, whether a spatial map forms at
  all depends on the objective and on the movement signals" (paragraph 5). One sentence on what
  the Levenstein 2024 model is would help.

## 8. Would I read the Results?

Yes. The one reason: the claim that single-cell rate-map rotation scores report folding in an arena
with no symmetry. That bears on how my field measures repetition, and paragraph 2 does not predict
it. The headline result alone would not have pulled me in, because paragraph 2 already predicts it.

## 9. Scores

- Motivation clarity: 3. The data in paragraph 1 and the thought experiment in paragraph 2 are
  excellent, but the question comes after paragraph 2 seems to answer it, and paragraph 3 names no
  concrete harm.
- Clarity of the method's role: 4. "a lesion removes both at once" and "No animal can be given
  this pair" are direct; I take a point off because the claim ignores cue manipulations and
  bidirectional retrosplenial cells, and the objective swap is not sold as a model-only capability.
- Density (5 = easy to read): 3. Paragraphs 1 to 3 read easily, but paragraph 4 and the fold
  definition put three or more unfamiliar terms in each sentence, and paragraph 7 carries eleven
  numbers.
- Abstract quality: 3. It opens with data I know, gives accuracies next to chance, and states a
  limit honestly, but "single bit", "opposite maps", and "the chance level those symmetries set"
  are opaque, and "decides" in the title overclaims because the reconstruction result shows the
  objective decides too.
