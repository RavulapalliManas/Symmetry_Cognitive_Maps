# Cold read of draft v3: hippocampal systems neuroscientist

Reader profile: I record place cells. I know the remapping and head-direction literature. I know machine learning only as "a recurrent network trained on a task". Group theory is not my field.

I read only `coldread_draft_v3_input.tex` (title, abstract, Introduction), once. Line numbers refer to that file.

## 1. The open question

When the inputs could tell two symmetric places apart, what decides whether a learned map separates them: the amount of heading information, how the heading signal changes under the symmetry, or the training objective?

I found the question, but in three pieces. The broad version is at lines 29-30: "What decides whether a map learned from experience gives two places one code or two?" The next paragraph answers half of it at once ("Part of the answer is forced"). So the real question is the narrower one at line 45: "It does not say what a learner will separate when it could." The sharp, testable version arrives only at lines 52-54: "None separates how much a signal tells about heading from how it changes under the symmetry". That sentence is the question, and it sits in paragraph 3, phrased as a gap in other people's accounts.

The "amount of information" side reads like a straw man. I know of no one in the compartment literature who argues that the amount of directional information is what matters. The text gives no citation for that position (lines 46-47: "if the amount of directional information is what separates rotated rooms, a weaker heading signal should separate them less well").

The "three things" list at lines 45-50 is also weak. Its second item, "The learner might not use the signal.", is the outcome, not a cause. It also overlaps with the third item, the objective.

## 2. Why it matters

The paper states the stakes at line 58: "The answer matters for how maps are measured and for how they develop." Only one consequence is concrete:

> "In our networks, the single-cell score that correlates a cell's firing map with its own rotation reports symmetry even in an arena that has none, so a score of this kind cannot by itself show that a map gives two places one code (Results)."

That sentence tells me who loses: experimentalists like me who score repetition cell by cell. We could read one code into a map that has two. That is a real stake. The text gives no reason why the score fails, so I must take it on trust until the Results.

The development half does not say what goes wrong. Lines 62-68 list facts: head-direction cells mature first, sphere-reared rats, cue-card removal, and a cue card that "turns a box's twofold rotational symmetry into onefold". The paragraph never says what we get wrong about development if the question stays open. "Here we set one feature, symmetry." states a method, not a stake.

The text has the parts for a stronger stake but never writes it. The radial-compartment effect and the Harland lesion result have two candidate explanations (amount of heading versus how heading changes under the rotation). An animal experiment cannot choose between them. One sentence that says this would carry the paragraph.

## 3. Why a model

This is the best-handled part of the Introduction. Three passages carry it:

- Lines 52-55: "None separates how much a signal tells about heading from how it changes under the symmetry, and animal experiments cannot easily do so. A lesion removes the whole signal. Changing the cues changes what the animal sees as well."
- Lines 78-79: "The two carry the same single bit with identical statistics, and no animal can be given this pair while everything else is held fixed."
- Lines 80-81: changing the objective, "which no animal experiment can do".

What the model can do that an experiment cannot: give the learner two heading signals with identical information content that differ only in how a half-turn changes them. It can also swap the learning objective while it keeps the network and the inputs fixed. I believe both claims.

The text misses the obvious biological bridge. The axis bit (east-west versus north-south) behaves like a bidirectional head-direction cell. The flip bit behaves like a broadly tuned unidirectional cell. Lines 55-56 half-say this: "And head-direction cells whose tuning follows the symmetry of the layout coexist in cortex with cells that break it". But the text presents those cells only as an obstacle to experiments. Say outright that the axis bit models the bidirectional cells. A head-direction reader then sees at once why the manipulation matters.

## 4. The one contribution

In view-predicting networks, a heading signal separates symmetric places only if the symmetry changes it, whatever its information content; a view-reconstructing network ignores heading altogether.

That is two claims joined by a semicolon. The title and the last abstract sentence also carry two ("the symmetries of experience and the learning objective"). I could not reduce the paper to one claim. That is itself a finding about the draft.

## 5. What is new

Parts that sound new to me:

- The matched pair of one-bit signals with identical statistics that differ only under a half-turn. This is a clean dissociation. I have not seen it before.
- The claim that networks reach the limit the inputs allow across twelve arena-signal combinations (lines 100-102).
- The artefact in the single-cell rotation score (lines 59-61). For an experimentalist, this is the most useful item in the Introduction. It gets one sentence.

Parts that sound already known:

- "a learner cannot separate places that nothing in its experience distinguishes" (abstract, lines 5-6). This is perceptual aliasing. The field already accepts it.
- That the head-direction signal separates rotated compartments. Grieves 2016, Harland 2017 and Jeffery 2023 say this, and the paper cites them.
- That the objective decides whether a spatial map forms. The paper itself credits Levenstein 2024 with this (lines 48-50). So the third result reads as an extension, not a new idea.
- The axis-bit result (0.552). The paper says it comes out "as theory requires" (line 96). Then it is a check of the theorem, not a finding. This contradicts line 93: "Four results follow, and each could have come out otherwise."

Prior work I expect a reviewer to raise. These names come from my memory. I did not check them for this read.

- Skaggs and McNaughton 1998: place cells in two visually identical regions. This is the classic place-cell study of the problem.
- Tanila 1999: place cells came to separate two identical environments with experience. This bears directly on "what a learner will separate when it could".
- Carpenter, Manson, Jeffery, Burgess and Barry 2015: grid cells repeat across two identical compartments, then form a global map with experience. This is the development story the paper wants, measured in an animal.
- Jacob et al. 2017: bidirectional head-direction cells in dysgranular retrosplenial cortex, in a two-compartment rotated layout. This is the biological axis bit. Zhang 2022 and LaChance 2024 are cited, but Jacob 2017 is the original report.
- Knierim, Kudrimoti and McNaughton 1995 and 1998: how the head-direction signal anchors place cells.
- Boundary vector cell models (Hartley et al. 2000; Barry et al. 2006). My memory is that Spiers 2015 and Grieves 2016 used these models to explain repetition. A reviewer will ask what the trained network explains that a boundary vector cell model with a directional gate does not.
- Learned-map models that resolve aliasing: the Tolman-Eichenbaum Machine (Whittington et al. 2020), clone-structured cognitive graphs (George et al. 2021), the successor representation (Stachenfeld et al. 2017), and remapping as hidden-state inference (Sanders et al. 2020).
- Recurrent path-integration networks (Cueva and Wei 2018; Banino et al. 2018), because one control integrates angular velocity.
- Leutgeb et al. 2005 on rate versus global remapping, because the paper admits its networks show "none of the rate differences between repeated fields".

## 6. Where I got lost

1. Abstract, line 7: "Whether a learner will separate places that it could, and on how much heading, is not forced; lesions cannot tell, because they remove the whole signal." I read it three times. "and on how much heading" does not parse. "lesions cannot tell" does not say what lesions cannot tell. This sentence should state the question, and it is the hardest sentence in the abstract.

2. Lines 41-43: "Places related by a symmetry that leaves every input unchanged therefore cannot be told apart by any learner (Results, Theorem). This explains why translated rooms share a code when nothing else distinguishes them." My first objection as a place-cell person: rats walk between the compartments, and path integration registers a move of one room east. Fuhs 2005, which the paper cites, is about exactly this. A row of four rooms is also not exactly symmetric under a translation, because the end rooms differ. "when nothing else distinguishes them" hedges, but in the real experiments something else does distinguish them. The thought experiment at line 32 ("Imagine being placed in one of two identical rooms") removes the walk. The rats did not get that.

3. Lines 36-37 read against the results: "An ideal predictor needs to distinguish two histories only when they predict different futures". In a perfectly half-turn-symmetric arena, the two partners see the same future views. So an ideal view predictor need not separate them, even with the flip bit. Yet the networks separate them at 0.955. Either the networks do more than prediction requires, or I misread what they predict. The Introduction never addresses this. I may be wrong here. A reader who follows the theory paragraph will still ask.

4. Lines 98-99: "Whether it changes under the symmetry does, which is the same as whether it says anything about which partner the agent is at." The second clause makes the headline sound circular: a signal that tells you which partner you are at lets you tell the partners apart. If the point is less trivial than that, this sentence hides it.

5. Line 102: "The same holds for each subgroup in the $C_4$ arena: four-way accuracy is $0.275$ with no heading, against a limit of $0.25$, and $0.482$ with the axis bit, against $0.5$". "Subgroup" has no definition. I also cannot tell what "limit" means. If it is a ceiling set by the theorem, 0.275 is above it. If it is an expected value, "limit" is the wrong word. Line 101 has the same problem: "the limit set by what the inputs can distinguish".

Two near misses. The stakes paragraph (lines 58-70) changes topic four times. And line 68 ("a cue card turns a box's twofold rotational symmetry into onefold") uses symmetry vocabulary six lines before the text introduces $C_1$ and $C_2$.

## 7. Terms used before definition or explanation

| Term | First sentence that uses it | Problem |
|---|---|---|
| partner, rotated partner | Abstract, lines 9-10: "the flipped bit let networks tell each position from its rotated partner" | Defined only at line 84. |
| "a different single bit" | Abstract, lines 8-9: "another reported a different single bit, which a half-turn flips" | The abstract never says what the bit is. |
| full heading | Abstract, line 10: "almost as well as full heading" | I learn only at line 77 ("splits the four headings") that the agent has four headings. Rats have continuous heading. This design fact belongs early. |
| causal states | Lines 37-38: "the coarsest such partition of histories defines the causal states of a process" | Defined in the same sentence, but too abstractly for me to use. |
| group of transformations; starting distribution; belief about its state | Lines 39-41: "When an environment's dynamics, observations and starting distribution are invariant under a group of transformations, so is an agent's belief about its state" | No gloss for any of the three. "Belief" seems to have a technical meaning in machine learning that I do not know. |
| twofold and onefold rotational symmetry | Line 68: "a cue card turns a box's twofold rotational symmetry into onefold" | Used before $C_1$, $C_2$, $C_4$ appear at line 74. "Onefold symmetry" is an odd way to say "no symmetry". |
| $C_1$, $C_2$, $C_4$ | Line 74 | The bracketed gloss works. The letter C is never explained. |
| orbit, quotient space $X/G$ | Lines 85-87 | Defined. The gloss "the arena $X$ with each orbit collapsed to a point" is what I needed. "Quotient space" adds nothing for me. |
| many-to-one identification, with `\citep{montufar2014number}` | Line 88: "The fold is a many-to-one identification" | I do not see what this citation adds or why it is here. |
| orbit-phase decoding | Line 89 | Defined. The word "phase" is not explained. |
| the limit set by what the inputs can distinguish | Line 101 | Never defined. Ceiling or expected value? |
| subgroup | Line 102: "The same holds for each subgroup in the $C_4$ arena" | Never defined. I do not know which subgroups $C_4$ has. |

## 8. Would I read the Results?

Yes. The reason: the claim that the standard single-cell rotation score reports symmetry in an arena with no symmetry. My field measures repetition with that kind of score. The headline bit result alone would not pull me in, because it reads close to a restatement of the theorem.

## 9. Scores (1 = poor, 5 = excellent)

| Item | Score | Justification |
|---|---|---|
| Motivation clarity | 3 | The opening on the compartment data is excellent, but the testable question arrives in paragraph 3 and the stakes paragraph lists facts without a consequence. |
| Clarity of the method's role | 4 | The text says exactly what the model can do that a rat cannot; it loses a point because it never maps the axis bit onto bidirectional head-direction cells. |
| Density (5 = easy to read) | 2 | The theory paragraph stacks causal states, group invariance and belief states in four sentences, and the results paragraph (lines 93-108) carries 13 numerical values. |
| Abstract quality | 3 | The manipulation and the numbers are clear, but the question sentence does not parse, the second bit is never named, and the last sentence repeats the title. |
