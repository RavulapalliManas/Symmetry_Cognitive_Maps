# What a predictive map keeps: rules, demands and worlds

*Working document, 18 November 2026. Combines the Combined plan and World design tabs of "Extending the fold paper: what a predictive map keeps" with a review of how place-cell maps respond to geometry and to other demands. Where this file and the doc disagree, this file is newer.*

*Revised 18 November 2026 after the oracle build: corrected validation statement, side as the analysed latent, contrast sweep caveat, and three design constraints on the matched-information test (section 4.2).*

---

## Summary

The hippocampus can map almost anything: places, sound frequency, odour, time, goals, other animals and abstract spaces. A map that can represent anything raises two questions. What does it represent by default, when nothing in particular is asked of it? And what decides the rest?

Decades of recordings give a long list of things that change place-cell maps. These include boundaries and shape, repeated compartments, environment size, objects, rewards and goals, whether a context matters for the task, hunger and thirst, threat, other animals, and plain experience over days. Most of these findings have their own explanation: boundary vector cells for geometry, the successor representation for predictive skew, hidden-state inference for remapping, behavioural-timescale plasticity for over-representation. No one has proposed a single rule that predicts, before the animal enters the environment, which of these variables the map will carry, how strongly, and how soon.

This document proposes that such a rule exists and can be tested. It has two parts. First, a map trained by prediction keeps each hidden variable according to how much it pays for prediction, how soon after it is observed, and how reliably the senses deliver it. Second, when a variable has value for behaviour beyond its value for prediction, a second system, prefrontal cortex in the model, supplies it through a narrow channel. Internal states and intrinsic value enter the same accounting as two further sources of value. Over-folding, the network's loss of information its inputs contain, is the measurable gap that the first part predicts.

The document has seven parts:

1. The question.
2. What the literature already establishes about place-cell maps under geometry and demands.
3. Formal candidate rules with definitions.
4. How information, internal state and intrinsic value enter the model.
5. The worlds used to test the rules.
6. The experiments, each tied to a rule, a world and a dataset.
7. Novelty risks and the build order.

---

## 1. The question

**What decides which information a cognitive map keeps, and how does the brain get the map to keep what prediction alone would drop?**

Two bodies of work currently disagree. One treats the hippocampus as an ideal observer of hidden context. Remapping is inference about a hidden state ([Sanders, Wilson and Gershman, 2020](https://elifesciences.org/articles/51140)), and CA1 activates the context code that is optimal under the animal's prior ([Plitt and Giocomo, 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8893323)). The other keeps finding cases where the hippocampus ignores information the animal has. Fields repeat across parallel identical compartments even after long experience ([Spiers et al., 2015](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4400414/)). Codes for nearly identical trial types start merged and split over days of learning (Sun et al., 2025). The proposed rule says when each regime holds. The map looks Bayesian about a variable when that variable pays for prediction soon, and drops it when the payoff is delayed, unless something else makes it worth keeping.

The question matters to three communities:

- **Systems neuroscience** gets predictions about which contexts the hippocampus will separate, how fast, and how long a distinction stays decodable after the animal crosses a doorway.
- **Computational neuroscience** gets a normative account that is about learning, not only about an ideal observer, and says where learned maps fall short of Bayes.
- **NeuroAI** gets a statement about what recurrent agents and world models throw away under partial observability, with a law instead of an anecdote.

---

## 2. What is known: place-cell maps under geometry and demands

This section collects the findings any rule must reproduce. Each subsection says what was found, which existing account explains it, and how the proposed rule reads it. The subsections run from the most physical factors (boundaries) to the most internal (motivation and intrinsic value).

### 2.1 Boundaries and shape

The best-established determinant of place fields is the arrangement of boundaries. Stretching a familiar rectangular box along one axis stretches place fields along the same axis ([O'Keefe and Burgess, 1996](https://www.nature.com/articles/381425a0); [Lever et al., 2009](https://pmc.ncbi.nlm.nih.gov/articles/PMC2736390)). O'Keefe and Burgess explained most of their results with a model in which each field is a sum of Gaussian tuning curves, each oriented perpendicular to a wall and peaked at a fixed distance from it. That model predicted boundary vector cells, which were later found in the subiculum. Inserting a barrier there produces an extra firing field, and downstream place cells gain second fields as predicted ([Lever et al., 2009](https://pmc.ncbi.nlm.nih.gov/articles/PMC2736390)). With experience, plasticity in the boundary-to-place connections removes one of the doubled fields.

Geometry also distorts grid cells, which were once thought to be a universal metric. Grid orientation, scale, symmetry and homogeneity are strongly and permanently affected by enclosure shape. In a trapezoid the hexagonal pattern breaks and aligns to the walls ([Krupic et al., 2015](https://ukdri.ac.uk/publications/grid-cell-symmetry-shaped-environmental-geometry)).

The most quantitative test so far is the CA1 benchmark of [Lee, Keinath, Cianfarano and Brandon (Neuron, 2025)](https://sites.psych.ualberta.ca/NMSLab/wordpress/wp-content/uploads/2024/12/Lee-et-al.-2024.pdf). It compares model predictions with population structure across many geometric shapes, and models based on local boundary distance and direction predicted CA1 best.

Beyond flat arenas, place cells are sensitive to small changes in terrain slope ([Porter, Schmidt and Bilkey, 2018](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6282778/)). In a three-dimensional lattice, place fields are elongated along the axes of the environment ([Grieves et al., 2020](https://doaj.org/article/de863e0387ae41c4a8c5c95e252dcd33)).

**How the rule reads it.** Boundaries are where sensory input changes fastest as the animal moves. Touch and near vision change sharply at a wall, and far views change least in open space. A map shaped by prediction should therefore anchor to boundaries for the same reason a boundary model does. The rule makes a stronger claim, though: a distance between places computed from how different their predicted futures are should account for the same stretching and doubling. The Lee et al. benchmark is the test. If the predictive distance cannot match the boundary models there, the geometric part of the rule fails.

### 2.2 Repetition, compartments and connectivity

Repeated identical compartments are the case closest to the existing work. Fields repeat across parallel identical compartments, and this repetition did not diminish with extended experience ([Spiers et al., 2015](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4400414/)). They repeat in parallel but not radial arrangements (Grieves et al., 2016, *Hippocampus*). Lesions of the head-direction system cause repetition even in radial layouts (Harland et al., 2017).

In four identical boxes arranged in a square and joined by doors, rats' place cells coded location in a global frame, with a different map for each box and minimal repetition despite the repeated geometry. The cells did not respond to changes in connectivity or represent doorways differently ([Duvelle et al., 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7988036)). In mice, remapping across radially arranged identical compartments tracks a successor-representation similarity of each mouse's own paths (Pecirno and Keinath, bioRxiv 2024–2025).

On morphing tracks that change geometry but keep topology, place-cell activity stayed largely unchanged ([Dabaghian, Brandt and Frank, 2014](https://elifesciences.org/articles/03476)).

**How the rule reads it.** These cases differ in what tells the compartments apart and when that information pays:

- In Duvelle's boxes, global room cues were visible, so compartment identity reached vision on most steps and paid off immediately. The rule predicts little repetition, which is what was found.
- In parallel compartments, identity is available only through heading and path history and pays off late. The rule predicts repetition that persists, which is what Spiers found.
- Removing head direction lowers precision and should increase repetition, as Harland found.

The rule must also beat the successor-representation account on the Pecirno and Keinath data. The successor representation predicts merging by transition similarity; the rule predicts merging by payoff delay.

### 2.3 Scale: environment size and position along the hippocampus

Field size is not fixed. Along the dorsoventral axis, average field size grows from about 1 m dorsally to about 5.5 m ventrally, and ventral CA3 fields can span roughly 10 m ([Kjelstrup et al., 2008](https://www.bohrium.com/paper-details/finite-scale-of-spatial-representation-in-the-hippocampus/811915281508073473-7984)). Field size also grows with environment size.

On a 48-metre track, each neuron had its own propensity for forming fields at random along the track. Existing cells added fields as new track was explored, and new cells were recruited from the silent pool ([Rich, Liaw and Lee, 2014](https://www.its.caltech.edu/~jkenny/nb250c/papers/rich_14.pdf)). Each cell's propensity predicts its reward-related activity, and is preserved across environments and over months ([Lee et al., Cell 2020](https://www.janelia.org/publication/the-statistical-structure-of-the-hippocampal-code-for-space-as-a-function-of-time)). In bats flying in a 200-metre tunnel, most place cells fire in several locations and at varying scales ([Eliav et al., 2021, summarised here](https://aitopics.org/tag/navigating%20space)).

**How the rule reads it.** The prediction horizon sets a natural scale. A network predicting further ahead should form larger fields, so a range of horizons across units would give a dorsoventral-like gradient. Field propensity is a property of the cell, not of the environment, and is a reminder that heterogeneity in the network (unit gain, excitability) is a variable the model should not ignore.

### 2.4 Objects and landmarks

Local objects create their own coding. Some CA1 cells, landmark-vector cells, fire at a fixed distance and direction from local landmarks, and can carry that relationship from one landmark to another ([Deshmukh and Knierim, 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3869706)). In medial entorhinal cortex, object-vector cells respond equally to many objects at a given vector, whatever the objects' location or shape ([Høydal et al., 2019](https://link.springer.com/article/10.1038/s41586-019-1077-7)). Lateral entorhinal cortex fires relative to objects, while medial entorhinal cortex is only weakly influenced by them ([Deshmukh and Knierim, 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3203372)).

**How the rule reads it.** An object is a local feature that is precise and near. It changes the sensory stream sharply around itself and occludes what lies behind it. A predictive map should code position relative to it whenever doing so predicts the senses better than global position does. A landmark-vector code is exactly what a predictor needs when the same object-related view recurs at different global places.

### 2.5 Rewards and goals

With learning, place fields accumulate around reward locations (Dupret et al., 2010; Hollup et al., 2001). In virtual reality, a small dedicated population of reward cells is active near rewards in every environment, and keeps its identity even when the rest of the map remaps ([Gauthier and Tank, 2018](https://pmc.ncbi.nlm.nih.gov/articles/7023678)). Recordings across manipulated reward sites show a continuum from pure place cells to pure reward cells ([conjunctive reward–place coding study](https://par.nsf.gov/servlets/purl/10179655)).

Not everything about reward reaches place cells. In a two-goal task where rats clearly preferred the higher-value goal, goals were still over-represented by place fields but place cells were not modulated by goal value ([Duvelle et al., 2019](https://hal.archives-ouvertes.fr/LNC/hal-02042441v1)). Value may instead be integrated along the dorsoventral axis, with the intermediate hippocampus more critical for finding higher-value goals ([eLife 97114](https://elifesciences.org/articles/97114)).

The cellular mechanism best tied to over-representation is behavioural-timescale synaptic plasticity. It acts over seconds, stores whole sequences of places, and leads to over-representation of behaviourally important places such as reward sites ([Bittner et al., 2017](https://www.its.caltech.edu/~jkenny/nb250c/papers/Bittner-2017.pdf)).

**How the rule reads it.** Over-representation near goals has at least two sources that must be separated. The first is the policy: animals slow down, stop and spend time near goals, so the stream itself over-samples those places. A purely predictive map would over-represent them even with no notion of value. The second is genuine value routing. Duvelle et al. 2019 is a key constraint: over-representation without value modulation is what occupancy alone would produce. The model must therefore match occupancy before claiming value effects. This is a design rule for the experiments, not just a caveat.

### 2.6 Task relevance and context

When context is needed to solve the task, it is decoded more robustly from CA1, and remapping is strongest near reward ([Tarcsay et al., 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12840010/)). In Plitt and Giocomo's morph task, four mice that had to respond differently depending on morph value remapped like the group with frequent experience of the intermediate morphs. In Sun et al., mice had to remember a cue that predicted reward location, and their codes for otherwise identical trials became orthogonal over days. In primate hippocampus, the population code for space did not generalise across tasks, especially where task-relevant stimuli appeared ([Gulli et al., 2020](https://link.springer.com/article/10.1038/s41593-019-0548-3)).

**How the rule reads it.** These are the portion-two cases. A distinction with task value beyond its predictive value is kept or strengthened when the task demands it. Sun et al.'s mice had a task demand and their codes split. Spiers et al.'s foraging rats had none and theirs never did. The two results line up with the two parts of the rule.

### 2.7 Internal state: hunger, thirst and motivation

The same hippocampal neurons code differently when rats are hungry versus thirsty. The effect is strongest during contextual memory retrieval, when motivational state is needed to choose between remembered goals in the same places, and weak during random foraging ([Kennedy and Shapiro, 2009](https://pmc.ncbi.nlm.nih.gov/articles/PMC2705558)). Motivational shifts between hunger and thirst also change the content of awake replay (Carey, Tanaka and van der Meer, 2019, [Nature Neuroscience](https://dx.doi.org/10.1038/s41593-019-0464-6)). The hippocampus expresses receptors for hunger, thirst and stress signals, and hippocampal activity is sensitive to hunger state ([summarised in a 2021 study of ventral subiculum and hunger](https://www.biorxiv.org/content/10.1101/2021.11.05.467326v1.full.pdf)).

**How the rule reads it.** Internal state is a hidden variable from the map's point of view, delivered through interoception. Kennedy and Shapiro's pattern is exactly what the routing part predicts. Motivational state changes the map when it determines which action is correct (high task value), and barely changes it during foraging, when it predicts nothing about the senses and decides nothing. This is a clean, already-published test case.

### 2.8 Threat

Fear and threat reshape place maps. A conditioned freezing response was associated with CA1 remapping. A looming robotic predator encountered by hungry rats leaving a nest altered place-cell activity, and fear-induced remapping has been confirmed with imaging in mice ([review in Kong et al., 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8500711); [Kim et al., 2015](https://pubmed.ncbi.nlm.nih.gov/25891402/)). Only place cells synchronised with predator-responsive basal amygdala cells remapped significantly as risk escalated, and stimulating those amygdala cells was enough to cause avoidance and disrupt place fields ([Kong et al., eLife 2021](https://elifesciences.org/articles/72040v1)). The data from that study are on Dryad.

**How the rule reads it.** Threat state is a hidden variable with very high task value. It reaches the map through a channel from another structure, here the amygdala, as the routing part predicts for prefrontal cortex. Two clean tests follow. Only cells coupled to the threat channel should remap. Remapping should scale with how much threat changes the correct action, not with how much it changes the senses.

### 2.9 Other animals

In bats, 18% of recorded CA1 neurons were social place cells, encoding the position of another bat in allocentric coordinates, and about half of them were also ordinary place cells ([Omer et al., 2018](https://confluence.cornell.edu/download/attachments/89461995/Omer%20Science%20%28New%20York%20NY%29%202018-1.pdf?api=v2)). Danjo et al. (2018) reported similar cells in rats watching a demonstrator in a T-maze ([Nature Reviews Neuroscience summary](https://www.nature.com/articles/nrn.2018.12)). With a robot demonstrator, though, rat CA1 showed no shared self–other fields; robot behaviour only modulated the rat's own place fields ([Bos et al., 2019](https://pure.mpg.de/pubman/item/item_3221390_2/component/file_3487630/Bos_2019_MultiplexingOf.pdf)).

**How the rule reads it.** Another agent's position is a hidden variable. Its predictive value is high when the agent is visible and moving. Its task value is high when the agent's choice tells the observer where to go, as in observational learning. The rule predicts social place coding when either value is high, and the difference between conspecific and robot is a question about task value: what the observer can learn from watching.

### 2.10 Experience, time and drift

Maps change with experience even in a fixed environment. On tracks, fields expand backward against the direction of travel. The successor-representation account explains this as the map encoding expected future states ([Stachenfeld, Botvinick and Gershman, 2017](https://www.gwern.net/docs/rl/2017-stachenfeld.pdf)). Spike-timing plasticity acting on theta sweeps can learn a close approximation to it ([George et al., eLife 2023](https://elifesciences.org/articles/80663)).

New fields often form abruptly after a dendritic plateau ([Bittner et al., 2017](https://www.its.caltech.edu/~jkenny/nb250c/papers/Bittner-2017.pdf)). On a track, rats stopped about every seven seconds to scan landmarks, and cells active during a scan often had a new field at that spot on the next lap ([Monaco et al., 2014](https://neurosciencenews.com/memory-hippocampus-environment-neuroscience-960/)).

Over weeks, the cells representing a familiar environment change from day to day ([Ziv et al., 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3784308)). Drift occurs even in stable multisensory environments (Climer et al., Nature 2025).

**How the rule reads it.** Backward expansion is what a predictor learns. Abrupt formation after a scan is what one expects if sampling distal cues during stops is when position information arrives. Drift gives a new test. Parts of the code that no source of value constrains, neither prediction nor task, should drift fastest, and parts that carry high value should be most stable.

### 2.11 Intrinsic value, curiosity and information

Animals seek information for its own sake. Mice will pay for information that brings no extra reward, and its value is reflected in orbitofrontal cells ([Columbia Zuckerman Institute summary](https://zuckermaninstitute.columbia.edu/node/6245)). A 2025 preprint proposes that the hippocampus acts as an epistemic forager, with both expected reward and expected information gain setting the priority of replay ([HAL 05358712](https://hal.sorbonne-universite.fr/hal-05358712v1)).

For internal states, homeostatic reinforcement learning gives a normative account. Primary reward is defined as reduction in the distance between the internal state and its setpoint, and seeking reward becomes equivalent to keeping physiological stability ([Keramati and Gutkin, 2014](https://doaj.org/article/6665c525c9c94da2a1505fcac1b89f48)).

Closest to this project, [Du, Halawa, Efremov, Peyrache, Levenstein and Richards (2026)](https://msurjonline.mcgill.ca/article/view/437) used a predictive RNN with hippocampal-like activity as the basis for a curiosity-driven, reward-free reinforcement-learning agent. That is the Levenstein lab's line, and it overlaps with the curiosity policy planned here.

**How the rule reads it.** Information and intrinsic value add a third kind of value to the accounting, alongside predictive and task value. Epistemic value is how much resolving a hidden variable would reduce the learner's uncertainty about the world. It acts in two places. It shapes the policy (curiosity changes where the agent goes and so changes the stream), and it may also act on what the map keeps, if the agent learns which distinctions are worth resolving. Section 4 sets out how to separate the two.

### 2.12 What no existing account does

Each finding above has an explanation:

- **Boundary vector cells** explain geometry, but not reward, state or threat.
- **The successor representation** explains predictive skew and some reward effects, but not internal-state effects or why some distinctions are never made.
- **Hidden-state inference** explains remapping as Bayesian, but not the cases where the map falls short of Bayes.
- **Behavioural-timescale plasticity** explains how fields form, but not which fields should form.

What is missing is a rule that takes the environment, the senses, the movement policy and the animal's demands as input and predicts which variables the map carries, how strongly and how soon. The rest of this document proposes one and says how to test it.

---

## 3. Candidate rules, stated formally

### 3.1 Definitions

A **world** is a tuple of layouts, declared hidden variables $z_1, \dots, z_K$, sense channels $c$ with known emission models, an action set, and a movement policy $\pi$. Hidden variables include position and heading, and every latent declared in the world's registry: which room, which trial type, where water is, whether a threat is active, the internal state, the position of another agent.

For each hidden variable $z_i$, the oracle computes eight quantities before training, under the same policy the network will be trained with.

- **Bound** $B_i$: the ideal observer's posterior probability on the true value of $z_i$, averaged over the stream. This is the Bayes decision accuracy of the ideal observer, the most the map could know.
- **Information** $I_i$: the mutual information $I(z_i;\text{history})$ in bits. It is computed from the same posteriors as $B_i$: the entropy $H(z_i)$ minus the mean posterior entropy. It is a different quantity from $B_i$.
- **Predictive value** $V^{\text{pred}}_i(k)$: the expected reduction in $k$-step prediction loss from knowing $z_i$. It is the loss of the Bayes predictor with $z_i$ reset to its prior, minus its loss with the full posterior.
- **Delay** $D_i$: the distribution of the number of steps from the last observation that moved the posterior on $z_i$ to the next step at which $z_i$ changes the optimal prediction. This is how long the variable must be held before it pays.
- **Precision** $P_{i,c}$: the discriminability (d′) of $z_i$ from one observation in channel $c$.
- **Task value** $V^{\text{task}}_i$: the decision-theoretic value of information. It is the expected return of the best policy that can condition on $z_i$, minus the best policy that cannot.
- **Epistemic value** $V^{\text{epi}}_i$: the expected reduction in the learner's uncertainty about the world from resolving $z_i$. In practice it is the drop in disagreement across an ensemble of world models, or the information gain about environment parameters.
- **Homeostatic drive**, for internal states only: with internal state $h_t$ and setpoint $h^*$, drive is $d(h_t) = \lVert h^* - h_t \rVert$ and primary reward is $r_t = d(h_t) - d(h_{t+1})$, following Keramati and Gutkin. The internal state is itself a hidden variable for the map, delivered through interoception.

On the network side, six quantities are measured:

- **Retention** $R_i(t)$: how well $z_i$ can be decoded from the hidden state at time $t$. Retention is the held-out accuracy of a decoder. Decodability shows that the information is present in the hidden state, not that the network uses it. A claim of use needs an intervention.
- **Normalised retention** $\rho_i = (R_i - F_i)/(B_i - F_i)$ and **aliasing gap** $G_i = 1 - \rho_i$. Here $R_i$ is the network's held-out decoder accuracy and $B_i$ is the ideal observer's accuracy on the same steps. $F_i$ is the accuracy of an observer that uses only the current input. Both accuracies are scaled between this memoryless floor and the ideal-observer ceiling, so the gap has no units. Over-folding is a positive gap for a variable whose bound is high.
- **Half-life** $\tau_i$: how fast retention decays after the last informative observation.
- **Split time** $T_i$: the training step at which $z_i$ first becomes decodable above chance.
- **Field density** $\rho(x)$ and the occupancy-matched density $\tilde\rho(x)$: density divided by the density expected from occupancy alone.
- **Drift rate** $\delta_j$: for unit $j$, how fast its tuning changes across checkpoints once the loss has plateaued.

### 3.2 The rules

Each rule is stated as a testable hypothesis, with the evidence that motivates it and the result that would refute it.

**R1. Geometry sets the default metric through prediction.** With no demands beyond prediction, the map's population geometry follows a predictive distance between places: how different their predicted futures are, given the senses and the policy. Boundaries dominate this distance because they dominate sensory change.

- *Motivated by:* O'Keefe and Burgess; Lever et al.; Krupic et al.; Grieves et al. 2020.
- *Refuted if:* boundary-vector models beat the predictive distance on the Lee et al. benchmark.

**R2. Retention follows value, delay and precision.** The aliasing gap and the half-life of a hidden variable are set by its predictive value, its delay and its precision. The gap shrinks with value and precision, and grows with delay. When delay is near zero, the gap closes and the map looks Bayesian (Plitt and Giocomo). When delay is long, the gap stays open (Spiers et al., parallel compartments).

- *Refuted if:* at fixed delay and bound, retention does not change with predictive value. In that case the effect is a delay limit, not economy.

**R3. Development follows the same quantities.** Over training, hidden variables split from merged codes in an order set by the same quantities: high value, short delay and high precision first. Each split is a step in the loss curve.

- *Motivated by:* Sun et al.'s learning-driven orthogonalisation; Carpenter et al.'s local-to-global grid maps.
- *Refuted if:* split order is unrelated to the computed quantities.

**R4. Density follows occupancy unless value is routed.** In a prediction-only map, occupancy-matched field density $\tilde\rho$ is flat near goals. Over-representation in raw density comes from the policy. Occupancy-matched over-representation appears only when a controller routes task value into the map.

- *Motivated by:* Duvelle et al. 2019 (over-representation without value modulation); Gauthier and Tank (reward cells that keep their identity across contexts).
- *Refuted if:* a prediction-only network with matched occupancy shows over-representation at goals.

**R5. The routing rule.** A controller trained on reward writes into the map the hidden variables whose task value exceeds their predictive value, roughly in order of that gap, through a narrow channel. Variables that prediction already pays for are left alone. Internal state, threat and another agent's position are routed under the same rule.

- *Motivated by:* Kennedy and Shapiro (state matters only when needed); Tarcsay et al.; Ito et al. 2015 (splitter coding needs the reuniens channel); Kong et al. (only amygdala-coupled cells remap under threat).
- *Refuted if:* a single network of equal size trained on both losses routes the same variables just as well (the circuit claim fails), or if routed variables are unrelated to the task-minus-predictive gap.

**R6. Unconstrained parts of the code drift.** After learning, units whose tuning carries little predictive or task value drift fastest, and units carrying high value are most stable.

- *Motivated by:* Ziv et al.; Climer et al. 2025.
- *Refuted if:* drift rate is unrelated to the value carried.

**R7. Epistemic value acts mainly through the policy.** Curiosity changes what the map keeps mainly by changing the stream: where the agent goes and when it stops and scans. Once occupancy and sampling are matched, epistemic value has little direct effect on retention.

- *Refuted if:* with matched streams, a curiosity-driven agent still retains high-epistemic-value variables better. That result would be the more interesting outcome, because it would mean the map itself is shaped by what is worth learning.

### 3.3 How the rules relate

R1 to R3 are the first part of the account (prediction alone). R4 and R5 are the second part (value routed in). R6 is a consequence of both, and R7 marks the boundary between them.

The same seven per-variable quantities feed every rule. That is the sense in which this is one account and not a list. Given a world, compute the quantities. They should predict:

- the geometry (R1)
- what is kept and for how long (R2)
- in what order it is learned (R3)
- where fields concentrate (R4)
- what a controller must add (R5)
- what is stable (R6)
- how curiosity enters (R7)

---

## 4. Information, internal state and intrinsic value in the model

This section answers how "information" and "intrinsic stuff" should be studied without becoming vague.

### 4.1 Information is not the variable; its value and timing are

The rooms already show that bits alone do not decide what is kept: the inputs carry the full room identity and the network drops it. The claim is therefore that information is kept according to what it is worth and when it pays. There are three kinds of worth, with three different sources:

1. **Predictive value.** Worth to the predictor, from the senses.
2. **Task value.** Worth to behaviour, from reward.
3. **Epistemic value.** Worth to learning, from uncertainty.

Each is computed by the oracle per hidden variable, so the three can be varied independently in designed worlds.

### 4.2 The matched-information test across senses

The cleanest test of "information is not the variable" gives the network the same hidden variable, carrying the same information, through different senses. Only timing and precision change between conditions.

Room identity is delivered through exactly one route per condition:

- a brief doorway cue seen on entry
- a lagged cue, seen a set number of steps before the exit and out of view when the payoff arrives
- a room-specific floor texture felt on every contact
- a room odour that is sampled intermittently and lingers after leaving
- path integration alone

Channel noise is calibrated so the ideal observer ends a typical visit with the same posterior on room identity in every condition. If retention follows the delay to payoff, which the oracle computes before training, R2 holds. If retention is the same across conditions, the rule is wrong.

Three design constraints came out of building the oracle:

1. **The payoff view is itself a cue.** In a physical world, the view that makes room identity useful also reveals it, and so does the view on entry. So the door leads to a randomly chosen room, and every visit starts with room identity unknown. This is equivalent to an experimenter placing the animal in a randomly chosen compartment.
2. **The cue must be out of view at the payoff.** A cue seen at the moment of payoff needs no memory, so the short-delay control is a lagged cue. Sweeping the lag in one modality gives the cleanest test of R2: information, modality and bound stay fixed while only the delay changes.
3. **Cues are inputs, not prediction targets.** Otherwise predicting the cue itself would add a payoff that differs by route.

### 4.3 Internal state as a hidden variable

Hunger and thirst enter as interoceptive inputs whose values drift and are reset by eating and drinking. For the predictive map, internal state is a hidden variable like any other. Its predictive value is high only if internal state changes what the agent senses next, for instance through where it goes. Its task value comes from homeostatic reward.

The twin of Kennedy and Shapiro's experiment is a world with two resources, food and water, at different places. It runs in two task conditions:

1. **Foraging.** Resources are everywhere, so state does not decide the action.
2. **Contextual retrieval.** The same place offers food on one route and water on another, so state decides the correct choice.

R5 predicts that state changes the map strongly only in the second condition, and that the change arrives through the prefrontal channel.

### 4.4 Threat and other agents

Threat state and another agent's position are declared hidden variables in the foraging world. Threat is introduced as a predator that appears near food and pursues the agent in line of sight, as in ForageWorld. The test follows Kong et al.: only units coupled to the threat-carrying channel should remap. Remapping should scale with the threat's task value (how much it changes the correct action), not with its sensory salience.

Another agent is introduced last. A demonstrator whose choice predicts reward has task value; a moving object with the same appearance but no predictive link to reward does not. That contrast is the twin of the conspecific-versus-robot difference.

### 4.5 Epistemic value: separating policy from map

Curiosity is implemented as an intrinsic reward for prediction error or ensemble disagreement, driving the movement policy. To separate R7's two routes, each curiosity-trained network is paired with a yoked prediction-only network trained on exactly the same stream. Any difference between the two maps is then due to epistemic value acting on the map itself, not on the stream. This yoked design is the methodological core of the intrinsic-value question, and it is what keeps the work distinct from curiosity agents built on predictive RNNs (Du et al., 2026).

---

## 5. The worlds

Every world comes from one generator with one interface, so the rules can be carried from the simplest gridworld to the foraging world unchanged.

### 5.1 What every world provides

A world is six things produced together, and every analysis reads from the same six.

**A layout generator.** A family of layouts with named parameters (room count and arrangement, compartment size, door positions, wall cues and their contrast, floor relief and texture, odour marks, objects). Every world is generated from a seed and parameters, so any training world can be rebuilt exactly. Randomness goes into layouts and cue placement, never into per-cell pixel noise (see 5.2).

**A registry of hidden variables.** Every latent is declared by construction, with its values, prior and dynamics. Nothing counts as a hidden variable unless it is in the registry. This is what keeps rich worlds analysable.

**Sense channels with known emission models.** Each channel maps the true state to an observation with a stated noise model and can be switched off or degraded on its own. All channels are generated from the same scene, so the senses agree with each other as they do for an animal.

**An action set and efference copy.** Turns and moves in the gridworld; continuous velocity and rotation in the arena. The network always receives the action taken.

**A movement policy.** It is treated as part of the world because it decides the stream (5.4).

**An oracle.** For every step of every trajectory, the oracle records:

- the true value of each hidden variable
- the ideal observer's posterior
- the lag since the last informative observation
- the step at which the variable next changes the optimal prediction

It also computes the per-variable quantities of section 3.1 before training.

### 5.2 Natural statistics: what the network can learn from

A predictive network learns the part of its input it can predict from what it has seen and done, and averages the rest. If wall colours are drawn independently per cell, or redrawn every episode, almost nothing in the next view can be predicted. The best the network can do under squared error is output the average colour, which is what you observed. With frozen but uncorrelated textures the predictable part exists but is tiny next to the unpredictable variance, and a small network spends its capacity on noise.

"Natural" is therefore a set of statistics, measured and reported for every sense in every world:

1. **Correlation length along the path.** How far the agent must move or turn before what it senses decorrelates. Natural images have power falling roughly as $1/f^2$ with spatial frequency, with more power at horizontal and vertical orientations than oblique ones ([Torralba and Oliva, 2003](https://people.eecs.berkeley.edu/%7Eefros/courses/AP06/Papers/torralba-network-03.pdf)). That combination gives predictable structure at every scale of movement.
2. **Predictable fraction.** The share of next-step variance the ideal observer can predict from history and action. If it is too high the task is trivial; if it is too low the network learns the mean. Worlds are tuned into a middle band, and the band is reported.
3. **Place discriminability.** How different the senses are at distant places. This is the bound seen through one channel, and it is where symmetry and aliasing live.
4. **Contrast and feature distributions.** Natural scenes have sparse, heavy-tailed contrast and edges. Mouse-view footage shows a dark-contrast bias and richer colour contrast above the horizon than below ([Qiu et al., 2021](https://repository.cshl.edu/id/eprint/41501/)).
5. **Stability.** Which features persist across visits (walls, distal cues) and which change (objects, odours, lighting). Only stable features can carry place; changing ones are declared as hidden variables if they matter.

These descriptors connect scenes to the rules. Correlation length and discriminability set each channel's precision. Where the discriminating features sit (at doorways, on walls, on the floor, far away) sets the delay. Designing scenes is designing the quantities the paper is about.

Laboratory arenas have their own statistics: matte walls, one cue card, curtains. The data-matched worlds use laboratory statistics so the comparison with recordings is fair. The foraging world uses habitat statistics fitted to rodent-view footage.

### 5.3 The senses

Each channel is specified by what it depends on, when it is informative, and how precise one observation is. These are the quantities the rules use.

**Vision: far, wide, blurry.** Rats have laterally placed eyes and a panoramic field extending in front, above and behind the head. In freely moving rats the eyes keep the two monocular fields overlapping above the animal ([Wallace et al., 2013](https://www.cns.nyu.edu/~tony/vns/readings/wallace-etal-kerr-2013.pdf)). Each eye collects about 200 degrees, so binocular overlap is small. Pigmented rats resolve gratings up to about 1 cycle per degree ([Prusky et al., 2002](https://refinementdatabase.org/publications/variation-in-visual-acuity-within-pigmented-and-between-pigmented-and-albino-rat-strains/)).

The render is sampled finely enough for 1 cycle per degree and blurred to that acuity. It then passes through the fixed, non-learned encoder agreed in October: centre-surround and oriented filters at a few scales, pooled into a few hundred features. The encoder keeps the upper and lower fields separate, since the lower field sees the floor and the upper field sees distal cues. Colour has two channels, green-like and UV-like, following rodent dichromacy (Qiu et al., 2021). In the laboratory twins, colour can be switched off as a control.

**The scene has four layers, and each kind of feature does a different job:**

- **Distal cues** are far and stable. They carry heading and coarse position. Removing them is what turns Duvelle's distinguishable boxes into aliased ones.
- **Walls** are near. Their textures come from a generator matched to natural statistics, with cue cards and doorway marks placed on top; those positions set the delay of any latent they reveal.
- **The floor** is seen in the lower field and felt through touch: texture, relief and ridges.
- **Objects** occlude and produce parallax, so they carry position relative to themselves. They are the natural test of landmark-vector coding (section 2.4).

**Geometry decides what a feature tells.** The same feature means different things depending on its distance and placement:

- A far feature is informative on most steps, but only about heading.
- A near wall texture is informative about position, but only when it is in view.
- A doorway mark is informative only at the doorway.

So the arrangement of features in depth sets each latent's precision and delay. Changing geometry with features fixed, and changing features with geometry fixed, are two separate knobs, and both are swept.

**Gridworld and arena versions.** In the gridworld, the eye casts a fan of rays across the panoramic field. Each ray returns wall texture and distance, with blur growing with distance, and a ring of distal cues sits outside the arena at effectively infinite distance. In the arena, the same scene is rendered at rat eye height as walls with height (2.5D), so occlusion and parallax are real. Full 3D is left for the rearing project.

**Touch: near, precise, only on contact.** Rats have about thirty macrovibrissae per side ([Towal et al., 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3072363)). They use them to identify texture and localise objects within a few centimetres. They sweep them at 4–12 Hz during exploration ([Hill et al., 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC6670594)), follow walls, and dab the snout on the ground. Reach is long to the sides and below but short in front of the nose ([Hobbs et al., 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4706419)).

The touch channel is a small contact array reporting distance within reach, surface orientation, roughness and slope. Yaw relative to a wall comes from the difference between left and right contacts. Touch is precise but local, and its information rate depends on how often the agent is near surfaces, which ties it to wall-following.

**Smell: slow, intermittent, lingering.** Rats breathe at 1–3 Hz at rest and sniff at 4–12 Hz when exploring ([review](https://pmc.ncbi.nlm.nih.gov/articles/PMC4887653)). During exploration, sniffing and whisking are phase-locked one-to-one ([Ranade, Hangya and Kepecs, 2013](https://pubmed.ncbi.nlm.nih.gov/23658164/)). The smell channel is a concentration field with diffusion and decay, sampled at sniff times, with receptor adaptation. There are three kinds of source:

- **Room marks:** a stable odour throughout a compartment, used in the matched-information test.
- **Food plumes:** intermittent packets, as in [Singh et al. (2023)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10601839/), used in the foraging world.
- **Self-deposited marks:** an optional trace of the agent's own path.

**Self-motion: always present, drifts.** Linear and angular velocity, with noise that grows with speed and a slow bias, so that integrated position drifts realistically. Head scans give angular signal with no translation.

**Head direction.** The existing conditions are kept: full, one-bit and n-fold harmonic, noisy, absent, and staged (starting noisy and sharpening). In the arena, head direction can instead be integrated from self-motion and corrected by landmarks, which allows cue-conflict experiments.

**Interoception.** Hunger, thirst and fatigue are internal inputs on rung four and in the Kennedy–Shapiro twin.

### 5.4 Trajectories: natural movement

The trajectory decides the stream as much as the scene does. A uniform random walk gives the wrong delays and the wrong sampling. Rat exploration is structured at three timescales, and the movement model reproduces each.

**Moment to moment.** Speed and turning are smooth random processes. RatInABox models them as Ornstein–Uhlenbeck processes fitted to rat open-field data ([RatInABox](https://pypi.org/project/ratinabox/1.0.1)). Its defaults are a Rayleigh speed scale of 0.08 m/s with a 0.7 s coherence time, a rotational-velocity coherence time of 0.08 s, and a thigmotaxis parameter of 0.5 ([parameter table](https://elifesciences.org/articles/85274/figures)).

**Seconds: progressions, stops and scans.** Paths divide naturally into progression segments and lingering stops ([Drai et al. method, as described in Kafkafi et al., 2001](https://www.tau.ac.il/~ilan99/see/pubs/2001_Natural%20segmentation%20of%20the%20locomotor%20behavior%20of%20drug-induced%20rats%20in%20a%20photobeam%20cage.pdf)). Lateral head scans during stops sample distal cues and precede new place fields (Monaco et al., 2014). Stops and scans shape delays, so they must be in the model.

**Minutes: home base and round trips.** In open spaces rats set up a home base and make slow, circuitous outward trips with stops and fast return trips ([summary](https://pmc.ncbi.nlm.nih.gov/articles/PMC187586)). The probability of returning home grows with the number of stops already made on the trip ([Dvorkin, Benjamini and Golani, 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC2265485)). A home base is also the natural anchor for testing whether home is over-represented.

The movement model is hierarchical:

- a state machine for the home-base level (at home, outward tour, return)
- within it, a progression-or-stop process with head scans during stops
- underneath, the fitted smooth processes

Parameters are fitted to tracking from the comparison datasets where available, so that each twin's movement matches its own animals. In the gridworld, continuous trajectories are generated and then discretised into moves, turns and stays: a stop becomes repeated stay actions and a scan becomes turns in place.

Trajectories are generated online during training, batch by batch, which allows curiosity and reward-driven policies to replace the generator without changing anything else. Each policy is reported with its movement descriptors and with what it does to the oracle's quantities. A policy that stops at doorways changes every room latent's delay.

The five policies, from simplest to richest:

1. **Random walk.** The baseline.
2. **Rodent-like.** The default for everything new.
3. **Turning bias.** Breaks mirror symmetry without changing the world.
4. **Curiosity.** Prediction error or ensemble disagreement as intrinsic reward.
5. **Reward-driven.** The prefrontal module's policy.

Any comparison between worlds holds the policy fixed. Policy is varied deliberately only where it is the variable.

### 5.5 Continuous time

**The world.** The arena runs at a fine time step (RatInABox's default is 10 ms). Each sense is sampled at its own rhythm:

- **Vision:** continuously.
- **Touch:** in whisk cycles during exploration.
- **Smell:** at sniff times.
- **Self-motion:** continuously.

Between samples a channel either holds its last value or reports nothing, and both encodings are tested. Delay is then measured in seconds, and arena twins can be compared with animal data in seconds since the doorway.

**The network.** A leaky rate network with time constant τ, integrated with a step much smaller than τ, predicting the senses Δ ahead (about 100–500 ms). Three checks apply:

1. **Step-size convergence.** Results must not change when the integration step is halved.
2. **Matching to the discrete network.** One discrete step is matched to a (τ, Δ) pair, and the core results are compared across the two.
3. **Training horizon in seconds.** Backpropagation through time is truncated at a fixed duration, not a fixed number of steps.

The continuous-time network is a robustness variant, alongside the GRU and different network sizes. The rules are stated and fitted on the discrete network.

### 5.6 The ladder of worlds

Each rung changes one kind of thing, and the rules are fitted low and tested unchanged higher up.

**Rung one: the existing gridworlds, made exact.** This rung uses the existing open arenas, annulus, translated and rotated rooms, graded-cue sweep and junction-contrast sweep. It adds a mirror arena and a rectangle with uninformative head direction. The oracle is exact. This rung carries R1–R3 and the deciding run.

**Rung two: the same layouts with several senses.** Touch, smell and self-motion are added, and the oracle stays exact. This rung carries the matched-information test (4.2), the ridged-floor terrain condition and the Kennedy–Shapiro twin (4.3).

**Rung three: the continuous arena.** It is built on [RatInABox](https://elifesciences.org/articles/85274) with the senses of 5.3 added. The oracle is a particle filter. This rung carries the data-matched twins (5.7), graded geometry on the Lee et al. layouts (R1), movement as a source, and the first two-module runs on alternation mazes (R5).

**Rung four: the foraging world.** It is built on the ForageWorld template ([Simmons-Edler, Badman, Rajan et al., 2025](https://arxiv.org/pdf/2506.06981)), a Craftax extension with food, water, predators that pursue in line of sight, and hunger, thirst, fatigue and health to manage. Three changes are made: the symbolic view is replaced by the rodent-like channels, every latent is declared, and a home burrow is added.

Demands are added one at a time:

1. A water source moving between identical-looking regions.
2. A predator.
3. Other agents.

The oracle gives an empirical ceiling, not a bound: a large sequence model trained with ground-truth labels on the full history. The paper must say that this ceiling is weaker than a bound.

### 5.7 Data-matched worlds

Each comparison with animal data uses a simulated twin with the same layout, the same cues, matched movement where possible, and the same measured quantity. Each twin is built first at rung one or two, where the bound is exact, and again at rung three.

| Twin | Animal data | Quantity compared | Rule tested |
|---|---|---|---|
| Stretched and doubled boxes | O'Keefe and Burgess 1996; Lever et al. | Field elongation; barrier-induced second fields | R1 |
| 3×3 partition shapes | Lee et al. 2025 (Zenodo 14867736) | Representational similarity across shapes vs boundary and SR models | R1 |
| Four rooms joined by doors, with and without global cues | Duvelle et al. 2021 (EBRAINS) | Compartment decoding vs time since entry; cross-box correlation | R2 |
| Parallel and radial compartments; head-direction degraded | Spiers 2015; Grieves 2016; Pecirno and Keinath; Harland 2017 | Repetition index; RSA vs each animal's transition structure | R2, against SR |
| Cue-delay track | Sun et al. 2025 (Janelia figshare) | Trial-type decodability along shared segment across training | R3, R5 |
| Morph track, with and without task demand | Plitt and Giocomo 2021 (DANDI 000054) | Remapping vs morph value against ideal posterior | R2 (Bayesian regime), R5 |
| Reward track with moving reward | Gauthier and Tank 2018 | Occupancy-matched density; reward-cell identity across contexts | R4, R5 |
| Two-goal value task | Duvelle et al. 2019 | Goal over-representation with and without value modulation | R4 |
| Hunger/thirst two-resource world | Kennedy and Shapiro 2009 | State-dependent remapping in foraging vs retrieval | R5 |
| Robot predator foraging | Kim et al. 2015; Kong et al. 2021 (Dryad) | Remapping vs threat; coupling to threat channel | R5 |
| Demonstrator in a T-maze | Omer 2018; Danjo 2018; Bos 2019 | Fraction of social place units; conspecific vs uninformative mover | R5 |
| Alternation mazes | Jadhav lab (DANDI 000447); Kinsky 2020; Ito 2015 | Splitter fraction; channel decoding; channel cut | R5 |
| Long-run familiar arena | Ziv 2013; Climer 2025 | Drift rate vs value carried by each unit | R6 |
| Odour landmarks | Fischler-Ruiz et al. 2021 (Mendeley) | To be specified after reading methods | 4.2 |
| Developing agent | Bjerknes et al. 2018 (NIRD) | Order of map emergence under staged head direction | R3 |

### 5.8 The two-module system

The hippocampal module is the predictive network: senses and efference copy in, next-step prediction out, trained only on prediction. The prefrontal module is a second recurrent network trained by actor-critic reinforcement learning. It receives a projection of the hippocampal state (and interoception on rung four), and outputs actions and a narrow channel added to the hippocampal module's input. Channel width is varied at 2, 4, 8 and 16 dimensions.

Three training regimes are used:

1. **Frozen map.** The hippocampal module is trained first and frozen; the prefrontal module and channel then learn. This is the cleanest test of what gets routed.
2. **Separate objectives.** Both modules learn together, but the hippocampal module receives gradients only from prediction, and the reward gradient stops at the channel.
3. **One network, both losses.** A single network of equal size, trained on prediction and reward together. This is the control for whether the two-module structure matters.

A threat channel for rung four is a third, small module standing in for the amygdala, connected the same way. That makes Kong et al.'s coupling result a direct test.

### 5.9 Oracles

**Rungs one and two: exact.** Exact forward filtering over the product of position, heading and declared latents. All seven quantities are computed by forward simulation of the same model and cached per environment.

**Rung three: approximate.** A particle filter with the known models; quantities carry Monte Carlo error.

**Rung four: empirical.** Ceilings from privileged decoders. Predictive value comes from the loss difference between predictors with and without the latent as privileged input. Task value comes from return differences between policies with and without it.

The first check is on the translated rooms. Once the ideal observer has seen the junction, it never loses the room for the rest of the visit, but it does not yet know the room on most room steps. The variable that pays for prediction is `side` (room, door and corridor arm), not room, because the room-dependent views are seen from the corridor. Over-folding is analysed on `side`.

---

## 6. Experiments, rule by rule

**R1, geometry.**

- Train prediction-only networks in the stretched and doubled boxes and in the Lee et al. shapes.
- Compute the predictive distance from the oracle and compare the network's population geometry with it.
- Score both against CA1 on the Lee benchmark, alongside boundary-vector and successor-representation predictions.

**R2, retention.** This contains the deciding run:

- Retrain the translated rooms and fourfold arena four times longer, with dense checkpoints.
- Run the junction-contrast sweep. Its 256-fold rise in one-step value is just squared-error scaling with contrast, so it counts only if value at the network's training horizon also rises.
- Run two further sweeps that vary value or delay without varying amplitude:
    - a payoff-length sweep, where side-dependent views continue for more steps after the exit
    - a cue-lag sweep in one modality
- Run the matched-information test across senses.
- Run the four-room twin with and without global cues.

**R3, development.** On dense checkpoints, record split times for every declared latent and compare the order with the order predicted from the seven quantities. Build the minimal linear model on the [Proca et al. (2025)](https://proceedings.mlr.press/v267/proca25a.html) and [Fokam et al. (2026)](https://arxiv.org/pdf/2609.00420) framework, adding one hidden binary variable with delayed payoff, to derive split time analytically.

**R4, density.** In the reward-track and two-goal twins, compare raw and occupancy-matched field density across:

- prediction-only networks
- networks trained on a yoked stream (identical trajectories, no reward)
- the two-module system

Over-representation that survives occupancy matching only in the two-module system supports R4.

**R5, routing.** This rule is tested in four ways:

- In the cue-delay, morph and alternation twins, decode each latent from the channel and from the hippocampal module, with and without the channel. Order the routed variables by their computed task-minus-predictive gap.
- In the hunger/thirst world, test whether state changes the map only in the retrieval condition.
- In the predator world, test whether only units coupled to the threat module remap.
- Run the equal-size single network as the control throughout.

**R6, drift.** After the loss has plateaued, continue training with small learning rates and natural trajectory variability. Measure each unit's drift rate and regress it on the predictive and task value carried by its tuning.

**R7, intrinsic value.** Train curiosity-driven agents and yoked prediction-only networks on identical streams. Compare retention, split order and density. Repeat with homeostatic drives to separate internal-state effects from epistemic ones.

---

## 7. Novelty, overlap and risks

The central claim is open. No paper found in the searches so far gives a rule, computed from the environment before training, that predicts which hidden variables a predictive map keeps and which a controller must route in. Several pieces sit close to it:

- **Fokam et al. (2026), building on Proca et al. (2025).** In linear RNNs, memory switches on only when the task's demand on the past exceeds what input correlations supply. This is the theory tool for R3. It covers observed inputs, not hidden variables or place codes.
- **Lambrechts, Bolland and Ernst (2022).** Recurrent RL agents lose belief information irrelevant to control. This is the qualitative form of R2 in agents.
- **Kim and Kang (2024, 2026).** Predictive learning matches the ideal observer on pose. That is the Bayesian regime of R2, without the shortfall.
- **Abrate et al. (ICLR 2026).** Developmental ordering of cell types driven by movement statistics. Related to R3, but with a different driver.
- **Fang and Stachenfeld (ICLR 2024); Xie, Brody, Tank and Fiete (ICML 2025); Ito and Toyoizumi (eLife 2025); Jensen, Hennequin and Mattar (2024).** Multi-region and predictive-plus-reward models. The modules are not new; the routing rule is.
- **Du, Halawa, Efremov, Peyrache, Levenstein and Richards (2026).** A curiosity-driven agent built on a hippocampal predictive RNN. This is the closest overlap for R7, and the reason R7 relies on the yoked design and is framed as separating policy effects from map effects, not as building a curious agent.
- **Sun et al. (2025, Nature), "Learning produces an orthogonalized state machine in the hippocampus"** (https://pmc.ncbi.nlm.nih.gov/articles/PMC11964937/). The abstract states that the clone-structured causal graph, a hidden Markov model variant, "uniquely reproduced both the final orthogonalized states and the learning trajectory seen in animals". That model is trained by expectation maximization (Baum-Welch). The paper also reports that recurrent networks with softmax activations produced fully orthogonalized representations when fully trained. This is the closest competitor to R3. R3 must be compared with this latent-graph model, not only with linear-RNN theory.
- **Raju et al. (2024, Science Advances), "Space is a latent sequence"** (https://arxiv.org/abs/2212.01508). The claim is that place-field repetition arises from state aliasing when temporal contexts are identical for a long number of steps. This is the delay account of R2 in another model class. (Not verified against the primary page: the arXiv abstract does not state this claim, and the full text was not readable.)
- **Passlack and MacAskill (2026, PLOS Computational Biology 22(3):e1014093), "Contextual inference through flexible integration of environmental features and behavioural outcomes"** (https://pmc.ncbi.nlm.nih.gov/articles/PMC13029755/). Feature-based models "struggle to differentiate ambiguous contexts during learning". Supporting feature-based with outcome-based strategies during learning "overcomes the limitations of both approaches". This is the closest overlap with R5, the routing of outcome information into the map.
- **Hu et al., "The Belief State Transformer" (ICLR 2025)** (https://arxiv.org/html/2410.23506). Theorem 3 shows a next-token predictor exists "such that the input to the output head is not a belief state". It is an existence proof by counterexample. The aliasing gap of R2 is the measured, quantitative version of this possibility. (The ICLR 2025 venue was not verified against the primary page; the arXiv page names no venue.)
- **Shai et al. (2024) and Riechers et al. (2025).** Belief states are linearly represented in trained sequence models (https://arxiv.org/abs/2405.15943), with geometry "largely independent of neural-network architecture" (https://arxiv.org/abs/2507.07432). This is the opposing side of the disagreement that R2 addresses.
- **Livi (2025), learnability window in gated recurrent networks** (https://arxiv.org/abs/2512.05790). Logarithmic, polynomial and exponential temporal learning regimes emerge from the decay law of an effective learning-rate envelope. This is a learning-horizon account that competes with the value account of R2 for the slow rise of the half-life with training (risk 2).
- **Nguyen et al. (2023), equivariant RL under partial observability** (https://arxiv.org/html/2408.14336v1). Lemma 1 states that "The belief function of a group-invariant POMDP (as defined by Definition 1) is group-invariant". The fold theorem of the existing paper is an instance of this lemma. Novelty cannot rest on it. (The arXiv page shows 2024; the 2023 date was not verified.)

Seven risks, with what each would mean:

1. **Value has no effect at fixed delay.** R2 becomes a delay limit and the economy framing goes.
2. **Half-life grows steadily with training.** Over-folding is a limit of learning, and the paper becomes primarily developmental (R3).
3. **Boundary models beat the predictive distance on Lee et al.** R1 is reported as negative, and geometry enters only through symmetry and boundaries in the senses.
4. **The single equal-size network routes as well as two modules.** R5 becomes a claim about objectives, not circuits.
5. **Occupancy explains all over-representation.** R4 holds in its null form, which is still a useful correction to the literature.
6. **Results hold only for the 500-unit layer-normalised network.** Report them as a property of that learner, after checking network size, a GRU and the continuous-time variant.
7. **The half-life does not move when predictive worth rises.** This is the refutation outcome that R2 names, and a pilot has already observed it. The Cosyne landmark pilot raised predictive worth from 0.038 to 0.160 against 0.061 at baseline, and the half-life stayed between 14.8 and 14.9 steps (n = 12 networks; `project7_retention/reports/declared_predictions.md`, lines 133-135). That manipulation also added visual evidence, so the pilot does not settle R2. Phase 2 must test it at fixed evidence.

---

## 8. Build order and decisions

1. **Shared interface and exact oracle on the existing worlds.** Validate against the translated-room result, then run the deciding run (R2) and start the minimal model (R3).
2. **New senses and the calibration tool.** Then the matched-information worlds, the ridged floor and the hunger/thirst world.
3. **Gridworld twins** with exact bounds: four rooms, compartments, cue-delay, morph, reward track.
4. **The two-module harness.** Frozen map first, on the cue-delay and morph tracks.
5. **The continuous arena** on RatInABox with the added senses and a particle-filter oracle. Then the Duvelle, compartment, Lee, alternation and demonstrator twins.
6. **The foraging world.** One demand at a time, with the rules applied unchanged.

Write the gridworld, oracle and networks in JAX, so that many seeds train in parallel on the RTX 3060 or the L40S. The exact filter is a batched matrix product and fits the same pipeline. RatInABox is NumPy and will be the slow part, so port only what the twins need.

Decisions still open:

1. Rungs one and two as the main evidence. Recommended, because the bound is exact there.
2. 2.5D vision now and full 3D later. Recommended.
3. Smell as room marks only, or plumes as well.
4. Frozen-map or separate-objectives training as the main two-module regime. Both are cheap to run.
5. Fork ForageWorld, or build a smaller JAX foraging world with the same senses. Check ForageWorld's licence first.
6. How time is matched to the animal data. Seconds in the arena twins; fraction of a traversal in the gridworld.

---

## 9. Interventions and their status (22 November 2026)

Owner instruction (22 Nov): identify the intervention behind each claim, run them in parallel, analyse, then add results
to the paper. Observational analyses (decoding, timing, world statistics) only motivate; a claim about why the map
keeps or drops a distinction needs one of these. Results and numbers live in EXPERIMENT_LEDGER.md section 38.

| # | Question | Intervention | Status |
|---|---|---|---|
| 1 | Is a kept distinction used by the network, not only decodable? | Twin-state swap, prediction switch F, referenced to the ideal filter | Done, ordinal within a world. Planted holds (5 worlds): the ratio is monotone in hold length (registered pass) and not comparable across worlds (registered fail); class labels withdrawn |
| 2 | Is the hold learned? | Same swap in untrained networks | Done: untrained networks -0.016 to 0.023 (30 networks, 10 worlds). Trained ratios in the vision-patch and Y3b2 odour worlds lie inside that range; not every hold is learned |
| 3 | Does the cost of holding cause the M6 merge? | Supply the room as input (integrator vs yoked), T_integrator_carpenter | Done: the registered primary (integrator minus yoked drop) passes by its letter, carried by the step-0 input difference; final r equals the yoked arm. The parent's decode-but-repeat reading was chosen after scoring. Cause of the merge: not established |
| 4 | Does training history set remapping abruptness? | Colgin twin, one vs two locations | Done: registered test failed in setting B |
| 5 | Does learning a second world erode the first map, in write or hold? | CL core (A, B, A) | Done: B erodes A (H1, carried by vision_C1); erosion larger when B makes the cue redundant (s1 vs nat1); fast relearning; write vs hold not separated |
| 6 | Does gating lengthen the Y3 hold? | GRU cell on 8 Y3 worlds | Done (rho, exploratory): wall 0.262 -> 0.781, odour 0.034 -> 0.512, vision 0.000 -> 0.079 at unchanged value; the registered S* primary FAILED (+0.020 [-0.064, 0.104], 5 of 8 worlds) |
| 7 | Does raising a distinction's value make the network hold it? | Y3 loss arms: L divides each sense column's loss by its variance (raises the cue's effective value); E scales the wall input and its prediction target, which lowers that column's loss weight | Done: hold follows the cue's loss weight both ways (wall: arm E 0.017 < original 0.262 < arm L 0.707; odour 0.034 < 0.399; n = 3). Confirmed on fresh seeds 23-31 (registered, n = 9 per cell, 9 of 9 each, Holm p 0.0059). Registered decoding test: verdict "shrinks"; the wall advantage changes sign under arm L |
| 8 | Would holding pay under the network's own objective? | Patch the ideal belief into the network state at the required lag; measure the change in prediction loss | Closed: not measurable with three patch designs (positive reference failed twice); true beats wrong class in wall in two designs; intervals include 0 in the whole-state design |
| 9 | Does cue informativeness set the hold? | M6 matched series (0.05-1.0 bits, one geometry) | Done: no hold at any informativeness, but value was low in all five; the Y3 2-bit variant is dropped |
| 10 | Does latent cardinality set the hold? | Y3 variant with a binary latent | Dropped (22 Nov), untested. The two reasons given then (M6 ratios near 0; a value split across 15 worlds) compared the ratio across worlds, which is no longer supported |
| 14 | Does the prediction horizon (multi-step prediction) set the hold? | Train Y3 wall and odour with k = 1, 5 (fresh) and 20 | Done: registered test failed (p 0.53, lag-confounded); fixed-lag secondary marginal (p 0.0496, chosen after k = 1); not a clear lever |
| 13 | Is low value a finite-training plateau or an equilibrium floor? | Continue Y3 wall and odour networks to 320,000 updates; rho at 80k, 160k, 320k | Done: plateau, not floor; wall rho 0.252 -> 0.569 -> 0.639 (80k/160k/320k), odour 0.041 -> 0.263 -> 0.190; n = 3 |
| 11 | Is the step-0 code inherited? | Recurrent init gain | Held: the step-0 code is current-input decodability |
| 15 | Do value and delay set the Figure 3 split? | Payoff, cue-lag and contrast sweeps, original and cohort seeds | Done: value claim false on both sets (registered 'L4 fails'); contrast rise rests on c144 alone; pooled split order fails to replicate |
| 16 | Does delay set the learned change at matched information (Figure 4)? | Y3b2, S2 and Y3 worlds, cohort | Done: registered falsifying outcome met at matched bound |
| 17 | Do the merges the heading forbids split during training (Figure 1)? | Y1 and Y2, cohort | Done: O5 and O6 fail, so Figure 1 fails its registered overall falsifier; specificity depends on the scale (post hoc) |
| 12 | Which pathway holds side in rooms? | Recurrent and input weight surgery; aligned write and hold restoration | Done (21 Nov): recurrence holds it |

Not done on 23 November 2026, with the reason:

- Faithful Carpenter twin, Colgin setting A and its learning-order secondary, the CL interference curve, the Y3 extended-training extrapolation: not run.
- Intervention 8: closed, not measurable with the three designs tried.
- Y6 shuttle-policy networks (20) and Y7 untrained networks: no networks on the result mirrors. Y4, Y5b and Y6 have no frozen verdict code.
- G2, G6, N2 to N3b, M1, M3: not scorable from the files found. N1, N1b: left. L4d: unscored. T_inherit_gain: not launched.
- `test_retention_l4.py` (registered for figure 2, 892fd762): not found on either machine.

## References

Opened or searched for this version and the doc tabs it merges. Several were read as abstracts or summaries only; read the full papers before fixing any claim in a manuscript.

**Geometry, boundaries, scale**
- O'Keefe and Burgess (1996), Geometric determinants of the place fields of hippocampal neurons, Nature. https://www.nature.com/articles/381425a0
- Lever et al. (2009), Boundary vector cells in the subiculum of the hippocampal formation, J Neurosci. https://pmc.ncbi.nlm.nih.gov/articles/PMC2736390
- Krupic et al. (2015), Grid cell symmetry is shaped by environmental geometry, Nature. https://ukdri.ac.uk/publications/grid-cell-symmetry-shaped-environmental-geometry
- Lee, Keinath, Cianfarano and Brandon (2025), Identifying representational structure in CA1 to benchmark theoretical models of cognitive mapping, Neuron. https://sites.psych.ualberta.ca/NMSLab/wordpress/wp-content/uploads/2024/12/Lee-et-al.-2024.pdf
- Porter, Schmidt and Bilkey (2018), Hippocampal place cell encoding of sloping terrain, Hippocampus. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6282778/
- Grieves et al. (2020), The place-cell representation of volumetric space in rats, Nat Commun. https://doaj.org/article/de863e0387ae41c4a8c5c95e252dcd33
- Dabaghian, Brandt and Frank (2014), Reconceiving the hippocampal map as a topological template, eLife. https://elifesciences.org/articles/03476
- Kjelstrup et al. (2008), Finite scale of spatial representation in the hippocampus, Science. https://www.bohrium.com/paper-details/finite-scale-of-spatial-representation-in-the-hippocampus/811915281508073473-7984
- Rich, Liaw and Lee (2014), Large environments reveal the statistical structure governing hippocampal representations, Science. https://www.its.caltech.edu/~jkenny/nb250c/papers/rich_14.pdf
- Lee, Briguglio, Cohen, Romani and Lee (2020), The statistical structure of the hippocampal code for space as a function of time, context, and value, Cell. https://www.janelia.org/publication/the-statistical-structure-of-the-hippocampal-code-for-space-as-a-function-of-time

**Compartments and repetition**
- Spiers et al. (2015), Place field repetition and purely local remapping in a multicompartment environment, Cereb Cortex. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4400414/
- Duvelle et al. (2021), Hippocampal place cells encode global location but not connectivity in a complex space, Curr Biol. https://pmc.ncbi.nlm.nih.gov/articles/PMC7988036

**Objects**
- Deshmukh and Knierim (2013), Influence of local objects on hippocampal representations: landmark vectors and memory, Hippocampus. https://pmc.ncbi.nlm.nih.gov/articles/PMC3869706
- Deshmukh and Knierim (2011), Representation of non-spatial and spatial information in the lateral entorhinal cortex. https://pmc.ncbi.nlm.nih.gov/articles/PMC3203372
- Høydal et al. (2019), Object-vector coding in the medial entorhinal cortex, Nature. https://link.springer.com/article/10.1038/s41586-019-1077-7

**Reward, goals, task**
- Gauthier and Tank (2018), A dedicated population for reward coding in the hippocampus, Neuron. https://pmc.ncbi.nlm.nih.gov/articles/7023678
- Conjunctive reward–place coding in dorsal distal CA1. https://par.nsf.gov/servlets/purl/10179655
- Duvelle et al. (2019), Insensitivity of place cells to the value of spatial goals in a two-choice flexible navigation task, J Neurosci. https://hal.archives-ouvertes.fr/LNC/hal-02042441v1
- Dorsal and intermediate hippocampus in value-dependent navigation, eLife 97114. https://elifesciences.org/articles/97114
- Bittner et al. (2017), Behavioral time scale synaptic plasticity underlies CA1 place fields, Science. https://www.its.caltech.edu/~jkenny/nb250c/papers/Bittner-2017.pdf
- Tarcsay et al. (2025), The relevance of context in memory tasks influences the magnitude of hippocampal remapping, Cell Rep. https://pmc.ncbi.nlm.nih.gov/articles/PMC12840010/
- Gulli et al. (2020), Context-dependent representations of objects and space in the primate hippocampus, Nat Neurosci. https://link.springer.com/article/10.1038/s41593-019-0548-3
- Sanders, Wilson and Gershman (2020), Hippocampal remapping as hidden state inference, eLife. https://elifesciences.org/articles/51140
- Plitt and Giocomo (2021), Experience-dependent contextual codes in the hippocampus, Nat Neurosci. https://pmc.ncbi.nlm.nih.gov/articles/PMC8893323

**Internal state, threat, other agents**
- Kennedy and Shapiro (2009), Motivational states activate distinct hippocampal representations to guide goal-directed behaviors, PNAS. https://pmc.ncbi.nlm.nih.gov/articles/PMC2705558
- Carey, Tanaka and van der Meer (2019), Reward revaluation biases hippocampal replay content away from the preferred outcome, Nat Neurosci. https://dx.doi.org/10.1038/s41593-019-0464-6
- Kim et al. (2015), Alterations of hippocampal place cells in foraging rats facing a "predatory" threat, Curr Biol. https://pubmed.ncbi.nlm.nih.gov/25891402/
- Kong et al. (2021), "Fearful-place" coding in the amygdala-hippocampal network, eLife. https://elifesciences.org/articles/72040v1
- Omer, Maimon, Las and Ulanovsky (2018), Social place-cells in the bat hippocampus, Science. https://confluence.cornell.edu/download/attachments/89461995/Omer%20Science%20%28New%20York%20NY%29%202018-1.pdf?api=v2
- Danjo, Toyoizumi and Fujisawa (2018), Spatial representations of self and other in the hippocampus, Science (summary). https://www.nature.com/articles/nrn.2018.12
- Bos et al. (2019), Multiplexing of information about self and others in hippocampal ensembles. https://pure.mpg.de/pubman/item/item_3221390_2/component/file_3487630/Bos_2019_MultiplexingOf.pdf

**Experience, prediction, drift**
- Stachenfeld, Botvinick and Gershman (2017), The hippocampus as a predictive map, Nat Neurosci. https://www.gwern.net/docs/rl/2017-stachenfeld.pdf
- George et al. (2023), Rapid learning of predictive maps with STDP and theta phase precession, eLife. https://elifesciences.org/articles/80663
- Monaco et al. (2014), Attentive scanning behavior drives one-trial potentiation of hippocampal place fields, Nat Neurosci (summary). https://neurosciencenews.com/memory-hippocampus-environment-neuroscience-960/
- Ziv et al. (2013), Long-term dynamics of CA1 hippocampal place codes, Nat Neurosci. https://pmc.ncbi.nlm.nih.gov/articles/PMC3784308

**Intrinsic value, curiosity, homeostasis**
- Keramati and Gutkin (2014), Homeostatic reinforcement learning for integrating reward collection and physiological stability, eLife. https://doaj.org/article/6665c525c9c94da2a1505fcac1b89f48
- Columbia Zuckerman Institute, cells signalling the value of information in mouse orbitofrontal cortex. https://zuckermaninstitute.columbia.edu/node/6245
- The hippocampus as an epistemic forager (preprint, 2025). https://hal.sorbonne-universite.fr/hal-05358712v1
- Du, Halawa, Efremov, Peyrache, Levenstein and Richards (2026), A computational model of the hippocampus supports exploratory behaviour in reinforcement learning agents. https://msurjonline.mcgill.ca/article/view/437

**Learning theory and models**
- Proca et al. (2025), Learning dynamics in linear recurrent neural networks, ICML. https://proceedings.mlr.press/v267/proca25a.html
- Fokam, Akpevwoghene and Dawson (2026), How temporal correlations shape memory in linear recurrent neural networks. https://arxiv.org/pdf/2609.00420
- Fang and Stachenfeld (2024), Predictive auxiliary objectives in deep RL mimic learning in the brain, ICLR. https://arxiv.org/abs/2310.06089
- Xie, Hwang, Brody, Tank and Fiete (2025), A multi-region brain model to elucidate the role of hippocampus in spatially embedded decision-making, ICML. https://proceedings.mlr.press/v267/xie25e.html
- Ito et al. (2015), A prefrontal–thalamo–hippocampal circuit for goal-directed spatial navigation, Nature. https://www.nature.com/articles/nature14396

**Senses, statistics, movement, worlds**
- Torralba and Oliva (2003), Statistics of natural image categories, Network. https://people.eecs.berkeley.edu/%7Eefros/courses/AP06/Papers/torralba-network-03.pdf
- Qiu et al. (2021), Natural environment statistics in the upper and lower visual field are reflected in mouse retinal specializations, Curr Biol. https://repository.cshl.edu/id/eprint/41501/
- Wallace et al. (2013), Rats maintain an overhead binocular field at the expense of constant fusion, Nature. https://www.cns.nyu.edu/~tony/vns/readings/wallace-etal-kerr-2013.pdf
- Prusky et al. (2002), Variation in visual acuity within pigmented, and between pigmented and albino rat strains. https://refinementdatabase.org/publications/variation-in-visual-acuity-within-pigmented-and-between-pigmented-and-albino-rat-strains/
- Towal et al. (2011), The morphology of the rat vibrissal array. https://pmc.ncbi.nlm.nih.gov/articles/PMC3072363
- Hobbs et al. (2016), Spatiotemporal patterns of contact across the rat vibrissal array during exploratory behavior. https://pmc.ncbi.nlm.nih.gov/articles/PMC4706419
- Hill et al. (2008), Biomechanics of the vibrissa motor plant in rat, J Neurosci. https://pmc.ncbi.nlm.nih.gov/articles/PMC6670594
- Ranade, Hangya and Kepecs (2013), Multiple modes of phase locking between sniffing and whisking during active exploration, J Neurosci. https://pubmed.ncbi.nlm.nih.gov/23658164/
- Review of sniffing and whisking circuits. https://pmc.ncbi.nlm.nih.gov/articles/PMC4887653
- Singh, van Breugel, Rao and Brunton (2023), Emergent behaviour and neural dynamics in artificial agents tracking odour plumes, Nat Mach Intell. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10601839/
- George et al. (2024), RatInABox, eLife. https://elifesciences.org/articles/85274
- Kafkafi et al. (2001), Natural segmentation of the locomotor behavior of drug-induced rats in a photobeam cage. https://www.tau.ac.il/~ilan99/see/pubs/2001_Natural%20segmentation%20of%20the%20locomotor%20behavior%20of%20drug-induced%20rats%20in%20a%20photobeam%20cage.pdf
- Dvorkin, Benjamini and Golani (2008), Mouse cognition-related behavior in the open-field, PLoS Comput Biol. https://pmc.ncbi.nlm.nih.gov/articles/PMC2265485
- Simmons-Edler, Badman, Rajan et al. (2025), Deep RL needs deep behavior analysis (ForageWorld), NeurIPS. https://arxiv.org/pdf/2506.06981

**Datasets** are listed with access details in the Combined plan tab, section "Neural data for comparisons".