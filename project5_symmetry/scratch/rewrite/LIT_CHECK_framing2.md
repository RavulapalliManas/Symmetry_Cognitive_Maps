# Literature check, framing 2: is the quotient result already known?

Date: 2026-10-01. Scope: Q1 to Q6 from the coordinator, plus claims C1 to C8.
Method: in-session fallback of the `verified-research` procedure. A subagent cannot start the bundled `/deep-research` command, so this check used direct fetches. Every quote below was read from a primary source fetched in this task (arXiv PDF, publisher HTML, Europe PMC full-text XML, proceedings PDF, or author-hosted PDF). PDF text was extracted with `pdftotext`, so line breaks and ligatures in quotes are normalised. Each quote is one contiguous span; the single ellipsis (in the TEM quote) is in the source.
Status tags: VERIFIED means the quote was read in the fetched primary source. NOT VERIFIED means the source was not fetched, or only an abstract was fetched.
Inference tags: [SOURCED] is a quote plus link. [INFERRED] is my reasoning from sourced facts; the inference is stated.

---

## 1. Verdict table

| Claim | Verdict | Closest source(s) | How to position |
|---|---|---|---|
| C1. A next-observation predictor learns X/G, with G the subgroup the self-motion input cannot break | PARTLY ESTABLISHED | Zhang et al. 2019 (causal states from RNNs); Raju et al. 2024 (CSCG, rotated rooms, head-direction input); Gelada et al. 2019 (four identical tracks merged) | The general result is known: an RNN trained to predict next observations (with a reward head) approximates the coarsest predictive partition of histories (Zhang et al. 2019). Raju et al. 2024 already state, for a learned sequence model, that a head-direction input gives unique place fields in 180-degree-rotated identical rooms. Their no-compass "repetition persists" result is a transfer test: the model was trained on same-orientation rooms and then tested on the rotated layout. When retrained on the rotated layout with an asymmetric connection, "the place field repetition disappeared" without any compass. I did not find the identification of G as the subgroup of arena symmetries that leaves the self-motion encoding unchanged, stated or measured in a trained network. Claim that identification and its measurement, not the existence of a predictive quotient. |
| C2. Theorem: G-invariant compass gives G-invariant posterior and a 1/\|G\| orbit-decoder ceiling | PARTLY ESTABLISHED (the core step is a published lemma) | Nguyen et al. 2023, CoRL, Lemma 1 | Nguyen et al. prove Pr(gs \| gh) = Pr(s \| h) for a group-invariant POMDP. When g leaves every observation and encoded action unchanged, gh = h, and the paper's theorem follows in one line [INFERRED]. Present the theorem as a corollary of that lemma and cite it. The empirical saturation of the ceiling (0.275 against 0.25) is not in any source I checked. |
| C3. Equivariance, not information, decides the fold; matched one-bit encodings separate | PARTLY ESTABLISHED in theory; the experiment is NOT FOUND IN WHAT I CHECKED | Kaba & Ravanbakhsh 2023 (Curie's principle, stabilizer of output contains stabilizer of input); Smidt et al. 2021 ("form (representation) of symmetry-breaking information"); Xie & Smidt 2024 | The principle that only an input whose stabilizer excludes g can break g is Curie's principle, stated for equivariant networks. I found no experiment that holds entropy fixed and varies only the input's transformation under the group. Position the matched pair as a test of Curie's principle in a network that is not equivariant by construction, and cite the principle. Do not call it the first such test; say you found no earlier one. See C8: the dichotomy "equivariance, not information" needs rewording. |
| C4. Reconstruction (k=0) discards the compass and folds every encoding; one step of prediction (k>=1) recruits it | PARTLY ESTABLISHED | Levenstein et al. 2024 v2 (k=0, k=1, k>=2 crossed with three action encodings); Ni et al. 2024 ("In MDPs, OR implies all the other conditions"); Recanatesi et al. 2021; Gornet & Thomson 2024 | The model you build on already ran the k=0 autoencoder against k=1 and k>=2 predictors under three action codes, and found a map only for k>=2 with speed plus head direction. That is in tension with the abstract's "One step of prediction recruits the compass, restores the fold, and lets the network replay" unless the paper explains the difference in measures [INFERRED]. The fold-specific result (autoencoder folds every encoding alike in a symmetric arena) is not in any source I checked. Cite Levenstein Fig. 3e. Ni et al. prove that reconstruction implies prediction for MDPs; they give no corresponding POMDP statement, so the POMDP gap is your inference, not their result. |
| C5. The quotient is a bisimulation or symmetry-induced MDP homomorphism, "computed here not by an explicit bisimulation metric but as the by-product of a network trained only to predict" | ALREADY ESTABLISHED (for the by-product part); the label "symmetry-induced MDP homomorphism" is imprecise | Zhang et al. 2019; Ni et al. 2024; Castro, Panangaden & Precup 2009; Givan, Dean & Greig 2003 §5.4; Ravindran & Barto 2003 | Zhang et al. 2019 learn causal states from RNNs trained to predict observations, and prove that histories in the same causal state are bisimilar (one direction, with reward folded into the observation). Remove the novelty phrasing "computed here not by an explicit bisimulation metric". In a reward-free POMDP the precise term is trace (belief-trajectory) equivalence (Castro et al. 2009) or causal state (Shalizi & Crutchfield 2001). A Ravindran-Barto symmetry homomorphism is defined on the underlying MDP, which has no observation function. The 180-degree rotation, (x, h) -> (gx, h+180) with egocentric actions unchanged, is an automorphism of that MDP under every compass. So the "symmetry-induced MDP homomorphism" label predicts a fold under *full* and *parity* too, which the data reject [INFERRED]. The paper's quotient is the subgroup that also preserves the observation function, compass included (Givan et al. 2003 §5.4 seed the partition with the observation model; Nguyen et al. 2023 Definition 1 requires an invariant observation function). |
| C6. Explains repetition under translation, its absence under rotation, and the Harland lesion | PARTLY ESTABLISHED (qualitatively) | Raju et al. 2024; Jeffery 2023; Harland et al. 2017; Grieves et al. 2016; Grieves, Duvelle & Dudchenko 2018 | The qualitative explanation, directional information breaks rotation but not translation, is stated by Jeffery 2023, Harland et al. 2017 and Grieves et al. 2016. Raju et al. 2024 reproduce the head-direction half in a learned model (one sentence, no figure). None of them states or tests invariance versus information content. The manuscript's reading of Raju ("folding even when the rooms are rotated") describes a model trained on same-orientation rooms and tested on rotated ones; say so. Claim the formal derivation and the matched-information test, not the explanation itself. |
| C7. Term "fold" | PARTLY ESTABLISHED, with conflicting senses | Montufar et al. 2014 (fold = identification of regions); Keup & Helias 2022 (fold = injective crease); Lewandowski et al. 2025 (fold tied to reflection invariance); Hatcher (free finite action gives a covering map) | Montufar et al. use "fold" for exactly a many-to-one identification. Keup & Helias use it for an injective map that squashes no points. In singularity theory a fold is the local germ (x, y) -> (x, y^2). Under a free finite group action the quotient map is a covering, which has no fold singularity. Define "fold" once, operationally, cite Montufar et al., and say it is not a Whitney fold. "Quotient" is the unambiguous term. |
| C8. Equivariance versus conditional information | The objection is correct by the paper's own theorem [INFERRED]; NO SOURCE FOUND that raises it for this setting | Tishby, Pereira & Bialek 1999 (definition of relevant information); Smidt et al. 2021; the manuscript's own lines 413-415 | The compass bit's entropy is the wrong quantity. The relevant quantity is the information the compass carries about the orbit element, given the view history. It is 0 bits for *axis* and positive for *parity*; the theorem's conclusion is equivalent to that conditional information being zero. The manuscript already says this at lines 413-415 ("*parity*'s bit is informative about orbit phase"). The abstract's "fixed by equivariance and not by information" contradicts that sentence. Reword to: not the entropy of the compass, but its information about the orbit element, which its equivariance decides. |

---

## 2. Sources, one section each

### Q1. RL and representation-learning theory

#### 2.1 Gelada, Kumar, Buckman, Nachum & Bellemare 2019, "DeepMDP: Learning Continuous Latent Space Models for Representation Learning", ICML 2019 (PMLR 97)
Link: https://arxiv.org/pdf/1906.02736 (Section 5.3 Theorem 3; Section 8.1 and Fig. 4; Section 8.5; Appendix B.1).
Quotes:
- "We show that the optimization of these objectives guarantees (1) the quality of the latent space as a representation of the state space and (2) the quality of the DeepMDP as a model of the environment. We connect these results to prior work in the bisimulation literature" (Abstract).
- "In Figure 4(b), we modify the environment: rather than a single track, the environment now has four identical tracks. The agent starts in one uniformly at random and cannot move between tracks. The DeepMDP hidden state correctly merges all states with indistinguishable value functions, learning a deep state representation which is almost completely invariant to which track the agent is in." (Section 8.1).
- "Another variant of this environment involves four copies of the track, all adjacent to one another." (Appendix B.1).
- "Accurately modeling Atari 2600 frames, whether through observation reconstruction or next observation prediction, forces the representation to encode irrelevant information with respect to the underlying task." (Section 8.5).
What it shows: reward prediction plus latent-transition prediction (Wasserstein) upper-bounds the bisimulation distance (Theorem 3). In a four-copy environment the learned latent merges the copies. Fig. 4 plots autoencoder and DeepMDP latent distances. The text does not describe the autoencoder result in the four-track case; the only autoencoder remark follows the one-track panel.
(a) Group on observations and actions: no; the copies are identical but no group is defined. (b) Information versus transformation: no. (c) Reconstruction versus prediction: yes, empirically (DonutWorld autoencoder baseline; Atari comparison of reconstruction, next-observation prediction and next-latent prediction).
Overlap: C5 high. C1 medium. C4 medium, with the opposite direction: here the four copies are distinguishable in the image, prediction merges them, and the merge needs reward.
Status: VERIFIED.

#### 2.2 Zhang, McAllister, Calandra, Gal & Levine 2021, "Learning Invariant Representations for Reinforcement Learning without Reconstruction", ICLR 2021
Link: https://arxiv.org/pdf/2006.10742 (Section 2; Section 3; Appendix B).
Quotes:
- "Any representation that relies on reconstruction of the state cannot do this, as these irrelevant details are still important for reconstruction. We hypothesize that bisimulation metrics can acquire this type of representation, without any reconstruction." (Section 3).
- "we do not address the partial-observability problem explicitly: we instead approximate stacked pixel observations as the fully-observed system state s" (Section 2).
- "Assumption 1 (Block structure (Du et al., 2019)). Each observation o uniquely determines its generating state s." (Appendix B).
What it shows: an encoder trained so latent distances equal reward-based bisimulation distances discards task-irrelevant detail. It assumes a Block MDP, so observational aliasing is excluded by assumption.
(a) No. (b) No. (c) Yes, as an argument and benchmark against reconstruction.
Overlap: C5 medium. C4 low; its argument runs the other way (reconstruction keeps too much).
Status: VERIFIED.

#### 2.3 Subramanian, Sinha, Seraj & Mahajan 2022, "Approximate information state for approximate planning and reinforcement learning in partially observed systems", JMLR 23
Link: https://arxiv.org/pdf/2010.08843 (Abstract; Section 2.5; Section 3). Journal page: https://www.jmlr.org/papers/v23/20-1165.html (title confirmed).
Quotes:
- "We provide two equivalent definitions of information state—i) a function of history which is sufficient to compute the expected reward and predict its next value; ii) equivalently, a function of the history which can be recursively updated and is sufficient to compute the expected reward and predict the next observation." (Abstract).
- "Castro et al. (2009) extend the notion of trace equivalence for MDPs to belief trajectory equivalence for POMDPs. In particular, two belief states are said to be belief trajectory equivalent if for any choice of future actions, they generate the same distribution on future observations and rewards." (Section 2.5).
What it shows: a history representation that predicts next observation and reward is an information state; it links this to belief-trajectory equivalence, PSRs and causal states.
(a) No. (b) No. (c) Not as a comparison; its MiniGrid experiments use an autoencoder only to compress observations.
Overlap: C5 high (the predictive-equivalence concept in POMDPs). C1 medium.
Status: VERIFIED.

#### 2.4 Tang et al. 2023, "Understanding Self-Predictive Learning for Reinforcement Learning", ICML 2023 (PMLR 202)
Link: https://arxiv.org/pdf/2212.03319 (Abstract; Section 3.2 Theorem 6). Proceedings page: https://proceedings.mlr.press/v202/tang23d.html (title confirmed).
Quotes:
- "we show self-predictive learning dynamics carries out spectral decomposition on the state transition matrix, effectively capturing information of the transition dynamics." (Abstract).
- "Theorem 6. If P π is symmetric, then under Assumption 3 and learning dynamics Equation (5), the trace objective is non-decreasing" (Section 3.2).
What it shows: with a fast predictor and semi-gradient updates, latent self-prediction finds the top eigenvectors of the transition matrix. "Symmetric" means a symmetric matrix, not a group action.
(a) No. (b) No. (c) No.
Overlap: C5 low. C4 low.
Status: VERIFIED.

#### 2.5 Ni, Eysenbach, Seyedsalehi, Ma, Gehring, Mahajan & Bacon 2024, "Bridging State and History Representations: Understanding Self-Predictive RL", ICLR 2024
Link: https://arxiv.org/pdf/2401.08898 (Section 2 definitions and Theorem 1; Fig. 1 caption; Appendix A.2; Appendix A.3 Propositions 9 and 12).
Quotes:
- "The ϕL is known as a bisimulation generator (Givan et al., 2003) in MDPs and an information state generator (Subramanian et al., 2022) in POMDPs." (Section 2).
- "Similarly, the OP condition is equivalent to o′ ⊥⊥ h | ϕO (h), a, and OP is closely related to observation reconstruction (OR), widely used in practice" (Section 2).
- "In POMDPs, ϕO is well-known as a belief state generator (Kaelbling et al., 1998)." (Section 2).
- "In MDPs, OR implies all the other conditions." (Fig. 1 caption).
- "Proposition 9 (In MDPs, OR implies OP and RP (thus ZP))." (Appendix A.3.1).
- "Proposition 12 (OP implies multi-step OP in MDPs, but not POMDPs)." (Appendix A.3.2).
- "Belief abstraction ΦO (weak belief bisimulation relation (Castro et al., 2009))." (Appendix A.2).
What it shows: a taxonomy of abstractions. Next-observation prediction with a recurrent encoder gives a belief abstraction (weak belief bisimulation). The paper proves that observation reconstruction implies prediction in MDPs (Proposition 9). It gives no statement and no counterexample for reconstruction in POMDPs. Proposition 12 is a different result: one-step prediction does not imply multi-step prediction in POMDPs.
(a) No. (b) No. (c) Yes, formally, for MDPs only.
Overlap: C5 high. C4 medium: that a current-observation reconstructor need not predict under partial observability is my inference, not their theorem [INFERRED]. Proposition 12 bears on k=1 versus k>=2.
Status: VERIFIED.

#### 2.6 van der Pol, Worrall, van Hoof, Oliehoek & Welling 2020, "MDP Homomorphic Networks: Group Symmetries in Reinforcement Learning", NeurIPS 2020
Link: https://arxiv.org/pdf/2006.16908 (Section 2.2 "MDP with Symmetries"; Fig. 2).
Quotes:
- "MDP homomorphic networks are neural networks that are equivariant under symmetries in the joint state-action space of an MDP." (Abstract).
- "We define a state transformation and a state-dependent action transformation as Lg : S → S and Kgs : A → A respectively." (Section 2.2).
What it shows: builds equivariance to a known group into policy and value networks, for fully observed MDPs. The group is given, not learned.
(a) Yes, jointly on states and actions. (b) No. (c) No.
Overlap: C5 medium (the homomorphism label). C1 low.
Status: VERIFIED.

#### 2.7 van der Pol, Kipf, Oliehoek & Welling 2020, "Plannable Approximations to MDP Homomorphisms: Equivariance under Actions", AAMAS 2020
Link: https://arxiv.org/pdf/2002.11963 (Abstract; Section 5).
Quote: "We introduce a contrastive loss function that enforces action equivariance on the learned representations. We prove that when our loss is zero, we have a homomorphism of a deterministic Markov Decision Process (MDP)." (Abstract). Also: "we obtain better representations in fewer epochs compared to representation learning approaches using reconstructions" (Abstract).
What it shows: a latent-transition loss learns an MDP homomorphism in deterministic, fully observed MDPs. No symmetric-environment experiment.
(a) Action equivariance, no group. (b) No. (c) Yes, against reconstruction.
Overlap: C5 medium.
Status: VERIFIED.

#### 2.8 Li, Walsh & Littman 2006, "Towards a Unified Theory of State Abstraction for MDPs", ISAIM 2006
Link: http://rbr.cs.umass.edu/aimath06/proceedings/P21.pdf (Section 3, Definition 3).
Quotes:
- "A model-irrelevance abstraction φmodel is such that for any action a and any abstract state s̄, φmodel (s1 ) = φmodel (s2 ) implies Rsa1 = Rsa2" and the matching transition condition (Definition 3).
- "Intuitively, φmodel preserves the one-step model (e.g., bisimulation [11])" (Section 3).
What it shows: a hierarchy of abstractions for fully observed MDPs, with model-irrelevance (bisimulation) the finest of the five.
(a) No. (b) No. (c) No.
Overlap: C5 low (definitional source only).
Status: VERIFIED.

#### 2.9 Givan, Dean & Greig 2003, "Equivalence notions and model minimization in Markov decision processes", Artificial Intelligence 147
Link: https://engineering.purdue.edu/~givan/papers/mm.pdf (author-hosted version; Section 4; Section 5.4).
Quotes:
- "The coarsest bisimulation (stochastic bisimilarity) gives the smallest model, which we call the “minimal model” of the original MDP." (Section 4).
- "The simplest way of using model-reduction techniques to solve partially observable MDPs (POMDPs) is to apply the model-minimization algorithm to the underlying fully observable MDP using an initial partition that distinguishes on the basis of both reward and observation model." (Section 5.4).
What it shows: defines stochastic bisimulation and the minimal model. For POMDPs it seeds the partition with the observation model.
(a) No. (b) No. (c) No.
Overlap: C5 high for terminology. Section 5.4 is the precise reason the compass decides the quotient: a compass reading that differs between g-related states splits them in the initial partition [INFERRED].
Status: VERIFIED (author version; I did not fetch the Elsevier page).

#### 2.10 Ravindran & Barto 2003, "SMDP Homomorphisms: An Algebraic Approach to Abstraction in Semi-Markov Decision Processes", IJCAI 2003; and Ravindran 2004, PhD thesis, UMass Amherst
Links: https://www.ijcai.org/Proceedings/03/Papers/145.pdf (Section 3); https://www.cse.iitm.ac.in/~ravi/papers/thesis.pdf (Chapter 4, Theorem 7).
Quotes:
- "The state-dependent action mapping allows us to model symmetric equivalence in MDPs and SMDPs." (IJCAI 2003, Section 3).
- "Any subgroup of the symmetry group of an SMDP induces an equivalence relation on Ψ, which can also be induced by a suitably defined homomorphism [Ravindran and Barto, 2001]. Therefore we can model symmetric equivalence as a special case of homomorphic equivalence." (IJCAI 2003, Section 3).
- "Theorem 7: Let G ≤ AutM be a subgroup of automorphisms of M = hS, A, Ψ, P, Ri. The partition BG is a reward respecting SSP partition of M." (Thesis, Chapter 4).
- "Often the designer has prior knowledge of the structure of the problem and can identify some subgroup of the symmetry group or a partial homomorphism to employ in minimization." (Thesis).
What it shows: any subgroup of the automorphism group gives a quotient MDP. The designer chooses the subgroup. Symmetric states merge with action recoding (E in A equals N in B).
(a) Yes, on states and actions. (b) No. (c) No.
Overlap: C1 high on the "subgroup of the symmetry group" idea. The paper's addition is that the agent's own self-motion encoding selects the subgroup, with no action recoding [INFERRED].
Status: VERIFIED.

#### 2.11 Castro, Panangaden & Precup 2009, "Equivalence Relations in Fully and Partially Observable Markov Decision Processes", IJCAI 2009
Link: https://www.ijcai.org/Proceedings/09/Papers/276.pdf (Abstract; Section 1).
Quotes:
- "We focus on two different equivalence notions: bisimulation [Givan et al., 2003] and a notion of trace equivalence, under which states are considered equivalent if they generate the same conditional probability distributions over observation sequences (where the conditioning is on action sequences)." (Abstract).
- "Moreover, in POMDPs, trace equivalence is intimately related to predictive state representations (PSRs)" (Section 1).
What it shows: in POMDPs, the equivalence a predictor induces is trace equivalence; its relation to bisimulation depends on the observability.
(a) No. (b) No. (c) No.
Overlap: C5 high (the correct name for a reward-free predictive quotient).
Status: VERIFIED.

#### 2.12 Nguyen, Baisero, Klee, Wang, Platt & Amato 2023, "Equivariant Reinforcement Learning under Partial Observability", CoRL 2023
Link: https://arxiv.org/pdf/2408.14336 (Section 4, Definitions 1-2 and Theorem 1; Appendix B.2, Lemma 1). Venue from the arXiv comment "Conference on Robot Learning, 2023".
Quotes:
- "Definition 1. We say a POMDP PG = (S, A, Ω, b0 , T, R, O) is group-invariant with respect to group G if it satisfies the following invariant properties for all g ∈ G" (Section 4), followed by invariance of T, R, O and b0.
- "Definition 2. Group operation g acts on history ht according to ght := (go0 , ga0 , . . . , gat−1 , got )." (Section 4).
- "Lemma 1. The belief function of a group-invariant POMDP (as defined by Definition 1) is groupinvariant, Pr(gs | gh) = Pr(s | h) ." (Appendix B).
What it shows: in a POMDP whose dynamics, observations and prior are invariant under G, the belief is equivariant. The optimal value is invariant and some optimal policy is equivariant.
(a) Yes, jointly on states, actions and observations. (b) No. (c) No.
Overlap: C2 high. If g acts trivially on the agent's inputs, then gh = h and the posterior is G-invariant; that is the paper's theorem [INFERRED]. The paper does not cite this lemma.
Status: VERIFIED.

#### 2.13 Chang, Park, Seo, Horowitz, Lee & Choi 2026, "Partially Equivariant Reinforcement Learning in Symmetry-Breaking Environments", ICLR 2026
Link: https://arxiv.org/pdf/2512.00915 (Abstract).
Quote: "real-world environments almost never realize fully group-invariant MDPs; dynamics, actuation limits, and reward design usually break symmetries, often only locally." (Abstract).
What it shows: gates between invariant and standard Bellman backups where symmetry breaks.
(a) Yes. (b) No. (c) No.
Overlap: low.
Status: VERIFIED.

#### 2.14 Caselles-Dupré, Garcia-Ortiz & Filliat 2019, "Symmetry-Based Disentangled Representation Learning requires Interaction with Environments", NeurIPS 2019
Link: https://arxiv.org/pdf/1904.00243 (Abstract).
Quote: "Symmetry-Based Disentangled Representation Learning cannot only be based on static observations: agents should interact with the environment to discover its symmetries." (Abstract).
What it shows: a static autoencoder cannot learn group structure; transitions conditioned on actions are needed.
(a) Yes, group acting on world states. (b) No. (c) Partly: static observations versus interaction.
Overlap: C4 low to medium.
Status: VERIFIED (abstract). Venue NeurIPS 2019 is from my knowledge, not from a fetched page: NOT VERIFIED.

### Q6. Predictive-state and causal-state theory

#### 2.15 Zhang, Lipton, Pineda, Azizzadenesheli, Anandkumar, Itti, Pineau & Furlanello 2019, "Learning Causal State Representations of Partially Observable Environments", arXiv:1906.10437 (v2, 2021)
Link: https://arxiv.org/pdf/1906.10437 (Abstract; Section 4.1).
Quotes:
- "we propose an algorithm to approximate causal states, which are the coarsest partition of the joint history of actions and observations in partially-observable Markov decision processes (POMDP). Our method learns approximate causal state representations from RNNs trained to predict subsequent observations given the history." (Abstract).
- "provide theoretical guarantees on the optimality of the continuous version of this causal state representation under Lipschitz assumptions by proving equivalence to bisimulation" (Abstract).
- "We note that when f (ŝt , at ) is maximally predictive of the subsequent observations (the future O≥t ), ŝt constitutes a sufficient statistic of the latent states S>t ." (Section 4.1).
- "Theorem 1 (Causal States are Bisimilar) If two observation sequences belong to the same causal state as per Theorem 1, they are also bisimilar as per Theorem 4." (Section 3.1; proof in Appendix A).
- "we fold the reward into the observation seen by the agent, i.e., O := (O, R) in the taskspecific setting." (Section 3).
What it shows: an RNN trained on next-observation prediction, with a reward-prediction loss L_R beside the observation loss, yields states that approximate the coarsest predictive partition of action-observation histories. The bisimulation theorem is one-directional (same causal state implies bisimilar), with reward folded into the observation.
(a) No group. (b) No. (c) No.
Overlap: C5 high; this is the direct prior for "the quotient as a by-product of a network trained to predict". C1 high for the general mechanism.
Status: VERIFIED (arXiv; I found no journal version).

#### 2.16 Littman, Sutton & Singh 2002, "Predictive Representations of State", NIPS 14 (2001 conference)
Link: https://proceedings.neurips.cc/paper_files/paper/2001/file/1e4d36177d71bbb3558e43af9577d70e-Paper.pdf (Abstract).
Quotes:
- "We show that states of a dynamical system can be usefully represented by multi-step, action-conditional predictions of future observations." (Abstract).
- "We show that any system has a linear predictive state representation with number of predictions no greater than the number of states in its minimal POMDP model." (Abstract).
What it shows: state can be defined as action-conditional predictions of future observations, so states with identical predictions are one state.
(a) No. (b) No. (c) No.
Overlap: C5 medium; C1 medium.
Status: VERIFIED.

#### 2.17 Shalizi & Crutchfield 2001, "Computational Mechanics: Pattern and Prediction, Structure and Simplicity", J. Stat. Phys. 104
Link: https://arxiv.org/pdf/cond-mat/9907176 (Section on causal states, Definition 5; Remark 3). Journal listing seen in a search result at https://link.springer.com/article/10.1023/A:1010388907793; the journal page was not fetched.
Quotes:
- "we could define an equivalence relation ∼ǫ such that two histories are equivalent if and only if they have the same conditional distribution of futures, and then define causal states as the equivalence classes generated by ∼ǫ . (In fact, this was the original approach [6].)" (causal-states section).
- "we have also shown that causal states are minimal sufficient statistics." (Remark 3).
- "Any subgroups of an ǫ-machine’s semi-group are, in fact, symmetries in the more familiar sense." (later section).
What it shows: the optimal predictor's state is the class of histories with identical conditional futures, and it is the minimal sufficient statistic for prediction. Reference [6] is Crutchfield & Young 1989.
(a) No environment group; it discusses the ε-machine's own semigroup as "generalized symmetries". (b) No. (c) No.
Overlap: C1 and C5 high for the general principle that a predictor represents a quotient of histories.
Status: VERIFIED (arXiv version).

#### 2.18 Crutchfield & Young 1989, "Inferring Statistical Complexity", Phys. Rev. Lett. 63, 105-108
Link: abstract on the author page https://csc.ucdavis.edu/~cmg/compmech/pubs/ISCTitlePage.htm. The APS full text returned JSON, not the article.
Quote (abstract): "A technique is presented that directly reconstructs minimal equations of motion from the recursive structure of measurement sequences."
What it shows: origin of the causal-state construction, per Shalizi & Crutchfield's attribution above.
Overlap: C5 medium.
Status: NOT VERIFIED (full text not fetched; abstract only, from the author's page).

#### 2.19 Barnett & Crutchfield 2015, "Computational Mechanics of Input-Output Processes: Structured transformations and the ε-transducer"
Link: https://arxiv.org/pdf/1412.2690 (Section VIII). The arXiv comment says "Updated to conform to published version"; Zhang et al. 2019 cite it as J. Stat. Phys. 161(2). I did not fetch the journal page.
Quote: "In the case of channels, though, we wish to predict the channel’s future output given the channel’s past inputs and outputs and the channel’s future input. This leads to a new causal equivalence relation" (Section VIII).
What it shows: causal states for processes with inputs. This is the pRNN's setting: encoded actions in, observations out [INFERRED].
(a) No. (b) No. (c) No.
Overlap: C5 high for terminology; C1 medium.
Status: VERIFIED (arXiv version).

### Q2. Learned hippocampal-map models

#### 2.20 Raju, Guntupalli, Zhou, Wendelken, Lazaro-Gredilla & George 2024, "Space is a latent sequence: A theory of the hippocampus", Science Advances 10, eadm8470
Link: https://pmc.ncbi.nlm.nih.gov/articles/PMC11290523/ (fetched as Europe PMC XML; Results, place-field repetition paragraph; Fig. 4B-C).
Quotes:
- "All of them result from state aliasing due to the difficulty in creating different latent states for temporal contexts that are identical for long number of steps."
- "We also considered a layout in which the two rooms were abutted by rotating them such that their orientations differed by 180. In ( 29 ), it was reported that place field repetition disappears in the different orientation setting."
- "With CSCGs, in the absence of an external “compass,” we observe that place field repetition persists in the modified layout, even after the introduction of an asymmetric connection between the two rooms."
- "If the sensory input to CSCG is augmented with an external head direction input, then the different orientation setting results in unique place fields in CSCGs, similar to what is observed in ( 29 )."
- Fig. 4B legend: "( B ) A CSCG was first trained on a layout comprising two visually identical rooms in the same orientation connected by a corridor. Place fields were computed in a layout where the two rooms were rotated such that their orientations differed by 180."
- Fig. 4C legend: "( C ) However, when we retrained the CSCG in the layout with asymmetric connectivity, we observed that the place field repetition disappeared."
Reference (29) is Fuhs et al. 2005.
What it shows: a CSCG trained on same-orientation rooms repeats fields there and still repeats when tested, without retraining, on the 180-degree-rotated layout. Retrained on the rotated layout with an asymmetric connection and no compass, the repetition disappeared. The head-direction result is one sentence with no figure. I found no condition in which the CSCG was retrained on a rotated layout with a symmetric connection.
(a) No group formalism. (b) No; the head-direction input adds information and breaks the symmetry at once. (c) No.
Overlap: C6 high, C1 high, C3 medium. This is the closest learned-model precedent for the paper's central qualitative claim. The manuscript (line 1164) reads it as "folding even when the rooms are rotated"; that describes a transfer test, so qualify it.
Status: VERIFIED.

#### 2.21 George, Rikhye, Gothoskar, Guntupalli, Dedieu & Lazaro-Gredilla 2021, "Clone-structured graph representations enable flexible learning and vicarious evaluation of cognitive maps", Nature Communications 12, 2392
Link: https://www.nature.com/articles/s41467-021-22559-5 (Abstract; Introduction; Results on aliased rooms).
Quotes:
- "We show that CSCGs can explain a variety of cognitive map phenomena such as discovering spatial relations from aliased sensations" (Abstract).
- "The aliasing is global: instantaneous observations do not identify the room, corridor, or location within a room." (Results).
What it shows: disambiguation of aliased observations by sequence context. It does not analyse a symmetry that makes contexts identical.
(a) No. (b) No. (c) No.
Overlap: C1 medium.
Status: VERIFIED.

#### 2.22 Whittington, Muller, Mark, Chen, Barry, Burgess & Behrens 2020, "The Tolman-Eichenbaum Machine", Cell 183
Link: https://pmc.ncbi.nlm.nih.gov/articles/PMC7707106/ (fetched as Europe PMC XML; STAR Methods).
Quotes:
- "To answer this question cleanly, and to know that transition structure is the sole cause, we do not use environments with sensory correlations."
- "For example, the network will see “banana, north, tree, east, book, south, door …”"
What it shows: TEM predicts next observations from allocentric action sequences. It does not test symmetric or aliased arenas.
(a) No. (b) No. (c) No.
Overlap: C1 low. The manuscript's statement that an invariant action code "folds it as ours folds" is the manuscript's inference, not TEM's result.
Status: VERIFIED.

#### 2.23 Stachenfeld, Botvinick & Gershman 2017, "The hippocampus as a predictive map", Nature Neuroscience 20
Link: bioRxiv preprint https://www.biorxiv.org/content/10.1101/097170v1.full.pdf (posted 28 December 2016; Fig. 11 and its Methods). The journal version was not fetched.
Quote: "Corresponding states in the different rooms were mapped to the same index in the adjacency matrix to simulate local state aliasing as the initial condition." (Methods for Fig. 11).
What it shows: in the SR model, aliasing of compartments is imposed by hand, then released.
(a) No. (b) No. (c) No.
Overlap: C1 medium. It supports the manuscript's line that in the SR the aliasing is "an assumption, not a result".
Flag [INFERRED]: the manuscript's Introduction says the SR "inherits it exactly, because positions related by a symmetry of the transition structure have identical expected future occupancy". For a tabular SR, M(gs, gs') = M(s, s'), so the rows of s and gs are permutations of each other, not identical. They become identical only when occupancy is measured over aliased observation features (successor features). Check this sentence.
Status: VERIFIED for the preprint; NOT VERIFIED for the Nature Neuroscience version.

#### 2.24 Levenstein, Efremov, Henha Eyono, Peyrache & Richards 2024, "Sequential predictive learning is a unifying theory for hippocampal representation and replay", bioRxiv 10.1101/2024.04.28.591528
Links: v1 (29 April 2024) https://www.biorxiv.org/content/10.1101/2024.04.28.591528v1.full.pdf; v2 (4 June 2024) https://www.biorxiv.org/content/10.1101/2024.04.28.591528v2.full.pdf (Results; Fig. 3e; Fig. S2; Fig. S14). A v3 URL returned HTML, not a PDF; I found no later version.
Quotes (v2):
- "Interestingly, despite the ability of all masked networks to solve the prediction task and develop spatially tuned cells, only sequential networks trained with speed and head direction (HD) formed a cognitive map (Figure 3e, f)."
- "Specifically, an attractive manifold (low SW Dist) only emerged in networks trained to predict at least two time-steps of masked observations (Figure 3e) and the mapping to space (high sRSA) didn't emerge in one-step masked networks or in sequential networks receiving action identity or speed and angular velocity"
- Fig. 3 legend: "with k=0 (autoencoder), k=1 (single-step), and k=2-6 (sequential), each trained with one hot (action), speed+HD, and speed+AV encoding of the action input"
- "B: Sensory input in the environment is redundant – different positions in the environment can have identical sensory inputs." (Fig. S2).
- "Spatial representation and neural manifold in a gridworld environment with a high degree of redundancy (aliasing)." (Fig. S14).
Quote (v1, Methods): "An 18x18 L-shaped room (Figure 1A) was"
What it shows: the k=0 versus k=1 versus k>=2 comparison, crossed with three action encodings, already exists. A map forms only for k>=2 with speed plus head direction. Aliasing is local, in an L-shaped room, not a group symmetry.
(a) No. (b) Partly: speed+HD versus speed+AV differ in how the input transforms under rotation, but entropy is not matched and the arena has no symmetry. (c) Yes.
Overlap: C4 high. The abstract's "One step of prediction recruits the compass, restores the fold, and lets the network replay" conflicts with this source's k>=2 requirement unless the measures differ [INFERRED]. State the difference explicitly.
Status: VERIFIED.

#### 2.25 Recanatesi, Farrell, Lajoie, Deneve, Rigotti & Shea-Brown 2021, "Predictive learning as a network mechanism for extracting low-dimensional latent space representations", Nature Communications 12, 1417
Link: https://www.nature.com/articles/s41467-021-21696-1 (Results, predictive versus non-predictive comparison; group-theoretic paragraph before the Discussion).
Quotes:
- "training 50 different networks of smaller size (100 neurons) on either the predictive task or a non-predictive version in which the network outputs observations received on the current timestep."
- "By contrast, as an autoencoder does not compute the action of a group element on its input, is not generally expected to build a representation with structure induced by that group."
What it shows: predictive RNNs extract latent structure better than matched non-predictive ones; actions act as group generators on the representation.
(a) The translation subgroup of SE(2) acting through actions; no environment symmetry. (b) No. (c) Yes.
Overlap: C4 medium to high (matched non-predictive control plus a group-theoretic reason).
Status: VERIFIED.

#### 2.26 Uria, Ibarz, Banino, Zambaldi, Kumaran, Hassabis, Barry & Blundell 2020, "The Spatial Memory Pipeline: a model of egocentric to allocentric understanding in mammalian brains", bioRxiv 10.1101/2020.11.11.378141
Link: https://www.biorxiv.org/content/10.1101/2020.11.11.378141v1.full.pdf (Results, head-direction correction analysis).
Quote: "The remaining images (160/512) did not result in a single attractor point, possibly reflecting the geometrical symmetries of the environment. Interestingly, upon visual examination, these images usually lack distal cues and correspond to views of walls and corners (Fig 3I)."
Note: the bib title "A model of egocentric to allocentric understanding in mammalian brains" omits the leading "The Spatial Memory Pipeline:" seen on the PDF.
Overlap: C1 low (symmetric views leave heading ambiguous).
Status: VERIFIED.

#### 2.27 Gornet & Thomson 2024, "Automated construction of cognitive maps with visual predictive coding", Nature Machine Intelligence 6, 820-833
Link: https://www.nature.com/articles/s42256-024-00863-1 (Results, circular corridor; Fig. 4).
Quotes:
- "We introduce a circular corridor (Fig. 4a ) to introduce visual scenes that are visually identical—rather than visually similar—yet spatially different."
- "The auto-encoder fails to recover spatial information in areas with visual degeneracy: it maps the two distinct red rooms to the same location (Fig. 4e )."
- "Without any past information, the auto-encoder cannot distinguish the two different red rooms and produces a high prediction error in these locations." (Fig. 4e legend).
What it shows: an autoencoder merges identical-looking rooms; a predictive coder separates them. The autoencoder encodes a single image with no past observations, so the contrast mixes the objective with access to history. The two red rooms have different neighbours, so sequence context can separate them; there is no group symmetry [INFERRED from the room order "red, green, red, blue and yellow"].
(a) No. (b) No. (c) Yes.
Overlap: C4 medium. It is the non-symmetric control case of C1: prediction removes aliasing when context differs.
Status: VERIFIED.

#### 2.28 Yu, Sun, Jin et al. 2025, "Self-motion as a structural prior for coherent and robust formation of cognitive maps", arXiv:2512.20044
Link: https://arxiv.org/pdf/2512.20044 (Abstract; Fig. 1 legend).
Quote: "the hypothesized role of self-motion as a geometric and temporal scaffold that constrains the evolution of latent spatial representations when sensory cues are unreliable or ambiguous." (Fig. 1 legend).
Overlap: C1 low. No symmetry group, no invariance analysis.
Status: VERIFIED.

#### 2.29 Abrate, Muessig, Bassett, Tan, Cacucci, Wills & Barry 2026, "From movement to cognitive maps: recurrent neural networks reveal how locomotor development shapes hippocampal spatial coding", ICLR 2026 (bioRxiv 10.64898/2025.12.30.696864)
Link: https://www.biorxiv.org/content/10.64898/2025.12.30.696864v2.full.pdf (Abstract only read).
Overlap: low on the abstract. I did not read the body for symmetry content.
Status: VERIFIED (abstract only).

### Q3. Biology framing (not covered by BIOLOGY_LEDGER.md, so fetched)

BIOLOGY_LEDGER.md covers Zhang 2022, LaChance 2024, Laurent 2026 and the anatomy. It does not quote Jeffery 2023, Grieves 2016 or Grieves 2018. Its section 5 records that "Neither [Spiers 2015 nor Grieves 2016] recorded HD cells at all."

#### 2.30 Jeffery 2023, "Symmetries and asymmetries in the neural encoding of 3D space", Phil. Trans. R. Soc. B 378, 20210452
Link: https://pmc.ncbi.nlm.nih.gov/articles/PMC9745873/ (fetched as Europe PMC XML; Section 3(a) place cells, 3(b) head direction cells).
Quotes:
- "The repeating of place fields between one environmental sub-compartment and the next, in situations where the boxes have the same orientation in the room, is a translational symmetry, which echoes the translational symmetry of the environment itself."
- "Overall, these experiments suggest that directional information is the prime symmetry-breaking cue for place cells, such that in similar environments that have the same alignment the cells will produce the same pattern, while in similar environments with different alignment they will remap. It seems that the mismatch between environment layout and global direction is important."
- "With head direction cells, as with place cells, it is initially the rotational asymmetry that is salient, because it imposes a polarization on an otherwise rotationally symmetric environment"
- "However, because the overall environment has rotational symmetry, in the absence of symmetry-breaking environmental or self-motion cues the asymmetric firing of the cells would nevertheless randomly fluctuate from one direction to the other between one recording trial and the next since the system has no way to tell which direction is which—they both look the same. For global consistency, some other asymmetric environmental cue needs to break the symmetry." (Section 3(b)).
- "By contrast with this translational symmetry, the head direction signal has a rotational asymmetry: that is to say, it shows only a onefold rotational symmetry" (Fig. 4 legend; the XML renders "asymmetry" as "a symmetry" because of markup).
What it shows: frames repetition as a symmetry, names directional information as the symmetry-breaking cue, and notes that in a rotationally symmetric 2-box nothing tells the head-direction system which direction is which. It does not separate the amount of directional information from its invariance. It frames the question as whether a cue is asymmetric. The only use of "invariant" I found is the general definition of symmetry.
Overlap: C6 high, C1 medium, C3 low.
Status: VERIFIED. Both phrases the manuscript quotes at lines 1170-1172 are present.

#### 2.31 Grieves, Jenkins, Harland, Wood & Dudchenko 2016, "Place field repetition and spatial learning in a multicompartment environment", Hippocampus 26, 118-134
Link: https://pmc.ncbi.nlm.nih.gov/articles/PMC4745022/ (fetched as Europe PMC XML; Introduction; Discussion).
Quotes:
- "This finding suggests that directional information is sufficient to cause remapping between identical compartments." (Introduction, on Fuhs et al. 2005).
- "suggesting that directional information provided by the configuration of the radial maze and/or angular self‐motion is sufficient to allow place field discrimination between visually and geometrically similar local compartments." (Discussion).
What it shows: the deciding factor is stated as directional information or angular self-motion. No distinction between information content and invariance.
Overlap: C6 high (data); C3 none.
Status: VERIFIED.

#### 2.32 Grieves, Duvelle & Dudchenko 2018, "A boundary vector cell model of place field repetition", Spatial Cognition & Computation 18, 217-256
Link: accepted manuscript at https://discovery.ucl.ac.uk/id/eprint/10046414/1/A%20boundary%20vector%20cell%20model%20of%20place%20field%20repetition.pdf (Discussion).
Quotes:
- "because local orientation and geometry in the parallel maze are highly similar for each compartment, BVC representations are nearly identical in each. However, in the radial maze, the shift in the allocentric angles and positions of the compartment walls and doorways disrupts this, resulting in divergent representations for each compartment."
- "They found that after disrupting the activity of HD cells, place field repetition could be observed even in connected compartments that place cells normally differentiate. It is unknown what effect disruption of the HD system has on boundary cells."
What it shows: BVC model; the radial-maze separation comes from allocentric wall angles. No invariance-versus-information statement.
Overlap: C6 medium.
Status: VERIFIED (accepted manuscript, not the publisher version).

#### 2.33 Harland, Grieves, Bett, Stentiford, Wood & Dudchenko 2017, "Lesions of the Head Direction Cell System Increase Hippocampal Place Field Repetition", Current Biology 27, 2706-2712
Link: https://pmc.ncbi.nlm.nih.gov/articles/PMC5607353/ (fetched as Europe PMC XML; Summary).
Quote: "Thus, directional information provided by the head direction cell system appears essential for the angular disambiguation by place cells of visually identical compartments." (Summary).
Overlap: C6 high. Framed as directional information, not invariance.
Status: VERIFIED.

#### 2.34 Spiers, Hayman, Jovalekic, Marozzi & Jeffery 2015, "Place Field Repetition and Purely Local Remapping in a Multicompartment Environment", Cerebral Cortex 25, 10-25
Link: https://pmc.ncbi.nlm.nih.gov/articles/PMC4400414/ (fetched as Europe PMC XML; Abstract).
Quote: "Our results reveal the limited capacity of the path integrator to drive pattern separation in hippocampal representations, and suggest that doorways may play a privileged role in segmenting the neural representation of space." (Abstract).
Overlap: C6 medium. Relevant to the open manuscript defect #25 (distance walked can in principle break a translation); Spiers et al. report the path integrator does not do this.
Status: VERIFIED.

### Q4. Holding information fixed while changing equivariance

#### 2.35 Kaba & Ravanbakhsh 2023, "Symmetry Breaking and Equivariant Neural Networks", NeurIPS 2023 Workshop on Symmetry and Geometry in Neural Representations
Link: https://arxiv.org/pdf/2312.09016 (Section 2, Propositions 1-3; Appendix C.4).
Quotes:
- "Proposition 1 (Curie’s Principle) Let ϕ be an equivariant function and Gx denote the stabilizer subgroup of x. Then, Gϕ(x) ≥ Gx , ∀x ∈ X ."
- "An equivariant function therefore cannot map an orbit of type [Gx ] to an orbit of type that is not coarser than [Gx ]"
What it shows: an equivariant map cannot shrink the stabilizer of its input. Symmetry breaking needs an input whose stabilizer is smaller.
(a) General group action. (b) Implicitly: what matters is the stabilizer, not an information measure; no entropy-matched manipulation. (c) No.
Overlap: C3 high for the principle; C2 medium (the belief map is G-equivariant, so it inherits the history's stabilizer [INFERRED]).
Status: VERIFIED.

#### 2.36 Smidt, Geiger & Miller 2021, "Finding symmetry breaking order parameters with Euclidean neural networks", Phys. Rev. Research 3, L012002
Link: https://arxiv.org/pdf/2007.02005 (Abstract; introduction). Journal reference from the search listing at https://link.aps.org/pdf/10.1103/PhysRevResearch.3.L012002; journal page not fetched.
Quotes:
- "We demonstrate that symmetry equivariant neural networks uphold Curie’s principle" (Abstract).
- "(2) Gradients of an invariant loss function acting on both the network and target outputs can be used to recover the form (representation) of symmetry-breaking information missing from the network input." (Introduction).
What it shows: symmetry-breaking information is characterised by its representation type, that is, how it transforms. This is the closest statement to C3 and C8 that I found.
Overlap: C3 medium to high; C8 medium.
Status: VERIFIED (arXiv version).

#### 2.37 Xie & Smidt 2024, "Equivariant Symmetry Breaking Sets", TMLR (10/2024)
Link: https://arxiv.org/pdf/2402.02681 (Abstract).
Quote: "By construction ENNs cannot produce lower symmetry outputs given a higher symmetry input." and "we design sets of symmetry breaking objects which we feed into our network based on the symmetry of our inputs and outputs." (Abstract).
Overlap: C3 medium. The compass is a symmetry-breaking object in this sense [INFERRED].
Status: VERIFIED.

#### 2.38 Tishby, Pereira & Bialek 1999, "The information bottleneck method", arXiv:physics/0004057
Link: https://arxiv.org/pdf/physics/0004057 (Abstract).
Quote: "We define the relevant information in a signal x ∈ X as being the information that this signal provides about another signal y ∈ Y ."
What it shows: the standard definition of task-relevant information as mutual information with a target variable, not the signal's entropy.
Overlap: C8 medium. It names the quantity the cold reader asks for: information about the orbit element.
Status: VERIFIED.

Q4 answer: I did not find any learned-model study, or any equivariant-network study, that holds the entropy of an input fixed and varies only its transformation under a group. Theory (Kaba & Ravanbakhsh 2023; Smidt et al. 2021; Xie & Smidt 2024) states that the stabilizer of the input decides symmetry breaking. Levenstein et al. 2024 vary the action encoding (one-hot, speed+HD, speed+AV) but do not match entropy and use an asymmetric room. Raju et al. 2024 add a head-direction input, which changes information and invariance together.

### Q5. Terminology: "fold"

#### 2.39 Montufar, Pascanu, Cho & Bengio 2014, "On the Number of Linear Regions of Deep Neural Networks", NIPS 2014
Link: https://arxiv.org/pdf/1402.1869 (Section 2.4 "Identification of Inputs as Space Foldings"; Fig. 2). Proceedings page title confirmed at https://papers.nips.cc/paper_files/paper/2014/hash/fa6f2a469cc4d61a92d96e74617c3d2a-Abstract.html.
Quotes:
- "A map F that identifies two subsets S and S′ can be considered as an operator that folds its domain in such a way that the two subsets S and S′ coincide and are mapped to the same output."
- "For instance, the absolute value function g : R2 → R2 from Eq. (2) folds its domain twice (once along each coordinate axis), as illustrated in Fig. 2 (a). This folding identifies the four quadrants of 2-D Euclidean space."
- "Figure 3: Space folding of 2-D space in a non-trivial way. Note how the folding can potentially identify symmetries in the boundary that it needs to learn."
What it shows: the coordinator's recollection is correct. "Fold" here means a many-to-one identification of input regions. The worked example is a reflection quotient (the four quadrants under two mirror reflections).
Overlap: C7 high (precedent for the identification sense).
Status: VERIFIED.

#### 2.40 Keup & Helias 2022, "Origami in N dimensions: How feed-forward networks manufacture linear separability", arXiv:2203.11355
Link: https://arxiv.org/pdf/2203.11355 (Abstract; Section 3). The arXiv comment reads "preliminary version, comments are welcome"; I found no journal version.
Quotes:
- "a feed-forward architecture has one primary tool at hand to achieve this separability: progressive folding of the data manifold in unoccupied higher dimensions." (Abstract).
- "if the hammer of a hyperplane hits the representation from an unexplored direction, no datapoints are squashed together, they are only displaced within this very coordinate. Such a mapping is nonlinear but still injective. Therefore, the hammer blow of a ReLU hyperplane that has a component into a direction in which the data manifold has no extension results in a folding of the representation into that direction" (Section 3).
What it shows: here "folding" is injective. No points are identified. This is the opposite of the paper's sense.
Overlap: C7 high, as a conflicting precedent.
Status: VERIFIED.

#### 2.41 Lewandowski, Eghbalzadeh, Heinzl, Pisoni & Moser 2025, "On Space Folds of ReLU Neural Networks", arXiv:2502.09954; and Lewandowski, Heinzl, Pisoni & Moser 2025, "The Space Between: On Folding, Symmetries and Sampling", ICLR 2025 Workshop
Links: https://arxiv.org/pdf/2502.09954 (Section 2); https://arxiv.org/pdf/2503.08502 (Abstract).
Quotes:
- "invariance under reflection (symmetry) can be equivalently understood as a space fold" (2502.09954, Section 2).
- "learned symmetries in the data manifold (e.g., invariance under reflection) become visible in terms of space folds" (2503.08502, Abstract).
What it shows: in the ReLU-geometry literature, "fold" is tied to reflection invariance specifically.
Overlap: C7 medium.
Status: VERIFIED.

#### 2.42 Neural-manifold usage
I searched for hippocampal or entorhinal papers that call a population manifold "folded" in the identification sense. I did not find one. A search-engine summary mentioned a "folded manifold structure in place cell coding"; I could not trace it to a fetched source, so it is not used. Two related uses of "quotient" exist:
- Di Bernardo, Valente, Mastrogiuseppe & Ostojic 2025, "Shaping manifolds in equivariant recurrent neural networks", arXiv:2511.04802 (https://arxiv.org/pdf/2511.04802). Abstract quote: "for a connectivity with a given symmetry, depending on parameters, several manifolds with different symmetry subgroups can coexist". This is about symmetry of the connectivity, not of the environment. Status: VERIFIED (abstract).
- Beshkov 2026, "A Quotient Homology Theory of Representation in Neural Networks", TMLR (05/2026) (https://arxiv.org/pdf/2502.01360). Abstract quote: "the homology groups of neural representations are isomorphic to quotient homology groups Hk (Φ(M)) ≃ Hk (M/OΦ )". Status: VERIFIED (abstract).

#### 2.43 Fold in singularity theory and the covering-map point
- Esterov, Vladimirov & Yuran 2026, "Whitney fold&cusp for algebraic surfaces, and singularities of discriminants", arXiv:2609.17448 (https://arxiv.org/pdf/2609.17448, Section 1). Quote: "A singularity is an equivalence class of germs of smooth maps (P, p) → (Q, q)" and the fold is listed as "(x, y) ↦ (x, y 2 ) (fold)". Status: VERIFIED.
- Whitney 1955, "On singularities of mappings of Euclidean spaces. I. Mappings of the plane into the plane", Annals of Mathematics 62, 374-410. Status: NOT VERIFIED (paywalled; not fetched).
- Hatcher, "Algebraic Topology", Section 1.3 (https://pi.math.cornell.edu/~hatcher/AT/AT.pdf). Quotes: "Proposition 1.40. If an action of a group G on a space Y satisfies (∗) , then : (a) The quotient map p : Y →Y /G , p(y) = Gy , is a normal covering space." and, Exercise 23 of Section 1.3, "In particular, a free action of a finite group on a Hausdorff space is a covering space action." Status: VERIFIED.
Consequence [INFERRED]: the theorem assumes G acts freely on positions. Then X -> X/G is a covering map: locally one-to-one, |G|-to-one globally, with no crease. A Whitney fold is a local, singular, two-to-one germ along a curve. A reflection quotient has a crease along the mirror line; a rotation or translation quotient under a free action has none. A reader trained in topology will read "fold" as the wrong object for C2, C4 and translation groups. Precedent (Montufar et al. 2014) exists for the identification sense, but its example is a reflection.

---

## 3. Sources I looked for and could not fetch, or fetched only in part

- Whitney 1955, Annals of Mathematics (paywalled): NOT VERIFIED.
- Crutchfield & Young 1989, Phys. Rev. Lett. full text (APS returned JSON): NOT VERIFIED; abstract only from the author page.
- Stachenfeld et al. 2017, Nature Neuroscience journal version (not open access per Europe PMC): NOT VERIFIED; the 2016 bioRxiv preprint was verified.
- Fuhs et al. 2005, J. Neurophysiol. (Europe PMC lists no PMC copy): not attempted beyond the lookup; it is cited here only through Raju et al. 2024 and Grieves et al. 2016.
- Givan et al. 2003, Elsevier journal page: not fetched; the author-hosted version was verified.
- Grieves et al. 2018, publisher version: not fetched; the UCL accepted manuscript was verified.
- Journal pages for Shalizi & Crutchfield 2001, Smidt et al. 2021 and Barnett & Crutchfield 2015: not fetched; arXiv versions were verified.
- Lawrence et al. 2025 (probabilistic symmetry breaking, ICLR 2025): I attempted it, but the arXiv ID I used (2408.11760) is a different paper (R2Det, relaxed rotation equivariance in object detection). Not verified; not used.
- NCBI PMC ID converter returned HTTP 429 (rate limit); Europe PMC was used instead.

---

## 4. Denominator

Counted from Sections 2 and 3 of this file. One work is one count; Levenstein v1 and v2 count as one, and Ravindran 2003 and the 2004 thesis count as two.
- Works attempted: 50. That is 15 for Q1, 5 for Q6, 10 for Q2, 5 for Q3, 4 for Q4, 9 for Q5, plus Lawrence et al. 2025 (wrong ID) and Fuhs et al. 2005 (lookup only).
- Verified, with at least one verbatim quote read in a fetched primary text: 46.
- Of those 46, used only for abstract-level or summary-level statements: 11 (Caselles-Dupre 2019, Chang 2026, Abrate 2026, Di Bernardo 2025, Beshkov 2026, Xie & Smidt 2024, Lewandowski 2025b, Tishby 1999, Littman 2002, Spiers 2015, Harland 2017).
- Not verified: 4 (Whitney 1955; Crutchfield & Young 1989, abstract only from the author page; Lawrence et al. 2025; Fuhs et al. 2005).
- Partly verified: Stachenfeld et al. 2017 (preprint verified, journal version not).
- Not used: the R2Det paper fetched under the wrong ID, and an untraceable "folded manifold" search summary.
- Independent re-check: 12 load-bearing sources, 13 quotes, in a separate context (Section 5).

---

## 5. Independent re-check of load-bearing quotes

A separate agent, given only the claim and the source link, re-fetched 12 sources and searched for 13 quotes. It found all 13 verbatim. Ten claims were judged fair and two partly fair. I spot-checked the two partial items and the Jeffery passage against my own extracted text. The corrections below are already in Sections 1 and 2.

| Item | Source | Quote found | Claim fair | Correction made |
|---|---|---|---|---|
| 1 | Nguyen et al. 2023, Lemma 1 | yes | yes | Location is Appendix B.2. |
| 2 | Raju et al. 2024 | yes (both) | partly | The no-compass repetition in rotated rooms is a transfer test. Retraining on the rotated layout with an asymmetric connection removed repetition without a compass. The head-direction result has no figure. I confirmed the Fig. 4B and 4C legends myself. |
| 3 | Zhang et al. 2019 | yes | partly | Training includes a reward loss. The bisimulation theorem is one-directional, with reward folded into the observation. I confirmed Theorem 1 and the O := (O, R) sentence myself. |
| 4 | Gelada et al. 2019 | yes | yes | The text does not describe the four-track autoencoder result. |
| 5 | Levenstein et al. 2024 v2 | yes | yes | None. |
| 6 | Ni et al. 2024 | yes (both) | yes | Proposition 12 is about multi-step prediction, not reconstruction. The paper has no POMDP statement about reconstruction. |
| 7 | Montufar et al. 2014 | yes | yes | None. |
| 8 | Keup & Helias 2022 | yes | yes | Injectivity applies to folds into unused dimensions; projections inside occupied dimensions are not called folds there. |
| 9 | Kaba & Ravanbakhsh 2023 | yes | yes | None. |
| 10 | Ravindran & Barto 2003 | yes | yes | The subgroup result is cited to Ravindran & Barto 2001, not proved in the 2003 paper; the 2004 thesis proves it (Theorem 7). |
| 11 | Gornet & Thomson 2024 | yes | yes | The autoencoder sees one image with no history. |
| 12 | Jeffery 2023 | yes | yes | Added the 2-box passage. My first pass missed "the head direction signal has a rotational asymmetry" because of an XML markup split; the phrase is present. |

Retraction: my first draft of Section 2.30 said the manuscript's Jeffery quote "the head direction signal has a rotational asymmetry" was not in the source. That was wrong. The phrase is present; the XML split it as "a symmetry".

## 6. Two manuscript sentences to recheck (found during this check, outside Q1 to Q6)

- Line 89 [INFERRED]: "inherits it exactly, because positions related by a symmetry of the transition structure have identical expected future occupancy". For a tabular successor representation, the rows for s and gs are permutations of each other, not identical. They are identical only over aliased observation features.
- Line 1164: "folding even when the rooms are rotated", said of Raju et al. 2024. That result is a transfer test from same-orientation training (Section 2.20).

Citation gap: a grep of `Report/references.bib` and `Report/elife/main_best.tex` for Nguyen, Gelada, Castro, Shalizi, Crutchfield, Montufar, Kaba, Smidt, Recanatesi and Gornet, and for "causal state" and "Partial Observability", returned no matches. None of the closest prior works for C1, C2, C3, C5 or C7 is cited.
