# 02. Symmetry in machine learning: learn, exploit, or fail to break symmetry

Tags: SUPPORTED = quote read on the page named. UNVERIFIED = page not opened or quote not obtained. INFERENCE = my reasoning.
Quotes are short because the fetch tool truncates quotes. Fetch date 2026-10-15.

## 1. Equivariant RL and world models (the exploit side)

- van der Pol et al. 2020, NeurIPS, MDP homomorphic networks. https://arxiv.org/abs/2006.16908 SUPPORTED.
  Quote: "MDP homomorphic networks are neural networks that are equivariant under symmetries in the joint state-action space". Also "converge faster than unstructured baselines on CartPole, a grid world and Pong".
  Note: the symmetry is imposed by the architecture. The paper does not study whether an unconstrained network finds it.
- Wang, Walters, Platt 2022, ICLR, SO(2)-equivariant RL. https://arxiv.org/abs/2203.04439 SUPPORTED.
  Quote: "identify equivariant and invariant characteristics of the optimal Q-function and the optimal policy". Also "can be significantly more sample efficient than competing algorithms".
- Nguyen et al. 2023, CoRL, equivariant RL under partial observability. https://arxiv.org/html/2408.14336v1 SUPPORTED.
  Quote (Theorem 1): "A group-invariant POMDP has an invariant optimal Q-function". Group action on histories is defined (Definition 2). Their equivariant LSTM starts from zero cell and hidden state, which satisfies the invariant initial belief. This is the closest published statement of our fold bound for recurrent agents. The theorem holds only if the transition, observation and initial belief are exactly invariant (Definition 1: "for all g in G").
- Wang et al. 2023, ICLR, equivariant models with latent symmetry. https://arxiv.org/abs/2211.09231 SUPPORTED.
  Quote: "imposing extrinsic symmetry can actually improve performance" and "imposing incorrect symmetry can impede the model's performance".
  Relevance: a symmetry that is only approximately true still helps in some tasks and hurts in others. The line between the two cases is empirical, not theoretical.
- Higgins et al. 2018, symmetry-based disentanglement. https://arxiv.org/abs/1812.02230 SUPPORTED (abstract paraphrase; one quote: "there is no generally agreed-upon definition of disentangling"). They define disentangled representations through group actions on world states.
- Caselles-Dupre, Garcia-Ortiz, Filliat 2019, NeurIPS. https://arxiv.org/abs/1904.00243 SUPPORTED.
  Quote: "agents should interact with the environment to discover its symmetries". Relevance: symmetry in the representation is discovered from action-conditioned transitions, as in a pRNN that receives self-motion input. This is the nearest ML owner of "the map's group structure comes from the action stream".

## 2. Approximate symmetry and learned symmetry breaking

- Wang, Walters, Yu 2022, ICML. https://arxiv.org/abs/2201.11969 SUPPORTED.
  Quotes: "real-world dynamical data rarely conforms" to strict symmetry; "biased towards preserving symmetry" "but are not strictly constrained to do so".
  Mechanism (Section 3.3, ar5iv): "we add regularization terms to the loss function on the symmetry-independent weights". Weights start equal across group elements ("To prevent the model from becoming overly relaxed, we initialize"). The paper does not claim that weights deviate only when data require it. The authors say alpha places "an equivariance prior on the model to be as equivariant as possible given the data".
  Theory: Proposition 3.2 gives a lower bound on the error of a strictly equivariant model when the target is approximately equivariant (paraphrase of the fetch summary; the formula was not read).
- Finzi, Benton, Wilson 2021, NeurIPS, residual pathway priors. https://arxiv.org/abs/2112.01388 SUPPORTED.
  Quotes: "converting hard architectural constraints into soft priors" (paraphrase quote from fetch); "are resilient to approximate or misspecified symmetries"; "as effective as fully constrained models even when symmetries are exact".
  Mechanism: a sum of a constrained layer and a flexible layer with lower prior probability (search summary, not quoted). So the network leaves the symmetric subspace only when the data pay for the extra pathway. This is the one design in the ML literature that implements "break only when forced".
- Kaba and Ravanbakhsh 2023/2024, symmetry breaking and Curie's principle. https://arxiv.org/html/2312.09016v2 SUPPORTED.
  Quote: "the symmetries of the causes are to be found in the effects". Abstract: "their incapacity to break symmetry at the level of individual data samples". Proposition 1: the stabilizer of the output contains the stabilizer of the input. Relaxed equivariance (Definition 4) removes the constraint on the output stabilizer.
  Relevance: this is the formal ML version of our fold bound for a feedforward map. Our pRNN is not a pure function of the current input, so the bound applies to the history, as in Nguyen 2023.
- Lawrence, Portilheiro, Zhang, Kaba 2025, ICLR, SymPE. https://arxiv.org/html/2503.21985v1 SUPPORTED.
  Quote: "the output of an equivariant network must, by definition, have at least the same self-symmetries as the input". Fix: "equivariant conditional distributions" via "randomized canonicalization".
  Relevance: the fix adds a sampled symmetry-breaking variable. A pRNN with a room-identity cue is the biological analogue of a symmetry-breaking input.
- Smidt, Geiger, Miller 2020, symmetry-breaking order parameters. https://arxiv.org/pdf/2007.02005 UNVERIFIED (search snippet only): equivariant networks can learn input parameters that break symmetry.
- Edixhoven, Lengyel, van Gemert 2023. https://arxiv.org/abs/2308.11316 SUPPORTED.
  Quotes: group-equivariant CNNs "use subsampling to learn to break equivariance to their symmetries"; "approximately equivariant networks generalise significantly worse to unseen symmetries".
- Petrache and Trivedi 2023, NeurIPS. https://arxiv.org/abs/2305.17592 SUPPORTED.
  Quotes: results "can work with partial or approximate equivariance"; they "examine the more general question of model mis-specification"; they connect "model equivariance error and data equivariance error".
  This is the closest theorem on approximate symmetry. It bounds generalization error in terms of the gap between model and data equivariance error. It does not treat recurrent, history-dependent maps.
- Vadgama et al. 2025, NeurIPS. https://arxiv.org/abs/2501.01999 SUPPORTED.
  Quotes: "Explicit symmetry breaking via geometric reference frames consistently improves performance"; "increasing representation capacity does not fully eliminate performance gaps".
- Gruver et al. 2022, Lie derivative for learned equivariance. https://arxiv.org/abs/2210.02984 SUPPORTED (search summary): many equivariance violations come from spatial aliasing; larger, more accurate models tend to be more equivariant. This gives a measurement method (the Lie derivative) for learned, unconstrained symmetry.

## 3. Learning dynamics and symmetric fixed points

- Ziyin 2024, ICML. https://arxiv.org/abs/2309.16932 SUPPORTED.
  Quotes: "every mirror-reflection symmetry" "leads to the emergence of a constraint on the model parameters"; "This constrained solution becomes satisfied when either the weight decay or gradient noise is large"; Figure 5: "Once the model is in this submanifold, SGD cannot leave it"; Section 2.4: "at a large learning rate, the stationary conditions are favored solutions of SGD, even if they are not favored by GD".
  Scope drawback: the symmetry is in the loss as a function of parameters (rescaling, rotation, permutation of hidden units). It is not a symmetry of the task or arena. The paper does not state that symmetric data or initialization yields symmetric solutions. The fetch found no "spontaneous symmetry breaking" language. The paper does not predict over-folding of states.
- Chen, Kunin, Yamamura, Ganguli 2023, stochastic collapse. https://arxiv.org/abs/2306.04251 SUPPORTED (search summary only; quote not read). SGD is attracted to invariant sets (sparse or low-rank subnetworks) when curvature is outweighed by gradient noise. Parameter-space result again.
- Simsek et al. 2021, ICML. https://arxiv.org/abs/2105.12221 SUPPORTED (search summary). Permutation symmetry creates saddle manifolds (symmetry-induced critical subspaces) that dominate in mildly overparameterized networks. 
- Saxe et al. 2014, deep linear networks. https://arxiv.org/abs/1312.6120 SUPPORTED. Quote: "long plateaus followed by rapid transitions to lower error solutions".
  INFERENCE: in a linear model, the time to learn a mode scales inversely with its singular value, so a weak cue is learned late. I did not read the formula on the page. Verify before use.
- Shah et al. 2020, simplicity bias. https://arxiv.org/abs/2006.07710 SUPPORTED. Quote: networks "can exclusively rely on the simplest feature and remain invariant to all predictive complex features".
  Relevance: a network can drop a predictive but weak feature even when it is predictive. This matches over-folding on a weak room cue, but the paper is about classifiers on static data.
- Bengio, Simard, Frasconi 1994 (from context file, not re-fetched here). UNVERIFIED in this file.

### Is there a theorem that predicts over-folding?
No theorem found that does. Three results come close, none sufficient.
1. Exact symmetry gives an invariant subspace. Curie's principle (Kaba 2023) and Nguyen 2023 Theorem 1 say an equivariant map preserves input stabilizers. That is the fold bound. It is a statement about exact symmetry and about architecture, not about SGD on an unconstrained network.
2. Ziyin 2024 and Chen 2023 say symmetric (or simpler) parameter sets are absorbing or attractive under SGD noise and weight decay. This is a parameter-space result. INFERENCE: if the cue pathway has zero weights then the loss has an invariant set where the room cue is ignored, and weight decay would favour it. This reading is mine and untested.
3. Petrache and Trivedi 2023 bound error by the gap between model and data equivariance error. It says when a symmetric model is optimal, not that a trained unconstrained network will choose it.

## 4. Established terminology to use
- fold bound: use "quotient by the symmetry group" (orbit space X/G), "causal states", "bisimulation", "MDP homomorphism", "group-invariant POMDP" (Nguyen 2023). Do not coin.
- over-folding: nearest established terms are "perceptual aliasing" / "state aliasing" (McCallum 1995, partial observability), "model misspecification" (Petrache 2023), "extrinsic equivariance" (Wang 2023), "simplicity bias" (Shah 2020). "Learning the appropriate abstraction" (Whittington 2022).
- payoff-dependent retention: "utile distinction" (McCallum 1995, Utile Suffix Memory). McCallum's page: "creates only as much memory as needed" is from a search summary; the exact reward criterion was NOT read (UNVERIFIED; PDF not extractable).
- approximate bisimulation: Ferns et al. metrics UNVERIFIED (not opened); Taylor, Precup, Panangaden 2008 SUPPORTED: they "define a metric for measuring behavior similarity between states" and prove "the difference in the optimal value function of different states can be upper-bounded by the value of this metric". https://proceedings.neurips.cc/paper/2008/hash/6602294be910b1e3c4571bd98c4d5484-Abstract.html
  INFERENCE: a value-based merge criterion explains why distinctions whose value gap is small are cheap to drop. Our room report raises the value gap.

## 5. Answers to the questions

Do networks under approximate symmetry break it only when data or payoff force it?
- Partly, by design. RPP (Finzi 2021) and relaxed equivariance (Wang 2022) build in a prior to the symmetric solution and pay to leave it. Both are architecture or regularizer choices.
- For unconstrained networks the evidence is thin. Edixhoven 2023 and Gruver 2022 show networks learn or lose equivariance in ways set by implementation details (subsampling, aliasing). That is a caution for our fold claim (Schaeffer, Khona, Fiete 2022 make the same point).
- INFERENCE: I found no paper that varies the payoff of a symmetry-breaking cue and measures retention in a recurrent network. That gap is where our room-report result sits.

How could our result help this literature?
1. Nguyen 2023 and the Curie-principle papers treat exact symmetry. Over-folding is a measured case of misspecification in a recurrent world model: a learner reaches the quotient even though the data allow a finer one. Petrache 2023 has no recurrent or history-dependent case.
2. Retention versus payoff (0.009 to 0.668 with the room-report rate 0.008) is a dose-response curve for symmetry breaking. SymPE and RPP papers do not report one.
3. The Bayes ceiling from exact history-based inference gives a ground-truth "how much symmetry should be broken". Wang 2022 and Petrache 2023 cannot compute the optimal equivariance error in their settings; a gridworld can.
4. Bengio 1994 plus the truncation of BPTT give a testable mechanism that the equivariance literature lacks.

## 6. What is established / open / prior art / experiments

### (1) Established
- Equivariant maps cannot break input stabilizers (Kaba 2023, Lawrence 2025).
- Group-invariant POMDPs have invariant optimal Q-functions and equivariant optimal policies (Nguyen 2023 Theorem 1). Our fold bound is a special case.
- Soft or relaxed equivariance beats both strict and unconstrained models when symmetry is approximate (Wang 2022, Finzi 2021).
- Wrong symmetry hurts, extrinsic symmetry can help (Wang 2023).
- Bound on value loss for approximate homomorphisms (Taylor 2008).

### (2) Open
- Whether unconstrained recurrent networks trained by BPTT reach the quotient when symmetry is approximate, and what sets the breaking threshold.
- A theorem linking SGD on an unconstrained network to the symmetric invariant set for an input-space (not parameter-space) symmetry.
- Whether Ziyin-type absorbing sets exist for cue weights (INFERENCE).
- Retention as a function of cue payoff and cue timing in recurrent models.

### (3) Prior-art risk for over-folding
- High for the concept: perceptual aliasing and utile distinctions (McCallum 1995) already say a learner keeps a distinction only when it pays. Cite as owner; our contribution is the measurement in a pRNN against a Bayes ceiling.
- Medium: Nguyen 2023, Wang 2023 (extrinsic equivariance) and Petrache 2023 cover model-versus-data symmetry mismatch. Not for recurrent maps.
- Low: Ziyin 2024. Different symmetry.
- Unchecked: Ferns 2004 and Ravindran and Barto approximate homomorphisms (not opened); Smidt 2020 (snippet only); Chen 2023 (summary only). Whittington 2022 and Raju 2024 are in the context file and were not re-read here.

### (4) Experiments in the pRNN setup, ranked
1. Payoff dose-response with a Bayes-ceiling reference.
   - Manipulation: vary the room-report rate over {0, 0.002, 0.008, 0.032, 0.128} and the report's prediction weight; 6 networks per arm.
   - Control: report with shuffled room label (same rate, no information).
   - Prediction that can fail: retention rises monotonically with the information the report carries; the shuffled control stays at about 0.009. If retention rises with the shuffled report, the effect is input statistics, not payoff.
   - Compute: about 5 rates x 6 seeds x 2 conditions = 60 short runs; cap threads at 4 and nice 19 on cpu-angad.
2. Soft-equivariance baseline test of "break only when forced".
   - Manipulation: add an RPP-style residual pathway for the cue (a small linear cue pathway with an L2 prior) versus the plain cue input; or train with weight decay at 0 and at a large value (Ziyin).
   - Prediction that can fail: Ziyin's account predicts higher weight decay or smaller batch noise change cue-weight norm and room retention in the direction of more folding. If retention is flat in weight decay, parameter-space attractors do not explain over-folding.
   - Control: same sweep with a payoff-bearing report (experiment 1 condition).
   - Compute: 3 weight decays x 2 batch sizes x 6 seeds = 36 runs.
3. Truncation versus symmetry-attractor discrimination.
   - Manipulation: BPTT truncation length at {T, 4T} with cue-to-use delay held fixed, compared with cue delay changed at fixed truncation.
   - Prediction that can fail: Bengio-style credit assignment predicts retention falls once delay exceeds the truncation window, whatever the cue strength. Ziyin-style absorption predicts no dependence on delay. Whichever is wrong shows in the delay curve.
   - Compute: 4 delays x 2 truncations x 6 seeds = 48 runs.

## Sources
- https://arxiv.org/abs/2006.16908
- https://arxiv.org/abs/2203.04439
- https://arxiv.org/html/2408.14336v1
- https://arxiv.org/abs/2211.09231
- https://arxiv.org/abs/1812.02230
- https://arxiv.org/abs/1904.00243
- https://arxiv.org/abs/2201.11969
- https://arxiv.org/abs/2112.01388
- https://arxiv.org/html/2312.09016v2
- https://arxiv.org/html/2503.21985v1
- https://arxiv.org/abs/2308.11316
- https://arxiv.org/abs/2305.17592
- https://arxiv.org/abs/2501.01999
- https://arxiv.org/abs/2210.02984
- https://arxiv.org/abs/2309.16932
- https://arxiv.org/abs/2306.04251
- https://arxiv.org/abs/2105.12221
- https://arxiv.org/abs/1312.6120
- https://arxiv.org/abs/2006.07710
- https://proceedings.neurips.cc/paper/2008/hash/6602294be910b1e3c4571bd98c4d5484-Abstract.html
- https://papers.neurips.cc/paper_files/paper/1994/hash/d2ed45a52bc0edfa11c2064e9edee8bf-Abstract.html
