# 06. Generalization and transfer through shared representations

Scope: merging (generalization) versus separation (discrimination), and a normative rule for when to merge.
Tags: SUPPORTED = quote read on the page this session. UNVERIFIED = page not opened or no quote read. INFERENCE = mine.
Fetch tool limits quotes to 125 characters, so quotes are short.

## 1. Hippocampal-entorhinal models: structure transfers, sensory binding does not

- Whittington et al. 2020, Cell (TEM). https://www.biorxiv.org/content/10.1101/770495v2.full . SUPPORTED.
  - "medial entorhinal cells form a basis describing structural knowledge, and hippocampal cells link this basis with sensory representations"
  - "top-layer TEM representations generalise, retaining their properties across different environments"
  - "TEM performs zero-shot inference in spatial generalisation tasks"
  - "TEMs hippocampal cells, unlike their entorhinal counterparts, do not generalise"
  - Limit: "we only consider tasks where there is no noise in these inputs" (Supplementary 2.3). The structure is given as a graph family. TEM does not decide when two places should share a code.
- Whittington, McCaffary, Bakermans, Behrens 2022, Nat Neurosci review. https://ar5iv.labs.arxiv.org/html/2202.01682 . SUPPORTED.
  - "Learning, or attending to, the appropriate abstraction is a central issue of the cognitive mapping problem"
  - CSCG-type latent-state models "account for the separation of states with different futures," but "cannot profit from generalising the structure of space"
  - "a pressure to generalise versus precisely representing a single task"
  - This names our trade-off as a pressure. It gives no rule for its resolution.
- Behrens et al. 2018, Neuron, "What is a cognitive map?". Metadata confirmed via search (Neuron 100:490-509, doi 10.1016/j.neuron.2018.10.002). I could not open the full text (HTTP 429). No quote read. UNVERIFIED for content.

## 2. Humans: abstraction is chosen by cost-benefit

- Ho et al. 2022, Nature 606:129-136. https://ar5iv.labs.arxiv.org/html/2105.06948 . SUPPORTED.
  - "The value of representation for construal c is then its behavioral utility minus its cognitive cost."
  - Cost is the number of cause-effect relations in the construal. Choice is a softmax over the value.
  - Maze task: obstacles that the model predicted would be included were attended and remembered more. Authors conclude people "form task representations that optimally balance complexity and utility."
  - INFERENCE: this is the closest published normative form of our question. Utility = value of keeping a distinction. Cost = complexity of keeping it. A distinction is kept when utility exceeds cost. Ho et al. test attention to obstacles, not merged versus split place codes.
- Collins & Frank 2013, Psych Rev 120:190. https://pmc.ncbi.nlm.nih.gov/articles/PMC3974273/ . SUPPORTED.
  - Dirichlet-process prior: "the probability of reusing one of the known task-sets is proportional to the popularity of that task-set."
  - "Low α's indicate a strong prior to re-use existing hidden states in new contexts."
  - The model creates structure "leading to positive transfer, but can also lead to negative transfer."
  - Humans "have a bias to infer more structure than needed." This is a bias toward clustering of contexts, the same direction as over-folding.
  - Their mechanism for splitting is prediction error under a reused task-set. A split happens when reuse fails often enough.
- Gershman, Blei, Niv 2010, Psych Rev 117:197 (latent-cause inference, unbounded number of causes). https://www.cs.columbia.edu/~blei/papers/GershmanBleiNiv2010.pdf . Search snippet read only. Fulltext not opened. UNVERIFIED for formalism.

## 3. Complementary learning systems: separation and generalization in different pathways

- Schapiro et al. 2017, Phil Trans B 372:20160049. https://pmc.ncbi.nlm.nih.gov/articles/PMC5124075/ . SUPPORTED.
  - "there is a computational trade-off between learning the specifics of individual experiences and regularities"
  - Trisynaptic pathway (DG, CA3): "aggressive pattern separation of similar experiences." It "failed to learn regularities across episodes."
  - Monosynaptic pathway (EC-CA1): "overlapping representations in CA1 that result from full connectivity" give regularities.
  - Established stance: the brain resolves the trade-off by running both codes in parallel. It does not choose one code per place.
  - INFERENCE: a single-pathway pRNN has to pick one point on the trade-off. Over-folding in a pRNN is then a statement about where a single recurrent code lands.

## 4. Generalization theory between similar inputs

- Canatar, Bordelon, Pehlevan 2021, Nat Commun 12:2914. https://ar5iv.labs.arxiv.org/html/2006.13198 . SUPPORTED.
  - "kernel regression fits successively higher spectral modes of the target function"
  - "modes ρ with large eigenvalues ηρ are learned more rapidly as P increases than modes with small eigenvalues."
  - Target-model alignment is cumulative power C(ρ) in the top modes. Higher C(ρ) gives lower error at every sample size.
  - The paper does not discuss functions that change fast between nearby inputs (confirmed by the fetch). INFERENCE: if two symmetry partners are near in kernel distance, the difference between their targets sits in low-eigenvalue modes. These modes need more samples. At small P the learner fits the symmetric part only. This predicts a sample-count dependence of the merge, not just a payoff-rate dependence.
  - Caveat: this is the kernel/NTK regime. A pRNN with BPTT is outside it. The link to feature learning is untested. INFERENCE.
- Sims 2018, Science 360:652. https://sites.socsci.uci.edu/~rfutrell/teaching/itl-davis/readings/sims2018efficient.pdf . Search snippets only (abstract level). UNVERIFIED for derivation.
  - Claim as read in snippets: the exponential generalization gradient follows from rate-distortion optimal coding under limited capacity. INFERENCE: this predicts that merging of near places is the optimal response to a capacity limit, with the merge radius set by the distortion cost.

## 5. Interference versus generalization in networks

- Bengio, Pineau, Precup 2020, ICML (PMLR 119:767). https://arxiv.org/abs/2003.06350 . SUPPORTED.
  - "Interference is defined as the inner product of two different gradients, representing their alignment."
  - "TD easily leads to low-interference, under-generalizing parameters"
  - "the effect seems reversed in supervised learning"
  - Relevance: interference is a measurable quantity per place pair. INFERENCE: for symmetry partners, the gradient inner product is a direct readout of merge pressure. We can log it. Bootstrapped prediction targets change the sign of its effect.
- Musslick et al. 2017 CogSci 39:829-834 (shared representations help learning, limit multitasking). Catalog record only (https://collaborate.princeton.edu/en/publications/multitasking-capability-versus-learning-efficiency-in-neural-netw/). UNVERIFIED for text.
- Ravi, Musslick, Hamin, Willke, Cohen 2020/21. https://arxiv.org/abs/2007.10527 . SUPPORTED.
  - "multi-task learning exploits the discovery of common structure between tasks in the form of shared representations"
  - "multitasking is promoted by separating representations between tasks to avoid processing interference"
- Sagiv, Musslick, Niv, Cohen 2020. https://ar5iv.labs.arxiv.org/html/2007.03124 . SUPPORTED. This is the nearest normative theory with a closed-form threshold.
  - "an ideal Bayesian agent that maximizes expected reward by learning either shared or separate representations"
  - "the agent sacrifices long-run optimality (higher multitasking capacity) for short-term reward (faster learning)"
  - "As the average number of parallel tasks increases, the cost of serialization must vanish" for shared representations to remain preferable (the fetch's paraphrase of the indifference condition, Eq. 5; not a verbatim page quote).
  - Preference for sharing rises with relative learning speed, falls with serialization cost, and rises with temporal discounting.
  - Caveats stated by the fetch: learning curves are assumed logistic, and the reward schedule is chosen for analytic convenience.
  - Mapping to our case: "multitasking demand" is how often the distinction is needed. "Learning speed gain" is the benefit of pooled data. Our payoff rate p is their demand variable. INFERENCE.

## 6. State abstraction in RL: normative bounds and "utile distinction"

- Abel, Hershkowitz, Littman 2016, ICML 48:2915. https://ar5iv.labs.arxiv.org/html/1701.04113 . SUPPORTED.
  - Value loss bound for the model-based approximate abstraction: at most 2ε(1 + γ(|S_G| − 1)) / (1 − γ)³ (fetch summary, ε bounds reward and transition differences within an abstract state). Polynomial in ε.
  - Meaning: the cost of a merge is bounded by the within-cluster dissimilarity. The bound is worst case. It does not say how often the distinction is used.
- Abel et al. 2019, AAAI 33:3134, "State abstraction as compression". https://ojs.aaai.org/index.php/AAAI/article/view/4179 . Abstract level only. UNVERIFIED for details. Claims the first formal analysis of the compression versus performance trade-off, using rate-distortion and Information Bottleneck.
- Lehnert, Littman, Frank 2020, PLoS Comp Biol 16:e1008317. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7591094/ . Search snippet only. UNVERIFIED for text. Reported claim: reward-predictive abstractions transfer across tasks with changed reward and transition functions, reward-maximizing ones do not.
- McCallum 1993/1995, utile distinction memory and utile suffix memory. https://mlanthology.org/icml/1995/mccallum1995icml-instance . Abstract only. SUPPORTED for: Utile Suffix Memory "creates only as much memory as needed." Fulltext not read. This is the classic owner of "keep a distinction only if it changes expected return". The test is statistical (a distinction must change the return estimate with significance).
- Gershman 2017, Q J Exp Psych 70:351, "On the blessing of abstraction". Snippet: abstract knowledge can be acquired faster than specific knowledge, reproduced by hierarchical Bayes. Fulltext not opened. UNVERIFIED.

## 7. Grokking: generalizing solutions win under a norm penalty

- Power et al. 2022. https://arxiv.org/abs/2201.02177 . SUPPORTED: networks "learn through a process of 'grokking' a pattern in the data". Summary read: generalization appears long after fitting, and smaller datasets need more optimization.
- Nanda et al. 2023. https://ar5iv.labs.arxiv.org/html/2301.05217 . SUPPORTED.
  - "weight decay is an important component of grokking and drives progress towards the generalizing solution"
  - The generalizing circuit "has lower weight than the memorization circuit"
  - "the sudden transition to perfect test accuracy in grokking occurs during cleanup."
  - INFERENCE: a pRNN merge of symmetric places is a low-norm solution. A split is the "memorizing" side. Weight decay or implicit norm bias should set a price on splitting. This links to Ho's complexity cost.
  - Caveat: modular arithmetic transformers differ from pRNNs. No evidence that the same mechanism acts in a pRNN.

## 8. Is there a normative theory of WHEN to merge?

Short answer: partial. Four published frameworks give the same qualitative rule. None is tested on place codes in a recurrent predictor.

1. Utility minus complexity (Ho 2022). Keep a distinction when its decision value exceeds its representational cost.
2. Learning speed versus interference (Sagiv 2020). Share when data pooling gains outweigh the cost of the rate at which the distinction is needed.
3. Bounded value loss (Abel 2016). Merge when within-cluster dissimilarity ε keeps loss below tolerance.
4. Statistical test for utility (McCallum). Split when return estimates differ significantly. This implies an n-dependence.

INFERENCE (my derivation, not from a paper). Let p = rate at which a visit makes the A/B distinction pay off. Let Δ = prediction loss per such event under a merged code. Let T = number of training exposures. Let L = cost of keeping two codes (extra samples needed, or norm penalty). A merged code costs about p·Δ·T. A split code costs about L. The rule is: merge when p·Δ·T < L, so p* = L/(Δ·T). This gives three testable consequences. (i) Retention is a function of the product p·Δ·T. (ii) Threshold p* falls as T grows. (iii) Threshold p* rises with the split cost L, for example weight decay. If retention does not collapse onto p·Δ·T, the rule is wrong for pRNNs.

Our data point: sparse room report at rate 0.008 moved room retention from 0.009 to 0.668 (n = 6 networks per arm, from 00_context.md; I did not recount it). That is one p value. A sweep is needed to see a threshold.

## 9. Concrete question: transfer benefit versus discrimination cost against a normative prediction

Define per arm, with n counted from files:
- Transfer benefit B: after training on A only, error on B (partner), or samples on B to reach criterion, relative to a split-code control. Cross-exposure to B saves samples.
- Discrimination cost D: prediction loss on events where A and B futures differ, relative to the exact history-based Bayes ceiling.
- Net = B − D, as a function of p (and Δ, T).
- Normative prediction: sign change of net at p* = L/(Δ·T) from section 8. Compare with the observed retention crossover. Also compare to Sagiv-type direction: sharing wins at low p and high learning-speed gain.
- Alternative hypotheses that the sweep can separate: (H1) retention depends on p·Δ·T (normative cost-benefit). (H2) retention depends on credit-assignment horizon only (Bengio 1994 truncation), so it is independent of Δ. (H3) retention depends on interference alone (gradient inner product, Bengio 2020).

## 10. Summary lists

(1) Established
- Structural abstraction transfers across environments in TEM (zero-shot inference) while hippocampal conjunctive codes do not (Whittington 2020).
- A generalization versus specificity pressure exists in models and brain (Schapiro 2017; Whittington 2022).
- Humans pick representations by utility minus complexity (Ho 2022) and cluster contexts with a bias toward over-structure (Collins & Frank 2013).
- An ideal Bayesian agent trades long-run capacity for faster learning when sharing (Sagiv 2020).
- Merge cost is bounded by within-cluster dissimilarity (Abel 2016). Distinctions are kept when they are utile (McCallum).
- Kernel theory: low-eigenvalue modes need more samples (Canatar 2021).
- Weight decay favors the shared/low-norm solution in grokking (Nanda 2023).

(2) Open
- The learned resolution of the trade-off in a recurrent predictor with no explicit cost term.
- A scaling law of retention against payoff rate, error size, and exposures.
- Whether kernel/spectral predictions hold under feature learning and BPTT.
- Whether interference measured as gradient alignment predicts merging of symmetry partners (not shown for pRNNs).

(3) Prior-art risk for over-folding
- High for the qualitative claim "merging is rational when the distinction rarely pays" (Ho 2022, Sagiv 2020, McCallum, Abel 2016, Collins & Frank 2013). The qualitative direction is not new.
- Moderate for the "negative transfer from reuse" part (Collins & Frank 2013).
- Lower for the new part: measured retention curves in a prediction-trained recurrent network, tied to an exact Bayes ceiling, and a test of the p·Δ·T scaling. Frame the contribution as that measurement, and cite the owners above for the idea.

(4) Experiments, ranked (rough compute stated on cpu-angad; use 4 threads, nice 19)
1. Payoff-rate sweep with scaling collapse.
   - Manipulation: room-report rate p in {0, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032}, crossed with error size Δ (cue reliability, two levels) and training length T (two levels). Several seeds per cell (counted from files; 6 matches current arms).
   - Control: p = 0 arm and the exact Bayes ceiling.
   - Prediction that can fail: retention is a single sigmoid in log(p·Δ·T). If curves for different Δ or T do not collapse, H1 fails. If threshold is independent of Δ, H2 holds.
   - Compute: about 7 x 4 x 6 = 168 short runs. Scale from your current per-run cost. I have not measured it.
2. Weight-decay price of splitting.
   - Manipulation: weight decay {0, 1e-5, 1e-4, 1e-3} at fixed p near the threshold.
   - Prediction that can fail: threshold p* rises with weight decay (Nanda 2023; L in my rule). If retention is unchanged, norm is not the price of a split in a pRNN.
   - Compute: 4 x 6 runs.
3. Transfer-benefit versus discrimination-cost crossover and interference readout.
   - Manipulation: train on A only, then measure samples on B to criterion, versus a split-code control. Log gradient inner product between A and B batches during training (Bengio 2020).
   - Prediction that can fail: B falls and D rises with p, net crosses zero near the threshold of experiment 1. Gradient alignment at an early step predicts final retention better than p alone (if not, H3 fails).
   - Compute: reuse checkpoints from 1. Fine-tune runs are short.
