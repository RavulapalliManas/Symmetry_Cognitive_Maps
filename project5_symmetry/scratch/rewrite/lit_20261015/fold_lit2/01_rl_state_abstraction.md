# State abstraction and perceptual aliasing in RL and AI

Scope: Li/Walsh/Littman 2006, Abel 2016/2018, bisimulation metrics, MDP homomorphisms, recurrent agents in POMDPs, self-predictive RL collapse.
Tool note: WebFetch returns quotes of at most about 120 characters, so every quote below is a short fragment. Tags: SUPPORTED (fragment read on the page), UNVERIFIED (page not opened), INFERENCE (mine).

## 1. Sources read

### Abstraction theory

- Li, Walsh, Littman 2006, "Towards a unified theory of state abstraction for MDPs", ISAIM, pp. 531-539. UNVERIFIED. The full text did not open (Rutgers URL returned 404). A search summary says the paper defines five classes of state aggregation function, with model-irrelevance as one of them. Source: https://sfbtr8.spatial-cognition.de/aigaion/index.php/publications/show/1713.html (citation record only). Do not quote the five class names until the PDF is read.
- Abel, Hershkowitz, Littman 2016, "Near Optimal Behavior via Approximate State Abstraction", https://arxiv.org/html/1701.04113. SUPPORTED.
  - "four different types of approximate abstraction functions".
  - "is meaningless for 2εη_f ≥ RMax/(1−γ)". The bound is 2εη_f, with η = 1/(1−γ)² for the Q* family (read from the page; the page text is garbled for the formula, so recompute before citing).
  - "approximate abstractions can achieve greater degrees of compression than exact abstractions."
  - "increased reduction in state space size comes at a cost of value" (Taxi, past ε of about 0.025).
- Abel, Arumugam, Lehnert, Littman 2018, "State Abstractions for Lifelong Reinforcement Learning", ICML, https://proceedings.mlr.press/v80/abel18a.html. SUPPORTED.
  - "we show that there are pathological cases where state abstractions can negatively impact performance."
  - "PAC state abstractions, which are guaranteed to hold with respect to a distribution of tasks."
- Subramanian, Sinha, Seraj, Mahajan 2022, "Approximate Information State for Approximate Planning and RL in Partially Observed Systems", JMLR 23, https://ar5iv.arxiv.org/html/2010.08843. SUPPORTED.
  - "we present the notion of an AIS (AIS) as a compression of history".
  - "the policy computed using this is approximately optimal with bounded loss of optimality."
  - AIS has two properties: reward prediction within ε, next-AIS prediction within δ ("Sufficient to predict itself approximately.").
  - "which is equivalent to bisimulation based partition".
- McCallum 1994 NIPS, "Instance-Based State Identification for RL", https://papers.neurips.cc/paper_files/paper/1994/hash/d2ed45a52bc0edfa11c2064e9edee8bf-Abstract.html. SUPPORTED. "that builds disambiguating amounts of short-term memory on-line".
- McCallum 1995 ICML, "Instance-Based Utile Distinctions for RL with Hidden State", https://mlanthology.org/icml/1995/mccallum1995icml-instance. SUPPORTED. "creates only as much memory as needed for the task at hand, and handles noise well." Also "uses short-term memory to overcome the state aliasing that results from hidden state".

### Bisimulation metrics and homomorphisms

- Ferns, Panangaden, Precup 2004. SUPPORTED only via secondary summary (https://ojs.aaai.org/index.php/AAAI/article/view/9701/9560 search snippet): bisimulation is "too strict, requiring exact agreement of transition probabilities". Primary paper not opened.
- Castro 2020, "Scalable methods for computing state similarity in deterministic MDPs", https://arxiv.org/abs/1911.09291. SUPPORTED as summary: sampling method plus a differentiable loss, for deterministic MDPs only.
- MICo (Castro et al. 2021), found by search, https://arxiv.org/pdf/2106.08229. SUPPORTED via snippet: "we do not have |V^π(x) − V^π(y)| ≤ d^∼(x,y) for arbitrary policies π". Primary page not opened.
- Zhang et al. 2021, DBC, https://arxiv.org/html/2006.10742. SUPPORTED.
  - "Observations are encoded into representations that are invariant to different task-irrelevant details in the observation."
  - "we do not address the partial-observability problem explicitly".
  - "an undressed issue is that of partially observed settings".
- van der Pol et al. 2020, "MDP Homomorphic Networks", https://arxiv.org/html/2006.16908. SUPPORTED.
  - "We show that such networks converge faster than unstructured baselines on CartPole, a grid world and Pong."
  - Future work: "generalizing to problems that are not fully symmetric."
  - Breakout setup: "To ensure symmetric states, we remove the two small decorative blocks in the bottom corners."
- van der Pol et al. 2020, "Plannable Approximations to MDP Homomorphisms", https://arxiv.org/abs/2002.11963. SUPPORTED as summary: zero contrastive loss implies a homomorphism of a deterministic MDP. Deterministic only.

### Recurrent agents, POMDPs, memory benchmarks

- Hausknecht and Stone 2015, DRQN, https://arxiv.org/abs/1507.06527. SUPPORTED as summary: recurrence "gives no systematic advantage in learning to play" on full observation but adapts when observation quality changes.
- Kapturowski et al. 2019, R2D2, https://mlanthology.org/iclr/2019/kapturowski2019iclr-recurrent. SUPPORTED. "We study the effects of parameter lag resulting in representational drift and recurrent state staleness". Burn-in details are from secondary sources only (UNVERIFIED).
- Pasukonis, Lillicrap, Hafner 2022, Memory Maze, https://arxiv.org/abs/2210.13383. SUPPORTED. "a 3D domain of randomized mazes specifically designed for evaluating long-term memory in agents." Agents "fall short of human performance on the large mazes."
- Morad et al. 2023, POPGym, https://arxiv.org/abs/2303.01859. SUPPORTED as summary: 15 partially observable environments, 13 memory-model baselines.
- Ni et al. 2023, "When Do Transformers Shine in RL? Decoupling Memory from Credit Assignment", https://arxiv.org/html/2307.03864. SUPPORTED. "However, Transformers do not improve long-term credit assignment." Also "Our empirical results reveal that Transformers can enhance the memory capability of RL algorithms,".
- Recurrent Natural Policy Gradient for POMDPs, https://arxiv.org/html/2405.18221v3. SUPPORTED. "Memoryless TD learning suffers from a non-vanishing optimality gap in POMDPs, known as perceptual aliasing" and "Pathological cases with long-term dependencies may require exponentially growing resources".

### Self-predictive representation learning

- Schwarzer et al. 2021, SPR, https://arxiv.org/abs/2007.05929. SUPPORTED as summary: median human-normalized score 0.415 at 100k Atari steps, 55% relative improvement over prior state of the art.
- Guo et al. 2022, BYOL-Explore, https://arxiv.org/abs/2206.08332. SUPPORTED as summary: a single latent prediction loss drives representation, dynamics and exploration in partially observable DM-HARD-8.
- Tang et al. 2023, "Understanding Self-Predictive Learning for RL", https://arxiv.org/html/2212.03319. SUPPORTED.
  - "trivial representations (such as constants) minimize the prediction error".
  - "That is, the representation cannot collapse." (Section 3.1, under their dynamics).
  - "In many practical applications, the environment is better modeled as a partially observable MDP" and "Under certain conditions, our analysis can be extended to spectral decomposition on the history transition matrix."
- Ni et al. 2024, "Bridging State and History Representations: Understanding Self-Predictive RL", ICLR, https://arxiv.org/html/2401.08898v3. SUPPORTED.
  - "these representations are all connected by a self-predictive condition".
  - Stop-gradient avoids "a trivial solution of constant representation".
  - "In sparse-reward tasks, consider using observation-predictive representations."
  - R2D2 without an auxiliary task "degrades the rank, which is predictable in the sparse-reward setting."
  - "targets degrade the rank during training" for detached and online ZP variants; EMA ZP targets preserve rank.
  - Scope limit: "our experiment scope does not cover more complicated domains that require pixel-based observations."

## 2. Answers to the three questions

### Q1. Is "a self-predictive agent merges states that history could distinguish when the distinction does not pay off" already established in RL?

No source states it in that form. The pieces are established separately.

- Established: an abstraction that is exact for reward and next-state prediction merges states with identical futures. Models: model-irrelevance, bisimulation (Zhang 2021), AIS (Subramanian 2022), self-predictive abstraction (Ni 2024). SUPPORTED above.
- Established: approximate abstraction merges states whose futures differ by at most ε and loses value in proportion to ε (Abel 2016). SUPPORTED.
- Established: "build memory only where the distinction is useful" is McCallum's Utile Suffix Memory (1995). SUPPORTED. This is the closest classical owner of the principle that a distinction should be kept only when it pays off. It is a design principle for an algorithm that splits states on purpose. It is not a measurement of what a gradient-trained recurrent net does by default.
- Established: representation collapse and rank loss in self-predictive learning under sparse reward (Ni 2024). SUPPORTED. The collapse there is toward a constant or low-rank code, which is the extreme case of over-folding. The paper reports rank, not a comparison with a Bayes-optimal history ceiling.
- Not found: a measurement that compares a trained recurrent agent's merged states against the exact history-based (belief or causal-state) ceiling, and shows that retention follows the payoff of the distinction. My searches (one targeted query on "representation collapse" with "distinguishable histories" returned no match) found nothing. This is a search result, not proof of absence.
- Mismatch to state in the paper. Abel, DBC, AIS and Ni 2024 define "pays off" through reward. The pRNN objective is observation prediction, so "pays off" means "reduces future-observation prediction loss". INFERENCE: under that reading, the pRNN is an AIS whose reward is the observation log-likelihood, and over-folding is an ε-approximate AIS where ε is small enough that the gradient signal does not pay for the memory.
- Terminology to use: "perceptual aliasing" (McCallum, Whitehead), "approximate state abstraction" or "ε-approximate abstraction" (Abel), "approximate information state" (Subramanian), "representation collapse" (Tang, Ni). Do not coin "over-folding" for external text without defining it once as an instance of approximate abstraction.

### Q2. Known costs and benefits

Benefits:
- Sample efficiency. "converge faster than unstructured baselines on CartPole, a grid world and Pong" (van der Pol 2020, exact symmetry). SUPPORTED. SPR gains 55% relative at 100k steps (summary only; it is a representation-learning gain, not a pure abstraction gain).
- Compression with bounded loss. "approximate abstractions can achieve greater degrees of compression than exact abstractions." (Abel 2016). SUPPORTED.
- Transfer. PAC abstractions are built to hold across a task distribution (Abel 2018). SUPPORTED. DBC reports generalization to distractors (summary only).
- Robustness to changed observation quality for recurrent nets (DRQN summary). Not an abstraction result.

Costs:
- Value loss that grows with ε and with the horizon. The Q* family bound goes as (1−γ)⁻²; the model family bound is worse (Abel 2016, formula read from a garbled page, recompute before use).
- A vacuous bound for large ε (Abel 2016 quote above).
- Negative transfer. "pathological cases where state abstractions can negatively impact performance." (Abel 2018). SUPPORTED. For the fold paper this maps onto the interference result for discrimination.
- Aliasing gap without memory. "non-vanishing optimality gap in POMDPs, known as perceptual aliasing" (Recurrent NPG). SUPPORTED.
- Long-range dependency cost. "may require exponentially growing resources" (same paper). SUPPORTED.
- Credit assignment, not memory capacity, is the bottleneck for transformers (Ni 2023). SUPPORTED. This supports the BPTT-truncation and horizon candidate causes.
- Staleness and drift in replay-trained recurrent agents (R2D2). SUPPORTED as a quote; the effect on abstraction is INFERENCE.
- Bisimulation limits: exact bisimulation is brittle (Ferns), the metric bound does not hold for arbitrary policies (MICo), DBC excludes partial observability (Zhang 2021). SUPPORTED.

### Q3. How over-folding could be useful to AI

All three are INFERENCE, not claims from the sources.

1. Diagnostic. Measure, for a trained recurrent agent, the gap between the exact history-based ceiling (belief or AIS) and the learned code, as a function of the payoff of each distinction. This is a per-distinction version of an ε estimate. R2D2 and Ni 2024 report rank only. A ceiling-referenced retention score is the missing measurement.
2. Design rule for memory. If retention follows the payoff of the distinction, then a sparse auxiliary signal that rewards the distinction (the room report at rate 0.008, 0.009 to 0.668 retention, n = 6 per arm, from the project context file, not recomputed here) is a cheap memory-retention auxiliary loss. Ni 2024 already recommends observation-predictive auxiliaries in sparse-reward tasks. The new content is the dose-response and the door effect.
3. Benchmark. Memory Maze and POPGym test whether an agent remembers when memory is required for reward. A benchmark family with graded payoff of a distinction (cue informativeness, delay to first payoff, group G of the symmetry) would test whether an agent keeps useful-but-unrewarded distinctions. INFERENCE. Not found in either benchmark's abstract; I did not read their task lists.

## 3. Closing sections

### (1) What is established

- Exact abstraction (model-irrelevance, bisimulation, homomorphism, AIS) merges states with equal futures; this is the fold bound.
- Approximate abstraction trades compression for bounded value loss, and abstraction can hurt (Abel 2016, 2018).
- Memory should be created only where the distinction is useful (McCallum 1995).
- Self-predictive objectives can collapse; stop-gradient or EMA targets reduce it (Tang 2023, Ni 2024).
- Recurrent TD removes the perceptual-aliasing gap but long-range dependencies are costly (Recurrent NPG).
- Memory and credit assignment are separable bottlenecks (Ni 2023).

### (2) What is open

- Whether a gradient-trained recurrent net, trained on observation prediction, retains a distinction in proportion to its payoff, measured against the exact history ceiling.
- Whether the ε in Abel/AIS bounds predicts which distinctions get merged.
- Whether the over-folding cause is payoff or BPTT window, with a crossed design.
- Li/Walsh/Littman 2006 text, Ferns 2004 primary text, and R2D2 burn-in details are unread.

### (3) Prior-art risk for over-folding

- High for the concept. McCallum 1995 (utile distinction), Abel 2016 (approximate abstraction), Subramanian 2022 (AIS) and Ni 2024 (self-predictive history abstraction) together cover the idea that an agent keeps only distinctions that matter. A reviewer from RL will say it is known.
- Medium for the empirical claim. I found no paper measuring retention against an exact Bayes ceiling with a payoff dose-response. The search was limited to a handful of queries and fragments of text.
- Low for the door effect. No source read mentions position-dependent retention.
- Positioning: cite McCallum, Abel and Subramanian as owners of the concept. State that the new content is the measurement against the exact ceiling and the payoff dose-response in a trained predictive RNN.

### (4) Experiments in the pRNN setup, ranked

1. Payoff dose-response crossed with BPTT window.
   - Manipulation: vary room-report rate over 4 values (including 0 and 0.008) and BPTT length over 2 values, with the same 500-unit pRNN.
   - Control: report rate 0 at each window; shuffled room report that carries no information.
   - Prediction that could fail: room retention is a monotone function of the prediction-loss gain from knowing the room, and falls on one curve across BPTT lengths. If retention depends on BPTT length at fixed payoff, then truncation, not payoff, is the cause.
   - Compute: 8 arms x 6 networks = 48 runs, same size as current runs; cpu-angad with 4 threads and nice 19.
2. Delay sweep, Ni 2023 style.
   - Manipulation: vary the delay between the room cue and the first step where room knowledge reduces prediction loss (for example 5, 20, 80 steps), at fixed payoff size.
   - Control: BPTT window longer than the longest delay.
   - Prediction that could fail: retention drops when the delay exceeds the BPTT window, regardless of payoff magnitude. If retention falls with delay while the window covers it, credit-assignment difficulty matters beyond truncation.
   - Compute: 3 delays x 2 windows x 6 networks = 36 runs.
3. Objective swap: observation-predictive versus latent self-predictive (SPR-style EMA target).
   - Manipulation: replace the observation loss with a latent prediction loss on an EMA target, same arenas and the sparse report.
   - Control: the observation-predictive baseline; a stop-gradient-free variant as a collapse check.
   - Prediction that could fail (from Ni 2024): the latent objective folds more and ranks lower on room retention in the absence of the report. If retention is equal, the observation target is not what drives retention.
   - Compute: 3 arms x 6 networks = 18 runs plus a rank readout; needs a new loss, so the largest code cost.
