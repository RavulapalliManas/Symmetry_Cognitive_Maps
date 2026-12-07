# Angle 1: principles that already transferred from hippocampus to AI (replay, CLS, episodic control, generative replay)

Date of search: 2026-10-15. Tags: SUPPORTED = quote read in the page or PDF text. UNVERIFIED = could not open, or only a search snippet or fetch paraphrase.
Method note: WebFetch returns a small-model answer, not raw text. Quotes marked (pdftotext) were copied from PDFs I downloaded and converted to text in /tmp/fold_lit3/pdf/. All other quotes are as returned by the fetch tool, capped at 125 characters, and are SUPPORTED only at that level. Nature.com, Cell.com, PubMed and Europe PMC pages returned 403 or a redirect. I read the Nature DQN paper through a university-hosted PDF.

## 0. Summary table

| # | Principle (field name) | Hippocampal evidence | AI at scale | Verdict |
|---|---|---|---|---|
| 1 | Experience replay (store transitions, resample offline) | Strong, causal (ripple disruption and prolongation) | Core of DQN, Rainbow, R2D2-style agents, MuZero Reanalyse, Dreamer, and 2025-26 LLM RL | Scales |
| 2 | Complementary learning systems (fast store + slow learner, interleaved replay) | Strong for the fast/slow split and replay; theory rests on it | Replay of 1-30% old data is standard in LLM continual pretraining; explicit two-network designs are rare | Scales with caveats |
| 3 | Non-parametric episodic memory (episodic control, retrieval) | Indirect (theory plus behaviour) | Standalone value lookup (MFEC, NEC) lost at 40M frames; kNN episodic novelty (NGU, Agent57) and retrieval (RETRO) persist | Standalone: does not scale. As retrieval: scales with caveats |
| 4 | Prioritized replay | Moderate (replay favours rewarded events; primary not read) | Gain in 41 of 49 Atari games; one of two most crucial Rainbow parts; reused in LLM RL buffers | Scales with caveats |
| 5 | Generative replay (replay by a generative model) | Hypothesis only | Breaks down on harder image benchmarks; LLM self-generated replay reported to nearly remove forgetting | Does not scale for vision. Scales with caveats for LLMs |
| 6 | Sleep-like unsupervised (Hebbian) replay | Weak as a mechanism for this algorithm | MNIST, CIFAR-10, CUB-200 only; conv layers frozen | Untested at scale |

## 1. Experience replay

### 1.1 Principle
- Plain sentence: store past experience and train on random samples of it offline, instead of training on the stream in order.
- Minimal formal version: a FIFO buffer D of the last N tuples (s, a, r, s'); each update samples a minibatch uniformly from D and takes a Q-learning step off-policy. Classic owner: Lin 1992 (not opened; UNVERIFIED). Neural-network form: Mnih et al. 2015.

### 1.2 Hippocampal evidence
- DQN authors state the link and the evidence level themselves. SUPPORTED (pdftotext) https://www.cs.ucf.edu/~lboloni/Teaching/CAP5636_Fall2023/homeworks/2015-Volodymyr%20Mnih-DQN.pdf : "the successful integration of reinforcement learning with deep network architectures was critically dependent on our incorporation of a replay algorithm". Same page: "Convergent evidence suggests that the hippocampus may support the physical realization of such a process in the mammalian brain, with the timecompressed reactivation of recently experienced trajectories during offline periods".
- Causal evidence that ripples matter: Girardeau et al. 2009, Nat Neurosci 12:1222. Search-result summary, UNVERIFIED at abstract level (PubMed blocked): ripples were detected online and each detection triggered one stimulation pulse in 17 rats; suppression after training impaired later spatial memory. https://doi.org/10.1038/nn.2384
- Fernandez-Ruiz et al. 2019, Science 364:1082. SUPPORTED https://pmc.ncbi.nlm.nih.gov/articles/6693581 : "Long-duration hippocampal SPW-Rs replaying large parts of planned routes are critical for memory." Prolonging natural ripples improved maze learning; randomly induced ripples did not.
- Review statement of the same evidence. SUPPORTED (pdftotext) Kumaran, Hassabis, McClelland 2016, https://web.stanford.edu/~jlmcc/papers/KumaranHassabisMcClelland16FinalMS.pdf : "causal role for replay is supported by studies showing that the disruption of ripples in the hippocampus produces a significant impairment in systems level consolidation in rats".
- Drawback: the rodent data show replay supports consolidation and planning. They do not show that the hippocampus does uniform minibatch decorrelation, which is the function replay serves in DQN. That mapping is INFERENCE.

### 1.3 AI evidence
- DQN (Atari, 49 games). The replay-on versus replay-off table is Extended Data Table 3 of Mnih 2015. The numbers are in an image I did not read. UNVERIFIED for the size of the effect; the text says "critically dependent".
- Rainbow (Hessel et al. 2018), https://arxiv.org/pdf/1710.02298. SUPPORTED (pdftotext): "Prioritized replay and multi-step learning were the two most crucial components of Rainbow, in that removing either component caused a large drop in median performance." The gain persists at 57 games and the full learning curve. I did not extract numbers.
- Fedus et al. 2020, https://arxiv.org/abs/2007.06700. SUPPORTED (fetch): "greater capacity is found to substantially increase the performance of certain algorithms" and "theoretically ungrounded, uncorrected n-step returns are uniquely beneficial". So the benefit of a bigger buffer depends on the algorithm. Replay is not a free lunch.
- MuZero Reanalyse (Schrittwieser et al. 2021), https://arxiv.org/abs/2104.06294. SUPPORTED (fetch): Reanalyse "uses model-based policy and value improvement operators to compute new improved training targets on existing data points". This is replay with recomputed targets. It sets state of the art on RL Unplugged and on Atari at 200M frames (fetch paraphrase). I did not read the margin.
- Dreamer line. SUPPORTED (fetch) https://arxiv.org/abs/2301.04104 : DreamerV3 "outperforms specialized methods across over 150 diverse tasks, with a single configuration." Dreamer trains a world model on replayed experience. That the DreamerV3 buffer is a replay buffer is from my memory. UNVERIFIED in the pages I opened.
- LLM RL (2025-26). BAPO, https://arxiv.org/abs/2602.20722, SUPPORTED (fetch): "an average 12.5% improvement over GRPO across mathematics, planning, and visual reasoning tasks". Replay for LLM post-training, https://arxiv.org/abs/2604.08706, SUPPORTED (fetch): "a well-designed replay buffer can drastically reduce inference compute" and "strict on-policy sampling is suboptimal when generation is expensive." A search snippet says replay "can slightly hurt performance per gradient step". The abstract did not confirm that line. UNVERIFIED. Search-snippet caveat for the field: naive reuse can cause entropy collapse (UNVERIFIED, single search).
- Hassabis et al. 2017 point of view. SUPPORTED (pdftotext) https://cenl.ucsd.edu/CompNeuro/Readings/Week1/Hassabis-et-al+Neuroscience-Inspired-Artificial-Intelligence+Neuron+2017.pdf : "Experience replay is critical to maximizing data efficiency" and "The replay buffer in DQN might thus be thought of as a very primitive hippocampus".

### 1.4 Verdict: scales
Replay persisted from 2013 Atari to 2026 LLM post-training. It changed form: the buffer stores rollouts, the targets are recomputed (Reanalyse), and the sampler is weighted. Caveat: its reason in modern systems is sample reuse and decorrelation, not the consolidation story from neuroscience. Whether any gain here is hippocampal-specific is untested.

### 1.5 Open
- Question: does a hippocampus-style feature (sharp-wave bursts of whole-route replay, forward and reverse order) beat uniform i.i.d. sampling at matched compute?
- Simplest test: DQN or R2D2 on 57 Atari games, 3 seeds. Arms: uniform i.i.d. minibatch; contiguous-trajectory replay with reverse order (Mattar and Daw style); same buffer. Metric: median human-normalised score at 10M and 50M frames. Compute: about 57 games x 3 seeds x 2 arms x 50M frames, order of 1-2 GPU-weeks.

## 2. Complementary learning systems (CLS)

### 2.1 Principle
- Plain sentence: a fast, sparse memory stores single episodes, and replays them to a slow, distributed learner so that the slow learner interleaves new and old data without overwriting.
- Minimal formal version: two learners. Fast: a kNN or table memory written in one shot. Slow: a network trained by SGD on minibatches mixed from the stream and from fast-memory samples. Owners: McClelland, McNaughton and O'Reilly 1995 (Psych Rev 102:419; cited in Mnih 2015 as ref 21, not opened here). Update: Kumaran, Hassabis, McClelland 2016.

### 2.2 Hippocampal evidence
- The 2016 update. SUPPORTED (pdftotext) Kumaran et al. 2016 abstract region: replay "allows goal-dependent weighting of experience statistics." The text also states the theory's origin: "A principal motivation for incorporating a fast learning hippocampal system as a complement to the slow neocortical system in CLS theory was to support continual learning in the neocortex".
- Updates: replay is not a faithful playback of recent events ("learning does not actually involve the faithful replay of previous experiences"), and schema-consistent information can be absorbed by neocortex fast ("Rapid schema-dependent consolidation"). SUPPORTED (pdftotext, same PDF).
- Strength: strong for existence of two systems and for ripple-dependent consolidation (see 1.2). Moderate for the specific claim that interleaving is what prevents interference in neocortex; that claim is mostly modelled, not measured.

### 2.3 AI evidence
- Hassabis et al. 2017 list tied three items to CLS: experience replay, episodic control, and continual learning. SUPPORTED (pdftotext): "Critically, experience replay was directly inspired by theories that seek to understand how the multiple memory systems in the mammalian brain might interact." On continual learning they wrote that the problem "remains a significant challenge for the development of AI" and presented EWC as the main answer. I read only the replay, episodic control and continual learning sections. I did not read their sections on attention, planning, intuitive physics or transfer, so I do not report what happened to those.
- What happened since for the three: (a) replay: scaled (section 1). (b) episodic control: see section 3. (c) EWC-style regularisation: in a 2025 continual instruction-tuning benchmark, search summary only: replay methods were more reliable on weaker backbones, and regularisation did better on the stronger model (arXiv 2508.08275). UNVERIFIED, I did not open it.
- LLM continual pretraining. Ibrahim et al. 2024, https://arxiv.org/abs/2403.08763. SUPPORTED (fetch): "a simple and scalable combination of learning rate (LR) re-warming, LR re-decaying, and replay of previous data" "is sufficient to match the performance of fully re-training from scratch on all available data". From the PDF (pdftotext): replay "as little as 1%" mitigates forgetting to a large extent; the 405M experiments used 5% replay for SlimPajama and 25% for German; the paper reports tests up to 10B parameters. Report that the 10B result held was a fetch paraphrase.
- Time-continual pretraining, https://arxiv.org/abs/2504.02107. SUPPORTED (fetch): "replay is crucial to avoid forgetting on generic web data but less so on specific domains." The best replay ratio depends on domain.
- Forgetting study, https://arxiv.org/abs/2605.26097. SUPPORTED (fetch): "Replay breaks this tradeoff, enabling fast, high-learning-rate finetuning without forgetting." Also: "models pretrained close to saturation cannot absorb new information without overwriting prior knowledge." So replay does not remove a capacity floor.
- Drawback: the replayed data in these LLM studies is stored raw text. This is the "buffer" half of CLS. The "fast learner" half has no counterpart; weights do not get written in one shot. Any claim that in-context learning plays the hippocampal role is INFERENCE, not tested here.

### 2.4 Verdict: scales with caveats
The practical content of CLS (mix old data into new training) is standard practice. The architectural content (two networks with different learning rates and a consolidation schedule) did not become standard in large systems that I found. I did not search for it exhaustively.

### 2.5 Open
- Question: does a scheduled, replay-driven consolidation step from a fast store beat fixed-ratio replay on the same total tokens?
- Test: continual pretraining at 400M-1B parameters on a two-domain sequence (as in Ibrahim et al.). Arms: fixed 5% replay; replay sampled by prioritised loss from an episodic store; a fast adapter (LoRA) trained on the new domain then distilled into the base during replay. Metric: average held-out loss on both domains and the forgetting gap at matched tokens. Compute: about 1-2 GPU-weeks per arm.

## 3. Episodic control

### 3.1 Principle
- Plain sentence: act on the stored return of the most similar past states instead of learning a value function by gradient descent.
- Minimal formal version: table keyed by an embedding h(s), per action; Q(s,a) = mean return of k nearest stored entries (MFEC: Blundell 2016). NEC adds a differentiable version: keys from a CNN, values updated with N-step returns, gradients flow through the lookup (Pritzel 2017).

### 3.2 Hippocampal evidence
- Moderate and indirect. The motivating text of Blundell et al. SUPPORTED (pdftotext) https://arxiv.org/pdf/1606.04460 : "In the brain, such rapid learning is thought to depend on the hippocampus and its capacity for episodic memory." They cite Lengyel and Dayan 2007 for the theory. Hassabis et al. 2017: "As predicted from the initial, neuroscience-based work (Lengyel and Dayan, 2007)". I did not find or read data showing that rodent or human behaviour uses a kNN return lookup. INFERENCE: the evidence is a model argument plus lesion data on fast learning.

### 3.3 AI evidence (Atari, Table 1 of Pritzel et al., pdftotext, https://arxiv.org/pdf/1703.01988)
- Median human-normalised score at 1M frames: NEC 45.6%, MFEC 28.4%, prioritised replay -14.4%, Nature DQN -10.5%.
- At 10M frames: NEC 99.8% mean (Table 2) and 71.5% for prioritised replay (mean, Table 2).
- At 40M frames the median is prioritised replay 89.0% versus NEC 83.3% (Table 1), and the mean is 332.3% versus 144.8% (Table 2).
- Text: "Only at 40 million frames does DQN with Prioritised Replay outperform NEC on average". Authors also write of an aim to "improve NEC so that its long term final performance is sig[nificantly better]" (line truncated in my extraction; UNVERIFIED wording).
- MFEC: "the episodic controller is eventually overtaken by some of the parametric controllers". The authors give the reason: "the parametric controllers could utilise their non-local generalisation capabilities to handle the later stages of the games." Their Atari setting is deterministic: "The Atari environment has deterministic transitions and rewards." (all pdftotext, https://arxiv.org/pdf/1606.04460)
- Persistence in a different role. NGU, https://arxiv.org/abs/2002.06038, SUPPORTED (fetch): "We construct an episodic memory-based intrinsic reward using k-nearest neighbors over the agent's recent experience". Agent57 (https://arxiv.org/abs/2003.13350) is "the first deep RL agent that outperforms the standard human benchmark on all 57 Atari games" (fetch). That Agent57 builds on NGU's episodic module is from my memory. UNVERIFIED in the pages I opened.
- Retrieval in language models. RETRO, https://arxiv.org/abs/2112.04426, SUPPORTED (fetch): a "2 trillion token database" with "25×fewer parameters" than GPT-3 and Jurassic-1 at matched Pile performance. The authors do not claim a hippocampal link. The link to episodic memory is INFERENCE.
- Hippocampus-labelled retrieval. HippoRAG, https://arxiv.org/abs/2405.14831, SUPPORTED (fetch): "inspired by the hippocampal indexing theory of human long-term memory", "outperforms the state-of-the-art methods remarkably, by up to 20%" on multi-hop QA, and is "10-30 times cheaper and 6-13 times faster" than iterative retrieval. This is one paper and a retrieval benchmark, not frontier-scale deployment. The "up to 20%" is the best case, not an average.

### 3.4 Verdict
- Standalone episodic control: does not scale. It won at under 20M frames, then lost, and it needs a stable embedding. Its authors state the gap.
- Episodic memory as a kNN novelty signal (NGU) and as retrieval from a non-parametric store: scales with caveats. The principle that survived is "keep a non-parametric store next to the parametric model", not value lookup.
- Hassabis et al. 2017 predicted the early-learning gain of episodic control. The prediction held at 1-10M frames and failed at 40M.

### 3.5 Open
- Question: does adding a retrieval store with write-on-experience beat a larger context or larger model on tasks where facts arrive after training?
- Test: take an open 1-7B LM, add a kNN memory (kNN-LM or a RETRO-style chunk store) written online during a stream of new documents; compare with continual fine-tuning with 5% replay. Metric: accuracy on questions about documents seen once, and perplexity on old data. Compute: under 1 GPU-week.

## 4. Prioritized replay

- Principle: replay transitions in proportion to learning signal (TD error), not uniformly.
- Formal: sample i with probability proportional to |delta_i|^alpha, correct with importance weights.
- Hippocampal link. SUPPORTED (pdftotext) Hassabis 2017: "The benefits of experience replay in DQN are enhanced when replay of highly rewarding events is prioritized (Schaul et al., 2015), just as hippocampal replay seems to favor events that lead to high levels of reinforcement (Singer and Frank, 2009)." Mnih 2015 cites Bendor and Wilson 2012 for biasing the content of replay. I did not open either primary source. UNVERIFIED for the data.
- AI. SUPPORTED (fetch) https://arxiv.org/abs/1511.05952 : "DQN with prioritized experience replay achieves a new state-of-the-art, outperforming DQN with uniform replay on 41 out of 49 games." That means 8 games did not improve. Rainbow found it one of the two most crucial components (section 1.3). In LLM RL, BAPO "re-evaluat[es] historically difficult samples", a prioritised scheme (fetch). SuRe (arXiv 2511.22367) prioritises replay of high-surprise sequences for LLM continual learning (search snippet only; UNVERIFIED).
- Verdict: scales with caveats. Needs importance correction; naive reuse can destabilise (UNVERIFIED, search snippet).
- Open: matched-compute comparison of TD-error priority versus uniform on LLM RL buffers at 1-7B scale (metric: pass@1 on a math set per GPU-hour).

## 5. Generative replay and sleep-like replay for continual learning

### 5.1 Principle
- Plain sentence: replace the stored buffer with a generative model of past data (or of hidden states), and replay its samples.
- Formal: Shin et al. 2017 pair a generator G with the solver; train on real new data plus G's samples labelled by the old solver. Brain-inspired replay (van de Ven 2020) replays hidden-layer features, produced by the network's own feedback connections, with context gating and distillation.
- Hippocampal evidence: Weak as stated. The hippocampus replays stored traces and also generalised or non-local sequences (Kumaran 2016, "Additional roles of replay", pdftotext). That the brain generates samples from a learned generative model is a hypothesis. Not tested here.

### 5.2 AI evidence: vision
- van de Ven, Siegelmann, Tolias 2020, https://pmc.ncbi.nlm.nih.gov/articles/PMC7426273/ . SUPPORTED (fetch): "straight-forward implementations of GR break down for more challenging problems". On CIFAR-100 class-incremental, standard generative replay, EWC, SI and LwF all show "severe catastrophic forgetting". "Currently, the only methods obtaining acceptable performance on this benchmark are methods that explicitly store data". Brain-inspired replay "outperformed the other methods, although its performance still remained substantially under the 'upper bound'". Drawback: the rigid pre-trained conv layers "likely restrict" the method. The only numbers in the text were an ablation (0.344 vs 0.334 with SI). The headline accuracies are in Fig. 6c, which I did not read.
- Abstract-level scenario finding. SUPPORTED (fetch) https://arxiv.org/abs/1904.07734 : "regularization-based approaches (e.g., elastic weight consolidation) fail" in class-incremental learning, and "replaying representations of previous experiences seems required for solving this scenario." Benchmarks were split and permuted MNIST only.
- Tadros et al. 2022 (sleep replay, SRC), https://pmc.ncbi.nlm.nih.gov/articles/PMC9755223/ . SUPPORTED (fetch): CIFAR-10 sleep network "achieved overall accuracy values of 44%" against 19% for the control. Incremental MNIST: about 48% with sleep versus about 19% sequential (Table 1). Storing 0.75% of old data alone scored 79.91% on incremental MNIST, above sleep alone. Joint training scored 98.02%. Limits: "our implementation of sleep replay is likely oversimplified", the OWM method "slightly surpasses performance of SRC on most tasks", and "It remains an open question whether SRC would benefit convolution layers of the network." The convolutional layers were frozen.
- Drawback: on every benchmark above, a stored 0.75% sample or a stored buffer did at least as well as the generative or sleep variant. This is the main negative result: the stored buffer is the strong baseline.

### 5.3 AI evidence: LLMs
- Self-Synthesized Rehearsal, https://arxiv.org/abs/2403.01244, SUPPORTED (fetch): "SSR achieves superior or comparable performance compared to conventional rehearsal-based approaches" and "uses the LLM to generate synthetic instances for rehearsal". It targets the case where "The availability of the original training data may be non-existent". No numbers read.
- Self-generated replay, https://arxiv.org/abs/2605.26097, SUPPORTED (fetch): "these self-generated samples serve as effective replay data, nearly eliminating forgetting".
- INFERENCE: generative replay works for LLMs because the model is already a high-quality generator of its own training distribution. In the vision studies above the generator was the weak part. No test of that explanation was done in these papers.

### 5.4 Verdict
- Generative replay in vision: does not scale beyond small benchmarks as tested.
- Self-generated replay in LLMs: scales with caveats. Two papers, one parameter regime each; I did not read model sizes.
- Sleep-like Hebbian replay: untested at scale.

### 5.5 Open
- Question: does replay from the model's own samples match real-data replay at 1-7B in continual pretraining?
- Test: Ibrahim et al. setup; arms: no replay, 5% real replay, 5% self-generated replay (temperature 1.0), 5% self-generated at matched generation compute. Metric: held-out loss on old domain after training on new. Compute: about 1-2 GPU-weeks, plus generation cost.

## 6. Ranking: (strength of hippocampal evidence) x (evidence of scaling)

Scores are my judgement: 1 weak, 2 moderate, 3 strong. INFERENCE, not measured.

| Rank | Principle | Hippo (1-3) | Scale (1-3) | Product |
|---|---|---|---|---|
| 1 | Experience replay | 3 | 3 | 9 |
| 2 | CLS interleaving of old data (fixed-ratio replay in continual training) | 3 | 2 | 6 |
| 3 | Prioritized replay | 2 | 3 | 6 |
| 4 | Non-parametric episodic store used as retrieval or novelty signal | 2 | 2 | 4 |
| 5 | Self-generated replay in LLMs | 1 | 2 | 2 |
| 6 | Standalone episodic control (MFEC, NEC) | 2 | 1 | 2 |
| 7 | Sleep-like Hebbian replay | 1 | 1 | 1 |

Tie-break between ranks 2 and 3: I put CLS higher because its hippocampal evidence is stronger and it is the stated source of replay.

## 7. Not checked
- Lin 1992, McClelland 1995, Singer and Frank 2009, Bendor and Wilson 2012: primary text not opened.
- DQN replay-off numbers (Extended Data Table 3) are an image; not read.
- No search for 2024-26 systems that implement an explicit fast-slow weight split. A negative claim here would need that search.
- Model sizes and margins in the 2025-26 LLM replay papers: abstracts only.
