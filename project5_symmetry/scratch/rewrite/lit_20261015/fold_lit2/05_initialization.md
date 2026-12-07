# Initialization, rich versus lazy learning, and developmental priors (agent 05)

Tags: SUPPORTED = quote read on the page named. UNVERIFIED = could not open the source. INFERENCE = mine.
Tool limit: WebFetch returned summaries with quotes of at most about 120 characters. Quotes below are those short quotes.
Several pages failed (PMC bot check, HTTP 429, HTTP 500). Failures are listed in the section "Not opened".

## 1. Rich versus lazy regimes

1.1 Chizat, Oyallon & Bach 2019, NeurIPS, arXiv 1812.07956, https://arxiv.org/abs/1812.07956
- SUPPORTED. Lazy training "is due to a choice of scaling, often implicit, that makes the model behave as its linearization around the initialization" (abstract; page text, quote trimmed to the limit).
- SUPPORTED (paraphrase of abstract, no quote). Their experiments show that common deep convolutional networks perform worse in the lazy regime.
- Consequence for us: lazy means the model stays near its initial feature map. Model output = linearization at init.

1.2 Woodworth et al. 2020, COLT, "Kernel and rich regimes in overparametrized models", arXiv 2002.09277, https://arxiv.org/abs/2002.09277
- SUPPORTED. "the scale of the initialization controls the transition" between the kernel (lazy) and rich (active) regimes. The abstract says this affects generalization in multilayer homogeneous models.
- SUPPORTED (paraphrase). Complete analysis for a family of depth-D models. Demonstrated in matrix factorization and multilayer nonlinear networks.
- Not read: the specific result that small init gives an L1-like (sparsity) bias and large init gives an L2 (RKHS) bias in the diagonal model. I know this from memory. UNVERIFIED in this session.

1.3 Kunin et al. 2024, "Get rich quick: exact solutions reveal how unbalanced initializations promote rapid feature learning", NeurIPS, arXiv 2406.06158, https://arxiv.org/html/2406.06158
- SUPPORTED. "Termed the lazy or kernel regime, this domain has been characterized by a deterministic NTK."
- SUPPORTED. "the rich or feature-learning or active regime is distinguished by a learned NTK that evolves through training."
- SUPPORTED. "a balanced initialization results in all layers learning at similar rates."
- SUPPORTED. In linear networks "rapid rich learning can only occur from balanced initializations".
- SUPPORTED. In nonlinear networks "upstream initializations can actually accelerate rich learning".
- Consequence: the regime depends on the overall scale AND on the layer-wise balance (relative variance and learning rate), not on one number. For a pRNN the relevant knobs are input-weight scale, recurrent-weight scale, readout scale and per-layer learning rates.

1.4 Saxe, McClelland & Ganguli
- 2019 PNAS, arXiv 1810.10531, https://arxiv.org/abs/1810.10531. SUPPORTED. Abstract: "We address this question by mathematically analyzing the nonlinear dynamics of learning in deep linear networks." The paper explains sharp developmental transitions between concept differentiations and temporary "semantic illusions". Summary read; no further quote.
- 2013/2014 ICLR, arXiv 1312.6120, https://ar5iv.labs.arxiv.org/html/1312.6120. SUPPORTED. "the delay incurred by depth scales inversely with the size of the initial strength of the association." SUPPORTED. "this orthogonal random initialization condition yields depth independent learning times just like greedy layerwise pre-training." SUPPORTED. The critical gain is "the edge of chaos, in analogy with terminology for recurrent networks."
- Consequence: in this theory, a distinction (a singular mode of the input-output correlation) is learned at a time that scales as 1/(mode strength) times a log term in the initial scale. A weak distinction is learned late. A weakly informative distinction therefore is learned late under small init, and may never be learned inside a finite training budget. INFERENCE. This is the closest published mechanism to over-folding: late or absent learning of weak modes. The claim "log term in the initial scale" is from memory. UNVERIFIED.

## 2. Does initialization decide whether weakly informative input distinctions are kept or merged?

2.1 Flesch, Juechems, Dumbalska, Saxe & Summerfield 2022, Neuron, https://pmc.ncbi.nlm.nih.gov/articles/PMC8992799 (read through Europe PMC REST, characters 0 to 100000 of 255789 only)
- SUPPORTED. Lazy regime "occurs when weights in the hidden layers are initialized with draws from a distribution with high variance".
- SUPPORTED. "The variance of weights at initialization determines how learning dynamics shape representational geometry."
- SUPPORTED. In lazy learning "the dimensionality of the input signals is expanded via random projections to the hidden layer".
- SUPPORTED. In rich learning "hidden units acquire structured representations that privilege relevant over irrelevant features".
- SUPPORTED. "task-irrelevant features were strongly attenuated, suggestive of a rich encoding scheme".
- SUPPORTED. The regime "controls a trade-off between learning speed and robustness". "the highly structured representations acquired during rich learning conferred robustness".
- SUPPORTED. "Task-relevant features were mapped onto orthogonal dimensions in neural state space".
- Not read: the last 155789 characters. I did not confirm whether the paper tests a "weakly relevant" feature.
- This is the nearest published statement of your hypothesis. It is empirical, for a feedforward network on a context-dependent decision task, with a binary relevant/irrelevant split. It is not a theorem. The "irrelevant" feature there has zero task value. Over-folding concerns a feature with small positive predictive value. No source I read tests that middle case. INFERENCE.

2.2 Theory that lazy keeps input-level distinctions while rich compresses them
- I did not find a theorem that says this. I searched "lazy regime representations do not change; feature learning compresses irrelevant input dimensions". The search tool reported: "I found no source directly showing that feature learning compresses irrelevant input dimensions." Treat the claim as UNVERIFIED as a general theorem.
- What exists. (a) Lazy = fixed features, so the hidden code is a fixed random projection of the input history. A random projection keeps distinct inputs distinct with high probability (Johnson-Lindenstrauss, from memory, UNVERIFIED here). INFERENCE: lazy keeps whatever distinction the input contains and a random expansion does not merge it. (b) Rich learning in deep matrix factorization has an implicit low-rank bias: depth "enhances an implicit tendency towards low-rank solutions" (Arora, Cohen, Hu & Luo 2019, arXiv 1905.13655, https://arxiv.org/abs/1905.13655, SUPPORTED, abstract-level summary). INFERENCE: low-rank bias is a compression bias. A weak mode is the first thing a low-rank solution drops.
- Limit of the argument. Lazy keeps the distinction in the hidden code, but a linear readout trained in the lazy regime may not use it. Merging in the representation and ignoring in the readout are different. For us the measured quantity must be the hidden-state decoding of the distinction (room retention), which is representation-level.
- Counter-evidence. Rich learning is not only compression. Farrell et al. (Nat Mach Intell 2022, https://www.nature.com/articles/s42256-022-00498-0, found via search; full text paywalled) report that RNNs "compress the dimensionality of their representations in a way that matches task demands" while supporting generalization, and that strongly chaotic RNNs are good at this. SUPPORTED at abstract level through the search summary only; no direct quote read. UNVERIFIED in detail. This means that compression of dimensions the task does not need is documented in RNNs. Whether the compressed dimension is "weakly informative" or "uninformative" is not tested there.

2.3 Recurrent networks have more init knobs than feedforward ones
- Liu et al. ICLR 2024, "How connectivity structure shapes rich and lazy learning in neural circuits", arXiv 2310.08513, https://arxiv.org/abs/2310.08513. SUPPORTED. "high-rank initializations typically yield smaller network changes indicative of lazier learning." SUPPORTED. "low-rank initialization biases learning towards richer learning." SUPPORTED. "lazier learning can still occur with a low-rank initialization that aligns with task and data statistics." The paper also checks this with experimentally derived connectivity in RNNs.
- Consequence: the regime in an RNN depends on the rank and the task alignment of the initial recurrent matrix, not on the scale alone. A preconfigured sequence matrix is low rank or structured. It can push either way.
- Schuessler et al., eLife 2024, "Aligned and oblique dynamics in recurrent neural networks", https://elifesciences.org/articles/93060. Search summary only, no page quote read. Claim: the readout weight magnitude before training "can serve as a control knob" between aligned and oblique dynamics. UNVERIFIED beyond the search summary.
- arXiv 2503.18754 (linear RNN integration). SUPPORTED, abstract: "when the initial recurrent weights are small, the dynamics of learning are described by a low-dimensional system". The abstract does not use "lazy" or "rich". The search summary said the discussion maps the transition to the scale of initial weights. UNVERIFIED.
- Orthogonal and edge of chaos: Saxe 2013 (above). Pennington-style dynamical isometry for RNNs, arXiv 1806.05394, https://arxiv.org/pdf/1806.05394.pdf. Search summary only: orthogonal weights at the order-chaos boundary reach dynamical isometry in vanilla RNNs, and enforcing orthogonality may hurt training speed and generalization. UNVERIFIED beyond the summary.
- Connectome-constrained initialization: Lappalainen et al. 2024, Nature 634:1132, https://www.nature.com/articles/s41586-024-07939-3 (search summary only). The model fixes connectivity from the fly connectome and optimizes the single-neuron and single-synapse parameters. This is a constraint on structure, not an initialization that training can overwrite. UNVERIFIED beyond the summary. It has no known bearing on weakly informative distinctions.

2.4 Confounds that matter for a pRNN
- INFERENCE. Weight scale also sets gradient flow through time. A recurrent gain above 1 is chaotic and gives exploding gradients. A gain below 1 gives vanishing gradients. Your candidate cause for over-folding is truncated BPTT and long-range credit assignment (Bengio et al. 1994). A scale sweep therefore changes the lazy/rich regime AND the effective credit-assignment horizon at once. The two effects must be separated by controls (see experiments).
- INFERENCE. A recurrent state can only keep a distinction if the dynamics hold it. Small recurrent gain gives a fading memory, so a room cue seen only at entry decays regardless of regime. High gain or orthogonal recurrence keeps it. Retention can rise with scale for this reason alone, with no regime effect. This is the main way the Flesch-style prediction can fail.

## 3. Developmental and genomic priors

3.1 Dragoi & Tonegawa 2011, Nature 469:397, https://pmc.ncbi.nlm.nih.gov/articles/PMC3104398 (PMC page blocked; abstract read via Europe PMC REST)
- SUPPORTED. Preplay is "temporal sequences of firing of place cells expressed during a novel spatial experience" that occurred during rest or sleep before that experience. SUPPORTED. "This phenomenon, which is called preplay, occurred in disjunction with sequences of replay of a familiar experience." SUPPORTED. "internal neuronal dynamics during resting or sleep organize hippocampal cellular assemblies into temporal sequences."

3.2 Farooq & Dragoi 2019, Science 363:168, DOI 10.1126/science.aav0502 (abstract read via Europe PMC REST)
- SUPPORTED. "We found a gradual age-dependent, navigational experience-independent assembly of preconfigured trajectory-like sequences from persistent, location-depicting ensembles during postnatal week 3." (quote spans adjacent lines)
- SUPPORTED. "Adult-like compressed binding of adjacent locations into trajectories during navigation and their navigational experience-dependent replay during sleep emerged in concert from spontaneous preconfigured sequences only during early postnatal week 4."
- SUPPORTED (a PMC6794005 summary, not a verbatim quote): rats at P15-P16 had location-depicting ensembles without sequences. Sequences then appeared without navigation experience. INFERENCE for us: the order is "location code first, then sequential structure, then experience shaping". A pRNN analogue is a staged init: first a place/location basis, then a sequence-linking recurrent structure, then training.
- Caveat. The authors hedge the word innate ("potentially innate"). Preplay is also contested: a model needing no pre-existing map exists (eLife 93981, https://elifesciences.org/reviewed-preprints/93981, random clustered networks, search summary only, UNVERIFIED in detail). I did not search for the published critiques of preplay statistics (for example re-analyses). So I cannot state how contested it is. UNVERIFIED.

3.3 Zador 2019, Nat Commun 10:3770, https://pmc.ncbi.nlm.nih.gov/articles/PMC6704116
- SUPPORTED. "the genome simply does not have sufficient capacity to specify every connection explicitly."
- SUPPORTED. The capacity is "at least six orders of magnitude too small" for the roughly 10^14 synapses (as relayed by the page summary; check wording before quoting).
- SUPPORTED. "animals are born with highly structured brain connectivity". "Animal brains are not the blank slates".
- SUPPORTED. The compression "may select for wiring and plasticity rules" that generalize better. Proposes treating "wiring topology and network architecture as a target for optimization in artificial systems".
- Follow-up (search summary only, UNVERIFIED in detail): Shuvaev, Lachi, Koulakov & Zador, PNAS 2024, "Encoding innate ability through a genomic bottleneck". Reports that standard architectures compress by orders of magnitude and the compressed pretraining approaches fully trained performance. Palm, Najarro & Risi (arXiv 2011.06811) report that learning Hebbian rules plus their assignment to synapses is hard.
- Consequence: a genomic bottleneck implies a prior that is a low-description-length rule, not a weight matrix. A preplay-like init for the pRNN should therefore be a few-parameter generative rule (for example a ring or chain with a small-world rewiring probability), not a trained matrix from another arena.

3.4 Related model-side precedent (search summary only, UNVERIFIED in detail)
- Haga & Fukai, bioRxiv 165613 (https://www.biorxiv.org/content/10.1101/165613v1.full.pdf) / Sci Rep s41598-018-33513-9: spontaneous CA3-like preplay sequences used as templates for one-shot learning.
- eLife 93981: random clustered networks give place fields and preplay with no map, best in small-world regimes.
- I found no paper that sets a structured preplay-like recurrent initialization in a predictive RNN and measures symmetry merging. I ran one search. This is "I did not find it", not "it does not exist".

## 4. The Levenstein pRNN
- I could not open the pRNN Methods (bioRxiv returned HTTP 429 three times). The pRNN initialization scheme, learning rate, and BPTT length are UNVERIFIED here. Read your own training code for the initializer before the sweep. Record the default scale as the baseline.
- SUPPORTED (search summary of the bioRxiv listing): the pRNN predicts the next observation from the current observation and action.

## 5. Not opened
- PMC pages for Flesch (PMC9796806, correction only), Dragoi & Tonegawa (PMC3104398), Farooq (PMC6794005 gave a summary only) hit a bot check or returned summaries.
- Kunin arXiv PDF and Saxe PDF came back as binary. HTML versions worked.
- Nature pages (Farrell, Lappalainen) paywalled. Schuessler eLife, Liu full text, Pennington 1806.05394 were only seen in search summaries.
- No source was opened for: Chizat's alpha-scaling formula (output multiplied by alpha, minus initial output). From memory, UNVERIFIED.

---

## (1) What is established
- The scale and balance of initial weights set whether training stays near a fixed feature map (lazy) or learns features (rich). Chizat 2019, Woodworth 2020, Kunin 2024. SUPPORTED.
- In an RNN, the rank and task alignment of the initial recurrent matrix also set the regime (Liu 2024). SUPPORTED.
- In a feedforward context-dependent task, lazy init expands dimensionality and keeps irrelevant features. Rich init attenuates irrelevant features and orthogonalizes relevant ones, with a speed versus robustness trade-off (Flesch 2022). SUPPORTED.
- In deep linear networks, a weak input-output mode is learned late, with delay inversely tied to its strength and initial size (Saxe 2013, 2019). SUPPORTED.
- Hippocampal sequences form before navigation experience in development and are later shaped by experience (Farooq & Dragoi 2019), and a preplay of a novel arm occurs before exposure in adult mice (Dragoi & Tonegawa 2011). SUPPORTED.
- The genome cannot specify synapses one by one, so priors are compressed rules (Zador 2019). SUPPORTED.

## (2) What is open
- No theorem says lazy regimes keep input-level distinctions and rich regimes compress them. Only the empirical Flesch result and the low-rank bias of deep factorization point that way.
- No source tests a weakly informative (small positive value) feature. All tests I read use relevant versus irrelevant.
- No source tests lazy versus rich in a recurrent network trained on k-step prediction with truncated BPTT.
- Whether a preplay-like initialization helps or hurts retention of a weak distinction is untested. Liu 2024 says it can go either way depending on alignment with the task.
- Whether the exact fold (an exact symmetry the inputs cannot break) is initialization-independent is a prediction, not a measured result (INFERENCE below).

## (3) Prior-art risk for over-folding
- Moderate. Flesch 2022 already shows that rich learning attenuates task-irrelevant features and that this is set by init scale. A reviewer will say "over-folding is the rich regime compressing a weak feature". You must show something beyond that: (a) the merged distinction was decodable by the exact history-based Bayes ceiling, so the merge is loss of available information, not removal of an irrelevant feature; (b) retention tracks payoff at fixed init scale (your room-report result, 0.009 to 0.668, n = 6 per arm, internal), which a pure scale story does not predict.
- Saxe 2013/2019 supplies the competing explanation "late learning of a weak mode, not yet learned in the budget". Test it by training longer. If retention rises with training length, over-folding is a learning-time effect.
- Kernel-regime theory could be read as saying that the rich regime's low-rank bias already explains the merge. Control for it with the lazy-limit experiment below.
- Raju 2024 and Schaeffer, Khona & Fiete 2022 (from context file) already warn that results may track implementation choices. An init sweep answers the second directly.

## (4) Experiments in the pRNN setup, ranked

Prediction scheme (INFERENCE, all of it could fail). Fold (exact symmetry merge) should not depend on init, because the symmetric places have identical input histories and no weight setting can separate them. Over-folding (merging of approximately symmetric places the Bayes ceiling can separate) should depend on init. Transfer between symmetry partners follows the fold for exact symmetry and follows over-folding for approximate symmetry.

### Experiment 1 (rank 1). Initial-scale sweep with regime diagnostics
- Manipulation. Recurrent weight scale g in {0.3, 0.6, 1.0, 1.5, 2.5} times the baseline, as a Gaussian init (also a matched-spectrum orthogonal init at each g). Input and readout scale fixed in one arm and co-scaled in a second arm (Kunin: balance matters). Arms: room-report rate 0 and 0.008. 6 seeds per cell.
- Controls. (a) Regime diagnostic per network: relative weight change ||W_end - W_0|| / ||W_0|| and change in the empirical tangent kernel on a held-out batch. Without this you cannot call a run lazy. (b) Longer-training arm at the lowest scale (2x and 4x steps) to separate "learned late" (Saxe) from "never learned". (c) Truncation length varied at the extreme scales to separate regime from credit-assignment horizon (section 2.4).
- Prediction. Exact-symmetry fold index unchanged across g (within seed noise). Room retention for the weak-cue arm higher at large g (lazy) than at small g (rich), decreasing monotonically with the weight-change diagnostic. Prediction fails if retention is flat in g, or rises at small g, or only tracks recurrent gain through memory fading (check with a recurrent-memory probe: decay time of an injected cue in an untrained network).
- Rough compute. 5 scales x 2 inits x 2 arms x 6 seeds = 120 runs of your existing 500-unit training. Per-run time not measured by me. Cap threads at 4 and nice 19 on cpu-angad per your memory note.

### Experiment 2 (rank 2). Lazy-limit test with output rescaling
- Manipulation. Chizat-style scaling: multiply the network output by alpha and subtract the output at init, with alpha in {1, 10, 100} and learning rate scaled by 1/alpha^2. This pushes training toward lazy without changing the architecture (formula from memory, UNVERIFIED; check Chizat 2019 Section 2 before coding).
- Control. Same runs with the room-report signal on and off, and a hidden-state decoder for the distinction.
- Prediction. Room retention increases with alpha, and the payoff effect (0.008 report rate) shrinks, because lazy features do not need a payoff to keep a distinction. Prediction fails if payoff still controls retention at large alpha. That would show over-folding is not a compression-by-rich-learning effect and would strengthen the novelty claim.
- Rough compute. 3 alphas x 2 arms x 6 seeds = 36 runs. Lazy runs may reach worse prediction loss (Chizat: lazy performs worse on hard tasks), so also report the loss next to retention to rule out "kept because never trained".

### Experiment 3 (rank 3). Preconfigured-sequence initialization versus matched controls
- Manipulation. Initialize the recurrent matrix with a generative rule of few parameters: a directed ring or chain with local shift structure plus small-world rewiring probability p (Zador's compressed rule; eLife 93981 small-world result), scaled to spectral radius 1. Not arena-specific. Staged variant: first train a short location-only phase, then the sequence structure (Farooq & Dragoi order).
- Controls. (a) Same spectral radius and same rank, structure shuffled (Gaussian with the same singular values). (b) Orthogonal random init. (c) Rank-matched low-rank init misaligned to the task (Liu 2024: alignment decides the regime).
- Prediction. Faster early loss descent than controls (the Saxe/Zador story). Higher retention of the weak room distinction only if the chain supplies a slow mode that carries the cue. Fold and exact-symmetry transfer unchanged. Prediction fails if the structured init equals the shuffled control on every metric. That outcome would mean the structure carries no information beyond spectrum and rank.
- Rough compute. 4 inits x 2 arms x 6 seeds = 48 runs, plus 6 seeds for the staged variant.

Order of work: run Experiment 1 first because it also serves as the hyperparameter sweep that Schaeffer, Khona & Fiete 2022 would demand. Experiment 2 is the causal test for the "rich compresses" mechanism. Experiment 3 is the developmental-prior question and has the weakest prediction.
