# 05. Prediction, hidden-state inference, and the case for simple models

Date of search: 2026-10-15. Method note: WebFetch returns quotes capped at 125 characters, so quotes below are fragments. SUPPORTED means the fragment was returned by a fetch of the cited page (or read by pdftotext from the downloaded PDF). UNVERIFIED means the claim came from search snippets only. INFERENCE means my own reasoning.

## Answer in brief

- The form of prediction that scales is latent (self-)prediction of the next or future representation, trained with a stop-gradient or EMA target: JEPA, SPR, BYOL. It is not the successor representation (SR) as a tabular or linear object.
- The SR scales in one narrow form: successor features plus forward-backward (FB) representations for zero-shot RL. I found no evidence of SR agents in frontier RL.
- Predictive coding (PC) as a credit-assignment algorithm does not yet match backprop at depth. Only one ImageNet result exists, and it uses a different algorithm (equilibrium propagation).
- State splitting (clone/orthogonalized states) is untested at scale. Next-token transformers already track belief states on small HMMs, but Sun et al. 2025 report that plain next-input-predicting networks did not orthogonalize.
- The "simple models suffice" literature (Levenstein, Raju, Stachenfeld) makes explanatory claims about hippocampal phenomena. Schaeffer et al. 2022 show such explanatory success depends on implementation choices. None of the unifying claims was tested at AI scale.

## (a) Successor representation / successor features

1. Principle. Represent a state by the discounted expected future occupancy of states under the current policy. Minimal form: M = (I - gamma T)^-1 (tabular); value V = M r. Successor features generalize M to features phi, so Q(s,a) = psi(s,a)^T w with reward weights w. Owner: Dayan 1993; hippocampal version Stachenfeld, Botvinick, Gershman 2017.

2. Hippocampal evidence. Moderate, mostly model fits, few direct tests.
   - Stachenfeld claim. SUPPORTED. https://www.biorxiv.org/content/10.1101/097170v4.full : the map is "essentially predictive, encoding expectations about an animal's future state."
   - Stated limits. SUPPORTED, same URL: "the SR is still an incomplete account of reward-dependent place fields." And: "the SR cannot replace the full functionality of model-based sweeps."
   - Search found supportive work (George et al. eLife 2023, a model; Ekman et al. eLife 2023, human fMRI, temporal domain only) and no direct falsification. UNVERIFIED (search snippets only).

3. AI evidence.
   - Successor features + generalized policy improvement (Barreto et al. 2017), https://arxiv.org/abs/1606.05312 . SUPPORTED: "successor features", "a value function representation that decouples the dynamics of the environment from the rewards". Gain: transfer across reward changes on navigation and simulated robot-arm tasks; the fetched page gave no numbers. Small-scale benchmark.
   - Machado, Barreto, Precup, Bowling, JMLR 24(80), 2023, https://arxiv.org/pdf/2110.05740v3 . SUPPORTED (pdftotext): "we focused on the tabular case for conceptual clarity." And: "Scaling these ideas up has been an active topic of research." The review's own evidence is tabular. It states "We believe using the SR as the main substrate for temporal abstraction is a promising research direction", which is a belief, not a measured gain.
   - Large-scale SR-family result: Meta Motivo, https://arxiv.org/abs/2504.11054 . SUPPORTED: "the first humanoid behavioral foundation model that can be prompted to solve a variety of whole-body tasks"; "outperforming state-of-the-art unsupervised RL and model-based baselines". Method: FB representations. This is the strongest "SR scales" datapoint. It is a humanoid-control benchmark, not language or Atari-scale.
   - Limits of the FB/SF family. UNVERIFIED (search snippets): FB needs "large and diverse datasets"; a 2025 RLJ paper says SF-based methods rely on "a linear encoding of tasks".
   - Frontier RL usage. I found no SR-based agent in frontier systems. This is an absence in my search, not proof. The dominant scaled predictive components are latent world models (DreamerV3, MuZero-style), not SR. DreamerV3 abstract (search snippet, UNVERIFIED): single configuration over 150+ tasks, first to collect Minecraft diamonds from scratch (https://arxiv.org/abs/2301.04104).

4. Verdict: scales with caveats (only as successor/forward-backward features for zero-shot control). Untested for language and large-scale pixel RL.

5. Open. Test: replace the value head or auxiliary loss in a standard Atari/Procgen agent with a successor-feature head versus a matched SPR auxiliary loss, at 100k and 2M+ frames, 3 seeds. Metric: median human-normalized score. Rough compute: Atari 100k is hours per run on one GPU; 2M frames is tens of GPU-hours per run.

## (b) Predictive coding networks

1. Principle. Each layer predicts the layer below; weights change using local prediction errors after activities relax to minimize an energy. Minimal form: E = sum_l ||x_l - f(W_l x_{l+1})||^2, inference by gradient descent on x, then a local Hebbian-like weight update. Owners: Rao and Ballard 1999; Whittington and Bogacz 2017.

2. Hippocampal evidence. Weak for the hippocampus specifically. PC is mostly argued for cortex. I did not search hippocampal PC data. Status: untested here.

3. AI evidence.
   - Reviews. Millidge et al. 2022, https://arxiv.org/abs/2202.09467 . SUPPORTED: PC is "a general-purpose algorithm able to train neural networks using only local computations."
   - Song et al. 2024, Nat. Neurosci. 27:348, DOI 10.1038/s41593-023-01514-1. I could not open the paper (Nature redirect, PMC captcha). UNVERIFIED beyond search-snippet content: prospective configuration infers the target activity first, then changes weights, and "learns more efficiently in many settings" on small tasks and reproduces human and rat learning patterns. Scale of tested networks: not read.
   - Pinchetti et al. 2024, https://arxiv.org/pdf/2407.01163 . SUPPORTED (pdftotext): PCNs "comparable to those of backprop" on CIFAR-100 and Tiny ImageNet. Then: "the performance of models of depth up to 7 is comparable to those of backprop, while those of deeper models lag behind." And: "backprop-trained ResNet18 models outperformed all previously tested VGG models, further emphasizing the gap in scalability between the two." Compute: the cost grows with layers L and inference steps T (Section 6.1, Fig. 8). Best PC result is VGG5; the trend is VGG5 > VGG7 > VGG9 > ResNet, the reverse of backprop.
   - Depth fixes. muPC (Innocenti et al., NeurIPS 2025), https://arxiv.org/abs/2505.13124 . SUPPORTED: "allows stable training of very deep (up to 128-layer) residual networks on simple classification tasks". Simple tasks only.
   - ImageNet. https://arxiv.org/abs/2606.03584 . SUPPORTED: a 10-layer convolutional PCN on full ImageNet reached "13.23% test error rate on the top-5 classification task", "close to the 12.2% backpropagation baseline". The method is equilibrium propagation with a PC energy, so the standard PC algorithm itself has no ImageNet result in my search. Gap: 1.03 percentage points of top-5 error, against a baseline of 12.2% (same page). I did not verify that the baseline architecture is the same depth.
   - No transformer-scale or LLM-scale PC result found.

4. Verdict: does not scale yet (credit assignment). Scales to ImageNet at 10 layers with a changed algorithm. Untested at transformer scale.

5. Open. Test: train a small GPT (about 10M parameters) on a fixed text corpus with PC (muPC parameterization) versus backprop, matched parameters and tokens. Metric: validation loss and wall-clock per token. Compute: single-GPU, a few hours per run. Baseline gap from Pinchetti: PC cost multiplies backprop cost by the number of inference steps T.

## (c) Self-predictive / latent prediction objectives

1. Principle. Predict your own future (or masked) latent representation from the current one, with the target produced by a slowly updated copy of the encoder, so the model does not need to reconstruct pixels. Minimal form: loss = || g(f(x_t), a_t) - sg[f_target(x_{t+1})] ||^2. This is the "prediction" in Levenstein-style sequential prediction, with the target in latent space.

2. Hippocampal evidence. Indirect. Predictive structure in hippocampal activity exists (see (a) and (e)), but a stop-gradient latent target has no hippocampal data. INFERENCE.

3. AI evidence (all SUPPORTED by fetched abstracts).
   - BYOL, https://arxiv.org/abs/2006.07733 : "BYOL reaches 74.3% top-1 classification accuracy on ImageNet using a linear evaluation with a ResNet-50 architecture". It needs no negative pairs.
   - SPR, https://arxiv.org/abs/2007.05929 : "trains an agent to predict its own latent state representations multiple steps into the future"; "a median human-normalized score of 0.415" on Atari 100k; "a 55% relative improvement over the previous state-of-the-art"; "exceeds expert human scores on 7 out of 26 games". This is the closest deep-RL analog of a hippocampal predictive objective, and the gain is in sample efficiency.
   - I-JEPA, https://arxiv.org/abs/2301.08243 : "we train a ViT-Huge/14 on ImageNet using 16 A100 GPUs in under 72 hours"; "highly scalable" with ViTs.
   - V-JEPA 2, https://arxiv.org/html/2506.09985 : "77.3 top-1 accuracy on Something-Something v2"; "39.7 recall-at-5 on Epic-Kitchens-100"; the action-conditioned world model succeeds on 80% of cup and 65% of box tasks across two labs (Octo baseline: 10% average); "16 seconds per action" against about 4 minutes for Cosmos. Limits: error accumulation in autoregressive rollout; image goals only; camera calibration.
   - Representation convergence context: Huh et al. 2024, https://arxiv.org/abs/2405.07987 , "representations in AI models, particularly deep networks, are converging" (SUPPORTED). It does not isolate prediction as the cause.
   - Held with scale: BYOL, I-JEPA, and V-JEPA 2 each report gains as model/data grew (I-JEPA: "highly scalable"). A direct JEPA vs generative-pixel scaling comparison at LLM scale was not found.

4. Verdict: scales (as a representation-learning and world-model objective). Whether it beats next-token prediction for language was not tested in anything I read.

5. Open. Test: add an SPR-style multi-step latent prediction loss to a transformer RL agent with the recurrent state held out, versus the same agent with no auxiliary loss, on a partially observed gridworld family with aliased observations. Metric: return and linear decodability of the hidden state (the state-splitting probe in (d)). Compute: tens of GPU-hours.

## (d) Hidden-state inference and state splitting

1. Principle. When the same observation occurs in different sequential contexts, the model builds separate latent states ("clones") for each context, so that the state is a hidden-Markov-model state, not the observation. Minimal form: a hidden Markov model with C clones per observation, with a sparse transition matrix, fit by EM (Clone-structured causal graph, CSCG; George et al. 2021, Nat. Commun.). Established neighbouring terms: belief state, partially observable MDP, hidden Markov model.

2. Hippocampal evidence. Moderate to strong for a state-like code.
   - Sun et al. 2025 (Nature 640:165), https://pmc.ncbi.nlm.nih.gov/articles/PMC11964937/ . SUPPORTED. Mice learned two similar virtual tracks; CA1 activity became progressively decorrelated into "orthogonalized representations resembling a state machine" with task-state-specific "state cells". "Among the models tested, only the CSCG consistently reproduced this precise decorrelation trajectory."
   - Same page, negatives: RNNs with rectified linear or sigmoid units reached high next-input prediction accuracy "without developing the orthogonalized representations characteristic of hippocampal activity." LSTMs and transformers "did not naturally produce orthogonalized representations unless explicitly encouraged." Counter-condition: vanilla RNNs with softmax (soft winner-take-all) activation "did produce fully orthogonalized representations when fully trained", and LSTMs did only with a cost that "explicitly penalized activity correlation." So the architecture and objective matter, not prediction alone.
   - Authors claim "implications for both biological and artificial intelligence", and suggest discrete latent-state models may suit planning and reasoning (SUPPORTED, paraphrase from fetch).
   - Limit: the data are two tracks, one task. The CSCG won against the models they tested, which are not all models.

3. AI evidence.
   - CSCG at scale: none found. The nearest is Swaminathan et al. 2023 (NeurIPS), https://arxiv.org/html/2307.01201v1 , claiming comparable in-context-learning behaviour on small tasks with an interpretable model. UNVERIFIED (search snippet). I found no CSCG-vs-transformer scaling study.
   - Transformers already do hidden-state inference without splitting. Shai et al. 2024 (NeurIPS), https://arxiv.org/html/2405.15943v3 . SUPPORTED: "belief states are linearly represented in the residual stream of transformers". The setup is tiny: HMMs "with only 3-5 states and vocabularies of 2-3 tokens", a 4-layer, d=64 transformer.
   - Whittington, Warren, Behrens 2022 (ICLR), https://arxiv.org/pdf/2112.04035 . Per search snippet (UNVERIFIED): a Transformer with recurrent position encodings replicates place and grid tuning and performs far better than the hippocampal model TEM. This is a positive case where an AI-scale architecture subsumes the hippocampal model.
   - INFERENCE: the Shai result and the Sun result do not conflict. A linear belief-state readout is a distributed code; Sun measures single-neuron orthogonalization of the population vectors. The two measure different things, and no paper I read compares them.
   - No evidence that adding clone-like splitting improves a large model on any benchmark.

4. Verdict: untested at scale. Hidden-state inference itself (belief tracking) appears at small scale in transformers without special design. Whether explicit splitting adds anything is unknown.

5. Open. Simplest test: take the aliased-observation environments of Sun et al. (two similar tracks) and train a small transformer, an LSTM, and a transformer with a softmax/sparse-WTA bottleneck on next-input prediction. Measure (i) next-token accuracy, (ii) cross-track population-vector correlation across training (their metric), (iii) sample efficiency and out-of-distribution transfer when a third track is added. Baseline: the same model with no bottleneck. Compute: minutes per run on one GPU. If the bottleneck gives (ii) without hurting (i), and improves (iii), splitting is a candidate ingredient. If (iii) does not improve, it is a readout property only.

## (e) Do simple models suffice?

1. Principle. One objective explains many hippocampal phenomena.
   - Levenstein et al. 2024 (bioRxiv, v2), https://www.biorxiv.org/content/10.1101/2024.04.28.591528v2.full . SUPPORTED: "this framework provides a unifying theory for hippocampal functions." Conditions: "Offline simulations only emerged in networks that used recurrent connections", multi-step sequence prediction and head-direction plus speed inputs were required, and single-step prediction did not produce a map. Authors' stated limits: networks started from random weights (the hippocampus has pre-existing connectivity); synaptic plasticity realism was not a focus; the model receives direct visual input. Example network: 600 recurrent units.
   - Raju et al. 2024 (Sci. Adv. 10:eadm8470), https://pmc.ncbi.nlm.nih.gov/articles/PMC11290523/ . UNVERIFIED beyond snippet: CSCG "explains over a dozen hippocampal phenomena" (snippet: "over a dozen different hippocampal phenomena ... are succinctly and mechanistically explained by our model"). I found no independent replication (search said so).
   - Stachenfeld 2017: SR explains place-field skew, barrier effects, and grid fields as a basis (SUPPORTED above), with the limits listed in (a).

2. Critique. Schaeffer, Khona, Fiete 2022 (NeurIPS 2022 workshop), https://papers.neurips.cc/paper_files/paper/2022/file/66808849a9f5d8e2d00dbdc844de6333-Paper-Conference.pdf . SUPPORTED (pdftotext): the results of deep-learning grid-cell models "may be more strongly driven by particular, non-fundamental, and post-hoc implementation choices than fundamental truths about neural circuits or the loss function(s) they might optimize." Also: "Networks trained on path integration tasks almost always learn to optimally encode position, but almost never learn grid-like representations to do so." And: "Multiple grid modules ... do not emerge from path integration." Their point is about grid cells and path integration, not about SR or CSCG. INFERENCE: the same test applies to any "one principle explains many phenomena" claim. A unifying claim needs to say which phenomena the model fails to produce and what implementation choices were swept.

3. Case that simple models suffice (data-side). Gardner et al. 2022 (Nature 602:123), https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8810387/ . Per search snippet (UNVERIFIED): grid-module population activity "resides on a toroidal manifold, as expected in a two-dimensional CAN". Population activity in a module follows a simple, low-dimensional structure, which supports minimal continuous-attractor models for that circuit. It says nothing about AI scaling.

4. Verdict: the unifying claims are untested at scale and untested against a matched set of non-predictive controls. Levenstein is the most careful because it reports conditions under which the map fails to appear.

5. Open. A test the three unifying theories share: list 5 hippocampal phenomena (place-field skew, remapping, splitter cells, replay direction control, theta sequences). For each of SR, CSCG, and Levenstein-style predictive RNN, report pass/fail with the same task and hyperparameter sweep (Schaeffer-style). Compute: CPU-scale for SR and CSCG, one GPU for the RNN.

## Ranking: (hippocampal evidence) x (evidence it scales)

Scores are my INFERENCE from the evidence above, on a 0-3 scale each.

| Rank | Principle | Hippocampal | Scales | Product | Verdict |
|---|---|---|---|---|---|
| 1 | Latent next/future-representation prediction (JEPA, SPR, BYOL) | 1 (indirect) | 3 (ImageNet, Atari, robot world model) | 3 | scales |
| 2 | Successor features / forward-backward representations | 2 (model fits, stated limits) | 2 (Meta Motivo; linear-task limit) | 4 | scales with caveats |
| 3 | Hidden-state inference (belief state) in sequence models | 2 | 1 (small HMMs only) | 2 | untested at scale |
| 4 | State splitting / orthogonalization (CSCG) | 3 in one task (Sun 2025) | 0 (no scaled test) | 0 | untested at scale |
| 5 | Predictive coding as learning rule | 1 (cortex, not hippocampus) | 1 (10-layer ImageNet via EP; deep PC lags) | 1 | does not scale yet |

Order by product: SF/FB (4), JEPA-family (3), belief-state inference (2), PC (1), state splitting (0, but highest-value unknown). The product ranks state splitting last only because its scaling score is 0 for lack of any test. Its hippocampal score is the best of the five. The test in (d) is cheap, so it is the highest expected value experiment.

## Answer to the two questions

1. Which form of prediction scales: multi-step prediction of a learned latent, with a stop-gradient/EMA target (SPR, JEPA). This is the form that reached ImageNet, Atari, and real-robot planning in the sources above. The tabular SR and the energy-based PC rule did not scale in the same way.
2. Is state splitting a missing ingredient for AI: unknown. Sun et al. show that plain next-input-predicting RNNs, LSTMs, and transformers did not orthogonalize on their task unless the activation or cost forced it. Shai et al. show transformers still hold the belief state. No source I read shows that orthogonalization improves a task metric in an AI system.

## Not verified

- Song et al. 2024 full text (Nature page redirect, PMC captcha).
- Barreto 2017 numeric results (abstract only).
- Raju 2024, Gardner 2022, Whittington 2022, Swaminathan 2023, DreamerV3: search snippets only.
- Sun et al. text beyond character 100000 of the PMC page.
- Absence claims ("no SR in frontier RL", "no CSCG at scale") come from a handful of searches, not an exhaustive survey.
