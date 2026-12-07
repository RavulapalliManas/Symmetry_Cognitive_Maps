# Angle 3: factorization of structure from content, and relational/compositional generalization

Method note. Quotes below were returned by WebFetch/WebSearch on the cited URL (quotes capped at 125 characters by the tool). SUPPORTED = quote read from the page. UNVERIFIED = could not open the primary page. INFERENCE = my reasoning. Several pages (Nature, PMC for TEM and Liu 2019 full text, Dreamer PDF) did not load fully; where so, I say it.

## 1. Principle

One plain sentence: keep a reusable structural code (the transition rules of a space or relation graph) separate from a swappable content code (what sits at each node), and bind them in a fast memory.

Established names: "structure-content factorization" / "abstraction and generalization of structure" (Behrens et al. 2018; Whittington et al. 2020); "systematic compositionality" (Fodor and Pylyshyn 1988; Lake and Baroni 2018); "world model" (RL).

Minimal formal version (TEM, Whittington 2020):
- Structural code g_t updates by an action-dependent transition: g_{t+1} = f(g_t, a_t). It is shared across environments with the same graph.
- Content code x_t is the sensory observation.
- Hippocampal code p_t binds g_t and x_t in a Hebbian memory M: p_t = bind(g_t, x_t); recall x from (g, M).
- Generalization to a new world with a known structure is then only memory writing, with no weight learning.
- The simplest ablation form is: a latent state s_t with s_{t+1} = T_a(s_t), a content embedding e(x), and a key-value store keyed by s.

A second, weaker form is a purely relational one: represent items by their position in a learned graph/ordering and reuse that coordinate system for new items (Liu 2019; Constantinescu 2016).

## 2. Hippocampal-entorhinal evidence (data, not models)

Strength: moderate to strong for spatial reuse in rodents; moderate for non-spatial reuse in humans (fMRI/MEG, small n, indirect).

- Rodent grid reuse. Grid phase structure persists across environments while place cells remap (Fyhn et al. 2007, Nature 446:190). SUPPORTED, https://ideas.repec.org/a/nat/nature/v446y2007i7132d10.1038_nature05601.html (via search result abstract): "local ensembles of grid cells thus maintain a constant spatial phase structure". Same abstract: global remapping "is always accompanied by a coordinate shift in the firing vertices of the grid cells". Drawback: grid fields shift and rotate on remapping, so the code is reused up to a rigid transform, not identical.
- Humans, non-spatial reuse of structure. Baram et al. 2021 (Neuron 109:713), n = 28 analysed of 32 scanned (SUPPORTED, https://pmc.ncbi.nlm.nih.gov/articles/PMC7889496): "Using a searchlight analysis, we found a strong effect in the right EC." and "all analyses presented are based on data from 28 subjects." Entorhinal representations stayed consistent across problems only when the task structure was the same (paraphrase of the fetched summary; the abstract sentence read was "Knowledge of the structure of a problem, such as relationships between stimuli, enables rapid learning"). vmPFC and ventral striatum prediction-error signals also depended on structure. Drawback: RSA at fMRI resolution cannot show that a grid-like code carries the structure.
- Constantinescu, O'Reilly, Behrens 2016 (Science 352:1464), 28 subjects (SUPPORTED, https://pmc.ncbi.nlm.nih.gov/articles/PMC5248972/): "Twenty-eight healthy subjects performed a stimulus-outcome (S-O) learning task." Abstract excerpt read: "Grid cells use a hexagonally-symmetric code to organize spatial representations". The finding is a hexagonal fMRI modulation (6-fold) for 2D conceptual (bird-neck/leg-length) space in entorhinal and vmPFC. Drawback: the 6-fold fMRI signal has been criticised as a proxy for grid cells and was not replicated in every follow-up; I did not verify replications in this pass (UNVERIFIED).
- Mark et al. 2024 eLife (follow-up): EC representations generalise across non-spatial tasks that share a hexagonal structure but differ in size and stimuli (SUPPORTED as a search-result paraphrase only, https://elifesciences.org/articles/101134; page did not load).
- Liu et al. 2019 (Cell 178:640), n = 21 + 22 analysed (SUPPORTED, https://pmc.ncbi.nlm.nih.gov/articles/PMC6657653): "Knowledge abstracted from previous experiences can be transferred to aid new learning." MEG replay of new objects followed the learned rule's order, not the seen order. A code "factorized into sequence position and sequence identity" preceded the object code by 50 ms (search-result paraphrase of the abstract). This is the cleanest human datum for factorization, but MEG decoding is indirect and n is small.
- No single-unit or causal evidence in humans that the hippocampus is required for the transfer. INFERENCE.

## 3. Models

- TEM (Whittington et al. 2020, Cell 183:1249). SUPPORTED, https://pmc.ncbi.nlm.nih.gov/articles/PMC7707106: "each task is composed of two factors, a graph-structure and sensory observations"; "top-layer TEM representations generalize, retaining their properties across different environments". Reproduces grid, band, border, object-vector cells (EC) and remapping place cells (HPC). The fetched text gives model-to-data correlations (r = 0.322, p < 0.01, permutation test) and no baseline comparison against an unfactorized network in the visible part (the rest of the page, 112k characters, was not read). Verdict on evidence: TEM shows factorization is sufficient to explain the cells, not necessary.
- Whittington et al. 2022 review (Nat Neurosci), https://arxiv.org/abs/2202.01682. SUPPORTED: the Perspective aims to "distil their underlying principles of constructing cognitive maps" and bring models "into a common language". Context point: the researcher's complaint (too many models) is the stated motivation of this review. The abstract does not itself name factorization; the full text was not read.
- TEM-transformer (Whittington, Warren, Behrens 2021/22), https://arxiv.org/abs/2112.04035. SUPPORTED: transformers with recurrent position encodings "replicate the precisely tuned spatial representations" and give "dramatic performance gains" over the neuroscience version (tool paraphrase and short quote). Implication (INFERENCE): the factorization (recurrent position code plus content) survives when the memory is attention; the hippocampus-specific parts (Hebbian bind) are not needed. Drawback: tested on small spatial/relational tasks, not language scale.

## 4. AI evidence

### 4a. Emergent world models and spatial/temporal codes in transformers

- Othello-GPT (Li et al. 2023), https://arxiv.org/abs/2210.13382. SUPPORTED: "an emergent nonlinear internal representation of the board state". Table 2 (nonlinear probes, error rates): synthetic-trained 1.8%, championship-trained best 9.4%, randomized network "about 25-26%". Interventions on the representation change outputs. Nanda et al. 2023, https://arxiv.org/pdf/2309.00941: the board is linearly encoded as "mine/yours/empty" relative to the player to move. Verdict: a structure code (board graph state) emerges from next-token training at small scale (8-layer GPT) on a synthetic rule-governed domain. Drawback: the model was trained on ~millions of Othello games, a closed domain with no content/structure split to test.
- Vafa et al. 2024, https://arxiv.org/abs/2406.03689 (also html). SUPPORTED: "our evaluation metrics reveal their world models to be far less coherent than they appear." NYC taxi: next-token validity ~100%, probe recovers intersection for >90%, but compression precision 0.10 (shortest paths), 0.05 (noisy shortest), 0.50 (random walk); with 1% random detours, shortest-path models drop to 0.69 and noisy to 0.52. Othello: championship-trained 0.00 compression, 0.65 distinction precision, 0.27 recall; synthetic-trained 0.98 / 0.99 / 1.00. Drawback for scale claims: a decodable position probe does not mean a coherent state-transition structure. This is the key negative result on "emergent world model".
- Gurnee and Tegmark 2023, https://arxiv.org/abs/2310.02207. SUPPORTED: "We discover that LLMs learn linear representations of space and time across multiple scales." and "the representations are more accurate with increasing model scale." Weakest case: NYC places, R^2 = 0.359 for Llama-2-70b. Authors' own caveat: probing "does not imply that the model actually uses these representations." Scale: representation quality rises with size (the one clear positive scale trend for a structure code). Drawback: the code is of world content coordinates (lat/long, year), not an abstract reusable transition structure, and it comes from supervised probes.
- In-context graph structure. Park et al. 2025 (ICLR), https://arxiv.org/abs/2501.00070. SUPPORTED: "there is a sudden re-organization from pretrained semantic representations to in-context representations" and the transition point "scales as a power-law in m, i.e., the number of nodes in the graph". Main model Llama-3.1-8B; also Llama3.2-1B, Gemma-2-2B/9B. This is the closest AI analogue to TEM: the model builds a context-specified graph code reusing the same weights for new content. Limits: small graphs; causal intervention "does not provide a full explanation" (quote). This is the best existing test bed (see section 7).

### 4b. Compositional generalization and scale

- SCAN, Lake and Baroni 2018, https://arxiv.org/abs/1711.00350. SUPPORTED: "RNNs fail spectacularly." Recurrent nets generalize to minor variation but fail when "systematic compositional skills" are needed.
- Meta-learning for compositionality, Lake and Baroni 2023 (Nature 623:115), https://pmc.ncbi.nlm.nih.gov/articles/PMC10620072. SUPPORTED: "the MLC transformer produced systematic outputs at an average rate (82.4%) close to human performance (80.7%)"; "MLC solves three systematic generalization splits with an error rate of 0.22% or lower"; "On COGS, MLC achieves an error rate of 0.87% across the 18 types of lexical generalization."; "basic seq2seq has error rates at least seven times as high". Limits quoted: "MLC fails to handle longer output sequences (SCAN length split)" and "MLC does not automatically handle unpractised forms of generalization". On GPT-4: "systematicity is still a challenge, or at the very least an open question, even for recent large language models such as GPT-4". Key point (INFERENCE): the gain came from a training distribution of many episodes with changing mappings, not from a hippocampal module. This is a data/objective inductive bias, not an architecture bias.
- Scale does not reliably help fine-tuned models. Qiu et al. 2022, https://arxiv.org/abs/2205.12253. SUPPORTED: "fine-tuning generally has flat or negative scaling curves on out-of-distribution compositional generalization"; in-context learning scales positively but "is generally outperformed by much smaller fine-tuned models". Models up to 11B encoder-decoder and 540B decoder-only (search-result paraphrase).
- Orhan 2021, https://arxiv.org/abs/2109.15101 (ar5iv). SUPPORTED: "larger models are harder to train from scratch"; "the benefits of large-scale pretraining become much clearer with larger models." Pretraining on non-English text or code also helped (search paraphrase); protein pretraining "mostly deteriorates" SCAN/COGS generalization. So pretraining scale helps, and from-scratch scale does not.
- Dziri et al. 2023 (Faith and Fate), https://arxiv.org/abs/2305.18654. SUPPORTED: transformers "show failures on surprisingly trivial problems" and solve compositional tasks by "reducing multi-step compositional reasoning into linearized subgraph matching". Tasks: multi-digit multiplication, logic grid puzzles, dynamic programming. Did not test scale beyond GPT-3.5/4-class; accuracy falls with depth.

### 4c. Structured state in RL

- DreamerV3 (Hafner et al. 2023), https://arxiv.org/abs/2301.04104 (html read). SUPPORTED: "larger model sizes not only achieve higher scores but also require less interaction to solve a task" (12M to 400M parameters); "Dreamer is the first algorithm to collect diamonds in Minecraft from scratch without human data or curricula." One config across 150+ tasks in 8 domains. Verdict: a learned latent world model (RSSM, categorical discrete latents) scales smoothly with parameters. No test of structure/content factorization or transfer to new content with fixed structure; the paper reports no limitations section.
- Not read: Dreamer-style transfer benchmarks, Genie/world-model video scaling. UNVERIFIED; do not cite.

## 5. Verdict per principle

1. Structure-content factorization as an explicit, shared transition code plus content binding (TEM): untested at scale. TEM-transformer shows it ports to attention (INFERENCE from the tool summary), but no result beyond toy graphs.
2. Emergent world/state representation from next-token prediction: scales with caveats. Positive: Othello-GPT, Gurnee-Tegmark (R^2 rises with scale). Negative: Vafa 2024 (NYC taxi compression precision 0.05-0.50; 0.69 -> detour fragility), Nanda caveats.
3. Systematic compositional generalization from scale alone: does not scale for from-scratch/fine-tuned models (Qiu 2022: flat or negative); scales partially via pretraining and in-context learning (Orhan 2021; Qiu in-context positive but weaker than small fine-tuned models). GPT-4 still open per Lake and Baroni 2023. Meta-learning episodes (MLC) fix it at small scale for lexical splits, fail for length.
4. In-context graph/structure learning (Park 2025): scales with caveats (power-law with graph size; small graphs, partial causal effect).
5. Learned latent world model in RL (Dreamer): scales (parameters monotone), but factorization is untested.

## 6. Answer to the question

Scale alone produces a content-coordinate code (Gurnee-Tegmark) and, in closed rule domains, a board-state code (Othello-GPT). It does not reliably produce a transition-consistent structural code that survives distribution shift: Vafa 2024 shows high probe accuracy next to poor compression/distinction scores, and Qiu 2022 shows flat or negative compositional scaling for fine-tuned models. What does close the gap is not a hippocampal module but a training-distribution bias: many episodes in which the content-to-symbol map changes while structure stays fixed (MLC), or in-context exposure (Park 2025). Those are the same pressure TEM exploits (many environments, one structure). INFERENCE: the transferable hippocampal principle is "train across many environments that share structure", with the architecture (separate g and x, Hebbian bind) a secondary, untested choice at scale. This inference has not been tested against a matched architecture-only ablation.

## 7. Open question and cleanest test

Question: is the factorized architecture needed once the multi-environment training signal is present?

Cleanest test (proposal, INFERENCE, not run):
- Task: a family of graph-walk environments (rings, grids, trees; 5-50 nodes) sharing a structure in groups but with random token labels per environment (Park 2025 setup; TEM tasks).
- Arms (equal parameters and data): (A) plain decoder-only transformer, (B) same with a separate recurrent position stream plus content stream (TEM-transformer style), (C) A pretrained on language then fine-tuned. Each at 3 sizes (for example 10M, 100M, 1B) to get a scaling slope.
- Training manipulation: number of distinct environments per structure (1, 10, 100, 1000) at fixed total tokens. This is the MLC variable.
- Held out: new tokens on a seen structure; new structure of a seen family; larger graph (length split).
- Metrics: next-node accuracy on held-out tokens; Vafa-style sequence compression and distinction precision on the model's implied automaton; linear-probe R^2 for node coordinates transferred across environments (cross-environment probe with no refit).
- Baseline: arm A at 1 environment. Expected outcomes that would falsify the claim: if A matches B once environments >= 100, the architecture is unnecessary and the data bias is the principle.
- Compute: ~10^18 to 10^19 FLOPs total for 3 sizes x 3 arms x 4 environment counts at 10M-1B; single-node budget (INFERENCE, not computed from a script).

Cheaper first step: replicate Park 2025 on Llama-3.2-1B vs 8B with the cross-environment probe metric above (inference only, no training).

## 8. Ranking: (hippocampal evidence) x (evidence it scales)

Rated 1-5 by me (INFERENCE); the products are my judgement, not computed from data.

| Rank | Principle | Hippo evidence | Scale evidence | Product |
|---|---|---|---|---|
| 1 | Training across many environments sharing structure (meta-learning / in-context structure inference) | 3 (Baram, Liu, TEM predictions; humans, small n) | 4 (MLC 0.22% error; Park power-law; Orhan pretraining) | 12 |
| 2 | Learned latent state / world model from prediction | 4 (grid reuse, place cell remapping) | 4 (Dreamer monotone with size; Gurnee R^2 rises) but Vafa shows incoherence | 12 with caveat; 9 after Vafa |
| 3 | Explicit structure-content factorization (TEM g/x split, Hebbian binding) | 4 (Fyhn 2007, Liu 2019, Baram 2021) | 1 (TEM-transformer toy scale only) | 4 |
| 4 | Explicit Hebbian binding as memory (vs attention) | 3 | 1 | 3 |
