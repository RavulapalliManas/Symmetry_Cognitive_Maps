# Fast, sparse, one-shot memory beside a slow learner: does it scale?

Scope: angle 4 of the fold literature sweep. Tags: SUPPORTED = quote read on the page I opened (abstract or search excerpt, noted); UNVERIFIED = could not open the primary page; INFERENCE = my reasoning.
Verification limit: PMC and eLife pages returned bot-check or error pages, so BTSP quotes come from search excerpts, not full text. Most AI papers were read at abstract level only. Full-text checks were done for Titans Revisited and TTT-E2E (partial, first 100k characters).

## 1. Candidate principles (plain sentence + minimal formal version)

P1. Complementary learning systems (CLS): a slow, statistics-extracting learner and a fast, episodic store coexist, and the fast store trains the slow one.
- Minimal model: slow parameters theta updated by SGD on a replay buffer; fast store M written once per event (key-value), read by similarity. Output = f_theta(x, read(M, x)).

P2. Fast weights with an error-correcting (delta) write rule: a matrix W is updated in one step per token, W <- W + beta (v - W k) k^T, and read as W q.
- This is one-shot associative memory inside the forward pass. Plain additive outer products (no correction) are the capacity-limited special case.

P3. Test-time learning: the hidden state is itself a model trained by a self-supervised loss on the context while the model runs (TTT, Titans, TTT-E2E).
- Minimal model: inner loop theta_fast <- theta_fast - eta grad L(theta_fast; x_t), outer loop meta-learns the initialisation and L.

P4. Pattern separation by sparse expansion: project input into a larger, sparsely active layer so that similar inputs get less-overlapping codes, then store associations on that code.
- Minimal model: h = TopK(W x) with W random, n_h >> n_x; memory = Hebbian/binary weights on h.

P5. Plateau-gated one-shot plasticity (BTSP): a single, rare dendritic plateau potential potentiates inputs active over a seconds-wide window around it. This is instructive (gated by a teaching signal), not a correlation rule.
- Minimal model: dW_ij = eta * plateau_i * (kernel * x_j)(t), with binary or low-precision W.

P6. Hierarchical external memory for long-lived agents: write episodes to an external index, retrieve into a finite context.
- Minimal model: vector or graph index plus LLM controller (MemGPT, Mem0, HippoRAG).

## 2. Hippocampal evidence (data, not models)

P5 BTSP, strong for CA1, weaker elsewhere.
- Bittner 2017: SUPPORTED (search excerpt, https://www.its.caltech.edu/~jkenny/nb250c/papers/Bittner-2017.pdf and search summary): "a single strong Ca2+ plateau potential in neuronal dendrites ... paired with spatial inputs may be sufficient to produce place cells." Search summary adds place fields "produced in vivo in a single trial", seconds-long asymmetric window. The seconds-window quote itself I did not read on the page. Treat the single-trial claim as SUPPORTED at summary level only.
- Milstein 2021, https://elifesciences.org/articles/73046 (search excerpt): "this behavioral timescale synaptic plasticity (BTSP) can also reshape existing place fields via bidirectional synaptic weight changes that depend on the temporal proximity of plateau potentials to pre-existing place fields." SUPPORTED. So BTSP is bidirectional, not only potentiation.
- Magee 2026 review (Nat Neurosci 29:520-534, PMID 41720996): the existence of the review is SUPPORTED by a lab listing; the content summary I saw is a blog ("induction by single dendritic plateau potentials, temporal extension over seconds, bidirectional modulation, and integration of higher-order feedback"). UNVERIFIED against the paper.
- CA3: a preprint reported BTSP occurs in CA3 "but is less frequent and phenomenologically different" than in CA1 (search excerpt, https://www.biorxiv.org/content/10.1101/2023.10.17.562791.full.pdf; I did not open it). UNVERIFIED. The sparse-binary-synapse memory models below assume CA3-like use, so this matters.
- Drawback: the evidence is mouse CA1 on a linear track with head-fixed or virtual setups. Whether BTSP is the main mechanism of episodic memory writing in freely moving animals, or in humans, is not shown by these sources. INFERENCE.

P4 Pattern separation, strong in DG/CA3 data, but "separation" is partly about input statistics.
- Leutgeb 2007 (Science 315:961), secondary excerpt, https://pmc.ncbi.nlm.nih.gov/articles/PMC3023966 (search listing): DG decorrelates entorhinal inputs; larger changes recruit non-overlapping CA3 assemblies. Paraphrase only. Quote not read. UNVERIFIED verbatim.
- Neunuebel and Knierim 2014 (Neuron 81:416), https://pmc.ncbi.nlm.nih.gov/articles/PMC3904133, search excerpt: "CA3 showed a coherent population response to the conflict (pattern completion), even though its DG inputs were severely disrupted (pattern separation)." SUPPORTED. Follow-up note: DG "may perform an automatic pattern separation function" while CA3 can do either. So separation is DG, completion is CA3, as Marr-style theory predicts.
- Marr 1971 (Phil Trans B 262:23): commentary https://pmc.ncbi.nlm.nih.gov/articles/PMC4360131 says the paper asks how "information about 10,000 events" could be stored by day, retrieved from partial cues, and moved to neocortex overnight. Search paraphrase, not a direct quote. The search could not confirm that Marr's text stresses sparseness. UNVERIFIED for sparsity.
- Sparse expansion elsewhere: Babadi and Sompolinsky 2014 (Neuron 83:1213), https://doi.org/10.1016/j.neuron.2014.07.035 (search excerpt): "Expansion implemented by feed-forward random synaptic weights amplifies variability in the incoming stimuli, and this noise enhancement increases with sparseness of the expanded representation." SUPPORTED. Important drawback: random sparse expansion alone amplifies noise. The benefit needs structured synapses ("synapses that encode the clustered structure of the input").
- Litwin-Kumar 2017 (Neuron 93:1153), search excerpt: dimensionality "peaks at connectivity degrees that match those seen anatomically" for Kenyon and granule cells; "When input synapses are subject to supervised plasticity, however, dense wiring becomes advantageous." SUPPORTED. So sparse wiring is optimal only when the expansion layer is NOT itself trained.
- Dasgupta, Stevens, Navlakha 2017 (Science 358:793), https://repository.cshl.edu/id/eprint/38630/: the fly olfactory circuit "appears to solve similarity search using a variant of locality-sensitive hashing" (search paraphrase). Coverage called it proof of principle.

P1 CLS: Kumaran, Hassabis, McClelland 2016 (Trends Cogn Sci 20:512), https://web.stanford.edu/~jlmcc/papers/KumaranHassabisMcClelland16FinalMS.pdf. Search summary only: the update says "neocortical learning can be fast when new information fits existing structure". This matters. A fast learner needs no hippocampus if the slow learner already has a schema. SUPPORTED at summary level.

P2, P3, P6: no hippocampal data tested directly. The link to biology is by analogy. INFERENCE.

## 3. AI evidence

### P2 Delta-rule fast weights: scales (it is in shipped models)
- Equivalence: Schlag, Irie, Schmidhuber 2021, https://arxiv.org/abs/2102.11174. SUPPORTED: "We show the formal equivalence of linearised self-attention mechanisms and fast weight controllers from the early '90s"; "We infer a memory capacity limitation of recent linearised softmax attention variants"; fix: "replace the purely additive outer products by a delta rule-like programming instruction ... such that the FWP can more easily learn to correct the current mapping from keys to values".
- Origin: Ba et al. 2016, https://arxiv.org/abs/1610.06258. SUPPORTED: "These 'fast weights' can be used to store temporary memories of the recent past".
- Gated DeltaNet (Yang et al.), https://arxiv.org/abs/2412.06464. SUPPORTED: "gating enables rapid memory erasure while the delta rule facilitates targeted updates"; "consistently surpasses existing models like Mamba2 and DeltaNet across multiple benchmarks"; hybrids with sliding-window attention or Mamba2.
- Production use: search-result explainers (not primary) report Qwen3-Next uses 3 Gated DeltaNet blocks per 1 full-attention block, "The heavier layer is kept because DeltaNet is weaker at exact content retrieval." UNVERIFIED (secondary). Primary for Kimi Linear, https://arxiv.org/abs/2510.26692, SUPPORTED: "outperforms full attention under fair comparisons across various scenarios"; "reducing KV cache usage by up to 75%"; "up to 6 times decoding throughput for a 1M context"; it is "a layerwise hybrid of KDA and Multi-Head Latent Attention (MLA)". Baseline: full MLA. 48B total, 3B active (search summary, UNVERIFIED).
- Drawback: the gain is mainly efficiency (KV cache, throughput) at matched quality. It is not a gain in learning new facts. Every shipped system keeps full-attention layers as the exact-recall store (3:1 or similar ratio), so the fast-weight part did not replace the lossless store. INFERENCE from the hybrid designs.
- Negative result on pure fixed-state memory: Jelassi et al. 2024, https://arxiv.org/abs/2402.01032. SUPPORTED: state-space models "fundamentally limited by their fixed-size latent state"; transformers copy strings of exponential length. Arora et al. Zoology, https://arxiv.org/abs/2312.04927. SUPPORTED: "82% of the gap is explained by each model's ability to recall information that is previously mentioned in-context"; a 70M attention model beats a 1.4B gated-convolution model on associative recall.

### P3 Test-time learning: scales with caveats; evidence is mixed
- TTT layers, Sun et al. 2024, https://arxiv.org/abs/2407.04620. SUPPORTED: "The key idea is to make the hidden state a machine learning model itself"; both variants "can keep reducing perplexity by conditioning on more tokens"; Mamba "cannot after 16k context"; TTT-MLP "still faces challenges in memory I/O". Tested 125M to 1.3B only.
- Titans, Behrouz et al., https://arxiv.org/abs/2501.00663 (NeurIPS 2025). SUPPORTED: "a new neural long-term memory module that learns to memorize historical context"; "scale to larger than 2M context window size"; "more effective than Transformers and recent modern linear recurrent models." Abstract gives no numbers.
- Independent reimplementation, Titans Revisited, https://arxiv.org/html/2510.09551v1. SUPPORTED, and it is the main negative result: "Our results reveal that Titans does not always outperform established baselines due to chunking"; "its Neural Memory component consistently improves performance compared to attention-only models"; on MovieLens 1M "Titans failed to outperform the BERT4Rec baseline"; with frozen backbone, "memory updates alone are insufficient for meaningful test-time learning." Search snippet also says the original lacked code and the results were hard to reproduce. Small-scale reimplementation, so it does not refute the 2M-context claim. It does show the gain over attention-only is real but the gain over strong baselines is not.
- TTT-E2E, https://arxiv.org/abs/2512.23675 and https://arxiv.org/html/2512.23675v1. SUPPORTED: "We formulate long-context language modeling as a problem in continual learning rather than architecture design"; 3B parameters, 164B tokens; scales with context like full attention while Mamba 2 and Gated DeltaNet do not; 2.7x faster than full attention at 128K. Limits, SUPPORTED: "Transformer with full attention dramatically outperforms the other methods, including ours, especially in long context" on needle-in-a-haystack, because the method "leaves out seemingly irrelevant details, such as the target string"; training is "about 3.4x slower at 8K" and uses gradients of gradients. This is the cleanest evidence that a slow-weight-compressing memory loses exact episodic detail. A hippocampus-like exact store is what it lacks. INFERENCE.
- Nested Learning / HOPE, https://arxiv.org/abs/2512.24695. Search excerpt: HOPE "shows promising results in language modeling, continual learning, and long-context reasoning tasks." No numbers read. UNVERIFIED as a scaling result.

### P6 External memory for agents: scales with caveats (works, but is engineering, not learning)
- MemGPT, https://arxiv.org/abs/2310.08560. SUPPORTED: "virtual context management, a technique drawing inspiration from hierarchical memory systems". Inspiration is operating-system paging, not the hippocampus.
- Mem0, https://arxiv.org/abs/2504.19413. SUPPORTED: "26% relative improvements in the LLM-as-a-Judge metric over OpenAI"; "91% lower p95 latency" and over 90% token savings vs full-context (LOCOMO). Self-reported by the authors, one benchmark. Baseline for the 26% is OpenAI's memory feature.
- HippoRAG, https://arxiv.org/abs/2405.14831. SUPPORTED: "inspired by the hippocampal indexing theory"; outperforms SOTA "by up to 20%" on multi-hop QA; "10-30 times cheaper and 6-13 times faster" than IRCoT. Retrieval benchmarks, not scaled continual learning.
- Drawback: none of these write into the slow weights. They test the fast store only, so they do not test the CLS claim (fast store teaches the slow learner). INFERENCE.

### P4 Sparse expansion in modern AI: untested as an LLM memory principle; one adjacent positive
- Memory Layers at Scale, https://arxiv.org/abs/2412.09764. SUPPORTED: "trainable key-value lookup mechanism to add extra parameters to a model without increasing FLOPs"; memory-augmented models "beat dense models that have over twice the compute budget" and beat MoE at matched compute and parameters; "gains are especially pronounced for factual tasks"; up to 128B memory parameters, 1T tokens, base up to 8B. This is sparse lookup (product-key) used as slow parametric memory, trained by SGD. It supports sparse high-capacity storage, not one-shot writing. INFERENCE.
- Hopfield link: Ramsauer et al., https://arxiv.org/abs/2008.02217. SUPPORTED: "can store exponentially (with the dimension of the associative space) many patterns"; "The new update rule is equivalent to the attention mechanism used in transformers." Attention over a KV cache is already a fast, one-shot, exact associative memory. INFERENCE: this is why the marginal value of a hippocampus-style add-on is only for what the context window cannot hold.
- Fly hash (Dasgupta 2017) was shown on similarity search benchmarks at small scale, not in LLMs. UNVERIFIED for scale.

### P5 BTSP in ML
- Wu and Maass (Nat Commun 2025), https://ideas.repec.org/a/nat/natcom/v16y2025i1d10.1038_s41467-024-55563-6.html, search summary: "BTSP creates through one-shot learning a high-capacity content-addressable memory with just binary weights"; contrasts Hopfield networks that need weight values growing with items; reproduces a "repulsion effect". SUPPORTED at search-summary level. I could not open the full text (PMC bot-check, bioRxiv PDF compressed), so capacity scaling numbers are UNVERIFIED. No evidence found of BTSP rules used in a deep network at scale. UNVERIFIED / untested.
- Blueprint survey https://arxiv.org/pdf/2511.04455 surfaced in search; not read.

### Catastrophic forgetting at scale: still matters, but scale helps only for pretrained models used with small updates
- Ramasesh, Lewkowycz, Dyer, ICLR 2022, https://mlanthology.org/iclr/2022/ramasesh2022iclr-effect. SUPPORTED: "large, pretrained ResNets and Transformers are significantly more resistant to forgetting" than models trained from scratch; the robustness "systematically improves with scale of both model and pretraining dataset size" (search summary wording); class representations grow more orthogonal with scale. (arXiv ID I tried first, 2205.09005, was the wrong paper. Do not cite it.)
- Opposite sign for LLMs: Luo et al. 2023, https://arxiv.org/abs/2308.08747. SUPPORTED: within 1B to 7B, "as the model scale increases, the severity of forgetting intensifies." The paper suggests larger models have more to lose.
- LoRA: Biderman et al. 2024, https://arxiv.org/abs/2405.09673. SUPPORTED: "LoRA substantially underperforms full finetuning"; "LoRA better maintains the base model's performance on tasks outside the target domain." Low-rank, small updates trade learning for forgetting. This is a slow/fast trade-off in miniature.
- Reconciliation, INFERENCE: Ramasesh measures image and small-NLP task sequences from a pretrained start. Luo measures instruction-tuned LLM capabilities during continual fine-tuning. The two do not conflict on the same metric. Forgetting is not solved by scale in LLM post-training, and the field mitigates it with replay, LoRA, and regularisation. I found no 2024-2026 source in this sweep showing a large model that learns a new fact stream online without forgetting.

## 4. Verdict per principle

| Principle | Verdict | Basis |
|---|---|---|
| P2 delta-rule fast weights | Scales with caveats | Gated DeltaNet / Kimi Linear in 48B-class hybrids; gain is efficiency; exact-recall attention layers retained |
| P3 test-time learning | Scales with caveats | TTT-E2E at 3B/164B tracks full attention but loses needle retrieval; Titans gains not reproduced against strong baselines |
| P6 external episodic memory | Scales with caveats (as retrieval) | Mem0, HippoRAG gains on QA; no consolidation into weights |
| P1 CLS (fast store trains slow learner) | Untested at scale | Replay for forgetting exists; no LLM-scale test of fast-to-slow consolidation found |
| P4 sparse expansion | Untested at scale for one-shot memory; sparse lookup scales as parametric memory | Memory Layers at Scale (128B memory parameters) |
| P5 BTSP rule | Untested at scale | Only small binary-synapse models |

Answer to the angle question: "a fast, one-shot memory beside a slow learner" scales as a pattern. Every 2024-2026 long-context system has an exact, lossless, fast store (attention/KV cache) and a compressed, learned store (state, fast weights, or weights). The sparse and the BTSP-specific parts of the hippocampal story have no scaled evidence. Note that the exact store in LLMs is attention itself, so the hippocampus-like piece is already present in transformers (INFERENCE from Ramsauer 2020). The open gap is consolidation from fast to slow.

## 5. Open questions and simplest tests

Q1. Does a sparse, one-shot, error-gated write beat a dense delta-rule write at equal state size?
- System: Gated DeltaNet at 340M to 1.3B (public recipes, https://arxiv.org/abs/2412.06464).
- Manipulation: replace the dense key with a TopK-sparse expansion of the key (n_h = 8x, k = 1-5% active) and gate writes by a prediction-error signal (BTSP-like "plateau").
- Baselines: dense Gated DeltaNet at equal state bytes; same plus 2x state.
- Metric: MQAR / Zoology associative recall accuracy vs number of key-value pairs; perplexity on the Pile slice.
- Compute: roughly 8 to 16 GPU-days per size on cpu-angad-class GPU access (INFERENCE; the shared box is CPU, so this needs a GPU allocation). Cap BLAS threads at 4 and nice 19 if CPU-side.
- Could fail: the Babadi and Litwin-Kumar results predict random sparse expansion adds noise unless trained. A null here would be informative.

Q2. Does fast-to-slow consolidation reduce forgetting in an LLM that learns a fact stream?
- System: 1B pretrained LLM, stream of 5k synthetic facts in 50 batches.
- Arms: (a) full finetune, (b) LoRA, (c) external memory only (Mem0-style), (d) external memory + periodic replay finetune of retrieved items.
- Metric: accuracy on all facts after the last batch, and on a held-out general benchmark (forgetting). Report n facts and seeds from the file.
- Compute: under 1 GPU-day per arm. Tests CLS directly. Baseline (a) vs (b) trade-off is already known from Biderman 2024.

Q3. Which part of the Titans gain survives independent training? Re-run Titans Revisited with the memory module at 340M and a gated delta baseline at matched state size. Metric: perplexity and needle accuracy at 16k to 128k.

## 6. Ranked list: (hippocampal evidence) x (evidence it scales)

1. P1/P6 complementary fast episodic store plus slow learner: hippocampal evidence strong (CLS, lesion and replay literature, not re-verified here); AI evidence moderate as retrieval, absent as consolidation.
2. P2 delta-rule fast weights: hippocampal evidence indirect (INFERENCE only: BTSP is error-gated, but no source here ties it to the delta rule); AI evidence strong (shipped hybrids). Score is high only because of the AI factor.
3. P4 sparse expansion / pattern separation: hippocampal evidence strong (Neunuebel and Knierim, Leutgeb); AI evidence weak (adjacent Memory Layers result; Babadi and Litwin-Kumar caution on random expansion).
4. P3 test-time learning: hippocampal evidence none directly; AI evidence mixed (TTT-E2E positive but loses recall; Titans partly unreproduced).
5. P5 BTSP: hippocampal evidence strong in CA1, weaker in CA3; AI evidence essentially none at scale.

## Unresolved sourcing
- Full-text quotes for Bittner 2017 (seconds window), Milstein 2021, Wu and Maass 2025 (capacity scaling) not read. PMC and eLife returned bot checks.
- Marr 1971 original text not read.
- "Li et al. 2024" BTSP memory model named in the brief was not located. The closest found is Wu and Maass 2025. Do not cite Li.
- Qwen3-Next architecture ratio rests on secondary explainers.
