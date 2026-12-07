# Angle 2: content-addressable associative memory (hippocampus and transformers)

Tool note: WebFetch returns model-summarised pages with a 125-character quote cap. Quotes below are what the fetch returned. Items marked SUPPORTED had a quote returned. Everything else is tagged.

## 1. Principle

P1. Content-addressable key-value binding. A stored pattern is recalled from a partial or noisy cue by similarity to its content, not by address.
Minimal formal version (Ramsauer et al. 2020): xi_new = X softmax(beta X^T xi), with stored patterns as the columns of X. This is one softmax-attention step with keys = values = stored patterns.

P2. Sparse, decorrelating write path in front of the store (pattern separation). Inputs are expanded and sparsified (dentate gyrus to CA3) so that stored patterns overlap little.
Minimal formal version: a random expansion layer with k-winners-take-all, then an autoassociative store. Kanerva's sparse distributed memory (SDM) is the established model of this.

P3. Fast one-shot write, slow read-out. A new item is stored in one exposure, with no gradient descent on the weights.
Minimal formal version: append (k, v) to a memory and read it by attention or kNN.

P4. Sequence retrieval from contiguity (episodic recall of what came after). Retrieve the item that followed the cued item last time.
Minimal formal version: the induction-head rule [A][B] ... [A] -> [B]. The human-memory model of this is CMR (contextual maintenance and retrieval).

## 2. Hippocampal evidence (data, not models)

P1, CA3 as autoassociator, evidence moderate.
- Nakazawa et al. 2002 (Science 297:211): deleting NMDA receptor subunit NR1 in CA3 pyramidal cells left full-cue memory intact and impaired recall from partial cues. Source: https://tonegawalab.mit.edu/wp-content/uploads/2014/06/240_Science_Nakazawa_2002.pdf (found by search; page not opened). Status: UNVERIFIED beyond the search summary, which said "impaired in retrieving this memory when presented with a fraction of the original cues".
- Caveat (INFERENCE): the manipulation removes NMDA receptors, not the recurrent collaterals, so it shows CA3 plasticity matters for partial-cue recall. It does not prove an attractor store.
- Neunuebel and Knierim 2014 (Neuron), https://pmc.ncbi.nlm.nih.gov/articles/PMC3904133, SUPPORTED: CA3 showed "a coherent population response to the conflict (pattern completion)" while its DG inputs were "severely disrupted (pattern separation)". n = 7 rats; 146 CA3 and 96 DG units in the first session; "11 of 40" CA3 data sets versus "1 of 29" DG data sets were significantly clustered. Limit: recordings came from intermediate and distal CA3 only (search summary of a later review).

P2, DG pattern separation, evidence moderate.
- Leutgeb et al. 2007 (Science): small changes in environment shape altered DG granule-cell activity, and larger changes recruited new CA3 populations but not new DG populations. Status: UNVERIFIED (only a secondary summary was read; no direct page). Search summary quote: "new cell populations are recruited in CA3 but not in the dentate gyrus" for larger changes.
- Cell-identity caveat: tetrodes can record granule cells and mossy cells, so some DG recordings have uncertain cell type (GoodSmith et al. 2019, found via search, UNVERIFIED).
- Knierim 2016 review (https://cenl.ucsd.edu/Jclub/Knierim-2016.pdf, search summary only, UNVERIFIED): DG may pattern-separate automatically, while CA3 can do either, depending on the situation.

P3, one-shot write, evidence strong at the behaviour level (single-trial episodic memory, one-trial place-field formation). I did not fetch a primary source in this pass. Status: UNVERIFIED here. Angle files on BTSP cover the cellular evidence.

P4, human CMR-like temporal contiguity, evidence strong in human free recall (behavioural). Source for the link to transformers is in section 3. Direct hippocampal recording evidence for the asymmetric contiguity effect was not fetched. UNVERIFIED.

## 3. AI evidence

### P1: attention is a modern Hopfield update

- Ramsauer et al. 2020, https://arxiv.org/abs/2008.02217, SUPPORTED. Quotes: "The new update rule is equivalent to the attention mechanism used in transformers." "retrieves the pattern with one update, and has exponentially small retrieval errors". "can store exponentially (with the dimension of the associative space) many patterns". The paper also names three stable-state types: averaging over all stored patterns, partial averages over subsets, and single-pattern states. The reported gains are on multiple-instance learning, immune repertoire classification, small UCI tasks and two drug-design datasets (paraphrase). These are small benchmarks. No language-model scale gain is claimed.
- Krotov and Hopfield 2016, https://arxiv.org/abs/1606.01164, SUPPORTED: the model "stores and reliably retrieves many more patterns than the number of neurons in the network". The abstract names "rectified polynomials of higher degrees" as the activation. The fetch did not return the exact capacity exponent. INFERENCE only for the polynomial-versus-exponential form.
- Statement of the formal equivalence is a property of the equation. It is not a measured gain. Verdict is about whether the memory view helps, below.

### P2: SDM and attention

- Bricken and Pehlevan 2021, https://arxiv.org/abs/2111.05498, SUPPORTED. Paraphrase from fetch: attention is closely related to SDM under certain data conditions, and "We confirm that these conditions are satisfied in pre-trained GPT2 Transformer models." Caveats quoted from the ar5iv text: "The primary approximation is the link between SDM and Attention"; "there is only an approximate relationship between SDM and the full Transformer architecture"; GPT-2 beta values "are lower bounds on the true" values. The paper maps SDM to the cerebellum ("maps strikingly well onto the cerebellum"), not the hippocampus. The fetched text did not discuss a hippocampus mapping.
- Consequence (INFERENCE): the SDM link says attention resembles a read from a sparse, high-dimensional store. It does not show that trained transformers have a pattern-separation write path or that sparsity is used.
- Nearest direct test of sparse coding and capacity in dense modern Hopfield: none found. A search for "sparse modern Hopfield with correlated inputs" returned no direct study. Classical result (from a 2025 review via search, UNVERIFIED primary): sparse coding raises capacity from about N/(2 log N) to about (N/log N)^2 (Meunier et al. 1991, Elliott 2022). Amari 1989 argues sparse codes need an activity-control mechanism (search summary).
- Kernelized Hopfield capacity bound: https://arxiv.org/abs/2410.23126 (search summary, claims an upper bound matching the exponential lower bound). UNVERIFIED.

### Transformers and hippocampal formation

- Whittington, Warren and Behrens 2022 (ICLR), https://arxiv.org/abs/2112.04035, SUPPORTED. Quotes: transformers "replicate the precisely tuned spatial representations of the hippocampal formation" (place cells and grid cells, per the fetch). "the TEM memory retrieval process behaves like transformer self-attention". "the TEM memory network is analogous to a Hopfield network". The position encodings are "recurrently generated". The paper says TEM retrieval is "exactly like a transformer but without the softmax scaling the dot-products". Limitations quoted: "we do not use environments with sensory correlations"; "we only used a single iteration of the transformer block"; "While we have not examined this experimentally" (non-softmax place-like codes). The fetch did not give the environment size.
- What this does and does not show (INFERENCE): the spatial result came from recurrent position encoding, not from the memory step. TEM-t learns faster than TEM in their test but was not compared against a large language model on any task where hippocampus is implicated. The mapping to CA3 is not claimed in the text read. The model has no pattern-separation stage and uses uncorrelated sensory inputs, so P2 is untested there.

### P4: induction heads, in-context learning, episodic memory

- Olsson et al. 2022, https://arxiv.org/abs/2209.11895, SUPPORTED. Induction heads complete [A][B] ... [A] -> [B]. They "may be the main mechanism" of in-context learning in large models (paraphrase). Evidence is "preliminary and indirect"; quote: "For small attention-only models, we present strong, causal evidence." For larger models with MLPs the evidence is correlational. Induction heads form at the same point as a sudden jump in in-context learning in training.
- Ji-An, Benna, Mattar et al. (NeurIPS 2024), https://arxiv.org/abs/2405.14992, SUPPORTED. Quotes: induction heads are "behaviorally, functionally, and mechanistically similar to the contextual maintenance and retrieval (CMR) model". "CMR-like heads often emerge in the intermediate and late layers" of pretrained LLMs. "The ablation of CMR-like heads suggests their causal role in in-context learning." The fetched page did not mention the asymmetric contiguity effect by name.
- Verdict note (INFERENCE): the induction-head result is a case where a hippocampus-linked principle (temporally contiguous recall) emerges by itself under next-token training. It was not engineered from hippocampal data. That makes it the strongest "already scales" case, with the CMR link a similarity of behaviour and mechanism, not a test of the hippocampus.

### P3: retrieval and memorizing models (explicit external key-value store)

- kNN-LM, Khandelwal et al. 2020, https://arxiv.org/abs/1911.00172, SUPPORTED: "achieves a new state-of-the-art perplexity of 15.79 - a 2.9 point improvement with no additional training" on Wikitext-103. Domain adaptation works "by simply varying the nearest neighbor datastore, again without further training". Cost (search summary of RETRO text, UNVERIFIED): kNN-LM stores 1024 floats per token, 15 TB for 4 billion tokens.
- Memorizing Transformers, Wu et al. 2022, https://arxiv.org/abs/2203.08913, SUPPORTED: kNN lookup over a non-differentiable memory of key-value pairs; "performance steadily improves when we increase the size of memory up to 262K tokens". Benchmarks: C4, arXiv math, PG-19, GitHub, Isabelle. The model uses functions and theorems defined only at test time. The fetch gave no perplexity numbers or model size. Whether the gain shrinks at larger base-model size is not stated in what I read.
- RETRO, Borgeaud et al. 2021, https://arxiv.org/abs/2112.04426, SUPPORTED: performance comparable to GPT-3 and Jurassic-1 on the Pile "despite using 25x fewer parameters", with a 2 trillion token database. Frozen BERT retriever, chunked cross-attention.
- Wang et al. 2023 (RETRO reproduction), https://arxiv.org/abs/2304.06762, SUPPORTED: up to 9.5B parameters and a 330B-token database. Quote: RETRO "largely outperforms GPT on knowledge-intensive tasks, but is on par with GPT on other tasks". So the gain is task-specific: it vanishes outside knowledge-intensive tasks. RETRO++ gives +8.6 exact match on Natural Questions. Scale beyond 9.5B was not tested.
- Chiang et al. 2023, https://arxiv.org/abs/2311.09615, SUPPORTED: kNN retrieval "consistently improves performance" for GPT-2 and Mistral 7B. The authors rule out the softmax-bottleneck explanation. The reason for the gain stays unexplained.
- Liu et al. 2023 "Lost in the middle", https://arxiv.org/abs/2307.03172, SUPPORTED: performance "significantly degrades when models must access relevant information in the middle of long contexts", including models built for long context. This is a negative result for relying on in-context attention as the memory.

## 4. Verdict per principle

- P1 content-addressable key-value binding: scales. It is the core of every transformer and of retrieval models. The equivalence to modern Hopfield is exact (Ramsauer). The gain is the transformer itself, so no controlled "with versus without" baseline exists. Caveat: long-context retrieval is position-biased (Liu 2023).
- P3 fast external write plus kNN read: scales with caveats. Gains hold up to the sizes tested (kNN-LM at 2.9 perplexity points on Wikitext-103; RETRO at 25x fewer parameters). Gains are task-specific (Wang 2023) and storage-heavy (kNN-LM 15 TB at 4B tokens).
- P4 induction heads and temporal contiguity: scales (emerges unprompted in large LLMs). Causal evidence is strong in small attention-only models and correlational or ablation-based in larger ones.
- P2 sparse write path and pattern separation: untested at scale. No transformer or retrieval system in this set implements a DG-like decorrelating write stage. SDM link exists only as an approximation (Bricken and Pehlevan).
- Capacity: Hopfield capacity is exponential in dimension in theory (Ramsauer). Measured capacity of trained transformer memories under correlated inputs was not found. Untested.

## 5. Direct answer to the question

Fast content-addressable binding of key-value pairs is the principle that already scales. The scaled systems use dense, learned, or off-the-shelf embedding keys.

Three things are missing at scale:
1. Sparsity and pattern separation. No scaled system decorrelates keys before storage. In retrieval systems the keys are whatever the encoder gives. Correlated keys are exactly where Hopfield retrieval fails (metastable averaging states, Ramsauer).
2. Capacity under correlated inputs. Theory gives exponential capacity for well-separated patterns. Real text embeddings are highly correlated. The loss of capacity is not measured in the work I read.
3. One-shot write into the weights or a bounded store. All scaled P3 systems append to an unbounded datastore and pay linear storage. The hippocampus has a bounded store with consolidation. That bounded-store property is not tested in the work read.

## 6. Open and simplest experiment

Question: does a DG-style sparse expansion in front of an external key-value memory raise retrieval accuracy at fixed memory size when keys are correlated?
- System: kNN-LM or Memorizing Transformer on a small GPT-2-size base (124M parameters), frozen.
- Manipulation: pass the keys through a fixed random expansion (for example 768 to 16384 dimensions, top-k 1 to 5 percent active) before the datastore lookup. Compare to raw keys, and to a learned linear projection of equal dimension (the control for dimension alone).
- Baseline: unmodified kNN-LM, same datastore, same k, same interpolation weight chosen on a held-out split.
- Metric: Wikitext-103 perplexity versus datastore size (1M, 10M, 100M tokens), and retrieval top-1 accuracy of the true next-token key under injected near-duplicate contexts.
- Falsifier: no perplexity difference between sparse expansion and the dimension-matched dense control at any datastore size.
- Rough compute: datastore build of about 100M tokens at 124M parameters is on the order of hours on one GPU. Memory peak for 100M keys at 768 floats is about 300 GB in float32, so use product quantisation or cap at 10M tokens (about 30 GB float32, 15 GB float16). Run on cpu-angad or a GPU host, not the Mac.
- Validate first (CLAUDE.md 5.3): run the expansion on synthetic correlated keys where capacity is known, and confirm it recovers the gain where correlation is high and shows none where keys are orthogonal.

## 7. Ranking: (strength of hippocampal evidence) x (evidence it scales)

1. P1 content-addressable binding (hippocampus: moderate, CA3 NMDA and completion data; AI: strong). 
2. P4 temporal-contiguity sequence retrieval (hippocampus: strong at behaviour level, weak at cellular level in what I read; AI: strong, emergent).
3. P3 fast external write and read (hippocampus: strong for one-shot memory behaviour, primary source not fetched; AI: moderate, task-specific gains).
4. P2 sparse pattern separation (hippocampus: moderate, DG data with cell-identity caveats; AI: untested). Highest-value open test.

## Source access gaps

- Leutgeb 2007 and Nakazawa 2002 primary pages were not opened. Only search summaries were read.
- Whittington PDF and Bricken PDF exceeded the fetch size limit. ar5iv HTML was read instead, and the Bricken fetch covered only the first 100,000 of 207,282 characters.
- No numbers for Memorizing Transformers perplexity or Ramsauer capacity were returned. Do not cite any.
