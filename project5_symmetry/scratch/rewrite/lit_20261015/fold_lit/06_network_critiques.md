# Critiques of task-trained networks as explanations of brain representations (navigation focus)

Date of search: 2026-10-15. Method: WebSearch and WebFetch. Quotes below were extracted by WebFetch from the cited page. Where a PDF was unreadable (binary), that is stated and the item is UNVERIFIED. No quote here was checked against the PDF bytes.

## Ledger

### SUPPORTED (quote and URL read in this session)

S1. Schaeffer, Khona & Fiete 2022 (NeurIPS), central claim.
URL: https://icml.cc/virtual/2022/19912 (abstract text, venue listing)
Quote: "We show, through the case-study of grid cells in the entorhinal-hippocampal circuit, that one often gets neither."
Quote: "Using large-scale hyperparameter sweeps and hypothesis-driven experimentation, we demonstrate that the results of such models"
Quote: "may reveal more about particular and non-fundamental implementation choices than fundamental truths about neural circuits"
Quote: "or the loss function(s) they might optimize."
Quote: "substantial amounts of inductive bias, an informal No Free Lunch theorem for Neuroscience."
Quote: "then consider the claims of deep learning models of grid cells and rigorously examine their results under varied conditions."
Quote: "In conclusion, caution and consideration, together with biological knowledge, are warranted"
Quote: "in building and interpreting deep learning models in Neuroscience."
Note: the PDF at papers.neurips.cc returned binary and was not read. The abstract is from the ICML listing. The NeurIPS full text is unread.

S2. Schaeffer et al. 2023 (NeurIPS), critique of supervised position-based RNN models.
URL: https://ar5iv.labs.arxiv.org/html/2311.02316 (Section 4.4 and Section 6.2)
Quote (Sec. 1): "these models require highly specific, hand-engineered and non-biological readout representations to produce grid cells"
Quote (Sec. 4.4): "the learned representations are set by the researcher, not by the task or fundamental constraints"
Quote (Sec. 4.4): "this approach bypasses the central question of how agents learn how to track their own spatial position"
Quote (Sec. 4.4): "previous supervised path-integrating recurrent neural networks either do not learn multiple grid modules or have them inserted via implementation choices"
Quote (Sec. 4.4): "supervised networks fare poorly once the spatial trajectories extend outside the training arena box"
Quote (Sec. 6.2): "exhibited poor generalization when networks were evaluated in arenas larger than their training arenas"
Note: the paper does not claim prior work is hyperparameter-sensitive. That is an inference from S1 and is tagged INFERENCE below.

S3. Nayebi et al. 2021 (NeurIPS), grid-cell metric and classification threshold.
URL: https://www.biorxiv.org/content/10.1101/2021.10.30.466617v1.full (bioRxiv full text; the NeurIPS version is the same paper by title)
Quote (Sec. 3): "'grid cell' typically defined as having a grid score of greater than 0.3"
Quote (Appendix A.4): "was defined as the mean correlation at 60° and 120° minus the mean correlation at 30°, 90°, and 150°."
Quote (Sec. 3): "weaker in that it only assesses cells on one component of their profile (i.e. 'grid-ness' or 'border-ness')."
Quote (Sec. 4, knockout): "At low thresholds (when counting many relatively heterogeneous cells as 'grid' or 'border' cells)," the two architectures give divergent predictions.
Note: the quotes come from the authors' own text in the bioRxiv v1 HTML, read through WebFetch. The NeurIPS PDF was not read.

S4. Sorscher et al. 2019 (NeurIPS), theory of grid-cell emergence.
URL: https://proceedings.neurips.cc/paper/2019/hash/6e7d5d259be7bf56ed79029c4e621f44-Abstract.html
Quote: "a nonnegativity constraint on firing rates induces a symmetry-breaking mechanism"
Quote: "Normative models specify a neural architecture, a learning rule, and a navigational task"
Quote: "shows that symmetries in the representation of space correctly predict the structure of learned firing fields"
Note: the abstract does not discuss robustness across hyperparameters. The "robustness" wording in the request is not supported by this abstract.

S5. Cueva & Wei 2018 (ICLR), setup and what emerges.
URL: https://arxiv.org/abs/1803.07770
Quote: "we trained recurrent neural networks (RNNs) to perform navigation tasks in 2D arenas based on velocity inputs."
Quote: "grid-like spatial response patterns emerge in trained networks"
Quote: "units that exhibit other spatial correlates, including border cells and band-like cells"
Note: the abstract does not state whether position is a supervised target.

S6. Bowers et al. 2022 (Behavioral and Brain Sciences), deep-net model-brain critique.
URL: https://www.cambridge.org/core/product/identifier/S0140525X22002813/type/journal_article (abstract, read via WebFetch)
Quote: "More problematically, we show that DNNs account for almost no results from psychological research."
Quote: "theorists need to build models that explain the results of experiments that manipulate independent variables"
Note: the word "observational" does not appear in the abstract as read. The observational-benchmark point comes from a repository version (search snippet, see U3).

### UNVERIFIED (claim stated in the research request or search snippets, primary text not read)

U1. Cueva & Wei 2018 and Banino 2018: whether position is supervised, and how the readout is defined. The Banino Caltech PDF returned binary, and the supplementary PDF also returned binary. Cueva abstract does not state supervision. Action: read the Methods of both.

U2. Sorscher et al. 2019 robustness across hyperparameters. The abstract does not say this. Action: read the full text.

U3. Bowers et al. 2022 observational-benchmark argument. Only a search snippet of an Academia.edu or repository version was read. The published text was not read.

U4. Schaeffer et al. 2022 full text (NeurIPS PDF). The PDF returned binary. The NeurIPS OpenReview link (https://openreview.net/forum?id=syU-XvinTI1) was not fetched.

U5. Whether Schaeffer et al. 2022 or 2023 criticize "post-hoc metrics" directly. Not found in the text read.

### INFERENCE (reasoning from the SUPPORTED items above; not stated by any source as a criticism of the draft)

I1. Position-supervised readouts are a named critique (S2). The draft's predictive RNN takes the movement as input and predicts the next observation. It has no supervised position target. So the draft avoids the specific critique in S2, as long as the draft does not add a supervised position readout. Check the draft's readout code.

I2. Hyperparameter dependence is a named critique (S1). S1 says the critique needs sweeps and "varied conditions." The draft's GRU, LSTM, and transformer checks cover architecture variation. They do not cover a hyperparameter sweep, as far as the request describes. A strong result would show the fold holds across a sweep of hidden size, learning rate, and noise.

I3. Post-hoc metrics: S3 shows that grid classification is threshold-dependent (grid score > 0.3) and that conclusions change at low thresholds. The draft's X/G fold classification needs a threshold sweep with a reported negative control. The draft has no critique-specific evidence for this item from this search.

I4. Theory explaining when the effect appears (requested recommendation): S4 is a theory paper, and S1 asks for "biological knowledge" and "caution." The draft's impossibility bound is a theory result. It is the strongest item under this criterion, but no source in this search says a bound counts as theory-that-explains. That is an inference.

I5. Alternative models: S1 calls for "rigorously examin[ing] results under varied conditions." The draft's comparison against GRU, LSTM, and transformer variants is a comparison among trained networks. It is not a comparison against a non-trained or analytic alternative. Whether that counts as a missing alternative model is an inference.

## Sources read
- https://icml.cc/virtual/2022/19912
- https://ar5iv.labs.arxiv.org/html/2311.02316
- https://www.biorxiv.org/content/10.1101/2021.10.30.466617v1.full
- https://proceedings.neurips.cc/paper/2019/hash/6e7d5d259be7bf56ed79029c4e621f44-Abstract.html
- https://arxiv.org/abs/1803.07770
- https://www.cambridge.org/core/product/identifier/S0140525X22002813/type/journal_article
- https://github.com/FieteLab/NeurIPS-2022-No-Free-Lunch (README only; links to OpenReview)

## Failed reads
- papers.neurips.cc Schaeffer 2022 PDF (binary)
- nature.com/articles/nature11649 (login redirect; wrong DOI in any case)
- its.caltech.edu Banino-2018.pdf (exceeds size limit)
- its.caltech.edu Banino-2018-supp.pdf (binary)
- europepmc.org (403)
- arxiv.org/abs/2209.11200 (wrong paper)
