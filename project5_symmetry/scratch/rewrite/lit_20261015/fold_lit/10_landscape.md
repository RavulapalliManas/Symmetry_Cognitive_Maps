# Literature landscape: predictive RNNs, hippocampal/entorhinal models, symmetry and folding (2024-2026)

Date of search: 2026-10-15. Tools: WebSearch and WebFetch only. Semantic Scholar API returned HTTP 429 (rate limit), so no citing-paper list was obtained. Google Scholar was not accessible.

Evidence convention: a quote is "as returned by WebFetch", a small model's extraction from the page. Quotes were not checked character by character against the page source. Metadata marked SUPPORTED was seen in a fetched or search-result page.

## SUPPORTED

### Seed paper
- Levenstein, Efremov, Henha Eyono, Peyrache, Richards. "Sequential predictive learning is a unifying theory for hippocampal representation and replay." bioRxiv 2024.04.28.591528 (April 2024). URL: https://www.biorxiv.org/content/10.1101/2024.04.28.591528.full.pdf
  - Quote (as returned by WebSearch): "spatially tuned cells, which robustly emerge from all forms of predictive learning, do not guarantee the presence of a cognitive map with the ability to generate replay."
  - Quote (as returned by WebSearch): "Offline simulations only emerged in networks that used recurrent connections and head-direction information."
  - Journal publication: not found in search results.

### Close predictive-RNN work, and its venue
- Abrate, Muessig, Bassett, Tan, Cacucci, Wills, Barry. "From Movement to Cognitive Maps: Recurrent Neural Networks Reveal How Locomotor Development Shapes Hippocampal Spatial Coding." bioRxiv 10.64898/2025.12.30.696864 (preprint); ICLR 2026. URL: https://mlanthology.org/iclr/2026/abrate2026iclr-movement/ (metadata and quote from this page)
  - Quote (as returned by WebFetch): "we train shallow RNNs to predict upcoming visual stimuli from concurrent visual and vestibular inputs"
  - Note: this paper's author list is Abrate et al. (seven authors, UCL). It does not carry the Levenstein author line. See the correction in INFERENCE.
- Keck, Barry, Doeller, Jost. "Impact of symmetry in local learning rules on predictive neural representations and generalization in spatial navigation." PLoS Computational Biology 21(6): e1013056, published 2025-06-23. URL: https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1013056 (metadata and quotes from this page)
  - Quote (as returned by WebFetch): "a symmetric learning rule results in a successor representation under a symmetrized version"
  - Quote (as returned by WebFetch): "using a symmetric learning rule yields representations which afford better generalization"
  - Quote (as returned by WebFetch): "This effect is reversed when the state space is not symmetric anymore."
  - Note: the symmetry here is the symmetry of the learning rule (temporal-order invariance), not a symmetry of the environment. Preprint: bioRxiv 10.1101/2024.05.27.595705.

- Bakermans, Warren, Whittington, Behrens. "Constructing future behavior in the hippocampal formation through composition and replay." Nature Neuroscience, published 2025-03-10. DOI 10.1038/s41593-025-01908-3. URL: https://www.nature.com/articles/s41593-025-01908-3 (metadata as returned by WebSearch; the article page redirected to a login and was not read)
  - Quote (as returned by WebSearch): "if state spaces are built compositionally from reusable primitives, hippocampal responses can be read as compositional memories that bind those primitives together."

### Grid-cell and group-theory work
- Dorrell, Latham, Behrens, Whittington. "Actionable Neural Representations: Grid Cells from Minimal Constraints." arXiv 2209.15563; ICLR 2023 (poster). URL: https://arxiv.org/abs/2209.15563v3 ; poster: https://iclr.cc/virtual/2023/poster/10715
  - Quote (as returned by WebSearch): "They formulate actionable representations using group and representation theory."
  - Quote (as returned by WebSearch): "multiple modules of hexagonal grid cells are the optimal representation of 2D space."
- Gao, Xie, Wei, Zhu, Wu. "On Path Integration of Grid Cells: Group Representation and Isotropic Scaling." NeurIPS 2021 (supplement found). URL: https://papers.neurips.cc/paper_files/paper/2021/file/f076073b2082f8741a9cd07b789c77a0-Supplemental.pdf (title and author list as returned by WebSearch)
  - Note: the author list does not match the "Gao, Xu, Lee" form in the request. The venue is NeurIPS, not Nature Neuroscience, which was not confirmed in any source. Mark that citation as a mismatch to fix.

### Aliasing from symmetric environments (overlaps the fold question)
- Johnson, Ghizawi, Minai. "The Role of Grid Cells in Reducing Spatial Aliasing in Hippocampal Place Representations." arXiv 2608.18569, submitted 2026-08-19. URL: https://arxiv.org/abs/2608.18569 (metadata and quotes from this page)
  - Quote (as returned by WebFetch): "Spatial aliasing occurs when two or more distinct locations produce highly similar place-cell representations."
  - Quote (as returned by WebFetch): "This issue is most pronounced when place representations are constructed solely from boundary vector cell (BVC) inputs."
  - Quote (as returned by WebFetch): "grid cells provide information complementary to boundary-based inputs."
  - Model: analytic grid modules plus BVC-driven place cells. Not a predictive or self-supervised RNN. Result is reported as "a 94--99% reduction in spatial aliasing relative to a BVC-only baseline" across three environments. Listed for IEEE WCCI 2026 (venue as returned by WebFetch).

- Cheng, Overington, Jeffery. "A configural context signal simultaneously but separably drives positioning and orientation of hippocampal place fields." Hippocampus, DOI 10.1002/hipo.23589. URL: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10952416/ (title and DOI as returned by WebSearch; year not checked)
  - Quote (as returned by WebSearch): "no place cells rotated their place fields" (two-box apparatus, rotational symmetry of the boxes). This is experimental data, not a model.

## UNVERIFIED

- Balancing stability and flow in hippocampal networks via inductive bias and learned symmetry breaking. Phil. Trans. R. Soc. B, DOI 10.1098/rstb.2025.0260 (2026). URL: https://doi.org/10.1098/rstb.2025.0260. The content claim below comes from a search summary. The page was not read.
  - Claim (WebSearch summary, not verified): recurrent networks trained on prediction tasks "converge to a mixed-symmetry dynamical regime." Relevant to predictive RNNs and symmetry. Read the paper before citing it.
- Exponential Map Models as an Interpretable Framework for Generating Neural Spatial Representations. bioRxiv 10.1101/2025.09.25.678504 (Sept 2025). URL: https://www.biorxiv.org/content/10.1101/2025.09.25.678504v1.full.pdf. Title only, from PDF metadata. Authors and abstract not read.
- "Three separable roles for context in breaking environmental symmetries for place cells." bioRxiv 10.1101/2023.05.28.542182 (2023 preprint). Listed on a Jeffery figshare profile page. Journal and year not found. Treat as unverified.
- eLife 99302, "Learning place cells and remapping by decoding the cognitive map." URL: https://elifesciences.org/articles/99302. The page failed to load. Search summary says a recurrent network trained on path integration and decoding produces hexagonal place-field centers in open arenas and a split field in elongated arenas. Unverified.
- Levenstein et al. ICLR 2026 follow-up: the search summary said a 2025-12 preprint shares Levenstein's author line. The fetched author list contradicts this (see INFERENCE). Not verified either way.
- REMI, Wang, Morris, Derdikman, Chaudhari, Balasubramanian, arXiv 2507.02064 (July 2025). URL: https://arxiv.org/abs/2507.02064. The search summary says it cites Levenstein et al. 2024. The citation was not checked in the reference list.
- Semantic Scholar citing-paper list for Levenstein 2024: not obtained (HTTP 429). Full set of 2024-2026 citing papers: not enumerated.
- Citation counts, reviews, and reception of the papers above: not measured.

## INFERENCE

- Scoop check: no paper found in this search reports a predictive network that folds symmetric places onto a quotient X/G, or that over-folds under approximate symmetry. Searches on "fold", "quotient", "over-folding", and "symmetry" returned no matching paper. The search was not exhaustive (no citing-paper enumeration), so this stays a negative finding that needs a complete citation sweep.
- Closest overlaps, in order of risk to the draft:
  1. Johnson et al. arXiv 2608.18569. It states the aliasing of symmetric place representations and the fix by grid signals. A reviewer would cite it against any claim that symmetric-place aliasing is new.
  2. Keck et al. PLoS CB 2025. It is a peer-reviewed symmetry result in predictive place representations (learning-rule symmetry). It is distinct from environment symmetry, but it shares the vocabulary.
  3. Phil. Trans. 2026 (unverified content). If the summary holds, it reports symmetry structure in predictive recurrent networks.
  4. Levenstein 2024 itself. It reports that the predictive RNN produces a continuous attractor matching the environment geometry, which is the object the fold claim would extend.
- Correction to an earlier statement in this session: the first search said the ICLR 2026 bioRxiv preprint carries "the same five-author line" as Levenstein 2024. The fetched page lists Abrate et al. (seven authors). The earlier statement is retracted. The Levenstein group does not appear as authors on the ICLR 2026 paper, per the fetched list.
- The request named "Gao et al. 2021" as a group-theoretic grid model. The paper found is Gao et al. NeurIPS 2021. Fix the author list and venue in the draft before citing.
- Strength of results and accepting venues: only the venues listed above were seen. Ranking by strength was not measured (no citation counts, no reviews). Peer-reviewed venues confirmed: PLoS CB 2025 (Keck), Nature Neuroscience 2025 (Bakermans), ICLR 2023 (Dorrell, poster page), NeurIPS 2021 (Gao, supplement). ICLR 2026 (Abrate) is listed as an oral in an iclr.cc URL; the oral status is unverified.

## Gaps to close before a scoop claim

1. Enumerate citing papers of Levenstein 2024 via Semantic Scholar once the rate limit clears, or via Google Scholar "cited by".
2. Read the full text of Abrate et al. ICLR 2026 and the Phil. Trans. 2026 paper for symmetry or folding results.
3. Read Johnson et al. 2608.18569 in full, because it is the closest direct overlap.
4. Search arXiv listings for "place cell" and "symmetry" from 2025-2026 directly, using the arXiv search page.
