# Stachenfeld and the successor representation (SR): evidence on identical compartments and symmetry

Scope: Stachenfeld et al. 2017, the SR-hippocampus empirical tests, and critiques. Searched 2026-10-15.
Reading limits: the Stachenfeld 2017 text was read for the first 100,000 of 170,707 characters. The de Cothi 2022 and Keck 2025 texts were read for the first 100,000 characters only. The Duvelle 2021 PDF was read for pages 1 to 3 only, which cover the summary, introduction, and first results.

## SUPPORTED (exact quote read in the fetched text)

S1. Stachenfeld, Botvinick, Gershman. The hippocampus as a predictive map. bioRxiv v4 (the preprint of Nat Neurosci nn.4650). URL: https://www.biorxiv.org/content/10.1101/097170v4.full
- Section "Hippocampal encoding of the successor representation": "Since states on opposite sides of a barrier cannot occur nearby in time, SR place fields will tend to be active on only one side of a barrier."
- Section "Hippocampal encoding of the successor representation": "On the 1D track, the SR place fields skew opposite the direction of travel."
- Section "Dimensionality reduction of the predictive map by entorhinal grid cells": "Combining this idea with the SR hypothesis, we argue that grid fields reflect a low-dimensional eigendecomposition of the SR."
- Section "Dimensionality reduction of the predictive map by entorhinal grid cells": "SR eigenvector fields tend to align with the arms of the maze, and frequently repeat across alternating arms"
- Section "Dimensionality reduction of the predictive map by entorhinal grid cells": "one point of departure between empirically observed grid cell data and SR eigenvector account"
- Section "Results (reward-dependent place fields)": "Thus, the SR is still an incomplete account of reward-dependent place fields."
- Section "Discussion": "The SR cannot replace the full functionality of model-based sweeps."
- Section "The successor representation": the SR "can be incrementally updated using a form of the temporal difference learning algorithm"
- Relevance: the paper's own account of compartments is topological. Barriers split fields. The text does not discuss identical compartments or repeated geometry. The text does not explicitly discuss perceptual aliasing (checked on the read portion).

S2. Duvelle et al. 2021. Hippocampal place cells encode global location but not connectivity in a complex space. Current Biology 31:1221-1233. DOI 10.1016/j.cub.2021.01.005. URL (PDF read): https://discovery.ucl.ac.uk/id/eprint/10122401/1/1-s2.0-S0960982221000385-main.pdf
- Summary: "We examined whether the dorsal CA1 place cells of rats encode environmental connectivity in four geometrically identical boxes arranged in a square."
- Summary: "Place cells coded location in a global reference frame, with a different map for each box and minimal repetitive fields despite the repetitive geometry."
- Summary: "Although rats demonstrated knowledge of environmental connectivity, their place cells did not respond to connectivity changes, nor did they represent doorways differently from other locations."
- Summary: "These results suggest that CA1 place cells provide a spatial map that does not explicitly include connectivity."
- Highlights: "Place cells can uniquely map identical connected compartments."
- Introduction: "Another recent proposal suggests that place cells form a predictive map or "successor representation" of environments."
- Relevance: the study names the SR as a competing proposal and tests place fields in identical connected boxes. The measured result is minimal repetition of fields across identical boxes.

S3. de Cothi et al. 2022. Predictive maps in rats and humans for spatial navigation. Current Biology 32:3676-3689. DOI 10.1016/j.cub.2022.06.090. URL (text read): https://pmc.ncbi.nlm.nih.gov/articles/PMC9616735/
- Summary: "Both species showed the greatest similarity to RL agents utilizing a "successor representation,""
- Discussion: "the behavior of both species is best captured by an RL agent that creates a predictive map"
- Discussion: "Although the MB-RL agent performed best and was closest overall to the human performance,"
- Discussion: "the patterns of choices made by the MB-RL fail to capture aspects of choice and trajectory patterns"
- Discussion: "These factors may underlie the generally poorer fit of the models to rats than humans."
- Discussion: "humans were also found to show some trajectory patterns similar to MB-RL agents in early trials."
- Note: the Summary says the SR agent is the best fit for both species. The Discussion says the MB-RL agent fits humans best overall. Both statements are in the text. This is a discrepancy to check against the full text, which I did not read past 100,000 characters.

S4. Keck, Barry, Doeller, Jost. Impact of symmetry in local learning rules on predictive neural representations and generalization in spatial navigation. PLOS Computational Biology 21(6), 2025. URL (text read): https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12184951/ (the journal DOI 10.1371/journal.pcbi.1013056 comes from the IDEAS listing, which I did not open).
- Section 2.2: "we obtain a learning rule that is invariant under a reversal of time"
- Section 2.4: "Under a symmetric regime, the transition probabilities forward and backward in time are averaged over"
- Section 2.6: "the symmetric learning rule outperforms the classical one on average"
- Section 2.6 (directed graph): "the classical learning rule leads to better generalization"
- Section 2.6: "the symmetric agent seems to be more sensitive to the choice of hyperparameters"
- Discussion: "Our model naturally is a broad oversimplification of matters and lacks biological realism."
- Discussion: "further experimental data would be needed to corroborate these findings."
- Relevance: "symmetry" here means time-reversal symmetry of the learning rule. It does not mean spatial symmetry of the layout. The text does not discuss repeated or identical states (checked on the read portion).

## UNVERIFIED (seen in search snippets only, no quote read)

U1. Vertes and Sahani 2019, NeurIPS, "A neurally plausible model learns successor representations in partially observable environments". URL: https://papers.neurips.cc/paper_files/paper/2019/hash/dea184826614d3f4c608731389ed0c74-Abstract.html. Snippet says the task-relevant states "have to be inferred from noisy sensory input." Partial observability is the formal framing closest to aliasing. Quote not read.

U2. George, de Cothi, Stachenfeld, Barry. eLife 2023. Snippet says the paper reproduces "backward expansion on a 1D track and elongation near walls in 2D." Quote not read. URL not opened.

U3. Bennett, de Cothi, Barry and colleagues, 2024 preprint on the subiculum under a predictive-map account. Snippet only. URL not opened.

U4. Reward-revaluation critique of the SR (snippet from web3.arxiv.org/pdf/1906.07663): the SR "representation depends on the policy used during learning." Quote not read. Source identity not confirmed.

U5. No 2024 to 2026 review by Stachenfeld on the SR or predictive maps was found in my searches. The DeepMind research blog for the 2017 paper exists (https://deepmind.google/blog/the-hippocampus-as-a-predictive-map/). Later Stachenfeld work on compositional or structured world models was not searched.

## INFERENCE (my reasoning from S1 to S4, not tested)

I1. Tabular SR indexed by observation identity merges identical compartments. If two boxes give the same observations and the state label is the observation, the SR rows for the two boxes are identical. S1 supports the topological point: fields follow temporal contiguity. Nothing in S1 treats two identical compartments as distinct states.

I2. S2 is the closest measured counter-case. Rat CA1 did not produce repeated fields across four identical boxes. Under I1, an observation-only SR would predict repetition. This comparison depends on whether the rats had distal cues that break the symmetry. I did not verify the cue conditions in S2 beyond the pages read. Cue conditions must be checked before the comparison is used.

I3. The SR literature's route to aliasing is partial observability (U1), where the state is a belief over latent states. Under that route, an input that cannot break the symmetry leaves the belief over identical compartments unresolved. That is a prediction, and it matches the draft's claim that a map folds onto X/G when self-motion cannot break the symmetry. I found no SR paper that tests this prediction.

I4. The draft's claim is not addressed by any SR result I found. The closest results are S1 (barriers) and S2 (identical boxes). Neither tests a predictive RNN folding onto a quotient.

## Searches with no result

- Perceptual aliasing or symmetric layouts in SR hippocampus papers: two searches, no direct hit. The search output says "I didn't find sources on state aliasing." Only the S1 read check and the Keck text check bear on this. Both checks are partial.
- Sentence-level reading of the full Stachenfeld 2017 text, the full de Cothi text, and the full Keck text: not done.
