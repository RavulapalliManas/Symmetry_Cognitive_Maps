# Levenstein et al. (2024): sequential predictive learning and hippocampal replay

Scope: what the source establishes, and whether it states anything like the draft's fold (X/G) or over-fold claims.
Method: raw HTML of bioRxiv v1 and v2 downloaded with curl and stripped to text. Quotes below were copied from those files. Sentences were located by regex scan of the full text. Figures and supplementary images were not inspected. The WebFetch summaries were used only to locate passages and were not used as quote sources.

Local raw copies (not for distribution):
- /tmp/fold_lit/raw/levenstein_v1.html, levenstein_v1.txt (posted April 29, 2024)
- /tmp/fold_lit/raw/levenstein_v2.html, levenstein_v2.txt (posted June 04, 2024)
- /tmp/fold_lit/raw/arxiv_html.html, arxiv_2602.txt (Casco-Rodriguez et al., arXiv 2602.18401)
- /tmp/fold_lit/raw/gh_repro.html (GitHub reproduction README)

Sources:
- S1: https://www.biorxiv.org/content/10.1101/2024.04.28.591528v1.full (v1)
- S2: https://www.biorxiv.org/content/10.1101/2024.04.28.591528v2.full (v2, "Added supplemental figures. Some text modifications.")
- S3: https://arxiv.org/html/2602.18401 (Casco-Rodriguez, Krishna, Baraniuk, 2026)
- S4: https://github.com/sebilee/predictive-learning-spatial-representations
- S5: https://www.nature.com/articles/s41467-026-76686-y (Bennett, de Cothi, et al., Nature Communications, published 31 August 2026)

Publication status: no peer-reviewed journal version was found. Searches returned only the bioRxiv DOI 10.1101/2024.04.28.591528. The Peyrache lab publications page lists it as a bioRxiv research article. S5 cites it as "BioRxiv Prepr. Serv. Biol. 2024-04 (2024)". Not verified: a journal-version search of publisher sites was not exhaustive.

## SUPPORTED (quote read in raw text)

### Main claims (abstract, identical in S1 and S2)

1. Spatial tuning is not a cognitive map. S1 abstract: "spatially tuned cells, which robustly emerge from all forms of predictive learning, do not guarantee the presence of a cognitive map with the ability to generate replay."
2. Replay needs recurrence, head direction, and multi-step prediction. S1 abstract: "Offline simulations only emerged in networks that used recurrent connections and head-direction information to predict multi-step observation sequences, which promoted the formation of a continuous attractor reflecting the geometry of the environment."
3. Offline activity is wake-like and steerable. S1 abstract: "These offline trajectories were able to show wake-like statistics, autonomously replay recently experienced locations, and could be directed by a virtual head direction signal."
4. Cyclical (rollout) prediction gives theta-like sweeps and faster learning. S1 abstract: "networks trained to make cyclical predictions of future observation sequences were able to rapidly learn a cognitive map and produced sweeping representations of future positions reminiscent of hippocampal theta sweeps."
5. Interpretive claim. S1 abstract: "suggest that hippocampal theta sequences reflect a circuit that implements a data-efficient algorithm for sequential predictive learning."

### Experiments, with the main-text sentence that carries each result

- Arena A, discrete gridworld (S1 Methods, "Environment"): "An 18x18 L-shaped room ( Figure 1A ) was generated using walls and colored floor tiles". Agent view: "At each location the agent received a 7×7 color image corresponding to the egocentric view of the floor immediately in front of it".
- Arena B, continuous RatInABox (S1 Methods): "a 1x1m room of the same L-shaped form with three distinct classes of objects".
- Geometry control (S2 only, Figure S5 legend): "Spatial tuning of recurrent units in gridworld environments with different geometries A: A U-shaped environment." Panels B and C are "for a circular environment" and "for a T-shaped environment". Quantitative results of these panels were not read (figure not inspected).
- Geometry robustness (S2 main text): "the emergence of spatially tuned cells did not rely on the geometry of the environment ( Figure S5 )". This is a claim about spatial tuning, not about map topology.
- Ambiguity, the setting the authors chose on purpose (S1 main): "Critically, the inputs to this network were both spatially ambiguous and redundant". S1 continues: "multiple locations in the environment had the same sensory input, and the same position could have different sensory input depending on the agent's head direction."
- Next-step prediction gives tuned cells but no attractor (S1 main): "We observed that the sRSA scores for the predictive RNNs were significantly lower than those for the CANNs" (sRSA is the spatial representational similarity metric).
- Multi-step masked prediction and the k-sweep (S1 main, Figure 3e): "Interestingly, the attractor only formed in networks trained to predict at least two time-steps of masked observations". S2 wording: "an attractive manifold (low SW Dist) only emerged in networks trained to predict at least two time-steps of masked observations". The k-sweep groups are given in the legend: "k=0 (autoencoder), k=1 (single-step), and k=2-6 (sequential)". The per-k values are in the figure, not the text.
- Head-direction input in the action signal (S1 main): "This behavior was only seen in the sequential predictive networks trained with head direction information". The head-direction input was necessary for the attractor map (S1 main): "to learn the attractor map, the network had to be provided with the future speed and head direction".
- Ambiguity and head direction (S2 main): "increasing the degree of visual ambiguity in the environment reduced the spatial representation in next step, single step, and action identity encoded networks, but not in sequential net with speed+HD action encoding ( Figure S14 )".
- Aliasing environment (S2 Figure S14 legend): "Spatial representation and neural manifold in a gridworld environment with a high degree of redundancy (aliasing)." Its detail: "In this environment, the visual field is reduced to a 5×5 grid in front of the agent, and many more positions have identical observation due to the identical floor cues and unmarked floor locations."
- Rollout learning and theta-like sweep (S1 main, Figure 5): "the position represented by the network would “sweep” from immediately behind the current agent’s current position to a few steps ahead of it". "This cyclical representation was strikingly similar to hippocampal theta sweeps". Rollout is described as: "the RNN predicts multi-step sequences of future observations every timestep before it receives the next time-step’s sensory inputs".
- Data efficiency (S1 main): "a map is only learned after about 2000 trials of 500 steps each" (masked/next-step). "The reason for this improvement is that the network was more data efficient - it was able to form a continuous attractor map with fewer trials of shorter sequence duration".
- Replay mechanisms (S1 main): "While adaptation alone was sufficient to produce replay trajectories in our model, a virtual head direction input was necessary to output associated sensory information at the replayed positions, and was able to influence the direction of replay trajectories."
- Head-direction claim (S1 Discussion): "Together, these results predict that head direction is not necessary for forming place cells, but that is instrumental in the formation of a cognitive map". The same discussion: "our results suggest that a head direction signal is critical to learn a cognitive map from viewpoint-dependent observations." This is labelled a prediction: "This critical role of the head direction system is an experimental prediction that could be tested in future work."

### Limitations and future work, as the authors state them (S1 Discussion)

- "There are a number of limitations in this work that should be considered."
- "First, we trained our networks from a random initial state, which is not an accurate reflection of learning in the hippocampus."
- "Future work could explore how sequential prediction behaves in networks with structured initializations and/or training on multiple continuously learned environments."
- "Second, while we were inspired by theta dynamics for the sequential learning algorithm, we did not concern ourselves here with the biological realism of the synaptic plasticity mechanism."
- "Another limitation is that, unlike our model, the hippocampus does not receive direct visual inputs, but instead receives signals via the entorhinal cortex that are processed by multiple cortical structures."
- "it will be important to examine sequential predictive learning in deeper hierarchical circuits in follow-up research."
- On biological plausibility, a hedged claim: "However, the rollout-based predictive network can potentially be implemented by biologically-plausible plasticity mechanisms."

### Version history (S2)

- "Posted June 04, 2024." (S2 page, raw HTML: "Posted&nbsp;June 04, 2024.") v1: "Posted&nbsp;April 29, 2024." (S1 raw HTML).
- Footnote in S2: "Added supplemental figures. Some text modifications."
- S2 adds a Figure S14 aliasing environment, the U/circular/T geometry panels in Figure S5, and the text paragraph on visual ambiguity. S2 cites Figure S20 in its text; the highest supplementary figure number read in S1 was S9.

### Follow-up and reproduction

- S3 (arXiv 2602.18401, submitted 20 Feb 2026, preprint): "A more principled model of hippocampal function with emergent replay is sequential predictive learning". It also says: "Subsequent empirical work ( Levenstein et al., 2024 ) introduced new mechanisms to induce exploration in replay through negative feedback, i.e., neural adaptation."
- S3 critique of the theory, not of the results: "However, existing theory on sequential predictive learning cannot account for these mechanisms." And: "Overall, while sequential predictive learning is a promising model of hippocampal function and replay, its recent empirical advances have outpaced its theoretical foundations."
- S3 also says: "sequential predictive learning models do not currently account for the temporal compression of replay sequences relative to awake sequences of activity".
- S4 (GitHub, independent reproduction): "A simplified reproduction of the spatial representation results from the first stage of Prof. Levenstein's paper". Its scope is the spatial-tuning stage only, not the replay or attractor stage. Its README is in the raw page HTML. The repository date was not read.
- S5 (Nature Communications, 31 Aug 2026, "Subicular spatial codes arise from predictive mapping"): S5 cites Levenstein et al. in its reference list. The in-text sentence that uses it was not located, so no claim about how S5 uses it is made.

## UNVERIFIED (could not open or read the source)

- The WebFetch summaries were used only to locate passages. Every quote in this file was checked against the raw text. The geometries of Figure 3h in v1 are not named in the v1 text. They are named only in v2 Figure S5.
- The arena results in Figure S5 (U, circular, T): the figure was not inspected, so their quantitative results are unknown.
- The Figure S14 aliasing result, beyond the text sentence quoted above: figure not inspected.
- The per-k values behind the k=2-6 grouping in Figure 3e and Figure S15: not inspected.
- The Sainsbury Wellcome piece (https://www.sainsburywellcome.org/qa/replaying-past-predicting-future-new-model-hippocampus) and the COSYNE 2025 poster on theta sweeps: not read.
- The S5 in-text use of Levenstein et al.: not located.
- Full reference list of S1 and S2: not read.
- A journal-version search was not exhaustive (publisher sites, PubMed, and Google Scholar were not queried).

## INFERENCE (my reasoning from the SUPPORTED text above)

- I1. The paper does not state or test a symmetry-quotient account of the map. Regex search of the full text of both versions for "symmetr", "compartment", "fold", "quotient", "periodic", "rotation", "reflect", "identical", and "aliasing" found no symmetry, quotient, or folding claim. The "reflect" hits are descriptive (for example, "reflecting the geometry of the environment"), not group-theoretic.
- I2. The paper contains no experiment on a symmetric arena (for example, a square or a regular polygon with identical compartments) in which the learned map is compared against the quotient. The U, circular, and T geometries in S2 Figure S5 are tested only for whether spatial tuning appears, per the S2 Results sentence quoted above.
- I3. The closest overlap is S2's ambiguity result plus Figure S14. The authors show that a sequential head-direction network keeps a spatial representation under visual aliasing, while next-step and single-step networks lose it. That supports "head direction plus multi-step prediction resists aliasing". It does not test whether the map folds onto a symmetry quotient, and it does not measure field repetition across identical compartments.
- I4. The head-direction result (S1 Discussion) matches the draft's central mechanism in spirit: an input that breaks symmetry is needed for the map to be unambiguous. The authors frame it as a role in cognitive-map formation and replay, not as symmetry breaking, and they name it an experimental prediction.
- I5. The k sweep in Figure 3e is the paper's sweep over prediction horizon that is reported in the text. Its text reports two regimes: no attractor at k=1, and an attractor at k of 2 or more. It does not report over-folding or any map that fails to be unambiguous at large k.
- I6. Nothing in the paper, or in the S3 critique, addresses over-folding under approximate symmetry. Both are silent on that question.

## (a) Open questions the source names

1. Structured initializations and training on multiple environments (S1 Discussion, quoted above). The authors say the map is learned from random initial states, which they call "not an accurate reflection of learning in the hippocampus" (S1 Discussion).
2. Deeper hierarchical circuits: "it will be important to examine sequential predictive learning in deeper hierarchical circuits in follow-up research" (S1 Discussion).
3. Head-direction necessity as an experimental prediction: "This critical role of the head direction system is an experimental prediction that could be tested in future work." (S1 Discussion).
4. Biological plasticity: "we did not concern ourselves here with the biological realism of the synaptic plasticity mechanism" (S1 Discussion).
5. Direct visual input versus entorhinal input (S1 Discussion).
6. Temporal compression of replay and the adaptation mechanism are not addressed by the authors. S3 raises both, so they are listed here as open in S3, not as stated by Levenstein.

## (b) Overlap with the draft paper's claims

Draft claims, as stated in the brief: (i) the same pRNN in symmetric arenas learns a map that represents space only up to the symmetries the self-motion or head-direction input cannot break (X/G); (ii) under approximate symmetry the network over-folds.

- Overlap with (i), partial: the paper shows the learned map depends on head-direction input in the action signal, which bears on whether the map can break ambiguity. See INFERENCE I3 and I4. The paper does not state the quotient or the symmetry condition.
- Overlap with (i), none: no symmetric arena. The geometry control (S2 Figure S5, U/circular/T) tests tuning only (S2 Results, quoted above).
- Overlap with (ii): none. No over-folding is described. The closest material is the aliasing environment (S2 Figure S14, "many more positions have identical observation"), which the authors use to show a head-direction network stays spatial, not to show over-folding.
- Overlap with the k-sweep: S1 and S2 give a k sweep (k=0, k=1, k=2-6), with attractor formation only at k of 2 or more. The draft can cite this as prior work on prediction horizon, but the paper reports no k-dependent folding, and the per-k values are not in the text.
- Priority wording: the paper's abstract claim that spatial tuning does not guarantee a map is the closest published statement to the draft's motivation. The draft should not claim that its distinction between a tuned cell and a map is new without citing S1.
- Terms: the paper does not use "fold" or "quotient". The draft should cite the source and state precisely what is new (for example, the symmetry-group measurement), per the terminology rule.
