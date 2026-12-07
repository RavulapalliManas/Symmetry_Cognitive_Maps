# TEM, CSCG, Raju 2024, Vector-HaSH: handling of perceptual aliasing

Scope: prior-art check for the draft claim that a predictive RNN folds onto the quotient X/G when self-motion cannot break an arena symmetry, and over-folds under approximate symmetry.

Method: full texts were downloaded (PMC for TEM, CSCG, Raju 2024; arXiv for the 2022 review and TEM-t; bioRxiv for Vector-HaSH) and every quote below was matched with grep in the extracted text. Line numbers refer to the extracted text files in /tmp/fold_lit (PMC7707106.txt, PMC8062558.txt, PMC11290523.txt, whit2022.txt, temt.txt, vhash.txt). WebFetch summaries were used only to locate passages; quotes that did not match the full text are listed under Failed verification.

Sources
- TEM: Whittington et al., Cell 2020, DOI 10.1016/j.cell.2020.10.024, https://pmc.ncbi.nlm.nih.gov/articles/PMC7707106
- CSCG: George et al., Nat Commun 2021, DOI 10.1038/s41467-021-22559-5, https://pmc.ncbi.nlm.nih.gov/articles/PMC8062558/
- Raju et al., Sci Adv 2024, DOI 10.1126/sciadv.adm8470, https://pmc.ncbi.nlm.nih.gov/articles/PMC11290523/
- Whittington et al., review, Nat Neurosci DOI 10.1038/s41593-022-01153-y; arXiv version read: https://arxiv.org/abs/2202.01682
- TEM-t: Whittington, Warren, Behrens, ICLR 2022, arXiv:2112.04035, https://arxiv.org/abs/2112.04035
- Vector-HaSH: Chandra, Sharma, Chaudhuri, Fiete, bioRxiv 10.1101/2023.11.28.568960 (preprint read), https://www.biorxiv.org/content/10.1101/2023.11.28.568960v1 ; Nature 2025 DOI 10.1038/s41586-024-08392-y (NOT read)

## SUPPORTED (quote matched in full text)

### TEM (Cell 2020)
- Disambiguation uses path integration plus sensory memory. Quote: "path integration tells you where you are and relational memories tell you what’s there." Source: PMC7707106, intro.
- Quote: "you also need to remember what you have seen and where you saw it." Source: PMC7707106, intro.
- Quote: "TEM predicts that this apparent randomness hides a structural representation that is preserved across environments." Source: PMC7707106 line 1571 (summary).
- Quote: "When representing tasks that have self-repeating structure, it is efficient to organize cognitive maps hierarchically." Source: PMC7707106 line 1643.
- Repeated sensory observations in a lap task: "Each lap is of length 4 as the sensory objects (A, B, C, D) repeat every 4 nodes." Source: PMC7707106 line 1562.
- Lap specificity is kept by structural input: "since (1) its structural input is lap specific and (2) the sensory observations are the same for each lap, the cell will retain its lap specificity." Source: PMC7707106 line 2001.
- Graph generation: "We consider both 4-connected and 6-connected graphs i.e., those with square or hexagonal symmetries." Source: PMC7707106 line 2198. Note: this is a lattice-type statement, not an arena-symmetry test.
- Stated limitations: "The sensory stimuli are chosen randomly, with replacement, at each node." and "It is not a biophysically realistic model." Source: PMC7707106 lines 2169 and 2086.

### TEM-t (ICLR 2022, arXiv:2112.04035)
- Quote: "since sensory observations may be aliased, including g_t^PI can help disambiguate such aliasing." Source: arXiv:2112.04035 PDF, extracted text temt.txt lines 944-945. Glyph loss in extraction: the subscript and superscript are reconstructed.

### CSCG (Nat Commun 2021)
- Aliasing is resolved by clones: "To form these abstract maps, the hippocampus has to learn to separate or merge aliased observations appropriately in different contexts in a manner that enables generalization and efficient planning." Source: PMC8062558 line 1455.
- Clones per observation: "CSCG’s ability to create different clones for different contexts explains the emergence of splitter cells" Source: PMC8062558 line 1485.
- Repeated observation: "a repeated observation is explained as noise in the previous time step" Source: PMC8062558 line 1753.
- Learning and capacity: "In cloned HMMs, the maximum number of clones per state is allocated up front, which enforces a capacity bottleneck." Source: PMC8062558 line 1521.
- Greedy cloning: "cloning relies on a greedy heuristic that results in severe suboptimality" Source: PMC8062558 line 1497.
- Aliased spatial topology: "Remarkably, CSCGs learn the spatial topology even when most of the observations are aliased" Source: PMC8062558 line 1627.
- Identical confound: "The confounding additional patch in the first room remains correctly unmerged, and in the right relative position in the first room, despite looking identical to the overlapping region." Source: PMC8062558 line 1645.
- Global aliasing: "The aliasing is global: instantaneous observations do not identify the room, corridor, or location within a room." Source: PMC8062558 line 1840.
- Remapping by training state: "When the CSCG is fully trained until the EM algorithm converges, the clone activations from the different environments overlap the least, producing an effect similar to global remapping" Source: PMC8062558 line 1810.
- Partial training: "If the CSCGs are partially trained, the clones only partially separate" Source: PMC8062558 line 1811.

### Raju et al. 2024 (Sci Adv)
- Mechanism: "Our model, clone-structured causal graph (CSCG), tackles this problem by learning different latent states (called clones) to represent the same observation in different sequential contexts" Source: PMC11290523 line 1502. The text says "identical sensations can occur at multiple locations or in different sequential contexts" at line 1497.
- Two identical rooms: "Place fields computed in this layout show repetition, i.e., clones are active at the same location in both rooms." Source: PMC11290523 line 1925.
- Persistence without a compass: "With CSCGs, in the absence of an external “compass,” we observe that place field repetition persists in the modified layout, even after the introduction of an asymmetric connection between the two rooms." Source: PMC11290523 line 1929.
- Partial splitting after retraining: "However, when the CSCG was retrained on the different orientation setting with an asymmetric connection between the rooms, it was able to partially split contexts in the two rooms." Source: PMC11290523 line 1930.
- Conflicting figure-legend statement: "However, when we retrained the CSCG in the layout with asymmetric connectivity, we observed that the place field repetition disappeared." Source: PMC11290523 line 1901. This conflicts in wording with line 1930 and must be resolved against the Fig. 4 panels before any citation.
- Cause the authors give: "All of them result from state aliasing due to the difficulty in creating different latent states for temporal contexts that are identical for long number of steps." Source: PMC11290523 line 1921.
- Same cause for field expansion: "Both can be explained by the inability of the model to split very long-term temporal contexts into distinct latent clones with the given amount of training." Source: PMC11290523 lines 1953-1954.
- Remapping mechanism: "Remapping relies on changes in the environment being superposed on a previously learned graph without any new learning." Source: PMC11290523 line 1798 (in the extracted text this sentence reads "Note that remapping relies on changes in the environment being superposed on a previously learned graph without any new learning.").
- Stated gaps: "we did not test the model for remapping in the presence of new objects" Source: PMC11290523 line 2055. "the changes itself were manually made by the experimenter in the current results" Source: PMC11290523 line 1914. "Place fields in animals develop with considerably less experience than the amount required in our experiments" Source: PMC11290523 line 2057.

### Whittington et al. review (arXiv:2202.01682; Nat Neurosci 2022)
- Aliasing defined: "Because the sensory world is aliased - the same observation can occur more than once - states cannot be inferred from sensory appearance alone." Source: whit2022.txt lines 233-234.
- Identical rooms: "Rodents exhibit latent state representations when they traverse two sensorially identical rooms" Source: whit2022.txt lines 132-133. "Initially, an identical grid cell code represents both rooms, though when the animal realises these two rooms are connected by a corridor, a global grid cell code predominates" Source: whit2022.txt lines 133-135.
- Remapping as non-generalisation: "Hippocampal representations, however, do not generalise; neighbouring place fields are not necessarily neighbours in other environments, a phenomenon known as remapping" Source: whit2022.txt lines 376-378.
- Open-question section exists: heading "Open questions" (whit2022.txt line 710); the section covers time and representational drift. Quote: "representational drift is remapping in disguise" (line 753, framed as "possibility, inspired by the reviewed models").

### Vector-HaSH (bioRxiv preprint)
- Remapping by context: "we assumed that a sufficiently distinct context triggers re-initialization (remapping) across grid modules." Source: vhash.txt lines 402-404.
- Grid phase reinitialisation: "A randomly selected set of initial grid phases is assigned to each context" Source: vhash.txt lines 404-405.
- Deferred mechanism: "a mechanistic model for such random initialization will be discussed in future work" Source: vhash.txt line 728.
- Deferred directions: "investigating how the hippocampus and Vector-HaSH deal with conflicts between internal states and external cues" and "exploring the dynamics of fragmentation of space and events into submaps and discrete episodes (e.g. via surprisal102 ) and map mergers" Source: vhash.txt lines 474-477.

## UNVERIFIED (claims with no matching full-text quote, or sources not read)

- Vector-HaSH Nature 2025 final text not read; all Vector-HaSH quotes come from the bioRxiv preprint. Version drift is possible.
- Raju 2024 line 1901 versus line 1930 (see above): which statement the Fig. 4 panels support is not resolved.
- Raju 2024 "Place cell responses are driven by their sequential contexts" (from WebFetch summary, not matched in full text; not used).
- Review open questions beyond the drift section: the review's other open items were not extracted as quotes.

## Failed verification (WebFetch quote not in full text)

- TEM: "moving south→east→north→west will return you to where you started." Not present in PMC7707106. The only "south" hit is a sequence example at line 2216 ("banana, north, tree, east, book, south, door"), which is not a loop-closure statement.
- TEM: "arriving at the same location after different actions causes the same g representation." Not found in full text.
- TEM: "it is only possible to predict correctly if you know that a right→down→left→up means you’re back in the same place." Not found in full text.

Treat these three as unsupported. Do not cite them.

## INFERENCE

1. Symmetry of the arena is not the mechanism these papers use. CSCG and Raju 2024 attribute repetition and expansion to failure to split long identical contexts with the given training (SUPPORTED: PMC11290523 lines 1921, 1953-1954). This is an alternative to the draft's account, in which an unbroken symmetry folds the map. The two accounts make different predictions: training-length dependence versus symmetry dependence. A test that varies training length at fixed symmetry would separate them.
2. Prior-art risk for the draft's empirical picture is high. Raju 2024 already reports repeated place fields in identical rooms, persistence after an asymmetric connection without a compass, and partial splitting after retraining (SUPPORTED: PMC11290523 lines 1925, 1929, 1930). The draft's claim that self-motion without a compass cannot break a symmetry is close to Raju's compass result, but for a CSCG, not a predictive RNN.
3. The formal claim (folding onto X/G, quotient, over-folding under approximate symmetry) does not appear in any of the six texts. Term search (zero hits in each text, except one unrelated "four-fold symmetric grids" hit in the review, line 340): "quotient", "symmetry group", "isometr", "equivarian", "fold" in the sense of a quotient map. This is a search of the texts I read, not a literature search. Its novelty is open until a literature search on group-equivariant and symmetry-quotient cognitive-map models is run.
4. TEM's disambiguation depends on path-integrated g plus sensory conjunction (SUPPORTED: PMC7707106 intro; TEM-t line 944). Under a symmetry that path integration cannot distinguish, TEM relies on sensory and relational memory. Whether TEM folds in that case was not tested in any text read here (grep found no symmetry-test result in PMC7707106).
5. Vector-HaSH's text contains no mention of aliasing or disambiguation (grep for "alias", "disambig" returned zero matches in vhash.txt). Its remapping is a context-triggered reinitialisation of grid phases (SUPPORTED: vhash.txt lines 402-404). It does not address folding under symmetry. Its relevance to the draft is contrastive only.

## Prior art versus candidate novelty

Already in the literature (SUPPORTED, with the sources above):
- Aliased observations are disambiguated by latent states learned from sequence history (CSCG, Raju 2024, review).
- Identical rooms produce repeated place fields when the model cannot split long contexts (Raju 2024).
- Repetition persists without a compass in a CSCG (Raju 2024, line 1929).
- Clone capacity and training length control remapping and repetition (CSCG lines 1521, 1810-1811).
- Path integration plus sensory conjunction disambiguates aliasing in TEM (TEM-t line 944).

Not found in the six texts read (INFERENCE, see item 3):
- The quotient X/G formulation of a map.
- A claim that self-motion cannot break an arena symmetry determines folding.
- An over-folding claim under approximate symmetry, tested against a symmetry-breaking manipulation of self-motion.

Not searched: literature on symmetry-based or group-theoretic accounts of grid and place codes. Run this search before any novelty claim.

## Open problems stated by the sources

- CSCG: capacity fixed up front (line 1521); greedy cloning (line 1497); learned structure is not yet biologically grounded beyond the stated analogy.
- Raju 2024: remapping for new objects not tested (line 2055); changes made by hand (line 1914); training amount is far above animal experience (line 2057).
- TEM: not biophysically realistic (line 2086); sensory stimuli are random with replacement, unlike real sensory correlation (line 2169-2170).
- Review: remapping versus drift is open (line 710 onward).
- Vector-HaSH preprint: mechanism for random grid initialisation deferred (line 728); conflicts between internal state and external cues deferred (line 474).
