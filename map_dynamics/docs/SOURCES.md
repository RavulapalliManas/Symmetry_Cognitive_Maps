# Sources and evidence provenance

Access date for web sources: 15 October 2026. Source-derived descriptions are distinguished from proposed designs in the research specification. No source below establishes the proposed new hypotheses. No scientific simulation or repository test was executed while preparing this package.

## [M] User-supplied manuscript

Manas Venkata Sai Ravulapalli. *Predictive learning folds spatial maps along symmetries*. Manuscript dated 6 October 2026. User upload: `main(20261015-105045).pdf`, 21 pages.

Relevant locations: model and training on pp. 14–16; exact indistinguishability and decoder caveats on pp. 15–16; transient room retention on pp. 5–9 and 19–20; Figure 5 on p. 9; population geometry in Figure 4 on p. 7; frozen-readout tasks on pp. 8–9 and 17–18; acknowledged biological limits on p. 13; rendering/graded-cue details on p. 19; source availability on p. 21.

These are results reported by the manuscript, not independently replicated in this package. The manuscript's parameters must be reconciled with source revision and checkpoint metadata during migration.

## [R] Public project repository

`RavulapalliManas/Symmetry_Cognitive_Maps`, public README and top-level listing. The older `Thesis_work` path redirected there when inspected. No source revision was pinned and no test suite was run in this inspection.

```text
https://github.com/RavulapalliManas/Symmetry_Cognitive_Maps
```

## [L] Navigation/context remapping comparator

Isabel I. C. Low, Lisa M. Giocomo, and Alex H. Williams. *Remapping in a recurrent neural network model of navigation and context inference*. eLife 12:RP86943 (2023), article identifier 86943.

Used for the established precedent of navigation/context-inference RNNs and aligned spatial maps. The proposed learning, active-sensing, and scaling experiments are not attributed to this study. Publisher pages intermittently returned a browser challenge; bibliographic and scope information was available in indexed primary content and the authors' repository description.

```text
https://elifesciences.org/articles/86943
https://pmc.ncbi.nlm.nih.gov/articles/PMC10328512/
https://github.com/ahwillia/rnn_remapping_paper
```

## [C] Behaviour–representation co-development comparator

Ian Cone and Claudia Clopath. *Latent representations in hippocampal network model co-evolve with behavioral exploration of task structure*. Nature Communications 15, 687 (2024). DOI: 10.1038/s41467-024-44871-6.

Used for the prior example of a plateau-based representation-learning model coupled to an agent's task learning. Their modelling assumptions and original task must be retained in any faithful reproduction; a changed implementation or environment is an adaptation.

```text
https://www.nature.com/articles/s41467-024-44871-6
```

## [B] Population abstraction analysis

Silvia Bernardi and colleagues. *The Geometry of Abstraction in the Hippocampus and Prefrontal Cortex*. Cell 183(4), 954–967.e21 (2020). DOI: 10.1016/j.cell.2020.09.031.

Used for the operational distinction between decoding and generalization of a decoding rule across conditions. The proposed spatial and developmental analysis design is an extension, not a result from this paper.

```text
https://pmc.ncbi.nlm.nih.gov/articles/PMC8451959/
```

## [PPO] Task-learning algorithm reference

John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. *Proximal Policy Optimization Algorithms*. arXiv:1707.06347 (2017).

PPO is a proposed engineering choice for the task-learning component. The sequence handling, burn-in, loss routing, and legacy-model integration described in this package are implementation requirements to develop and validate; they are not claimed as directly supplied by this paper.

```text
https://arxiv.org/abs/1707.06347
```

## [N1] Journal scope

Nature Neuroscience, *Aims & Scope*. The journal includes computational modelling and prioritizes fundamental insight into nervous-system function. This establishes scope, not likely acceptance of any specific study.

```text
https://www.nature.com/neuro/aims
```

## [N2] Code, data, and reporting requirements

Nature Neuroscience, *Reporting standards and availability of data, materials, code and protocols*. Used for availability statements, reviewer access to central custom code, and reproducible release planning. Consult the policy again at submission; the package does not reproduce the full policy.

```text
https://www.nature.com/neuro/editorial-policies/reporting-standards
```

## Checkpoint follow-up literature, 18 October 2026

The owner requests ten independent Luna searches alongside frozen-checkpoint analysis.
The searches cover the topics below. The root agent checks primary sources before integrating claims.
These sources motivate diagnostics. They do not identify the cause of the present learning failures.
The original experiment protocol and its scores remain unchanged.

| Search topic | Source and inspected location | Supported use and boundary |
|---|---|---|
| Temporal credit assignment | Pascanu, Mikolov, and Bengio (2013), *On the difficulty of training recurrent neural networks*. [Primary PDF](https://proceedings.mlr.press/v28/pascanu13.pdf), sections 2–3. | Products of recurrent Jacobians can attenuate or amplify delayed gradients. This theory does not establish which process causes failure in this cell. |
| Memory training | Haviv, Rivkind, and Barak (2019), *Understanding and Controlling Memory in Recurrent Neural Networks*. [Proceedings and PDF](https://proceedings.mlr.press/v97/haviv19a.html), abstract and PDF sections 4–5. | Training history can produce solutions with different delay extrapolation. A successful checkpoint does not establish reliable learning across initializations. |
| Decoding and behavioral use | Yang et al. (2021), *Revealing nonlinear neural decoding by analyzing choices*. [Primary article](https://www.nature.com/articles/s41467-021-26793-9), abstract and encoding/decoding analysis. | A linear decoder does not exhaust possible information. The paper does not establish an unmeasured nonlinear context code here. |
| Query-dependent memory format | Piwek, Stokes, and Summerfield (2023), *A recurrent neural network model of prefrontal brain activity during a working memory task*. [Primary article](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1011555), abstract and Results, cued and uncued geometry. | A retrocue can reorganize representations while uncued information remains decodable. Compare matched states before and after the query without presuming erasure. |
| Spatial decoder robustness | [scikit-learn Ridge documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html), solver parameter; engineering documentation, not a neuroscience experiment. | The SVD solver supports a numerical sensitivity check. Preserve the original estimator, fit preprocessing on fitting data, and select alternatives on validation data. |
| Cross-context generalization | Bernardi et al. (2020), source [B] above; [author-hosted primary PDF](https://www.matrig.net/publications/articles/bernardi2020.pdf), Introduction and definition of cross-condition generalization. | Held-out-condition generalization differs from decoding new trials from known conditions. The present conditional coordinate assay is not identical to their categorical measure. |
| Predictive spatial representations | Stachenfeld, Botvinick, and Gershman (2017), *The hippocampus as a predictive map*. [Author-hosted primary PDF](https://gershmanlab.com/pubs/Stachenfeld17.pdf), successor-representation definition and policy dependence. | The target is discounted future state occupancy. Short-horizon RGB prediction is a different objective. |
| Joint objectives | Trinh, Dai, Luong, and Le (2018), *Learning Longer-term Dependencies in RNNs with Auxiliary Losses*. [Proceedings](https://proceedings.mlr.press/v80/trinh18a.html), abstract. Yu et al. (2020), *Gradient Surgery for Multi-Task Learning*. [Primary PDF](https://proceedings.neurips.cc/paper_files/paper/2020/file/3fe78a8acf5fda99de95303940a2420c-Paper.pdf), sections 2.2–2.3. | Auxiliary objectives can change optimization. Gradient conflict is a testable candidate, not an explanation established by different endpoint scores. |
| Active information collection | Pathak, Agrawal, Efros, and Darrell (2017), *Curiosity-driven Exploration by Self-supervised Prediction*. [Proceedings](https://proceedings.mlr.press/v70/pathak17a.html), abstract. | Exploration and prediction are distinct measurements. Its action-relevant feature objective is not the current raw-pixel objective or a direct measure of information gain. |
| Experience and transfer | Farooq and Dragoi (2024), *Experience of Euclidean geometry sculpts the development and dynamics of rodent hippocampal sequential cell assemblies*. [Primary full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC11438871/), abstract and Discussion. | Later experience reverses many effects of sphere rearing. History dependence does not establish irreversible development or a critical period. |

### Evidence excerpts and verification boundary

The following short excerpts anchor the uses above. No external numerical result is imported into the project findings.

- Pascanu, section 2.1: “a product of t − k Jacobian matrices”. This anchors the delayed-gradient calculation.
- Haviv, abstract: “differences in their ability to extrapolate for longer delays”. This anchors the training-versus-generalization distinction.
- Piwek, abstract: “rotated into a common subspace”. Results, “Representation of uncued items”, supplies the retained-information qualification.
- Bernardi, Introduction: “CCGP is distinct from the type of generalization normally referred to”. This anchors the held-out-condition distinction.
- Stachenfeld, successor-representation definition: “expected discounted future occupancy”. This anchors the distinction from pixel prediction.
- Trinh, abstract: “beneficial effects of the auxiliary loss on optimization and regularization”. This is a precedent, not a diagnosis here.
- Pathak, abstract: “a visual feature space learned by a self-supervised inverse dynamics model”. This preserves the difference from raw-pixel prediction.
- Farooq, abstract: “largely reversed these effects”. This excludes an inference of irreversible development.

The independent verification also corrects two returned citations before integration.
*Reactivation of Latent Working Memories with Transcranial Magnetic Stimulation* is Rose et al. (2016), *Science*, DOI 10.1126/science.aah7011.
It is not Wolff et al. in *Current Biology*.
*Dynamic hidden states underlying working-memory-guided behavior* is Wolff, Jochim, Akyurek, and Stokes (2017), DOI 10.1038/nn.4546.
It is not Wimber et al.
Their perturbation methods do not establish hidden synaptic memory in the present fixed-weight RNN.
The [Rose author manuscript](https://orbi.uliege.be/bitstream/2268/238844/1/nihms838742.pdf) and [Wolff publisher record](https://www.nature.com/articles/nn.4546) supply the corrections.

The precise preserved-position-readout claim for Low et al. remains limited by publisher access challenges in this search.
The existing source [L] retains that access boundary; no stronger replication claim is added.
Several returned sources were available as abstracts or indexed text only.
Those sources cannot support uninspected methods or quantitative claims.

### Predictive movement implementation sources

The movement experiment uses [SciPy sparse full bipartite matching](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csgraph.min_weight_full_bipartite_matching.html).
The matching pairs each source state with one legal destination and uses every destination once.
This supplies bijective movement maps without a custom assignment solver.
The descriptive geometry analysis uses [SciPy pairwise distances](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.pdist.html).
These are engineering references, not evidence for a neuroscience mechanism.
AWS documents [G5/A10G and G6/L4 GPU families](https://docs.aws.amazon.com/dlami/latest/devguide/gpu.html).
The deployment follows [EC2 user-data documentation](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/user-data.html) and the established independent termination pattern.

### Internal-state branch

Keramati and Gutkin (2014), *Homeostatic reinforcement learning for integrating reward collection and physiological stability*, eLife, DOI 10.7554/eLife.04811.
The [primary publisher abstract](https://elifesciences.org/articles/04811) describes a normative account of motivated behavior modulated by internal states.
Its inspected abstract includes “outcomes fulfilling physiological needs”.
The publisher full-text opening returned a challenge, so detailed derivations remain unverified in this follow-up.
This reference preserves the internal-needs branch; it does not turn the current energy-variable manipulation into a physiological model.

## Expanded predictive study planning, 18 October 2026

These primary sources inform the proposed expansion in the maintained design record.
No external effect size, biological measurement, or performance number is imported into the project's findings.
The experiment descriptions are proposals, not claims that the cited papers execute our comparisons.

- Recanatesi et al. (2021), *Predictive learning as a network mechanism for extracting low-dimensional latent space representations*.
  [Primary article](https://www.nature.com/articles/s41467-021-21696-1), abstract and Introduction, spatial-exploration question.
  Inspected excerpt: “whether and when network mechanisms for sensory prediction coincide with those for extracting the underlying latent variables”.
  Use: sensory prediction and latent spatial organization already have a computational precedent.
  Boundary: neither a new pixel-prediction result nor a changed activity geometry alone establishes a new mechanism here.
- Stachenfeld, Botvinick, and Gershman (2017), *The hippocampus as a predictive map*; also indexed above.
  [Author-hosted primary PDF](https://gershmanlab.com/pubs/Stachenfeld17.pdf), SR definition, policy dependence, and predictive-scale discussion.
  Inspected excerpt: “future locations depend on its policy”.
  Use: separate movement statistics, connectivity, and predictive scale in the proposed comparisons.
  Boundary: discounted state occupancy differs from our finite-horizon sensory target; this is conceptual positioning, not a replication claim.
- Bengio, Louradour, Collobert, and Weston (2009), *Curriculum Learning*.
  [Primary paper copy](https://cognitivemedium.com/assets/rmnist/Bengio2009.pdf), Introduction and section 3, sequence of training criteria.
  Inspected excerpt: “a reweighting of the training distribution”.
  Use: compare experience schedules against a common target distribution instead of calling fixed-distribution specialization a curriculum benefit.
  Boundary: P6 uses matched intact blocks and common adaptation; its proposed outcomes remain unmeasured.
  Access: the author-hosted link returned an internal retrieval error on this opening; the paper copy above was readable.

## Multisensory forecast diagnosis, 18 October 2026

These references support analysis methods. They do not establish the cause of the campaign's forecast failure.
The campaign's saved arrays and exact world tables provide its empirical evidence.

- Cosma Shalizi, *Predictions and Decision Theory*, CMU course notes, section “Regression, for example”.
  [Inspected primary notes](https://www.stat.cmu.edu/~cshalizi/sml/21/lectures/02/lecture-02.html), lines 90–94.
  Inspected excerpt: “the conditional mean function”.
  Use: probability-weighted next observations minimize expected squared error under the supplied full state.
  Boundary: our full-state reference receives privileged analyst information; it is not an accessible-history agent or a fitted decoder.
- scikit-learn, *Validation curves: plotting scores to evaluate models*.
  [Inspected official documentation](https://scikit-learn.org/stable/modules/learning_curve.html), training and validation comparison.
  Use: interpret decreasing training error alongside increasing held-out error as an overfitting pattern.
  Boundary: the pattern does not identify a unique mechanism or authorize test-based checkpoint selection.
- NumPy, *numpy.load*.
  [Inspected official documentation](https://numpy.org/doc/stable/reference/generated/numpy.load.html), NPZ loading and `allow_pickle`.
  Use: reuse the established bounded NPZ reader with `allow_pickle=False`.
  Boundary: loading an archive does not verify the scientific content of its arrays.

### Geometry and landmark implementation, 18 October 2026

[MiniGrid custom-environment tutorial](https://minigrid.farama.org/content/create_env_tutorial/), inspected sections “Generate the grid-world” and “Create Separating Walls”.
Inspected API excerpt: “we override the function `_gen_grid`”.
Use: construct explicit grids with `Grid`, `Wall`, and traversable `Floor` objects; reuse the pinned pixel wrapper for actual local views.
Boundary: this is an engineering API source. It does not establish predictive-map learning or biological generalization.
The geometry previews and focused checks establish environment behavior, not scientific learning results.

### Cue relocation implementation, 18 October 2026

The [MiniGrid tutorial](https://minigrid.farama.org/content/create_env_tutorial/) and
[pinned Floor implementation](https://github.com/Farama-Foundation/Minigrid/blob/v3.1.0/minigrid/core/world_object.py)
support reusing traversable floor landmarks. The implementation must still verify identical physical transitions after relocation.
This API evidence does not establish map learning or exposure matching.
The [EC2 RunInstances API](https://docs.aws.amazon.com/AWSEC2/latest/APIReference/API_RunInstances.html) and
[EventBridge CreateSchedule API](https://docs.aws.amazon.com/scheduler/latest/APIReference/API_CreateSchedule.html)
support the existing one-instance allocation and independent termination pattern.
The fresh allocation uses a separate cap and archive; closed studies remain immutable.

## Environment transfer, size and development literature, 18 October 2026

A second-model verifier opened each source below. Reads were limited to about the first 100,000 characters of each page, and quotes passed through a summarizing fetch tool. Recheck a quote against the page before it enters a manuscript.

| Source | Verified content | Read |
|---|---|---|
| [Levenstein et al. 2024, v2](https://www.biorxiv.org/content/10.1101/2024.04.28.591528v2.full) | "An 18×18 L-shaped room"; a 7×7 tile visual field (Figure 2 caption); Figure S5 shows U-shaped, circular and T-shaped rooms; future work names multiple continuously learned environments. The exact sentence is not recovered. | 100k of 226k characters |
| [Wang, Morris, Derdikman, Chaudhari, Balasubramanian 2026](https://arxiv.org/abs/2605.21356) | Recurrent network of 2,048 Dale's-law units "trained to predict the next sensory observation from masked previous sensory observations and egocentric motion"; place-cell counts rise before grid-cell counts over training; some runs are sequential (open field, then hairpin; wall removal). No formal remapping analysis found. | Main text and appendix S.1 to S.8 |
| [Pettersen et al. 2025, eLife RP99302](https://pmc.ncbi.nlm.nih.gov/articles/PMC12303569/) | Trained on a mixed set of geometries; "learns global, rate, and geometric remapping" with fixed weights after training; no grid-like units; field enlargement in large arenas is described qualitatively only. | 100k of 166k |
| [Low, Giocomo, Williams 2023, eLife](https://pmc.ncbi.nlm.nih.gov/articles/PMC10328512/) | Context changes are cued pulses at random times within sequences; results for final trained models only. | 100k of 153k |
| [Kappel & Cheng 2025, Front Comput Neurosci](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2024.1462110/full) | Deep RL agent trained in A then B; "Signs of global remapping were found in all layers"; analysis at phase boundaries. | 100k of 119k |
| [Fenton et al. 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC2695947/) | 68 cm cylinder against a 150 × 140 cm chamber: fields 30% larger; 3.4 against 1.3 fields per cell; fields cover 7% against 27% of the floor. | 100k of 124k |
| [Park, Dvorak, Fenton 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3137630/) | 76 cm cylinder against a 1.8 × 1.4 m box; 60.7% (34/56) of active CA1 cells had one field in the cylinder; multiple fields in the box. | Full text |
| [Tanni, de Cothi, Barry 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9616721/) | Four real arenas, each double the previous area, largest 8.75 m²; fields near walls small and numerous; field size grows with distance from the wall; more fields per cell in larger arenas. The visual-change sentence is paraphrased only. | 100k of 130k |
| [Harland et al. 2021](https://www.biorxiv.org/content/10.1101/2021.02.15.431172v1.full) | Megaspace 5.3 × 3.5 m; 82% of cells had 2 to 5 subfields. | 100k of 174k |
| [Cressant, Muller, Poucet 1997](https://pmc.ncbi.nlm.nih.gov/articles/PMC6573492/) | Central objects did not control angular field position; peripheral objects gave "virtually ideal control". | 100k of 110k |
| [Muller & Kubie 1987](https://pmc.ncbi.nlm.nih.gov/articles/PMC6568940/) | Cue-card rotation rotated fields equally; card width did not change field size or shape. | Abstract only |
| [Muessig et al. 2016, Cereb Cortex](https://academic.oup.com/cercor/article/26/8/3627/2367688) | From postnatal day 16, place cells "generate new representations upon exposure to a novel context". | 100k of 136k |
| [Bjerknes et al. 2018, PNAS](https://pmc.ncbi.nlm.nih.gov/articles/PMC5816199/) | Place cells at about 2.5 weeks; regular grid firing only after weaning, in week 4. | Full text |
| [Rosenberg et al. 2021, eLife](https://pmc.ncbi.nlm.nih.gov/articles/PMC8294850/) | Binary-tree maze with 63 branch points; "A maze of tunnels is in fact a natural environment for a burrowing rodent." | 100k of 173k |
| [Grijseels et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8291744/) | Methods identify "vastly different numbers of place cells"; information method: shifts of at least 5 s, 500 shuffles, top 5%; the peak method uses the top 1%. | 100k of 181k |

Open data for cross-checking: a search snippet describes the Tanni et al. 2022 [UCL record](https://rdr.ucl.ac.uk/articles/dataset/Supporting_data_for_State_transitions_in_the_statistically_stable_place_cell_population_are_determined_by_rate_of_perceptual_change/18128891) as CA1 units from 5 rats in 4 sizes, NWB, CC BY 4.0. The page returned HTTP 403, so it is unverified. No open dataset was found for remapping between shapes or for juvenile development.

### Torus, learning-rule and full-text additions, 18 October 2026

| Source | Verified content | Read |
|---|---|---|
| [Levenstein et al. 2024, v2](https://www.biorxiv.org/content/10.1101/2024.04.28.591528v2.full) | Verbatim: "Future work could explore how sequential prediction behaves in networks with structured initializations and/or training on multiple continuously learned environments." BPTT with RMSProp; next-step networks give spatial tuning without an attractor manifold, masked and rollout networks give a manifold; "no network learned to predict well without developing spatially tuned cells" over 250 hyperparameter settings; no persistent homology; "remap" absent. | Full text searched, 95,866 characters |
| [Wang et al. 2026](https://arxiv.org/html/2605.21356) | Truncated BPTT (10-step window), 1,024 sensory-driven and 1,024 recurrent-driven softplus units, Dale's law (removal: 58 to 3 grid cells), homeostatic synaptic scaling (without it, "switching to a new room can produce infinite losses"); sequential phases assessed visually, no remapping statistic; place and grid classification without a shuffle null; no field-size against arena-size analysis; no topology analysis. S.10 and the main text disagree on phase lengths. | Full text, 76,933 characters |
| [Pettersen et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12303569/) | Six environments interleaved at random per trajectory; remapping measured only with frozen weights; field enlargement qualitative only; no analysis across training; no learning-rule comparison. | Full text, 125,929 characters |
| [Guardamagna et al. 2026, bioRxiv preprint](https://www.biorxiv.org/content/10.64898/2026.03.10.710908v1) | Toroidal manifolds in rat MEC by P10, before eye opening; described as "preconfigured" and "later anchored to the external world through experience-dependent plasticity"; landmark alignment about P15 to P16. No genetic test; the word "genetic" does not appear. Not peer reviewed. | About 100k of 213k characters |
| [Gardner et al. 2021 preprint of the 2022 Nature paper](https://www.biorxiv.org/content/10.1101/2021.02.25.432776v1.full) | Grid modules on a torus; preserved across open field and wagon wheel; present in REM and slow-wave sleep, one module excepted; axes at about 60 degrees. | About 100k of 301k characters |
| [George et al. 2023, eLife](https://pmc.ncbi.nlm.nih.gov/articles/PMC10019887/) | STDP with theta phase precession learns successor-like fields; "Without theta phase precession, STDP fails to learn a successor representation reflecting the current policy"; R² to TD 0.87 (loop) against 0.63 without precession. | About 100k of 294k characters |

Torus-constraint consequences in the design record are derivations, not sourced findings. The torus literature list from that search (Burak & Fiete 2009 excepted, verified earlier) came from memory and is unverified.

### Grid-torus phenomena for the anchoring decomposition, 18 October 2026

| Source | Verified content | Read |
|---|---|---|
| [Fyhn et al. 2007](https://doi.org/10.1038/nature05601) | "global remapping is always accompanied by a coordinate shift in the firing vertices of the grid cells"; co-localized grid fields "move and rotate in concert". Spacing preservation not in the abstract. | Abstract |
| [Barry et al. 2007](https://doi.org/10.1038/nn1905) | Grid scales "vary parametrically with changes to a familiar environment's size and shape". Decline with experience not verified. | Abstract |
| [Stensola et al. 2015](https://doi.org/10.1038/nature14151) | Grid axes offset from walls, "invariably accompanied by an elliptic distortion"; near-absence of rotation in novel environments. | Abstract |
| [Krupic et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4576734) | Hexagonal symmetry "permanently broken" in trapezoids. | Summarized page |
| [Derdikman et al. 2009](https://doi.org/10.1038/nn.2396) | In the hairpin maze "the grid representation was fragmented into repeating submaps". | Abstract |
| [Yoon et al. 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3797513) | "The relationships between cell pairs are conserved despite extensive deformations of single-neuron responses." | About 100k of 109k characters |
| [Carpenter et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4425461) | With prolonged experience, grid firing "formed a single, continuous representation that spanned both compartments". | Summary |
| [Duvelle et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7988036) | "CA1 place cells provide a spatial map that does not explicitly include connectivity". | About 100k of 153k characters |
| [Stensola et al. 2012](https://doi.org/10.1038/nature11649) | Successive module spacing ratios "fluctuated around a constant value of 1.42 (s.d. = 0.02". | Main-text passage |
| [Fiete, Burak, Brookings 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC6670990) | Range for unambiguous position "vastly greater than the approximately 1-10 m periods of individual lattices". | Abstract |

### Torus detection and decoding methods, 18 October 2026

| Source | Verified content | Read |
|---|---|---|
| [Gardner et al. 2021 preprint](https://www.biorxiv.org/content/10.1101/2021.02.25.432776v1.full) and [code](https://github.com/erikher/GridCellTorus) | z-scored activity "projected to its 6 first principal components"; fuzzy downsampling to 1,200 points (notebook `n_points = 1200`, cosine metric); Ripser with Z47; null by rolling each cell's rate "a random length", 1,000 times, maximum shuffled lifetime per dimension, called a heuristic; torus = "four bars of substantial length"; decoding at birth + 0.99 of the second H1 bar's lifetime. | 300k of 301k characters; notebook parameter cell |
| [de Silva, Morozov, Vejdemo-Johansson 2011](https://ar5iv.labs.arxiv.org/html/0905.4887) | Integer lift of the F_p cocycle; least-squares smoothing with LSQR; coordinate f mod 1. | Full text |
| [Rybakken, Baas, Dunn 2019](https://arxiv.org/pdf/1711.07205) | PCA to 6; Ripser over F47; scale a + 0.9(b - a) gave a better parametrisation. | Methods, appendices C and D |
| [Scoccola, Gakhar, Perea 2023](https://ar5iv.labs.arxiv.org/html/2212.07201) | Circle maps from independent classes can be correlated; lattice reduction decorrelates toroidal coordinates (DREiMac `ToroidalCoords`). | Full text |
| [Schøyen et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10589895/) | Trained attractor RNN: 6 PCs, Ripser p = 47; torus identified visually; no shuffle criterion found. | 100k of 126k |
