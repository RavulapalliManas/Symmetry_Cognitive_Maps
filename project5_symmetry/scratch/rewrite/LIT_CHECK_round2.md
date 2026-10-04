# Literature check, round 2 (2026-10-03)

Method: verified-research in-session fallback; three parallel finders (D, E, F); exact quotes + URLs;
load-bearing quotes spot-checked before use. UNVERIFIED stays its own category.

## D. Is the model's lesion -> learning prediction untested?
Model result (n=8): a test-time head-direction lesion abolishes room-specific value learning in
rotation-related compartments (cross AUC 1.000 -> 0.521) and leaves translation-related ones unchanged.
Question: has anyone measured LEARNING or BEHAVIOUR (not only place fields) after head-direction-system
lesions in parallel vs radial (or rotated) compartments?

## E. Generalize first, discriminate later?
Model result (n=8): in lifted (rotation) networks, value learned in one room spreads partly (0.2-0.3)
to the other room early in training and falls to ~0 by ~100-200 episodes. Question: do animals (behaviour
or hippocampal/entorhinal codes) generalize between similar contexts early and discriminate later?

## F. Physics of learning and generalization (user's direction)
Question: which established frameworks predict how the geometry of a fixed representation sets the
learning speed and generalization of a downstream readout, and how symmetry/invariance enters?
Candidates to verify: spectral bias and task-model alignment (Canatar, Bordelon & Pehlevan 2021);
geometry of few-shot learning (Sorscher, Ganguli & Sompolinsky 2022); cross-condition generalization /
geometry of abstraction (Bernardi et al. 2020); learning dynamics (Saxe, McClelland & Ganguli 2019);
sample-complexity gains from invariant kernels (Mei, Misiakiewicz & Montanari 2021; Elesedy 2021;
Bietti et al. 2021); successor-representation eigenvectors (Stachenfeld et al. 2017).

## Results
(filled after spot checks)

### E. Generalize first, discriminate later -- MIXED, LEANING ESTABLISHED (finder report; spot checks)
SPOT-CHECKED verbatim (files in /tmp/genlit/):
- Carpenter et al. 2015, Curr Biol, https://pmc.ncbi.nlm.nih.gov/articles/PMC4425461/ (grid cells, two
  identical connected compartments): "During initial exposures to the multicompartment environment, grid
  firing patterns were dominated by local environmental cues, replicating between the two compartments.
  However, with prolonged experience, grid cell firing patterns formed a single, continuous representation
  that spanned both compartments." Time scale: up to 20 sessions, first 5 vs last 5 (finder).
- McHugh et al. 2007, Science (contextual fear, similar chambers): "there was extensive generalization
  between contexts in both genotypes" before discrimination training; "Control mice quickly learned to
  distinguish the chambers" (daily visits, days 6-17).
- Sahay et al. 2011, Nature, https://pmc.ncbi.nlm.nih.gov/articles/PMC3084370/: "both groups show
  comparable and extensive generalization between the two contexts at the beginning of the experiment";
  controls "discriminate between the two contexts by day 9 of testing".
- Wills et al. 2005, Science, https://pmc.ncbi.nlm.nih.gov/articles/PMC2680068/: boxes differing only in
  shape -> "CA1 hippocampal place cells took considerable time (many days or weeks) to differentiate".
Abstract-level only (not spot-checked): Lever et al. 2002 (circle/square maps "gradually and
incrementally diverge"); Bostock et al. 1991 (white -> BLACK card: similar on initial exposures, distinct
later).
Limits: contexts differing in many features remap within one day (Wills 2005); over long retention
intervals WITHOUT retraining, context fear generalizes more (Wiltgen & Silva 2007) -- a different
manipulation. Head-direction cells did not change across compartments in Carpenter 2015 (finder).
=> The model's lifted-network time course (leak 0.2-0.3 early -> ~0 by ~100-200 episodes) parallels a
replicated animal pattern (place cells, grid cells, fear behaviour) for highly similar contexts. Model
episodes are not calibrated to days; claim the ORDER, not the time scale.

### F. Frameworks for the physics of learning and generalization (finder report; spot checks)
SPOT-CHECKED verbatim (files in /tmp/litfind/):
- Canatar, Bordelon & Pehlevan 2021, Nat Commun, https://pmc.ncbi.nlm.nih.gov/articles/PMC8131612/ :
  "modes of the target function corresponding to zero eigenvalues of the kernel act effectively as noise
  on the learning problem"; "Target functions that place most power in the top kernel eigenfunctions can
  be estimated accurately at small sample sizes"; on finite data "Eq. (3) is an uncentered kernel PCA
  problem". Learning curve Eq. 4 (finder transcription; formula not spot-checked).
- Bietti, Venturi & Bruna 2021, NeurIPS, https://arxiv.org/abs/2106.07148 : "improvements in sample
  complexity by a factor equal to the size of the group when using an invariant kernel over the group";
  gains "should come from estimation rather than approximation error".
- Bhandari, Russo & Singal 2018, COLT, https://arxiv.org/abs/1806.02450 (TD, linear features): "the rate
  of convergence degrades if the minimum eigenvalue ω is close to zero."
- Advani & Saxe 2017, https://arxiv.org/abs/1710.03667 : "eigenvalues which are exactly zero ... are
  never learned, and hence contribute a finite error but no overtraining".
- Saxe, McClelland & Ganguli 2019, PNAS: "in a shallow network, the timescale of learning a mode depends
  only weakly on its associated singular value" (whitened-input assumption; limited transfer to our case).
Finder quotes not spot-checked: Sorscher et al. 2022 (few-shot SNR), Bernardi et al. 2020 (CCGP),
Mei et al. 2021 (d^alpha gain; d -> infinity regime, NOT applicable), Elesedy 2021, Tsitsiklis & Van Roy
1997, Stachenfeld et al. 2017.
Most applicable (INFERRED): (1) Canatar/Bordelon learning curves from kernel PCA of frozen states;
(2) TD projected-Bellman fixed point and min eigenvalue for the value results; (3) invariance gain bounded
by |G|, valid only if the folded kernel ~ the group-average of an unfolded kernel (must be measured).

### D. HD lesion -> learning in compartments -- PARTLY TESTED (finder report; spot checks)
SPOT-CHECKED verbatim (/tmp/hdlesion_lit/smith2019.txt):
- Smith, Cheek, Sweet, Dudchenko & Wood 2019, Behav Neurosci 133:602-613, https://doi.org/10.1037/bne0000341
  (accepted MS http://hdl.handle.net/1893/30037): odour-location discrimination "in compartments arranged at
  60o to one another"; "only 7/12 rats in the LMNx group reached criterion at the three-compartment stage
  (p=0.045, Fisher’s exact test) and only 6/12 reached criterion at the four-compartment stage (p=0.019,
  Fisher’s exact test). All rats (9/9) in the Sham group completed the three- and four-compartment stages";
  "rats with LMN lesions in the current study showed remarkably similar performance (in terms of impaired
  task acquisition) to intact rats attempting to learn the odor-location conditional discrimination when
  all compartments face the same direction (Grieves et al., 2016)."
- Harland et al. 2017: free exploration only, no behaviour (finder). Grieves 2016: intact rats only (finder).
- Reviews: LMN-lesion behavioural deficits are often mild or transient (Dillingham & Vann 2019; Vann 2018;
  Harland 2015) [finder quotes, not spot-checked].
=> CORRECTION to my 2026-10-03 claim "nobody has run the lesion-plus-learning experiment": Smith 2019 ran
the RADIAL arm and found impaired learning -- it MATCHES the model (rotation + lesion: cross AUC 1.000 ->
0.521, 0/8 reach criterion). Still untested (finder searched citations of Harland 2017 and Smith 2019):
the PARALLEL arm with lesions (model predicts NO effect: translation cross 0.499 -> 0.499), a 2x2 design in
one study, and an error analysis (model predicts value spreading to the rotated compartment, leak 0.96).
Geometry differs: Smith uses 4 compartments at 60 degrees; ours, 2 rooms related by 180 degrees.
