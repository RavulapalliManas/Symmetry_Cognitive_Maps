# 09. Normative theories of keeping or discarding a distinction

Date: 2026-10-15. Context file read first: /tmp/fold_lit2/00_context.md.
Tags: SUPPORTED = quote read on the page or PDF named. UNVERIFIED = not opened. INFERENCE = my reasoning.
Local copies of the PDFs and XML are in /tmp/fold_lit2/pdf9/.

## 0. Corrections to the brief

- Grieves et al. 2016 does not show that learning reduces repetition. It shows the reverse direction. SUPPORTED.
  - URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC4745022 (abstract read through Europe PMC, DOI 10.1002/hipo.22496).
  - Quote: "Learning of the odor-location task in the parallel compartments was significantly impaired relative to learning in the radially arranged compartments."
  - Quote: "Together, these results imply that place field repetition constrains spatial learning."
  - Repetition is the independent variable (set by the compartment layout). Learning is the outcome. Do not cite Grieves 2016 for "learning removes repetition".
- Spiers et al. 2015 (PMC4400414, Hippocampus 25) is the source for repetition that persists with experience. SUPPORTED.
  - Quote: "place cells repeated their firing locations across these 4 compartments, even after extensive experience"
  - Quote: "there was a prominent clustering of activity around the doorways of the compartments, suggesting that doorways are a particularly salient environmental feature."
- Duvelle et al. 2021 (PMC7988036, Curr Biol) reports no door overrepresentation. SUPPORTED. This is a direct conflict with Spiers 2015 for door effects.
  - Quote: "Doors were not overrepresented, in contrast to previous studies with open doorways."
  - Quote: "place fields did not significantly overrepresent any of these locations"
- I did not open Lai & Gershman 2021 (book chapter), Sims 2018 (Science), Bhui, or any "efficient coding of space near goals/doors" paper. UNVERIFIED. I found no paper with that exact title.

## 1. Frameworks and what each says about keeping a distinction

### 1.1 Rate-distortion and the information bottleneck (the closest fit)

- Sims 2016 defines the framework. SUPPORTED. https://doi.org/10.1016/j.cognition.2016.03.020 (abstract via Europe PMC).
  - Quote: "rate-distortion theory as the optimal solution to the problem of minimizing the costs of perceptual error subject to strong constraints on the ability to communicate or transmit information."
- Tishby, Pereira & Bialek 1999 generalize it so that the distortion comes from the data. SUPPORTED. https://arxiv.org/pdf/physics/0004057
  - Quote: "This constrained optimization problem can be seen as a generalization of rate distortion theory in which the distortion measure d(x, x̃) emerges from the joint statistics of X and Y."
- Bialek, Nemenman & Tishby 2001 define predictive information. SUPPORTED. https://arxiv.org/abs/physics/0007070
  - Quote: "We define predictive information Ipred (T ) as the mutual information between the past and the future of a time series."
- Still 2014 casts predictive inference as bottleneck compression. SUPPORTED, abstract only. https://doi.org/10.3390/e16020968
  - Quote: "Predictive inference is interpreted as a strategy for efficient communication."
- Gershman 2020 gives the policy form. SUPPORTED. https://www.biorxiv.org/content/10.1101/2020.01.16.903476 (PDF text read).
  - Quote: "The average codeword length (or rate) necessary to encode a policy with arbitrarily small error is equal to the mutual information between states and actions"
  - Quote: "Another important property of Eq. 6 is the log P ∗ (a) term, which arises from the need for policy compression due to the capacity constraint."
  - Quote (Eq. 7 text): "the inverse temperature for the optimal policy will be lower (choice stochasticity higher) when varying the policy complexity has a greater effect on reward"
- Lai & Gershman 2024 (PLOS Comput Biol) test it. SUPPORTED. https://pmc.ncbi.nlm.nih.gov/articles/PMC11078408/
  - Quote: "compressed policies are systematically biased towards actions with high marginal probability, thereby discarding some state information. This bias is greater when there is redundancy in the reward-maximizing action policy across states"
- Chechik et al. 2005 give the exact threshold law for a Gaussian bottleneck. SUPPORTED. https://www.jmlr.org/papers/volume6/chechik05a/chechik05a.pdf
  - Quote: "thus defining a critical value βc (λ) = (1 − λ)^−1. For β ≤ βc (λ), the weight of compression is so strong that the solution degenerates to zero"
  - Quote: "As β is increased, it goes through a series of critical points βc i , at each of which another eigenvector ... is added"

What the framework predicts [INFERENCE, derived by me, not from a paper]:

- Setup: a learner encodes history h into a code z. It pays a rate cost I(H;Z) and a prediction cost E[KL(p(y|h) || p(y|z))].
- Merging two history classes i and j costs w · JSD(p_i, p_j), where w = P(i) + P(j) and JSD is the weighted Jensen-Shannon divergence of their future-observation distributions. This follows from the chain rule for KL under a mixture.
- The learner keeps the distinction when β · w · JSD exceeds the rate it needs, about the bits to store the distinction.
- Answer to the first question: yes. Retention depends on the product of how often the history class occurs and how much the distinction changes the predicted future. Neither factor alone sets it.
- Real-valued retention is not proportional in a continuous sense in the sharp version. The exact discrete bottleneck splits clusters at critical β (Chechik 2005 for the Gaussian case). In the soft version (noisy code, finite rate), retention grows smoothly with w · JSD.
- Ho et al. 2022 supply the same trade at the level of task representations: value minus cost. SUPPORTED. https://cocosci.princeton.edu/papers/ho2022people.pdf
  - Quote (Eq. 3): "VOR(c) = U (πc) − C(c)."
  - Quote (Fig. 4 legend): "Value-guided construal predicts critical obstacles will be included in a construal whereas irrelevant obstacles will not, independent of the distance to the optimal path."
  - This is a binary include/exclude rule. It does not give a graded retention law.

### 1.2 Resource-rational construal (Ho et al. 2022)

- It predicts what people attend to and remember when planning, by relevance to the plan. SUPPORTED (above).
- Drawback: the paper says it does not model learning of the construal. Quote: "the question of precisely how people identify or learn optimal construals is beyond the scope of our current aims." SUPPORTED. This blocks a direct prediction for a network that learns by gradient descent.
- Bottleneck states: Ho et al. tested "bottleneck state distance" as a competing predictor of obstacle memory. SUPPORTED that it was tested (Fig. 4 legend). I did not extract the effect size. UNVERIFIED for the outcome.

### 1.3 Contextual inference (Heald, Lengyel & Wolpert 2021)

- SUPPORTED. https://pmc.ncbi.nlm.nih.gov/articles/PMC8809113/ (abstract via Europe PMC).
  - Quote: "memory creation, updating and expression are all controlled by a single computation-contextual inference."
- The COIN model uses a Chinese restaurant process prior with a novel-context probability (bioRxiv PDF text, https://www.biorxiv.org/content/10.1101/2020.11.23.394320.full.pdf). SUPPORTED that the term and the novel-context probability appear.
- Prediction [INFERENCE]: a context memory is created when observations are unlikely under existing contexts. This is a likelihood rule, not a capacity cost. It predicts a split when prediction error under the merged context accumulates. It does not say what happens when a cue is rare and weak.
- Drawback: COIN has no explicit rate cost. It cannot by itself say which distinctions are not worth keeping.

### 1.4 Hidden-state inference for hippocampal remapping (Sanders, Wilson & Gershman 2020)

- SUPPORTED. https://pmc.ncbi.nlm.nih.gov/articles/PMC7282808/
  - Quote: "remapping does not directly reflect objective, observable properties of the environment, but rather subjective beliefs about the hidden state of the environment."
  - Quote: "States are sampled from the Chinese Restaurant Process, parametrized by α"
  - Quote: "there has been relatively little work done relating remapping to behavior."
- This is the nearest published normative account of "merge or split places by belief". It is a likelihood and prior account (CRP α). It has no explicit payoff term. Prior-art risk for over-folding: high for the framing "approximate symmetry causes merged maps".

### 1.5 Efficient coding of space

- Ganguli & Simoncelli 2014: SUPPORTED. https://pmc.ncbi.nlm.nih.gov/articles/PMC4167880/
  - Quote: "For the optimal population, the cell density is proportional to the prior, such that more cells with narrower tuning are allocated to encode higher-probability stimuli"
  - Consequence [INFERENCE]: plain information maximization allocates resolution by occupancy (prior). It has no value term. It predicts more fields where the animal spends time, not where the distinction pays off. A door has high traffic but low dwell time, so the prediction for doors is unclear.
- Mathis, Herz & Stemmler 2012 (grid vs place codes, Fisher information): SUPPORTED, abstract only. https://doi.org/10.1162/neco_a_00319. It optimizes position resolution. It does not model context distinctions or goals.
- Wei, Prentice & Balasubramanian 2015: SUPPORTED, abstract only. https://doi.org/10.7554/eLife.08362. Economy of neurons for a given resolution. No behavioral-relevance term.
- Drawback: I found no efficient-coding paper that predicts place-field density near goals or doors from a rate-distortion objective. The goal-density data (Section 3) have no published normative derivation that I could find. UNVERIFIED as absent; I ran three searches.

### 1.6 State abstraction with a bound

- Abel, Hershkowitz & Littman 2016 treat nearly identical situations as equivalent and bound the loss. SUPPORTED. https://arxiv.org/abs/1701.04113
  - Quote: "approximate state abstractions, which treat nearly-identical situations as equivalent."
  - Quote: "bounded loss of optimality of behavior"
- Arumugam & Van Roy 2021 apply rate-distortion to what to learn. SUPPORTED. https://arxiv.org/abs/2101.06197
  - Quote: "an important trade-off between the information an agent must acquire to learn and the sub-optimality of the resulting policy."
- These are the ML-side owners of "approximate fold with bounded loss". They matter for the prior-art risk of over-folding (Section 5).

## 2. Does any framework predict higher retention near doors?

- Rate-distortion and the predictive bottleneck: yes, conditionally. [INFERENCE]
  - Away from a door, two rooms that look the same give the same predicted views (JSD about 0). The distinction has no payoff.
  - Near a door, the next views depend on which room the agent is in. JSD is large. The distinction pays.
  - So retention near a door follows from w · JSD, with no door-specific mechanism.
  - This is the project's own "predictive-need" account. Evidence in the repo: program/round6_review/RESULTS_20261006.md reports near-door minus far at lags 11 to 25 of 0.268 (j3_comp, n = 8) against 0.020 before training. Declared test D1 (lag > 20, bar 0.02) failed at 0.0195. The door effect holds at intermediate lags only.
- Efficient coding by occupancy: no clear prediction (Section 1.5).
- COIN and hidden-state inference: not by themselves. They predict splitting when prediction error appears, which is also near doors. [INFERENCE]
- Ho et al. 2022 construal: predicts inclusion of items by relevance to the plan, not by distance. Same logical form as the door effect: relevance, not geometry. SUPPORTED (Fig. 4 legend).
- Biology does not give a clean answer. Spiers 2015 finds doorway clustering. Duvelle 2021 finds none. Both SUPPORTED above. The difference may be open doorways versus pushable doors, or whether the doorway was predictively informative. [INFERENCE]
- Drawback: a door effect also appears in untrained networks. The repo reports an input-driven door advantage of about 0.06 before training, and 0.064 at step 0 against 0.289 at 80,000 steps (RESULTS_20261006.md, section 4.2, n = 8). Only the increase of about 0.22 is a candidate learned effect.

## 3. Hippocampal evidence that maps keep distinctions in proportion to relevance

All SUPPORTED by abstracts read through Europe PMC unless noted.

- Hollup et al. 2001 (https://doi.org/10.1523/JNEUROSCI.21-05-01635.2001):
  - Quote: "The percentage of cells with peak activity around the hidden platform was more than twice the percentage firing in equally large areas elsewhere in the arena."
  - Quote: "There was no accumulation of firing in any particular region in rats that were trained with a variable platform location."
  - Reads as graded and training dependent. Baseline: a factor above 2, not a measured dose-response.
- Dupret et al. 2010 (https://doi.org/10.1038/nn.2599):
  - Quote: "place-related firing patterns in the CA1, but not CA3, region of the rat hippocampus were reorganized to represent new goal locations. Such reorganization did not occur when goals were marked by visual cues."
- Kentros et al. 2004 (https://doi.org/10.1016/s0896-6273(04)00192-8):
  - Quote: "long-term stability of place cell firing fields correlates with the degree of attentional demands"
- Gauthier & Tank 2018 (https://doi.org/10.1016/j.neuron.2018.06.008):
  - Quote: "a small, specialized cell population that was only active near reward"
  - Drawback for the claim: this is a dedicated channel, not a graded rescaling of the place map.
- Grieves 2016 and Spiers 2015: maps keep a coarse, repeated code over parallel compartments even after extensive experience, while behavior suffers (Section 0). This is evidence against a hippocampal map that fully tracks the behavioral payoff, at least in these tasks. [INFERENCE]

Answer to the third question: there is evidence that maps overrepresent behaviorally significant places and that the effect depends on training (Hollup, Dupret). I found no experiment that varies payoff and frequency independently and reads out retention of a context distinction in a dose-response way. Sanders et al. 2020 state that remapping-to-behavior work is scarce (quote in 1.4). Treat "retention in proportion to relevance" as untested in the hippocampus. UNVERIFIED as absent; limited search.

## 4. A key caveat for applying the theory to the pRNN

- [INFERENCE] The rate of the room distinction is about 1 bit. A 500-unit network can hold it. So a strict capacity constraint does not bind at width 500.
- Over-folding in the pRNN then needs another cost: gradient signal (Bengio et al. 1994, in the brief), truncated BPTT, weight decay, or noise on the units.
- Consequence: the rate-distortion account and the credit-assignment account make different predictions about width and about BPTT length. That is the cleanest discriminating test (Experiment 2).
- Gershman 2020 states the same limit on interpretation. Quote: "The theoretical framework of rate distortion theory is highly abstract. We have made very few assumptions about the underlying cognitive mechanisms that produce a particular point on the reward-complexity curve." SUPPORTED.

## 5. Ending sections

### (1) What is established

- Rate-distortion, the information bottleneck, and the predictive information bottleneck give an optimal-code form. A distinction is kept when its weighted predictive gain exceeds its rate cost. Owners: Tishby, Pereira & Bialek 1999; Bialek, Nemenman & Tishby 2001; Still 2014; Sims 2016.
- Humans show policy compression: actions biased by marginal frequency, with larger bias when the best action is redundant across states (Lai & Gershman 2024).
- People include task elements in a representation by relevance to the plan (Ho et al. 2022).
- Place fields accumulate at trained goals, only when the goal is stable and unmarked (Hollup 2001; Dupret 2010).
- Repetition across identical compartments constrains learning (Grieves 2016) and persists with experience (Spiers 2015).

### (2) What is open

- No paper I found gives a graded, quantitative retention law for a learned recurrent predictor of observations.
- No hippocampal experiment varies frequency and per-event payoff separately and reads out context-distinction retention.
- Door overrepresentation is contested (Spiers 2015 versus Duvelle 2021).
- Whether gradient-trained networks sit on the rate-distortion frontier, or are limited by credit assignment, is open.

### (3) Prior-art risk for over-folding

- High for the idea "maps merge approximately symmetric places because the distinction does not pay".
  - Sanders, Wilson & Gershman 2020: remapping as hidden-state inference with a CRP prior.
  - Raju et al. 2024 and Duvelle 2021 (in the brief): repeated fields explained by failed context splitting.
  - Abel et al. 2016: approximate state abstraction with bounded loss.
  - Arumugam & Van Roy 2021: rate-distortion for what to learn.
- Moderate for the "retention follows w · JSD" law. It is a direct corollary of rate-distortion. A new contribution would be the measurement in a trained pRNN, not the principle. State it as a test of an existing prediction, with owners cited.
- Lower for the learned door effect with matched-lag controls, if the untrained baseline (about 0.06) is reported.

### (4) Experiments in the pRNN (ranked)

Experiment 1 (rank 1): iso-retention contours of the product law.
- Question: does retention depend on frequency times payoff, as w · JSD predicts?
- Manipulation: a factorial grid of room-report rate r in {0.002, 0.004, 0.008, 0.016, 0.032} and per-event payoff q (report informativeness, set as JSD of the next-view distribution) in 4 levels, n = 6 networks per cell. That is 5 x 4 x 6 = 120 networks. Existing arms: rate 0.008 gave room retention 0.668 against 0.009 without the report (n = 6 per arm, from the brief).
- Measure: room retention by the repo's decode pipeline, and the exact Bayes ceiling, per cell.
- Normative prediction: retention is a monotone function of log(r) + log(q) alone. Iso-retention lines in the (log r, log q) plane have slope -1. Fit retention = f(r · q) and compare with f(q) alone and f(r) alone by held-out network error.
- Could fail: the repo's own reading is that "rarity is not the binding factor" and the payoff per event binds (RESULTS_20261006.md section 3). If so, f(q) wins and the slope is not -1. That would reject the product law and favor a payoff-per-event (gradient size) account.
- Control: shuffle the report across steps at the same rate (rate matched, payoff zero). Retention must stay at the baseline of about 0.009.
- Compute: 120 short pRNN runs with 500 units. Use cpu-angad, BLAS/OMP threads 4, nice 19. Peak memory below 2 GB per run by chunking the decode.

Experiment 2 (rank 2): width and BPTT length separate rate-distortion from credit assignment.
- Question: is over-folding set by a rate limit or by optimization?
- Manipulation: hidden width in {8, 16, 32, 64, 500} crossed with BPTT truncation length in {10, 25, 50, full} at one fixed report arm (rate 0.008), n = 6 each. That is 5 x 4 x 6 = 120 networks.
- Rate-distortion prediction: retention depends on width through a threshold. It drops to the baseline below a width where the code cannot hold the room bit plus the position code. It does not depend on truncation length once the horizon covers the lag.
- Credit-assignment prediction: retention depends on truncation length, not on width above the threshold. Retention at long lags is zero when truncation is below the lag.
- Could fail: both factors matter, or neither. Report the interaction term.
- Add the bottleneck order prediction: as width shrinks, the room code survives first for high w · JSD states (near door, short lag). So near-door minus far difference should grow as width falls. If the difference shrinks, the ordering prediction fails.
- Compute: 120 runs, small widths are cheaper than the 500-unit baseline.

Experiment 3 (rank 3): rate cost set directly (explicit bottleneck weight).
- Question: do distinctions drop out in order of w · JSD as the cost rises, with thresholds?
- Manipulation: add a variational bottleneck on the hidden state (Gaussian noise with a KL penalty weight beta^-1 in 6 log-spaced levels) to the rate-0.008 arm, n = 6 per level. That is 36 networks. This makes the rate cost real instead of implicit.
- Prediction (Chechik 2005 logic, applied to the discrete case [INFERENCE]): retention of each (door distance, lag) bin falls to baseline at a critical cost that increases as w · JSD falls. The order of dropout across bins correlates with the bin's w · JSD with Spearman at least 0.8. Compute w · JSD per bin from the exact enumeration in analysis/worth_exact.py.
- Could fail: bins drop out together (no ordering), or in the order of lag only (a credit-assignment signature).
- Control: the same penalty on an arm with no report (retention already at the baseline) must stay there.
- Compute: 36 runs. The KL term adds one tensor per step, no change in peak memory.

## 6. Source ledger (for provenance)

| Claim | Source | Status |
|---|---|---|
| Policy complexity = I(S;A) | Gershman 2020 bioRxiv 2020.01.16.903476, PDF text | SUPPORTED |
| Compressed policy discards state info, more with redundancy | Lai & Gershman 2024, PMC11078408 abstract | SUPPORTED |
| Lai & Gershman 2021 chapter | not opened | UNVERIFIED |
| Sims 2016 abstract | DOI 10.1016/j.cognition.2016.03.020 via Europe PMC | SUPPORTED |
| Sims 2018 | not opened | UNVERIFIED |
| VOR(c) = U - C; critical obstacles | Ho 2022 PDF text (cocosci.princeton.edu) | SUPPORTED |
| COIN contextual inference | Heald 2021 abstract; bioRxiv PDF text | SUPPORTED |
| Predictive information | Bialek 2001 arXiv:physics/0007070 | SUPPORTED |
| Still 2014 | Crossref abstract only | SUPPORTED, abstract only |
| Critical beta = 1/(1 - lambda) | Chechik 2005 JMLR PDF | SUPPORTED (Gaussian case only) |
| Remapping as hidden-state inference | Sanders 2020, PMC7282808 | SUPPORTED |
| Grieves 2016 | PMC4745022 abstract | SUPPORTED |
| Spiers 2015 doorway clustering, persistence | PMC4400414 text | SUPPORTED |
| Duvelle 2021 no door overrepresentation | PMC7988036 text | SUPPORTED |
| Hollup 2001, Dupret 2010, Kentros 2004, Gauthier 2018 | abstracts via Europe PMC | SUPPORTED, abstracts only |
| Ganguli & Simoncelli 2014 density proportional to prior | PMC4167880 abstract | SUPPORTED |
| Mathis 2012; Wei 2015 | abstracts via Europe PMC | SUPPORTED, abstracts only |
| Abel 2016; Arumugam & Van Roy 2021 | arXiv PDFs | SUPPORTED |
| Bhui; efficient-coding place-density near goals | not found | UNVERIFIED |
| w · JSD merge-cost law and the three experiments | my derivation | INFERENCE, not tested |
| Repo near-door numbers (0.268, 0.0195, 0.064, 0.289) | program/round6_review/RESULTS_20261006.md, read this session | MEASURED by the repo, not recomputed by me |
