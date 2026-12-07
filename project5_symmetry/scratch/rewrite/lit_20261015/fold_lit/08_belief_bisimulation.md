# Belief states, bisimulation, and remapping: literature check for the fold claim

Question: is "a predictive learner's representation is at most the quotient of the state space by observation-preserving symmetries" an established theorem, who owns it, and what is established about remapping as hidden-state inference?

Method: WebSearch and WebFetch only. Fetches that returned an error page or a binary stream are marked NOT READ. Quotes marked "via fetch summary" came through a summarizing model, not from a page read by hand; re-check them before any manuscript use.

Labels: SUPPORTED = exact quote and URL in this file. UNVERIFIED = a claim seen only in a search snippet or a secondary source, or a source not read. INFERENCE = my reasoning from the SUPPORTED items.

---

## A. Citation checks (the user's references)

| Reference as given | Finding | Status |
|---|---|---|
| Nguyen et al. 2023, minimal sufficient representations, Lemma 1 | Not found in four searches (standard and extended). No arXiv record surfaced with this author, title, or lemma. | NOT FOUND. Cannot confirm Lemma 1 exists. |
| Zhang et al. 2019/2021, "invariant representations / deep bisimulation" | arXiv 2006.10742 is "Learning Invariant Representations for Reinforcement Learning without Reconstruction", authors Amy Zhang, Rowan McAllister, Roberto Calandra, Yarin Gal, Sergey Levine (ICLR 2021). No "Mao" or "Dehghani" in the author list. Deep Bisimulation for Control (DBC) is the same line of work. | SUPPORTED for the paper; the author list in the request is wrong. |
| Gershman, Vertes & Sahani 2019 | Not found. The nearest match is Sanders, Wilson & Gershman 2020 (eLife). | NOT FOUND. |
| Sanders, Wilson & Gershman 2020 | Confirmed (see B1). | SUPPORTED |
| Plitt & Giocomo 2021 | Confirmed as Nature Neuroscience 2021 (DOI 10.1038/s41593-021-00816-6, per a search snippet). The text read was the bioRxiv preprint 864090 (see B2). The published version was not read. | SUPPORTED for the preprint text; UNVERIFIED for the final version. |
| Recanatesi et al. 2021 | Nature Communications 12, DOI 10.1038/s41467-021-21696-1. Final title per search snippet: "Predictive learning as a network mechanism for extracting low-dimensional latent space representations". The bioRxiv version (471987) is titled "Signatures and mechanisms of low-dimensional neural predictive manifolds". No arXiv version found. The Nature page could not be fetched (redirect to login). | SUPPORTED for the bioRxiv text; title of final version UNVERIFIED (snippet only). |
| Shalizi & Crutchfield 2001 | J. Stat. Phys. 104 (2001), arXiv cond-mat/9907176. | SUPPORTED (B3) |
| Littman, Sutton & Singh 2002 | Published at NIPS 2001 (NIPS 14), reprinted 2002. Authors per PDF metadata: Littman, Sutton, Singh. The PDF body was not readable through the fetch tool. | Venue and authors SUPPORTED (metadata); abstract claims UNVERIFIED. |
| Ravindran & Barto 2003 "MDP homomorphisms" | The 2003 MDP-homomorphism paper was not found. The IJCAI03 PDF returned binary only and was NOT READ. A 2021 paper (arxiv 2110.15431) cites the Ravindran & Barto definition as a pair of surjections over states and actions with a stochastic substitution property and a reward condition. | UNVERIFIED (secondary citation only). |
| Givan, Dean & Greig 2003 (bisimulation-based model minimization) | Artificial Intelligence 147(1-2):163-223, per search snippets. Abstract not read. | UNVERIFIED (snippet only). |

---

## B. Primary-source quotes

### B1. Sanders, Wilson & Gershman 2020, eLife 9:e51140
URL: https://elifesciences.org/articles/51140
DOI: 10.7554/eLife.51140
Fetched via: https://dspace.mit.edu/handle/1721.1/134554 (fetch summary)

- SUPPORTED: "We address these ambiguities by formalizing remapping in terms of hidden state inference." (via fetch summary, abstract)
- SUPPORTED: "remapping does not directly reflect objective, observable properties of the environment" (via fetch summary, abstract)
- SUPPORTED: "what counts as a ''context change'' has never been precisely defined" (via fetch summary, abstract)
- SUPPORTED: "We show how the hidden state framework can resolve a number of puzzles about the nature of remapping." (via fetch summary)
- Open: the fetch summary states the page does not say what the account fails to explain. The eLife page itself was not read (error page returned).

### B2. Plitt & Giocomo, bioRxiv 864090 (preprint of Nat Neurosci 2021)
URL: https://www.biorxiv.org/content/10.1101/864090v1.full
Read via WebFetch (abstract segments; the fetch tool notes the 125-character limit per quote).

- SUPPORTED: "is strongly driven by prior beliefs about the frequency of certain contexts, and that remapping is equivalent to an optimal estimate of the identity of the current context under that prior."
- SUPPORTED: "This prior-driven remapping is learned early in training and remains robust to changes in behavioral task-demands."
- SUPPORTED: "Furthermore, a simple associative learning mechanism is sufficient to reproduce these results."
- SUPPORTED: "remapping of neural representations in region CA1 of the hippocampus" (the subject of the prior-driven claim, same sentence as above)
- Note: the preprint text uses "Hebbian learning" and "K-winners-take-all learning" for the model. The LTP statement in the earlier search snippet (Nat Neurosci version) is UNVERIFIED for the final paper; the preprint does not mention LTP in the abstract.
- Note: the word "Bayesian" does not appear in the abstract segments read. The framing "Bayesian inference" in the request is not a quote from this paper. Use "optimal estimate under a prior" as the wording.
- Open: whether the final Nat Neurosci text kept the same claims (UNVERIFIED; PMC page was a reCAPTCHA page).

### B3. Shalizi & Crutchfield 2001
URL: https://arxiv.org/abs/cond-mat/9907176
Read via WebFetch.

- SUPPORTED: "defines a process's causal states and gives a procedure for finding them."
- SUPPORTED: "the causal-state representation--an $\epsilon$-machine--is the minimal one consistent with accurate prediction."
- SUPPORTED: "We establish several results on $\epsilon$-machine optimality and uniqueness"

### B4. Recanatesi et al. 2021 (bioRxiv 471987 v2)
URL: https://www.biorxiv.org/content/10.1101/471987v2.full
Read via WebFetch. Authors: Stefano Recanatesi, Matthew Farrell, Guillaume Lajoie, Sophie Deneve, Mattia Rigotti, Eric Shea-Brown.

- SUPPORTED: "we investigate the hypothesis that this organization results from learning a predictive representation of the world."
- SUPPORTED: "network dynamics exhibit low dimensional but non-linearly transformed representations of sensory input statistics."
- SUPPORTED: "neural representations that capture the low-dimensional latent structure implicit in the task."
- Note: this is the preprint text. The Nature Communications version was not read.

### B5. Zhang, McAllister, Calandra, Gal, Levine, arXiv 2006.10742 (ICLR 2021)
URL: https://arxiv.org/abs/2006.10742
Read via WebFetch (fetch summary).

- SUPPORTED: "Our method trains encoders such that distances in latent space equal bisimulation distances in state space."
- UNVERIFIED: a search snippet says "bisimulation partitions correspond to minimal sufficient statistics of current and future reward." This sentence was not seen in the fetched abstract. Check the paper body before using it.

---

## C. Claims the request asks about

### C1. Is the fold an established theorem, and who owns it?

Status of the closest established results (all owners are outside the draft):

1. Causal states are the minimal prediction-sufficient partition of histories. SUPPORTED by B3. Owner: Shalizi & Crutchfield 2001. The result is about histories and prediction, not about symmetry quotients.
2. Bisimulation partitions give the coarsest partition that preserves reward and transition structure, with model minimization as the consequence. Owner: Givan, Dean & Greig 2003 (UNVERIFIED abstract; the snippet describes the coarsest-partition notion). Dean & Givan 1997 (AAAI) is the earlier algorithmic version (snippet only).
3. MDP homomorphisms as quotients by symmetry-like surjections. Owner: Ravindran & Barto (UNVERIFIED; the 2003 paper was not read). Approximate homomorphisms are developed in later Ravindran & Barto work (snippet only, not read).
4. Predictive state representations are defined by predictions of observables, and the minimal PSR size matches the minimal POMDP size. Owner: Littman, Sutton & Singh 2001/2002 (UNVERIFIED for the abstract claim).

INFERENCE: The claim "representation is at most the quotient by observation-preserving symmetries" is a special case of items 1 to 3. It is not a new statement. For a learner that predicts observations, item 1 gives the stronger version (the causal-state partition is minimal among prediction-sufficient statistics). Item 2 gives the reward-and-transition version for MDPs. The draft's theorem is likely a restatement of these, specialized to symmetry groups acting on observations. The specific wording "observation-preserving symmetries" was not found in any source read here.

INFERENCE: The Nguyen 2023 Lemma 1 corollary status cannot be checked. The source was not found. Do not cite it as a Nguyen corollary until the paper is located and Lemma 1 is read.

### C2. Remapping as hidden-state inference

SUPPORTED:
- Sanders et al. 2020 formalize remapping as hidden-state inference (B1).
- Plitt & Giocomo 2021 (preprint) show remapping equivalent to an optimal estimate under a frequency prior, and a simple associative learning model reproduces it (B2).

OPEN (from the sources read):
- The Sanders abstract states that the account resolves "a number of puzzles", but the fetched text did not list which puzzles remain unresolved (B1, via fetch summary).
- Whether the prior-driven account holds in the final Nat Neurosci version (UNVERIFIED).
- Whether remapping is graded because beliefs are graded: the search snippet (Gershman's blog summary) says the theory implies graded remapping. This is a secondary summary, UNVERIFIED against the paper.

### C3. Predictive learning and low-dimensional latent structure

SUPPORTED: Recanatesi et al. show that predictive learning yields low-dimensional, nonlinearly transformed representations of latent structure (B4). The claim is about a recurrent network trained on sensory prediction in navigation tasks (search snippet, UNVERIFIED for detail).

---

## D. Novelty judgement (INFERENCE)

- The base statement (predictive representations factor through the minimal sufficient partition, which is a quotient by observation-preserving equivalence) is owned by Shalizi & Crutchfield 2001 for prediction and by Givan, Dean & Greig 2003 for MDP bisimulation. Cite these as the owners.
- The symmetry-group version (quotient by a group acting on observations) is a specialization of MDP homomorphisms (Ravindran & Barto). Claim novelty only if the draft shows a result these papers do not give.
- The over-folding result under approximate symmetry is the part that could be new, but it sits next to approximate-homomorphism and approximate-bisimulation work (Ravindran & Barto approximate homomorphisms; Taylor, Precup & Panangaden 2008 approximate homomorphisms, snippet only). Compare against those before claiming novelty.
- Do not name the statement a "theorem" in the draft until a proof is written against a cited base result.

---

## E. Gaps

- Nguyen 2023 (not found; four searches).
- Gershman, Vertes & Sahani 2019 (not found; the request may conflate it with Gershman, Blei & Niv 2010 or Sanders et al. 2020).
- Ravindran & Barto 2003 PDF (binary only).
- Littman, Sutton & Singh abstract text (binary only).
- Givan, Dean & Greig abstract (snippet only).
- Nature Communications and Nature Neuroscience full text (redirect or reCAPTCHA).
- eLife full text (error page; summary only).
- Zhang et al. 2021: body text, including the "minimal sufficient statistics" sentence.

Recommended next step: locate the Nguyen 2023 source from the draft's bibliography (the DOI or arXiv ID the draft gives), and read Lemma 1 before any further comparison.
