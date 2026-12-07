# Context for literature agents (read first)
Project: a modeling paper using the predictive recurrent network (pRNN) of Levenstein et al. 2024 (bioRxiv 10.1101/2024.04.28.591528).
Agents navigate gridworld arenas, receive egocentric visual input plus self-motion (action) and head-direction input, and are trained
by backprop-through-time to predict upcoming observations (k-step rollout). 500 hidden units.

Results so far (internal, not published):
1. Fold: in arenas with a symmetry group G that the self-motion/head-direction input cannot break, the learned map represents space
   only up to X/G (symmetric places get identical codes). This bound is NOT novel: it is a special case of causal states
   (Shalizi & Crutchfield 2001), bisimulation (Givan et al. 2003), MDP homomorphisms, and Nguyen et al. 2023 CoRL.
2. Over-folding (the candidate novel result): under APPROXIMATE symmetry (a weak cue, a room identity seen only at entry),
   networks merge places that the exact history-based Bayes ceiling says are distinguishable. Retention of a distinction depends on
   whether it pays off for prediction: adding a sparse "room report" signal at rate 0.008 raised room retention from 0.009 to 0.668
   (n = 6 networks per arm); a learned "door effect" (distinction kept longer near doors). Truncation of BPTT and the
   prediction horizon are candidate causes (Bengio et al. 1994 long-range credit assignment).
3. Transfer of learning between symmetry partners (folded places generalize to each other); interference for discrimination.
4. Prior art risks already found: Raju et al. 2024 Sci Adv (CSCG reproduces repeated fields in identical rooms, explains them as
   failed context splitting during training); Duvelle et al. 2021 Curr Biol (rats in 4 identical boxes: global map, minimal repetition);
   Whittington et al. 2022 names "learning the appropriate abstraction" as an open problem; Schaeffer, Khona & Fiete 2022 critique
   (results may reflect implementation choices; need hyperparameter sweeps).

The user wants: (a) how this work could be USEFUL, in computational neuroscience AND in AI/ML; (b) novel directions on replay,
initialization, generalization, and learning rules.

Output rules for every agent:
- Use WebSearch and WebFetch; read primary sources (arXiv/bioRxiv/PMC/OpenReview HTML). Do not rely on memory.
- Every claim: URL + exact quote copied from the page. Tag SUPPORTED (quote read), UNVERIFIED (could not open), INFERENCE (yours).
- Prefer 2019-2026 work, plus the classic owner of each idea. Name established terminology; never coin terms.
- End your file with: (1) what is established, (2) what is open, (3) prior-art risk for over-folding, (4) up to 3 concrete,
  falsifiable experiments in the pRNN setup above (manipulation, control, prediction that could fail, rough compute), ranked.
- Final message: summary of at most 300 words.
