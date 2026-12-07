# Context for literature agents (read first)
The researcher's view: hippocampal modelling has become too complicated (TEM, CSCG, Vector-HaSH, pRNN, BTSP models each
reproduce place cells/remapping/replay, and few are ruled out). Goal: scale back and find the BROAD, SIMPLE principles
from the hippocampus that demonstrably scale to modern AI (deep RL, transformers/LLMs, world models, continual learning).

For your angle, answer:
1. Principle: state each candidate principle in one plain sentence plus its minimal formal version (the simplest model
   that implements it). Use the field's established name; never coin terms.
2. Hippocampal evidence: how strong is the evidence the hippocampus actually uses it (data, not models)?
3. AI evidence: has it been implemented at scale? Give the system, the benchmark, the measured gain over a baseline,
   and whether the gain held, shrank, or vanished with scale. Include negative results and principles that did NOT scale.
4. Verdict per principle: scales / scales with caveats / does not scale / untested at scale.
5. Open: what is unknown, and the simplest experiment that would test whether the principle helps at scale
   (system, manipulation, baseline, metric, rough compute).

Output rules:
- Use WebSearch and WebFetch; read primary sources (arXiv/bioRxiv/PMC/OpenReview HTML). Do not rely on memory.
- Every claim: URL + exact quote copied from the page. Tag SUPPORTED (quote read), UNVERIFIED (could not open), INFERENCE.
- Prefer 2017-2026 work plus the classic owner of each idea.
- End with a ranked list of principles by (strength of hippocampal evidence) x (evidence it scales).
- Final message: summary of at most 300 words.
