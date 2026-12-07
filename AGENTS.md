# Research direction and standards

These instructions preserve the owner's research direction across sessions. The
[research program](project5_symmetry/program/PROGRAM.md) owns the current scientific
priorities. Results and execution status belong in their existing registers.

The owner emphasizes depth and rigor across the whole program. Environmental information
distribution is one research axis, alongside dynamics, architecture, learning, geometry,
memory, and behavior. Do not turn one discussion into a mandatory architecture or a fixed
sequence of studies. Select the next question from the evidence and unresolved explanations.

- State the question and what a result would resolve before adding experiments or models.
- Check relevant primary literature. Distinguish established ideas from the proposed contribution.
- Make assumptions explicit in theory. Match numerical estimators to the quantities claimed.
- Use controls that distinguish plausible explanations. Inspect actual outputs and failure cases.
- Preserve failed results. Separate exploratory observations, predictions, and tested mechanisms.
- Trace claims to reproducible evidence. Flag incomplete work directly; more plots, runs, or
  documentation do not establish a deeper explanation.

The following directions remain part of the program, with their relevance determined by
the question under study:

- Model animal learning and behavior with simple, testable mechanisms. Use the models
  to interpret experimental data and propose discriminating animal experiments.
  Evaluate improvements to AI as a separate transfer claim.
- Treat the distribution of available information as part of the problem. Audit all
  sensory, movement, reward, internal-state, and reset channels. Distinguish fixed
  random structure, episode-specific structure, and independently resampled noise.
- Study the joint development of representations, memory, policy, and the experience
  that behavior generates. Separate information available in history, information
  retained in recurrent state, and information used for decisions.
- Distinguish physiological need from intrinsic reward, extrinsic reward, and the
  representation-learning objective. Specify where each enters the model.
- Measure emergence across learning checkpoints and runtime trajectories separately.
  Assess robustness, uncertainty calibration, replication, and held-out behavior.
  Decoding and embedding geometry alone do not establish a behavioral mechanism.
- Prefer the simplest model that distinguishes competing explanations. New worlds
  and architecture additions must resolve a scientific question or supply a necessary control.
- A scientific claim about animals requires comparison with animal evidence and
  predictions that can fail. Exploratory artificial-agent studies remain useful,
  with their scope stated explicitly.

Keep the original [follow-up specification](map_dynamics/docs/RESEARCH_SPEC.md) as a
historical source. The maintained [design record](map_dynamics/docs/decisions/perception_rearing_policy.md)
and research program contain amendments. Do not overwrite historical failures or
claim that an executed simulation validates an animal mechanism.
