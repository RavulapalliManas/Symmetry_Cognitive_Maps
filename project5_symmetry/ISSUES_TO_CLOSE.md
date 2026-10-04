# Issues to close: symmetry paper

Written 2026-10-02. Manuscript: `Report/elife/main_best.tex` at commit `1c15f007`. I did not edit
it. Line numbers refer to that file. Evidence files are in `scratch/writing_audit/` and
`scratch/rewrite/` (ledger: `scratch/rewrite/LEDGER.md`).

Severity:
- **S1 Claim:** a stated claim is wrong, untested, or overstated. Fix before bioRxiv.
- **S2 Number:** a stated number does not reproduce.
- **S3 Literature:** a reviewer will raise it.
- **S4 Clarity:** structure, terms, length.
- **S5 Housekeeping.**

Tags: [MEASURED] I ran it. [SOURCED] fetched source, quote recorded. [INFERRED] my reasoning.

---

## S1. Claims

### C1. The theorem's core is published, and the paper does not cite it
- **Where:** Theorem, 249-263. Introduction, 106-109. Discussion, 1149-1156, including "computed
  here not by an explicit bisimulation metric but as the by-product of a network trained only to
  predict".
- **Evidence:**
  - [SOURCED] Nguyen et al. 2023 (CoRL), Lemma 1: "Pr(gs|gh) = Pr(s|h)". When g leaves every input
    unchanged, gh = h, and the paper's theorem follows in one line [INFERRED].
  - [SOURCED] Zhang et al. 2019 (arXiv:1906.10437): "learns approximate causal state
    representations from RNNs trained to predict subsequent observations", with "equivalence to
    bisimulation".
- **Options:**
  1. State the theorem as a corollary of Nguyen Lemma 1. Cite Zhang 2019 and Shalizi & Crutchfield
     2001. Delete "computed here not by an explicit bisimulation metric...".
  2. Move the proof to Methods.
- **Ready:** BibTeX for all four sources is in `scratch/rewrite/new_refs.bib`.
- **What is still new:** that trained networks reach the bound, and which subgroup sets it.

### C2. "Equivariance, not information" contradicts the paper's own lines 413-415
- **Where:** 32, 110, 372 (heading), 375, 399 (caption), 775, 793, 859.
- **Evidence:**
  - Lines 413-415 say parity's bit "is informative about orbit phase", and axis's bit "carries none".
  - The relevant quantity is the information about which copy the agent is in. It is 0 bits for
    *axis* and 1 bit for *parity* [INFERRED; two cold readers and the literature agent agree].
- **Fix:** say "not how much the signal tells about heading, but whether it changes under the
  symmetry; equivalently, whether it carries any information about which copy the agent occupies".
- **Alternative:** keep the slogan, and define "information" as heading entropy at first use.

### C3. The explanation of the residual above chance is untested, and probably impossible as stated
- **Where:** 1156-1161 ("the residual can only be the network's finite-training approximation"),
  and 1490-1491.
- **Logic** [INFERRED]: if the inputs are identical along a trajectory and its mirror image, a
  deterministic network gives identical states for any weights. Training cannot create a
  difference. Something else breaks the symmetry. Untested candidates:
  - the finite sample of histories that reach x and its partner
  - hidden-state noise during data collection
  - an input asymmetry that the bound computation does not see
- **Options:**
  1. Run E1.
  2. Without E1, replace the sentence with "the source of this residual is not identified".

### C4. The reconstruction control is an identity task
- **Where:** 626-638 ("It is what a fixed architecture does because the objective is prediction"),
  abstract 37-39, Table 5, and the invariant "objective-driven, not architectural".
- **Evidence:** in `utils/Architectures.py`, `pRNN_th` uses `predOffset=0`. At k = 0 the target is
  `obs[t]`, and `obs[t]` is part of the input at step t. [INFERRED from code; I did not trace the
  time alignment inside `thetaRNNLayer`.]
- **Consequence:** a task that needs no memory and no heading will not use heading. The result
  supports "an objective without memory does not fold selectively". It does not support "prediction
  specifically".
- **Options:**
  1. State this as a limitation. Narrow the claim to "an objective that needs memory of the path".
  2. Run E0, then E3.

### C5. Raju et al. 2024 is misread
- **Where:** 1161-1166. Table 7, CSCG row (1199-1201).
- **Evidence** [SOURCED, Europe PMC]:
  - Fig. 4B: the model "was first trained on a layout comprising two visually identical rooms in
    the same orientation". The repetition in rotated rooms is a transfer test.
  - Fig. 4C: "when we retrained the CSCG in the layout with asymmetric connectivity, we observed
    that the place field repetition disappeared".
- **Fix:** describe it as a transfer test. Correct the Table 7 entry "no: repeats in both without a
  compass".

### C6. "Symmetry-induced MDP homomorphism" is the wrong label
- **Where:** 1149-1156.
- **Reason** [INFERRED; the literature agent and I agree]: the rotation is a symmetry of the
  underlying MDP under every compass. So this label predicts a fold under *full* and *parity* too,
  and the data reject that.
- **Fix:** use causal states (Shalizi & Crutchfield 2001) or trace equivalence (Castro et al.
  2009). Name the observation model, with the heading signal, as what sets the equivalence.

### C7. The prior k-sweep in the model you build on is not cited
- **Where:** 626-638. Abstract line 39 ("One step of prediction recruits the compass").
- **Evidence** [SOURCED, Levenstein et al. 2024, v2]:
  - "only sequential networks trained with speed and head direction (HD) formed a cognitive map"
  - "an attractive manifold ... only emerged in networks trained to predict at least two time-steps
    of masked observations"
- **The difference:** their k counts masked steps. Ours is the rollout horizon of `pRNN_th`, and
  the metrics differ. This is not a contradiction [INFERRED].
- **Fix:** cite their Fig. 3e and state the difference in one sentence.

### C8. A Methods sentence contradicts the paper's own data
- **Where:** 1473-1476: "recovering a folded coordinate from an unfolded code requires a nonlinear
  map".
- **Evidence** [MEASURED, `phase_full_n10.csv`, n = 10 per cell]: in C₂, linear within-copy R² is
  0.916 under *full* and 0.878 under *parity*.
- **Fix:** delete the clause. This fact also matters for E2.

### C9. Calton et al. 2003 is cited selectively
- **Where:** 996-1010 (lesion reconciliation). Table 6, rows 1249-1266.
- **Evidence** [SOURCED, Europe PMC]:
  - The title is "Hippocampal place cell instability after lesions of the head direction cell
    network".
  - The lesions degraded "outfield firing rate, spatial coherence, and information content".
  - After postsubicular lesions, fields "shifted unpredictably between sessions".
- **Fix:** state the degradation and the instability. Limit the reconciliation claim to repetition
  and field multiplication.

### C10. "Map and replay are one variable" is stronger than the evidence
- **Where:** 41-42 (abstract), 684 (heading), 705-716.
- **Evidence:** the two readouts move together across k and encoding. A cold reader objected that
  co-variation does not make one variable.
- **Fix:** say "folded maps replay less; both change with the same manipulations".
- **Alternative:** keep the claim and add a manipulation that could separate the two. The paper has
  none now.

### C11. The fit to rats is overstated in places
- **Where:** the abstract and Introduction say the account "explains" the rodent data. The cue
  sweep (Discussion 1300-1318, Table 6) found no rate-based partial repetition.
- **Fix:** say "reproduces repetition and the lesion direction; repetition is more complete than in
  rats".

### C13. The SI topology captions rest on a readout that fails ground truth (found 2026-10-02)
- **Where:** SI Fig. 4 caption (supplementary.tex ~100-104) says persistent homology "does not
  recover the arenas' loop topology". SI diffusion caption (~121-122) says "a single loop is
  recoverable but higher-genus topology is not". The two sentences disagree.
- **Evidence:** `b1_readout_groundtruth.csv`. The PCA-6 readout behind `tda_topology.csv` is right
  in 15/45 ideal codes of known b1, and reads a loop on the open square in 9/9. Spectral-6 is right
  in 44/45, including b1 = 2 on theta and figure-8 (18/18).
- **What survives:** on trained networks, Spectral-6 (`topology_robustness.csv`, n = 4 per arena)
  is right on open 4/4 and annulus 4/4, but on theta 1/4 and figure-8 1/4. With a readout that
  recovers b1 = 2 on ideal codes, the higher-genus failure belongs to the networks. So the
  diffusion-caption sentence holds; the Fig. 4 sentence should cite the Spectral-6 result, not PCA-6.
- **Fix (yours to approve):** reword the Fig. 4 caption to match; add one Methods line on the
  ground-truth calibration. The developmental-order null (Limitations, main ~1297) rests on
  decodability, not on b1, so it is unaffected.

---

## S2. Numbers

| ID | Where | Paper | Recomputed | Source | Fix |
|---|---|---|---|---|---|
| N1 | Limitations 1336-1338, omnidirectionality, C₁/*full* | mean 0.56, median 0.64, 35% | 0.586, 0.632, 36.3% (n = 10) | `orphan_metrics.csv` [MEASURED] | Replace |
| N2 | Table 6, 1291: "gridness ≤ 0.08" | ≤ 0.08 | max 0.083 over 28 full-compass nets | `orphan_metrics.csv` [MEASURED] | "maximum 0.08" (rounded) or "≤ 0.083" |
| N3 | Fields per unit, 824: 1.78 | 1.78 | not re-checked; HANDOFF §4 says `field_stats.csv` 1.781 vs `cell_properties.csv` 1.746 | HANDOFF | Pick one source and name it |

**Resolved, no text change:** the handoff's §3 alarm about the Fano factor (1.157) and
omnidirectionality (0.345) was a scope mismatch. Those are means over all 112 networks. The paper
reports the C₁/*full* baseline, where the Fano factor is 0.649 [MEASURED]. Update `HANDOFF.md` §3.

All front-matter numbers used in the draft rewrite reproduce: 33 rows in
`scratch/rewrite/front_numbers.csv` [MEASURED].

---

## S3. Literature a reviewer will raise (not cited now)

| ID | Source | Why it matters | Status |
|---|---|---|---|
| L1 | Nguyen et al. 2023; Zhang et al. 2019; Shalizi & Crutchfield 2001 | See C1 | SOURCED; BibTeX ready |
| L2 | Kaba & Ravanbakhsh 2023 (Curie's principle) | The matched-bit test is a test of this principle in a network that is not equivariant by construction | Agent-verified |
| L3 | Cheng, Overington & Jeffery 2024 | Two rotationally symmetric boxes told apart by odour: "no place cells rotated their place fields"; most remapped, some repeated | SOURCED; BibTeX ready |
| L4 | Sharp, Kubie & Muller 1990; Keinath et al. 2017 | Intact animals in symmetric arenas mostly pick one orientation (13 of 18 cells kept one field; maps rotate 0° or 180° after disorientation). The paper must separate this, called anchoring, from a fold | Agent-verified; Keinath already cited in Outlook |
| L5 | Jacob et al. 2017 | First report of bidirectional retrosplenial head-direction cells. These resemble the axis bit | Agent-verified |
| L6 | Farooq & Dragoi 2024 | Sphere-reared rats map opposite track ends more alike; reversed in 4 days; "not due to deficits in directional coding" | SOURCED; BibTeX ready |
| L7 | Littman, Sutton & Singh 2002 (predictive state representations) | ML reviewers will expect it next to causal states | Not verified |

Verified BibTeX: `scratch/rewrite/new_refs.bib` (7 entries) and
`scratch/rewrite/LIT_CHECK_development_stake.md` §3 (40 entries).

---

## S4. Clarity and structure

| ID | Issue | Measure | Where |
|---|---|---|---|
| W1 | Too long for eLife | Abstract 329 words (eLife: "normally 150-200"); main text 11,294 (eLife suggests ≤ 5,000); Discussion 5,007 | whole paper |
| W2 | Motivation missing from the Introduction | Stakes and the method's value appear only at 945, 1364, 1402. Motivation scored 3 of 5 in all six cold reads | Introduction |
| W3 | Central terms undefined | "fold" 174 uses, never defined; "repetition" score defined nowhere; "orbit-phase"; G | from line 38 |
| W4 | One input, three names | "compass" 122, "head-direction" 39, "self-motion" 25. Neuro reader: head direction is not a "self-motion signal" in their field | whole paper |
| W5 | Dangling references | "permutation test above" (1489); "(Methods)" for the cue sweep (1308); "a later section" (279, 291, 302); "Experiment 0" result (1493) absent from Results; cue sweep reported in Discussion (1300-1318), not Results | as listed |
| W6 | Paragraphs too long | 7 Discussion paragraphs over 300 words, longest 456 (1144); Limitations Flesch score 11.9 | Discussion |
| W7 | Performed-honesty phrases | 20 found, for example 703 "unflattering", 1034 "we say approximately and mean it", 1393 "and we say so" | 179-1393 |
| W8 | "Ceiling" wording | 1/|G| equals chance for a |G|-way decoder; for *axis* in C₄, 0.5 is a ceiling, not chance | 427-441 |
| W9 | Title | 27 words, two clauses, ambiguous "it" | line 11 |
| W10 | Replay missing from the Introduction | 0 hits in lines 51-137, but replay is in the abstract | Introduction |

A draft of a new abstract (198 words) and Introduction is in `scratch/rewrite/draft_v3_front.tex`.
It needs one more revision once you settle C2, C4 and C10.

---

## S5. Housekeeping

- **H1. The PDF may be stale.** It was built at 16:08 on 15 July, and the TeX was committed at
  17:45. Not rebuilt.
- **H2. Three author names in `references.bib` are wrong:**
  - `langston2010`: "Bjaalie" should be "Bjerknes".
  - `rich2014`: "Liaw, Hue-Pei" should be "Liaw, Hua-Peng".
  - `keinath2017`: "Alexandra T." should be "Alex T.".
- **H3. Validation-suite holes from HANDOFF §4, not re-checked:** `test_compass_symmetry.py` uses
  single-unit synthetics, `rot_gain` has no null, and the test uses the same formula as the analysis.
- **H4. `origin/gen_stud` has 10 unmerged commits** from 10-12 May (epsilon sweep, RunPod runner).
  Archive or merge it.
- **H5. The 112 checkpoints are only on the Crucial X6 drive.** cpu-angad holds none and has 27 GB
  free [MEASURED 2026-10-02].

---

## Experiments: plan before running

Order is by information per unit of time. Each experiment declares its predictions now, before any
data.

### E0. Code check: is k = 0 an identity task? (free; do first)
- **Settles:** C4, before any GPU is spent.
- **Method:** trace the time alignment of input and target in `thetaRNNLayer` and `pRNN_th` at
  k = 0, and confirm with a two-step toy input.
- **Prediction:** the target at step t equals the input observation at step t.

### E1. Mirror-trajectory test (minutes, CPU)
- **Settles:** C3.
- **Method:**
  1. Take one trained *axis*/C₂ network and one *full*/C₂ network.
  2. Generate 200 trajectories. Build each mirror: position x goes to its half-turn image, heading
     h to h + 180°, with the same egocentric actions and speeds.
  3. Turn noise off. Start both trajectories from the same hidden state.
  4. Record the largest difference between the two hidden-state sequences.
- **Predictions:**
  - *axis*: difference 0 to float precision, if the inputs are identical.
  - *full*: difference greater than 0.
- **If *axis* gives 0:** the residual comes from sampling or the decoder. Next, decode on matched
  mirror pairs; the expected accuracy is 0.5.
- **If *axis* does not give 0:** find the asymmetric input (renderer, start state, initial hidden
  state).
- **Needs:** two checkpoints, or two retrained networks.

### E2. Generalization probe (CPU, a few hours)
- **Settles:** whether folding has a benefit, which caution 2 requires before any claim.
- **Method:**
  1. Freeze each network. Collect hidden states.
  2. Train a readout on positions in one copy and test on the partner positions.
  3. Run three tasks:
     - (T1) within-copy position (regression)
     - (T2) a goal at both partners, which tests transfer
     - (T3) a goal in one copy only, which tests discrimination
  4. Use three readouts: ridge, kNN, and MLP.
  5. Draw learning curves over 5% to 100% of training positions.
  6. Cover arenas C₁, C₂ and C₄, all 4 encodings, n = 10 networks each.
- **Baselines (required):**
  - a readout on the raw inputs (views and heading)
  - a readout on an untrained network with the same architecture
- **Predictions:**
  - Folded maps: full transfer, chance discrimination. This is forced, so it is a check, not a
    finding.
  - Unfolded maps: transfer R² of 0.8 or more, predicted from the within-copy R² of 0.88-0.92
    [MEASURED]. This is exploratory and could fail.
  - Unfolded maps: high discrimination.
- **Kill risk:** if unfolded maps transfer as well as folded ones, then "folding has a benefit" is
  false. The finding becomes: predictive maps build a shared within-copy coordinate, and the fold
  removes only the which-copy signal. Run this before rewriting the Results narrative.

### E3. A non-predictive objective that needs memory (GPU retraining)
- **Settles:** C4, if you want the stronger claim.
- **Method:** two objectives, for C₂ × 4 encodings × 6 seeds = 48 models:
  1. delayed reconstruction: target o(t-d), d = 1 and 3
  2. masked current view: the view at step t is hidden from the input, and the target is o(t)
- **Predictions:**
  - If the fold depends on prediction specifically, there is no *axis*/*parity* split under these
    objectives.
  - If the split appears, the claim becomes "an objective that needs memory of the path".
- **Cost:** retraining on a GPU. On an RTX 5090, one model-step took 0.90 ms inside a vmap ensemble
  (memory note, measured 2026-07-10). That suggests about 1 hour for 48 models × 80,000 steps
  [INFERRED; L40S speed not measured].

### E4. Anchoring or folding with a learned compass (CPU)
- **Settles:** L4. It is the closest link to animals in symmetric enclosures.
- **Question:** with a heading signal the network must anchor itself (angular-velocity input), does
  the map fold? Or does it pick one of the two orientations per episode, as rats do (Keinath 2017)?
- **Existing data:**
  - The learned compass folds on average: C₂ phase 0.526, n = 10.
  - "Experiment 0" shows within-episode phase decodable early (0.66-0.74), then decaying.
- **Method:** for each episode, estimate the orientation, then test whether it is consistent within
  the episode and bimodal across episodes.
- **Predictions:**
  - Anchoring: consistent within episodes, two modes across episodes.
  - Folding: no per-episode orientation.
- **Needs:** the learned-compass checkpoints.

### E5. Fresh-seed replication (GPU), only if the drive stays unavailable
- **Method:** retrain the C₂ set (4 encodings × 10 seeds) and the learned-compass C₂ set.
- **Check:** Table 2 must reproduce, with *axis* about 0.55 and *parity* about 0.96.
- **Value:** it is also a robustness test across new seeds, and it supplies checkpoints for E1, E2
  and E4.

### Compute plan
- **With the drive:**
  1. Copy the 112 checkpoints to cpu-angad (size unknown until mounted; 27 GB free).
  2. Run E0, E1, E2 and E4 on CPU.
  3. Rent a GPU only for E3.
- **Without the drive:**
  1. Rent one L40S spot instance.
  2. Run E5 and E3 on it.
  3. Run E1, E2 and E4 on the fresh checkpoints.

---

## Decisions that are yours

1. Title.
2. C4: state the limitation, or run E3.
3. C10: soften "one variable", or keep it and design a test.
4. Which Results move to the supplement. My proposal:
   - Move: mixed selectivity, isometry details, the population-metrics paragraph, the field-size
     digression.
   - Move into Results: the cue sweep.
5. Approve the factual fixes: C5-C9, N1-N2, H2.
6. Compute: the drive, or an L40S.
