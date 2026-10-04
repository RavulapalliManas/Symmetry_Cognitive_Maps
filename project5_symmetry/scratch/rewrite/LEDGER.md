# Rewrite ledger — motivation, abstract, density

Started 2026-10-01. Source of truth: `Report/elife/main_best.tex` at commit `1c15f007`.
Audit that started this: `scratch/writing_audit/` (script, per-block CSV/JSON).

## Last
- Writing audit done (density, flow, voice). Key numbers in `scratch/writing_audit/audit_main_best_current.json`.
- Diagnosis: the Introduction denies a position the Discussion concedes the field has left (lines 61-62 vs
  1170-1173); stakes and the method's value live only in the Discussion (lines 945, 1364, 1402);
  abstract has no "why" sentence, 329 words.
- Launched: literature check for framing 2 -> `LIT_CHECK_framing2.md`.
- Launched: cold-read baselines on the current title+abstract+intro -> `coldread_baseline_ml.md`,
  `coldread_baseline_neuro.md`. Input: `coldread_baseline_input.tex` (lines 11-12, 21-137).

- Cold read, ML reader, DONE (`coldread_baseline_ml.md`). Baseline scores (1-5): motivation 3,
  method's role 2, density 2, abstract 2. No sentence states stakes or why a trained network is
  needed. Raised: conditional-MI objection to "equivariance, not information"; "1/|G| ceiling"
  reads as a floor; "fold" used in two senses in the abstract; first abstract sentence contradicts
  the radial result; "usually read as a limit" suspected strawman; PSR / causal-state lineage absent.
  Its "not cited" list is partly wrong: Ravindran, van der Pol, Ferns, TEM, CSCG are cited at
  Discussion lines 1152-1167 (it saw only the front). Not in the bib: PSR, causal states, DeepMDP,
  DBC, CPC, Higgins, Cohen, Recanatesi, Gornet (stem search).
- Cold read, neuro reader, DONE (`coldread_baseline_neuro.md`). Same scores: 3 / 2 / 2 / 2.
  Converges with ML reader on: no stakes sentence, no reason for a model, replay absent from intro,
  "usually read as a limit" uncited foil, abstract overloaded, p without test or n, line 115-117
  invariant-compass claim backed by a no-compass number. New: (a) the hook that would make it read on
  is buried: single-cell symmetry measures report a fold in C1 where none is possible; (b) "what does
  the model add to Harland 2017?" is unanswered; (c) two-rooms argument fails for a path integrator
  that knows its start (rats walk the corridor); (d) "HD is not a self-motion signal" in neuro usage;
  (e) model folds almost completely, rats only partly: abstract and intro disagree on fit; (f) intro
  never maps model arenas onto the rodent compartments; (g) "once under C2, four times under C4"
  count is inconsistent; (h) title is two titles, ambiguous "it".
- Added Q5 (term "fold") and Q6 (PSR, causal states, conditional-MI objection) to the lit agent.

- Lit check DONE (`LIT_CHECK_framing2.md`; 46 of 50 sources verified by the agent). I re-fetched
  and confirmed 4 load-bearing items myself on 2026-10-01:
  - Nguyen et al. 2023 CoRL, Lemma 1 "Pr(gs|gh) = Pr(s|h)" (arXiv HTML 2408.14336). Our theorem
    is a one-line corollary when g acts trivially on the inputs. Not cited.
  - Zhang et al. 2019 arXiv:1906.10437: RNNs trained to predict subsequent observations approximate
    causal states (coarsest partition of histories), with equivalence to bisimulation. Not cited.
    Kills "computed here not by an explicit bisimulation metric but as the by-product..." novelty.
  - Raju et al. 2024 (Europe PMC XML): Fig 4B "first trained on ... same orientation"; Fig 4C after
    retraining with asymmetric connectivity "the place field repetition disappeared". Manuscript
    line 1163-1164 and Table 7 CSCG row misread this. Factual correction needed.
  - Levenstein v2 Fig 3e: masked pRNNs, k=0/1/2-6 x three action codes; map only for k>=2 with
    speed+HD. Our k is pRNN_th rollout horizon (utils/Architectures.py:182-223, theta rollout of
    k+1 targets) and our metric is orbit-phase decoding: not a direct contradiction, but must be
    cited and the difference stated.
  - Also (agent, INFERRED, I agree): SR sentence line 89 wrong for tabular SR (rows permuted, not
    identical); "symmetry-induced MDP homomorphism" label imprecise (rotation is an MDP automorphism
    under every compass); conditional-information objection correct, abstract contradicts 413-415.
  - Still new in what was checked: G identified as the subgroup the self-motion encoding leaves
    unchanged, measured in a trained net; matched-entropy test (cite Curie's principle, Kaba &
    Ravanbakhsh 2023); measured 1/|G| saturation; fold-specific autoencoder result; biology
    reconciliation (no source tests invariance vs information).
  - Consequence: framing 2 (theory leads) is weaker than when chosen; the theory core is known.
    Proposed D1 revision put to user.

- Program context (user, 2026-10-01): this paper is the foundation of a larger program on how
  learned representations change (generalization, robustness, others) across arenas with
  different symmetry, building toward lab-reared animals in symmetric enclosures versus animals in
  natural environments (for example forests). Framing must make this paper the first result of
  that program without claiming what it has not tested.

- 2026-10-02: contract written (`CONTRACT.md`). Front-matter numbers recomputed from CSVs
  (`recompute_front_numbers.py` -> `front_numbers.csv`, 31 rows): all reproduce.
- HANDOFF §3 "disputed numbers" alarm RESOLVED as a scope mismatch: 1.157 / 0.345 are means over all
  112 networks; the paper reports the C1/full baseline, where Fano = 0.649 (paper 0.65, OK) and
  gridness max = 0.083 (paper "+0.08" OK; Table 6 "<= 0.08" is false by 0.003). Omnidirectionality
  does NOT reproduce exactly: mean 0.586 (paper 0.56), median 0.632 (paper 0.64), pairs > 0.8 36.3%
  (paper 35%). Lines 1337-1338 need the recomputed values (user's call; direction unchanged).
- Draft v1 -> v2 (`draft_v2_front.tex`; v1 kept). v2: abstract 200 words (was 329), Introduction
  1,135 words (was 1,147), longest paragraph 209 (was 344), symbols/100w 1.06 (was 1.74), 0 em-dashes,
  0 AI-vocab hits, all numbers traced, all cite keys resolve except TODO-dev, TODO-lab.
  Intro target of ~900 words MISSED after 3 attempts; target questioned: the body (Discussion 5,007
  words) is where the cut belongs.
- New bib entries: `new_refs.bib` (zhang2019causal, nguyen2023equivariant, shalizi2001computational,
  montufar2014number).
- Running: cold reads of v2 (ML, neuro); development-stake lit check.

- Cold read v2, ML reader, DONE (`coldread_draft_v2_ml.md`): motivation 3, method 3, density 2,
  abstract 3 (baseline 3/2/2/2). Defects to fix in v3:
  (a) CONTRADICTION in my draft: para 4 says theory forces the merge unless a signal changes under the
      symmetry; para 5 says theory does not settle which property separates. Fix: theory gives only
      the necessity direction; the open question is the other direction (does a learner use a signal
      that could separate, from as little as one bit) and which objective makes it.
  (b) 0.552 is forced by construction (identical inputs -> identical states for ANY weights); it is a
      check, not a finding. Findings that could have failed: 0.955 separation, C1 null, C4 levels
      reached, reconstruction ignores an available signal.
  (c) SCIENCE FLAG: if inputs are identical along mirrored trajectories, a deterministic RNN gives
      identical states, so the paper's "finite training" explanation of the 0.552/0.275 residual
      (Discussion ~1156-1161, Methods ~1490) cannot be right as stated. Cheap test: feed one
      trajectory and its rotated image to a trained axis/C2 network, compare hidden states. Not run.
  (d) "chance level those symmetries set" wrong for axis in C4 (0.5 is the level for the half-turn,
      chance is 0.25); give spread and direction (0.552 above, 0.482 below).
  (e) Term rotation in my draft: merge / fold / repeat / share one map / collapse / tell apart.
      "Opposite maps" undefined. Signals never described concretely (axial vs polar bit).
  (f) Corridor-trace sentence belongs in Results/Limitations, not motivation.
- Waiting for neuro cold read before revising v3 (one revision round, both readers' triggers).

- Cold read v2, neuro: 3/4/3/3. Both v2 readers: the open question is answered (para 2 intuition,
  para 4 theory) before it is asked. Neuro: Calton citation selective; "no animal can be given this
  pair" too strong (cue manipulations, bidirectional cortical HD cells); single-cell false positive
  should be the stake; title "decides" overclaims (objective decides too).
- Dev-stake lit check DONE (`LIT_CHECK_development_stake.md`, 29 of 34 sources used). No source
  supports "lab-reared and wild maps differ because enclosures are symmetric" (S7 partly; S6 not
  found for symmetry as a variable). Rearing effects partial and reversible (Farooq & Dragoi 2024;
  Ulsaker-Janke 2023). Main session re-checked farooq2024, cheng2024 and Calton 2003 abstract.
  Agent's 5th Farooq quote did not match my fetch: not used. Bib defects reported: langston2010
  author "Bjaalie" should be "Bjerknes"; rich2014 "Liaw, Hue-Pei" should be "Liaw, Hua-Peng".
- Draft v3 (`draft_v3_front.tex`): forced half (theory) then open half (will a learner use a
  signal it could, from one bit; objective); signals described concretely; stake = single-cell
  measurement + development (langston2010, wills2010, farooq2024, muller1987, cheng2024); model as
  computational counterpart of controlled rearing (Wills 2010 call). Skaggs 1998 not cited for
  repetition (manuscript says partial remapping). Abstract 198 words; Introduction 1,341 words
  (target missed a fourth time, stopped cutting: stakes and definitions were reader requests).
  Checks: numbers traced (33 rows), 18 keys resolve, refs resolve, 0 em-dash, 0 vocab hits,
  "compass" 0. Cold reads of v3 running.

- Cold read v3, neuro: 3/4/2/3 (v2 was 3/4/3/3). Motivation still 3 after three drafts. Triggers:
  (a) the "amount of information" alternative reads as a straw man (no one argues it, no citation);
  (b) stake paragraph's development half lists facts with no consequence; (c) missing sentence: the
  Harland lesion result has two readings no animal experiment can separate; (d) "0.552 as theory
  requires" contradicts "each could have come out otherwise"; (e) 13 numbers in the results
  paragraph; theory paragraph stacks three formal ideas; (f) causal-state sentence seems to conflict
  with 0.955 (futures must include movement signals, say so); (g) translated rooms: path integration
  (Fuhs) needs one clause back; (h) "limit" 0.25 exceeded by 0.275, "subgroup" undefined; (i) map
  the axis bit to bidirectional cortical HD cells (zhang2022, lachance2024).
  Candidate v4 hook (from (c), INFERRED, grounded in manuscript lines 998-999 and the in-silico
  lesion): Harland's lesioned cells lost spatial information (1.29 -> 1.05 bits/spike) AND
  repeated; is repetition a symptom of a degraded map or the loss of a symmetry breaker? Animals
  cannot separate these; the model can (matched bits; lesion: information loss symmetry-blind,
  -37.6% C1 vs -38.1% C4, folding only where symmetry exists). Replaces the straw-man alternative.
  Waiting for ML v3 read before v4.

- Cold read v3, ML: 3/4/3/3. Motivation = 3 in all six reads (v1-v3, both readers). STOP iterating
  wording (atomic-reasoning: three failed attempts -> question the design). Both v3 readers: the
  "amount of heading information" alternative is a straw man; stakes list facts, not consequences.
  ML extra: causal-state argument needs heading to be part of the action stream that conditions the
  future, and a symmetric start distribution; say why theory alone falls short (does a finite trained
  RNN reach the ideal partition: Result 2, MAE 0.031); heading has six names in v3; montufar cite
  judged off-target by the ML reader.
- SCIENCE FLAG (code-confirmed, INFERRED alignment): k=0 "reconstruction" = identity task. In
  pRNN_th, predOffset=0 and k=0 give target obs[t] while obs[t] is in the input at t
  (utils/Architectures.py restructure_inputs). Needs no memory or heading, so "ignores heading" is
  expected. A stronger control is a non-predictive task that still needs memory (e.g. reconstruct
  a masked or delayed view). User decision.
- S8 lit DONE: Sharp 1990 two-card cylinder: 13/18 cells one field, 3/18 paired fields; Keinath
  2017 CA1 maps rotate 0 or 180 deg after disorientation; Jacob 2017 bidirectional RSC cells; Skaggs
  1998 partial repetition, boxes aligned so sense of direction could not separate them; Frank 2004
  fields within one pass. Intact animals in symmetric arenas mostly pick one orientation: the paper
  must separate anchoring from folding. keinath2017 bib author "Alexandra T." should be "Alex T.".
- Proposed design change put to user: anchor the motivation on the Harland ambiguity (degraded map
  vs lost symmetry breaker), not on the straw-man "amount" alternative.

- 2026-10-02 discussion: user's main point = the fold matters because it sets what the map can be
  used for downstream (utility); likes stakes 1 (lesion reading), 2 (measurement), 3 (development);
  wants to test the generalization benefit of folding.
- MEASURED (phase_full_n10.csv, n=10/cond): in s2, linear domain R^2 is 0.916 (full), 0.878 (parity),
  0.918 (axis), while phase is 0.978 / 0.955 / 0.552. Unfolded maps hold a shared within-copy
  coordinate AND a copy signal. A strict transfer-vs-discrimination trade-off is therefore unlikely;
  the folded map's "benefit" may not be unique. Must test train-on-copy-A / test-on-copy-B directly.
- CONTRADICTION found: Methods ~1474-1476 says recovering a folded coordinate from an unfolded code
  "requires a nonlinear map"; the paper's own data give linear domain R^2 0.916 for full/s2.
  Add to step 2 list.
- Checkpoints: external drive not mounted on the Mac; CSV paths are /root/runs/... (remote).

- 2026-10-02: user: this paper is SEPARATE from the development program (next paper). Close this
  paper; make it robust; list every issue for the user to fix or redirect; plan experiments before
  renting a GPU. Consolidated list written to `project5_symmetry/ISSUES_TO_CLOSE.md`
  (11 claim issues, 3 number issues, 7 literature gaps, 10 clarity issues, 5 housekeeping;
  experiments E0-E5 with predictions declared). Paper text untouched.

- 2026-10-02 (later): user wants network-side analyses to tie the paper up for ML readers: why
  ~0.6 sRSA is good, why the manifold view matters (Gardner 2022), 1-2 utility experiments,
  generalization vs discrimination; strict boundary with the next paper. Plan written:
  `project5_symmetry/NETWORK_ANALYSES_PLAN.md` (A1-A2 calibration, B1-B2 manifold, C1-C2 utility,
  boundary table). Found: annulus-C2 arena (environments/topology_arenas_c2.py) built but never run;
  SI section "wake manifold has the topology of X/G" reports distances (geometry), not topology.
  sRSA (map_quality_groupB.csv): full 0.698/0.574/0.544 (C1/C2/C4), folded 0.161-0.369.

- 2026-10-02 DECISIONS (user): D6 compute = L40S. D4 = move little to the supplement. "Everything
  else go ahead": D5 approved (factual fixes C5-C9, N1-N2, H2), D3 soften replay, D9 run B1
  annulus test, D2 run E3 (L40S chosen). Still open: D1 title, D7 shuffled-information metric,
  D8 gen_stud. Master list: `project5_symmetry/MASTER_TODO.md`.

## Next
- User confirms the understanding summary.
- Read the literature check; fix the ping and the novelty statement against it.
- Write the Gate 0 contract (readers, denial, ping, nugget, ABT) and get sign-off.
- Draft abstract (150-200 words) and Introduction; rerun the cold-read test on the draft.

## Blockers
- HANDOFF §3 disputed numbers (Fano 0.65 at line 825; omnidirectionality at 1337-1338; gridness 0.08
  at 1291, 1326) are the user's decision. Do not polish those passages until settled.

## Decision log
| # | Date | Decision | Alternatives considered | Why |
|---|---|---|---|---|
| D1 | 2026-10-01 | Lead with the learned-maps question: what a map learned by prediction represents when places are observationally identical. Keep hippocampal readers as the second audience; animal data as validation. | Remapping question first (eLife neuro); cortical compass debate; split into two papers | User choice ("keep both, 2 is the main thing") |
| D2 | 2026-10-01 | Immediate target bioRxiv; journals next: eLife or PLoS Comp Biol. | NeurIPS/ICLR; decide later | User choice ("1 and 2 but for now goal is biorxiv") |
| D1-final | 2026-10-02 | Framing: symmetry of the agent's whole experience (what it sees, how it moves, what its movement signals report), not only arena geometry, decides what a map learned by prediction can tell apart. Geometry is one source of that symmetry. This paper is a starting point for how symmetry and geometry shape the development of representations. Known theory (causal states, invariant beliefs) is cited as the starting point; the matched-bit test and the animal data carry the novelty. | Theory first; remapping first; cortical compass; two papers | User correction (2026-10-02: "not just symmetry in terms of geometry ... as well as everything"; "important to understand ... symmetry and geometry impacts on development") plus lit check |
| D3-final | 2026-10-02 | Write to journal standard now (abstract 150-200 words; main text toward 5,000). | Keep bioRxiv long | User said "start / do this" after the summary; taken as go-ahead (INFERRED, not an explicit answer to D3) |
| D4 | proposed | "Fold" = the representation manifold folds onto itself: symmetry-related positions land on the same population state, so the manifold is a copy of X/G. Defined once at first use. "Coincide", not "closer": operational test is orbit-phase decoding at chance; geometric picture is fold ratio < 1. | Replace with an established term (aliasing, state aggregation); keep undefined | User's meaning (2026-10-01). Coincide-clause needed: axis/C1 pulls orbit-mates closer (cosine 0.811, lines 571-577) yet phase decodes at 0.971. Precedent check added to lit agent as Q5/C7. |
| D3 | proposed | Write to the journal standard now (abstract 150-200 words; main text toward eLife's suggested 5,000) so there is one rewrite, not two. | Keep bioRxiv long, cut later | Pending user confirmation |

## Invariants (SMVF §12) — every edit must keep
Claim strength and hedges, causal claims, theorem and Eq. 1 semantics, all numbers and citations.
Checklist: `REWRITE_INVARIANTS.md`.

## 2026-10-02 afternoon (execution)
- Branch close-paper; batches 1-2 applied (49 edits), compiles clean; hedges preserved.
- E0 confirmed identity task. A1 running. GPU_PLAN.md written; E3 = delayed reconstruction
  (masked-view rejected: it is one-step prediction).
- A1 partial: s1 ideal ~0.998, shuffle ~0, views 0.23-0.27, untrained 0.21-0.30 (trained full/C1
  0.683-0.698 from map_quality_groupB). Early s2: folded_C2 ideal ~0.33 at sigma 1.5.
- RETRACTION: I predicted the ideal place code would saturate well below sRSA 1; it scores 0.998.
  sRSA is rank-based and the Gaussian population kernel is strictly monotone in distance.
- A1 DONE (Report/data/srsa_reference.csv, 135 rows, n=5 seeds/cell): ideal 0.998; shuffle 0.000;
  views 0.239-0.252; untrained 0.242-0.258; folded ideal C2 0.327, C4 0.095. Full heading closes
  59% / 44% / 40% (C1/C2/C4) of the untrained-to-ideal gap. Folding alone drops an ideal code by
  0.671 (C2) and 0.904 (C4); trained full->axis drop in C2 is 0.349. Trained/matched-ideal ratio:
  s2 full 0.57, axis 0.69, const 0.64 -> sRSA loss under invariant encodings is the fold, not a worse
  map. Exceptions: const/C4 ratio 1.70 (above the folded-C4 ideal; network not fully C4-folded);
  C1 axis 0.369 / const 0.324 with no fold -> sRSA also penalises the partner pull-together.
- Data generation measured: 122 ms/trajectory, 3 KB compressed; 10k trajectories = 24 s on 50 cores,
  30 MB. Generate on cpu-angad, copy to GPU box.
- AWS: ap-south-1 G spot quota 0. us-east-2 quota 64 vCPU, g6e.xlarge spot $1.38/h; us-east-1 quota
  128, $1.84/h. Safety: 1 instance, max $2.00/h, auto-terminate after 12 h.
- gen_stud: 10,156 of ~10,250 changed files are checkpoints/TensorBoard/pickles (May sweep) + 5 junk
  (pycache, ~/.minimax-skills). Merge code and small results only.
- AWS 2026-10-02: L40S spot (g6e.xlarge, g6e.2xlarge) InsufficientInstanceCapacity in us-east-2
  (2a, 2b, 2c, any) and us-east-1. Nothing launched. Created: key pair symm-l40s (us-east-1,
  us-east-2; private key ~/.ssh/symm_aws_ed25519), security groups symm-ssh (us-east-2
  sg-067aede54b020adbf, us-east-1 sg-0eaf6d6ff46f0001d; SSH from 125.22.40.140/32 only).
  Prices: g6e.xlarge on-demand us-east-2 $1.861/h; g5.xlarge spot $0.40 (us-east-1d) to $0.53/h.
  Asked user: L40S on-demand (recommended) / A10G spot / wait.
- gen_stud merged into local main as 50da2f39 (code only; results trees and junk excluded); not
  pushed. No AI attribution in commits (user rule recorded in HANDOFF §6).
- J4 wrapper (experiments/run_annulus_c2.py) wiring checked; J5 (experiments/run_delay_recon.py)
  self-test 2/2 PASS. Data generation running on cpu-angad (tmux symm-data).
- L40S (i-07c280837979de177, us-east-2a, on-demand, launched 11:43 UTC, poweroff+terminate ~23:44 UTC).
  Run A (S=80) solo: compile 364 s, peak 22.4 GB, 136.2 ms/step steady (steps 1000-2000) = 1.70 ms/
  model-step; GPU far from compute-bound (~3 TFLOP/s INFERRED). Restarted for utilisation: NVIDIA MPS
  daemon on; p1 = run_annulus_c2.py s1=10 s2=10 s4=8 a2=6 (S=136, fresh seeds +20) -> runs/k5_main;
  p2 = queue q2.sh: j5_d1, j5_d3 (k=0, S=24 each), j2_learned (S=10), j3_comp (run_multi, S=16).
  Aborted run A kept as runs/j1a_aborted. 4 vCPU limit: concurrent compiles push load to 8.5 and
  briefly stalled SSH; no OOM (7/30 GB RAM).
- E1 on UNTRAINED networks (cpu-angad, 100 mirrored pairs, s2): axis mirrored inputs identical
  (views 0, encoded heading 0) and hidden states identical (max diff 0.0); paper-style orbit-held-out
  phase decoding = 0.570 on this network that carries NO phase information; mirror-augmented 0.500.
  full: hidden diff 5.6, orbit 0.690, mirror 0.694. => the 0.552 residual in trained axis nets is
  likely decoder leakage (trajectory identity across orbit folds), not network signal. Paper line
  ~436-441 ("residual is real signal rather than decoder bias") would then be wrong. Block (traj x
  orbit) scheme added; 3-seed x 3-mode sweep running (tmux symm-e1). Must confirm on trained nets.
- OOM 12:12 UTC (my error): S=136 main (37.7 GiB) + j5_d1 (6.6 GiB) exceeded 44.4 GiB usable. Kept
  as runs/k5_main_oom, runs/j5_d1_oom. Relaunched 12:16 as two lanes, <= ~36 GiB together:
  lane1 = j1_main (s1=10 s2=10 s4=8, S=112) -> j5_d1; lane2 = q2 (j5_d3 -> j2_learned -> j3_comp)
  -> lane2b j4_a2 (S=24). PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True added.
- E1 untrained sweep (partial, 4/9): axis orbit 0.575/0.554, block 0.490/0.497, mirror 0.500;
  const orbit 0.563, block 0.488; full orbit 0.696, block 0.596, mirror 0.697. Leakage confirmed on
  untrained nets: the paper's orbit-held-out decoder reads ~0.05-0.08 above chance from trajectory
  identity. Main phase table must be recomputed with the block scheme on trained nets.
- C1 probe validated on ground truth (ridge, frac 1.0): ideal unfolded code T1/T2 transfer fail
  (R^2 << 0), T3 0.989; ideal folded code T1 0.948, T2 0.994, T3 0.375.
- 12:34 UTC rates (log ms/step is CUMULATIVE from t0 incl. compile, run_hd_invariance.py:275; steady =
  difference of cumulative totals): j1_main S=112 265.6 ms/step (422 model-steps/s) concurrent with
  j5_d3 S=24 208.4 ms/step (115 model-steps/s). Solo run A was 587 model-steps/s. GPU 100%, 319 W,
  2505 MHz, 43.5/46 GB: power- and memory-bound. Poweroff scheduled 23:44:34 UTC.
- MY ERROR 12:39 UTC: to reorder lane 2 I SIGKILLed the q2.sh bash; its child j5_d3 (step 12000/80000)
  died in the same second. Kept as runs/j5_d3_killed (48 partial ckpts, <= step 10000). Then a
  `pkill -f "<pattern>"` inside `ssh '...'` matched the remote shell's own command line and killed it;
  the retry loop repeated that. Rules: never kill a queue shell whose child must live; use the
  `[r]un_...` bracket trick or a script file for pkill over ssh; make remote fix-ups idempotent.
- 12:47 UTC queues: lane1 = j1_main -> j5_d1 -> (lane1b) j3_comp; lane2 = q5.sh: j4_a2 -> j5_d3 (rerun)
  -> j2_learned. j4_a2 first so B1 cannot be cut by the poweroff. j4_a2_aborted = 1-min compile stub.
- B1 script (analysis/b1_winding.py) ground truth on cpu-angad: winding estimator PASS (ideal m=1,
  power share 0.662; folded m=2, share 0.941; cell-shuffled share 0.074). b1 readout (run_tda pipeline:
  PCA-6, cosine, Z_47, shuffle-null floor) FAILS: ideal open 18x18 square (true b1=0) reads b1=1 at
  PCA-6/10 x cosine/euclidean (4/4 settings); folded annulus reads b1=2 at the paper setting (PCA-6
  cosine), 1 at the other three. My row-shuffle negative was invalid (permuting rows leaves the cloud
  unchanged). => do not argue from b1 on place-like codes; check the paper's topology sentences.
- b1 readout calibration (analysis/b1_readout_groundtruth.py -> Report/data/b1_readout_groundtruth.csv,
  180 rows, n=9 ideal codes per arena): correct/45 PCA-6 15, PCA-20 40, Isomap-6 39, Spectral-6 44.
  B1 now uses Spectral-6 (declared before any a2 network data). b1_winding.py selftest 4/4 PASS
  (ideal m=1 b1=1; folded m=2 b1=1; label-shuffled share 0.074; open square spectral b1=0). Winding
  harmonic is NOT a loop detector (open square m=1, share 0.709): "winds twice" needs b1=1 AND m=2.
  Paper issue C13 added to ISSUES_TO_CLOSE.md (SI Fig. 4 caption rests on PCA-6).
- C2 (analysis/c2_td_discrimination.py): linear TD(0) value readout on frozen states, goal zone in
  room A; cross AUC (A goal vs B partner) and within AUC (positive control). Selftest first run FAILED
  the dose gate (noiseless codes give AUC 1.0 for any offset); redesigned with noise sd 0.05 and
  early evals -> 5/5 PASS: eps 0/0.001/0.003/0.01 -> cross AUC 0.487/0.491/0.524/0.716. The 0 vs
  0.001 step is within noise. Views baseline running (cpu-angad tmux symm-c2views).
- C2 views baseline (cpu-angad ~/symm/results/c2_td_views.csv, n=3 per arrangement): cross AUC
  translation 0.480-0.504, rotation 0.504-0.557; within AUC 0.81-0.94 (all reached). Memoryless
  inputs cannot tell the rooms apart; any discrimination in trained nets must come from path memory.
- A2 (analysis/a2_spatial_info_shuffle.py): per-unit Skaggs vs 1,000 circular shifts (>= 200 steps).
  Selftest 4/4 PASS: vectorized == metrics.spatial_information (4.2e-15); ideal 500/500 pass; folded
  500/500; unrelated positions 35/500 = 0.07 (nominal 0.05; the null runs a little liberal). ~100 s
  per network.
- E4 (analysis/e4_anchoring.py): pairwise-episode D = corr(same cell) - corr(half-turn cell).
  First selftest FAILED on consistency (NaN-overlap pairs scored as sign 0 = failures); fixed ->
  3/3 PASS: fixed frac_neg 0.0 cons 1.0; anchoring frac_neg 0.507 cons 1.0; folded |D| 0.008 cons 0.535.
- E3 gap: only delayed reconstruction (d=1, 3) is queued; the masked-current-view objective in
  ISSUES E3 is NOT run. Flag to user.
- 13:20-13:30 UTC: dry run of 6 analysis scripts on 4 real step-10000 j5_d3 checkpoints: all exit 0.
  E3 RISK: these delay-3 nets have sRSA 0.215 (below untrained 0.24-0.26, A1); delayed
  reconstruction may be solvable by a short buffer with no map. E3 gate: report map quality first;
  if sRSA stays at the untrained level, "no axis/parity split" is uninformative. Reruns move phase
  decoding by ~0.002 (BLAS nondeterminism): report 2 decimals. j5 ckpt meta does NOT record the delay;
  only the directory name (j5_d1 / j5_d3) does.
- experiments/post_training_pipeline.sh (cpu-angad; one CSV + log per command; xargs -P 8 x 4 threads)
  tested: j5 path 8 commands, 0 failed, 33 s; j1 path lists 57 commands on the test tree (129 on
  real j1). scratch/rewrite/fetch_job.sh (Mac, transport only) streams a finished job L40S -> Mac ->
  cpu-angad, checks ckpt_final counts, starts tmux pp_<job>. Refuses unfinished jobs (tested).
- L40S shutdown behavior changed terminate -> STOP (13:27 UTC): the 23:44 poweroff now keeps the
  150 GB gp3 root volume (~$12/month while stopped). Terminate by hand after the data is pulled.
- ~13:40-14:15 UTC: Mac public IP changed 125.22.40.140 -> 47.247.82.242; L40S SSH blocked (sg
  admits listed IPs only). Training unaffected. Added 47.247.82.242/32 to sg-067aede54b020adbf at
  14:15. The fetch watcher had read the outage as "not finished"; fetch_job.sh now exits 4 on an
  unreachable host. 14:16 rates: j1 269.1 ms/step, step 25000/80000, ETA 18:22 UTC; j4_a2 225.0
  ms/step, step 21000/80000, ETA 17:57 UTC.
- 2026-10-02 ~19:00 UTC B1 RESULTS (j4_a2, n=6 per encoding; cpu-angad ~/symm/results/j4_a2/b1v2_*.csv,
  phase_block_*.csv). PRE-DECLARED predictions:
  (a) Spectral-6 b1 = 1 on the 288-cell cloud: full 6/6, parity 5/6, axis 0/6 (b1 3-4), const 1/6
      (mostly 2) -> FAILED for the folded encodings.
  (b) winding harmonic 1 full/parity, 2 axis/const: full 2 (6/6), parity 2 (6/6), axis 2 (6/6),
      const 4 (6/6) -> FAILED. VALIDITY GAP in my estimator: post hoc mixed-code diagnostic shows a
      LIFTED code with 30% partner-shared component reads harmonic 2. My selftest had pure codes only.
  Paper's instrument (phase decoding) on the annulus: block scheme full 0.979-0.986, parity
  0.923-0.953, axis 0.488-0.498, const 0.488-0.498; orbit scheme axis 0.520-0.535, const 0.514-0.531.
  The fold dissociation replicates on a looped arena; orbit > block again (E1 leakage pattern).
  Post hoc: orbit-averaged (144-point) Spectral-6 b1 = 1 in axis 5/6, const 6/6. My hypothesis
  "noisy near-duplicate partners create spurious loops" TESTED AND REJECTED: ideal folded + noise
  (sd 0.01-0.05, partner sim down to 0.996) reads b1 = 1 in 9/9. Cause of the extra loops UNKNOWN.
  const quarter-turn similarity 0.858-0.878 (axis 0.585-0.623): const partly folds quarter turns too
  (square ring geometry is C4; landmarks are C2). Observation only, untested.
- 2026-10-02 ~19:05 UTC PHASE TABLE, fresh seeds 20-29 (j1_main, n=10 per cell; cpu-angad
  ~/symm/results/j1_main/phase_block_s{1,2}.csv). Orbit scheme (paper's decoder) replicates: s2 axis
  0.540 (paper 0.552), const 0.528 (0.552), parity 0.951 (0.955), full 0.974 (0.978); s1 all
  0.969-0.974. Block scheme (trajectories AND orbits held out): s2 axis 0.501 [0.496-0.510], one-sample
  t vs 0.5 t=0.39 p=0.703; const 0.502, t=1.26 p=0.238; orbit-block gap > 0 in 10/10 for both
  (Wilcoxon p=0.0020). s1 and parity/full: gap 0.007-0.012 or ~0. => C3 CONFIRMED on trained nets:
  the paper's "residual is real signal rather than decoder bias" (main_best.tex 431-437) is
  contradicted; under leakage-free CV the C2 fold is at chance. Text change needs user approval.
  Same question open for the two-room room decoder residual 0.515 (main 177, 195, 225): random-split
  decoder, likely the same trajectory-identity leak; untested.
- 2026-10-02 ~19:30 UTC, user challenged the residual finding ("my work was pretty robust"). Checks
  (cpu-angad ~/symm/results/checks/; analysis/phase_decoding_power.py):
  * E1 on TRAINED s2 axis nets 20-22: view/act/hidden diff 0.0 for mirrored paths (3/3); orbit decoder
    0.532/0.536/0.549; block 0.495/0.499/0.502; mirror-augmented 0.500.
  * Training-size control: orbit scheme with 25% training: axis 0.523-0.529 (full 0.539-0.544), const
    0.516-0.519 (0.524-0.530); block axis 0.499-0.501, const 0.500-0.505. Size explains ~0.01.
  * Power test 1 (inject signal along a random direction) FAILED AS A TEST: recovered at 0.999-1.000
    for every target; states are low-rank, a random direction is nearly noise-free. Miscalibrated.
  * Power test 2 (label noise on s1 axis/const nets 20-21, n=4): flip 0.446 (ceiling ~0.55): orbit
    0.515-0.522, block 0.505-0.514; flip 0.391 (ceiling ~0.60): orbit 0.561-0.572, block 0.529-0.544.
    => the block scheme has LOW power for a weak signal. "Block at chance" alone does NOT prove no
    residual. RETRACT that as the basis of the claim.
  * Sampling is C2-symmetric by construction: start cell uniform over passable cells, heading uniform,
    actions i.i.d. (environments/generate_trajectories.py:83, 94-96). With h(path) = h(mirror path)
    (measured), P(phase | h) = 0.5 exactly [INFERRED]: the best possible decoder is at chance; the
    0.54 is finite-sample memorization. The claim now rests on this, not on the block scheme.
- LEAK MECHANISM (analysis/leak_mechanism.py; cpu-angad ~/symm/results/checks/leak_mechanism.txt; s2
  data, 100 paths, 20,000 states): phase persistence along a path P(same phase) = 0.987 (lag 1),
  0.892 (10), 0.797 (25), 0.707 (50), 0.640 (100); mean share of a path's states in its majority
  phase 0.787. (Lag 150 printed NaN: the last path is truncated to fit 20,000 states; ignore.)
  Position-FREE codes: one-hot path identity -> paper's decoder 0.771 (~ majority share 0.787), block
  0.500; drifting 500-dim path fingerprint -> paper's decoder 0.871, block 0.483. The orbit-held-out
  decoder scores far above chance on codes that know nothing about position.
- User challenged "leakage" again. Alternative considered: real within-episode anchoring (per-episode
  sign), which the mirror test cannot exclude. E4 on j1 s2 nets (cpu-angad .../j1_main/e4_reference.csv,
  n=10 each): full med|D| 0.442-0.505, frac_neg 0.006-0.009, consistency 0.974-0.983 (fixed
  orientation); parity |D| 0.211-0.248, cons 0.785-0.826; axis |D| 0.085-0.108, frac_neg 0.496-0.504,
  cons 0.528-0.534; const |D| 0.107-0.117, cons 0.525-0.530. Ground truth: anchoring cons 1.0, fold
  cons 0.535. => axis/const do NOT anchor; folded within episodes too. Anchoring alternative rejected.
- 2026-10-03 04:00-04:45 UTC RESULTS PASS (analysis/summarize_l40s_results.py --root ~/symm/results on
  cpu-angad; all numbers below from its output or the named check):
  * E3 GATE FAILS: delayed reconstruction (k=0, d=1 and d=3, n=6 per encoding) sRSA 0.164-0.180 for
    every encoding incl. full (untrained 0.24-0.26; k=5 full in C2 0.561); phase block 0.500-0.506
    for every encoding incl. full. No map forms -> E3 cannot test whether the fold needs prediction.
    C4 must be narrowed. Methods "k=0 full-compass 0.536" = same decoder bias (orbit 0.544-0.545,
    block 0.505-0.506 here).
  * Two rooms replicate (n=8): translation room_gen 0.511, room_seen 0.509, repetition 0.997, within
    R^2 0.964; rotation 0.988 / 0.998 / -0.092 / 0.838. Path-held-out (analysis/room_decoding_block.py,
    checks/room_block): translation path_logit 0.497 (t=-0.89 p=0.40), path_knn 0.499, block 0.496.
    By dwell since room entry (paths held out): 0-2 steps 0.634 [0.595, 0.665] (Wilcoxon p=0.0078,
    all 8 > 0.5); 3-9 steps 0.518 (p=0.078); 10+ steps 0.493 (p=0.055). => the steady-state 0.515
    residual is path identity; a REAL transient room memory on entry (0.63) generalizes across paths.
  * C2 TD: rotation cross AUC 1.000, criterion in 3.5 episodes (range 1-8), 8/8; translation 0.499
    [0.474, 0.514], never (0/8); within-room control reached in 1-5 episodes in both; untrained nets
    never reach cross, within in 12-75 episodes.
  * C1 (ridge, 100%, n=10): axis T1 0.879, T2 0.952, T3 0.268; const 0.817 / 0.928 / 0.280; full
    -4.405 / -3.769 / 0.936; parity -0.510 / 0.170 / 0.897; ideal_folded 0.937 / 0.996 / 0.327. Folded
    T3 sits at the folded-code ceiling (~0.33). kNN learning curves are noisy (axis T2 0.271 at 10%,
    0.107 at 25%): NO clean learning-speed result. MLP readout unstable (R^2 down to -2e6): drop it.
  * A2: trained 0.995-0.998 of units beat the shuffle in every cell; UNTRAINED baseline 0.826-0.888
    (12 nets, checks/a2_untrained_*.csv). The pass rate is a weak metric. Median SI: trained full
    1.07-1.16, axis/parity 0.72-0.84, const 0.63-0.68; untrained 0.33-0.62.
  * E4 learned compass (n=10): med|D| 0.115, frac_neg 0.497, consistency 0.533 -> folds, does not
    anchor (same as axis 0.531, const 0.528). Phase orbit 0.539, block 0.504. sRSA 0.183.
  * E1 all trained (n=10 each): axis/const hidden diff 0.000, orbit 0.537/0.532, block 0.496/0.496,
    mirror 0.500; full/parity diff 3.97/3.74, all decoders 0.95-0.99.
- 2026-10-03 ~11:00-11:30 UTC, deeper read of yesterday's utility/generalization experiments (C1, C2):
  * C2 curves (existing): translation cross AUC 0.495-0.504 at every episode; within-room speed no
    difference (ep 2: 0.855 vs 0.746, Mann-Whitney p=0.87, n=8). Within-room value DECLINES under
    translation: peak 0.9996 -> final 0.9765 (drop 0.023 [0.002, 0.078], Wilcoxon p=0.0078) vs
    rotation drop 0.0023 [0.0003, 0.0052]; finals differ, Mann-Whitney p=0.0086.
  * C2 v2 (analysis/c2_td_discrimination.py + leak + cell-stratified dwell AUC; checks/c2v2). First
    dwell AUC was biased (memoryless folded code read 0.34 in bin 0-2: cell mix) -> stratified by
    local cell -> 0.500 exactly. Results n=8: value leak into room B: translation 1.001 [0.981, 1.032]
    (vs 1: p=1.0), rotation -0.092. Translation cross AUC by dwell: 0-2 steps 0.569 (Wilcoxon p=0.0156,
    7/8 > 0.5), 3-9 0.502 (p=0.84), 10+ 0.497 (p=0.55). Rotation 0.984 / 1.000 / 1.000.
  * Group-graded generalization (analysis/c1_group_transfer.py; paths AND orbits held out; selftest
    3/3 PASS on ideal unfolded / C2-folded / C4-folded codes). LEAK (goal in copy 0 spreading to copy
    k), checks/group_transfer: C4 arena n=8: const 0.976 / 1.011 / 1.001 (k=1,2,3); axis -0.000 /
    1.007 / -0.004; full -0.006 / 0.018 / -0.002; parity 0.209 / -0.049 / 0.083. C2 arena n=10: axis
    1.015, const 1.018, learned 1.015, full 0.001, parity -0.002. Annulus n=6: axis 0.991, const 0.989,
    full 0.015, parity 0.042. => generalization set = orbit of the heading input's invariance group.
  * TRANSFER R^2: C2 and annulus agree with leak (s2 axis within 0.954 / partner 0.953; full 0.965 /
    -7.43; RidgeCV run, checks/group_transfer_v2). C4 arena: within-copy CONTROL FAILED (Ridge alpha 1:
    axis -11.3, full -83.8; RidgeCV: axis -11.5, full -40.0, parity 0.10; per-net range ~+0.7 to -57).
    Not diagnosed; C4 transfer R^2 NOT used. MY ERROR: a quick summary read all v2 CSVs with the first
    file's (C2) header, dropping C4 columns 2-3; the transfer_0/1 values printed were correct.
- INTERFERENCE MECHANISM TESTED (2026-10-03 ~12:30 UTC; c2_td_discrimination.py --mask-room-b, checks/
  c2_maskB vs checks/c2v2, n=8 per arrangement). Prediction declared before the run: if room-B learning
  causes the within-room decline, masking it removes the decline. Translation drop 0.0231 [0.0023,
  0.0777] -> 0.0026 [0.0010, 0.0053] masked (smaller in 8/8, paired Wilcoxon p=0.0078); masked
  translation vs masked rotation (0.0039) Mann-Whitney p=0.40; final within 0.9765 -> 0.9971.
  Rotation masked 0.0039 vs unmasked 0.0023: masking does not reduce drift in general. => the cost of
  folding is interference from learning at look-alike places in the other room.
- U1 closed-loop navigation delegated to a subagent (analysis/u1_closed_loop.py, outputs
  ~/symm/results/checks/u1/) with ground truth first and full-encoding positive control.
- HD LESION -> VALUE LEARNING (2026-10-03 ~12:30-13:10 UTC; c2_td_discrimination.py --lesion-p, the
  'silence' lesion of lesion_compartments.collect_lesioned at test time; checks/c2_lesion vs c2v2;
  n=8 per cell). Predictions declared before the run (rotation loses room-specific value, translation
  unchanged). Rotation: cross AUC 1.000 (p0) -> 0.938 [0.522, 0.999] (p0.5) -> 0.521 [0.461, 0.602]
  (p1.0, criterion 0/8); leak -0.092 -> +0.070 -> +0.964 [0.827, 1.096]; within 0.997 -> 0.962 ->
  0.906 [0.701, 0.983]. Translation: cross 0.499 / 0.497 / 0.499; leak 1.001 / 1.002 / 1.004; within
  0.976 / 0.982 / 0.939. Rotation p0 vs p1.0 cross change -0.479 (paired Wilcoxon p=0.0078);
  translation +0.001 (p=1.0); interaction Mann-Whitney p=0.0002. CAVEAT: within-room value also drops
  under full lesion in both arrangements (general degradation); the cross/leak effect is rotation-specific.
- TIME COURSE (c2v2 curves, n=8): translation leak >= 0.9 by episode 1-5 (median 2) and ~1.0 to 1000;
  within peaks at episodes 8-675 then erodes to 0.9765. Rotation leak 0.20-0.30 over episodes 1-25,
  0.134 at 50, 0.041 at 100, below 0 from 200 (-0.092 at 1000): lifted maps generalize first, then
  discriminate.
- U1 CLOSED LOOP (subagent; analysis/u1_closed_loop.py; cpu-angad ~/symm/results/checks/u1/u1_networks.csv,
  outcome fractions re-computed by me from the CSV, q readout, 200 orbit-balanced episodes per net).
  Ground truth passed with the q readout (oracle 0.97 true; C2 quotient 0.49/0.49; C4 quotient 0.23 each);
  the logit readout FAILED the quotient checks (0.78 / 0.88 none) and was replaced (deviation, reported).
  true / 90 / 180 / 270 / none: s2 full 0.976/0/0.001/0.019/0.004 (n=10); s2 axis 0.489/0/0.489/0/0.021;
  s2 const 0.389/0.088/0.389/0.088/0.046 (PREDICTION FAILED: quarter-turn errors); s4 axis 0.490/0.000/
  0.490/0.000/0.020 (0 at 90/270 in 8/8); s4 const 0.230 x4, none 0.080; s4 parity 0.906/0.019/0.001/0.039.
  CAVEAT (load-bearing): untrained full-heading nets reach the goal 0.786 (s2) / 0.789 (s4): the task is
  solvable from the current view + heading, so U1 shows the INPUT symmetry in behaviour, not a learned
  map. A memory-dependent version (views blanked for part of each trial) is needed to test the map.
  Paired-goal test not run.
- U1b BLIND CLOSED LOOP (subagent; analysis/u1b_blind_loop.py; cpu-angad ~/symm/results/checks/u1b/;
  predictions timestamped before scoring; f_true re-computed by me from u1b_networks_single.csv). Views
  zeroed on 5 of every 6 steps (decisions on blank steps). Ground truth 28/28: oracle 0.97; memoryless
  (view, heading) 0.07; C2 quotient 0.49/0.49; C4 quotient 0.23 x4. f_true: s2 full 0.904 [0.855, 0.940]
  (n=10) vs untrained 0.497 [0.455, 0.545] (n=4); s4 full 0.874 vs untrained 0.487: the learned map
  matters (P1 held). s2/s4 axis 0.476/0.479 true = 180 share; s4 const 0.123 x4 with ~0.51 none.
  FAILED: P3 (untrained should fall to memoryless 0.07; it reaches ~0.49: random recurrent memory
  helps); s2 const quarter-turn errors 0.120 of reached (bar 0.049). PAIRED-GOAL: folded nets give
  offset2 (quotient-oracle signature) in 0.972-0.999 of both-reached trials, matched = 0.0 in every net
  (anchored oracle: matched 0.965-0.98) => folded networks do NOT anchor, behaviourally. Full nets: goal-2
  errors ~independent (matched 0.398 s2, 0.542 s4 vs independence 0.401, 0.549); cause untested.
- PARITY IN C4 (analysis/parity_c4_heading.py; checks/parity_c4; n=8 per encoding). Prediction declared:
  parity is half-invariant under 90-degree turns (h+1 keeps E,W; h-1 keeps S,N; 180 flips all), so the
  90-degree leak should be carried by states with preserved recent headings. Controls PASS: axis leaks
  to the 180 copy at every heading (0.919-1.073), ~0 at 90; full ~0 everywhere (<= 0.023). Parity copy 1:
  0.194-0.219 at every heading and flat in the preserved-fraction split (0.213 lo vs 0.210 hi) =>
  PREDICTION FAILED for copy 1. Copy 3: heading 0.064-0.123; preserved-fraction split 0.051 vs 0.106 in
  one assignment (weak support; direction assignment was not fixed in advance). 180 copy -0.043 to -0.056.
  The half-invariance account explains WHY parity leaks at 90 and not 180, but not the heading
  independence of copy 1 or the 0.21 vs 0.08 asymmetry. Cause unknown; 5-step window may be too short.
- LEARNING PHYSICS (subagent; analysis/spectral_learning.py; cpu-angad ~/symm/results/checks/spectral/;
  spot-checked summary_spectra / summary_gain / td_pass). Kernel theory (Canatar et al. 2021 Eq. 4,
  lambda = readout ridge, sigma^2 = 0, NOTHING FITTED) vs measured ridge learning curves on cell means:
  theory beats all 20 eigenvalue shuffles in 591/592 trained fits; mean |log10 err| 0.117 (invariant
  target) vs shuffle-min 1.450; 0.063 vs 0.669 (copy-specific). Near-ridgeless ridge: copy-specific only
  104/168 pass. Fold as a spectral fact: centred non-invariant variance fraction s2 axis 0.0016, const
  0.0020 (cross-half 0.0001-0.0002) vs full 0.384, parity 0.255; s1 control (no symmetry) 0.20-0.50;
  untrained s2 const already folds (0.0145, cross-half -0.0008). EXPECTATIONS: "folded learns invariant
  target faster" holds for axis (E(P=16) 0.039 vs full 0.132), FAILS for const (0.219): speed tracks
  task-model alignment, not folding. "Plateau at antisymmetric power" FAILS (overshoot 1.89 at P=16,
  0.41 at P=512; theory 1.32 / 0.40 predicts it). TD fixed point: translation leak 0.999 vs measured
  1.001; rotation -0.125 vs -0.092 (all pass rule); goal value at fixed point 2.21 unmasked vs 4.23
  masked (translation) = the interference. Fold imposed by hand: gain 1.70 (s2), 1.39 (a2), 1.42 (s4 C2),
  2.18 (s4 C4) -- below |G|; C2 -> C4 x1.54 not x2; parity 1.93 / 1.35. Ground truth 32/38 (all 6 fails
  at the near-ridgeless ridge; 2 were a wrong bar the theory itself predicts).
- TRAINING DYNAMICS (subagent; analysis/training_dynamics.py; cpu-angad ~/symm/results/checks/dynamics/;
  predictions PREDICTIONS_20261003T135711Z.txt written before scoring; 104 nets; two-room rows re-computed
  by me from all_checkpoints.csv, true checkpoints, n=8 per mode). ROTATION is staged: steps 0 -> 250,
  cross-half non-invariant fraction 0.106 -> 0.011 and repetition 0.746 -> 0.975 (code moves TOWARD the
  fold while loss 0.149 -> 0.040); steps 1000 -> 8000, fraction 0.015 -> 0.398, repetition 0.971 -> 0.139;
  final 0.435 / -0.102. Room decoding never dips: path-held-out 0.643 -> 0.717 -> 0.779 -> 0.993 (step 0,
  250, 1000, 8000); path+cell held out 0.555 -> 0.619 -> 0.638 -> 0.974 (the agent's report quoted this
  column). TRANSLATION: fraction 0.000 from step 500, repetition 0.929 -> 0.998, path-held-out room
  decoding 0.495-0.500 at every step. j1 (agent's numbers, not re-computed): separation before map in
  s2 full 10/10 and parity 10/10; map before separation in s4 (C4) full 8/8 and axis 8/8; loss reaches
  90% at 4,000-10,000 steps, the map at 6,250-56,000. Predictions: P1 FAILED as declared only at the
  untrained proxy (|xhalf| up to 0.0049 vs bar 0.001; every trained checkpoint < 0.001); P2 held 6/6
  (full/parity fraction > 0 at init, grows: s2 full +0.333); P3 held 13/14 (s4 const under C2 cannot
  improve); P4 held. The "moved" threshold was fixed in code before scoring but not in the predictions
  file (deviation, reported).
- L2/L3 REPLAY AND THETA (agent; analysis/l2l3_replay_theta.py; cpu-angad ~/symm/results/checks/L2L3/;
  predictions 18:01:11Z before first output 18:01:48Z; ground truth 94/94; key values re-computed by me
  from networks/L2_summary.csv and L3_summary.csv). COPY content follows the fold: replay copy confidence
  lifted 0.472-0.493 vs folded 0.095-0.173 (s2 n=10 per enc; rooms n=8); theta copy accuracy full 0.983-
  0.986, rotation 0.997-0.998 vs axis 0.489-0.492, const 0.494-0.500, translation 0.512-0.516. WITHIN-copy
  content in s2 tracks heading BITS, not the fold: replay coverage vs awake full 0.836, parity 0.248, axis
  0.300, const 0.189; theta error at step 5 full 0.50 vs parity 2.68, axis 2.78, const 6.13 (static 2.1).
  Rooms: translation (folded) replay coverage 0.945 vs rotation 1.044. FAILED: P1 threshold (folded
  confidence <= 0.10), P3 for parity, P5 for parity, P6 except full, P7 vs full. Switch-rate differences
  equal awake decoder flicker (not a replay property). run_replay.py does not apply the HD encoding to
  offline actions (variant 'raw' reproduces it; differs little). => CHECK paper section "Folded maps
  replay less" (main ~677-690): across encodings, replay coverage tracks heading bits, not the fold.
- 2026-10-04 TINT QUANTIZATION BUG (found by the L6 agent; verified by me): training/dataset.py:80
  PackedTrajectoryStore stores obs as torch.round(obs*255) uint8, so the room-B tint is rounded to
  round(255*tint)/255 in TRAINING. Nominal d' 0, 0.43, 0.86, 1.29, 1.71, 2.14, 2.57, 3.00 -> 255*tint 0,
  0.45, 0.90, 1.35, 1.80, 2.25, 2.70, 3.16 -> effective tint 0, 0, 1, 1, 2, 2, 3, 3 (/255) -> effective
  d' 0, 0, 0.951, 0.951, 1.90, 1.90, 2.85, 2.85. Only 4 distinct training levels; d' 0.43 trained with no
  cue. Evaluation (TrajectoryDataset, float) sees the unrounded tint. A uint8 cast of 256 wraps to 0, but
  no stored pixel exceeds 1.0 (0 of 5,909,400 at d3p00), so no wraparound occurs. Dates: uint8 store
  2026-04-22 (19d0c797); run_multi uses PackedTrajectoryStore since 2026-07-11 (d9ed47b3); weakbreak sweep
  and weakbreak_snr.csv 2026-07-13 (b87d39f2) => the paper's sweep almost certainly trained on rounded
  tints [INFERRED; original checkpoints on the Crucial drive]. Affects: paper cue-sweep section
  (main 1264-1278, "evenly over d' in {0..3}"); j6 sweep (both arms); L6 runs.
- 2026-10-04 J6 RADIAL-ARM SCORING (agent; analysis/score_j6.py; cpu-angad ~/symm/results/checks/j6/scored/;
  predictions j6_PREDICTIONS.txt 2026-10-03T13:29:04Z; thresholds set at scoring time, in the script
  docstring = deviation). Re-computed by me from networks.csv (192 rows, n=12 per arm x lesion x d_eff):
  agrees to +-0.001. Effective d' (rounded tint). Translation intact path_logit 0.513/0.610/0.730/0.836
  (d_eff 0/0.95/1.90/2.85); repetition 0.997 at every level; cross AUC 0.510-0.529; leak 0.972-0.988.
  Rotation intact path_logit 0.996-0.997; cross AUC 0.988-1.000. Rotation + lesion path_logit 0.500/0.521/
  0.564/0.623; repetition 0.944-0.959; cross AUC 0.505-0.513. Verdicts: P1 held, P2 held, P3 held on
  path_logit and partly on cross AUC (rotation+lesion does not rise with d'), P4 held on path_logit
  (lesion effect 0.496 -> 0.374) and FAILED on cross AUC (flat 0.484-0.495).
  CAUTION 1: translation room decoding follows the TEST-TIME (float) tint, not the training tint: by
  nominal level 0.504, 0.522, 0.576, 0.644, 0.710, 0.751, 0.829, 0.843 (n=6 each); within each rounding
  pair the higher nominal level decodes better (6/6 seeds, p=0.031 each). Part of the cue-driven rise is
  the test-time cue reaching the hidden state, not a learned room code. CAUTION 2: the lesion lowers
  translation decoding too (0.836 -> 0.643 at 2.85). CAUTION 3: lesion lowers within-room AUC to 0.46
  in some nets (positive control damaged). Value readout (cross AUC) barely depends on the cue except in
  intact rotation.
- 2026-10-04 BATCHES 3-4 APPLIED (EDIT_LOG_batch3.md, 27 edits; EDIT_LOG_batch4.md, 13 edits). Both compile;
  no undefined references. New checks: (1) C4 mirror identity: max hidden diff 0.000, axis and const, n=8 each
  (checks/e1_s4/). (2) Entry-bin control (analysis/room_dwell_control.py, checks/room_dwell/): network entry bin
  0.645 stratified vs memoryless 0.473 (8/8, p=0.0078); steps 3-9 0.506; 10+ 0.477 (memoryless 0.461 = pipeline
  floor). (3) Cue sweep by effective d' (analysis/cue_sweep_effective.py): room_gen rho 0.91, room_seen 0.97;
  within rounding pairs the higher nominal level decodes better (room_seen 8/8 each pair). Paper's repetition
  p=0.88 was wrong (0.18). (4) Run-to-run spread: room decoding varies ~0.03 in the entry bin between runs because
  the initial hidden state is random (hidden_init_sigma 0.1, unseeded). (5) Replay coverage and sequenceness use
  raw-position ridge decoding; in the fundamental domain parity vs axis p=0.31 (k=1), 0.59 (k=3), 0.041 (k=5,
  parity higher); L2 replicate axis 0.300 > parity 0.248 (p=7.6e-5); copy confidence parity 0.472 vs axis 0.131.
  (6) Pre-existing: Table 7 overflows the page (422pt before, 411pt after).
- 2026-10-04 BATCHES 5-7 APPLIED. B5 (8 edits): replay section rewritten on within-copy measures. B6 (10 edits):
  objective claims narrowed (k=0 is an identity task; delayed reconstruction formed no map), SI topology
  captions, within-episode phase wording, Methods 'Delayed reconstruction'. B7: new Results section 'What the
  fold makes learnable' + tab:leak, Smith 2019 Discussion paragraph, Methods 'Readouts on frozen codes' and
  'Kernel theory', bib smith2019/canatar2021/bhandari2018 (Crossref/arXiv checked). Numbers recomputed by
  analysis/learnability_stats.py; three differ from the register: rotation masking p=0.0078 (masking RAISES the
  rotation drop 0.002 -> 0.004, 0/8 smaller; register said p=0.40), kernel errors over all arenas 0.143/1.597
  and 0.059/0.427 (register 0.117/1.450 and 0.063/0.669, subset), lesion p=0.5 interaction n.s. (p=0.28).
  All compile; only the pre-existing Table 7 overflow warning remains.
- RETRACTION 2026-10-04: the paper's cue-sweep repetition p=0.88 was NOT a transcription error; it is the exact
  Mann-Whitney d' 0 vs 3 (p=0.878) printed beside the Spearman rho. Batch-4 text (rho 0.16, p 0.19) stands.
- 2026-10-04 BUILD ENGINES: main_best.tex -> XeLaTeX (file header; committed PDF producer xdvipdfmx). supplementary.tex
  -> pdfLaTeX (committed PDF fonts NimbusSanL/t1xtt; XeLaTeX gives Latin Modern + font-shape warnings). Batches 3-7
  were first compiled with pdfTeX; final PDFs rebuilt with the right engines. longtable HANGS XeLaTeX with the
  elife class (100% CPU, killed; truncated .aux had to be deleted). Table tab:bio split into tab:bio + tab:bio2.
- 2026-10-04 L6 PILOT (context gain, internal drive, multiplicative, ROUNDED tints; 24 nets, 2.99 GPU-h; agent
  afcd9af84f587c1e3). Re-computed by me from checks/L6/{gated,baseline}/d*_seed_*.csv (n=6 per cell). Declared
  compromise prediction P1 FAILED: gated block_logit 0.520/0.527/0.545 at nominal d' 0.86/1.29/1.71 (bar 0.55;
  0/6, 0/6, 1/6 seeds above) vs baseline 0.514/0.523/0.533; rate_asymmetry 0.024/0.022/0.024 vs own d'0 max 0.035;
  repetition 0.996 everywhere. P3 held (d'0 near chance), P5 held (0.86 and 1.29 agree: they trained on the same
  rounded tint). Gated context c carries room info (ctx_block_logit 0.551-0.632, agent's numbers, not re-computed)
  but little reaches h. L6b 2x2 on the float store queued (2 x 36 nets, ~3.5 h each), predictions file
  PREDICTIONS_L6b_20261003T192555Z.txt written before training.
- 2026-10-04 L1 ARCHITECTURE GENERALITY (agent a4829953608b8f099; checks/L1/; predictions 20261003T175327Z before
  training). Re-computed by me from l1_networks.csv: all cells match. Objective: next-step prediction (NOT pRNN's
  k=5 rollout), 5 seeds x 4 encodings per arch, early-stopped (deviation, declared mid-run). phase_block trained:
  GRU full 0.957 parity 0.869 axis 0.503 const 0.498; LSTM 0.966/0.905/0.499/0.500; transformer (64-step window)
  0.492/0.514/0.489/0.487. leak_1: GRU/LSTM full 0.030/0.013, parity 0.115/0.084, axis/const 1.006-1.034;
  transformer 0.954-1.020 for ALL encodings. Mirror identity 42/42 (max diff 0, acc_mirror 0.5). Parity vs axis
  exact MW p=0.0079 in each arch (n=5 v 5). P1, P2, P4 held; P3 (lift) FAILED 17/30: GRU parity 1/5, LSTM parity
  2/5, transformer 0/10. Untrained full 0.672/0.698/0.774 -> training REMOVES phase info in the transformer
  (layer-wise, exploratory: every block ~0.49-0.52). Full GRU/LSTM val loss still falling (no plateau).
  READING: the fold is architecture-general (an input identity); the lift is not: it needs a learner that builds
  a map (recurrent predictors do; a context-retrieval transformer solves next-step prediction without one,
  transfer_0 <= 0.34). Next: GRU with pRNN's k=5 masked rollout (agent's recommendation).
- 2026-10-04 L4 STOPPED (agent aecc1785a5183881b; checks/L4/GATE_RESULT.txt): landmark-reset ring failed the ring-only
  gate for every g in both declared variants (instar V1: best s2 commit 0.40 vs bar 0.80; covariance V2: best 0.36).
  Diagnosis (agent): the landmark drive finds the heading AXIS (within 20 deg of theta or theta+180 in 0.50-0.51 of
  states vs 0.28 chance) but not the direction, even in s1. No L4 network trained; L4_train.sh stays held.
- 2026-10-04 L5 SLOW UNITS (20% units tau 50; 80k steps; n=8 paired seeds). Re-computed by me from
  L5_room_networks.csv. Translation: dwell 3-9 control 0.526 vs slow 0.636 (+0.110, 8/8, p=0.0078); dwell 10+ 0.488
  vs 0.567 (+0.078, 8/8, p=0.0078); block_logit 0.501 vs 0.560 (8/8); dwell 0-2 unchanged (-0.004); repetition 0.998
  vs 0.997. Decay (agent): 0.624 / 0.610 / 0.540 at 10-29 / 30-59 / 60+ steps. Untrained: no gain (0.497 vs 0.506) ->
  learned, not passive. Rotation: entry bin control 0.849 vs slow 0.785 (-0.065, 0/8, p=0.0078): slow units carry
  the previous room into the new one (agent's inference). Predictions: P4, P5 held; P6 (escape the fold: dwell 10+
  >= 0.60) FAILED at 0.567, as the agent expected in advance; P7 (entry cost <= 0.02) FAILED (-0.065); P8 (passive
  memory) FAILED. Caveat: L5 dwell bins not cell-stratified (my control shows stratification moves the entry bin
  0.632 -> 0.645; late bins carry little cell mix). Agent's no-room-code ground-truth case failed once (0.566 vs 0.56).

## 2026-10-04 overnight run (user: "okay do stuff overnight and lemme know in the morning"), start 02:57 UTC
Defaults taken (reversible): learnability section stays in main text; four-room replicate (C4R) and GRU-k5 (L1b)
queued as controls (design records in RESULTS_AND_IDEAS.md section 9); front matter drafted in scratch, cold-read,
applied with a snapshot; L1 and L5 to SI.
Running: L6b x2 (GPU, agent afcd...), L1b (agent a482...), C4R (agent c4r-fourroom), number audit (agent
number-audit). GPU deadline 17:00 UTC (safety stop 17:45 UTC).
Next (me): front matter v4 from CONTRACT_v2 -> cold reads -> apply; Discussion rebuild; training-dynamics text;
SI sections L1, L5; Fig 3b; bioRxiv port last; stop the L40S when the queue is empty.
- 2026-10-04 Fig 3b within-copy regeneration DROPPED: analysis/wake_domain_coverage.py could not reproduce the stored
  waking coverage (rebuilt raw 0.182-0.191 vs stored 0.272-0.278 in replay_k*.csv); the horizon networks' dataset copy is
  not on cpu-angad. Panel stays raw; caption states the bias (batch 5).
- 2026-10-04 overnight BATCHES 8-11 APPLIED. B8: SI 'Other architectures' (L1, table S2) and 'Slow units' (L5,
  table S3) + transformer val-loss addendum. B9: SI 'Training' (two-room dynamics, table) + Results pointer. B10:
  Limitations (L1 caveat; L4, L5 departures; keinath2020 bib) and Outlook narrowed ("bounded by", not "rather than
  by the architecture"). B11: abstract + Introduction replaced by draft v4c (cold-read neuro 4/4/2/2, ML 3/3/2/3 on
  v4a; revised on both); snapshot scratch/rewrite/main_best_pre_front_v4.tex; Results decoder line fixed.
  KEY NEW FACT (L1): transformer predicts held-out views BETTER than GRU/LSTM (val loss 2e-6 vs 3.2e-4 / 2.1e-4,
  full) while separating no partners -> prediction does not demand separation; recurrent integration produces it.
  Source data for new tables copied to Report/data (10 CSVs, README entries). Both PDFs build (main XeLaTeX 43 pp,
  SI pdfLaTeX 17 pp), no warnings beyond SI float specifiers.
  OPEN for user: title; terms "fold" and "orbit-phase" are coined (CLAUDE.md 0.6), reviewer-flagged; "predictive
  map" in the title collides with the successor-representation term.
- 2026-10-04 AUDIT batches 3-7 (agent number-audit; scratch/rewrite/AUDIT_batches3-7.md): 339/342 OK, 1 mismatch,
  2 untraceable, 10 flags. Re-verified the substantive ones myself and applied BATCH 13 (21 edits): cell-shuffle
  floor 0.25 (not 0.26); removed untraceable "synthetic code 0.498"; sequenceness has no k -> step-up claim only for
  coverage; C4 C2-phase 0.505/0.506 reported with p=0.047/0.035 and the decoder spread on exactly invariant codes
  (0.477-0.507); delayed reconstruction "within 0.006 of chance"; entry memory "strongest in the first three
  steps" with the memoryless-floor comparison (+0.044, +0.016, 8/8); fixed point does NOT show the measured AUC
  interference (0.996 vs 0.976); original-vs-replicate sources named; autoencoder 0.37x raw / 0.38x within copy;
  one-hot variant means vs single networks (0.023, 0.015); orbit-held-out values outside Table 1 named.
  NOT acted on (borderline rounding, stored at 4 decimals): translation within AUC 0.9765 quoted 0.976; C4 axis
  -0.0045 quoted -0.004; pre-existing horizon table k=3 const 0.5445 quoted 0.545.
- 2026-10-04 AUDIT batches 8-11 (agent number-audit-2; AUDIT_batches8-11.md): 73/80 OK, 5 mismatch, 2 external.
  Applied BATCH 14 (21 edits; see its docstring): bound claim is against the bound (Eq. 1), max gap 0.083; 0.501/
  0.502; Smith 7/12 and 6/12 vs 9/9 (\citealp); "come close to the limit"; abstract "spreads to the places the
  network cannot tell apart"; "almost as hard"; transformer "at least as well as a GRU and an LSTM"; intro 0.005
  names its decoder; interference "shrinks 0.023 -> 0.003"; Outlook "most of the rest"; dynamics pointer; encoding
  names mapped; partner defined at first use; Grieves quote verbatim (provenance added); "amount" attribution
  removed; Smith lesion timing; Wills reworded; Keinath "at least 5 s"; SI loss window 17%/16% (steps
  23,000-30,000; the agent's 26/25% used a different denominator); SI dynamics caption. README seeds fixed (0-7).
  Left for the user (citation scope, not looked up tonight): jeffery2023, george2021, raju2024, ravindran2004,
  vanderpol2020, levenstein2024, jacob2017, zhang2022, lachance2024, spiers2015 claims as worded in the new intro.
- 2026-10-04 L6b DONE (agent afcd...; 10.96 GPU-h total incl. pilot). Re-computed by me from checks/L6/l6b/arms and j6
  (context_arms.csv): block_logit t0/t1/t2 IM 0.510/0.522/0.548, IA 0.517/0.528/0.573, EM 0.503/0.516/0.541, EA
  0.501/0.516/0.541, control 0.504/0.519/0.538; IA t2 > control (exact MW p=0.0022), others p>=0.48 at t2; ctx
  decoding t2 up to 0.742 (EM); repetition 0.996-0.997; rate asymmetry 0.022-0.029. Declared Q1 failed (all arms),
  Q2 failed, Q3-Q5 held.
  CLAIM CHANGE (batch 16): the paper's rate-asymmetry readout (run_weakbreak_snr.rate_asymmetry) is insensitive:
  synthetic weak rate remap (gain sd 0.1) 0.043 vs fold 0.039, repetition 0.9996, block 0.749 (n=3). With block
  decoding the replicate sweep rises 0.507 -> 0.573 with the trained cue (rho 0.89, p=1.4e-17, n=48) at repetition
  0.997 = a weak Spiers-type signature, partly cue-driven at test time. Withdrawn: "no evidence of a rate-based
  signal"; Table row now "partly, in a weak form"; intro limits updated; SI section "A slow context state" added.
- 2026-10-04 C4R DONE (agent c4r-fourroom; 1.12 GPU-h; new trajectory draw). Declared test INCONCLUSIVE: path_logit
  0.238 (0/8 above 0.25); the analysis's null sits below chance (memoryless 0.235 +- 0.015 over 32 path samples).
  Post hoc vs matched no-room codes on the same states: gen 0.260 vs memoryless 0.247; seen 0.264 vs 0.261 (decoder
  bias); path_logit 0.238 between memoryless 0.228 and path-identity 0.244; entry bin 0.273 vs 0.236 (8/8). Batch 17
  replaced the four-room hedge; Methods report the inconclusive declared test. Note: room_dwell_control.py
  --selftest uses 200 states/path vs 195 for networks (selftest only).
- 2026-10-04 05:52 UTC pass-through test launched (cpu-angad tmux passthru): j6 d0p00/d0p43 (trained at tint 0)
  evaluated at 2/255 vs the L6b control (trained at 2/255, 0.538 block).
- 2026-10-04 PASS-THROUGH TEST: trained-at-0 j6 nets (n=12) tested at 2/255: block 0.537, path 0.720; trained-at-2/255
  (n=6) tested at 2/255: 0.538, 0.732 (MW p=0.44, 0.067); trained 0 tested 0: 0.504, 0.503. The cue-graded room
  signal is input-driven, not learned. Batch 18 sharpened the Spiers text ("input-driven"), table row, intro limits,
  Methods; data Report/data/cue_passthrough.csv.
- 2026-10-04 06:10 UTC L1b DONE (agent stopped with the session after launching the analysis; I summarised from
  checks/L1/L1b/{pb,c1,e1}/*.csv, 20 nets). GRU + k=5 rollout: phase_block full 0.973, parity 0.908 [0.883, 0.928],
  axis 0.496, const 0.500 (n=5 each); leak_1 full 0.008, parity 0.081, axis 1.016, const 1.024; mirror identity
  axis/const max diff 0, acc_mirror 0.5 (10/10). Declared rule: supports needs parity >= 0.93 in >= 4/5 (got 0/5);
  against needs mean <= 0.905 (got 0.908) -> PARTIAL. Paired vs next-step GRU (same seeds): +0.038, 4/5, exact
  Wilcoxon p=0.19. Init weights identical to L1 GRU (20/20 hash). L40S STOPPED 06:06 UTC (all checkpoints on
  cpu-angad: L1b 20+20, L6b 72, c4r 8).

## 2026-10-04 day: v5 rewrite (user: decide the five items, add the learning physics, rewrite the whole paper)

Decisions taken (user delegated them):
- Terms (CONTRACT_v3.md): aliasing/aliased, partner, fundamental domain/domain, disambiguation accuracy,
  head-direction signal. "fold", "lift", "orbit-phase", "compass", "copy", "encoding" are out of the paper.
- Title: "A learned spatial map separates symmetric places by how the head-direction signal transforms, not by how
  much it tells".
- Placement: learnability + learning physics in Results with fig_learnable and fig_spectrum; lesion moved from
  Discussion to Results; other architectures = one Results paragraph + SI; replay = one Results paragraph + SI;
  field size -> SI; navigation = Results paragraph + SI section.
- Checkpoint commit ab79504d (local, no AI attribution, not pushed).

Artifacts:
- Section files scratch/rewrite/v5/*.tex -> assembled into Report/elife/main_best.tex (1,930 lines; XeLaTeX, 44 pages,
  0 undefined). Snapshot of the old file: scratch/rewrite/main_best_pre_v5.tex.
- SI: scratch/rewrite/apply_si_v5.py rewrites Report/elife/supplementary.tex from supplementary_pre_v5.tex
  (71 asserted edits + cue edits + new sections; pdfLaTeX, 27 pages, 0 undefined; natbib reference list added).
- Edit scripts: apply_cite_fixes_v5.py (28 edits), apply_review_fixes_v5.py, check_numbers_v5.py,
  check_si_main_refs.py. Number scripts: analysis/learning_physics_stats.py, analysis/si_navigation_tables.py,
  analysis/replay_coverage_stats.py (extended), analysis/replay_ridge_replicate.py (from the claim review).
- Reports: CITATION_CHECK_intro.md, CLAIM_REVIEW_replay_spiers.md; cold reads and number audit of v5 pending.

CLAIM CHANGES in v5 (each traced to a recomputation):
1. Replay. Withdrawn: "extent follows the amount of heading information" and "the fold sets the content of replay".
   Kept: replay is extensive only under full (0.836 vs 0.248 / 0.300 / 0.189, n=10 each); aliasing does not reduce
   it (classifier: axis > parity p=7.6e-5; ridge on replicates: p=0.58). New in SI: domain confidence equals its
   waking baseline in aliased codes (0.131/0.095 offline vs 0.106/0.103 awake); declared P1 failed (axis 10/10, const
   5/10), P3 failed (parity 9/10); below the 0.25 guard: parity 6/10, const 10/10; the k=5 ridge difference
   (p=0.041, n=6) does not replicate (p=0.58, n=10); coverage is not flat in k (full 0.69 -> 0.92, p=0.0022).
2. Spiers rate remapping. Table verdict "partly, input-driven" -> "not reproduced". 2 x 2 completed: trained 0 /
   test 0 = 0.504; trained 0 / test cue = 0.537; trained cue / test 0 = 0.504; trained cue / test cue = 0.538.
   Trained and test cue confounded in the sweep (r = 0.976). Trained minus pass-through +0.002 (CI -0.014, +0.017).
   Matched rate asymmetry: synthetic weak rate code 0.0295 vs aliased 0.0109; networks 0.0074 / 0.0088. Spiers numbers
   added from the source (13 of 68 vs 3 by chance; "mild in degree").
3. Navigation, NEW DISCLOSURE: the declared paired-goal prediction for full networks FAILED. (goal, goal) in 0.319 (C2)
   and 0.457 (C4) of trials vs 0.80 declared; second leg ends at the half-turn image of goal 2 in 0.414 / 0.271 (far
   design). Cause not tested. In main text (one sentence) and SI section "Navigation in closed loop". Also in SI: P3
   failed (untrained 0.498 vs memoryless 0.07), P2 failed for const in C2. The ground-truth numbers were cited to the
   wrong file; now blind_navigation_groundtruth.csv.
4. Citations: 28 edits (Grieves attribution, Harland t-tests and lesion extent, Jeffery quotes, Jacob, Calton cylinder,
   LaChance MEC/PaS and the removed "future work" claim, givan2003, li2006, stachenfeld2017, bib records).
5. SI isomap section: "folding requires a predictive objective" corrected to "the network uses the head-direction
   signal to separate rotated rooms only under a predictive objective" (at k=0 the two arrangements do not differ).
6. SI fundamental-domain test is one-sided (p = 0.004 = 1/252); now labelled so.

Open after this entry: fold in the two cold reads and the number audit; bioRxiv port; commit.

- 2026-10-04 afternoon. User reviewed the term decision: "Bring back 'fold' only". apply_fold_v5.py restored the fold /
  folded / to fold in the v5 section files (119 uses) and the SI (49 uses), with one definition in the Introduction
  tied to perceptual aliasing; 6 literature-sense uses of alias* stay in the main text. Figure labels restored (7
  strings), all figures regenerated. Main 42 pp, SI 27 pp, bioRxiv 38 pp, 0 undefined. Placement and citation fixes
  unchanged (the user confirmed both). The three independent reviews of v5 (two cold reads, number audit) did not run:
  the agents stopped on the session limit and wrote no report. They remain open and need the user's go-ahead.
- 2026-10-04 afternoon, v6 (commit 3bb6b98e, local). User rules: plain language, story plus intuition, fun to read,
  avoid coined terms (define once and reuse), good practice. Cold read v6 (coldread_v6_story_terms.md) checked
  against code and data before acting. Changes: Results reordered to follow the title; 'partner' + synonyms ->
  'corresponding position' (defined once, two-room example); signal 'parity' -> 'half' (user choice; the old name
  suggested even/odd heading, which is axis); half-turn symbol rho^2; two decoders named (path-held-out,
  orbit-held-out) and labelled at every value; formal theorem and state abstraction moved to Methods.
  Corrections found by recomputation: mixed selectivity DOES separate axis and half (C2 gap 0.039, p=1.1e-5) but
  mostly without symmetry (C1 gap 0.026; symmetric part 0.013); t=70.2 was a Student t on pooled arenas -> exact
  Mann-Whitney U=60, p=2.5e-4; 'four const networks of the original sweep' -> n=4 first C4 sweep
  (phase_s4_c4.csv); '0.457 +- 0.004' is an s.d.; '480 units, median two fields' -> 474-485 units, 1.7-1.8
  fields; model city-block orthogonal half now reported (r=0.02 vs 0.62, Wilcoxon p=0.0078, n=8); table rows 4
  reproduced, 3 partly, 6 departures; two claims of prior declaration removed (no dated record predates the data).
  fig1_setup cannot be regenerated (rate_maps.npz missing locally and on cpu-angad): label patched with
  analysis/patch_fig1_setup_label.py. Second cold read (coldread_v6b.md) running.
- 2026-10-04 evening: user: bioRxiv is the primary release; remove script and file names from the paper text.
  strip_code_refs_v6.py removed 81 \texttt references (Methods 49, SI 32, Results 1; software function names reworded;
  availability paragraph now points to the repository and an index). Provenance moved to the section -> data file ->
  script table at the end of Report/data/README.md; three files that the text had cited but the repository does not
  hold (checks/L1/l1_networks.csv, checks/L5/L5_room_networks.csv, checks/dynamics/all_checkpoints.csv) are mapped there
  to their in-repository equivalents. eLife and bioRxiv bodies identical; both PDFs contain no file names.

## 2026-10-04 evening: v8 restructure (user plan: voice, vocabulary, one spine, ~7 figures)
Last:
- Renames (apply_renames_v8.py): corresponding position -> twin; half -> flip; plain arena names in prose.
- New section files in v8/ (v6 kept). Main text 27 pp (was 38); 8 main figures (overview, rooms, matched,
  foldmap, lesion, learning, recordings, twocue). 10 sections moved to the SI (apply_si_v8.py).
- Methods: provenance table (tab:provenance), tests-behind-the-Results paragraph, room mazes split in three
  with tab:rooms.
- Found and fixed: city-block per-network numbers had no script (now cityblock_pernetwork.py, reproduces
  0.622/0.015/p=0.0078); hockeimer2023 had a wrong author (Giocomo); transformer loss claim restricted to full;
  rooms text quoted the seen-cell decoder (0.998) under a panel showing unseen cells (now 0.987).
- Rate maps regenerated (seed 20, j1_main, top 40). Example units chosen by top spatial information were not
  representative; selection being moved to Methods place-cell criterion + nearest-to-median.
Blockers:
- Original-sweep checkpoints (hd_invariance, seeds 0-9) are not on cpu-angad; silencing cannot be re-decoded
  with the path-held-out decoder until they are found (stopped GPU instance?). Data-availability statement
  promises checkpoints on request.
Next: R3 opening rewritten to match rate maps; read-aloud pass; commit; then user's 'later' list.
