# Master to-do: close the symmetry paper

Written 2026-10-02. One list for everything. Detail and evidence:
- `ISSUES_TO_CLOSE.md`: claims, numbers, literature, clarity, housekeeping, experiments E0-E5
- `NETWORK_ANALYSES_PLAN.md`: calibration A1-A2, manifold B1-B2, utility C1-C2, boundary with the
  next paper

Status key: OPEN, DECIDE (needs you), BLOCKED (needs checkpoints or GPU).

## 1. Decisions only you can make
| ID | Decision | Options |
|---|---|---|
| D1 | Title | (a)-(c) in `scratch/rewrite/draft_v3_front.tex`, or your own |
| D2 | Reconstruction control is an identity task | state as a limitation / run E3 |
| D3 | "Map and replay are one variable" | soften to "folded maps replay less" / keep and design a test |
| D4 | What moves to the supplement | proposed: mixed selectivity, isometry details, population-metrics paragraph, field-size digression; cue sweep moves INTO Results |
| D5 | Approve factual fixes C5-C9, N1-N2, H2 | yes / no per item |
| D6 | Compute | Crucial X6 drive / L40S spot |
| D7 | "Shuffled information metric" | `gen_stud/run_epsilon_sweep.py` / something on main |
| D8 | `origin/gen_stud` (10 unmerged commits) | merge / archive |
| D9 | Run the annulus winding test (B1) | yes / no |

## 2. Claim fixes (text; S1)
| ID | Fix | Where (main_best.tex) |
|---|---|---|
| C1 | Theorem = corollary of Nguyen 2023 Lemma 1; cite Zhang 2019, Shalizi 2001; delete "computed here not by an explicit bisimulation metric" | 249-263, 106-109, 1149-1156 |
| C2 | Replace "equivariance, not information" with the precise wording | 32, 110, 372, 375, 399, 775, 793, 859 |
| C3 | Residual "finite training" explanation: test (E1) or say "source not identified" | 1156-1161, 1490-1491 |
| C4 | Reconstruction control is an identity task: narrow the claim or run E3 | 626-638, 37-39, Table 5 |
| C5 | Raju 2024 is a transfer test; fix text and Table 7 row | 1161-1166, 1199-1201 |
| C6 | Replace "symmetry-induced MDP homomorphism" with causal states / trace equivalence | 1149-1156 |
| C7 | Cite Levenstein Fig. 3e k-sweep; state the difference | 626-638, 39 |
| C8 | Delete the "requires a nonlinear map" clause (linear domain R² 0.916) | 1473-1476 |
| C9 | Calton 2003: state degradation and instability | 996-1010, 1249-1266 |
| C10 | Replay: "one variable" (per D3) | 41-42, 684, 705-716 |
| C11 | "Explains the rat data": say "reproduces; repetition more complete than in rats" | abstract, Introduction |
| C12 | SI section "topology of X/G" reports distances: retitle as geometry | supplementary.tex 130-167 |

## 3. Number fixes (S2)
| ID | Fix | Where |
|---|---|---|
| N1 | Omnidirectionality 0.56 / 0.64 / 35% -> 0.586 / 0.632 / 36.3% | 1336-1338 |
| N2 | "gridness ≤ 0.08" -> "maximum 0.08" or "≤ 0.083" | 1291 |
| N3 | Fields per unit 1.78: pick `field_stats.csv` or `cell_properties.csv`, name it | 824 |
| N4 | Update HANDOFF §3: the Fano/omni alarm was a scope mismatch | `HANDOFF.md` |

## 4. Citations and bibliography (S3, S5)
| ID | Item |
|---|---|
| L1 | Add Nguyen 2023, Zhang 2019, Shalizi & Crutchfield 2001 (BibTeX in `scratch/rewrite/new_refs.bib`) |
| L2 | Add Kaba & Ravanbakhsh 2023 (Curie's principle) for the matched-bit test |
| L3 | Add Cheng, Overington & Jeffery 2024 (two symmetric boxes; no field rotated) |
| L4 | Add Sharp 1990; discuss Keinath 2017: anchoring vs folding |
| L5 | Add Jacob 2017 (bidirectional retrosplenial HD cells) |
| L6 | Add Farooq & Dragoi 2024 (sphere rearing; symmetric mapping) |
| L7 | Consider Littman, Sutton & Singh 2002 (predictive state representations); verify first |
| L8 | Verify Gardner 2022 pipeline details before writing about the manifold view |
| H2 | Fix authors: `langston2010` Bjerknes; `rich2014` Liaw, Hua-Peng; `keinath2017` Alex T. |

## 5. Clarity and structure (S4)
| ID | Item |
|---|---|
| W1 | Abstract to 150-200 words; main text toward 5,000; Discussion 5,007 -> about 1,500 |
| W2 | Front matter v4 (after D1-D3), from `draft_v3_front.tex`; stakes = lesion reading + measurement |
| W3 | Define "fold", "repetition" score, "orbit-phase", G once each |
| W4 | One name for the input: "head-direction signal" (replace 122 "compass") |
| W5 | Fix dangling refs: 1489 permutation test; 1308 cue-sweep Methods; 279/291/302 "a later section"; 1493 "Experiment 0" |
| W6 | Split the 7 Discussion paragraphs over 300 words; rewrite Limitations (Flesch 11.9) |
| W7 | Remove 20 performed-honesty phrases |
| W8 | Fix "ceiling" / "chance" wording for 1/|G| |
| W9 | Restructure Results per D4; add new results (A1, C1, C2, E1, E4, B1 as available) |
| W10 | Add Methods for every new analysis; Data availability for new CSVs |

## 6. Experiments and analyses
| ID | What | Settles | Needs | Status |
|---|---|---|---|---|
| E0 | Code check: is k = 0 an identity task? | C4 | nothing | OPEN, do first |
| A1 | sRSA reference scale: ideal, folded, shuffle, views | "why ~0.6" | nothing | OPEN, run now |
| A2 | Shuffle-calibrated spatial information | information metric | checkpoints (+ D7) | BLOCKED |
| E1 | Mirror-trajectory test | C3 | 2 checkpoints | BLOCKED |
| C1 | Transfer vs discrimination + learning speed (was E2) | benefit of folding | checkpoints | BLOCKED |
| C2 | Two-room discrimination learning (Grieves analogue) | utility | compartment checkpoints | BLOCKED |
| E4 | Learned compass: anchoring vs folding | L4, link to animals | learned-compass checkpoints | BLOCKED |
| B1 | Annulus-C₂ winding test (Gardner-style) | topology of the fold | training, 24 models | BLOCKED, DECIDE D9 |
| E3 | Memory-requiring non-predictive objective | C4 | training, 48 models | BLOCKED, DECIDE D2 |
| E5 | Fresh-seed replication of the C₂ set | robustness; checkpoints if no drive | training, 40 models | BLOCKED, DECIDE D6 |
| M1 | ML hygiene: bootstrap CIs, effect sizes, shuffled-label / raw-input / untrained baselines on every readout | reviewer trust | with each analysis | OPEN |

## 7. Housekeeping and finish
| ID | Item |
|---|---|
| H1 | Rebuild the PDF (current one may predate the TeX commit) |
| H3 | Validation-suite holes from HANDOFF §4 (`test_compass_symmetry.py`) |
| H5 | Checkpoints only on the Crucial X6 drive; copy to cpu-angad (27 GB free) when available |
| F1 | Recompile eLife version; port to bioRxiv (`port_from_elife.py`) |
| F2 | Recompute every number in the final text (number map) |
| F3 | Final cold read, ML and neuroscience readers |
| F4 | Commit; push (you push; the classifier blocks me on this remote) |

## 8. Order
1. **Now, no dependencies:** E0, A1, then the text fixes you approve (C1-C12, N1-N4, L1-L6,
   H2, W3-W8).
2. **With checkpoints:** A2, E1, C1, C2, E4.
3. **One GPU session (if chosen):** B1, E3, E5.
4. **Write:** W2 front matter v4, W9 Results, W6 Discussion cut, W10 Methods.
5. **Finish:** F1-F4.

## Progress log
- 2026-10-02: branch `close-paper` (local, uncommitted). Batch 1 (29 edits: C1, C2 in Results and
  Discussion, C3, C5, C6, C7, C8, C9, C10, C12, N1, N2, W5) and batch 2 (20 edits: W7, W3
  repetition score) applied; logs in `scratch/rewrite/EDIT_LOG_batch{1,2}.md`. Compiles: 36 pages,
  0 undefined references. All protected hedges present.
- H2 done (3 author fixes); L1-L6 done (9 verified entries added to `references.bib`). Open:
  `julian2015` also lists "Keinath, Alexandra T." (not checked against Crossref).
- E0 DONE: k = 0 is an identity task (thetaRNN._forward_theta; PRED_OFFSET = 0; the repo's own
  docstring in experiments/run_hd_invariance.py lines 24-28 says so). C4 needs E3.
- A1 RUNNING on cpu-angad (tmux symm-a1; script analysis/srsa_reference.py; self-test 6/6).
- GPU plan written: `GPU_PLAN.md` (210 models; provider decision pending).
- Still waiting on: D1 title, D7, D8, provider + spending cap.
- Deferred until results: C4, C11 and C2 in abstract/intro (front matter v4), W2, W6, W9, W10.
