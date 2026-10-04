# Audit of batches 8 to 11 (numbers and claims)

Date: 2026-10-04. Auditor: independent agent. Scope: the new text of EDIT_LOG_batch8.md (SI "Other
architectures", SI "Slow units"), EDIT_LOG_batch9.md (SI "Training", one Results sentence),
EDIT_LOG_batch10.md (Limitations, Outlook, references.bib) and EDIT_LOG_batch11.md (abstract,
Introduction, theorem-section decoder sentence), as they stand now in `Report/elife/main_best.tex` and
`Report/elife/supplementary.tex`. No manuscript file was edited.

Method. Every number was recomputed on cpu-angad (`~/symm/venv/bin/python`, `nice -n 10`,
`OMP_NUM_THREADS=4`) from copies of the local `Report/data/*.csv` in `~/symm/scratch/audit_b8_11/data/`
and from `~/symm/results/checks/{L1,L4,L5,dynamics}`. Scripts: `~/symm/scratch/audit_b8_11/{l1,l1b,l1c,
l5,rooms,dyn,intro,td}.py`, plus `analysis/learnability_stats.py --results ~/symm/results`. Mann-Whitney
and Wilcoxon tests are exact (`method="exact"`). The local `other_architectures.csv` equals
`checks/L1/l1_networks.csv` (84 rows, largest difference 4e-16), and the local
`training_dynamics_rooms.csv` reproduces `checks/dynamics/all_checkpoints.csv` for the two-room rows.

Verdicts: OK = recomputed and matches; MISMATCH = recomputed and differs, or the named quantity is not the
one computed; CANNOT TRACE = no script and row I could reach (external literature numbers are listed so,
with their provenance entry, because the brief forbids looking up papers).

## Numbers: non-OK rows

| # | Location | Quoted | Recomputed | Source | Verdict |
|---|---|---|---|---|---|
| 1 | SI si:arch, l.459-460 | "their validation loss still fell by $26\%$ and $25\%$ over the last quarter of training" | The 26%/25% equals (v(22,000) - v(30,000)) / v(30,000) on the seed-mean curve: 26.3% GRU, 24.8% LSTM. The CSV column `val_drop_last_quarter` (per-network mean, same formula) gives 26.6% and 25.5%, which round to 27% and 26%. As a fall relative to the loss at the start of the window, the loss fell by 20.8% (GRU) and 19.9% (LSTM) on the mean curve, 20.7% and 20.1% per-network mean. The window starts at step 22,000 (nearest logged step to 22,500), so it covers 8,000 of 30,000 steps. n = 5 per architecture. | `checks/L1/l1_loss_curves.csv`; `analysis/l1_summarize.py` `plateau()` divides by the final value | MISMATCH (definition: "fell by 26%" uses the final loss as denominator; the fall is 21% and 20%) |
| 2 | Intro l.127-129 | "Accuracy matches the fraction of partners that the inputs distinguish to within $0.024$ on average across twelve combinations" | Mean absolute error against the bound 1/2 + 1/2 x fraction (tab:bound "predicted") = 0.0241, n = 12 cells. Against the fraction itself, the quantity the sentence names, the error is not 0.024 (for example $C_2$ axis: fraction 0.000, accuracy 0.501). | `phase_block_fresh.csv` (112 rows); tab:bound | MISMATCH (wording: the named quantity is the fraction, the computed one is the bound) |
| 3 | Intro l.121-123 | "under the axis bit and with no heading, ... in the $C_2$ arena orbit-phase accuracy is $0.501$" | axis 0.5005 (0.501), const 0.5023 (0.502); n = 10 each. tab:phase prints 0.501 / 0.502. | `phase_block_fresh.csv` | MISMATCH (one value given for two conditions; no heading is 0.502) |
| 4 | Intro l.51-52 | "only half of lesioned rats learned a discrimination between compartments set at $60^\circ$, against all sham-operated rats" | Discussion l.1087-1088 and the provenance entry: 7 of 12 (three compartments), 6 of 12 (four compartments), 9 of 9 shams. "Half" is true for the four-compartment stage only. | `Report/CITATION_PROVENANCE.md` (smith2019); main_best.tex l.1087 | MISMATCH (partial: 7/12 at three compartments) |
| 5 | SI tabS:dyn caption, l.477-479 | "Loss: mean training loss over the preceding $1{,}000$ steps." | The table has no loss column. The loss values appear only in the text (0.149, 0.060). The script window is (step - 1000, step], so at steps 0 and 250 it is shorter than 1,000 steps. | `analysis/training_dynamics.py` docstring; tabS:dyn | MISMATCH (caption describes an absent column) |
| 6 | SI si:slow l.515-516 | "at least 5\,s since entering the compartment" (Keinath et al., 2020) | Not recomputable. Provenance entry records the verbatim quote, checked 2026-10-03. | `Report/CITATION_PROVENANCE.md` | CANNOT TRACE (external; provenance exists) |
| 7 | Intro l.43-46 | "a row of four visually identical compartments"; "at $60^\circ$ to one another" | Not recomputable. 60 degrees is in the smith2019 provenance entry; Grieves 2016 is recorded in `LIT_CHECK_novelty.md` per the provenance header. | `Report/CITATION_PROVENANCE.md` | CANNOT TRACE (external) |

## Numbers: OK rows

| # | Location | Quoted | Recomputed | Source | Verdict |
|---|---|---|---|---|---|
| 8 | SI si:arch l.401-402 | GRU and LSTM "$500$ units"; transformer "$4$ layers, $4$ heads, width $256$", "last $64$ steps" | `hidden_size` 500 (GRU, LSTM); `d_model` 256, `n_layers` 4, `n_heads` 4, `context` 64 | `runs_l40s/L1_*/s2/full/seed_20/training_log.json` meta | OK |
| 9 | SI si:arch l.404-406 | "Five networks ... per architecture and signal for $30{,}000$ steps"; "two untrained networks per cell" | n = 5 trained in all 12 cells; n = 2 untrained in all 12 cells; `n_steps` 30,000 in all trained rows | `other_architectures.csv` (84 rows) | OK |
| 10 | SI si:arch l.406-408 | Declared bar "phase accuracy above $0.9$ and goal value carried ... below $0.1$"; "written before training" | Declared P3: phase_block > 0.9 and abs(leak_1) < 0.1, file stamped 17:53 UTC before any L1 code ran | `checks/L1/PREDICTIONS_20261003T175327Z.txt` | OK (the text omits the absolute value; the count is unchanged) |
| 11 | tabS:arch GRU full | 0.957 [0.952, 0.964], 0.030, 0.672 | 0.95739 [0.95232, 0.96395]; 0.02972; 0.67212 (n = 2) | `other_architectures.csv` | OK |
| 12 | tabS:arch GRU flipped | 0.869 [0.847, 0.925], 0.115, 0.630 | 0.86950 [0.84663, 0.92463]; 0.11496; 0.63047 | same | OK |
| 13 | tabS:arch GRU axis | 0.503 [0.496, 0.519], 1.034, 0.495 | 0.50305 [0.49645, 0.51939]; 1.03418; 0.49516 | same | OK |
| 14 | tabS:arch GRU none | 0.498 [0.481, 0.508], 1.034, 0.494 | 0.49831 [0.48104, 0.50826]; 1.03362; 0.49423 | same | OK |
| 15 | tabS:arch LSTM full | 0.966 [0.960, 0.972], 0.013, 0.698 | 0.96619 [0.95960, 0.97184]; 0.01314; 0.69795 | same | OK |
| 16 | tabS:arch LSTM flipped | 0.905 [0.871, 0.945], 0.084, 0.646 | 0.90454 [0.87148, 0.94504]; 0.08400; 0.64584 | same | OK |
| 17 | tabS:arch LSTM axis | 0.499 [0.495, 0.504], 1.006, 0.498 | 0.49867 [0.49539, 0.50396]; 1.00572; 0.49811 | same | OK |
| 18 | tabS:arch LSTM none | 0.500 [0.499, 0.501], 1.030, 0.495 | 0.50017 [0.49901, 0.50123]; 1.02978; 0.49520 | same | OK |
| 19 | tabS:arch transformer full | 0.492 [0.490, 0.493], 1.004, 0.774 | 0.49168 [0.48984, 0.49319]; 1.00432; 0.77401 | same | OK |
| 20 | tabS:arch transformer flipped | 0.514 [0.507, 0.522], 0.954, 0.679 | 0.51405 [0.50655, 0.52153]; 0.95438; 0.67925 | same | OK |
| 21 | tabS:arch transformer axis | 0.489 [0.484, 0.492], 1.013, 0.484 | 0.48914 [0.48443, 0.49240]; 1.01322; 0.48415 | same | OK |
| 22 | tabS:arch transformer none | 0.487 [0.477, 0.496], 1.020, 0.490 | 0.48749 [0.47667, 0.49565]; 1.01998; 0.48971 | same | OK |
| 23 | tabS:arch pRNN row | 0.967 / 0.952 / 0.501 / 0.502; 0.001 / -0.002 / 1.015 / 1.018 | 0.96651 / 0.95169 / 0.50053 / 0.50230 (n = 10 each, seeds 20-29); leak_1 0.001 / -0.002 / 1.015 / 1.018 (n = 10 each, same seeds) | `phase_block_fresh.csv`; `goal_transfer.csv` | OK |
| 24 | SI si:arch l.440-441 | "identical states in all $42$ networks under the axis bit and with no heading, trained and untrained" | 42 rows (3 archs x {axis, const} x (5 + 2)); max `e1_max_hidden_diff` 0.0, max `e1_max_act_diff` 0.0 | `other_architectures.csv` | OK |
| 25 | SI si:arch l.441 | "every trained network sat at chance" | 30 trained axis/const networks, phase 0.477-0.519; all inside the declared P2 band [0.45, 0.55] | same; `l1_verdicts.txt` P2 10/10 per arch | OK |
| 26 | SI si:arch l.442 | "the prediction failed in $17$ of $30$ networks" | 17 of 30 fail (GRU 4, LSTM 3, transformer 10) | same; `l1_verdicts.txt` | OK |
| 27 | SI si:arch l.443-444 | "($0.957$ and $0.966$)"; "($0.952$)"; "($0.869$ and $0.905$)" | 0.957, 0.966; pRNN parity 0.952; 0.869, 0.905 | as rows 11, 12, 15, 16, 23 | OK |
| 28 | SI si:arch l.444-445 | "$4$ of $5$ GRU and $3$ of $5$ LSTM networks fell below the declared bar under the flipped bit" | GRU phase > 0.9 in 1/5; LSTM in 2/5 | `other_architectures.csv` | OK |
| 29 | SI si:arch l.445-446 | "every flipped-bit network above every axis-bit network; Mann--Whitney $p = 0.0079$, $n = 5$ each" | GRU and LSTM: U = 25, exact two-sided p = 0.00794, complete separation | same | OK |
| 30 | SI si:arch l.447-448 | transformer "($0.492$)"; "($0.954$--$1.020$)" | 0.492; leak_1 means 1.004, 0.954, 1.013, 1.020 | same | OK |
| 31 | SI si:arch l.448 | "Untrained, it reads $0.774$" | 0.77401, n = 2 | same | OK |
| 32 | SI si:arch l.449-451 | "validation loss $2\times10^{-6}$ ... against $3.2\times10^{-4}$ for the GRU and $2.1\times10^{-4}$ for the LSTM" | `selected_val_loss` means 2.48e-6, 3.21e-4, 2.09e-4 (full, n = 5 each) | same | OK |
| 33 | SI si:arch l.454-455 | "residual stream read $0.492$--$0.516$ after every block under the full heading ($n = 5$)" | Block means L1 0.516, L2 0.495, L3 0.492, L4 0.493 (n = 5). Single networks span 0.484-0.527. | `checks/L1/l1_verdicts.txt` EXPLORATORY; `l1_layers.csv` | OK (range is of block means) |
| 34 | SI si:slow l.513-514 | "a memory of the last room entry for about three steps" | Entry bin 0-2: 0.632 raw, 0.645 balanced; bin 3-9: 0.517 raw, 0.506 balanced (n = 8) | `room_entry_control.csv` | OK |
| 35 | SI si:slow l.518-520 | "$20\%$ of units", "$\alpha = 1/50$" | `n_slow_units` 100 of 500; `tau_slow` 50, `frac_slow` 0.2 | `slow_units_room.csv` (64 rows) | OK |
| 36 | SI si:slow l.521 | "$8$ seeds per maze", "$80{,}000$ steps" | 8 control + 8 slow per maze; `last_step` 80,000 in all 32 | `slow_units_room.csv`; `checks/L5/L5_losses.csv` | OK |
| 37 | tabS:slow translation 0-2 | 0.643, 0.638, -0.004 (5/8, p = 1) | 0.6428, 0.6384, -0.0044, 5/8 positive, exact Wilcoxon p = 1.0 | `slow_units_room.csv` | OK |
| 38 | tabS:slow translation 3-9 | 0.526, 0.636, +0.110 (8/8, p = 0.0078) | 0.5255, 0.6357, +0.1102, 8/8, p = 0.0078 | same | OK |
| 39 | tabS:slow translation 10 on | 0.488, 0.567, +0.078 (8/8, p = 0.0078) | 0.4883, 0.5668, +0.0785, 8/8, p = 0.0078 | same | OK |
| 40 | tabS:slow paths and cells held out | 0.501, 0.560, +0.059 (8/8, p = 0.0078) | `block_logit` 0.5007, 0.5601, +0.0594, 8/8, p = 0.0078 | same | OK |
| 41 | tabS:slow rotation 0-2 | 0.849, 0.785, -0.065 (0/8, p = 0.0078) | 0.8494, 0.7846, -0.0648, 0/8, p = 0.0078 | same | OK |
| 42 | tabS:slow rotation 10 on | 1.000, 1.000, +0.000 (3/8, p = 0.84) | 0.9997, 0.9998, +0.0000, 3/8, exact p = 0.844. Four of eight absolute differences tie at 0.0001 (source stored at 4 decimals); scipy's default method gives 0.77. | same; `checks/L5/L5_room_networks.csv` | OK (null either way) |
| 43 | SI si:slow l.548-549 | "rises from $0.488$ to $0.567$, higher in every seed" | as row 39 | same | OK |
| 44 | SI si:slow l.549-550 | "untrained networks show none ($0.497$ and $0.506$)" | step 0, bin 10 on: control 0.4974, slow 0.5056; difference +0.008, 4/8 positive, p = 0.47 | same | OK |
| 45 | SI si:slow l.550-551 | "The declared bar ... at least $0.60$ from step $10$ on" | P6: dwell_10_99 >= 0.60 (and block_logit >= 0.60, repetition <= control - 0.10) | `checks/L5/PREDICTIONS_20261003T180524Z.txt` | OK |
| 46 | SI si:slow l.551 | "field repetition is unchanged ($0.998$ and $0.997$)" | 0.9976, 0.9974; 2/8 positive, p = 0.15 | `slow_units_room.csv` | OK |
| 47 | SI si:slow l.553 | "($0.785$ against $0.849$, lower in every seed)" | as row 41 | same | OK |
| 48 | SI si:slow l.554-555 | "the cost at entry would stay within $0.02$" | P7: slow dwell_0_2 >= control - 0.02 | PREDICTIONS file | OK |
| 49 | SI si:slow l.556-557 | "balancing them changes the entry bin from $0.632$ to $0.645$" | network `dwell_0_2_raw` 0.6323, `dwell_0_2_strat` 0.6450, n = 8 | `room_entry_control.csv` (16 rows) | OK |
| 50 | SI si:dynamics l.466-467 | "ten checkpoints from step $0$ to step $80{,}000$ ($n = 8$ networks per arrangement)" | 10 steps (0, 250, 500, 1k, 2k, 4k, 8k, 16k, 32k, 80k); 8 per arrangement per step (is_proxy = 0) | `training_dynamics_rooms.csv` (176 rows) | OK |
| 51 | tabS:dyn step 0 | 0.106, 0.746, 0.643; 0.003, 0.929, 0.498 | 0.10615, 0.74646, 0.64311; 0.00301, 0.92872, 0.49835 | same, is_proxy = 0 | OK |
| 52 | tabS:dyn step 250 | 0.011, 0.975, 0.717; 0.001, 0.991, 0.497 | 0.01086, 0.97478, 0.71741; 0.00091, 0.99064, 0.49733 | same | OK |
| 53 | tabS:dyn step 1000 | 0.015, 0.971, 0.779; 0.000, 0.994, 0.499 | 0.01485, 0.97083, 0.77861; 0.00028, 0.99376, 0.49888 | same | OK |
| 54 | tabS:dyn step 2000 | 0.141, 0.810, 0.903; 0.000, 0.996, 0.496 | 0.14149, 0.81012, 0.90296; 0.00032, 0.99562, 0.49633 | same | OK |
| 55 | tabS:dyn step 4000 | 0.336, 0.414, 0.977; 0.000, 0.997, 0.498 | 0.33601, 0.41444, 0.97656; 0.00033, 0.99662, 0.49773 | same | OK |
| 56 | tabS:dyn step 8000 | 0.398, 0.139, 0.993; 0.000, 0.997, 0.495 | 0.39810, 0.13935, 0.99282; 0.00033, 0.99717, 0.49457 | same | OK |
| 57 | tabS:dyn step 80000 | 0.435, -0.102, 0.996; 0.000, 0.998, 0.500 | 0.43513, -0.10153, 0.99566; 0.00029, 0.99786, 0.50005 | same | OK |
| 58 | SI si:dynamics l.497-499 | "at most $0.003$ at every checkpoint and $0.000$ from step $500$ on"; "repetition rises from $0.929$ to $0.998$"; "room decoding stays at chance ($0.495$--$0.500$)" | max 0.00301 (step 0); <= 0.00033 from step 500; 0.929 to 0.998; range 0.4946-0.5001 | same | OK |
| 59 | SI si:dynamics l.499-501 | "falls from $0.106$ to $0.011$ and repetition rises from $0.746$ to $0.975$, while the training loss falls from $0.149$ to $0.060$" | 0.106 to 0.011; 0.746 to 0.975; `loss_win` 0.14851 to 0.06049 | same | OK |
| 60 | SI si:dynamics l.502-503 | "by step $8{,}000$ the differing variance is $0.398$ and repetition $0.139$" | 0.398, 0.139 | same | OK |
| 61 | SI si:dynamics l.503-504 | "Room decoding rises at every checkpoint ($0.643$, $0.717$, $0.779$ and $0.993$ ...)" | monotonic over all 10 checkpoints: 0.643, 0.717, 0.740, 0.779, 0.903, 0.977, 0.993, 0.994, 0.995, 0.996 | same | OK |
| 62 | Limitations l.1491-1492; Outlook l.1534-1535 | "a fixed window of the last $64$ steps" | `context` 64 | L1 transformer meta | OK |
| 63 | Limitations l.1505 | "Making $20\%$ of units slow (time constant $50$ steps)" | as row 35 | `slow_units_room.csv` | OK |
| 64 | Limitations l.1506 | "($0.567$ against $0.488$, higher in all $8$ paired networks)" | as row 39 | same | OK |
| 65 | Limitations l.1504 | "our networks keep one for about three steps" | as row 34 | `room_entry_control.csv` | OK |
| 66 | Limitations l.1510 | "(at best $0.40$ of episodes against a declared bar of $0.80$)" | best $C_2$ commit 0.4025 (variant 1, g = 0.05, 400 episodes); variant 2 best 0.3625; W_v = 0 baseline 0.22; declared bar s2 commit >= 0.80; no g passed | `checks/L4/landmark/l4_ring_landmark_test{,_v2}.csv`; `checks/L4/GATE_RESULT.txt`; `DESIGN_landmark.txt` | OK |
| 67 | Abstract l.30-31 | "(decoding accuracy $0.952$; chance $0.5$)"; "the first did not ($0.501$)" | parity 0.95169, axis 0.50053, n = 10 each | `phase_block_fresh.csv` | OK |
| 68 | Abstract l.31-32 | "without symmetry the two performed alike" | $C_1$ axis 0.9635, parity 0.9626, difference -0.001, exact Mann-Whitney p = 0.393, n = 10 each | same | OK |
| 69 | Abstract l.36-37 | "Silencing ... makes rotated rooms as hard to tell apart as translated ones" | full silence, cross AUC rotation 0.521 [0.461, 0.602], translation 0.499 [0.473, 0.528]; exact Mann-Whitney p = 0.16; criterion 0/8 and 0/8; n = 8 each | `td_value_readout.csv` (70 rows); `learnability_stats.py` section D | OK (number; claim note C5) |
| 70 | Intro l.124-125 | "($0.952$ against $0.967$; $n = 10$ networks each)" | 0.95169 vs 0.96651, n = 10 each. Every full network is above every flipped-bit network (U = 100, p = 1.1e-5). | `phase_block_fresh.csv` | OK |
| 71 | Intro l.126 | "in the $C_1$ arena the two bits are indistinguishable ($0.963$ and $0.964$)" | parity 0.96256, axis 0.96351; p = 0.39 | same | OK |
| 72 | Intro l.128 | "twelve combinations of arena and signal" | 3 arenas x 4 signals = 12 cells, all present | same | OK |
| 73 | Intro l.130 | "($0.248$ against $0.250$ with no heading" | const 0.24784, n = 8; t(7) = -1.36, p = 0.22 | `phase_s4_c4_block.csv` (32 rows) | OK |
| 74 | Intro l.130 | "$0.472$ against $0.5$ with the axis bit" | axis 0.47182, n = 8, all eight in [0.462, 0.483]; t(7) = -14.1, p = 2.1e-6 below 0.5 | same | OK (number; claim note C1) |
| 75 | Intro l.131-133 | transformer "predicts them better than the recurrent networks do" | 2.48e-6 vs GRU 3.21e-4 and LSTM 2.09e-4 (full heading, n = 5 each) | `other_architectures.csv` | OK (number; claim note C6) |
| 76 | Intro l.135-136 | "orbit-phase accuracy differs by at most $0.005$ across the four signals" | k = 0 means 0.5356, 0.5408, 0.5385, 0.5388; spread 0.00518; n = 6 each | `phase_horizon_k0.csv` | OK (number; decoder note C7) |
| 77 | Intro l.139 | "rotated rooms are separated within $1$ to $8$ training episodes" | episodes to criterion 1, 2, 2, 2, 3, 5, 5, 8 (8/8 reach; mean 3.5) | `td_value_readout.csv` | OK |
| 78 | Intro l.150-151 | "a memory of the last room entry that fades within three steps" | as row 34 | `room_entry_control.csv` | OK |
| 79 | Intro l.123, 145, 149, 111 | "five results", "three animal results", "Three limits", "Four terms" | First to Fifth = 5; three citations listed; three limits; partner, orbit, copy, fold = 4 | main_best.tex | OK |
| 80 | Theorem section l.322-324 (B11-02) | decoder holds out "whole trajectories and whole orbits" | Methods l.1655-1662 describe the same block scheme for Tables tab:phase, tab:c4, tab:bound | main_best.tex Methods | OK |

Counts: OK 73 (rows 8-80). MISMATCH 5 (rows 1-5). CANNOT TRACE 2 (rows 6-7, both external
literature numbers with provenance entries). Total 80.

## Claim-strength issues

C1. Intro l.129-131: "in the $C_4$ arena each signal stops at the limit of the group it leaves unchanged
(... $0.472$ against $0.5$ with the axis bit)". All 8 axis networks are below 0.5 (maximum 0.483;
one-sample t(7) = -14.1, p = 2.1e-6). The statement holds for no heading (0.248, p = 0.22) only. "Each
signal" also covers full and the flipped bit, whose four-way accuracy is 0.945 and 0.855 against a limit
of 1.0.

C2. Intro l.127 "the networks reach the limit their inputs set" and abstract "separate the rest as far as
their inputs allow". The 0.024 average hides $C_4$ flipped bit at 0.917 against 1.000 (8/8 below, maximum
0.924) and $C_2$ flipped bit at 0.952 against 1.000 (10/10 below, maximum 0.958).

C3. Abstract "a value taught at one place spreads to exactly its partners". Under the flipped bit in $C_4$,
0.209 and 0.083 of the goal reach the quarter-turn copies (n = 8; Results calls this cell unexplained). By
the Intro's own definition, a partner exists "whether or not the layout has that symmetry", so under full
and the flipped bit the value does not spread to partners (0.001, -0.002). The intended claim is
"places that share its code".

C4. Intro l.121-123 lists "silencing the head-direction signal must fold rotated rooms in the same way"
under "Forced". Two paragraphs earlier the Intro says mazes "only approximate" the symmetry because of the
corridor. Measured, not forced: full silence gives cross AUC 0.521 [0.461, 0.602] and goal leak 0.964
(n = 8). The repetition lesion sweep stops at dose 0.6, where rotation repetition is -0.025 against
0.996 under translation (`lesion_compartments_silence.csv`, n = 8). "The same way" holds for the value
readout only.

C5. Abstract "as hard to tell apart as translated ones". The basis is a failure to reject (p = 0.16,
n = 8 each) plus 0/8 against 0/8 at criterion; it is not an equivalence test. The lesion also lowers the
within-room control (0.997 to 0.906 rotation, 0.976 to 0.939 translation). Results states this; the
abstract does not.

C6. Intro l.131-133 "predicts them better than the recurrent networks do". The comparison is with the GRU
and LSTM, full heading only, not with the main networks, which a reader of the Intro will assume. The GRU
and LSTM under full heading had not converged (SI; GRU selected at step 29,000-30,000), and the training
budgets differ (transformer lr 3e-4, batch 64; GRU lr 1e-3, batch 32; training_log meta).

C7. Intro l.117-118 defines orbit-phase decoding as "tested on trajectories and orbits it has never
seen", then l.134-136 cites tab:horizon for the 0.005 spread. tab:horizon uses the orbit-held-out decoder,
which does not hold out trajectories and reads 0.550-0.584 on codes with no phase information.

C8. Intro l.140 "blocking learning in that room removes the loss". Results: the fall shrinks from 0.023 to
0.003 (rotation 0.002; Wilcoxon p = 0.0078, n = 8). "Removes" is stronger than the Results verb "shrinks".

C9. Intro l.136 "take the predicted form and size". The projected TD fixed point predicts the within-room
AUC under translation at 0.996; measured 0.976 (`td_fixed_point.csv`, translation / mask 0 / auc_within /
fp). The fixed point does not predict the size of the erosion. Kernel theory passes 591/592 at
lambda_rel = 1e-3 but 495/592 at 1e-5 (copy-specific goal 206/296); "nothing fitted" holds per fit, but
the ridge is a chosen setting and only 1e-3 is reported.

C10. Outlook l.1534 "recurrent predictors separate the rest". Under the flipped bit, 4 of 5 GRU and 3 of 5
LSTM networks miss the declared bar, and every GRU and LSTM flipped-bit network is below every main-network
one. Limitations l.1490-1491 says "more weakly", which is correct; the Outlook does not.

C11. Results l.212-213 (B9-02) "rotated rooms are first pulled toward a shared code and only later
separated". Room decoding with held-out paths rises at every checkpoint from step 0 (0.643, 0.717, 0.779
at steps 0, 250, 1,000). What falls first is the variance differing between rooms (0.106 to 0.011), not the
separation. The SI sentence is qualified correctly; the main-text sentence contradicts its decoding readout.

C12. Intro l.49-50 "left repetition across parallel compartments unchanged". Discussion: 65% against
63%, t(10) = 1.06, p = 0.31. This is a failure to reject.

C13. SI si:arch l.402-403 "predict the next view from the current view and the movement signals". The
declared input is [obs_t, act_t, act_{t+1}], so the heading after the step is an input. The SI does not
say so, and the transformer inference ("the turn the agent makes") depends on it.

## Consistency and definition issues

D1. One concept, two terms. The Intro, Limitations and the new SI use "flipped bit", "axis bit", "no
heading"/"nothing"/"none" and "full heading". Results, all tables and figures use \textit{parity},
\textit{axis}, \textit{const} and \textit{full} (55 uses of \textit{parity}). The mapping is never
stated, and the Intro cites tab:phase, tab:c4 and tab:bound, whose columns use the Results names.

D2. "Partner" is used in the abstract and in Intro paragraphs 2, 3, 4 and 6 before its definition in
paragraph 7 ("Four terms carry the rest of the paper").

D3. tabS:dyn shows 7 of the 10 checkpoints (500, 16,000 and 32,000 are omitted) while the text quotes
step 500. The caption does not say the table is a subset.

D4. tabS:dyn step 80,000 gives rotation repetition -0.102 and translation 0.998; Results l.195 and l.203
give 0.997 and -0.080 for "the" two-room networks (n = 8 each). These are different network sets; neither
text says so.

D5. `Report/data/README.md` says the slow-unit arms use "paired seeds 20-27". In `slow_units_room.csv`
the control and slow arms are seeds 0-7; only the j3_comp reference rows are 20-27.

D6. Abstract and Intro give the C2 result as "the first did not (0.501)" and the axis/no-heading pair as
0.501 (row 3). tab:phase and the SI pRNN row give 0.501 / 0.502. Use both values or name one condition.

## Citations for human review (not looked up)

- keinath2020 (Limitations l.1503-1504): "Mice keep a code for the most recent entryway of a compartment
  for seconds". The provenance quote says remapping was reliable in data at least 5 s after entry; "for
  seconds" may understate a code that lasts the whole visit. The mouse layout is one compartment with two
  entryways (provenance note), not two rooms.
- keinath2017 (l.1507-1508): "Disoriented mice in a symmetric chamber adopt one of the symmetry-related
  orientations of their map". The bib entry is a rectangular-chamber reorientation study; check that
  "adopt one of the symmetry-related orientations" matches its result.
- grieves2016, harland2017 (Intro l.79-80): "accounts ... credit the amount of directional information
  derived from self-motion". The Grieves wording quoted in the Discussion is "directional information
  derived from the animal's self-motion"; "amount" is added by us and sets up the contrast the paper tests.
- grieves2016 (Intro l.46-47): "repetition largely disappeared" against the quoted "significantly less
  place field repetition was apparent".
- smith2019 (Intro l.51-52, l.147): "only half" (row 4) and "slower learning to tell rotated rooms apart
  after the lesion". Smith reports fewer rats reaching criterion. The model lesion is applied after
  training; the Intro does not say so (Discussion l.1092-1094 does).
- jeffery2023 (Intro l.80-82): "relates repetition to the translational symmetry of the layout and the
  rotational asymmetry of the head-direction signal".
- george2021, raju2024 (l.82-83): "resolve aliased views by the sequence that led to them".
- ravindran2004, vanderpol2020 (l.83-84): "merges states that a symmetry maps onto one another".
- levenstein2024 (l.75-77): "whether a spatial map forms at all depends on the training objective and on
  the movement signals". Results l.744 paraphrases the same paper more narrowly.
- jacob2017, zhang2022, lachance2024 (l.86-87, l.106-107): coexistence of symmetric and symmetry-breaking
  head-direction cells; "the axis bit behaves like the bidirectional head-direction cells of
  retrosplenial cortex".
- wills2010 (l.156): cited for "controlled rearing". The bib title is "Development of the hippocampal
  cognitive map in preweanling rats", a developmental time-course study; check that it supports
  controlled rearing.
- spiers2015 (l.43-44): "CA1 place cells fire at the same relative location in each" compartment.
- Novelty claim (l.84-85): "None separates how much a signal tells about heading from whether it reads
  differently at symmetric places". Check against `scratch/rewrite/LIT_CHECK_novelty.md`.
