# Designs: successor-representation test (done), and view size × arena size (awaiting approval)

Date: 2026-10-04. Status: SR test RUN (no training). View × arena grid NOT RUN; needs the user's approval
before any GPU time (standing rule: design, controls and predictions reviewed before training).

## 1. Successor-representation (SR) test — done

Question (reviewer T6Hv, W4): does the learned code match the SR of the full arena or of the folded arena,
and does the SR describe the code better than a plain smooth spatial kernel?

Method: `analysis/sr_alignment.py`. Exact SR of the training random walk on the 1,296 position-heading
states of each arena (gamma 0.5, 0.8, 0.9, 0.95), marginalised to positions; folded SR = orbit average;
sham-folded SR = average over a translation by half the arena; Gaussian kernels on the arena and folded
metrics (sigma 1-4 cells) as the smoothness control. Linear CKA against the network's position-mean kernel.
Self-test on synthetic codes with known answers: PASS (all four codes assigned to their own family).
Predictions written to `~/symm/results/checks/sr/PREDICTIONS_20261004T104500Z.txt` before the first network
was read. Data: `Report/data/sr_alignment.csv` (72 networks: s2 and s4, 4 signals).

Results:

| Prediction | Result |
|---|---|
| P1, C2: axis and const prefer the folded SR at every gamma | HELD: 10/10 and 10/10 |
| P1, C2: full prefers the full SR at every gamma | HELD: 10/10 |
| P1, C2: half prefers the full SR at every gamma | FAILED: 0/10 (7/10 prefer the folded SR at every gamma; mean CKA 0.477 folded against 0.475 full) |
| P1, C4: const prefers the folded SR; full prefers the full SR | HELD: 8/8 and 8/8 |
| P1, C4: half prefers the full SR | FAILED: 0/8 (8/8 prefer the C4-folded SR) |
| P2: axis and const prefer the true folded SR over the sham at every gamma | HELD: 10/10 and 10/10 |
| P3: the SR beats the best smooth Gaussian kernel (folded for axis/const, full for full/half) in ≥ 8/10 | FAILED: 0/76 networks; the Gaussian kernel matches better in every network |

What it means:
1. The SR adds nothing beyond a smooth spatial kernel here. The paper should demote the SR remark to a closing
   note, as T6Hv offered. We can say we tested it: a learned code that matches a folded smooth kernel need not
   match the folded SR any better.
2. Kernel similarity does not tell half from a fold. Half networks separate corresponding positions
   (disambiguation accuracy 0.952) but their overall similarity structure is as close to the folded kernel as
   to the full one. This agrees with the cosine of 0.741 between corresponding states under half: a signal that
   reads differently at corresponding positions still leaves their states fairly similar. Global similarity
   measures (CKA, RSA) are therefore not a test for the fold; the decoder is. This joins the paper's warning
   about single-cell symmetry scores.

## 2. View size × arena size — proposed, NOT run

### Question
Does the current-input limit of Eq. 1 predict what the networks can separate, or does memory let recurrent
networks go beyond it? And does the fold stay exact, and the separation under half survive, as the arena
grows and the view shrinks?

Why this matters: the second cold read showed that Eq. 1 is a bound for a decoder of the current input, not
for a recurrent network. Varying the view moves that limit by a computable amount, so the experiment can show
whether memory adds anything. Arena size tests the theorem's claim that size does not matter for the fold,
and asks whether separation under half needs more memory in a larger arena.

### Biology
Rats see far; the 7×7 egocentric view is one of the model's largest departures from biology. Larger
environments are where place fields multiply and grow; the rodent compartments were small. A smaller view
makes the agent rely more on its own memory of movement, as an animal in the dark does.

### Minimal change
Only two numbers change: the view size F (MiniGrid `agent_view_size`) and the arena side N. Everything else
is the main sweep: pRNN_th, hidden 500, k = 5, 80,000 steps, same optimiser, same random-walk policy,
10,000 trajectories of 200 steps per dataset, same four head-direction signals.

One engineering change is needed. The landmark layouts are written for N = 18. For other sizes the same
shapes are scaled to the arena (landmark area kept at the same fraction of the floor) and rotated about the
arena centre. A check run before any training must confirm, for every (N, arena): (a) corresponding
position-heading pairs give identical views (zero pixel mismatch) in C2; (b) no two landmarks overlap; (c)
the C1 layout has no symmetry (no rotation maps it onto itself).

### Grid
- View F ∈ {3, 5, 7, 9} (MiniGrid needs odd F ≥ 3; F = 7 is the main sweep).
- Arena N ∈ {12, 18, 24} (even, so no rotation fixes a cell).
- Arenas C1 and C2 (C4 dropped to save cost; the theorem's C4 test is already done).
- Signals full, half, axis, const. n = 6 networks per cell.
- 4 × 3 × 2 × 4 × 6 = 576 networks. The view size changes the network's input layer, so each view is one
  ensemble job; arena size changes only the data. Cost estimate from past runs (112 networks at about 265 ms
  per step on the L40S, 80,000 steps, about 6 hours): four jobs of 144 networks, roughly 7 to 9 hours each,
  about 30 GPU-hours in all, plus 24 trajectory datasets generated on cpu-angad. If memory per job is too high
  at F = 9, split that job in two.

### Computed before training (no network needed)
For every (F, N, arena, signal), the current-input limit of Eq. 1 by enumerating all position-heading pairs.
This is cheap and is run first. If the limit barely moves across F (for example, because landmarks are visible
from almost everywhere), the view part of the grid is uninformative and should be redesigned before any GPU time.

### Readouts
Path-held-out disambiguation accuracy (main readout); within-domain R²; the variance share that differs
between corresponding positions; and the mirror-identity check (largest state difference between a trajectory
and its rotated copy) for axis and const in C2.

### Predictions (to be declared in a time-stamped file before training)
- V1 (theorem, should hold): in C2, axis and const read within the path-held-out decoder's floor
  (0.477–0.507) and the mirror-identity difference is 0.000, at every F and N. A failure would mean a bug in
  the new layouts, not a failure of the theorem; check (a) above guards it.
- V2 (the real question): in C1, where the current-input limit falls below 1 at small views, recurrent
  networks exceed it. Rule: at the smallest view where the limit is below 0.90, every network exceeds the limit
  by at least 0.02. Prior about 0.6: the networks receive their own movement and can integrate it, but the
  path-held-out decoder is conservative.
- V3: the separation under half in C2 shrinks as N grows and as F shrinks (Spearman correlation of the per-cell
  mean with N negative, with F positive). Prior about 0.5. A flat result would mean that one bit plus memory
  suffices at every size tested.
- V4: in C1, axis and half stay indistinguishable at every F and N (|difference| < 0.02), as in the main sweep.

### What would change the plan
- If the Eq. 1 limit is flat across F: drop the view axis, keep arena size.
- If check (a) fails at some N: fix the layout before training; do not train on an asymmetric "C2".

### Order
1. Layout code and the three checks (CPU, hours).
2. Eq. 1 limits for the whole grid (CPU, minutes). Report to the user.
3. Write the predictions file. User approval. GPU runs.

## 3. Cheap check, run 2026-10-04 (analysis/view_arena_bounds.py; Report/data/view_arena_bounds.csv)

Layout checks pass for N = 12, 18, 24: the scaled C2 layouts give zero view mismatch between half-turn partners
at every view size; the scaled C1 layouts have no rotational symmetry; landmark fraction 0.26-0.29 at every size.
The code reproduces the paper's value at N = 18, F = 7 (C1 axis limit 0.967).

Current-input limit for axis and const in C1 (full and half are always 1; C2 axis and const are always 0.5):

| N \ F | 3 | 5 | 7 | 9 |
|---|---|---|---|---|
| 12 | 0.941 | 0.958 | 0.958 | 0.958 |
| 18 | 0.905 | 0.962 | 0.967 | 0.968 |
| 24 | 0.875 | 0.949 | 0.969 | 0.971 |

Consequence: the limit moves only at F = 3 (and most at N = 24). Views 5, 7 and 9 give nearly the same limit,
so they cannot test whether memory beats it. The informative cells are F = 3 against F = 7, at N = 18 and 24.
Revised grid: {C1, C2} x {axis, half} x F {3, 7} x N {18, 24} x n = 5, minus the existing F = 7, N = 18 cells:
60 new networks, two ensemble jobs (one per view size), about 3 to 4 GPU-hours.
