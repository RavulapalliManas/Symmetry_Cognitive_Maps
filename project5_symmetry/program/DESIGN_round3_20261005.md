# Round 3: making over-folding, its mechanism and the teleport lag robust and causal (2026-10-05)

Approved by the user on 2026-10-05 ("Do this", for items 1-7 below). Predictions are declared here before any run and
are not edited afterwards; failures will be reported. Every job on cpu-angad runs with OMP/OPENBLAS/MKL threads = 4,
torch threads <= 4, `nice -n 19`, peak memory < 2 GB per process, and the total across round-3 jobs <= 24 threads.
Networks: j3_comp two-room translation and rotation, full signal, seeds 20-27 (final and training checkpoints).

## A. Analyses on saved networks (no training)

### 1. Find the memory and switch it off (translation)
Window subspace W: principal directions of (state on a path) - (state on the paired path entering the other room),
pooled over lags 0-30 after the last informative step (not 0-5 as before). Report dim at 80/90/95/99%.
- M1. Ablating W at every step from the last informative step on drops room decoding on post-junction steps to the
  floor (<= floor + 0.03) at lags where intact decoding is >= 0.9, while within-room position R^2 stays >= 0.9 x intact.
- M2. A random subspace of equal dimension and equal variance drops room decoding by at most one third of the drop
  that W produces, and costs the map at least as much as W.
- M3. Swapping the W component with the paired path's at lag L flips the room readout on >= 0.8 of paths for L <= 10
  and on <= 0.2 for L >= 30 (the swap works only while the memory exists).

### 2. Does the attractor cause the teleport lag? (rotation)
- C1. Kicking the state at the teleport step to the nearest state of the new room's basin (the B-room state at the
  same position, heading and input) removes the lag: readout says room B on >= 0.8 of teleports within 1 step.
- C2. Across teleports, the lag (steps to p(B) > 0.5) correlates positively with the depth of the pre-teleport state
  in the old basin, measured as its distance to the separatrix along the line to the B-room state
  (Spearman >= 0.3 pooled, positive in >= 6 of 8 networks).
- C3. A kick of equal size in a random direction does not remove the lag (switch within 1 step on <= 0.1).

### 3. Teleportation, robust
- R1. The rotation lag (median steps to switch) stays within 4-10 steps across teleport time since entry, position
  class (centre, wall, corner) and heading; it is not driven by one subset.
- R2. A decoder-free readout (which room's next views the network predicts better) gives a median lag within 2 steps
  of the decoder's.
- R3. Translation, teleporting 3-8 steps after the junction while the room is still decodable (>= 0.9): the readout
  keeps the OLD room until the memory fades (median lag >= 8 steps; the input never tells it otherwise), and the
  ideal observer also keeps the old room (it cannot detect the teleport).

## B. Experiments that need training (approved)

Each adds one change to the j3_comp setup, trains n = 6 seeds per arm (unless the timing pilot forces fewer; the
number is then reported), and is evaluated with the program retention pipeline (Definition 5 lag) and the exact
ceiling. A same-seed baseline arm (unchanged j3_comp settings) is trained alongside each, so every comparison is
within one training run.

### 6. Truncation control (biology: none; this is a control on the training setup)
Change: paths of 600 steps and truncated backpropagation over 600 steps (was 200 / 200). Translation.
- T6a (Account B, credit decays within the window): the retention half-lag grows by less than 50% (from about 14.6).
- T6b (artefact): the half-lag grows by more than 100%.
Either outcome is reported; values between are reported as such.

### 5. Capacity control (biology: an explicit context signal, as a downstream area might teach)
Change: an auxiliary loss that predicts the room label from the hidden state on every room-interior step,
weight 1 relative to the view loss. Translation.
- K5. The tail retention rho on post-junction steps is >= 0.8 (the network can hold the room when rewarded), and
  map quality stays >= 0.9 x baseline. If rho stays <= 0.2, capacity, not the learning signal, limits memory.

### 7. Why rotated rooms build memory (biology: decorrelate the heading signal from the room)
Change: during training only, the heading input is replaced by the heading of an independent random walk (same
marginal statistics, no relation to the room); evaluation uses the true heading. Rotation.
- H7. With identical held inputs, the number of positions with two room-specific stable points falls from 44/160
  (baseline) to <= 8/160: the attractors come from the heading-room correlation in the training input.

### 4. Delay against worth (biology: when the reward-relevant consequence of a cue arrives)
Two phases. Phase 1 (no training): using analysis/worth_exact.py, search maze variants (corridor and door geometry
in the two-room family) for pairs with predictive worth v within 10% of each other and mean clue-to-payoff delay
differing by at least 2x. Report the pairs; training starts only after the pairs are found and written below.
- D4 (Account B): retention half-lag follows the delay (longer delay, shorter retention relative to the payoff) and
  not v. Claim 5 (worth decides) predicts equal retention for equal v.
