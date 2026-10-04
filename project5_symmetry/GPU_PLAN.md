# L40S session plan (symmetry paper)

Written 2026-10-02. Decision D6: compute on an L40S. Provider not yet chosen (see the end).
Every job below serves an item in `MASTER_TODO.md`. Nothing here belongs to the next paper.

## Why the session is needed
- The 112 trained checkpoints are only on the Crucial X6 drive, which is unavailable.
  Retraining gives fresh checkpoints, and it doubles as a seed-replication check (E5).
- Three items need new training: the annulus winding test (B1), the objective control (E3), and
  the learned-compass and compartment sets that the CPU analyses (E4, C2) read.

## Jobs
| Job | Serves | Arenas x conditions x seeds | Models | Graph |
|---|---|---|---|---|
| J1 | E5 replication; checkpoints for A2, E1, C1 | s1, s2 (10 seeds), s4 (8 seeds) x 4 encodings | 112 | k = 5 |
| J2 | E4 anchoring vs folding | s2 learned (angular-velocity) compass x 10 | 10 | k = 5, AV input |
| J3 | C2 Grieves analogue | two-room translation and rotation x 8 | 16 | k = 5 |
| J4 | B1 winding test | annulus-C2 x 4 encodings x 6 | 24 | k = 5, new arena |
| J5 | E3 objective control | s2 x 4 encodings x 6 x delayed reconstruction (d = 1, 3) | 48 | new target |

Total: 210 models, 80,000 steps each.

Runtime estimate [INFERRED]: on an RTX 5090, one model-step took 0.90 ms inside a vmap ensemble
(memory note, measured 2026-07-10). That gives about 4.2 GPU-hours for 210 models. L40S speed is
not measured; budget 6 to 8 hours. Each distinct graph (k, input type, objective) is a separate
ensemble and compile.

## E3 design (decided 2026-10-02)
- **Rejected:** "masked current view". Inferring a view the network cannot see, from its past, is
  one-step prediction, so it is not a non-predictive control.
- **Chosen:** delayed reconstruction. The target at step t is the view at step t - d, for d = 1 and
  3. The task needs memory of past views and needs no inference about unseen views.
- **Predictions:**
  - If the axis/parity split needs prediction, delayed reconstruction folds under every encoding,
    as the k = 0 autoencoder does.
  - If the split appears, memory alone is enough, and the claim at line 638 must change to "an
    objective that needs memory of the path".
- **Implementation:** a subclass of `pRNN_th` that overrides `restructure_inputs` to shift the
  target back by d steps, and masks the loss for the first d steps. Shared training code is not
  modified. Test before training: the target at step t equals `obs[t - d]`.

## Before the GPU starts (CPU, cpu-angad)
1. Generate trajectories for any arena not yet cached: annulus-C2 is new; the others use
   `generate_dataset` with the recorded settings (10,000 trajectories x 200 steps).
2. Write and test the J5 subclass.
3. Copy code, trajectories and a run registry to the GPU box. One writer per output directory.

## After training (on the GPU box CPU, or cpu-angad)
- J1: recompute Table 2 (phase decoding). Replication passes if *axis* is about 0.55 and *parity*
  about 0.96 in C₂. Then run A2, E1 and C1.
- J2: E4. J3: C2. J4: B1 (persistent H1 plus circular coordinates; diffusion-map fallback).
  J5: phase decoding for E3.
- Copy every CSV to `Report/data/` with a README entry. Copy checkpoints to durable storage.

## Provider (your decision)
- **AWS:** the `aws` CLI is configured here; g6e instances carry L40S.
- **RunPod:** used for this project before (May 2026), but there is no RunPod CLI or key on this
  machine.
- **GCP:** `gcloud` is configured (a personal project). I have not checked L40S availability there.

Tell me which provider and account to use, and a spending cap. I will not launch anything before
that.
