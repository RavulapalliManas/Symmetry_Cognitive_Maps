# Round 4: does a decorrelated heading remove the rotated-room attractors when the room stays identifiable? (2026-10-06)

Approved by the user on 2026-10-06 ("do this") after the round-3 confound: decorrelating the heading in training
(arm hdwalk) also removed all room information (room decoding 0.518), so the loss of room-specific attractors
(1/120 vs 31/120) could not be attributed to the heading-room correlation.

Design. Rotated two-room maze, full head-direction signal at evaluation, j3_comp settings (hidden 500, k = 5,
T = trunc = 200, B = 8, 32 anchors, 80,000 steps), seeds 20-25, initial weights of j3_comp. Room B's views carry a
tint cue of strength d' = 6 under pixel noise sigma = 0.05 on every training draw (and at evaluation), so that a single
view identifies the room with probability Phi(3) ~ 0.9987 (verify by enumeration before training).
- Arm A (cue): true heading during training.
- Arm B (cue + hdwalk): during training only, the heading input is that of an independent random walk (as round-3
  hdwalk); evaluation uses the true heading.
Both arms identical otherwise (unit-tested). Evaluation exactly as round 3: room decoding, map quality Q, fixed points
with identical held inputs (iterate finder, tol 1e-2, 20 positions per network); the cue is present in the held input
for both rooms' own views (identical held input = the same view and heading pixels, so the held cue is the same; also
report fixed points with each room's own cued view held).

Declared predictions (before training; failures will be reported):
- P0 (manipulation check): room decoding >= 0.95 in both arms (the room is identifiable in both).
- H8a (attractors need the heading-room correlation): arm B has <= 6/120 positions with >= 2 room-specific stable
  points while arm A has >= 20/120.
- H8b (attractors need only an identifiable room): arms A and B differ by less than 10/120 positions.
Exactly one of H8a/H8b is expected to hold; if neither, the result is reported as intermediate.
Budget: user cap $30 total for rounds 3-4; round 3 used about $7.5. Instance-local shutdown timer 3 h.

Amendment before launch (2026-10-06): d' = 6 at the nominal per-pixel tint (0.0247) rounds to 6/255 in 8-bit paths
(effective d' 5.71 < 6). The cue is therefore set to 7/255, effective d' = 6.66, single-view room identification
0.99960 by enumeration (576,000 draws; closed form 0.99956). Predictions unchanged. Evaluation must add the same cue
(7/255, sigma 0.05) to both rooms' views.
