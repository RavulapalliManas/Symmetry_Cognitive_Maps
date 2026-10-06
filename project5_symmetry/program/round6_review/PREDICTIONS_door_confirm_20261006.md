# Declared before analysis, 2026-10-06: confirmation of the exploratory door effect (RESULTS_20261006.md, 4.2)

Networks (none used in the exploratory analysis): round 3 base_tr seeds 20-25 (~/symm/runs_round3/gpu/runs/base_tr)
and round 5 base_tr seeds 20-25 (~/symm/runs_round5/gpu/runs/base_tr), ckpt_final. Prediction only, no room report.
Limit stated in advance: they share initial weights with j3_comp seeds 20-25 (different training randomness), so they
confirm across training runs, not across initializations. The L5 controls already gave a cross-initialization check.

Pipeline, unchanged: bisimulation_k.py --part decode --max-elig 120000 --ckpts; k2_door_moves.py --lags 11,25;
k2_door_lag.py (validations V1-V3 must pass).

C1 (door effect). Lag x moves matched near-minus-far excess, lags 11-25: mean over the 12 networks >= 0.10 and >= 10
    of 12 positive. Against: mean < 0.05 or <= 8 of 12 positive. Between: partial. (Exploratory values: 0.210 j3_comp,
    0.198 L5; untrained 0.045.)
C2 (window). Pooled lag > 20 near-minus-far excess: mean < 0.05 (the room is lost near doors too beyond the window).
C3 (negative control). Realized d5 contrast at lag > 20, near: mean within +-0.05.
2026-10-06T14:54:40Z
