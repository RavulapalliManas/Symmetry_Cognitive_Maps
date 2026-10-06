# Bridge experiment for the NEXT paper: does rearing leave a lasting mark? (sketch; not for the symmetry paper)

## Question

Rotated-room networks hold the room in bistable attractors when heading is correlated with the room.
Round 4 removed the attractors by decorrelating heading (38/120 against 0/120; quoted from the
Round 4 summary in work state, not recomputed here). Do attractors that formed under one rearing
statistic persist after the statistic changes?

## Design (minimal)

- Rear: the Round 4 correlated-heading networks (they have attractors).
- Move: continue training in the decorrelated environment for 0, 2k, 8k, 32k, 80k steps.
- Control: networks reared decorrelated from the start, trained for the same total steps.
- Measure: attractor count (r4_eval_dynamics.py), room retention (stage2_retention.py), prediction
  loss.

## Predictions to declare before training

- Lasting mark: attractor count stays above the control for >= 32k steps after the move.
- Transient: attractors fall to the control level within 8k steps.
- Either result sets the program: a lasting mark supports "rearing statistics shape adult maps"; a
  transient one says the program needs a different mechanism (for example, plasticity that falls
  with age).

## Lab against wild (prediction only, untested)

A home cage samples every heading everywhere, so heading does not mark context. Natural routes tie
heading to place. If the mechanism holds, cage-reared learners build weaker persistent context codes.
