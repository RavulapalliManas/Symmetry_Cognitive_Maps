# Round 6 design: payoff titration and the k = 1 door test (DRAFT, awaiting user approval; nothing launched)

Status: needs a GPU run (estimated $5 to $6). Per the standing rule, no training starts before the user approves.

## Question

Round 5 shows that a room report at the predictive payoff RATE keeps the room (0.668 against 0.009).
The payoff calculation (`data/payoff_ratio.txt`) says the predictive payoff is 337.5 times smaller
per event. Two questions follow:

- A. Does retention follow the expected payoff (rate x size), with prediction sitting below the
  threshold? Or does rarity matter beyond the expected payoff?
- B. Is the learned door advantage (section 4.2 of RESULTS_20261006.md) produced by the predictive
  value of the room? A k = 1 predictor gets exactly zero value from the room (worth k = 1 is about
  1e-37, `worth_summary.csv`).

## Biology

Behavioural tagging and synaptic tagging and capture (Frey and Morris 1997, from memory; verify
before citing) say that the persistence of a memory depends on the strength of the reinforcing
event, not only its frequency. Part A is the model's version of that question for a context memory.
Part B asks whether the hippocampal map holds context longer where the context predicts what comes
next. Doorways and event boundaries are candidates in the animal (Keinath 2020 last-entryway coding,
already in the paper).

## Minimal change

Round 5 trainer (`experiments/run_round5_train.py`), translation two-room maze, j3_comp settings and
initial weights, seeds 20-25, 80,000 steps. One change per arm.

Ensemble 1 (vmap, k = 5; 9 arms x 6 seeds = 54 networks):

| Arm | room_weight w | room_p p | Expected payoff relative to prediction |
|---|---|---|---|
| base_tr | 0 | 0 | 0 (prediction only) |
| sp_peq | 1 | 2.37e-5 | 1 |
| sp_10 | 1 | 2.37e-4 | 10 |
| sp_68 | 1 | 1.6e-3 | 68 |
| sp_338 | 1 | 8e-3 | 338 (Round 5 anchor, same run) |
| dn_peq | 2.37e-5 | 1 | 1 |
| dn_10 | 2.37e-4 | 1 | 10 |
| dn_68 | 1.6e-3 | 1 | 68 |
| dn_338 | 8e-3 | 1 | 338 |

"sp" arms are sparse (rare, full-size events). "dn" arms are dense (every room step, small events),
at the same expected payoff.

Ensemble 2 (k = 1; 6 networks): base_tr with K = 1. This needs code: r3.K is a module constant, and
the k = 1 model must load j3_comp initial weights (check that the shapes match) or use fresh seeded
weights (then report that the initial weights differ). It is a separate process, so it does not
share the vmap ensemble.

## Controls

- base_tr and sp_338 repeat Round 5 inside the same run.
- Unit tests, as Round 5: arms differ only in (w, p); dense arms equal Round 3 roomaux when w = 1;
  the sparse arm at p_eq keeps about 0.028 room steps per network per update (expected
  2.37e-5 x 1,200).
- k = 1 networks: check that their prediction loss converges. Check that room memory at lags 6-10
  is above the floor (excess >= 0.10); otherwise B is uninformative.
- Untrained j3_comp (step 0) door contrast is the input-driven baseline: 0.045 (lag x moves,
  lags 11-25).

## Declared predictions (fixed before training)

- R1 (payoff law, A). Median retention (rho_tail_net_logit, lags >= 20) <= 0.10 in sp_peq and
  dn_peq. Against: >= 0.30 in either.
- R2 (size, not rarity, A). At each expected-payoff level, the dense and sparse medians are within
  0.15 of each other. Against: a difference > 0.30 at any level. If dense is lower at equal payoff,
  rare large events matter (consistent with tagging). If dense is higher, small steady gradients win.
- R3 (monotone, A). Within each family, the median rises with payoff (Spearman over 24 networks,
  one-sided p < 0.05).
- R4 (k = 1 door test, B). In k = 1 networks, the near-minus-far contrast (lag x moves, lags 11-25)
  is <= 0.09, that is, the untrained baseline plus 0.05. Then the learned door advantage needs a room
  that has predictive value. Against: >= 0.15 (a learned door advantage without predictive value).
  Uninformative if k = 1 excess at lags 6-10 near the doors is < 0.10.
- R5 (map intact). Median Q >= 0.95 in every arm.

## Evaluation

As Round 5: `analysis/r3_eval_worker.py` -> `stage2_retention.py --knn` on ckpt_final. Door test:
`bisimulation_k.py --part decode --max-elig 120000 --ckpts` plus `k2_door_moves.py`, with the
validations of `k2_door_lag.py`.

## Budget

Round 5 ran S = 30 in 72 min on one g6e.xlarge (L40S). S = 54 is estimated at about 130 min, and the
k = 1 ensemble at about 30 min. Total is about 3 h at $1.861/h, that is $5 to $6. It uses the same
launch package and guard as Round 5, with S3 prefix capstate/acq/round6/.

## What each outcome means for the paper

- R1 and R2 hold. Over-folding is a payoff-size effect. The predictive objective pays about 1/340 of
  what a memory needs. This answers Bengio 1994 directly: the dependency is learnable, and prediction
  does not pay for it.
- R2 fails with dense < sparse. Rare, large events matter beyond the expected payoff. This is a
  tagging-like rule, and a stronger biological link.
- R4 holds. The learned door advantage needs predictive value. Prediction shapes where the map keeps
  context, within a recency window. This supports your "how soon" factor.
- R4 fails. The door advantage is a learned dynamic that predictive value does not explain. The text
  must then say "door-specific", not "need-specific".
