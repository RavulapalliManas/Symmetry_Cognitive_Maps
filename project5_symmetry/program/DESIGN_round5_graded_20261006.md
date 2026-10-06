# Round 5: does room retention rise with how often the room is rewarded? (2026-10-06)

Approved by the user on 2026-10-06 ("do these", GPU run of about $5). Motivation: the over-folding account says the
prediction objective rewards the room memory too rarely. Round 3 measured only the endpoints: unchanged training keeps
a fraction 0.021 of the ceiling at lags >= 20, and a room-report loss on every room step keeps 0.990 (6 seeds each).
The room changes the next five views on 0.8% of the steps where it is known. Round 5 fills in the curve between the
endpoints.

What this tests and what it does not. The manipulation varies the rate of a SUPERVISED room reward. It does not vary
how often the room helps prediction. A monotone curve supports "retention scales with how often the memory is
rewarded" and places the predictive payoff rate (0.8%) on that curve. It does not show that prediction's payoff is
what sets retention in the baseline: the size of one supervised reward and of one predictive payoff differ, and are
not matched.

Design. Translated two-room maze, j3_comp settings (hidden 500, k = 5, T = trunc = 200, B = 8, 32 anchors, 80,000
steps), seeds 20-25, initial weights of j3_comp (the same for every arm of a seed). One vmap ensemble of 30 networks.
- Arms: base_tr (p = 0, rerun), room_p008 (p = 0.008), room_p040 (p = 0.04), room_p200 (p = 0.2), roomaux (p = 1,
  rerun). The levels are spaced by a factor of 5 on a log scale. p = 0.008 matches the measured payoff rate.
- Sparse room report: each room-interior step is kept with probability p (per-network generator 70,000 + seed, so
  the kept sets are nested across arms of one seed). The cross-entropy sums over kept steps and divides by the count
  of ALL room steps, so the expected room gradient scales with p. At p = 1 this is round 3's loss bit for bit.
- Code: experiments/run_round5_train.py; tests/project5_symmetry/test_round5_train.py (6 tests: arms differ only in p,
  p = 1 equals round 3 bit for bit, denominator = all room steps, nested kept sets with rate p, room loss scales
  with p, CPU ensemble smoke). 21 tests passed on cpu-angad with test_round3_train.py (2026-10-06).
- Reruns of p = 0 and p = 1 in the same ensemble give same-run endpoints; the per-step random stream of round 3 is
  not reproduced, so round-3 values are a replication check, not the comparison.

Evaluation, exactly as round 3 (analysis/r3_eval_worker.py -> stage2_retention.py --knn, final checkpoint): per
network the normalized retention at lags >= 20 (rho_tail_logit, fraction of the ceiling above the floor), the half
lag (half_lag_logit), and map quality Q (within-room position R^2).

Declared predictions (before training; failures will be reported):
- P0 (replication): base_tr median rho_tail <= 0.10 and roomaux median rho_tail >= 0.90 (round 3: 0.021, 0.990).
- P1 (monotone rate law): rho_tail increases with p. Test: Spearman correlation between p (rank) and rho_tail over the
  30 networks, one-sided p < 0.05, AND arm medians in the order p = 0 <= 0.008 <= 0.04 <= 0.2 <= 1.
- P2 (rarity at the measured rate): median rho_tail at p = 0.008 is < 0.5. If it is >= 0.5, a reward at the measured
  payoff rate is enough to keep the room, and rarity alone does not explain over-folding; the reading then shifts to
  the size of the predictive payoff.
- P3 (graded, not a switch): at least one of p = 0.04, 0.2 has a median rho_tail strictly between 0.10 and 0.90. If
  every intermediate arm is <= 0.10 or >= 0.90, the result is a threshold, and the word "law" is not used.
- P4 (map intact): median Q >= 0.95 in every arm.
Secondary (reported, not declared): half lag against p; final prediction loss against p.

Budget: one on-demand g6e.xlarge (L40S), us-east-2. Round 3's S = 24 ensemble took 85 min; S = 30 is estimated at
about 110 min plus setup. Estimated cost about $4 at $1.861/h. Instance-local shutdown timer 3.5 h; independent guard
on cpu-angad. S3 prefix capstate/acq/round5/.
