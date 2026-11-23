# Phase 0 report (no training), 2026-10-12

All runs used the paper's 8 translation networks, `~/symm/runs_l40s/j3_comp/compartment/translation/seed_20..27/ckpt_80000.pt`
on cpu-angad. Every analysis function is `stage2_retention`'s, unchanged. The tables and figures are in `reports/data/`.
The raw outputs and per-run provenance (source revision plus the sha256 of every imported file) are in
`~/symm/results/project7/phase0/`.

**Status.** Phase 0 is complete. On 2026-10-12 the user moved the direction toward the closed loop between
policy and map, and toward replay under internal and external state. Phases 1 to 3 of the retention plan are
on hold. Nothing has been trained or spent.

## What ran

| Part | Jobs | Result | Wall time | Peak memory |
|---|---|---|---|---|
| Tests | 30 | 30 passed (`tests/project7_retention`) | 17 s | — |
| 4.1 path artefact | 144 (8 networks x 9 path sets x 2 clocks) | 144 succeeded after one fix (see Problems) | about 1 min each | 1.48 GB |
| 4.2 visit length | 1 | succeeded | 38 s | 0.48 GB |
| 4.3 larger rooms | 48 (8 networks x 3 sides x 2 clocks) | 48 succeeded | about 1 min each | 1.35 GB |

**Regression gate.** In random-walk mode, the policy-stepped generator reproduces
`generate_trajectories.collect_trajectory` exactly for 5 seeds. It also reproduces the stored training paths
`traj_00000` to `traj_00003` exactly.

**Shared probe set.** `pathsets/probe_side6.npz`: 10,000 random-walk paths of 200 steps, seed 20261011,
sha256 `80804ed6…`.

## 4.1: what the paths alone do to the measures

The networks are unchanged, so every difference between policy paths and the probe set comes from the paths.
The values below are the paired difference (policy minus probe), median over 8 networks on the junction clock
(`data/phase0_41_artefact.csv`, `data/phase0_41_floors.csv`).

**Half-life.** The probe median is 14.90 steps (SD 0.76 across networks).

| Policy | Difference (steps) | Range |
|---|---|---|
| Wall-following | +8.92 | 7.03 to 10.63 |
| Home base | -2.08 | -4.42 to -1.04 |
| Alternation, T = 10 / 15 / 30 / 60 | -0.05 / -0.48 / -0.76 / -0.87 | — |

**The half-life cannot be measured on short-visit paths.** At T = 5 and under long/short stays, it is infinite
in 8 of 8 networks. Visits end before retention drops, so these arms must be measured on the probe set.

**Room decoding A becomes invalid under asymmetric policies.** On long/short paths it rises by 0.43 against a
probe value of 0.509 (SD 0.007). The room then correlates with time since entry, so this measure cannot be
compared across policies.

**Retention at lags of 20 or more (R20).**
- The probe value is 0.012 (SD 0.030).
- Wall-following shifts it by +0.24.
- Home base shifts it by -0.10.
- It is undefined where visits end before lag 20.

**Other measures.**
- Within-room position Q: the largest shift is -0.020, under alternation T = 5, against 0.998.
- Prediction loss: the largest shift is +0.0006, under alternation T = 5, against 0.0004.

**Rule for later policy comparisons.** Compare networks on identical paths. Any comparison across different
path sets has to clear these differences.

## 4.2: visit length under the paper's walk

Data: `data/phase0_42_stays_summary.csv`.

**Half-life.** It recomputes to 14.62 steps from `Report/data/stage2_retention_networks.csv` (n = 8, range
13.94 to 15.68).

**Visits without the 200-step cut.** 500 paths of 20,000 steps give 18,435 complete visits. The mean visit is
416 steps, the median 276, and the 10th to 90th percentiles are 18 and 999.

**Visits in the training stream.** 3,292 of the 4,384 visits that begin inside a path are cut by the path end.
The Kaplan-Meier median is not reached within 192 steps, and the mean restricted to 192 steps is 147.

**Knowable room steps.** On 2,000 store paths, 19.4% of 302,376 room steps are knowable, with a ceiling of at
least 0.99. The paper reports 20.6% from a different sample of 2,000 paths.

**Share of knowable steps past the memory.**

| Clock | Beyond the half-life | Beyond 30 steps |
|---|---|---|
| Junction | 94.0% | 78.0% |
| Entry | 84.1% | 68.1% |

## 4.3: larger rooms, same networks, no training

Data: `data/phase0_43_sides.csv`, `data/phase0_43_retention_junction.png`. The door is one cell wide and sits
2 cells below the top wall in every room. The corridor arms stay 7 cells long. The floor pattern is anchored to
the corners (`worlds.py` gives the reasons).

| Side | Half-life, junction (median, range) | Half-life, entry | Q | Prediction loss |
|---|---|---|---|---|
| 6 | 14.90 (13.52–15.96) | 6.42 | 0.998 | 0.0004 |
| 9 | 15.09 (13.88–16.31) | 6.56 | 0.979 | 0.0227 |
| 12 | 14.96 (14.05–16.84) | 6.37 | 0.927 | 0.0317 |
| 18 | 14.39 (13.46–16.67) | 5.83 | 0.801 | 0.0444 |

**Prediction loss collapses outside the training room.** It rises 57-fold to 111-fold over side 6, to values
seen in early training. By the declared rule, the half-lives at sides 9 to 18 are therefore uninterpretable as
properties of networks in those rooms. They are a hint only.

## 4.4: written before any training

- `declared_predictions.md` (Phases 1 to 3).
- `design_checklists.md`: Phases 1 and 2, compute estimates, and the controller note.

## Problems found and fixed

**78 of the 144 4.1 jobs failed on the first pass.** `stage2_retention.retention` ends with an optional decoder
trained only on lags of 20 or more, and it stops the run when that set is empty. The wrapper now runs that
decoder separately and reports NaN with `tail_own_ok = False`. The fixed wrapper reproduced two earlier
successful runs field for field (0 differing fields, 17 of 17 bins). The failed jobs were then rerun with 0
failures.

**The first queue logged "exit 0" for every job.** `$?` was read after `$(date)`. The true exit codes come from
the `/usr/bin/time` logs. The queue now stores the exit code first, and a note in `logs/queue_41.log` marks the
wrong lines.

**A shared-`/tmp` script on cpu-angad shadowed Python's `inspect` module.** This hit one scratch check only, not
any Phase 0 job. Scratch scripts now run from `~/symm/scratch` with `python -I`.

**One docstring changed after its run.** `analysis/stays.py` gained a note on the Kaplan-Meier quantile
convention after 4.2 ran, so its recorded sha256 differs from the current file. No code changed.
