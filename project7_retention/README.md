# project7_retention: what sets the retention time of room identity

The fold paper (`project5_symmetry`) found that its networks keep a knowable room for a half-life of
14.6 steps and then drop it (over-folding). This package asks what sets that time: the size of the world,
what the room is worth for prediction, or how the agent moves. It imports `project5_symmetry` and does not
modify it.

## Layout

| Path | Contents |
|---|---|
| `worlds.py` | Twin-room world for any room side; at side 6 it equals the paper's world (tested) |
| `policies.py` | The paper's random walk (same random-number order as the paper) and scripted policies |
| `rodent.py` | Rodent-like movement (brief Part 4): RatInABox 1.15.3 motion model with a home-base state machine, discretised to grid actions at 0.1 m per cell and 0.5 s per step; variants `rodent`, `rodent_no_home`, `rodent_no_wall`, `rodent_home_corner` (Y5: fixed corner home, leaks by design) and the speed-matched walk `random_walk_stay<p>` (N2b); `policy_paths` is the trainer's entry point; twin and mutual-information leakage tests |
| `forage.py` | Compact foraging world (brief Part 4, N0; not a ForageWorld fork): depleting patches, water in two identical alcoves, home, optional predator, interoception, a scripted homeostatic forager with rodent movement; episode stores and `online_batch` for the trainer. Analyses and figures: `analysis/forage_part4.py`; results: `cpu-angad:~/symm/results/project7/part4_20261120/` |
| `generate.py` | Generator that asks a policy for one action per step; `PathSet` for stored paths |
| `provenance.py` | Source revision and per-file sha256 written with every result |
| `pomdp/` | One interface for every world (`model.py`): layout generator, registry of hidden variables, sense channels with known emission models, and the exact oracle. See "Worlds and the oracle" below |
| `scenes.py` | Natural scenes (spec Part 4.3; here because `worlds.py` blocks a `worlds/` package): 1/f^alpha wall and floor textures with anisotropy, settable kurtosis and dark bias, green-like and UV-like colour, symmetric under each layout's own group; the `walls` option of `layouts.make` (plain, random_cells, white, natural), cue cards, distal ring, variable lighting; the scene descriptors (correlation length, predictable fraction, place discriminability, contrast, stability). Known-answer tests: `tests/project7_retention/test_scenes.py` |
| `analysis/` | Retention (the paper's estimator, unchanged), visit lengths, design tables, aggregation; `pomdp_quantities.py` and `pomdp_matched.py` run the oracle; `pomdp_predictions.py` freezes oracle output into a prediction file; `side_retention.py` scores the latent `side` on trained networks; `geometry_g3.py` computes predictive distance, the G3 scores, BVC codes and the geometric descriptors of the G worlds; `world_pictures.py` draws a world family |
| `configs/` | Job queues and the compute estimate |
| `reports/` | Phase reports, declared predictions, design checklists, small result tables and figures |

## Run

All runs happen on cpu-angad in `~/symm/repo`, with 4 threads per job and nice 19. The Mac only edits and
copies files.

1. Copy the package and tests: `rsync` of `project7_retention/` and `tests/project7_retention/` to `~/symm/repo`.
2. Test first: `python -m pytest tests/project7_retention`. Nothing else runs until these pass. The tests
   check that the generator reproduces the paper's trajectories exactly.
3. Phase 0: `bash project7_retention/configs/phase0_queue.sh 41|42|43`, then
   `python project7_retention/analysis/phase0_aggregate.py --results ~/symm/results/project7/phase0 --out DIR`.

Results live in `~/symm/results/project7/` on cpu-angad. Path sets are in `pathsets/`; each has a manifest
and a checksum, and none is overwritten.

## Worlds and the oracle

`pomdp/` implements build-order steps 1 and 2 of the world design (plan document, tab "World design",
17 November 2026). A world is a finite partially observable Markov process. No network is trained here.

| Module | Contents |
|---|---|
| `model.py` | `World`: transitions per action, start, registry of hidden variables (`Latent`: a label and the twin states), channels |
| `channels.py` | Gaussian table channel, symbol channel, efference copy; each gives `sample`, `likelihood` and d' |
| `layouts.py` | `make(family, **params)`: `arena`, `annulus`, `rooms`, `rooms_contrast`, `mirror`, `rectangle`. `rooms_contrast` takes `stub`, `link`, `cue_cells`, `contrast_b` and `payoff_cells`; `CORRECTED` is the geometry with no structural value through k = 16. Head direction: `full`, `axis`, `parity`, `const`, `harmonic1`, `harmonic2`, `harmonic4`, with `hd_noise` or `hd_sigma`; `staged_hd_sigma` gives the noise at a training step. Geometry group: `box` (G1), `lee_shapes` (G2), `irregular`, `maze_tree`, `maze_loops` (G5) and the arena's `scale` (G4) |
| `senses.py` | Touch (contact, texture, slope), room odour with a trace, noisy self-motion; switch off or degrade a channel |
| `terrain.py` | `make_ridged`: ridges that block the view with a slope channel, the texture control, the flat baseline |
| `oracle.py` | Exact forward filter. Per hidden variable: bound, predictive value per horizon, precision, and the delay under two lags. Primary lag `lag_moved`: steps since the last observation that moved the filter between twin states by more than 0.01 nats (KL rule; 0.001 and 0.1 are reported too). Secondary lag `lag_discriminating`: steps since the last observation that tells twin states apart |
| `calibrate.py`, `matched.py` | Bisection on one noise knob; the routes of the matched-information test (doorway cue, texture, odour, path integration, and the two controls). The door leads to a randomly chosen room (randomised destination), and every route starts on the link |
| `lagged.py` | The cue-lag family: a cue at the exit and a payoff exactly L steps later, held by a timer in the state; `payoff_len` sets how many steps the payoff lasts |

To compute the four quantities for a world on cpu-angad:

```
python project7_retention/analysis/pomdp_quantities.py --factory project7_retention.pomdp.layouts:make \
    --param family=rooms --param mode=translation --n 500 --T 200 --seed 0 --payoff-k 5 --out DIR --tag rooms_translation
python project7_retention/analysis/pomdp_matched.py --out DIR --sweep routes       # or cue_lag, payoff_length
python project7_retention/analysis/pomdp_matched.py --out DIR --sweep routes --collect
python project7_retention/analysis/pomdp_predictions.py --experiment NAME --inputs DIR --out project7_retention/predictions
```

The scripts refuse to overwrite a result. The default horizons are k = 1, 2, 4, 5, 8, 16; the networks are
trained with k = 5. Tests: `python -m pytest tests/project7_retention` (about 33 minutes in one process; the
three-lane split in `~/symm/results/project7/oracle_tables_20261118/tests/run_tests.sh` takes 17).

Limits to know before you use a number from the oracle:

- The oracle is NumPy and SciPy. It is not ported to JAX, and JAX is not installed in `~/symm/venv`.
- The oracle needs the policy's action probabilities per state. A policy with internal memory
  (`Alternation`, `WallFollow`) has none, so the oracle covers the random walk only.
- The `room` latent has no payoff by construction: the views that depend on the room are seen from
  the corridor arm. Use the `side` latent (room, door, arm and junction cell) for value and delay.
  `--payoff-k 5 --lag-from room=side` gives `room` a delay from the 5-step payoff and the lag of `side`.
- The primary lag does not reset on a view that the filter already expects. A network can be refreshed
  by such a view, so retention read against the primary lag is longer (`side` on the 8 translated-room
  networks, median half-life: 32.59 steps against 16.68 for the secondary lag and 14.43 for the room;
  `EXPERIMENT_LEDGER.md` section 19). Report network retention against both lags. The clock for the
  headline half-life is an open decision of the owner.
- In `rooms_contrast` with the default `stub` of 7, the value of `side` beyond one step holds a part
  that comes from the dead ends and not from the mark. Use `**layouts.CORRECTED`.
- `value[k]` is the value of memory. Information in the current observation has value 0.
- The median delay over all payoff onsets counts every new sight of the payoff view. For one delay per
  visit use `oracle.first_payoff_after`.

## Status

Phase 0 has run with no training: see `reports/phase0.md`. On 2026-10-12 the direction moved to the closed loop
between policy and map, and to replay under internal and external state. Phases 1 to 3 of the retention plan
are on hold, and their predictions stay frozen in `reports/declared_predictions.md`.

On 2026-11-17 the world interface, the oracle, the rung-one layouts, the rung-two senses, the
matched-information family and the ridged floor were built and tested. The oracle reproduces the paper's
exact filter and its stored counts (`tests/project7_retention/test_pomdp_oracle.py`). The first oracle
tables are preliminary: they come from a development copy at `cpu-angad:~/symm/scratch/pomdp_dev/`, not from
`~/symm/repo`. The matched-information design and four other choices wait for review before any training;
`EXPERIMENT_LEDGER.md` section 17 lists them with the numbers.

On 2026-11-18 the owner's decisions on those choices were applied: the KL lag as the primary lag, `side`
as the analysed latent, the corrected contrast geometry, the randomised destination with the link start,
the cue-lag and payoff-length sweeps, and the harmonic and staged head-direction signals. The tests and
all tables ran from `~/symm/repo`; the results are in `~/symm/results/project7/oracle_tables_20261118/`
and `side_retention_20261118_r2/`, with copies of the joined tables in `reports/data/`. The prediction
files are in `predictions/`. No network was trained. `EXPERIMENT_LEDGER.md` section 19 holds the numbers,
the failures and the open decisions.
