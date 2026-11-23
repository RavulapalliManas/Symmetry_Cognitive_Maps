# Phase 1 reproduction record: halted before headline reproduction

Date: 3 November 2026. Repository HEAD: `758020e8007f85ca1ba8556965a3116f72f7d4d9`, with pre-existing working-tree changes.

## Outcome

None of the three requested headline results has been reproduced in this audit. None has been shown to fail reproduction either. The audit stopped first on a verified estimator defect whose unresolved consequences remain in the current supplement. See [tracks.md](tracks.md) for source lines and scientific implications.

No checkpoint was evaluated, decoder fitted, or headline number independently recalculated. No command in this file should be read as a successful reproduction of a trained-network result.

## Symmetry-order degradation

Status: **not attempted before the stop**.

The historical claim is present in `project5_symmetry/Report/archive/r.tex`, including the unit-aliasing and decoding discussion at lines 219–248. Later manuscript versions change the scientific framing. The intended original cohort, metric implementation, checkpoint store, and selected manuscript version have not yet been reconciled. An exact regeneration command cannot honestly be supplied until those are resolved. A command for a later head-direction sweep is not automatically a reproduction of this older result.

## Unit-level RA and population-level SCI dissociation

Status: **not attempted before the stop**.

The historical discussion is at `project5_symmetry/Report/archive/r.tex:248`. The current and historical metric definitions, input paths, seed denominators, and null controls remain unchecked. No numerical agreement is claimed from reading the manuscript or an earlier audit. The exact checkpoint command remains unresolved.

## Room-retention half-life

Status: **not attempted before the stop**.

The current manuscript reports 14.6 steps at `project5_symmetry/Report/elife/main_best.tex:414`. The saved-network analysis entrypoint is `project5_symmetry/analysis/stage2_retention.py`. Its source distinguishes informative inputs, silent room-interior steps, last-informative-input lag, held-out paths, and decoder controls. `analysis/reconcile_retention.py` compares pipeline differences. None was executed here.

`project5_symmetry/NUMBER_MAP.md:45` identifies translation rows at step 80000 in `Report/data/stage2_retention_networks.csv` as source rows. Reaggregating that CSV would check transcription and aggregation, not regenerate the half-life from checkpoints. A verified checkpoint path, trajectory store, complete invocation, and output comparison remain required before an exact reproduction command can be reported.

## Execution actually completed

Read-only inspection identified the historical initialization smoother in git and its corrected working-tree implementation. Direct CSV reads counted the initialization variants and their seed labels. A planted NumPy control confirmed that historical zero padding changes constant losses and their area. All commands completed with exit code zero. No source or saved research output was overwritten.

The historical implementation can be inspected without checking it out:

```sh
git show 758020e8007f85ca1ba8556965a3116f72f7d4d9:project5_symmetry/analysis/init_speed.py
```

The following is the numerical diagnostic used during this audit. It is a synthetic estimator check, not a headline reproduction command:

```sh
python3 -B - <<'PY'
import numpy as np

loss = np.ones(11)
kernel = np.ones(5) / 5
historical = np.convolve(loss, kernel, mode='same')
corrected = np.convolve(np.pad(loss, 2, mode='edge'), kernel, mode='valid')
integrate = getattr(np, 'trapezoid', None) or np.trapz

print('historical:', historical.tolist())
print('corrected:', corrected.tolist())
print('historical false crossing:', bool((historical <= 0.7).any()))
print('corrected false crossing:', bool((corrected <= 0.7).any()))
print('historical area:', float(integrate(historical)))
print('corrected area:', float(integrate(corrected)))
PY
```

Observed: the historical calculation gives a false crossing and area 9.2. The corrected calculation gives no crossing and area 10.0. No conclusion about the corrected ordering of actual networks follows from this diagnostic.

## Artifact availability

A recursive search under the repository found zero `training_log.json` files and zero `.pt` files. Other model serialization formats exist and have not been assessed. The historical external checkpoint drive was not visible under `/Volumes`. The audit did not contact remote hosts, download archives, or assume that paths documented in July remain accessible in November.

The missing verified input paths prevent an executable checkpoint-reproduction recipe at present. This report preserves that gap instead of presenting CSV replots as checkpoint reproduction.

## Dated activity

On 3 November 2026, the audit inspected repository instructions, current entrypoints, selected manuscript claims, evidence registers, initialization analysis source, figure dependencies, and historical estimator source. It verified the constant-loss failure and counted the affected historical CSV rows. It then stopped under the user's bug/mismatch rule and wrote these two incomplete audit reports. Phases 2–5 were not started.
