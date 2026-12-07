#!/bin/bash
# Round 5 GPU worker (program/DESIGN_round5_graded_20261006.md): arms base_tr, room_p008, room_p040, room_p200,
# roomaux, translation, seeds 20-25, one vmap ensemble of 30 networks (experiments/run_round5_train.py). Modelled on round 3
# (AMI CUDA interpreter used directly; artifacts synced every minute; exit -> sync -> shutdown -> terminate).
# Dry run on cpu-angad: ROUND5_DRYRUN=1 ROUND5_ROOT=<dir> ROUND5_PY=<python> bash run.sh  -> CPU, no pip, no S3,
# no shutdown, 2 updates per arm, one seed per arm, batch 2, 64 paths, eager (same commands and checks otherwise).
set -euo pipefail
DRY=${ROUND5_DRYRUN:-0}
ROOT=${ROUND5_ROOT:-/opt/round5}
cd "$ROOT"
export PYTHONPATH=$ROOT/src MPLBACKEND=Agg OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
prefix=s3://pythia-fork-experiments-434457397267/capstate/acq/round5
mkdir -p artifacts
if [ "$DRY" = 1 ]; then
    sync_results() { :; }
    DEVICE=cpu; SMOKE_STEPS=2; FULL_STEPS="--n-steps 2 --batch-size 2 --n-paths 64 --threads 4"; COMPILE=none
    JOB="base_tr:20-20 room_p008:20-20 room_p040:20-20 room_p200:20-20 roomaux:20-20"; N_NET=5; SMOKE_EXTRA="--batch-size 2 --threads 4"; SMOKE_PATHS=64
else
    sync_results() { aws s3 sync artifacts "$prefix/artifacts" --only-show-errors --exclude '*.tmp' --region us-east-1; }
    DEVICE=cuda; SMOKE_STEPS=20; FULL_STEPS=""; COMPILE=default
    JOB="base_tr:20-25 room_p008:20-25 room_p040:20-25 room_p200:20-25 roomaux:20-25"; N_NET=30; SMOKE_EXTRA=""; SMOKE_PATHS=256
fi
finish() {
    result=$?
    trap - EXIT
    echo "$result" > artifacts/exit_code
    sync_results || true
    if [ "$DRY" = 1 ]; then echo "DRY RUN: would shut down now (exit $result)"; else sudo shutdown -h now; fi
}
trap finish EXIT
if [ "$DRY" = 1 ]; then py=${ROUND5_PY:?}; else
for candidate in /opt/pytorch/bin/python /opt/conda/envs/pytorch/bin/python /opt/conda/bin/python; do
    if [ -x "$candidate" ] && "$candidate" -c 'import torch; assert torch.cuda.is_available()'; then
        py=$candidate; break
    fi
done
: "${py:?AMI CUDA Python not found}"
"$py" -m pip install uv
"$py" -m uv pip install --python "$py" scipy scikit-learn minigrid pytest
"$py" -m pip freeze > artifacts/packages.txt
nvidia-smi > artifacts/gpu.txt
fi
TR="$py -m project5_symmetry.experiments.run_round5_train --device $DEVICE --data-root $ROOT/data"
# 1. unit tests (CPU), then the 20-update GPU smoke (eager); smoke outputs never enter analysis.
(cd src && "$py" -m pytest -q -p no:cacheprovider tests/project5_symmetry/test_round5_train.py tests/project5_symmetry/test_round3_train.py) > artifacts/unit_tests.log 2>&1
grep -q passed artifacts/unit_tests.log
if grep -q -E '[0-9]+ (failed|errors?)' artifacts/unit_tests.log; then echo 'unit tests failed' >&2; exit 1; fi
$TR --ensemble $JOB --out artifacts/smoke --n-steps $SMOKE_STEPS --n-paths $SMOKE_PATHS --log-every 1 $SMOKE_EXTRA > artifacts/smoke.log 2>&1
N_NET=$N_NET SMOKE_STEPS=$SMOKE_STEPS "$py" - <<'PY'
import json, math, os
from pathlib import Path
import torch
n, steps = int(os.environ['N_NET']), int(os.environ['SMOKE_STEPS'])
files = sorted(Path('artifacts/smoke').rglob('ckpt_final.pt'))
assert len(files) == n, len(files)
for f in files:
    ck = torch.load(f, map_location='cpu', weights_only=False)
    assert all(torch.isfinite(v).all() for v in ck['model'].values())
    want = {'base_tr': 0.0, 'room_p008': 0.008, 'room_p040': 0.04, 'room_p200': 0.2, 'roomaux': 1.0}[f.parts[-3]]
    assert ck['meta']['room_p'] == want and ck['meta']['room_loss_norm'] == 'all_room_steps', ck['meta']
    assert ck['meta']['mode'] == 'translation' and ck['meta']['room_weight'] == (0.0 if want == 0 else 1.0), f
    log = json.loads((f.parent / 'training_log.json').read_text())
    assert len(log['loss']) == steps and all(math.isfinite(x) for x in log['loss'])
Path('artifacts/gpu_smoke_passed').write_text(f'{n} finite final checkpoints after {steps} updates\n')
PY
sync_results
(while sleep 60; do sync_results || true; done) &
sync_pid=$!
# 2. full run: 30 networks, 80,000 updates, compiled; checkpoints 0, 2000, 8000, 32000, final.
status=0
$TR --ensemble $JOB --out artifacts/runs --compile $COMPILE $FULL_STEPS > artifacts/train.log 2>&1 || status=1
kill "$sync_pid"; wait "$sync_pid" || true
exit $status
