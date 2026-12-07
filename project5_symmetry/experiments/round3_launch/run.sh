#!/bin/bash
# Round 3 GPU worker (program/DESIGN_round3_20261005.md, section B: exp 5, 6, 7 and their baselines).
# Modelled on ~/symm/launch_overfolding/run.sh (AMI CUDA interpreter used directly; artifacts synced every minute;
# exit -> sync -> shutdown, and the instance terminates on shutdown).
# Dry run on cpu-angad: ROUND3_DRYRUN=1 ROUND3_ROOT=<dir> ROUND3_PY=<python> bash run.sh  -> CPU, no pip, no S3,
# no shutdown, 2 updates per job, one seed per arm, batch 2, eager (same commands and checks otherwise).
set -euo pipefail
DRY=${ROUND3_DRYRUN:-0}
ROOT=${ROUND3_ROOT:-/opt/round3}
cd "$ROOT"
export PYTHONPATH=$ROOT/src MPLBACKEND=Agg OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
prefix=s3://pythia-fork-experiments-434457397267/capstate/acq/round3
mkdir -p artifacts
if [ "$DRY" = 1 ]; then
    sync_results() { :; }
    DEVICE=cpu; SMOKE_STEPS=2; FULL_STEPS="--n-steps 2 --batch-size 2 --n-paths 64 --threads 4"; COMPILE=none
    JOB_A="base_tr:20-20 roomaux:20-20 base_rot:20-20 hdwalk:20-20"; JOB_C="t600:20-20"; N_CK=5
    SMOKE_EXTRA="--batch-size 2 --threads 4"
else
    sync_results() { aws s3 sync artifacts "$prefix/artifacts" --only-show-errors --exclude '*.tmp' --region us-east-1; }
    DEVICE=cuda; SMOKE_STEPS=20; FULL_STEPS=""; COMPILE=default
    JOB_A="base_tr:20-25 roomaux:20-25 base_rot:20-25 hdwalk:20-25"   # 24 networks, 200-step graph
    JOB_C="t600:20-25"                                                # 6 networks, 600-step graph, 96 anchors
    N_CK=30; SMOKE_EXTRA=""
fi
finish() {
    result=$?
    trap - EXIT
    echo "$result" > artifacts/exit_code
    sync_results || true
    if [ "$DRY" = 1 ]; then echo "DRY RUN: would shut down now (exit $result)"; else sudo shutdown -h now; fi
}
trap finish EXIT
if [ "$DRY" = 1 ]; then py=${ROUND3_PY:?}; else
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
TR="$py -m project5_symmetry.experiments.run_round3_train --device $DEVICE --data-root $ROOT/data"
# 1. unit tests (CPU), then 20-update GPU smoke of both graphs (eager); smoke outputs never enter analysis.
(cd src && "$py" -m pytest -q -p no:cacheprovider tests/project5_symmetry/test_round3_train.py) > artifacts/unit_tests.log 2>&1
grep -q passed artifacts/unit_tests.log
$TR --ensemble $JOB_A --out artifacts/smoke/A --n-steps $SMOKE_STEPS --n-paths 256 --log-every 1 $SMOKE_EXTRA > artifacts/smoke_A.log 2>&1
$TR --ensemble $JOB_C --out artifacts/smoke/C --n-steps $SMOKE_STEPS --n-paths 256 --log-every 1 $SMOKE_EXTRA > artifacts/smoke_C.log 2>&1
N_CK=$N_CK SMOKE_STEPS=$SMOKE_STEPS "$py" - <<'PY'
import json, math, os
from pathlib import Path
import torch
n, steps = int(os.environ['N_CK']), int(os.environ['SMOKE_STEPS'])
files = sorted(Path('artifacts/smoke').rglob('ckpt_final.pt'))
assert len(files) == n, len(files)
for f in files:
    ck = torch.load(f, map_location='cpu', weights_only=False)
    assert all(torch.isfinite(v).all() for v in ck['model'].values())
    log = json.loads((f.parent / 'training_log.json').read_text())
    assert len(log['loss']) == steps and all(math.isfinite(x) for x in log['loss'])
Path('artifacts/gpu_smoke_passed').write_text(f'{n} finite final checkpoints after {steps} updates\n')
PY
sync_results
(while sleep 60; do sync_results || true; done) &
sync_pid=$!
# 2. full runs: job A compiled first; job C starts once A has finished compiling (4 vCPUs).
$TR --ensemble $JOB_A --out artifacts/runs --compile $COMPILE $FULL_STEPS > artifacts/train_A.log 2>&1 &
pid_a=$!
until grep -q 'first step' artifacts/train_A.log || ! kill -0 $pid_a 2>/dev/null; do sleep 20; done
$TR --ensemble $JOB_C --out artifacts/runs --compile $COMPILE $FULL_STEPS > artifacts/train_C.log 2>&1 &
pid_c=$!
status=0
wait $pid_a || status=1
wait $pid_c || status=1
kill "$sync_pid"; wait "$sync_pid" || true
exit $status
