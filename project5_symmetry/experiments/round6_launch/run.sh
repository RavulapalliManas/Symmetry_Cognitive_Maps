#!/bin/bash
# Round 6 GPU worker (program/round6_review/DESIGN_round6_20261006.md; experiments/run_round6_train.py).
# Ensemble 1 (k = 5): base_tr, sp_{peq,10,68,338}, dn_{peq,10,68,338}, seeds 20-25 (54 networks).
# Ensemble 2 (k = 1): k1_base, seeds 20-25 (6 networks), run after ensemble 1 (one k per vmap graph).
# Modelled on round 5 (AMI CUDA interpreter used directly; artifacts synced every minute; exit -> sync -> shutdown).
# Dry run on cpu-angad: ROUND6_DRYRUN=1 ROUND6_ROOT=<dir> ROUND6_PY=<python> bash run.sh  -> CPU, no pip, no S3,
# no shutdown, 2 updates, one seed per arm, batch 2, 64 paths, eager (same commands and checks otherwise).
set -euo pipefail
DRY=${ROUND6_DRYRUN:-0}
ROOT=${ROUND6_ROOT:-/opt/round6}
cd "$ROOT"
export PYTHONPATH=$ROOT/src MPLBACKEND=Agg OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
prefix=s3://pythia-fork-experiments-434457397267/capstate/acq/round6
mkdir -p artifacts
K5_ARMS="base_tr sp_peq sp_10 sp_68 sp_338 dn_peq dn_10 dn_68 dn_338"
if [ "$DRY" = 1 ]; then
    sync_results() { :; }
    DEVICE=cpu; SMOKE_STEPS=2; FULL_STEPS="--n-steps 2 --batch-size 2 --n-paths 64 --threads 4"; COMPILE=none
    SEEDS=20-20; N1=9; N2=1; SMOKE_EXTRA="--batch-size 2 --threads 4"; SMOKE_PATHS=64
else
    sync_results() { aws s3 sync artifacts "$prefix/artifacts" --only-show-errors --exclude '*.tmp' --region us-east-1; }
    DEVICE=cuda; SMOKE_STEPS=20; FULL_STEPS=""; COMPILE=default
    SEEDS=20-25; N1=54; N2=6; SMOKE_EXTRA=""; SMOKE_PATHS=256
fi
JOB1=$(for a in $K5_ARMS; do printf '%s:%s ' "$a" "$SEEDS"; done)
JOB2="k1_base:$SEEDS"
finish() {
    result=$?
    trap - EXIT
    echo "$result" > artifacts/exit_code
    sync_results || true
    if [ "$DRY" = 1 ]; then echo "DRY RUN: would shut down now (exit $result)"; else sudo shutdown -h now; fi
}
trap finish EXIT
if [ "$DRY" = 1 ]; then py=${ROUND6_PY:?}; else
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
TR="$py -m project5_symmetry.experiments.run_round6_train --device $DEVICE --data-root $ROOT/data"
# 1. unit tests (CPU), then a 20-update GPU smoke of both ensembles (eager); smoke outputs never enter analysis.
(cd src && "$py" -m pytest -q -p no:cacheprovider tests/project5_symmetry/test_round6_train.py tests/project5_symmetry/test_round5_train.py tests/project5_symmetry/test_round3_train.py) > artifacts/unit_tests.log 2>&1
grep -q passed artifacts/unit_tests.log
if grep -q -E '[0-9]+ (failed|errors?)' artifacts/unit_tests.log; then echo 'unit tests failed' >&2; exit 1; fi
$TR --ensemble $JOB1 --out artifacts/smoke/k5 --n-steps $SMOKE_STEPS --n-paths $SMOKE_PATHS --log-every 1 $SMOKE_EXTRA > artifacts/smoke_k5.log 2>&1
$TR --ensemble $JOB2 --out artifacts/smoke/k1 --n-steps $SMOKE_STEPS --n-paths $SMOKE_PATHS --log-every 1 $SMOKE_EXTRA > artifacts/smoke_k1.log 2>&1
N1=$N1 N2=$N2 SMOKE_STEPS=$SMOKE_STEPS "$py" - <<'PY'
import json, math, os
from pathlib import Path
import torch
from project5_symmetry.experiments import run_round6_train as r6
steps = int(os.environ['SMOKE_STEPS'])
for sub, n in (('k5', int(os.environ['N1'])), ('k1', int(os.environ['N2']))):
    files = sorted(Path('artifacts/smoke', sub).rglob('ckpt_final.pt'))
    assert len(files) == n, (sub, len(files))
    for f in files:
        ck = torch.load(f, map_location='cpu', weights_only=False)
        assert all(torch.isfinite(v).all() for v in ck['model'].values())
        c, m = r6.ARMS[f.parts[-3]], ck['meta']
        assert m['room_p'] == c['room_p'] and m['room_weight'] == c['room_weight'] and m['k'] == c['k'], m
        assert m['round'] == 6 and m['mode'] == 'translation' and m['room_loss_norm'] == 'all_room_steps', f
        log = json.loads((f.parent / 'training_log.json').read_text())
        assert len(log['loss']) == steps and all(math.isfinite(x) for x in log['loss'])
Path('artifacts/gpu_smoke_passed').write_text(f'k5 and k1 smokes: finite final checkpoints after {steps} updates\n')
PY
sync_results
(while sleep 60; do sync_results || true; done) &
sync_pid=$!
# 2. full runs, 80,000 updates each, compiled; checkpoints 0, 2000, 8000, 32000, final.
status=0
$TR --ensemble $JOB1 --out artifacts/runs --compile $COMPILE $FULL_STEPS > artifacts/train_k5.log 2>&1 || status=1
if [ $status = 0 ]; then
    $TR --ensemble $JOB2 --out artifacts/runs --compile $COMPILE $FULL_STEPS > artifacts/train_k1.log 2>&1 || status=2
fi
kill "$sync_pid"; wait "$sync_pid" || true
exit $status
