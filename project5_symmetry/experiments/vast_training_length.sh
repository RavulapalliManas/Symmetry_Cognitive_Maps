#!/usr/bin/env bash
# Training-length run: retrain the j3_comp translation networks (arms base_tr and roomaux, seeds 20-27) to
# 320,000 updates (4 x 80,000) with log-spaced checkpoints, on one rented GPU (Vast.ai PyTorch image).
#
# Usage on the instance, from the repository root that you pushed there:
#   bash project5_symmetry/experiments/vast_training_length.sh          # setup, data, gates, 2,000-update timing run
#   bash project5_symmetry/experiments/vast_training_length.sh full     # the same, then the full job (resumable)
# Run it under tmux or nohup; after an interruption, run the same `full` command again: it resumes from
# $WORK/run_320k/resume_*.pt. The runner refuses to touch a finished run directory (ckpt_final.pt present).
#
# Push the code from the Mac (no data, no credentials; the instance regenerates the data):
#   rsync -a --exclude Report --exclude figures --exclude __pycache__ --exclude scratch --exclude cosyne2027 \
#     project5_symmetry utils tests requirements.txt requirements_visual_rnn.txt -e "ssh -p PORT" root@HOST:/workspace/symm/
# Pull the results back to the Mac, then destroy the instance (vastai destroy instance ID):
#   rsync -a -e "ssh -p PORT" root@HOST:/workspace/training_length/ <local dir>/
#
# Expected GPU memory peak: about 5 GB. j3_comp's S = 16 ensemble (same graph: T = 200, B = 8, 32 anchors) peaked at
#   5.1 GB on an L40S (runs_l40s/j3_comp.log); the round-3 S = 24 ensemble peaked at 7.4 GB (runs_round3/gpu/train_A.log).
# Disk: data 30 MB (10,000 paths); checkpoints 1.6 MB x 16 networks x 51 steps = 1.3 GB; one resume state
#   file of about 50 MB (parameters + RMSprop state); pip packages a few GB. Allocate 40 GB.
# Several ensembles on one GPU: run separate processes with separate --out directories (one writer per output),
#   for example base_tr:20-27 -> $WORK/run_a and roomaux:20-27 -> $WORK/run_b. Each process seeds its training stream
#   with 50,000 + its lowest seed, so a split changes which batches each network draws relative to one S = 16
#   ensemble. Start the second process after the first one prints "first step" (compilation is CPU-bound).
set -euo pipefail

MODE=${1:-timing}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
WORK=${WORK:-/workspace/training_length}
DATA=$WORK/data
PY=${PY:-python3}
TIMING_ENSEMBLE=${TIMING_ENSEMBLE:-base_tr:20-27}
FULL_ENSEMBLE="base_tr:20-27 roomaux:20-27"
CKPTS="0 250 500 1000 2000 4000 8000 16000 32000 80000"    # j3_comp's schedule; --log-ckpts 40 adds 40 log-spaced steps
INIT_SHA=3b5454282a5c1539111fac14a3b3c1d6c825fb895a6172f6963bc893ae572922   # j3_comp ckpt_0.pt, translation seeds 20-27
DATA_SHA=49c49e9b18b1963d77f0615707bf0f17e531ccc10bacdfe9b92eb0393e48f7c1   # archived data/compartment/translation
export PYTHONPATH=$REPO MPLBACKEND=Agg OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd "$REPO"
mkdir -p "$WORK"

# 1. Environment. numpy, minigrid and gymnasium are pinned to the versions that reproduced the archived data.
"$PY" -c 'import torch; assert torch.cuda.is_available(), "no CUDA device"; print("torch", torch.__version__, torch.cuda.get_device_name(0))'
if [ ! -f "$WORK/env_ok" ]; then
    "$PY" -m pip install -q -r requirements.txt numpy==2.2.6 minigrid==3.1.0 gymnasium==1.3.0 pytest
    "$PY" -m pip freeze > "$WORK/packages.txt"
    nvidia-smi > "$WORK/gpu.txt"
    touch "$WORK/env_ok"
fi
"$PY" -m pytest -q -p no:cacheprovider tests/project5_symmetry/test_round3_train.py \
    tests/project5_symmetry/test_round3_ckpt_resume.py > "$WORK/unit_tests.log" 2>&1 || { tail -30 "$WORK/unit_tests.log"; exit 1; }
tail -1 "$WORK/unit_tests.log"

# 2. Data: compartment/translation, 10,000 paths of 200 steps (gen_all_data.py lines 44-48). generate_dataset seeds
#    each worker with its first index and gives worker w the indices w, w+16, ... (generate_trajectories.py lines
#    146 and 195-196), so the archived store (16 workers) is reproduced only with that chunking; it is fixed here
#    instead of depending on this machine's core count. The digest gate checks the result against the archive.
"$PY" - "$DATA/compartment/translation" "$DATA_SHA" <<'PY'
import hashlib, os, sys
from multiprocessing import Pool
import numpy as np
from project5_symmetry.environments.generate_trajectories import _worker
out, want, n, chunks = sys.argv[1], sys.argv[2], 10_000, 16
os.makedirs(out, exist_ok=True)
spec = ('factory', ('project5_symmetry.environments.compartment_arenas', 'make_compartment_env', {'mode': 'translation'}))
if len([f for f in os.listdir(out) if f.startswith('traj_')]) != n:
    if os.listdir(out):
        sys.exit(f'{out}: partial store; delete it and rerun')
    with Pool(min(chunks, os.cpu_count())) as pool:
        pool.map(_worker, [(list(range(w, n, chunks)), spec, 200, out) for w in range(chunks)])
h = hashlib.sha256()
for i in range(n):
    z = np.load(os.path.join(out, f'traj_{i:05d}.npz'))
    for k in ('obs', 'act_enc', 'pos', 'heading'):
        a = z[k]
        h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
got = h.hexdigest()
print(f'data {out}: {n} paths, digest {"MATCHES the archive" if got == want else "DIFFERS: " + got}')
sys.exit(got != want)
PY

# 3. Initial weights: r3.build reproduces j3_comp's ckpt_0.pt (checked bit for bit on cpu-angad, 2026-11-18).
"$PY" - "$INIT_SHA" <<'PY'
import hashlib, sys
from project5_symmetry.experiments import run_round3_train as r3
from utils.Architectures import prnn_state_dict
h = hashlib.sha256()
for s in range(20, 28):
    sd = prnn_state_dict(r3.build('base_tr', s).core)
    for k in sorted(sd):
        h.update(k.encode()); h.update(sd[k].detach().cpu().contiguous().numpy().tobytes())
got = h.hexdigest()
print(f'init seeds 20-27: {"MATCHES j3_comp ckpt_0" if got == sys.argv[1] else "DIFFERS: " + got}')
sys.exit(got != sys.argv[1])
PY

TR="$PY -m project5_symmetry.experiments.run_round3_train --device cuda --data-root $DATA --compile default"

# 4. Timing run: 2,000 updates, compiled as in the full job. Steady speed = updates 1,001-2,000 (excludes compilation).
TDIR=$WORK/timing_$(date -u +%Y%m%dT%H%M%SZ)
read -r -a TENS <<< "$TIMING_ENSEMBLE"
$TR --ensemble "${TENS[@]}" --n-steps 2000 --out "$TDIR" 2>&1 | tee "$TDIR.log"
awk -v ens="$TIMING_ENSEMBLE" '/^first step/ {print "compile + first step:", $5}
     /^step +1000\/2000/ {m1 = $(NF-4)} /^step +2000\/2000/ {m2 = $(NF-4)}
     END {ms = 2 * m2 - m1; printf "steady: %.1f ms/update, %.2f updates/s (%s); 320,000 updates: %.2f h\n",
          ms, 1000 / ms, ens, 320000 * ms / 3.6e6}' "$TDIR.log"

[ "$MODE" = full ] || { echo "timing only; run with 'full' for the 320,000-update job"; exit 0; }

# 5. Full job: one S = 16 ensemble, resume state every 5,000 updates.
RUN=$WORK/run_320k
read -r -a FENS <<< "$FULL_ENSEMBLE"
mkdir -p "$RUN"
echo "$(date -u +%FT%TZ) $TR --ensemble $FULL_ENSEMBLE --n-steps 320000 --keep-ckpts $CKPTS --log-ckpts 40" \
     "--state-every 5000 --resume --out $RUN" >> "$WORK/run_320k.commands"
$TR --ensemble "${FENS[@]}" --n-steps 320000 --keep-ckpts $CKPTS --log-ckpts 40 --state-every 5000 --resume \
    --out "$RUN" 2>&1 | tee -a "$WORK/run_320k.log"
