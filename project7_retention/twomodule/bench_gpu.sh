#!/usr/bin/env bash
# GPU benchmark of the two-module closed loop (rooms_goal, regime separate, width 8; bench.py).
# Phase 1: 1 process. Phase 10: 10 concurrent processes, fewer if host or GPU memory would not hold
# them (3 GB host and 2 GB GPU budgeted per process; the number run is in summary.json). Each
# process warms up for WARM s, then times updates for MEASURE s. A hard deadline of 14 min from the
# start stops every process, so the script exits within 15 min. Writes OUT/p1_seed*.csv,
# OUT/p10_seed*.csv (one row per update), their .json sidecars, logs, env.txt and summary.json.
#
#   bash project7_retention/twomodule/bench_gpu.sh OUT_DIR
#   env overrides (dry runs only): DEVICE=cpu WARM=5 MEASURE=20 NPROC=2 PYTHON=python3
set -u
OUT=${1:?usage: bench_gpu.sh OUT_DIR}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO" || exit 1
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=${PYTHON:-python}
DEVICE=${DEVICE:-cuda}
WARM=${WARM:-45}
MEASURE=${MEASURE:-300}
NPROC=${NPROC:-10}
mkdir -p "$OUT"
START=$(date +%s)
DEADLINE=$((START + 840))                        # 14 min: every process stops by then
PHASE_GUARD=$((WARM + MEASURE + 90))             # per phase: start-up plus warm-up plus timing

{
  date -u
  nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader 2>&1
  echo "nproc $(nproc)"
  grep -E 'MemTotal|MemAvailable' /proc/meminfo
  "$PY" -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda)'
  sha256sum project7_retention/twomodule/*.py project7_retention/twomodule/bench_gpu.sh
} > "$OUT/env.txt" 2>&1

echo "phase 1: 1 process" | tee -a "$OUT/env.txt"
timeout -k 10 "$PHASE_GUARD" "$PY" -m project7_retention.twomodule.bench run --seed 0 --procs 1 \
  --device "$DEVICE" --warm "$WARM" --measure "$MEASURE" --deadline "$DEADLINE" \
  --csv "$OUT/p1_seed00.csv" > "$OUT/p1_seed00.log" 2>&1
echo "phase 1 exit $?" | tee -a "$OUT/env.txt"

N=$NPROC
AVAIL_KB=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
NH=$((AVAIL_KB / (3 * 1024 * 1024)))
[ "$NH" -lt "$N" ] && N=$NH
if [ "$DEVICE" = cuda ]; then
  FREE_MB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  NG=$((FREE_MB / 2048))
  [ "$NG" -lt "$N" ] && N=$NG
fi
LEFT=$((DEADLINE - $(date +%s)))
echo "phase 10: $N processes (requested $NPROC; host limit $NH), $LEFT s left" | tee -a "$OUT/env.txt"
if [ "$N" -ge 2 ] && [ "$LEFT" -gt $((WARM + 60)) ]; then
  pids=()
  for s in $(seq 0 $((N - 1))); do
    f=$(printf '%s/p10_seed%02d' "$OUT" "$s")
    timeout -k 10 "$PHASE_GUARD" "$PY" -m project7_retention.twomodule.bench run --seed "$s" --procs "$N" \
      --device "$DEVICE" --warm "$WARM" --measure "$MEASURE" --deadline "$DEADLINE" \
      --csv "$f.csv" > "$f.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; echo "pid $p exit $?" >> "$OUT/env.txt"; done
else
  echo "phase 10 skipped: N=$N or $LEFT s left" | tee -a "$OUT/env.txt"
fi

"$PY" -m project7_retention.twomodule.bench summarize --out "$OUT" > "$OUT/summary.log" 2>&1
echo "summary exit $? after $(( $(date +%s) - START )) s" | tee -a "$OUT/env.txt"
cat "$OUT/summary.log"
