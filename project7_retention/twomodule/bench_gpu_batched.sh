#!/usr/bin/env bash
# GPU benchmark of the batched two-module closed loop (bench_batched.py, batched.py): rooms_goal,
# regime separate, width 8. One process per S in PHASES (default "1 5 10"), run one after another,
# each warming up WARM s and timing MEASURE s. A phase is skipped when host or GPU memory would not
# hold it (budget 1.5 GB host + 0.3 GB per network; 0.5 GB GPU + 0.3 GB per network). A hard
# deadline 14 min after the start stops every process, so the script exits within 15 min.
# Writes OUT/s<S>.csv (one row per update), .json sidecars, logs, env.txt and summary.json.
#
#   bash project7_retention/twomodule/bench_gpu_batched.sh OUT_DIR
#   env overrides (dry runs only): DEVICE=cpu WARM=5 MEASURE=20 PHASES="1 2" THREADS=4 PYTHON=python3
set -u
OUT=${1:?usage: bench_gpu_batched.sh OUT_DIR}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO" || exit 1
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
PY=${PYTHON:-python}
DEVICE=${DEVICE:-cuda}
WARM=${WARM:-45}
MEASURE=${MEASURE:-180}
PHASES=${PHASES:-"1 5 10"}
THREADS=${THREADS:-1}
mkdir -p "$OUT"
START=$(date +%s)
DEADLINE=$((START + 840))

{
  date -u
  nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader 2>&1
  # GNU nproc honours OMP_NUM_THREADS (the first benchmark printed 1 for that reason), so the CPU
  # count is read before any thread variable is set, and from the scheduler and cgroup as well.
  echo "nproc (OMP unset) $(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc); nproc --all $(nproc --all)"
  "$PY" -c 'import os; print("sched_getaffinity", len(os.sched_getaffinity(0)))'
  echo "cgroup cpu.max: $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo none)"
  echo "cgroup v1 quota/period: $(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null || echo none) / $(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us 2>/dev/null || echo none)"
  grep -E 'MemTotal|MemAvailable' /proc/meminfo
  "$PY" -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda)'
  sha256sum project7_retention/twomodule/*.py project7_retention/twomodule/*.sh
} > "$OUT/env.txt" 2>&1
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS

for S in $PHASES; do
  LEFT=$((DEADLINE - $(date +%s)))
  AVAIL_MB=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1024 ))
  NEED_MB=$((1536 + 300 * S))
  GPU_OK=1
  if [ "$DEVICE" = cuda ]; then
    FREE_MB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$FREE_MB" -lt $((512 + 300 * S)) ] && GPU_OK=0
  fi
  if [ "$LEFT" -lt $((WARM + 60)) ] || [ "$AVAIL_MB" -lt "$NEED_MB" ] || [ "$GPU_OK" -eq 0 ]; then
    echo "S=$S skipped: $LEFT s left, host $AVAIL_MB MB available (need $NEED_MB), gpu ok $GPU_OK" | tee -a "$OUT/env.txt"
    continue
  fi
  echo "S=$S: $LEFT s left" | tee -a "$OUT/env.txt"
  timeout -k 10 "$((WARM + MEASURE + 120))" "$PY" -m project7_retention.twomodule.bench_batched run \
    --seeds "0-$((S - 1))" --device "$DEVICE" --threads "$THREADS" --warm "$WARM" --measure "$MEASURE" \
    --deadline "$DEADLINE" --csv "$OUT/s$S.csv" > "$OUT/s$S.log" 2>&1
  echo "S=$S exit $?" | tee -a "$OUT/env.txt"
done

"$PY" -m project7_retention.twomodule.bench_batched summarize --out "$OUT" > "$OUT/summary.log" 2>&1
echo "summary exit $? after $(( $(date +%s) - START )) s" | tee -a "$OUT/env.txt"
cat "$OUT/summary.log"
