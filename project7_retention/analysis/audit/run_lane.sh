#!/bin/bash
# One audit lane on cpu-angad: repchange.py measure for each figure given, one after another, each under
# guarded_run.sh (1,900 MB cgroup cap, nice 19; ok only with shell exit 0, no signal line and the DONE marker).
# 4 BLAS threads. Usage: run_lane.sh LANE_NAME fig1 fig2 ...   (from ~/symm/repo)
set -u
LANE=$1; shift
OUT=$HOME/symm/results/project7/audit_20261121/repchange
MAN=$HOME/symm/results/project7/audit_20261121/manifest/manifest.csv
export PYTHONPATH=. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
for FIG in "$@"; do
  bash project7_retention/analysis/guarded_run.sh "repchange_$FIG" "$OUT/repchange_$FIG.log" "$OUT/status_$LANE.txt" \
    "$OUT/DONE_repchange_$FIG" -- "$HOME/symm/venv/bin/python" project7_retention/analysis/audit/repchange.py measure \
    --manifest "$MAN" --figure "$FIG" --repo . --out "$OUT" || echo "$FIG FAILED" >> "$OUT/status_$LANE.txt"
done
echo "$(date -u +%FT%TZ) lane $LANE done" >> "$OUT/status_$LANE.txt"
