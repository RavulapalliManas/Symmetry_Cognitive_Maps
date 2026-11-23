#!/bin/bash
# One lane of cohort-A measurement jobs (T_timing_endstate_cohort.json) on cpu-angad: each job under guarded_run.sh
# (1,900 MiB cap, nice 19, 4 BLAS threads), started only while fewer than 4 audit Python jobs of this user run and the 1-minute load average is at most 40
# (recheck 60 s).
#   run_cohort.sh LANE MANIFEST KIND:EXPERIMENT [KIND:EXPERIMENT ...]
set -u
LANE=$1; MAN=$2; shift 2
A=$HOME/symm/results/project7/audit_20261121/timing_cohort
O=$A/rows; L=$A/logs; mkdir -p $O $L
cd $HOME/symm/repo
export PYTHONPATH=. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
for J in "$@"; do
  K=${J%%:*}; E=${J##*:}; TAG=${K}_${E}
  while [ "$(pgrep -u $USER -fc "^$HOME/symm/venv/bin/python -W ignore project7_retention/analysis/")" -ge 4 ] || awk '{exit !($1 > 40)}' /proc/loadavg; do echo "$(date -u +%FT%TZ) $TAG waits: load $(cut -d' ' -f1 /proc/loadavg)" >> $L/load_guard_$LANE.log; sleep 60; done
  bash project7_retention/analysis/guarded_run.sh $TAG $L/$TAG.log $L/status_$LANE.txt - -- \
    $HOME/symm/venv/bin/python -W ignore project7_retention/analysis/audit/timing_cohort.py run \
    --manifest $MAN --kind $K --experiment $E --out $O
done
echo "$(date -u +%FT%TZ) lane $LANE finished" >> $L/lanes.log
