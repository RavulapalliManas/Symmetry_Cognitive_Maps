#!/bin/bash
# Queue of CPU gain-check jobs (inherit_gain_check.py), one per world. Each starts only while fewer than 4 audit Python
# jobs of this user run (count anchored on the interpreter path, so wrappers and this script are not counted) and the
# 1-minute load average is at most 40; recheck every 60 s. Each job under guarded_run.sh (1,900 MiB cap, nice 19).
#   run_gain_queue.sh GAINS_STRING WORLD [WORLD ...]
set -u
GAINS=$1; shift
A=$HOME/symm/results/project7/audit_20261121; O=$A/inherit_gain; mkdir -p $O
cd $HOME/symm/repo
export PYTHONPATH=. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=$HOME/symm/venv/bin/python
for W in "$@"; do
  while [ "$(pgrep -u $USER -fc "^$PY -W ignore project7_retention/analysis/audit/")" -ge 4 ] || awk '{exit !($1 > 40)}' /proc/loadavg; do sleep 60; done
  bash project7_retention/analysis/guarded_run.sh gain_$W $O/gain_$W.log $O/status_$W.txt $O/DONE_$W -- \
    $PY -W ignore project7_retention/analysis/audit/inherit_gain_check.py --manifest $A/manifest_v2/manifest.csv \
    --world $W --gains $GAINS --clean-rows $A/timing_floor/clean --out $O/gain_$W.jsonl &
  sleep 5
done
wait
echo "$(date -u +%FT%TZ) gain queue finished" >> $O/queue.log
