#!/bin/bash
# Queue for the review's input-only control: one job per experiment group, each started only while fewer than 4 audit
# Python jobs of this user run and the 1-minute load average is at most 40 (recheck 60 s); each under guarded_run.sh.
#   run_review_queue.sh "Y3 Y3b2" "S2" "A1 A2 A3"
set -u
A=$HOME/symm/results/project7/audit_20261121; O=$A/review; mkdir -p $O/logs
cd $HOME/symm/repo
export PYTHONPATH=. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=$HOME/symm/venv/bin/python
for G in "$@"; do
  while [ "$(pgrep -u $USER -fc "^$PY -W ignore project7_retention/analysis/")" -ge 4 ] || awk '{exit !($1 > 40)}' /proc/loadavg; do sleep 60; done
  TAG=inputk1_$(echo $G | tr ' ' '_')
  bash project7_retention/analysis/guarded_run.sh $TAG $O/logs/$TAG.log $O/logs/status_$TAG.txt - -- \
    $PY -W ignore project7_retention/analysis/audit/input_control.py --manifest $A/manifest_v2/manifest.csv \
    --experiments $G --ks 1 --full-paths --variants obs --out $O/$TAG.jsonl &
  sleep 10
done
wait
echo "$(date -u +%FT%TZ) inputk1 queue finished" >> $O/queue.log
