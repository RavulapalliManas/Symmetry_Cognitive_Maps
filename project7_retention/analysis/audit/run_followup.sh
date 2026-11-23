#!/bin/bash
# One follow-up job on cpu-angad (followup.py), under guarded_run.sh (1,900 MiB cap, nice 19, 4 BLAS threads),
# after the load guard (start only while the 1-minute load average is at most 40; recheck every 60 s).
#   run_followup.sh TAG STAGE [followup.py arguments ...]      output folder: audit_20261121/followup
set -u
TAG=$1; shift
A=$HOME/symm/results/project7/audit_20261121
O=$A/followup; mkdir -p $O
cd $HOME/symm/repo
export PYTHONPATH=. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
while awk '{exit !($1 > 40)}' /proc/loadavg; do echo "$(date -u +%FT%TZ) $TAG waits: load $(cut -d' ' -f1 /proc/loadavg)" >> $O/load_guard.log; sleep 60; done
bash project7_retention/analysis/guarded_run.sh $TAG $O/$TAG.log $O/status.txt $O/MARK_$TAG -- \
  bash -c "$HOME/symm/venv/bin/python -W ignore project7_retention/analysis/audit/followup.py $* && touch $O/MARK_$TAG"
