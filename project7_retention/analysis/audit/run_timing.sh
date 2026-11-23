#!/bin/bash
# One timing job on cpu-angad under guarded_run.sh (1,900 MiB cap, nice 19, 4 BLAS threads), after the load guard
# (owner rule, 21 November 2026: start only while the 1-minute load average is at most 40; recheck every 60 s).
#   run_timing.sh STAGE FIGURE [EXPERIMENT ...]     STAGE: endpoints (before the freeze) or trajectory (after it)
set -u
STAGE=$1; FIG=$2; shift 2
A=$HOME/symm/results/project7/audit_20261121
O=$A/timing/$STAGE; mkdir -p $O
TAG=${STAGE}_${FIG}$( [ $# -gt 0 ] && printf "_%s" "$@" )
cd $HOME/symm/repo
export PYTHONPATH=. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
while awk '{exit !($1 > 40)}' /proc/loadavg; do echo "$(date -u +%FT%TZ) $TAG waits: load $(cut -d' ' -f1 /proc/loadavg)" >> $O/load_guard.log; sleep 60; done
EXP=$( [ $# -gt 0 ] && echo "--experiment $*" )
bash project7_retention/analysis/guarded_run.sh $TAG $O/$TAG.log $O/status.txt $O/DONE_$TAG -- \
  $HOME/symm/venv/bin/python -W ignore project7_retention/analysis/audit/timing.py $STAGE \
  --manifest $A/manifest_v2/manifest.csv --figure $FIG $EXP --out $O
