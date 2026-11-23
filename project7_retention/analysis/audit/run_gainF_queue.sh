#!/bin/bash
# Step-0 F per (world, gain) for the inheritance test. Each item waits while 4 audit Python jobs of this user run or the
# 1-minute load is above 40 (recheck 60 s), then runs under guarded_run.sh: the vision oracle (latch.py oracle) or 5
# networks (seeds 20-24) of one world and gain, one process per network.
#   run_gainF_queue.sh ITEM [ITEM ...]   ITEM: oracle:<tag> or F:<tag>:<gain>
set -u
A=$HOME/symm/results/project7/audit_20261121; B=$A/inherit_gain/F; mkdir -p $B/logs
cd $HOME/symm/repo
export PYTHONPATH=. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=$HOME/symm/venv/bin/python
for IT in "$@"; do
  while [ "$(pgrep -u $USER -fc "^$PY -W ignore project7_retention/analysis/")" -ge 4 ] || awk '{exit !($1 > 40)}' /proc/loadavg; do sleep 60; done
  IFS=: read -r KIND TAG G <<< "$IT"
  if [ "$KIND" = oracle ]; then
    mkdir -p $B/oracle
    bash project7_retention/analysis/guarded_run.sh oracle_$TAG $B/logs/oracle_$TAG.log $B/logs/status_oracle_$TAG.txt - -- \
      $PY -W ignore project7_retention/analysis/weights/latch.py oracle --tag $TAG --out $B/oracle &
  else
    O=$B/g$G; mkdir -p $O
    while [ ! -e $B/oracle/oracle_$TAG.npz ] || [ ! -e $B/oracle/oracle_$TAG.json ]; do
      grep -q FAILED $B/logs/status_oracle_$TAG.txt 2>/dev/null && { echo "$(date -u +%FT%TZ) skip $IT: oracle failed" >> $B/queue.log; continue 2; }
      sleep 60
    done
    ln -sf $B/oracle/oracle_$TAG.npz $O/oracle_$TAG.npz 2>/dev/null
    RUNS=$(python3 -c "
import csv
print(' '.join(r['run'] for r in csv.DictReader(open('$A/manifest_v2/manifest.csv')) if r['world']=='$TAG' and r['registered_seed']=='True' and r['complete']=='True'))")
    bash project7_retention/analysis/guarded_run.sh F_${TAG}_g$G $B/logs/F_${TAG}_g$G.log $B/logs/status_F_${TAG}_g$G.txt - -- \
      bash -c "for R in $RUNS; do $PY -W ignore project7_retention/analysis/audit/inherit_gain_F.py --tag $TAG --checkpoint \$R/ckpt_0.pt --gain $G --out $O || exit 1; done" &
  fi
  sleep 10
done
wait
echo "$(date -u +%FT%TZ) gainF queue finished" >> $B/queue.log
