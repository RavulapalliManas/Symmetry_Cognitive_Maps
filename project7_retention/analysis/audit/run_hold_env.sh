#!/bin/bash
# hold_env.py in two jobs, each started only while fewer than 4 audit Python jobs of this user run and load <= 40.
set -u
A=$HOME/symm/results/project7/audit_20261121; O=$A/review; mkdir -p $O/logs
cd $HOME/symm/repo
export PYTHONPATH=. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=$HOME/symm/venv/bin/python
HT=$HOME/symm/results/project7/weights_20261121/latch/table/hold_table.csv
i=0
for G in "rooms_translation y3_floor_n1_r2 y3_odour_n1_r1 y3_wall_n1_r1 y3_vision_patch" "y3b2_odour y3b2_wall compartments_full cue_delay_10 cue_delay_20"; do
  i=$((i+1))
  while [ "$(pgrep -u $USER -fc "^$PY -W ignore project7_retention/analysis/")" -ge 4 ] || awk '{exit !($1 > 40)}' /proc/loadavg; do sleep 60; done
  bash project7_retention/analysis/guarded_run.sh hold_env_$i $O/logs/hold_env_$i.log $O/logs/status_hold_env_$i.txt - -- \
    $PY -W ignore project7_retention/analysis/audit/hold_env.py --tags $G --hold-table $HT --out $O/hold_env_$i.jsonl &
  sleep 10
done
wait
echo "$(date -u +%FT%TZ) hold_env finished" >> $O/queue.log
