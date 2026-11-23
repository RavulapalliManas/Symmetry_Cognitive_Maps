#!/bin/bash
# Use outcome of T_timing_fig456_amendment1.json on cpu-angad: causal_geometry.py network on the 5 g4_rooms_x1 final
# checkpoints (registered seeds) with the registered oracle anchors, then aggregate, then timing_amend.py use.
# Each job under guarded_run.sh after the load guard. 4 BLAS threads, nice 19.
set -u
A=$HOME/symm/results/project7/audit_20261121
O=$A/timing/amend/use_causal; mkdir -p $O/logs; S=$O/status.txt
G=project7_retention/analysis/guarded_run.sh; PY=$HOME/symm/venv/bin/python
cd $HOME/symm/repo
export PYTHONPATH=. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
guard() { while awk '{exit !($1 > 40)}' /proc/loadavg; do sleep 60; done; }
for RUN in $(python3 -c "
import csv
for r in csv.DictReader(open('$A/manifest_v2/manifest.csv')):
    if r['world'] == 'g4_rooms_x1' and r['registered_seed'] == 'True' and r['complete'] == 'True': print(r['run'])"); do
  s=$(basename $RUN | sed 's/seed_//'); s=$((10#$s))
  guard
  bash $G network_s$s $O/logs/network_s$s.log $S $O/parts/s${s}_provenance.json -- $PY -W ignore project7_retention/analysis/causal_geometry.py network \
    --out $O --oracle-dir $A/../causal_rooms_20261120 --checkpoint $RUN/ckpt_final.pt --chunk 100
done
guard
bash $G aggregate $O/logs/aggregate.log $S $O/causal_summary.json -- $PY -W ignore project7_retention/analysis/causal_geometry.py aggregate --out $O
guard
bash $G use $O/logs/use.log $S $A/timing/amend/use.json -- $PY -W ignore project7_retention/analysis/audit/timing_amend.py use \
  --repchange $A/repchange --causal $O --out $A/timing/amend/use.json
echo "$(date -u +%FT%TZ) use done" >> $S
