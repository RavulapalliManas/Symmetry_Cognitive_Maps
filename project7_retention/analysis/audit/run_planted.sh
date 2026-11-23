#!/bin/bash
# Task 6 on cpu-angad: waits for the step-0 fig5 lane (D; it writes the world caches this needs), then runs
# planted_null.py under guarded_run.sh (1,900 MB cap, nice 19). Keeps the 2-job limit (D's slot is reused).
set -u
A=$HOME/symm/results/project7/audit_20261121
cd $HOME/symm/repo
export PYTHONPATH=. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
until grep -q "lane D done" $A/untrained/fig5_step0/status.txt 2>/dev/null; do sleep 30; done
O=$A/planted_null; mkdir -p $O
bash project7_retention/analysis/guarded_run.sh planted_null $O/planted_null.log $O/status.txt $O/planted_null.json -- \
  $HOME/symm/venv/bin/python project7_retention/analysis/audit/planted_null.py --root $HOME/symm/results/project7 \
  --fig5-cache $A/untrained/fig5_step0 --out $O/planted_null.json
