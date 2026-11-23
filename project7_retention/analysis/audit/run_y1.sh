#!/bin/bash
# Task 3, Y1 on all 175 networks (86 were scored on 20 November): symmetry_part1 measure at step 0 and final,
# the registered command (cohortA_fig1.json form, seeds 20-24) into the audit folder. Queued after the images job
# (lane G) so the 2-job limit holds. The 86 already-scored networks are rescored: a reproduction check.
set -u
A=$HOME/symm/results/project7/audit_20261121
O=$A/untrained/y1_all
cd $HOME/symm/repo
export PYTHONPATH=. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
until [ -s $A/images/status.txt ]; do sleep 30; done
mkdir -p $O
for STEP in 0 final; do
  bash project7_retention/analysis/guarded_run.sh y1_$STEP $O/y1_$STEP.log $O/status.txt $O/Y1_$STEP.jsonl -- \
    $HOME/symm/venv/bin/python -W ignore -m project7_retention.analysis.symmetry_part1 measure --experiment Y1 \
    --runs "$HOME/symm/results/project7/gpu_mirror_*/runs/Y1" --predictions project7_retention/predictions/Y1.json \
    --out $O --step $STEP --seeds 20-24
done
echo "$(date -u +%FT%TZ) y1 done" >> $O/status.txt
