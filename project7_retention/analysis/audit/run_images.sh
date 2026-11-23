#!/bin/bash
# Task 7 on cpu-angad: waits until the input audit (lane E) has finished, then draws every condition's PNG
# under guarded_run.sh (1,900 MB cap, nice 19). Reuses E's slot, so the 2-job limit holds.
set -u
A=$HOME/symm/results/project7/audit_20261121
cd $HOME/symm/repo
export PYTHONPATH=. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg
until [ -s $A/input_audit/status.txt ]; do sleep 30; done
O=$A/images; mkdir -p $O
bash project7_retention/analysis/guarded_run.sh images $O/images.log $O/status.txt $O/DONE_images_fig1_fig2_fig4_fig5_fig6 -- \
  $HOME/symm/venv/bin/python project7_retention/analysis/audit/images.py --manifest $A/manifest/manifest.csv \
  --figure fig1 fig2 fig4 fig5 fig6 --repo . --out $O
