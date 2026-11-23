#!/bin/bash
# Supplementary fig1 pass (square Y1 worlds and Y2_arena_s2 with the half_turn / quarter_turn latents), queued
# after the planted test (lane F) so the 2-job limit holds. Output: repchange_fig1_supp.jsonl.
set -u
A=$HOME/symm/results/project7/audit_20261121
cd $HOME/symm/repo
export PYTHONPATH=. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
until [ -s $A/planted_null/status.txt ]; do sleep 30; done
bash project7_retention/analysis/guarded_run.sh repchange_fig1_supp $A/repchange/repchange_fig1_supp.log $A/repchange/status_supp.txt \
  $A/repchange/DONE_repchange_fig1_supp -- $HOME/symm/venv/bin/python project7_retention/analysis/audit/repchange.py measure \
  --manifest $A/manifest/manifest.csv --figure fig1 --worlds Y1_s2 Y1_s4 Y2_arena_s2 --suffix _supp --repo . --out $A/repchange
